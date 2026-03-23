"""
Group Relative Policy Optimization (GRPO) for Candy Crush
GRPO compares trajectories within groups to reduce variance from sparse rewards
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
from typing import List, Tuple, Dict
from ppo_agent import ActorCritic


class GroupRolloutBuffer:
    """Buffer for storing grouped trajectory data."""
    
    def __init__(self, group_size: int = 4):
        """
        Initialize buffer with group tracking.
        
        Args:
            group_size: Number of trajectories per group
        """
        self.group_size = group_size
        self.groups = []  # List of groups, each group contains trajectories
        self.current_group = []
        
    def add_trajectory(self, states, actions, log_probs, rewards, values, terminals, masks):
        """Add a complete trajectory to the current group."""
        trajectory = {
            'states': states,
            'actions': actions,
            'log_probs': log_probs,
            'rewards': rewards,
            'values': values,
            'terminals': terminals,
            'masks': masks,
            'total_reward': sum(rewards)
        }
        
        self.current_group.append(trajectory)
        
        # If group is full, move to groups list
        if len(self.current_group) >= self.group_size:
            self.groups.append(self.current_group)
            self.current_group = []
    
    def get_all_groups(self):
        """Return all complete groups."""
        return self.groups
    
    def clear(self):
        """Clear all stored data."""
        self.groups.clear()
        self.current_group.clear()
    
    def has_complete_groups(self):
        """Check if there are complete groups ready for training."""
        return len(self.groups) > 0


class GRPO:
    """
    Group Relative Policy Optimization.
    
    Key difference from PPO: Advantages are computed relative to other
    trajectories in the same group, which helps with high-variance
    cascade rewards in Candy Crush.
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 3e-4,
        gamma: float = 0.99,
        clip_epsilon: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        ppo_epochs: int = 4,
        mini_batch_size: int = 64,
        group_size: int = 4,
        use_cnn: bool = False,
        grid_size: int = 8,
        num_colors: int = 6,
        device: str = 'cpu'
    ):
        """
        Initialize GRPO agent.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            lr: Learning rate
            gamma: Discount factor
            clip_epsilon: PPO clipping parameter
            entropy_coef: Entropy bonus coefficient
            value_coef: Value loss coefficient
            max_grad_norm: Maximum gradient norm
            ppo_epochs: Number of epochs per update
            mini_batch_size: Mini-batch size
            group_size: Number of trajectories per group
            use_cnn: Whether to use CNN
            grid_size: Grid size
            num_colors: Number of candy colors
            device: Device to use
        """
        self.gamma = gamma
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.ppo_epochs = ppo_epochs
        self.mini_batch_size = mini_batch_size
        self.group_size = group_size
        self.device = device
        
        # Policy network
        self.policy = ActorCritic(
            state_dim,
            action_dim,
            use_cnn=use_cnn,
            grid_size=grid_size,
            num_colors=num_colors
        ).to(device)
        
        # Optimizer
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        
        # Old policy
        self.policy_old = ActorCritic(
            state_dim,
            action_dim,
            use_cnn=use_cnn,
            grid_size=grid_size,
            num_colors=num_colors
        ).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        # Grouped rollout buffer
        self.buffer = GroupRolloutBuffer(group_size=group_size)
        
        # Training stats
        self.training_stats = {
            'policy_loss': [],
            'value_loss': [],
            'entropy': [],
            'total_loss': [],
            'group_variance': []
        }
    
    def select_action(self, state: np.ndarray, action_mask: np.ndarray = None):
        """Select action using current policy."""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        mask_tensor = torch.FloatTensor(action_mask).unsqueeze(0).to(self.device) if action_mask is not None else None
        
        with torch.no_grad():
            action, log_prob, value = self.policy_old.act(state_tensor, mask_tensor)
            return action, log_prob.item(), value.item()
    
    def _compute_returns(self, rewards: List[float]) -> List[float]:
        """Compute discounted returns for a trajectory."""
        returns = []
        R = 0
        for r in reversed(rewards):
            R = r + self.gamma * R
            returns.insert(0, R)
        return returns
    
    def _compute_group_advantages(self, group: List[Dict]) -> Tuple[List[np.ndarray], List[float]]:
        """
        Compute advantages relative to group mean.
        
        This is the key innovation of GRPO: advantages are computed
        relative to the average return within a group of trajectories.
        
        Args:
            group: List of trajectory dictionaries
            
        Returns:
            (advantages_list, returns_list) for each trajectory
        """
        # Compute returns for all trajectories in group
        all_returns = []
        for traj in group:
            returns = self._compute_returns(traj['rewards'])
            all_returns.append(returns)
        
        # Compute group statistics for each timestep
        advantages_list = []
        returns_list = []
        
        for i, traj in enumerate(group):
            traj_returns = all_returns[i]
            
            # For each timestep, compute advantage relative to group mean at that timestep
            advantages = []
            for t in range(len(traj_returns)):
                # Get returns at this timestep across all trajectories in group
                group_returns_at_t = []
                for j, other_returns in enumerate(all_returns):
                    if t < len(other_returns):
                        group_returns_at_t.append(other_returns[t])
                
                # Advantage = return - group_mean_return
                if len(group_returns_at_t) > 0:
                    group_mean = np.mean(group_returns_at_t)
                    advantage = traj_returns[t] - group_mean
                else:
                    advantage = 0.0
                
                advantages.append(advantage)
            
            advantages_list.append(np.array(advantages))
            returns_list.append(traj_returns)
        
        return advantages_list, returns_list
    
    def add_trajectory(self, states, actions, log_probs, rewards, values, terminals, masks):
        """Add a completed trajectory to the buffer."""
        self.buffer.add_trajectory(states, actions, log_probs, rewards, values, terminals, masks)
    
    def update(self):
        """Update policy using grouped trajectories."""
        if not self.buffer.has_complete_groups():
            return None
        
        all_groups = self.buffer.get_all_groups()
        
        # Process each group
        all_states = []
        all_actions = []
        all_old_log_probs = []
        all_advantages = []
        all_returns = []
        all_masks = []
        
        for group in all_groups:
            # Compute group-relative advantages
            advantages_list, returns_list = self._compute_group_advantages(group)
            
            # Collect data from all trajectories in group
            for i, traj in enumerate(group):
                all_states.extend(traj['states'])
                all_actions.extend(traj['actions'])
                all_old_log_probs.extend(traj['log_probs'])
                all_advantages.extend(advantages_list[i])
                all_returns.extend(returns_list[i])
                if traj['masks'] is not None and len(traj['masks']) > 0:
                    all_masks.extend(traj['masks'])
        
        # Convert to tensors
        states = torch.FloatTensor(np.array(all_states)).to(self.device)
        actions = torch.LongTensor(all_actions).to(self.device)
        old_log_probs = torch.FloatTensor(all_old_log_probs).to(self.device)
        advantages = torch.FloatTensor(all_advantages).to(self.device)
        returns = torch.FloatTensor(all_returns).to(self.device)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Action masks
        if len(all_masks) > 0:
            action_masks = torch.FloatTensor(np.array(all_masks)).to(self.device)
        else:
            action_masks = None
        
        # Track group variance
        group_variance = advantages.var().item()
        self.training_stats['group_variance'].append(group_variance)
        
        # PPO update
        for epoch in range(self.ppo_epochs):
            # Create mini-batches
            indices = np.arange(len(states))
            np.random.shuffle(indices)
            
            for start_idx in range(0, len(states), self.mini_batch_size):
                end_idx = min(start_idx + self.mini_batch_size, len(states))
                batch_indices = indices[start_idx:end_idx]
                
                # Get batch
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                batch_masks = action_masks[batch_indices] if action_masks is not None else None
                
                # Evaluate
                log_probs, state_values, dist_entropy = self.policy.evaluate(
                    batch_states,
                    batch_actions,
                    batch_masks
                )
                
                # Compute ratio
                ratios = torch.exp(log_probs - batch_old_log_probs)
                
                # Surrogate losses
                surr1 = ratios * batch_advantages
                surr2 = torch.clamp(ratios, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                
                # Losses
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(state_values.squeeze(), batch_returns)
                entropy_loss = -dist_entropy.mean()
                
                total_loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss
                
                # Update
                self.optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()
                
                # Stats
                self.training_stats['policy_loss'].append(policy_loss.item())
                self.training_stats['value_loss'].append(value_loss.item())
                self.training_stats['entropy'].append(-entropy_loss.item())
                self.training_stats['total_loss'].append(total_loss.item())
        
        # Update old policy
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        # Clear buffer
        self.buffer.clear()
        
        return {
            'policy_loss': np.mean(self.training_stats['policy_loss'][-10:]),
            'value_loss': np.mean(self.training_stats['value_loss'][-10:]),
            'entropy': np.mean(self.training_stats['entropy'][-10:]),
            'total_loss': np.mean(self.training_stats['total_loss'][-10:]),
            'group_variance': group_variance
        }
    
    def save(self, filepath: str):
        """Save model weights."""
        torch.save({
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'training_stats': self.training_stats
        }, filepath)
    
    def load(self, filepath: str):
        """Load model weights."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.policy_old.load_state_dict(checkpoint['policy_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.training_stats = checkpoint['training_stats']
