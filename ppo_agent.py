"""
Proximal Policy Optimization (PPO) implementation for Candy Crush
Optimized for CPU training on standard laptops
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
from typing import List, Tuple, Dict
import gymnasium as gym


class ActorCritic(nn.Module):
    """
    Actor-Critic network for PPO.
    Can use either MLP or CNN architecture depending on input.
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: List[int] = [256, 256],
        use_cnn: bool = False,
        grid_size: int = 8,
        num_colors: int = 6
    ):
        """
        Initialize Actor-Critic network.
        
        Args:
            state_dim: Dimension of flattened state
            action_dim: Number of possible actions
            hidden_dims: Hidden layer dimensions
            use_cnn: Whether to use CNN for grid processing
            grid_size: Size of the game grid (for CNN)
            num_colors: Number of candy types (for embedding)
        """
        super(ActorCritic, self).__init__()
        
        self.use_cnn = use_cnn
        self.grid_size = grid_size
        self.num_colors = num_colors
        
        if use_cnn:
            # CNN architecture for grid-based input
            # Embedding for candy types
            self.embedding = nn.Embedding(num_colors, 16)
            
            # Convolutional layers
            self.conv1 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
            self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
            
            # Calculate flattened size after convolutions
            conv_output_size = 64 * grid_size * grid_size
            
            # Additional state features (score, moves)
            extra_features = 2
            
            # Fully connected layers
            self.fc_input_size = conv_output_size + extra_features
        else:
            # MLP architecture
            self.fc_input_size = state_dim
        
        # Shared layers
        layers = []
        input_size = self.fc_input_size
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_size, hidden_dim))
            layers.append(nn.ReLU())
            input_size = hidden_dim
        
        self.shared_net = nn.Sequential(*layers)
        
        # Actor head (policy)
        self.actor = nn.Linear(input_size, action_dim)
        
        # Critic head (value function)
        self.critic = nn.Linear(input_size, 1)
        
    def forward(self, state: torch.Tensor, mask: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through network.
        
        Args:
            state: State tensor
            mask: Optional action mask (1 = valid, 0 = invalid)
            
        Returns:
            (action_probs, state_value)
        """
        if self.use_cnn:
            # Extract grid and extra features
            batch_size = state.shape[0]
            grid = state[:, :-2].long().view(batch_size, self.grid_size, self.grid_size)
            extra = state[:, -2:]  # score and moves
            
            # Embed candies
            embedded = self.embedding(grid)  # (batch, grid, grid, embed_dim)
            embedded = embedded.permute(0, 3, 1, 2)  # (batch, embed_dim, grid, grid)
            
            # Convolutional layers
            x = F.relu(self.conv1(embedded))
            x = F.relu(self.conv2(x))
            x = F.relu(self.conv3(x))
            
            # Flatten
            x = x.view(batch_size, -1)
            
            # Concatenate with extra features
            x = torch.cat([x, extra], dim=1)
        else:
            x = state
        
        # Shared layers
        x = self.shared_net(x)
        
        # Actor output (logits)
        action_logits = self.actor(x)
        
        # Apply action mask if provided
        if mask is not None:
            # Set invalid actions to very negative logits
            action_logits = action_logits + (mask - 1.0) * 1e8
        
        # Action probabilities
        action_probs = F.softmax(action_logits, dim=-1)
        
        # Critic output (state value)
        state_value = self.critic(x)
        
        return action_probs, state_value
    
    def act(self, state: torch.Tensor, mask: torch.Tensor = None) -> Tuple[int, torch.Tensor, torch.Tensor]:
        """
        Select action using current policy.
        
        Args:
            state: Current state
            mask: Action mask
            
        Returns:
            (action, log_prob, value)
        """
        action_probs, state_value = self.forward(state, mask)
        dist = Categorical(action_probs)
        action = dist.sample()
        action_log_prob = dist.log_prob(action)
        
        return action.item(), action_log_prob, state_value
    
    def evaluate(self, states: torch.Tensor, actions: torch.Tensor, masks: torch.Tensor = None):
        """
        Evaluate actions under current policy.
        
        Args:
            states: Batch of states
            actions: Batch of actions
            masks: Batch of action masks
            
        Returns:
            (action_log_probs, state_values, dist_entropy)
        """
        action_probs, state_values = self.forward(states, masks)
        dist = Categorical(action_probs)
        
        action_log_probs = dist.log_prob(actions)
        dist_entropy = dist.entropy()
        
        return action_log_probs, state_values, dist_entropy


class RolloutBuffer:
    """Buffer for storing trajectory data during rollouts."""
    
    def __init__(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.state_values = []
        self.is_terminals = []
        self.action_masks = []
    
    def clear(self):
        """Clear all stored data."""
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.state_values.clear()
        self.is_terminals.clear()
        self.action_masks.clear()
    
    def add(self, state, action, log_prob, reward, state_value, is_terminal, action_mask=None):
        """Add a transition to the buffer."""
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.state_values.append(state_value)
        self.is_terminals.append(is_terminal)
        self.action_masks.append(action_mask)


class PPO:
    """
    Proximal Policy Optimization algorithm.
    CPU-optimized for standard laptop training.
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        ppo_epochs: int = 4,
        mini_batch_size: int = 64,
        use_cnn: bool = False,
        grid_size: int = 8,
        num_colors: int = 6,
        device: str = 'cpu'
    ):
        """
        Initialize PPO agent.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            lr: Learning rate
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
            clip_epsilon: PPO clipping parameter
            entropy_coef: Entropy bonus coefficient
            value_coef: Value loss coefficient
            max_grad_norm: Maximum gradient norm for clipping
            ppo_epochs: Number of epochs per update
            mini_batch_size: Mini-batch size for updates
            use_cnn: Whether to use CNN architecture
            grid_size: Grid size (for CNN)
            num_colors: Number of candy colors (for CNN)
            device: Device to use ('cpu' or 'cuda')
        """
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.ppo_epochs = ppo_epochs
        self.mini_batch_size = mini_batch_size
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
        
        # Old policy for computing ratio
        self.policy_old = ActorCritic(
            state_dim, 
            action_dim,
            use_cnn=use_cnn,
            grid_size=grid_size,
            num_colors=num_colors
        ).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        # Rollout buffer
        self.buffer = RolloutBuffer()
        
        # Training stats
        self.training_stats = {
            'policy_loss': [],
            'value_loss': [],
            'entropy': [],
            'total_loss': []
        }
    
    def select_action(self, state: np.ndarray, action_mask: np.ndarray = None, training: bool = True):
        """
        Select action using current policy.
        
        Args:
            state: Current state
            action_mask: Valid action mask
            training: Whether in training mode (stores to buffer)
            
        Returns:
            action: Selected action
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        mask_tensor = torch.FloatTensor(action_mask).unsqueeze(0).to(self.device) if action_mask is not None else None
        
        with torch.no_grad():
            if training:
                action, log_prob, value = self.policy_old.act(state_tensor, mask_tensor)
                
                # Store in buffer
                self.buffer.add(
                    state, 
                    action, 
                    log_prob.item(), 
                    0.0,  # Reward will be added later
                    value.item(),
                    False,  # Terminal flag will be updated
                    action_mask
                )
                
                return action
            else:
                action_probs, _ = self.policy_old.forward(state_tensor, mask_tensor)
                dist = Categorical(action_probs)
                action = dist.sample()
                return action.item()
    
    def _compute_gae(self, rewards, values, is_terminals):
        """
        Compute Generalized Advantage Estimation.
        
        Args:
            rewards: List of rewards
            values: List of state values
            is_terminals: List of terminal flags
            
        Returns:
            advantages: Computed advantages
            returns: Computed returns
        """
        advantages = []
        returns = []
        
        gae = 0
        next_value = 0
        
        # Iterate backwards through trajectory
        for t in reversed(range(len(rewards))):
            if is_terminals[t]:
                next_value = 0
                gae = 0
            
            delta = rewards[t] + self.gamma * next_value - values[t]
            gae = delta + self.gamma * self.gae_lambda * gae
            
            advantages.insert(0, gae)
            returns.insert(0, gae + values[t])
            
            next_value = values[t]
        
        return advantages, returns
    
    def update(self):
        """Update policy using collected rollouts."""
        # Convert buffer to tensors
        states = torch.FloatTensor(np.array(self.buffer.states)).to(self.device)
        actions = torch.LongTensor(self.buffer.actions).to(self.device)
        old_log_probs = torch.FloatTensor(self.buffer.log_probs).to(self.device)
        
        # Compute advantages and returns
        advantages, returns = self._compute_gae(
            self.buffer.rewards,
            self.buffer.state_values,
            self.buffer.is_terminals
        )
        
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Action masks
        if self.buffer.action_masks[0] is not None:
            action_masks = torch.FloatTensor(np.array(self.buffer.action_masks)).to(self.device)
        else:
            action_masks = None
        
        # PPO update for multiple epochs
        for epoch in range(self.ppo_epochs):
            # Create mini-batches
            indices = np.arange(len(states))
            np.random.shuffle(indices)
            
            for start_idx in range(0, len(states), self.mini_batch_size):
                end_idx = min(start_idx + self.mini_batch_size, len(states))
                batch_indices = indices[start_idx:end_idx]
                
                # Get batch data
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                batch_masks = action_masks[batch_indices] if action_masks is not None else None
                
                # Evaluate actions under current policy
                log_probs, state_values, dist_entropy = self.policy.evaluate(
                    batch_states, 
                    batch_actions,
                    batch_masks
                )
                
                # Compute ratio (pi_theta / pi_theta_old)
                ratios = torch.exp(log_probs - batch_old_log_probs)
                
                # Surrogate losses
                surr1 = ratios * batch_advantages
                surr2 = torch.clamp(ratios, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                
                # Policy loss (negative because we want to maximize)
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                value_loss = F.mse_loss(state_values.squeeze(), batch_returns)
                
                # Entropy bonus (encourage exploration)
                entropy_loss = -dist_entropy.mean()
                
                # Total loss
                total_loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss
                
                # Update network
                self.optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()
                
                # Store stats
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
            'total_loss': np.mean(self.training_stats['total_loss'][-10:])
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
