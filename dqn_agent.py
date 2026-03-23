"""
Deep Q-Network (DQN) implementation for Candy Crush
For comparison with older RL approaches
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from collections import deque
import random
from typing import List, Tuple


class QNetwork(nn.Module):
    """Q-Network for DQN."""
    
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
        Initialize Q-Network.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Number of actions
            hidden_dims: Hidden layer dimensions
            use_cnn: Whether to use CNN
            grid_size: Grid size
            num_colors: Number of candy types
        """
        super(QNetwork, self).__init__()
        
        self.use_cnn = use_cnn
        self.grid_size = grid_size
        self.num_colors = num_colors
        
        if use_cnn:
            # CNN architecture
            self.embedding = nn.Embedding(num_colors, 16)
            self.conv1 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
            self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
            
            conv_output_size = 64 * grid_size * grid_size
            extra_features = 2
            fc_input_size = conv_output_size + extra_features
        else:
            fc_input_size = state_dim
        
        # Fully connected layers
        layers = []
        input_size = fc_input_size
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_size, hidden_dim))
            layers.append(nn.ReLU())
            input_size = hidden_dim
        
        self.feature_layers = nn.Sequential(*layers)
        
        # Output layer (Q-values for each action)
        self.q_values = nn.Linear(input_size, action_dim)
    
    def forward(self, state: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            state: State tensor
            mask: Action mask (1 = valid, 0 = invalid)
            
        Returns:
            Q-values for each action
        """
        if self.use_cnn:
            batch_size = state.shape[0]
            grid = state[:, :-2].long().view(batch_size, self.grid_size, self.grid_size)
            extra = state[:, -2:]
            
            embedded = self.embedding(grid)
            embedded = embedded.permute(0, 3, 1, 2)
            
            x = F.relu(self.conv1(embedded))
            x = F.relu(self.conv2(x))
            x = F.relu(self.conv3(x))
            
            x = x.view(batch_size, -1)
            x = torch.cat([x, extra], dim=1)
        else:
            x = state
        
        x = self.feature_layers(x)
        q_vals = self.q_values(x)
        
        # Mask invalid actions with very negative Q-values
        if mask is not None:
            q_vals = q_vals + (mask - 1.0) * 1e8
        
        return q_vals


class ReplayBuffer:
    """Experience replay buffer for DQN."""
    
    def __init__(self, capacity: int = 100000):
        """
        Initialize replay buffer.
        
        Args:
            capacity: Maximum buffer size
        """
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done, mask=None, next_mask=None):
        """Add experience to buffer."""
        self.buffer.append((state, action, reward, next_state, done, mask, next_mask))
    
    def sample(self, batch_size: int) -> Tuple:
        """Sample batch of experiences."""
        batch = random.sample(self.buffer, batch_size)
        
        states, actions, rewards, next_states, dones, masks, next_masks = zip(*batch)
        
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32),
            np.array(masks) if masks[0] is not None else None,
            np.array(next_masks) if next_masks[0] is not None else None
        )
    
    def __len__(self):
        """Return current buffer size."""
        return len(self.buffer)


class DQN:
    """
    Deep Q-Network with experience replay and target network.
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        buffer_capacity: int = 100000,
        batch_size: int = 64,
        target_update_freq: int = 1000,
        use_cnn: bool = False,
        grid_size: int = 8,
        num_colors: int = 6,
        device: str = 'cpu'
    ):
        """
        Initialize DQN agent.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Number of actions
            lr: Learning rate
            gamma: Discount factor
            epsilon_start: Initial exploration rate
            epsilon_end: Final exploration rate
            epsilon_decay: Epsilon decay rate
            buffer_capacity: Replay buffer capacity
            batch_size: Mini-batch size
            target_update_freq: Frequency of target network updates
            use_cnn: Whether to use CNN
            grid_size: Grid size
            num_colors: Number of candy colors
            device: Device to use
        """
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.device = device
        
        # Q-networks
        self.q_network = QNetwork(
            state_dim,
            action_dim,
            use_cnn=use_cnn,
            grid_size=grid_size,
            num_colors=num_colors
        ).to(device)
        
        self.target_network = QNetwork(
            state_dim,
            action_dim,
            use_cnn=use_cnn,
            grid_size=grid_size,
            num_colors=num_colors
        ).to(device)
        
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        
        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)
        
        # Training step counter
        self.training_steps = 0
        
        # Training stats
        self.training_stats = {
            'loss': [],
            'q_values': [],
            'epsilon': []
        }
    
    def select_action(self, state: np.ndarray, action_mask: np.ndarray = None, training: bool = True) -> int:
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state: Current state
            action_mask: Valid action mask
            training: Whether in training mode
            
        Returns:
            Selected action
        """
        if training and random.random() < self.epsilon:
            # Explore: random action from valid actions
            if action_mask is not None:
                valid_actions = np.where(action_mask > 0)[0]
                if len(valid_actions) > 0:
                    return np.random.choice(valid_actions)
            return np.random.randint(0, self.action_dim)
        else:
            # Exploit: choose best action
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            mask_tensor = torch.FloatTensor(action_mask).unsqueeze(0).to(self.device) if action_mask is not None else None
            
            with torch.no_grad():
                q_values = self.q_network(state_tensor, mask_tensor)
                action = q_values.argmax(dim=1).item()
            
            return action
    
    def store_transition(self, state, action, reward, next_state, done, mask=None, next_mask=None):
        """Store transition in replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done, mask, next_mask)
    
    def update(self):
        """Update Q-network using batch from replay buffer."""
        if len(self.replay_buffer) < self.batch_size:
            return None
        
        # Sample batch
        states, actions, rewards, next_states, dones, masks, next_masks = \
            self.replay_buffer.sample(self.batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        masks = torch.FloatTensor(masks).to(self.device) if masks is not None else None
        next_masks = torch.FloatTensor(next_masks).to(self.device) if next_masks is not None else None
        
        # Current Q-values
        current_q_values = self.q_network(states, masks)
        current_q_values = current_q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Next Q-values from target network
        with torch.no_grad():
            next_q_values = self.target_network(next_states, next_masks)
            max_next_q_values = next_q_values.max(dim=1)[0]
            target_q_values = rewards + (1 - dones) * self.gamma * max_next_q_values
        
        # Compute loss
        loss = F.mse_loss(current_q_values, target_q_values)
        
        # Update network
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()
        
        # Update target network periodically
        self.training_steps += 1
        if self.training_steps % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        
        # Store stats
        self.training_stats['loss'].append(loss.item())
        self.training_stats['q_values'].append(current_q_values.mean().item())
        self.training_stats['epsilon'].append(self.epsilon)
        
        return {
            'loss': loss.item(),
            'q_values': current_q_values.mean().item(),
            'epsilon': self.epsilon
        }
    
    def save(self, filepath: str):
        """Save model weights."""
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'training_steps': self.training_steps,
            'epsilon': self.epsilon,
            'training_stats': self.training_stats
        }, filepath)
    
    def load(self, filepath: str):
        """Load model weights."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.training_steps = checkpoint['training_steps']
        self.epsilon = checkpoint['epsilon']
        self.training_stats = checkpoint['training_stats']
