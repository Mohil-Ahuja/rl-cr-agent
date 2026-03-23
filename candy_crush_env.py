"""
Candy Crush Gymnasium Environment
A grid-based match-3 puzzle game for reinforcement learning experiments.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Tuple, List, Optional, Dict
import copy


class CandyCrushEnv(gym.Env):
    """
    Candy Crush-style match-3 puzzle environment.
    
    State Space:
        - N×N grid with C different candy types (0 to C-1)
        - Current score
        - Moves remaining
    
    Action Space:
        - Discrete actions representing swaps of adjacent tiles
        - For N×N grid: 2 × N × (N-1) possible swaps
          (horizontal swaps: N × (N-1), vertical swaps: N × (N-1))
    
    Rewards:
        - Immediate: Points from matches
        - Delayed: Cascades from gravity-based refills
        - Penalty: Invalid moves
    """
    
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 4}
    
    def __init__(
        self,
        grid_size: int = 8,
        num_colors: int = 6,
        max_moves: int = 30,
        target_score: Optional[int] = None,
        invalid_move_penalty: float = -1.0,
        cascade_multiplier: float = 1.5,
        render_mode: Optional[str] = None
    ):
        """
        Initialize the Candy Crush environment.
        
        Args:
            grid_size: Size of the N×N grid
            num_colors: Number of different candy types (colors)
            max_moves: Maximum moves per episode
            target_score: Optional target score for level completion
            invalid_move_penalty: Penalty for invalid swaps
            cascade_multiplier: Multiplier for cascade rewards
            render_mode: Rendering mode ('human' or 'rgb_array')
        """
        super().__init__()
        
        self.grid_size = grid_size
        self.num_colors = num_colors
        self.max_moves = max_moves
        self.target_score = target_score or (grid_size * grid_size * 10)
        self.invalid_move_penalty = invalid_move_penalty
        self.cascade_multiplier = cascade_multiplier
        self.render_mode = render_mode
        
        # State space: grid + score + moves remaining
        # We flatten the grid and add 2 extra values for score and moves
        self.observation_space = spaces.Dict({
            'grid': spaces.Box(
                low=0, 
                high=num_colors - 1, 
                shape=(grid_size, grid_size), 
                dtype=np.int32
            ),
            'score': spaces.Box(low=0, high=np.inf, shape=(1,), dtype=np.float32),
            'moves_remaining': spaces.Box(low=0, high=max_moves, shape=(1,), dtype=np.int32)
        })
        
        # Action space: all possible adjacent swaps
        # Actions encoded as: swap type (H/V) + position
        # Total actions: 2 * grid_size * (grid_size - 1)
        self.num_actions = 2 * grid_size * (grid_size - 1)
        self.action_space = spaces.Discrete(self.num_actions)
        
        # Initialize state
        self.grid = None
        self.score = 0.0
        self.moves_remaining = 0
        self.episode_step = 0
        
    def _action_to_swap(self, action: int) -> Tuple[int, int, str]:
        """
        Convert action index to swap coordinates and direction.
        
        Args:
            action: Action index
            
        Returns:
            (row, col, direction) where direction is 'H' (horizontal) or 'V' (vertical)
        """
        # First half: horizontal swaps
        # Second half: vertical swaps
        horizontal_actions = self.grid_size * (self.grid_size - 1)
        
        if action < horizontal_actions:
            # Horizontal swap
            row = action // (self.grid_size - 1)
            col = action % (self.grid_size - 1)
            return row, col, 'H'
        else:
            # Vertical swap
            action_offset = action - horizontal_actions
            row = action_offset // self.grid_size
            col = action_offset % self.grid_size
            return row, col, 'V'
    
    def _swap_to_action(self, row: int, col: int, direction: str) -> int:
        """Convert swap coordinates to action index."""
        if direction == 'H':
            return row * (self.grid_size - 1) + col
        else:  # 'V'
            horizontal_actions = self.grid_size * (self.grid_size - 1)
            return horizontal_actions + row * self.grid_size + col
    
    def _initialize_grid(self) -> np.ndarray:
        """
        Initialize a random grid without initial matches.
        
        Returns:
            grid: N×N numpy array
        """
        grid = np.random.randint(0, self.num_colors, size=(self.grid_size, self.grid_size))
        
        # Remove initial matches
        matches = self._find_matches(grid)
        while len(matches) > 0:
            for r, c in matches:
                # Replace matched candies with new random ones
                grid[r, c] = np.random.randint(0, self.num_colors)
            matches = self._find_matches(grid)
        
        return grid
    
    def _find_matches(self, grid: np.ndarray) -> List[Tuple[int, int]]:
        """
        Find all positions that are part of a match (3+ in a row).
        
        Args:
            grid: Current grid state
            
        Returns:
            List of (row, col) positions that are part of matches
        """
        matches = set()
        
        # Check horizontal matches
        for r in range(self.grid_size):
            i = 0
            while i < self.grid_size:
                j = i
                # Find consecutive candies of the same color
                while j < self.grid_size and grid[r, j] == grid[r, i]:
                    j += 1
                
                # If 3 or more in a row, mark as match
                if j - i >= 3:
                    for k in range(i, j):
                        matches.add((r, k))
                
                i = j if j > i else i + 1
        
        # Check vertical matches
        for c in range(self.grid_size):
            i = 0
            while i < self.grid_size:
                j = i
                # Find consecutive candies of the same color
                while j < self.grid_size and grid[j, c] == grid[i, c]:
                    j += 1
                
                # If 3 or more in a column, mark as match
                if j - i >= 3:
                    for k in range(i, j):
                        matches.add((k, c))
                
                i = j if j > i else i + 1
        
        return list(matches)
    
    def _apply_gravity(self, grid: np.ndarray) -> np.ndarray:
        """
        Apply gravity: make candies fall down and fill empty spaces.
        
        Args:
            grid: Current grid (with -1 for empty spaces)
            
        Returns:
            Updated grid
        """
        new_grid = grid.copy()
        
        for col in range(self.grid_size):
            # Get non-empty candies in this column
            non_empty = [new_grid[r, col] for r in range(self.grid_size) if new_grid[r, col] != -1]
            
            # Fill from bottom with existing candies
            for r in range(self.grid_size - 1, -1, -1):
                if non_empty:
                    new_grid[r, col] = non_empty.pop()
                else:
                    # Fill remaining with new random candies
                    new_grid[r, col] = np.random.randint(0, self.num_colors)
        
        return new_grid
    
    def _process_matches_and_cascades(self, grid: np.ndarray) -> Tuple[np.ndarray, float, int]:
        """
        Process all matches and cascades, returning final grid and total score.
        
        Args:
            grid: Current grid state
            
        Returns:
            (final_grid, total_points, num_cascades)
        """
        total_points = 0.0
        cascade_count = 0
        current_grid = grid.copy()
        
        while True:
            # Find matches
            matches = self._find_matches(current_grid)
            
            if len(matches) == 0:
                break
            
            # Calculate points for this cascade
            base_points = len(matches) * 10
            cascade_bonus = cascade_count * self.cascade_multiplier
            cascade_points = base_points * (1 + cascade_bonus)
            total_points += cascade_points
            
            # Clear matches (mark as -1)
            for r, c in matches:
                current_grid[r, c] = -1
            
            # Apply gravity
            current_grid = self._apply_gravity(current_grid)
            
            cascade_count += 1
        
        return current_grid, total_points, cascade_count
    
    def _is_valid_swap(self, row: int, col: int, direction: str) -> bool:
        """Check if a swap would create any matches."""
        # Make temporary copy
        temp_grid = self.grid.copy()
        
        # Perform swap
        if direction == 'H':
            if col >= self.grid_size - 1:
                return False
            temp_grid[row, col], temp_grid[row, col + 1] = temp_grid[row, col + 1], temp_grid[row, col]
        else:  # 'V'
            if row >= self.grid_size - 1:
                return False
            temp_grid[row, col], temp_grid[row + 1, col] = temp_grid[row + 1, col], temp_grid[row, col]
        
        # Check if swap creates matches
        matches = self._find_matches(temp_grid)
        return len(matches) > 0
    
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[Dict, Dict]:
        """Reset the environment to initial state."""
        super().reset(seed=seed)
        
        self.grid = self._initialize_grid()
        self.score = 0.0
        self.moves_remaining = self.max_moves
        self.episode_step = 0
        
        obs = {
            'grid': self.grid.copy(),
            'score': np.array([self.score], dtype=np.float32),
            'moves_remaining': np.array([self.moves_remaining], dtype=np.int32)
        }
        
        info = {
            'cascades': 0,
            'valid_move': True
        }
        
        return obs, info
    
    def step(self, action: int) -> Tuple[Dict, float, bool, bool, Dict]:
        """
        Execute one step in the environment.
        
        Args:
            action: Action index
            
        Returns:
            (observation, reward, terminated, truncated, info)
        """
        # Convert action to swap
        row, col, direction = self._action_to_swap(action)
        
        # Check if valid swap
        is_valid = self._is_valid_swap(row, col, direction)
        
        reward = 0.0
        info = {
            'cascades': 0,
            'valid_move': is_valid,
            'swap': (row, col, direction)
        }
        
        if is_valid:
            # Perform swap
            if direction == 'H':
                self.grid[row, col], self.grid[row, col + 1] = \
                    self.grid[row, col + 1], self.grid[row, col]
            else:  # 'V'
                self.grid[row, col], self.grid[row + 1, col] = \
                    self.grid[row + 1, col], self.grid[row, col]
            
            # Process matches and cascades
            self.grid, points, cascades = self._process_matches_and_cascades(self.grid)
            
            # Update score and reward
            self.score += points
            reward = points
            info['cascades'] = cascades
            
        else:
            # Invalid move penalty
            reward = self.invalid_move_penalty
        
        # Decrement moves
        self.moves_remaining -= 1
        self.episode_step += 1
        
        # Check termination conditions
        terminated = self.score >= self.target_score
        truncated = self.moves_remaining <= 0
        
        obs = {
            'grid': self.grid.copy(),
            'score': np.array([self.score], dtype=np.float32),
            'moves_remaining': np.array([self.moves_remaining], dtype=np.int32)
        }
        
        return obs, reward, terminated, truncated, info
    
    def render(self):
        """Render the environment."""
        if self.render_mode == 'human':
            self._render_human()
        elif self.render_mode == 'rgb_array':
            return self._render_rgb_array()
    
    def _render_human(self):
        """Print the current state to console."""
        print(f"\n{'='*40}")
        print(f"Score: {self.score:.0f} | Moves: {self.moves_remaining} | Target: {self.target_score}")
        print(f"{'='*40}")
        
        # Color mapping for terminal output
        colors = ['🔴', '🔵', '🟢', '🟡', '🟣', '🟠', '⚫', '⚪']
        
        for row in self.grid:
            print(' '.join([colors[cell % len(colors)] for cell in row]))
        print()
    
    def _render_rgb_array(self):
        """Return RGB array representation (for future visualization)."""
        # Simple implementation - can be enhanced with actual graphics
        return self.grid
    
    def get_valid_actions(self) -> List[int]:
        """Return list of all valid actions in current state."""
        valid_actions = []
        for action in range(self.num_actions):
            row, col, direction = self._action_to_swap(action)
            if self._is_valid_swap(row, col, direction):
                valid_actions.append(action)
        return valid_actions
    
    def get_action_mask(self) -> np.ndarray:
        """Return binary mask of valid actions (1 = valid, 0 = invalid)."""
        mask = np.zeros(self.num_actions, dtype=np.float32)
        valid_actions = self.get_valid_actions()
        mask[valid_actions] = 1.0
        return mask


# Helper function to create environment
def make_candy_crush_env(
    grid_size: int = 8,
    num_colors: int = 6,
    max_moves: int = 30,
    **kwargs
) -> CandyCrushEnv:
    """Factory function to create Candy Crush environment."""
    return CandyCrushEnv(
        grid_size=grid_size,
        num_colors=num_colors,
        max_moves=max_moves,
        **kwargs
    )
