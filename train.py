"""
Main training script for Candy Crush RL agents
Supports PPO, GRPO, and DQN algorithms
"""

import numpy as np
import torch
import argparse
import os
import json
from datetime import datetime
from typing import Dict, List
import matplotlib.pyplot as plt

from candy_crush_env import CandyCrushEnv
from ppo_agent import PPO
from grpo_agent import GRPO
from dqn_agent import DQN


def flatten_observation(obs: Dict) -> np.ndarray:
    """Flatten dict observation to single array."""
    grid = obs['grid'].flatten()
    score = obs['score']
    moves = obs['moves_remaining']
    return np.concatenate([grid, score, moves])


def train_ppo(
    env: CandyCrushEnv,
    episodes: int = 10000,
    update_timesteps: int = 2048,
    use_cnn: bool = False,
    save_dir: str = 'models',
    seed: int = 42
):
    """Train PPO agent."""
    print(f"\n{'='*60}")
    print("Training PPO Agent")
    print(f"{'='*60}\n")
    
    # Set seeds
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # Initialize agent
    state_dim = env.grid_size * env.grid_size + 2  # grid + score + moves
    action_dim = env.action_space.n
    
    agent = PPO(
        state_dim=state_dim,
        action_dim=action_dim,
        use_cnn=use_cnn,
        grid_size=env.grid_size,
        num_colors=env.num_colors,
        device='cpu'
    )
    
    # Training metrics
    episode_rewards = []
    episode_scores = []
    episode_lengths = []
    avg_rewards = []
    
    timestep = 0
    episode = 0
    
    while episode < episodes:
        obs, info = env.reset()
        state = flatten_observation(obs)
        done = False
        truncated = False
        episode_reward = 0
        episode_length = 0
        
        while not (done or truncated):
            # Get action mask
            action_mask = env.get_action_mask()
            
            # Select action
            action = agent.select_action(state, action_mask, training=True)
            
            # Step environment
            next_obs, reward, done, truncated, info = env.step(action)
            next_state = flatten_observation(next_obs)
            
            # Update buffer with reward and terminal flag
            agent.buffer.rewards[-1] = reward
            agent.buffer.is_terminals[-1] = done or truncated
            
            # Update state
            state = next_state
            episode_reward += reward
            episode_length += 1
            timestep += 1
            
            # Update policy
            if timestep % update_timesteps == 0:
                stats = agent.update()
                if stats:
                    print(f"Timestep {timestep} | Policy Loss: {stats['policy_loss']:.4f} | "
                          f"Value Loss: {stats['value_loss']:.4f} | Entropy: {stats['entropy']:.4f}")
        
        # Episode finished
        episode += 1
        episode_rewards.append(episode_reward)
        episode_scores.append(obs['score'][0])
        episode_lengths.append(episode_length)
        
        # Calculate moving average
        if len(episode_rewards) >= 100:
            avg_reward = np.mean(episode_rewards[-100:])
            avg_rewards.append(avg_reward)
        else:
            avg_rewards.append(np.mean(episode_rewards))
        
        # Print progress
        if episode % 100 == 0:
            print(f"Episode {episode}/{episodes} | "
                  f"Avg Reward: {avg_rewards[-1]:.2f} | "
                  f"Avg Score: {np.mean(episode_scores[-100:]):.2f} | "
                  f"Avg Length: {np.mean(episode_lengths[-100:]):.2f}")
        
        # Save checkpoint
        if episode % 1000 == 0:
            os.makedirs(save_dir, exist_ok=True)
            agent.save(os.path.join(save_dir, f'ppo_episode_{episode}.pt'))
    
    # Final save
    os.makedirs(save_dir, exist_ok=True)
    agent.save(os.path.join(save_dir, 'ppo_final.pt'))
    
    return {
        'episode_rewards': episode_rewards,
        'episode_scores': episode_scores,
        'episode_lengths': episode_lengths,
        'avg_rewards': avg_rewards
    }


def train_grpo(
    env: CandyCrushEnv,
    episodes: int = 10000,
    group_size: int = 4,
    use_cnn: bool = False,
    save_dir: str = 'models',
    seed: int = 42
):
    """Train GRPO agent."""
    print(f"\n{'='*60}")
    print("Training GRPO Agent")
    print(f"{'='*60}\n")
    
    # Set seeds
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # Initialize agent
    state_dim = env.grid_size * env.grid_size + 2
    action_dim = env.action_space.n
    
    agent = GRPO(
        state_dim=state_dim,
        action_dim=action_dim,
        group_size=group_size,
        use_cnn=use_cnn,
        grid_size=env.grid_size,
        num_colors=env.num_colors,
        device='cpu'
    )
    
    # Training metrics
    episode_rewards = []
    episode_scores = []
    episode_lengths = []
    avg_rewards = []
    
    episode = 0
    updates = 0
    
    while episode < episodes:
        # Collect trajectory
        traj_states = []
        traj_actions = []
        traj_log_probs = []
        traj_rewards = []
        traj_values = []
        traj_terminals = []
        traj_masks = []
        
        obs, info = env.reset()
        state = flatten_observation(obs)
        done = False
        truncated = False
        episode_reward = 0
        episode_length = 0
        
        while not (done or truncated):
            # Get action mask
            action_mask = env.get_action_mask()
            
            # Select action
            action, log_prob, value = agent.select_action(state, action_mask)
            
            # Store trajectory data
            traj_states.append(state)
            traj_actions.append(action)
            traj_log_probs.append(log_prob)
            traj_values.append(value)
            traj_masks.append(action_mask)
            
            # Step environment
            next_obs, reward, done, truncated, info = env.step(action)
            next_state = flatten_observation(next_obs)
            
            traj_rewards.append(reward)
            traj_terminals.append(done or truncated)
            
            state = next_state
            episode_reward += reward
            episode_length += 1
        
        # Add trajectory to buffer
        agent.add_trajectory(
            traj_states,
            traj_actions,
            traj_log_probs,
            traj_rewards,
            traj_values,
            traj_terminals,
            traj_masks
        )
        
        # Episode finished
        episode += 1
        episode_rewards.append(episode_reward)
        episode_scores.append(obs['score'][0])
        episode_lengths.append(episode_length)
        
        # Calculate moving average
        if len(episode_rewards) >= 100:
            avg_reward = np.mean(episode_rewards[-100:])
            avg_rewards.append(avg_reward)
        else:
            avg_rewards.append(np.mean(episode_rewards))
        
        # Update when we have complete groups
        if agent.buffer.has_complete_groups():
            stats = agent.update()
            updates += 1
            if stats:
                print(f"Update {updates} (Episode {episode}) | "
                      f"Policy Loss: {stats['policy_loss']:.4f} | "
                      f"Value Loss: {stats['value_loss']:.4f} | "
                      f"Group Variance: {stats['group_variance']:.4f}")
        
        # Print progress
        if episode % 100 == 0:
            print(f"Episode {episode}/{episodes} | "
                  f"Avg Reward: {avg_rewards[-1]:.2f} | "
                  f"Avg Score: {np.mean(episode_scores[-100:]):.2f} | "
                  f"Avg Length: {np.mean(episode_lengths[-100:]):.2f}")
        
        # Save checkpoint
        if episode % 1000 == 0:
            os.makedirs(save_dir, exist_ok=True)
            agent.save(os.path.join(save_dir, f'grpo_episode_{episode}.pt'))
    
    # Final save
    os.makedirs(save_dir, exist_ok=True)
    agent.save(os.path.join(save_dir, 'grpo_final.pt'))
    
    return {
        'episode_rewards': episode_rewards,
        'episode_scores': episode_scores,
        'episode_lengths': episode_lengths,
        'avg_rewards': avg_rewards
    }


def train_dqn(
    env: CandyCrushEnv,
    episodes: int = 10000,
    use_cnn: bool = False,
    save_dir: str = 'models',
    seed: int = 42
):
    """Train DQN agent."""
    print(f"\n{'='*60}")
    print("Training DQN Agent")
    print(f"{'='*60}\n")
    
    # Set seeds
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # Initialize agent
    state_dim = env.grid_size * env.grid_size + 2
    action_dim = env.action_space.n
    
    agent = DQN(
        state_dim=state_dim,
        action_dim=action_dim,
        use_cnn=use_cnn,
        grid_size=env.grid_size,
        num_colors=env.num_colors,
        device='cpu'
    )
    
    # Training metrics
    episode_rewards = []
    episode_scores = []
    episode_lengths = []
    avg_rewards = []
    
    episode = 0
    
    while episode < episodes:
        obs, info = env.reset()
        state = flatten_observation(obs)
        done = False
        truncated = False
        episode_reward = 0
        episode_length = 0
        
        while not (done or truncated):
            # Get action mask
            action_mask = env.get_action_mask()
            
            # Select action
            action = agent.select_action(state, action_mask, training=True)
            
            # Step environment
            next_obs, reward, done, truncated, info = env.step(action)
            next_state = flatten_observation(next_obs)
            next_action_mask = env.get_action_mask()
            
            # Store transition
            agent.store_transition(
                state, action, reward, next_state, 
                done or truncated, action_mask, next_action_mask
            )
            
            # Update network
            stats = agent.update()
            
            state = next_state
            episode_reward += reward
            episode_length += 1
        
        # Episode finished
        episode += 1
        episode_rewards.append(episode_reward)
        episode_scores.append(obs['score'][0])
        episode_lengths.append(episode_length)
        
        # Calculate moving average
        if len(episode_rewards) >= 100:
            avg_reward = np.mean(episode_rewards[-100:])
            avg_rewards.append(avg_reward)
        else:
            avg_rewards.append(np.mean(episode_rewards))
        
        # Print progress
        if episode % 100 == 0:
            print(f"Episode {episode}/{episodes} | "
                  f"Avg Reward: {avg_rewards[-1]:.2f} | "
                  f"Avg Score: {np.mean(episode_scores[-100:]):.2f} | "
                  f"Epsilon: {agent.epsilon:.3f}")
        
        # Save checkpoint
        if episode % 1000 == 0:
            os.makedirs(save_dir, exist_ok=True)
            agent.save(os.path.join(save_dir, f'dqn_episode_{episode}.pt'))
    
    # Final save
    os.makedirs(save_dir, exist_ok=True)
    agent.save(os.path.join(save_dir, 'dqn_final.pt'))
    
    return {
        'episode_rewards': episode_rewards,
        'episode_scores': episode_scores,
        'episode_lengths': episode_lengths,
        'avg_rewards': avg_rewards
    }


def plot_results(results_dict: Dict, save_path: str = 'results'):
    """Plot training results for all algorithms."""
    os.makedirs(save_path, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Average rewards
    for algo, results in results_dict.items():
        axes[0, 0].plot(results['avg_rewards'], label=algo, alpha=0.7)
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Average Reward (100 episodes)')
    axes[0, 0].set_title('Learning Curve - Average Reward')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Episode scores
    for algo, results in results_dict.items():
        # Smooth with moving average
        scores = results['episode_scores']
        window = 100
        smoothed = [np.mean(scores[max(0, i-window):i+1]) for i in range(len(scores))]
        axes[0, 1].plot(smoothed, label=algo, alpha=0.7)
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Average Score')
    axes[0, 1].set_title('Game Score Over Time')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Episode lengths
    for algo, results in results_dict.items():
        lengths = results['episode_lengths']
        window = 100
        smoothed = [np.mean(lengths[max(0, i-window):i+1]) for i in range(len(lengths))]
        axes[1, 0].plot(smoothed, label=algo, alpha=0.7)
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Average Episode Length')
    axes[1, 0].set_title('Episode Length Over Time')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Final performance comparison
    final_rewards = []
    algo_names = []
    for algo, results in results_dict.items():
        final_rewards.append(np.mean(results['avg_rewards'][-100:]))
        algo_names.append(algo)
    
    axes[1, 1].bar(algo_names, final_rewards)
    axes[1, 1].set_ylabel('Average Reward (last 100 episodes)')
    axes[1, 1].set_title('Final Performance Comparison')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'training_comparison.png'), dpi=300, bbox_inches='tight')
    print(f"\nPlots saved to {save_path}/training_comparison.png")


def main():
    parser = argparse.ArgumentParser(description='Train Candy Crush RL agents')
    parser.add_argument('--algorithm', type=str, default='all', 
                       choices=['ppo', 'grpo', 'dqn', 'all'],
                       help='Algorithm to train')
    parser.add_argument('--episodes', type=int, default=10000,
                       help='Number of episodes to train')
    parser.add_argument('--grid-size', type=int, default=8,
                       help='Grid size')
    parser.add_argument('--num-colors', type=int, default=6,
                       help='Number of candy colors')
    parser.add_argument('--max-moves', type=int, default=30,
                       help='Maximum moves per episode')
    parser.add_argument('--use-cnn', action='store_true',
                       help='Use CNN architecture instead of MLP')
    parser.add_argument('--save-dir', type=str, default='models',
                       help='Directory to save models')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    args = parser.parse_args()
    
    # Create environment
    env = CandyCrushEnv(
        grid_size=args.grid_size,
        num_colors=args.num_colors,
        max_moves=args.max_moves
    )
    
    print(f"\n{'='*60}")
    print("Candy Crush RL Training")
    print(f"{'='*60}")
    print(f"Grid Size: {args.grid_size}x{args.grid_size}")
    print(f"Num Colors: {args.num_colors}")
    print(f"Max Moves: {args.max_moves}")
    print(f"State Dim: {args.grid_size * args.grid_size + 2}")
    print(f"Action Dim: {env.action_space.n}")
    print(f"Architecture: {'CNN' if args.use_cnn else 'MLP'}")
    print(f"{'='*60}\n")
    
    # Train algorithms
    results = {}
    
    if args.algorithm in ['ppo', 'all']:
        results['PPO'] = train_ppo(
            env, args.episodes, use_cnn=args.use_cnn, 
            save_dir=args.save_dir, seed=args.seed
        )
    
    if args.algorithm in ['grpo', 'all']:
        results['GRPO'] = train_grpo(
            env, args.episodes, use_cnn=args.use_cnn,
            save_dir=args.save_dir, seed=args.seed
        )
    
    if args.algorithm in ['dqn', 'all']:
        results['DQN'] = train_dqn(
            env, args.episodes, use_cnn=args.use_cnn,
            save_dir=args.save_dir, seed=args.seed
        )
    
    # Save results
    os.makedirs('results', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = f'results/training_results_{timestamp}.json'
    
    # Convert numpy arrays to lists for JSON serialization
    results_json = {}
    for algo, res in results.items():
        results_json[algo] = {
            key: [float(x) for x in val] if isinstance(val, (list, np.ndarray)) else val
            for key, val in res.items()
        }
    
    with open(results_file, 'w') as f:
        json.dump(results_json, f, indent=2)
    
    print(f"\nResults saved to {results_file}")
    
    # Plot results
    if len(results) > 0:
        plot_results(results)
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)


if __name__ == '__main__':
    main()
