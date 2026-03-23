"""
Quick Start Demo - Candy Crush RL
Demonstrates basic usage and a short training run
"""

import numpy as np
from candy_crush_env import CandyCrushEnv
from ppo_agent import PPO


def flatten_observation(obs):
    """Flatten dict observation to single array."""
    grid = obs['grid'].flatten()
    score = obs['score']
    moves = obs['moves_remaining']
    return np.concatenate([grid, score, moves])


def demo_environment():
    """Demonstrate environment mechanics."""
    print("\n" + "="*60)
    print("DEMO: Candy Crush Environment")
    print("="*60)
    
    env = CandyCrushEnv(
        grid_size=8,
        num_colors=6,
        max_moves=30,
        render_mode='human'
    )
    
    print("\nPlaying 3 episodes with random valid moves...\n")
    
    for episode in range(3):
        obs, info = env.reset(seed=episode)
        env.render()
        
        done = False
        truncated = False
        episode_reward = 0
        cascades_total = 0
        
        while not (done or truncated):
            # Get valid actions
            valid_actions = env.get_valid_actions()
            
            if len(valid_actions) == 0:
                print("No valid moves available!")
                break
            
            # Random valid action
            action = np.random.choice(valid_actions)
            
            # Step
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward
            cascades_total += info.get('cascades', 0)
            
            if reward > 0:  # Only render when we score
                env.render()
                if info.get('cascades', 0) > 0:
                    print(f"💥 {info['cascades']} cascade(s)! Reward: {reward:.0f}")
        
        print(f"\nEpisode {episode + 1} finished!")
        print(f"  Final Score: {obs['score'][0]:.0f}")
        print(f"  Total Reward: {episode_reward:.0f}")
        print(f"  Total Cascades: {cascades_total}")
        print(f"  Target Score: {env.target_score}")
        print(f"  Success: {'✓' if obs['score'][0] >= env.target_score else '✗'}")
        print()


def demo_training():
    """Demonstrate quick training run."""
    print("\n" + "="*60)
    print("DEMO: Quick Training Run (100 episodes)")
    print("="*60)
    
    # Create environment
    env = CandyCrushEnv(grid_size=6, num_colors=5, max_moves=20)
    
    # Create PPO agent
    state_dim = 6 * 6 + 2
    action_dim = env.action_space.n
    
    agent = PPO(
        state_dim=state_dim,
        action_dim=action_dim,
        use_cnn=False,
        device='cpu'
    )
    
    print(f"\nTraining PPO agent...")
    print(f"State dimension: {state_dim}")
    print(f"Action dimension: {action_dim}")
    print()
    
    episode_rewards = []
    episode_scores = []
    
    timestep = 0
    update_interval = 512
    
    for episode in range(100):
        obs, info = env.reset()
        state = flatten_observation(obs)
        done = False
        truncated = False
        episode_reward = 0
        
        while not (done or truncated):
            action_mask = env.get_action_mask()
            action = agent.select_action(state, action_mask, training=True)
            
            next_obs, reward, done, truncated, info = env.step(action)
            next_state = flatten_observation(next_obs)
            
            # Update buffer
            agent.buffer.rewards[-1] = reward
            agent.buffer.is_terminals[-1] = done or truncated
            
            state = next_state
            episode_reward += reward
            timestep += 1
            
            # Update policy
            if timestep % update_interval == 0:
                stats = agent.update()
                if stats:
                    print(f"  Update at timestep {timestep} - Loss: {stats['total_loss']:.4f}")
        
        episode_rewards.append(episode_reward)
        episode_scores.append(obs['score'][0])
        
        if (episode + 1) % 20 == 0:
            avg_reward = np.mean(episode_rewards[-20:])
            avg_score = np.mean(episode_scores[-20:])
            print(f"Episode {episode + 1}/100 - Avg Reward: {avg_reward:.2f}, Avg Score: {avg_score:.2f}")
    
    print(f"\nTraining completed!")
    print(f"Final average reward (last 20 episodes): {np.mean(episode_rewards[-20:]):.2f}")
    print(f"Final average score (last 20 episodes): {np.mean(episode_scores[-20:]):.2f}")
    
    # Save model
    agent.save('demo_model.pt')
    print(f"\nModel saved to demo_model.pt")


def demo_comparison():
    """Show comparison between random and trained policies."""
    print("\n" + "="*60)
    print("DEMO: Comparing Random vs. Trained Agent")
    print("="*60)
    
    env = CandyCrushEnv(grid_size=6, num_colors=5, max_moves=20)
    state_dim = 6 * 6 + 2
    action_dim = env.action_space.n
    
    # Train a quick agent
    print("\nQuick training (50 episodes)...")
    agent = PPO(state_dim=state_dim, action_dim=action_dim, device='cpu')
    
    for episode in range(50):
        obs, info = env.reset()
        state = flatten_observation(obs)
        done = False
        truncated = False
        
        while not (done or truncated):
            action_mask = env.get_action_mask()
            action = agent.select_action(state, action_mask, training=True)
            next_obs, reward, done, truncated, info = env.step(action)
            next_state = flatten_observation(next_obs)
            agent.buffer.rewards[-1] = reward
            agent.buffer.is_terminals[-1] = done or truncated
            state = next_state
        
        if episode % 16 == 0:
            agent.update()
    
    # Evaluate both
    print("\nEvaluating on 20 episodes...")
    
    # Random policy
    random_scores = []
    for episode in range(20):
        obs, info = env.reset(seed=episode)
        done = False
        truncated = False
        
        while not (done or truncated):
            valid_actions = env.get_valid_actions()
            if len(valid_actions) > 0:
                action = np.random.choice(valid_actions)
            else:
                break
            obs, reward, done, truncated, info = env.step(action)
        
        random_scores.append(obs['score'][0])
    
    # Trained policy
    trained_scores = []
    for episode in range(20):
        obs, info = env.reset(seed=episode)
        state = flatten_observation(obs)
        done = False
        truncated = False
        
        while not (done or truncated):
            action_mask = env.get_action_mask()
            action = agent.select_action(state, action_mask, training=False)
            obs, reward, done, truncated, info = env.step(action)
            state = flatten_observation(obs)
        
        trained_scores.append(obs['score'][0])
    
    print(f"\nResults:")
    print(f"  Random Policy:  {np.mean(random_scores):.2f} ± {np.std(random_scores):.2f}")
    print(f"  Trained Policy: {np.mean(trained_scores):.2f} ± {np.std(trained_scores):.2f}")
    print(f"  Improvement:    {np.mean(trained_scores) - np.mean(random_scores):.2f} ({((np.mean(trained_scores) / np.mean(random_scores) - 1) * 100):.1f}%)")


def main():
    """Run all demos."""
    print("\n" + "="*60)
    print("CANDY CRUSH RL - QUICK START DEMO")
    print("="*60)
    
    print("\nThis demo will show you:")
    print("1. How the Candy Crush environment works")
    print("2. A quick training run with PPO")
    print("3. Comparison between random and trained policies")
    print()
    
    try:
        # Demo 1: Environment
        demo_environment()
        
        # Demo 2: Training
        demo_training()
        
        # Demo 3: Comparison
        demo_comparison()
        
        print("\n" + "="*60)
        print("DEMO COMPLETE!")
        print("="*60)
        print("\nNext steps:")
        print("1. Run 'python test.py' to verify all components")
        print("2. Run 'python train.py --algorithm all --episodes 10000' for full training")
        print("3. Run 'python evaluate.py' to evaluate trained models")
        print("\nSee README.md for detailed documentation.")
        
    except Exception as e:
        print(f"\n❌ Demo failed with error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
