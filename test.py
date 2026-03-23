"""
Test script to verify environment and agent implementations
"""

import numpy as np
import torch
from candy_crush_env import CandyCrushEnv
from ppo_agent import PPO
from grpo_agent import GRPO
from dqn_agent import DQN


def test_environment():
    """Test basic environment functionality."""
    print("\n" + "="*60)
    print("Testing Candy Crush Environment")
    print("="*60)
    
    env = CandyCrushEnv(grid_size=8, num_colors=6, max_moves=30)
    
    # Test reset
    obs, info = env.reset(seed=42)
    print(f"✓ Environment reset successful")
    print(f"  Grid shape: {obs['grid'].shape}")
    print(f"  Initial score: {obs['score'][0]}")
    print(f"  Moves remaining: {obs['moves_remaining'][0]}")
    
    # Test action space
    print(f"✓ Action space: {env.action_space.n} actions")
    
    # Test valid actions
    valid_actions = env.get_valid_actions()
    print(f"✓ Valid actions at start: {len(valid_actions)}")
    
    # Test a few steps
    for i in range(5):
        if len(valid_actions) > 0:
            action = np.random.choice(valid_actions)
            obs, reward, done, truncated, info = env.step(action)
            print(f"  Step {i+1}: Action {action}, Reward {reward:.2f}, "
                  f"Valid: {info['valid_move']}, Cascades: {info.get('cascades', 0)}")
            valid_actions = env.get_valid_actions()
        else:
            break
    
    print(f"✓ Environment step function working correctly")
    print(f"  Final score: {obs['score'][0]}")
    
    return True


def test_ppo_agent():
    """Test PPO agent initialization and basic operations."""
    print("\n" + "="*60)
    print("Testing PPO Agent")
    print("="*60)
    
    state_dim = 8 * 8 + 2
    action_dim = 112
    
    # Test MLP version
    agent = PPO(
        state_dim=state_dim,
        action_dim=action_dim,
        use_cnn=False,
        device='cpu'
    )
    print(f"✓ PPO agent (MLP) created successfully")
    
    # Test action selection
    dummy_state = np.random.randn(state_dim)
    dummy_mask = np.ones(action_dim)
    action = agent.select_action(dummy_state, dummy_mask, training=False)
    print(f"✓ Action selection working: selected action {action}")
    
    # Test CNN version
    agent_cnn = PPO(
        state_dim=state_dim,
        action_dim=action_dim,
        use_cnn=True,
        grid_size=8,
        num_colors=6,
        device='cpu'
    )
    print(f"✓ PPO agent (CNN) created successfully")
    
    return True


def test_grpo_agent():
    """Test GRPO agent initialization and basic operations."""
    print("\n" + "="*60)
    print("Testing GRPO Agent")
    print("="*60)
    
    state_dim = 8 * 8 + 2
    action_dim = 112
    
    agent = GRPO(
        state_dim=state_dim,
        action_dim=action_dim,
        group_size=4,
        use_cnn=False,
        device='cpu'
    )
    print(f"✓ GRPO agent created successfully")
    
    # Test action selection
    dummy_state = np.random.randn(state_dim)
    dummy_mask = np.ones(action_dim)
    action, log_prob, value = agent.select_action(dummy_state, dummy_mask)
    print(f"✓ Action selection working: action {action}, log_prob {log_prob:.4f}, value {value:.4f}")
    
    return True


def test_dqn_agent():
    """Test DQN agent initialization and basic operations."""
    print("\n" + "="*60)
    print("Testing DQN Agent")
    print("="*60)
    
    state_dim = 8 * 8 + 2
    action_dim = 112
    
    agent = DQN(
        state_dim=state_dim,
        action_dim=action_dim,
        use_cnn=False,
        device='cpu'
    )
    print(f"✓ DQN agent created successfully")
    
    # Test action selection
    dummy_state = np.random.randn(state_dim)
    dummy_mask = np.ones(action_dim)
    action = agent.select_action(dummy_state, dummy_mask, training=False)
    print(f"✓ Action selection working: selected action {action}")
    
    # Test experience storage
    agent.store_transition(dummy_state, action, 1.0, dummy_state, False, dummy_mask, dummy_mask)
    print(f"✓ Replay buffer working: {len(agent.replay_buffer)} transitions stored")
    
    return True


def test_training_loop():
    """Test a mini training loop."""
    print("\n" + "="*60)
    print("Testing Mini Training Loop (10 episodes)")
    print("="*60)
    
    env = CandyCrushEnv(grid_size=6, num_colors=5, max_moves=20)
    state_dim = 6 * 6 + 2
    action_dim = env.action_space.n
    
    agent = PPO(
        state_dim=state_dim,
        action_dim=action_dim,
        use_cnn=False,
        device='cpu'
    )
    
    def flatten_obs(obs):
        return np.concatenate([obs['grid'].flatten(), obs['score'], obs['moves_remaining']])
    
    total_rewards = []
    
    for episode in range(10):
        obs, info = env.reset(seed=episode)
        state = flatten_obs(obs)
        done = False
        truncated = False
        episode_reward = 0
        steps = 0
        
        while not (done or truncated) and steps < 50:
            action_mask = env.get_action_mask()
            action = agent.select_action(state, action_mask, training=True)
            
            next_obs, reward, done, truncated, info = env.step(action)
            next_state = flatten_obs(next_obs)
            
            agent.buffer.rewards[-1] = reward
            agent.buffer.is_terminals[-1] = done or truncated
            
            state = next_state
            episode_reward += reward
            steps += 1
        
        total_rewards.append(episode_reward)
        
        if episode % 5 == 0:
            # Perform update
            if len(agent.buffer.states) > 32:
                stats = agent.update()
                print(f"  Episode {episode}: Reward {episode_reward:.2f}, Steps {steps}")
    
    print(f"✓ Training loop completed successfully")
    print(f"  Average reward: {np.mean(total_rewards):.2f}")
    print(f"  Max reward: {np.max(total_rewards):.2f}")
    
    return True


def test_save_load():
    """Test model saving and loading."""
    print("\n" + "="*60)
    print("Testing Model Save/Load")
    print("="*60)
    
    import os
    import tempfile
    
    state_dim = 64 + 2
    action_dim = 112
    
    # Create temporary directory
    with tempfile.TemporaryDirectory() as tmpdir:
        # Test PPO
        agent_ppo = PPO(state_dim=state_dim, action_dim=action_dim, device='cpu')
        save_path = os.path.join(tmpdir, 'test_ppo.pt')
        agent_ppo.save(save_path)
        print(f"✓ PPO model saved")
        
        agent_ppo_loaded = PPO(state_dim=state_dim, action_dim=action_dim, device='cpu')
        agent_ppo_loaded.load(save_path)
        print(f"✓ PPO model loaded")
        
        # Test DQN
        agent_dqn = DQN(state_dim=state_dim, action_dim=action_dim, device='cpu')
        save_path = os.path.join(tmpdir, 'test_dqn.pt')
        agent_dqn.save(save_path)
        print(f"✓ DQN model saved")
        
        agent_dqn_loaded = DQN(state_dim=state_dim, action_dim=action_dim, device='cpu')
        agent_dqn_loaded.load(save_path)
        print(f"✓ DQN model loaded")
    
    return True


def run_all_tests():
    """Run all tests."""
    print("\n" + "="*60)
    print("CANDY CRUSH RL - TEST SUITE")
    print("="*60)
    
    tests = [
        ("Environment", test_environment),
        ("PPO Agent", test_ppo_agent),
        ("GRPO Agent", test_grpo_agent),
        ("DQN Agent", test_dqn_agent),
        ("Training Loop", test_training_loop),
        ("Save/Load", test_save_load)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, "PASS" if result else "FAIL"))
        except Exception as e:
            print(f"\n✗ Test '{test_name}' failed with error: {str(e)}")
            results.append((test_name, "FAIL"))
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    for test_name, status in results:
        symbol = "✓" if status == "PASS" else "✗"
        print(f"{symbol} {test_name}: {status}")
    
    passed = sum(1 for _, status in results if status == "PASS")
    total = len(results)
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! The implementation is ready to use.")
    else:
        print("\n⚠️  Some tests failed. Please review the errors above.")
    
    return passed == total


if __name__ == '__main__':
    success = run_all_tests()
    exit(0 if success else 1)
