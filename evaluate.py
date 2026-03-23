"""
Evaluation script for trained Candy Crush RL agents
Comprehensive metrics and statistical analysis
"""

import numpy as np
import torch
import argparse
import os
import json
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
from scipy import stats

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


def evaluate_agent(
    agent,
    env: CandyCrushEnv,
    num_episodes: int = 100,
    seeds: List[int] = None,
    render: bool = False
) -> Dict:
    """
    Evaluate agent performance.
    
    Args:
        agent: Trained agent
        env: Environment
        num_episodes: Number of evaluation episodes
        seeds: List of random seeds for reproducibility
        render: Whether to render episodes
        
    Returns:
        Dictionary of evaluation metrics
    """
    if seeds is None:
        seeds = list(range(num_episodes))
    
    episode_rewards = []
    episode_scores = []
    episode_lengths = []
    success_count = 0
    valid_move_ratios = []
    cascade_counts = []
    scores_per_move = []
    
    for i, seed in enumerate(seeds[:num_episodes]):
        obs, info = env.reset(seed=seed)
        state = flatten_observation(obs)
        done = False
        truncated = False
        episode_reward = 0
        episode_length = 0
        valid_moves = 0
        total_cascades = 0
        
        while not (done or truncated):
            # Get action mask
            action_mask = env.get_action_mask()
            
            # Select action (no exploration)
            if isinstance(agent, (PPO, GRPO)):
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                mask_tensor = torch.FloatTensor(action_mask).unsqueeze(0)
                with torch.no_grad():
                    action_probs, _ = agent.policy_old.forward(state_tensor, mask_tensor)
                    action = action_probs.argmax(dim=1).item()
            else:  # DQN
                action = agent.select_action(state, action_mask, training=False)
            
            # Step environment
            next_obs, reward, done, truncated, info = env.step(action)
            next_state = flatten_observation(next_obs)
            
            # Track metrics
            if info['valid_move']:
                valid_moves += 1
            if 'cascades' in info:
                total_cascades += info['cascades']
            
            state = next_state
            episode_reward += reward
            episode_length += 1
            
            if render:
                env.render()
        
        # Episode metrics
        episode_rewards.append(episode_reward)
        episode_scores.append(obs['score'][0])
        episode_lengths.append(episode_length)
        
        if obs['score'][0] >= env.target_score:
            success_count += 1
        
        valid_move_ratio = valid_moves / episode_length if episode_length > 0 else 0
        valid_move_ratios.append(valid_move_ratio)
        
        cascade_counts.append(total_cascades)
        
        score_per_move = obs['score'][0] / episode_length if episode_length > 0 else 0
        scores_per_move.append(score_per_move)
    
    # Compute statistics
    results = {
        'episode_rewards': episode_rewards,
        'episode_scores': episode_scores,
        'episode_lengths': episode_lengths,
        'valid_move_ratios': valid_move_ratios,
        'cascade_counts': cascade_counts,
        'scores_per_move': scores_per_move,
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'mean_score': np.mean(episode_scores),
        'std_score': np.std(episode_scores),
        'mean_length': np.mean(episode_lengths),
        'std_length': np.std(episode_lengths),
        'success_rate': success_count / num_episodes,
        'mean_valid_move_ratio': np.mean(valid_move_ratios),
        'mean_cascades': np.mean(cascade_counts),
        'mean_score_per_move': np.mean(scores_per_move),
        'median_score': np.median(episode_scores),
        'max_score': np.max(episode_scores),
        'min_score': np.min(episode_scores)
    }
    
    return results


def evaluate_random_baseline(
    env: CandyCrushEnv,
    num_episodes: int = 100,
    seeds: List[int] = None
) -> Dict:
    """Evaluate random policy as baseline."""
    if seeds is None:
        seeds = list(range(num_episodes))
    
    episode_rewards = []
    episode_scores = []
    episode_lengths = []
    valid_move_ratios = []
    
    for seed in seeds[:num_episodes]:
        obs, info = env.reset(seed=seed)
        done = False
        truncated = False
        episode_reward = 0
        episode_length = 0
        valid_moves = 0
        
        while not (done or truncated):
            # Random valid action
            valid_actions = env.get_valid_actions()
            if len(valid_actions) > 0:
                action = np.random.choice(valid_actions)
            else:
                action = np.random.randint(0, env.action_space.n)
            
            next_obs, reward, done, truncated, info = env.step(action)
            
            if info['valid_move']:
                valid_moves += 1
            
            episode_reward += reward
            episode_length += 1
        
        episode_rewards.append(episode_reward)
        episode_scores.append(obs['score'][0])
        episode_lengths.append(episode_length)
        
        valid_move_ratio = valid_moves / episode_length if episode_length > 0 else 0
        valid_move_ratios.append(valid_move_ratio)
    
    return {
        'episode_rewards': episode_rewards,
        'episode_scores': episode_scores,
        'episode_lengths': episode_lengths,
        'valid_move_ratios': valid_move_ratios,
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'mean_score': np.mean(episode_scores),
        'std_score': np.std(episode_scores),
        'mean_valid_move_ratio': np.mean(valid_move_ratios)
    }


def statistical_comparison(results_dict: Dict) -> Dict:
    """
    Perform statistical tests to compare algorithms.
    
    Returns:
        Dictionary of statistical test results
    """
    algorithms = list(results_dict.keys())
    
    if len(algorithms) < 2:
        return {}
    
    # Pairwise t-tests on scores
    comparisons = {}
    
    for i in range(len(algorithms)):
        for j in range(i + 1, len(algorithms)):
            algo1 = algorithms[i]
            algo2 = algorithms[j]
            
            scores1 = results_dict[algo1]['episode_scores']
            scores2 = results_dict[algo2]['episode_scores']
            
            # Two-sample t-test
            t_stat, p_value = stats.ttest_ind(scores1, scores2)
            
            # Effect size (Cohen's d)
            pooled_std = np.sqrt((np.std(scores1)**2 + np.std(scores2)**2) / 2)
            cohens_d = (np.mean(scores1) - np.mean(scores2)) / pooled_std if pooled_std > 0 else 0
            
            comparisons[f"{algo1} vs {algo2}"] = {
                't_statistic': t_stat,
                'p_value': p_value,
                'cohens_d': cohens_d,
                'significant': p_value < 0.05,
                'mean_diff': np.mean(scores1) - np.mean(scores2)
            }
    
    return comparisons


def plot_evaluation_results(results_dict: Dict, save_path: str = 'results'):
    """Create comprehensive evaluation visualizations."""
    os.makedirs(save_path, exist_ok=True)
    
    fig = plt.figure(figsize=(20, 12))
    
    # 1. Score distributions
    ax1 = plt.subplot(2, 3, 1)
    for algo, results in results_dict.items():
        ax1.hist(results['episode_scores'], bins=30, alpha=0.5, label=algo)
    ax1.set_xlabel('Episode Score')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Score Distribution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Box plot comparison
    ax2 = plt.subplot(2, 3, 2)
    score_data = [results['episode_scores'] for results in results_dict.values()]
    ax2.boxplot(score_data, labels=list(results_dict.keys()))
    ax2.set_ylabel('Episode Score')
    ax2.set_title('Score Comparison (Boxplot)')
    ax2.grid(True, alpha=0.3)
    
    # 3. Score per move
    ax3 = plt.subplot(2, 3, 3)
    score_per_move_means = [results['mean_score_per_move'] for results in results_dict.values()]
    score_per_move_stds = [np.std(results['scores_per_move']) for results in results_dict.values()]
    x_pos = np.arange(len(results_dict))
    ax3.bar(x_pos, score_per_move_means, yerr=score_per_move_stds, capsize=5)
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(list(results_dict.keys()))
    ax3.set_ylabel('Score per Move')
    ax3.set_title('Efficiency: Score per Move')
    ax3.grid(True, alpha=0.3)
    
    # 4. Success rate
    ax4 = plt.subplot(2, 3, 4)
    success_rates = [results.get('success_rate', 0) for results in results_dict.values()]
    ax4.bar(list(results_dict.keys()), success_rates)
    ax4.set_ylabel('Success Rate')
    ax4.set_title('Level Completion Success Rate')
    ax4.set_ylim([0, 1])
    ax4.grid(True, alpha=0.3)
    
    # 5. Valid move ratio
    ax5 = plt.subplot(2, 3, 5)
    valid_ratios = [results['mean_valid_move_ratio'] for results in results_dict.values()]
    ax5.bar(list(results_dict.keys()), valid_ratios)
    ax5.set_ylabel('Valid Move Ratio')
    ax5.set_title('Valid Move Rate')
    ax5.set_ylim([0, 1])
    ax5.grid(True, alpha=0.3)
    
    # 6. Mean cascades
    ax6 = plt.subplot(2, 3, 6)
    if all('mean_cascades' in results for results in results_dict.values()):
        cascade_means = [results['mean_cascades'] for results in results_dict.values()]
        ax6.bar(list(results_dict.keys()), cascade_means)
        ax6.set_ylabel('Average Cascades per Episode')
        ax6.set_title('Cascade Efficiency')
        ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'evaluation_results.png'), dpi=300, bbox_inches='tight')
    print(f"\nEvaluation plots saved to {save_path}/evaluation_results.png")


def print_summary_table(results_dict: Dict):
    """Print formatted summary table."""
    print("\n" + "="*100)
    print("EVALUATION SUMMARY")
    print("="*100)
    print(f"{'Algorithm':<15} {'Mean Score':<12} {'Std Score':<12} {'Success Rate':<15} "
          f"{'Score/Move':<12} {'Valid Moves':<12}")
    print("-"*100)
    
    for algo, results in results_dict.items():
        print(f"{algo:<15} "
              f"{results['mean_score']:<12.2f} "
              f"{results['std_score']:<12.2f} "
              f"{results.get('success_rate', 0):<15.2%} "
              f"{results['mean_score_per_move']:<12.2f} "
              f"{results['mean_valid_move_ratio']:<12.2%}")
    
    print("="*100)


def main():
    parser = argparse.ArgumentParser(description='Evaluate Candy Crush RL agents')
    parser.add_argument('--models-dir', type=str, default='models',
                       help='Directory containing trained models')
    parser.add_argument('--episodes', type=int, default=100,
                       help='Number of evaluation episodes')
    parser.add_argument('--grid-size', type=int, default=8,
                       help='Grid size')
    parser.add_argument('--num-colors', type=int, default=6,
                       help='Number of candy colors')
    parser.add_argument('--max-moves', type=int, default=30,
                       help='Maximum moves per episode')
    parser.add_argument('--use-cnn', action='store_true',
                       help='Use CNN architecture')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for evaluation')
    parser.add_argument('--render', action='store_true',
                       help='Render episodes')
    
    args = parser.parse_args()
    
    # Create environment
    env = CandyCrushEnv(
        grid_size=args.grid_size,
        num_colors=args.num_colors,
        max_moves=args.max_moves
    )
    
    state_dim = args.grid_size * args.grid_size + 2
    action_dim = env.action_space.n
    
    # Generate evaluation seeds
    np.random.seed(args.seed)
    eval_seeds = list(range(args.episodes))
    
    results = {}
    
    # Evaluate PPO
    ppo_path = os.path.join(args.models_dir, 'ppo_final.pt')
    if os.path.exists(ppo_path):
        print("\nEvaluating PPO...")
        ppo_agent = PPO(
            state_dim=state_dim,
            action_dim=action_dim,
            use_cnn=args.use_cnn,
            grid_size=args.grid_size,
            num_colors=args.num_colors
        )
        ppo_agent.load(ppo_path)
        results['PPO'] = evaluate_agent(ppo_agent, env, args.episodes, eval_seeds, args.render)
    
    # Evaluate GRPO
    grpo_path = os.path.join(args.models_dir, 'grpo_final.pt')
    if os.path.exists(grpo_path):
        print("\nEvaluating GRPO...")
        grpo_agent = GRPO(
            state_dim=state_dim,
            action_dim=action_dim,
            use_cnn=args.use_cnn,
            grid_size=args.grid_size,
            num_colors=args.num_colors
        )
        grpo_agent.load(grpo_path)
        results['GRPO'] = evaluate_agent(grpo_agent, env, args.episodes, eval_seeds, args.render)
    
    # Evaluate DQN
    dqn_path = os.path.join(args.models_dir, 'dqn_final.pt')
    if os.path.exists(dqn_path):
        print("\nEvaluating DQN...")
        dqn_agent = DQN(
            state_dim=state_dim,
            action_dim=action_dim,
            use_cnn=args.use_cnn,
            grid_size=args.grid_size,
            num_colors=args.num_colors
        )
        dqn_agent.load(dqn_path)
        results['DQN'] = evaluate_agent(dqn_agent, env, args.episodes, eval_seeds, args.render)
    
    # Evaluate random baseline
    print("\nEvaluating Random Baseline...")
    results['Random'] = evaluate_random_baseline(env, args.episodes, eval_seeds)
    
    # Print summary
    print_summary_table(results)
    
    # Statistical comparison
    if len(results) > 1:
        print("\n" + "="*100)
        print("STATISTICAL COMPARISONS")
        print("="*100)
        comparisons = statistical_comparison(results)
        for comparison, stats in comparisons.items():
            print(f"\n{comparison}:")
            print(f"  Mean Difference: {stats['mean_diff']:.2f}")
            print(f"  T-statistic: {stats['t_statistic']:.4f}")
            print(f"  P-value: {stats['p_value']:.4f}")
            print(f"  Cohen's d: {stats['cohens_d']:.4f}")
            print(f"  Significant (p < 0.05): {stats['significant']}")
    
    # Save results
    os.makedirs('results', exist_ok=True)
    results_file = 'results/evaluation_results.json'
    
    # Convert for JSON
    results_json = {}
    for algo, res in results.items():
        results_json[algo] = {
            key: [float(x) for x in val] if isinstance(val, (list, np.ndarray)) else float(val) if isinstance(val, (np.floating, np.integer)) else val
            for key, val in res.items()
        }
    
    with open(results_file, 'w') as f:
        json.dump(results_json, f, indent=2)
    
    print(f"\nResults saved to {results_file}")
    
    # Plot results
    plot_evaluation_results(results)
    
    print("\n" + "="*100)
    print("Evaluation Complete!")
    print("="*100)


if __name__ == '__main__':
    main()
