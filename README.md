# Learning Optimal Strategies in Stochastic Grid-Based Puzzles via Policy Optimization

**Authors:** Ananya Singla, Arnav Mehta, Mohil Ahuja, Vaibhav Dabas  
**Course:** Reinforcement Learning Project  
**Institution:** Plaksha University

## Project Overview

This project implements and compares multiple reinforcement learning algorithms to learn optimal strategies in a Candy Crush-style match-3 puzzle game. The environment features:

- **Stochastic Dynamics**: Random tile generation and cascade effects
- **Delayed Rewards**: Chain reactions from cascades create long-term reward dependencies
- **Large State Space**: ~6^64 possible states for an 8×8 grid
- **Limited Action Budget**: Finite moves per episode

We compare three distinct RL approaches:
1. **PPO (Proximal Policy Optimization)** - Baseline on-policy method
2. **GRPO (Group Relative Policy Optimization)** - Novel variant using relative advantages within trajectory groups
3. **DQN (Deep Q-Network)** - Classic off-policy method for comparison

## Key Features

✅ **CPU-Optimized**: All implementations designed to run on standard laptops  
✅ **Gymnasium Compatible**: Custom environment following OpenAI Gym API  
✅ **Comprehensive Evaluation**: Statistical analysis, ablation studies, and visualizations  
✅ **Modular Design**: Easy to extend with new algorithms or environment variants  
✅ **Action Masking**: Handles invalid moves intelligently  

## Installation

### Requirements
- Python 3.8+
- PyTorch 2.0+
- NumPy, Gymnasium, Matplotlib, SciPy

### Setup

```bash
# Clone or download the project
cd candy-crush-rl

# Install dependencies
pip install -r requirements.txt
```

## Project Structure

```
candy-crush-rl/
├── candy_crush_env.py      # Gymnasium environment implementation
├── ppo_agent.py             # PPO algorithm
├── grpo_agent.py            # GRPO algorithm
├── dqn_agent.py             # DQN algorithm
├── train.py                 # Main training script
├── evaluate.py              # Evaluation and comparison script
├── requirements.txt         # Python dependencies
├── README.md                # This file
├── models/                  # Saved model checkpoints (generated)
└── results/                 # Training logs and plots (generated)
```

## Environment Details

### State Space
- **Grid**: N×N grid with C candy types (default: 8×8, 6 colors)
- **Score**: Current accumulated score
- **Moves Remaining**: Number of moves left in episode

### Action Space
- **Swaps**: Adjacent tile swaps (horizontal and vertical)
- **Total Actions**: 2 × N × (N-1) = 112 actions for 8×8 grid
- **Invalid Actions**: Penalized but permitted (allows learning)

### Reward Structure
1. **Immediate Reward**: Points from initial matches (10 per candy)
2. **Cascade Bonuses**: Multiplier increases with chain depth (1.5× per cascade)
3. **Invalid Move Penalty**: -1 for swaps that don't create matches

### Game Mechanics
- Match 3+ candies horizontally or vertically
- Gravity fills empty spaces with new random candies
- Cascades continue until no more matches
- Episode ends when moves exhausted or target score reached

## Usage

### Training

Train all algorithms (recommended for full comparison):

```bash
python train.py --algorithm all --episodes 10000
```

Train specific algorithm:

```bash
# PPO only
python train.py --algorithm ppo --episodes 10000

# GRPO only
python train.py --algorithm grpo --episodes 10000

# DQN only
python train.py --algorithm dqn --episodes 10000
```

### Configuration Options

```bash
python train.py \
    --algorithm all \           # Algorithm: ppo, grpo, dqn, all
    --episodes 10000 \          # Number of training episodes
    --grid-size 8 \             # Grid dimensions (NxN)
    --num-colors 6 \            # Number of candy types
    --max-moves 30 \            # Moves per episode
    --use-cnn \                 # Use CNN instead of MLP (optional)
    --save-dir models \         # Model save directory
    --seed 42                   # Random seed
```

### Evaluation

Evaluate trained models:

```bash
python evaluate.py \
    --models-dir models \       # Directory with trained models
    --episodes 100 \            # Evaluation episodes
    --grid-size 8 \
    --num-colors 6 \
    --max-moves 30
```

This will generate:
- Comprehensive performance metrics
- Statistical comparisons (t-tests, effect sizes)
- Visualization plots
- JSON results file

## Algorithm Details

### PPO (Proximal Policy Optimization)

**Key Features:**
- Clipped surrogate objective for stable updates
- Generalized Advantage Estimation (GAE)
- Shared actor-critic network
- Entropy bonus for exploration

**Hyperparameters:**
- Learning rate: 3e-4
- Discount factor (γ): 0.99
- GAE lambda (λ): 0.95
- Clip epsilon (ε): 0.2
- PPO epochs: 4
- Mini-batch size: 64

### GRPO (Group Relative Policy Optimization)

**Innovation:**
- Advantages computed relative to group mean instead of absolute returns
- Reduces variance from high-reward cascade events
- Groups trajectories (default: 4 per group)
- Better credit assignment in stochastic environments

**Why GRPO for Candy Crush:**
- Cascades create high-variance rewards
- Relative comparisons help distinguish skill from luck
- Group statistics provide stable learning signal

### DQN (Deep Q-Network)

**Features:**
- Experience replay buffer
- Target network for stability
- Epsilon-greedy exploration
- Action masking for invalid moves

**Hyperparameters:**
- Learning rate: 1e-3
- Epsilon decay: 0.995
- Buffer capacity: 100,000
- Target update frequency: 1,000 steps

## Evaluation Metrics

Our comprehensive evaluation includes:

### Performance Metrics
- **Average Score**: Mean final score across episodes
- **Score per Move**: Efficiency metric
- **Success Rate**: Percentage reaching target score
- **Episode Length**: Average moves used
- **Valid Move Ratio**: Percentage of legal swaps

### Learning Metrics
- **Convergence Speed**: Episodes to stable performance
- **Variance**: Standard deviation across seeds
- **Sample Efficiency**: Performance vs. training steps

### Statistical Analysis
- **T-tests**: Pairwise comparisons between algorithms
- **Effect Size (Cohen's d)**: Magnitude of differences
- **Confidence Intervals**: Performance ranges

## Expected Results

Based on our hypothesis:

### PPO (Baseline)
- **Strengths**: Stable learning, good exploration
- **Weaknesses**: May struggle with cascade variance

### GRPO (Hypothesis: Best)
- **Strengths**: Better handles stochastic rewards, lower variance
- **Expected**: 10-15% improvement over PPO in score

### DQN (Comparison)
- **Strengths**: Sample efficient in some domains
- **Expected**: Competitive but slower convergence

### Random Baseline
- **Purpose**: Sanity check and lower bound
- **Expected**: ~50-100 average score

## Ablation Studies

Suggested experiments:

1. **Architecture**: MLP vs. CNN
2. **Grid Size**: 6×6 vs. 8×8 vs. 10×10
3. **Cascade Multiplier**: Impact of reward scaling
4. **Group Size (GRPO)**: 2 vs. 4 vs. 8 trajectories

## Computational Requirements

### Training Time (Estimates for 10,000 episodes)
- **PPO**: ~2-4 hours on CPU
- **GRPO**: ~3-5 hours on CPU
- **DQN**: ~2-3 hours on CPU

### Memory Requirements
- **RAM**: ~2-4 GB
- **Disk**: ~100 MB for models

### Recommendations
- Use CPU for all training (GPU not necessary)
- Run overnight for full 10,000 episodes
- Use smaller episode counts (1,000-2,000) for testing

## Reproducing Results

For exact reproduction:

```bash
# Train with fixed seed
python train.py --algorithm all --episodes 10000 --seed 42

# Evaluate with same seed
python evaluate.py --episodes 100 --seed 42

# Results will be in results/ directory
```

## Customization

### Modify Environment

Edit `candy_crush_env.py`:
```python
env = CandyCrushEnv(
    grid_size=10,              # Larger grid
    num_colors=8,              # More candy types
    max_moves=40,              # More moves
    target_score=1000,         # Higher target
    cascade_multiplier=2.0     # Stronger cascade rewards
)
```

### Add New Algorithm

1. Create new agent file (e.g., `a2c_agent.py`)
2. Implement `select_action()`, `update()`, `save()`, `load()`
3. Add to `train.py` and `evaluate.py`

### Modify Network Architecture

In agent files, adjust `ActorCritic` or `QNetwork`:
```python
hidden_dims=[512, 512, 256]  # Larger network
use_cnn=True                  # Enable CNN
```

## Visualizations

Generated plots include:

1. **Learning Curves**: Average reward over episodes
2. **Score Distribution**: Histogram comparison
3. **Box Plots**: Statistical spread visualization
4. **Bar Charts**: Score per move, success rate, valid moves
5. **Training Metrics**: Loss curves, entropy, value estimates

## Troubleshooting

### Common Issues

**Low scores across all algorithms:**
- Check environment reward structure
- Verify cascade implementation
- Ensure action masking works correctly

**Training instability:**
- Reduce learning rate
- Increase mini-batch size
- Adjust clip epsilon (PPO)

**Slow training:**
- Reduce grid size for testing
- Use fewer episodes
- Ensure CPU optimization

**Memory issues:**
- Reduce replay buffer size (DQN)
- Decrease batch size
- Clear checkpoints periodically

## Citation

If you use this code for your research, please cite:

```bibtex
@project{candycrushrl2024,
  title={Learning Optimal Strategies in Stochastic Grid-Based Puzzles via Policy Optimization},
  author={Singla, Ananya and Mehta, Arnav and Ahuja, Mohil and Dabas, Vaibhav},
  year={2024},
  institution={Plaksha University}
}
```

## References

1. Schulman et al., "Proximal Policy Optimization Algorithms", arXiv:1707.06347, 2017
2. Mnih et al., "Human-level control through deep reinforcement learning", Nature, 2015
3. Sutton & Barto, "Reinforcement Learning: An Introduction", MIT Press, 2018
4. [Candy Crush RL Repository](https://github.com/karan1149/candy-crush-rl)

## Future Work

Potential extensions:
- **Special Tiles**: Striped candies, wrapped candies, color bombs
- **Objectives**: Specific tile clearing, ingredient collection
- **Multi-Task**: Train on multiple level types
- **Human Comparison**: Interactive play interface
- **Transfer Learning**: Test generalization across grid sizes
- **Curriculum Learning**: Progressive difficulty

## License

This project is for educational purposes. Candy Crush is a trademark of King.com Ltd.

## Contact

For questions or collaboration:
- Ananya Singla: ananya.singla.ug23@plaksha.edu.in
- Arnav Mehta: arnav.mehta.ug23@plaksha.edu.in
- Mohil Ahuja: mohil.ahuja.ug23@plaksha.edu.in
- Vaibhav Dabas: vaibhav.dabas.ug23@plaksha.edu.in

---

**Good luck with your experiments! 🍬🎮**
