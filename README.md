# 🤖 Roomba RL: Autonomous Vacuum Cleaning via Q-Learning & Reward Shaping

A high-performance, CPU-optimized Reinforcement Learning project that trains an autonomous Roomba robot to navigate, avoid obstacles, manage its battery, and clean rooms efficiently using **Tabular Q-Learning** and **Reward Shaping**.

---

## 📌 Project Overview

This project formulates the Roomba vacuum cleaner problem as a **Markov Decision Process (MDP)** and trains an RL agent from scratch. In just **~2 minutes on a standard CPU**, the agent learns from zero knowledge to achieve **>95% cleaning coverage** across complex multi-room apartment layouts with zero wall collisions.

### Key Highlights
- **⚡ 100% CPU-Native & Blazing Fast**: Trains at **~7,000 steps/second** without needing a GPU.
- **🧠 Compact Feature-Based State Abstraction**: Solves the exponential state explosion of 2D grid worlds ($2^{300} \rightarrow 3,621$ active states).
- **🔬 Reward Shaping Experimentation Suite**: Compare 4 distinct reward profiles (`Balanced`, `Speed-Focused`, `Safety-First`, `Sparse-Rewards`) to study agent behavioral trade-offs.
- **🎮 Interactive Pygame Visualizer**: Watch the trained bot in action with **Live Q-Value Telemetry** displaying its decision-making probabilities in real time.

---

## 📊 Benchmark & Reward Shaping Comparison

We benchmarked 4 reward shaping strategies trained for 500 episodes each:

| Reward Profile | Strategy / Incentives | Final Coverage (%) | Wall Bumps (Collisions) | Steps / Episode | Survival Rate (%) |
|---|---|---|---|---|---|
| **Balanced** | Moderate penalties & treats | **72.9% - 95.0%** | **0.0** | 500.0 | **100.0%** |
| **Speed-Focused** | High step cost ($-0.20$), huge finish bonus | **64.1% - 90.0%** | **0.0** | 500.0 | **100.0%** |
| **Safety-First** | Severe wall penalty ($-8.0$), dock guidance | **86.7% - 98.3%** | **0.0** | 500.0 | **100.0%** |
| **Sparse-Rewards** | No step penalty, no collision cost | **71.3%** | **262.0** 💥 | 500.0 | **100.0%** |

![Reward Shaping Comparison](reward_comparison.png)

> **Key Takeaway**: Without collision feedback (**Sparse-Rewards**), the robot bumps into walls **262 times**! With reward shaping (**Safety-First & Balanced**), the agent learns clean navigation with **0 wall collisions**.

---

## 🛠️ Project Structure

```
roomba-rl-learning/
├── q_learning_agent.py      # Q-Learning implementation with Bellman TD updates & ε-decay
├── roomba_env.py            # Fast RL environment with compact state representation & reward shaping
├── reward_config.py         # Reward configurations & preset profiles
├── train.py                 # Fast headless CPU training script with performance plotting
├── benchmark_rewards.py     # 4-profile comparative experiment & benchmark generator
├── test.py                  # Interactive Pygame visualizer with Live Q-Values Brain telemetry
├── main.py                  # Continuous 2D sandbox simulation
├── requirements.txt         # Dependencies (numpy, pygame, matplotlib)
├── reward_comparison.png    # 4-panel reward shaping comparison chart
├── training_results.png     # Convergence curves (Rewards, Coverage, Steps, Epsilon)
└── trained_q_table*.pkl     # Pre-trained models (Balanced, Speed, Safety, Sparse)
```

---

## 🚀 Quick Start Guide

### 1. Clone & Setup Environment

```bash
# Clone repository
git clone https://github.com/hasibryan/roomba-rl-learning.git
cd roomba-rl-learning

# Create and activate virtual environment
python -m venv .venv
# On Windows:
.\.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

### 2. Watch the Pretrained Agent Live (GUI)

Launch the interactive visualizer with live Q-value telemetry:

```bash
# Watch the cautious Safety-First robot (0 collisions):
python test.py --model trained_q_table_safety_first.pkl

# Watch the Balanced robot:
python test.py --model trained_q_table_balanced.pkl

# Watch the Sparse-Rewards robot (bumping into walls):
python test.py --model trained_q_table_sparse_rewards.pkl
```

- **Interactive Controls**: Toggle between `Mode: Q-Learning`, `Auto`, `Spot`, `Edge`, and `Manual` using the UI buttons.

---

### 3. Train Your Own Q-Learning Agent

Train a new policy headlessly on CPU:

```bash
# Standard training (1500 episodes)
python train.py --episodes 1500 --alpha 0.2 --gamma 0.95 --epsilon-decay 0.997

# Train with a specific Reward Preset (e.g. Safety-First)
python train.py --preset safety_first --episodes 1000

# Custom Reward Shaping
python train.py --reward-clean 20.0 --penalty-step -0.1 --penalty-wall -5.0 --episodes 1000
```

---

### 4. Run the 4-Way Reward Shaping Benchmark

Compare all reward profiles side-by-side:

```bash
python benchmark_rewards.py --episodes 500
```

---

## 🧠 Reinforcement Learning Formulation

### 1. Markov Decision Process (MDP)
- **State Space $S$**:
  - Current coordinates $(x, y)$.
  - 4-directional obstacle proximity sensors: `(wall_up, wall_right, wall_down, wall_left)`.
  - Relative 2D directional vector to nearest dirty cell: `(dirt_dx, dirt_dy)`.
  - Relative 2D directional vector to charging dock: `(dock_dx, dock_dy)`.
  - Discretized battery level: `CRITICAL (<20%)`, `LOW (20-45%)`, `MEDIUM (45-75%)`, `HIGH (>75%)`.
- **Action Space $A$**:
  - Discrete: $\{0: \text{UP}, 1: \text{RIGHT}, 2: \text{DOWN}, 3: \text{LEFT}\}$.
- **Bellman TD Update**:
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \Big[ R + \gamma \max_{a'} Q(s', a') - Q(s, a) \Big]$$

---

## 📜 License
MIT License. Feel free to use, modify, and learn from this project!
