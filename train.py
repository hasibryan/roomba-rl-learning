import argparse
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from roomba_env import RoombaEnvironment
from q_learning_agent import QLearningAgent
from reward_config import RewardConfig, get_reward_profile


def train(args):
    # Determine reward profile
    if args.preset:
        reward_config = get_reward_profile(args.preset)
    else:
        reward_config = RewardConfig(
            name=args.reward_name,
            reward_clean=args.reward_clean,
            penalty_step=args.penalty_step,
            penalty_wall=args.penalty_wall,
            penalty_revisit=args.penalty_revisit,
            reward_dock_guidance=args.reward_dock_guidance,
            reward_charging=args.reward_charging,
            reward_completion=args.reward_completion,
            penalty_battery_death=args.penalty_battery_death
        )

    print("=" * 60)
    print(" [RL] Roomba Tabular Q-Learning Training (CPU-Optimized)")
    print("=" * 60)
    print(f"Episodes:         {args.episodes}")
    print(f"Max Steps/Ep:     {args.max_steps}")
    print(f"Learning Rate:    {args.alpha}")
    print(f"Discount Factor:  {args.gamma}")
    print(f"Epsilon Decay:    {args.epsilon_decay}")
    print(f"Map Layout:       {args.map}")
    print(f"Reward Profile:   {reward_config.name}")
    print(f"  - Clean Reward:     +{reward_config.reward_clean}")
    print(f"  - Step Penalty:     {reward_config.penalty_step}")
    print(f"  - Wall Penalty:     {reward_config.penalty_wall}")
    print(f"  - Death Penalty:    {reward_config.penalty_battery_death}")
    print(f"Model Save Path:  {args.save_path}")
    print("=" * 60)

    # Initialize environment and agent
    env = RoombaEnvironment(
        width=20,
        height=15,
        map_layout=args.map,
        max_steps=args.max_steps,
        reward_config=reward_config
    )
    agent = QLearningAgent(
        num_actions=4,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon=args.epsilon_start,
        epsilon_min=args.epsilon_min,
        epsilon_decay=args.epsilon_decay
    )

    # If existing model requested to resume
    if args.resume and os.path.exists(args.save_path):
        print(f"Resuming training from {args.save_path}...")
        agent.load(args.save_path)
        agent.epsilon = max(agent.epsilon_min, agent.epsilon)

    # Metrics history
    episode_rewards = []
    episode_coverages = []
    episode_steps = []
    epsilons = []
    eval_rewards = []
    eval_episodes = []

    start_train_time = time.time()

    for ep in range(1, args.episodes + 1):
        state = env.reset()
        total_reward = 0.0
        steps = 0
        done = False

        while not done and steps < args.max_steps:
            action = agent.get_action(state, training=True)
            next_state, reward, done, info = env.step(action)
            agent.update(state, action, reward, next_state, done)
            
            state = next_state
            total_reward += reward
            steps += 1

        agent.decay_epsilon()

        # Record metrics
        episode_rewards.append(total_reward)
        episode_coverages.append(env.coverage * 100.0)
        episode_steps.append(steps)
        epsilons.append(agent.epsilon)

        # Periodic logging and evaluation
        if ep % args.log_interval == 0 or ep == 1 or ep == args.episodes:
            avg_reward = np.mean(episode_rewards[-args.log_interval:])
            avg_coverage = np.mean(episode_coverages[-args.log_interval:])
            avg_steps = np.mean(episode_steps[-args.log_interval:])
            elapsed = time.time() - start_train_time
            steps_per_sec = sum(episode_steps) / elapsed if elapsed > 0 else 0
            
            print(f"Ep {ep:4d}/{args.episodes} | Avg Rew: {avg_reward:7.1f} | Coverage: {avg_coverage:5.1f}% | Steps: {avg_steps:4.1f} | Eps: {agent.epsilon:5.3f} | Speed: {steps_per_sec:.0f} steps/s")

        # Periodic Greedy Evaluation
        if ep % args.eval_interval == 0:
            eval_rew, eval_cov = evaluate_agent(env, agent, num_eval_episodes=3)
            eval_rewards.append(eval_rew)
            eval_episodes.append(ep)
            print(f"  --> EVALUATION [Ep {ep}]: Greedy Avg Reward = {eval_rew:.1f}, Coverage = {eval_cov:.1f}%")

    total_training_time = time.time() - start_train_time
    print("=" * 60)
    print(f" Training Completed in {total_training_time:.2f} seconds!")
    print(f" Total Unique States Discovered: {len(agent.q_table)}")
    print(f" Total Q-Table Updates: {agent.total_updates}")
    print("=" * 60)

    # Save trained model
    agent.save(args.save_path)
    print(f"Saved trained Q-table to: {args.save_path}")

    # Generate training curves plot
    plot_training_results(
        episode_rewards, episode_coverages, episode_steps, epsilons,
        eval_episodes, eval_rewards, args.plot_path
    )
    print(f"Saved training performance plot to: {args.plot_path}")


def evaluate_agent(env, agent, num_eval_episodes=3):
    """Run pure greedy evaluation without exploration."""
    eval_rewards = []
    eval_coverages = []
    
    for _ in range(num_eval_episodes):
        state = env.reset()
        done = False
        ep_reward = 0.0
        steps = 0
        while not done and steps < env.max_steps:
            action = agent.get_action(state, training=False)
            next_state, reward, done, _ = env.step(action)
            ep_reward += reward
            state = next_state
            steps += 1
        eval_rewards.append(ep_reward)
        eval_coverages.append(env.coverage * 100.0)
        
    return float(np.mean(eval_rewards)), float(np.mean(eval_coverages))


def plot_training_results(rewards, coverages, steps, epsilons, eval_eps, eval_rews, plot_path):
    """Generate matplotlib training charts."""
    plt.figure(figsize=(14, 10))
    window = min(50, len(rewards))

    # 1. Total Reward per Episode
    plt.subplot(2, 2, 1)
    plt.plot(rewards, alpha=0.3, color='steelblue', label='Episode Reward')
    if len(rewards) >= window:
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        plt.plot(range(window - 1, len(rewards)), moving_avg, color='darkblue', linewidth=2, label=f'{window}-Ep Rolling Avg')
    if eval_eps and eval_rews:
        plt.scatter(eval_eps, eval_rews, color='crimson', s=40, zorder=5, label='Greedy Evaluation')
    plt.title('Training Reward Progression', fontsize=12, fontweight='bold')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.grid(True, alpha=0.3)
    plt.legend()

    # 2. Cleaning Coverage %
    plt.subplot(2, 2, 2)
    plt.plot(coverages, alpha=0.3, color='forestgreen', label='Coverage %')
    if len(coverages) >= window:
        cov_avg = np.convolve(coverages, np.ones(window)/window, mode='valid')
        plt.plot(range(window - 1, len(coverages)), cov_avg, color='darkgreen', linewidth=2, label=f'{window}-Ep Rolling Avg')
    plt.title('Cleaning Coverage Percentage', fontsize=12, fontweight='bold')
    plt.xlabel('Episode')
    plt.ylabel('Coverage (%)')
    plt.ylim(0, 105)
    plt.grid(True, alpha=0.3)
    plt.legend()

    # 3. Steps per Episode
    plt.subplot(2, 2, 3)
    plt.plot(steps, alpha=0.3, color='darkorange', label='Steps')
    if len(steps) >= window:
        steps_avg = np.convolve(steps, np.ones(window)/window, mode='valid')
        plt.plot(range(window - 1, len(steps)), steps_avg, color='chocolate', linewidth=2, label=f'{window}-Ep Rolling Avg')
    plt.title('Episode Duration (Steps)', fontsize=12, fontweight='bold')
    plt.xlabel('Episode')
    plt.ylabel('Steps')
    plt.grid(True, alpha=0.3)
    plt.legend()

    # 4. Epsilon Exploration Decay
    plt.subplot(2, 2, 4)
    plt.plot(epsilons, color='purple', linewidth=2, label='Epsilon (ε)')
    plt.title('Exploration vs Exploitation (Epsilon Decay)', fontsize=12, fontweight='bold')
    plt.xlabel('Episode')
    plt.ylabel('Epsilon (Exploration Rate)')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a Tabular Q-Learning Agent for Roomba Simulation")
    parser.add_argument("--episodes", type=int, default=1500, help="Number of episodes to train")
    parser.add_argument("--max-steps", type=int, default=500, help="Max steps per episode")
    parser.add_argument("--alpha", type=float, default=0.2, help="Learning rate alpha")
    parser.add_argument("--gamma", type=float, default=0.95, help="Discount factor gamma")
    parser.add_argument("--epsilon-start", type=float, default=1.0, help="Initial exploration rate")
    parser.add_argument("--epsilon-min", type=float, default=0.02, help="Minimum exploration rate")
    parser.add_argument("--epsilon-decay", type=float, default=0.997, help="Epsilon decay rate per episode")
    parser.add_argument("--log-interval", type=int, default=50, help="Log progress every N episodes")
    parser.add_argument("--eval-interval", type=int, default=100, help="Greedy evaluation every N episodes")
    parser.add_argument("--save-path", type=str, default="trained_q_table.pkl", help="Path to save trained Q-table")
    parser.add_argument("--plot-path", type=str, default="training_results.png", help="Path to save training plot")
    parser.add_argument("--resume", action="store_true", help="Resume from existing model file if present")
    parser.add_argument("--map", type=str, default="apartment", choices=["apartment", "l_shaped", "open_arena", "maze", "random"], help="Room layout shape")
    
    # Reward shaping flags
    parser.add_argument("--preset", type=str, default=None, choices=["balanced", "speed_focused", "safety_first", "sparse_rewards"], help="Use a named reward profile")
    parser.add_argument("--reward-name", type=str, default="Custom", help="Custom reward profile name")
    parser.add_argument("--reward-clean", type=float, default=10.0, help="Reward for cleaning a dirty tile")
    parser.add_argument("--penalty-step", type=float, default=-0.02, help="Cost per move step")
    parser.add_argument("--penalty-wall", type=float, default=-2.0, help="Penalty for wall/obstacle collision")
    parser.add_argument("--penalty-revisit", type=float, default=-0.05, help="Penalty for repeatedly visiting cleaned tiles")
    parser.add_argument("--reward-dock-guidance", type=float, default=0.5, help="Dock direction guidance when low battery")
    parser.add_argument("--reward-charging", type=float, default=1.0, help="Reward while charging")
    parser.add_argument("--reward-completion", type=float, default=50.0, help="Bonus for >=98% coverage")
    parser.add_argument("--penalty-battery-death", type=float, default=-50.0, help="Penalty if battery dies away from dock")
    
    args = parser.parse_args()
    train(args)
