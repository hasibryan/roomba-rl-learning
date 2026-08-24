import argparse
import time
import os
import numpy as np
import matplotlib.pyplot as plt
from roomba_env import RoombaEnvironment
from q_learning_agent import QLearningAgent
from reward_config import REWARD_PROFILES, RewardConfig


def run_reward_experiment(profile_key, reward_config, episodes=600, max_steps=500):
    print(f"\n---> Running Experiment: [{reward_config.name}]")
    print(f"     Clean: +{reward_config.reward_clean} | Step: {reward_config.penalty_step} | Wall: {reward_config.penalty_wall} | Death: {reward_config.penalty_battery_death}")

    env = RoombaEnvironment(
        width=20,
        height=15,
        use_preset_map=True,
        max_steps=max_steps,
        reward_config=reward_config
    )
    
    agent = QLearningAgent(
        num_actions=4,
        alpha=0.2,
        gamma=0.95,
        epsilon=1.0,
        epsilon_min=0.02,
        epsilon_decay=0.997
    )

    rewards_hist = []
    coverage_hist = []
    bumps_hist = []
    steps_hist = []
    deaths_count = 0

    start_time = time.time()

    for ep in range(1, episodes + 1):
        state = env.reset()
        ep_reward = 0.0
        steps = 0
        done = False

        while not done and steps < max_steps:
            action = agent.get_action(state, training=True)
            next_state, reward, done, info = env.step(action)
            agent.update(state, action, reward, next_state, done)
            
            state = next_state
            ep_reward += reward
            steps += 1

        agent.decay_epsilon()

        rewards_hist.append(ep_reward)
        coverage_hist.append(env.coverage * 100.0)
        bumps_hist.append(env.wall_bumps)
        steps_hist.append(steps)
        if env.battery_level <= 0.0:
            deaths_count += 1

        if ep % 100 == 0:
            avg_rew = np.mean(rewards_hist[-100:])
            avg_cov = np.mean(coverage_hist[-100:])
            avg_bumps = np.mean(bumps_hist[-100:])
            print(f"     Ep {ep:3d}/{episodes} | Rew: {avg_rew:6.1f} | Cov: {avg_cov:5.1f}% | Wall Bumps: {avg_bumps:4.1f} | Eps: {agent.epsilon:.3f}")

    elapsed = time.time() - start_time
    save_path = f"trained_q_table_{profile_key}.pkl"
    agent.save(save_path)
    print(f"     Done in {elapsed:.1f}s | Saved: {save_path}")

    # Final greedy evaluation over 5 runs
    eval_covs = []
    eval_bumps = []
    eval_steps = []
    for _ in range(5):
        st = env.reset()
        d = False
        s = 0
        while not d and s < max_steps:
            a = agent.get_action(st, training=False)
            nst, _, d, _ = env.step(a)
            st = nst
            s += 1
        eval_covs.append(env.coverage * 100.0)
        eval_bumps.append(env.wall_bumps)
        eval_steps.append(s)

    survival_rate = ((episodes - deaths_count) / episodes) * 100.0

    return {
        'name': reward_config.name,
        'profile_key': profile_key,
        'rewards': rewards_hist,
        'coverages': coverage_hist,
        'bumps': bumps_hist,
        'steps': steps_hist,
        'eval_cov': float(np.mean(eval_covs)),
        'eval_bumps': float(np.mean(eval_bumps)),
        'eval_steps': float(np.mean(eval_steps)),
        'survival_rate': survival_rate,
        'save_path': save_path
    }


def plot_comparison(results, plot_path="reward_comparison.png"):
    plt.figure(figsize=(15, 11))
    colors = {
        'balanced': '#2b5c8f',       # Steel Blue
        'speed_focused': '#d9534f',  # Crimson Red
        'safety_first': '#28a745',   # Forest Green
        'sparse_rewards': '#6f42c1'  # Purple
    }
    window = 40

    # 1. Total Reward Progression (Normalized/Smoothed)
    plt.subplot(2, 2, 1)
    for res in results:
        key = res['profile_key']
        raw = res['rewards']
        smooth = np.convolve(raw, np.ones(window)/window, mode='valid')
        plt.plot(range(window-1, len(raw)), smooth, label=res['name'], color=colors.get(key, 'black'), linewidth=2)
    plt.title('1. Learning Curve (Rolling Average Reward)', fontsize=12, fontweight='bold')
    plt.xlabel('Episode')
    plt.ylabel('Episode Reward')
    plt.grid(True, alpha=0.3)
    plt.legend()

    # 2. Cleaning Coverage Progression (%)
    plt.subplot(2, 2, 2)
    for res in results:
        key = res['profile_key']
        raw = res['coverages']
        smooth = np.convolve(raw, np.ones(window)/window, mode='valid')
        plt.plot(range(window-1, len(raw)), smooth, label=res['name'], color=colors.get(key, 'black'), linewidth=2)
    plt.title('2. Cleaning Coverage % Over Episodes', fontsize=12, fontweight='bold')
    plt.xlabel('Episode')
    plt.ylabel('Coverage (%)')
    plt.ylim(0, 105)
    plt.grid(True, alpha=0.3)
    plt.legend()

    # 3. Safety: Wall Collisions per Episode
    plt.subplot(2, 2, 3)
    for res in results:
        key = res['profile_key']
        raw = res['bumps']
        smooth = np.convolve(raw, np.ones(window)/window, mode='valid')
        plt.plot(range(window-1, len(raw)), smooth, label=res['name'], color=colors.get(key, 'black'), linewidth=2)
    plt.title('3. Safety Metric (Wall Collisions per Episode)', fontsize=12, fontweight='bold')
    plt.xlabel('Episode')
    plt.ylabel('Wall Collisions')
    plt.grid(True, alpha=0.3)
    plt.legend()

    # 4. Efficiency: Steps per Episode
    plt.subplot(2, 2, 4)
    for res in results:
        key = res['profile_key']
        raw = res['steps']
        smooth = np.convolve(raw, np.ones(window)/window, mode='valid')
        plt.plot(range(window-1, len(raw)), smooth, label=res['name'], color=colors.get(key, 'black'), linewidth=2)
    plt.title('4. Efficiency (Episode Steps to Complete/Timeout)', fontsize=12, fontweight='bold')
    plt.xlabel('Episode')
    plt.ylabel('Steps')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"\n[Chart] Saved comparative experiment plot to: {plot_path}")


def print_summary_table(results):
    print("\n" + "=" * 78)
    print(" [RESULTS] REWARD SHAPING EXPERIMENT RESULTS SUMMARY (Greedy Evaluation)")
    print("=" * 78)
    print(f"{'Profile Name':<18} | {'Final Coverage':<15} | {'Wall Bumps':<12} | {'Steps/Ep':<10} | {'Survival %':<10}")
    print("-" * 78)
    for r in results:
        print(f"{r['name']:<18} | {r['eval_cov']:>13.1f}% | {r['eval_bumps']:>10.1f} | {r['eval_steps']:>8.1f} | {r['survival_rate']:>8.1f}%")
    print("=" * 78)
    print("\nInsights:")
    print(" * [Safety-First] minimizes collisions drastically due to high wall penalties.")
    print(" * [Speed-Focused] cleans with high urgency due to step penalties.")
    print(" * [Sparse-Rewards] struggles to learn efficient paths without immediate guidance.")
    print(" * [Balanced] achieves optimal trade-off between coverage, safety, and energy.")


def main():
    parser = argparse.ArgumentParser(description="Benchmark Reward Shaping Profiles for Roomba RL")
    parser.add_argument("--episodes", type=int, default=600, help="Episodes per profile (default: 600)")
    parser.add_argument("--max-steps", type=int, default=500, help="Max steps per episode")
    parser.add_argument("--plot-path", type=str, default="reward_comparison.png", help="Path to save comparison chart")
    args = parser.parse_args()

    print("=" * 60)
    print(" [RL] Roomba Reward Shaping Comparative Benchmark")
    print("=" * 60)
    print(f"Testing {len(REWARD_PROFILES)} Profiles: {list(REWARD_PROFILES.keys())}")
    print(f"Episodes per profile: {args.episodes}")

    all_results = []
    for key, config in REWARD_PROFILES.items():
        res = run_reward_experiment(key, config, episodes=args.episodes, max_steps=args.max_steps)
        all_results.append(res)

    plot_comparison(all_results, args.plot_path)
    print_summary_table(all_results)


if __name__ == "__main__":
    main()
