from dataclasses import dataclass, field
from typing import Dict, Any


@dataclass
class RewardConfig:
    """
    Configuration parameters for Roomba Environment Reward Shaping.
    
    Reward shaping provides intermediate feedback signals that guide the RL agent's
    value function toward the desired optimal behavior (speed, safety, battery preservation).
    """
    name: str = "Balanced"
    reward_clean: float = 10.0          # Reward for cleaning a dirty tile
    penalty_step: float = -0.02         # Cost per movement step (encourages speed)
    penalty_wall: float = -2.0          # Penalty for bumping into walls/obstacles
    penalty_revisit: float = -0.05      # Penalty for excessive revisits to cleaned tiles
    reward_dock_guidance: float = 0.5   # Potential-based guidance towards dock when low battery
    reward_charging: float = 1.0        # Reward per step while charging low battery
    reward_completion: float = 50.0     # Bonus for cleaning >= 98% of the room
    penalty_battery_death: float = -50.0 # Catastrophic penalty if battery dies away from dock

    def to_dict(self) -> Dict[str, Any]:
        return {
            'name': self.name,
            'reward_clean': self.reward_clean,
            'penalty_step': self.penalty_step,
            'penalty_wall': self.penalty_wall,
            'penalty_revisit': self.penalty_revisit,
            'reward_dock_guidance': self.reward_dock_guidance,
            'reward_charging': self.reward_charging,
            'reward_completion': self.reward_completion,
            'penalty_battery_death': self.penalty_battery_death,
        }


# Pre-configured Reward Shaping Profiles for Experiments
REWARD_PROFILES = {
    # 1. Balanced: Standard balanced incentives
    "balanced": RewardConfig(
        name="Balanced",
        reward_clean=10.0,
        penalty_step=-0.02,
        penalty_wall=-2.0,
        penalty_revisit=-0.05,
        reward_dock_guidance=0.5,
        reward_charging=1.0,
        reward_completion=50.0,
        penalty_battery_death=-50.0
    ),

    # 2. Speed Focused: Strong step penalty, high completion bonus, relaxed wall penalty
    # Goal: Agent rushes to finish as fast as possible, may take tighter turns near walls
    "speed_focused": RewardConfig(
        name="Speed-Focused",
        reward_clean=15.0,
        penalty_step=-0.20,             # 10x higher step cost!
        penalty_wall=-0.5,              # Minor wall penalty
        penalty_revisit=-0.15,
        reward_dock_guidance=0.2,
        reward_charging=0.5,
        reward_completion=100.0,        # Big completion bonus
        penalty_battery_death=-30.0
    ),

    # 3. Safety First: Severe collision & death penalties, strong dock guidance
    # Goal: Agent strictly avoids bumping walls and docks early to never run out of juice
    "safety_first": RewardConfig(
        name="Safety-First",
        reward_clean=10.0,
        penalty_step=-0.01,
        penalty_wall=-8.0,              # 4x harsher wall collision penalty!
        penalty_revisit=-0.02,
        reward_dock_guidance=2.0,       # Strong guidance towards dock
        reward_charging=2.0,
        reward_completion=50.0,
        penalty_battery_death=-100.0    # Massive death penalty
    ),

    # 4. Sparse Rewards: No step penalty, no wall penalty, no guidance
    # Goal: Demonstrates the credit assignment problem (harder/slower to learn without shaping)
    "sparse_rewards": RewardConfig(
        name="Sparse-Rewards",
        reward_clean=10.0,
        penalty_step=0.0,               # No step cost
        penalty_wall=0.0,               # No wall cost
        penalty_revisit=0.0,
        reward_dock_guidance=0.0,       # No guidance
        reward_charging=0.0,
        reward_completion=50.0,
        penalty_battery_death=-50.0
    ),
}


def get_reward_profile(name: str) -> RewardConfig:
    """Retrieve a reward profile by name (case-insensitive) or return Balanced."""
    key = name.lower().replace("-", "_").replace(" ", "_")
    return REWARD_PROFILES.get(key, REWARD_PROFILES["balanced"])
