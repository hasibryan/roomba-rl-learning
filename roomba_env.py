import numpy as np
import random
import time
from reward_config import RewardConfig, get_reward_profile


class RoombaEnvironment:
    """
    High-Performance, RL-ready Roomba Environment with Multiple Map Shapes and Reward Shaping.
    Supports both fast headless training and Pygame visualization.
    """
    
    # Action space: 0: UP, 1: RIGHT, 2: DOWN, 3: LEFT
    ACTIONS = [(0, -1), (1, 0), (0, 1), (-1, 0)]
    ACTION_NAMES = ['UP', 'RIGHT', 'DOWN', 'LEFT']
    
    MAP_LAYOUTS = ["apartment", "l_shaped", "open_arena", "maze", "random"]
    
    # Cell types
    UNKNOWN = 0
    EMPTY = 1
    WALL = 2
    ROBOT = 3
    CHARGING_DOCK = 4
    DIRTY = 5
    CLEANED = 6
    
    def __init__(self, width=20, height=15, map_layout="apartment", max_steps=600, reward_config=None):
        self.width = width
        self.height = height
        self.map_layout = map_layout.lower() if map_layout.lower() in self.MAP_LAYOUTS else "apartment"
        self.max_steps = max_steps
        
        # Reward shaping configuration
        if isinstance(reward_config, RewardConfig):
            self.rewards = reward_config
        elif isinstance(reward_config, str):
            self.rewards = get_reward_profile(reward_config)
        else:
            self.rewards = get_reward_profile("balanced")
            
        self.charging_dock_pos = (1, 1)
        self.battery_drain_rate = 0.15
        self.charging_rate = 1.0
        self.low_battery_threshold = 25.0
        
        self.reset()

    def set_map_layout(self, layout_name):
        """Set the map layout name and reset."""
        if layout_name.lower() in self.MAP_LAYOUTS:
            self.map_layout = layout_name.lower()
            self.reset()

    def toggle_map_layout(self):
        """Cycle to the next map layout."""
        curr_idx = self.MAP_LAYOUTS.index(self.map_layout)
        self.map_layout = self.MAP_LAYOUTS[(curr_idx + 1) % len(self.MAP_LAYOUTS)]
        self.reset()
        return self.map_layout

    def reset(self):
        """Reset environment to initial state."""
        self.house_layout = np.ones((self.height, self.width), dtype=np.int32) * self.EMPTY
        self.house_layout[self.charging_dock_pos[1], self.charging_dock_pos[0]] = self.CHARGING_DOCK
        
        if self.map_layout == "apartment":
            self._create_apartment_layout()
        elif self.map_layout == "l_shaped":
            self._create_l_shaped_layout()
        elif self.map_layout == "open_arena":
            self._create_open_arena_layout()
        elif self.map_layout == "maze":
            self._create_maze_layout()
        elif self.map_layout == "random":
            self._create_random_house_layout()
        else:
            self._create_apartment_layout()
            
        self._add_dirt()
        
        # Robot starts at charging dock
        self.robot_pos = self.charging_dock_pos
        self.facing = 1  # 0: UP, 1: RIGHT, 2: DOWN, 3: LEFT
        
        self.battery_level = 100.0
        self.is_charging = True
        self.moves = 0
        self.cleaned_cells = 0
        self.total_dirty_cells = int(np.sum(self.house_layout == self.DIRTY))
        self.coverage = 0.0
        
        # Diagnostics
        self.wall_bumps = 0
        self.battery_deaths = 0
        
        # Traffic density map
        self.traffic_map = np.zeros((self.height, self.width), dtype=np.int32)
        self.traffic_map[self.robot_pos[1], self.robot_pos[0]] = 1
        
        # Path history
        self.path_history = [(self.robot_pos[0], self.robot_pos[1])]
        
        self.start_time = time.time()
        self.elapsed_time = 0.0
        self.cleaning_mode = "RL-Agent"
        self.returning_to_dock = False
        
        return self.get_rl_state()

    def _create_apartment_layout(self):
        """1. Preset Apartment: Multi-room layout with hallway and bedrooms."""
        self.house_layout.fill(self.EMPTY)
        self.house_layout[self.charging_dock_pos[1], self.charging_dock_pos[0]] = self.CHARGING_DOCK
        
        # Outer walls
        self.house_layout[0, :] = self.WALL
        self.house_layout[self.height - 1, :] = self.WALL
        self.house_layout[:, 0] = self.WALL
        self.house_layout[:, self.width - 1] = self.WALL
        
        # Living room / Kitchen divider with door
        self.house_layout[1:9, 10] = self.WALL
        self.house_layout[5, 10] = self.EMPTY
        
        # Hallway with door
        self.house_layout[9, 4:18] = self.WALL
        self.house_layout[9, 7] = self.EMPTY
        
        # Bedroom 1 divider
        self.house_layout[10:14, 8] = self.WALL
        self.house_layout[11, 8] = self.EMPTY
        
        # Bedroom 2 divider
        self.house_layout[10:14, 15] = self.WALL
        self.house_layout[11, 15] = self.EMPTY
        
        # Bathroom wall
        self.house_layout[4, 11:18] = self.WALL
        self.house_layout[4, 14] = self.EMPTY
        
        # Furniture
        self.house_layout[3, 2:6] = self.WALL
        self.house_layout[3:5, 12:14] = self.WALL
        self.house_layout[12:14, 3:7] = self.WALL
        self.house_layout[12:14, 16:19] = self.WALL

    def _create_l_shaped_layout(self):
        """2. L-Shaped Layout: Solid block in top-right creating an L-shaped corridor & hall."""
        self.house_layout.fill(self.EMPTY)
        self.house_layout[self.charging_dock_pos[1], self.charging_dock_pos[0]] = self.CHARGING_DOCK
        
        # Outer walls
        self.house_layout[0, :] = self.WALL
        self.house_layout[self.height - 1, :] = self.WALL
        self.house_layout[:, 0] = self.WALL
        self.house_layout[:, self.width - 1] = self.WALL
        
        # Solid cutout block in top-right (creates the L-shape)
        self.house_layout[1:8, 10:19] = self.WALL
        
        # Divider wall in bottom section with doorway
        self.house_layout[8:14, 9] = self.WALL
        self.house_layout[10, 9] = self.EMPTY
        
        # Interior furniture pillars
        self.house_layout[3:5, 4:6] = self.WALL
        self.house_layout[11:13, 14:16] = self.WALL

    def _create_open_arena_layout(self):
        """3. Open Arena: Large open floor with 4 symmetric obstacle blocks."""
        self.house_layout.fill(self.EMPTY)
        self.house_layout[self.charging_dock_pos[1], self.charging_dock_pos[0]] = self.CHARGING_DOCK
        
        # Outer walls
        self.house_layout[0, :] = self.WALL
        self.house_layout[self.height - 1, :] = self.WALL
        self.house_layout[:, 0] = self.WALL
        self.house_layout[:, self.width - 1] = self.WALL
        
        # 4 Symmetric Obstacle Pillars
        self.house_layout[3:6, 5:8] = self.WALL
        self.house_layout[3:6, 12:15] = self.WALL
        self.house_layout[9:12, 5:8] = self.WALL
        self.house_layout[9:12, 12:15] = self.WALL

    def _create_maze_layout(self):
        """4. Maze Layout: Winding corridors testing advanced dead-end navigation."""
        self.house_layout.fill(self.EMPTY)
        self.house_layout[self.charging_dock_pos[1], self.charging_dock_pos[0]] = self.CHARGING_DOCK
        
        # Outer walls
        self.house_layout[0, :] = self.WALL
        self.house_layout[self.height - 1, :] = self.WALL
        self.house_layout[:, 0] = self.WALL
        self.house_layout[:, self.width - 1] = self.WALL
        
        # Horizontal corridor walls
        self.house_layout[3, 1:16] = self.WALL
        self.house_layout[6, 4:19] = self.WALL
        self.house_layout[9, 1:16] = self.WALL
        self.house_layout[12, 4:19] = self.WALL
        
        # Vertical connectors with doorways
        self.house_layout[1:4, 7] = self.WALL
        self.house_layout[2, 7] = self.EMPTY
        
        self.house_layout[7:10, 12] = self.WALL
        self.house_layout[8, 12] = self.EMPTY

    def _create_random_house_layout(self):
        """5. Procedural Random: Randomly generated wall segments and doors."""
        self.house_layout.fill(self.EMPTY)
        self.house_layout[self.charging_dock_pos[1], self.charging_dock_pos[0]] = self.CHARGING_DOCK
        
        self.house_layout[0, :] = self.WALL
        self.house_layout[self.height - 1, :] = self.WALL
        self.house_layout[:, 0] = self.WALL
        self.house_layout[:, self.width - 1] = self.WALL
        
        for _ in range(4):
            if random.random() < 0.5:
                y = random.randint(3, self.height - 4)
                w_len = random.randint(4, self.width - 6)
                s_x = random.randint(1, self.width - w_len - 1)
                self.house_layout[y, s_x:s_x + w_len] = self.WALL
                door = random.randint(s_x + 1, s_x + w_len - 2)
                self.house_layout[y, door] = self.EMPTY
            else:
                x = random.randint(3, self.width - 4)
                h_len = random.randint(4, self.height - 6)
                s_y = random.randint(1, self.height - h_len - 1)
                self.house_layout[s_y:s_y + h_len, x] = self.WALL
                door = random.randint(s_y + 1, s_y + h_len - 2)
                self.house_layout[door, x] = self.EMPTY

    def _add_dirt(self):
        """Scatter dirt across all reachable empty cells."""
        for y in range(self.height):
            for x in range(self.width):
                if self.house_layout[y, x] == self.EMPTY:
                    self.house_layout[y, x] = self.DIRTY
        self.house_layout[self.charging_dock_pos[1], self.charging_dock_pos[0]] = self.CHARGING_DOCK

    def is_at_charging_dock(self):
        return self.robot_pos == self.charging_dock_pos

    def calculate_coverage(self):
        total = self.cleaned_cells + int(np.sum(self.house_layout == self.DIRTY))
        if total == 0:
            return 1.0
        return self.cleaned_cells / total

    def _find_nearest_dirt_vector(self):
        """Find relative direction (dx, dy) to nearest dirty cell."""
        dirty_indices = np.argwhere(self.house_layout == self.DIRTY)
        if len(dirty_indices) == 0:
            return (0, 0)
        
        rx, ry = self.robot_pos
        diffs = dirty_indices - np.array([ry, rx])  # [dy, dx]
        dists = np.abs(diffs[:, 0]) + np.abs(diffs[:, 1])  # Manhattan
        nearest_idx = np.argmin(dists)
        
        nearest_dy, nearest_dx = diffs[nearest_idx]
        sign_x = 1 if nearest_dx > 0 else (-1 if nearest_dx < 0 else 0)
        sign_y = 1 if nearest_dy > 0 else (-1 if nearest_dy < 0 else 0)
        return (sign_x, sign_y)

    def _get_wall_sensors(self):
        """4-direction obstacle sensors: (UP, RIGHT, DOWN, LEFT). 1 if wall/bound, 0 if free."""
        rx, ry = self.robot_pos
        sensors = []
        for dx, dy in self.ACTIONS:
            nx, ny = rx + dx, ry + dy
            if 0 <= nx < self.width and 0 <= ny < self.height:
                sensors.append(1 if self.house_layout[ny, nx] == self.WALL else 0)
            else:
                sensors.append(1)
        return tuple(sensors)

    def get_battery_category(self):
        """Discretize battery level into 4 bins."""
        if self.battery_level <= 20.0:
            return 0  # CRITICAL
        elif self.battery_level <= 45.0:
            return 1  # LOW
        elif self.battery_level <= 75.0:
            return 2  # MEDIUM
        else:
            return 3  # HIGH

    def get_rl_state(self):
        """
        Produce a compact, highly expressive discrete state tuple for Tabular Q-Learning:
        (rx, ry, wall_sensors, dirt_dir_x, dirt_dir_y, dock_dir_x, dock_dir_y, battery_bin)
        """
        rx, ry = self.robot_pos
        wall_sensors = self._get_wall_sensors()
        dirt_sx, dirt_sy = self._find_nearest_dirt_vector()
        
        dock_dx = self.charging_dock_pos[0] - rx
        dock_dy = self.charging_dock_pos[1] - ry
        dock_sx = 1 if dock_dx > 0 else (-1 if dock_dx < 0 else 0)
        dock_sy = 1 if dock_dy > 0 else (-1 if dock_dy < 0 else 0)
        
        battery_bin = self.get_battery_category()
        
        return (
            rx, ry,
            wall_sensors,
            (dirt_sx, dirt_sy),
            (dock_sx, dock_sy),
            battery_bin
        )

    def step(self, action):
        """
        Execute action in environment with configurable reward shaping.
        Returns: next_state, reward, done, info
        """
        self.moves += 1
        self.facing = action
        
        # Check battery depletion
        if self.battery_level <= 0.0:
            self.battery_deaths += 1
            return self.get_rl_state(), self.rewards.penalty_battery_death, True, {
                "reason": "battery_depleted",
                "wall_bumps": self.wall_bumps,
                "coverage": self.coverage
            }
        
        if self.moves >= self.max_steps:
            return self.get_rl_state(), self.rewards.penalty_step * 10.0, True, {
                "reason": "max_steps_reached",
                "wall_bumps": self.wall_bumps,
                "coverage": self.coverage
            }

        dx, dy = self.ACTIONS[action]
        new_x = self.robot_pos[0] + dx
        new_y = self.robot_pos[1] + dy
        
        # Check boundaries and walls
        if not (0 <= new_x < self.width and 0 <= new_y < self.height):
            self.wall_bumps += 1
            self.battery_level = max(0.0, self.battery_level - self.battery_drain_rate)
            reward = self.rewards.penalty_wall
            return self.get_rl_state(), reward, False, {"event": "bump_boundary", "wall_bumps": self.wall_bumps}
            
        cell_type = self.house_layout[new_y, new_x]
        if cell_type == self.WALL:
            self.wall_bumps += 1
            self.battery_level = max(0.0, self.battery_level - self.battery_drain_rate)
            reward = self.rewards.penalty_wall
            return self.get_rl_state(), reward, False, {"event": "bump_wall", "wall_bumps": self.wall_bumps}
        
        # Valid move
        old_pos = self.robot_pos
        self.robot_pos = (new_x, new_y)
        self.path_history.append((new_x, new_y))
        self.traffic_map[new_y, new_x] += 1
        
        reward = self.rewards.penalty_step
        
        # Clean dirt
        if cell_type == self.DIRTY:
            self.house_layout[new_y, new_x] = self.CLEANED
            self.cleaned_cells += 1
            reward += self.rewards.reward_clean
        elif self.traffic_map[new_y, new_x] > 3:
            reward += self.rewards.penalty_revisit
        
        # Battery and charging
        if self.is_at_charging_dock():
            self.is_charging = True
            self.battery_level = min(100.0, self.battery_level + self.charging_rate)
            if self.battery_level < 50.0:
                reward += self.rewards.reward_charging
        else:
            self.is_charging = False
            self.battery_level = max(0.0, self.battery_level - self.battery_drain_rate)
            
            # Potential-based guidance towards dock when low battery
            if self.battery_level <= self.low_battery_threshold and self.rewards.reward_dock_guidance != 0.0:
                old_dist = abs(old_pos[0] - self.charging_dock_pos[0]) + abs(old_pos[1] - self.charging_dock_pos[1])
                new_dist = abs(new_x - self.charging_dock_pos[0]) + abs(new_y - self.charging_dock_pos[1])
                if new_dist < old_dist:
                    reward += self.rewards.reward_dock_guidance
                else:
                    reward -= self.rewards.reward_dock_guidance
        
        self.coverage = self.calculate_coverage()
        
        # Check completion
        done = False
        reason = "continue"
        if self.coverage >= 0.98:
            reward += self.rewards.reward_completion
            done = True
            reason = "cleaning_complete"
        elif self.battery_level <= 0.0:
            self.battery_deaths += 1
            reward += self.rewards.penalty_battery_death
            done = True
            reason = "battery_died"
            
        return self.get_rl_state(), reward, done, {
            "coverage": self.coverage,
            "reason": reason,
            "wall_bumps": self.wall_bumps
        }

    def get_state_dict(self):
        """Full state dictionary for rendering & UI visualization."""
        vis_state = self.house_layout.copy()
        vis_state[self.robot_pos[1], self.robot_pos[0]] = self.ROBOT
        
        return {
            'visual_state': vis_state,
            'battery_level': self.battery_level,
            'is_charging': self.is_charging,
            'coverage': self.coverage,
            'facing': self.facing,
            'cleaned_cells': self.cleaned_cells,
            'total_dirty_cells': self.total_dirty_cells,
            'moves': self.moves,
            'elapsed_time': time.time() - self.start_time,
            'cleaning_mode': self.cleaning_mode,
            'map_layout': self.map_layout,
            'returning_to_dock': self.returning_to_dock,
            'wall_bumps': self.wall_bumps
        }
