import numpy as np
import random
import pygame
import sys
import time
import os
import heapq
from collections import defaultdict
import threading
from q_learning_agent import QLearningAgent


class RoombaEnvironment:
    """Environment for the Roomba vacuum cleaner simulation with multiple room layouts, charging, and RL support."""
    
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
    
    def __init__(self, width=20, height=15, map_layout="apartment"):
        self.width = width
        self.height = height
        self.map_layout = map_layout.lower() if map_layout.lower() in self.MAP_LAYOUTS else "apartment"
        
        # RL Agent initialization
        self.rl_agent = QLearningAgent()
        self.model_loaded = False
        self.load_rl_model("trained_q_table.pkl")
        
        # Create house layout and dirt
        self.charging_dock_pos = (1, 1)
        self.reset()
        
    def load_rl_model(self, path="trained_q_table.pkl"):
        """Load pretrained Q-table model if available."""
        if os.path.exists(path):
            try:
                self.rl_agent.load(path)
                self.model_loaded = True
                print(f"Loaded trained Q-table from {path} ({len(self.rl_agent.q_table)} states)")
            except Exception as e:
                print(f"Could not load Q-table: {e}")
                self.model_loaded = False
        else:
            self.model_loaded = False

    def set_map_layout(self, layout_name):
        if layout_name.lower() in self.MAP_LAYOUTS:
            self.map_layout = layout_name.lower()
            self.reset()

    def toggle_map_layout(self):
        curr_idx = self.MAP_LAYOUTS.index(self.map_layout)
        self.map_layout = self.MAP_LAYOUTS[(curr_idx + 1) % len(self.MAP_LAYOUTS)]
        self.reset()
        return self.map_layout

    def reset(self):
        """Reset environment to initial state."""
        self.house_layout = np.ones((self.height, self.width)) * self.EMPTY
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
        
        self.robot_pos = self.charging_dock_pos
        self.battery_level = 100.0
        self.is_charging = True
        self.battery_drain_rate = 0.1
        self.charging_rate = 0.5
        self.low_battery_threshold = 20.0
        
        self.knowledge_map = np.zeros((self.height, self.width))
        self.knowledge_map[self.charging_dock_pos[1], self.charging_dock_pos[0]] = self.CHARGING_DOCK
        self.knowledge_map[self.robot_pos[1], self.robot_pos[0]] = self.EMPTY
        
        self.traffic_map = np.zeros((self.height, self.width))
        self.traffic_map[self.robot_pos[1], self.robot_pos[0]] += 1
        
        self.moves = 0
        self.cleaned_cells = 0
        self.coverage = self.calculate_coverage()
        self.total_dirty_cells = np.sum(self.house_layout == self.DIRTY)
        
        self.facing = 1  # Start facing right
        self.last_action = None
        self.animation_progress = 0
        
        self.path_history = [(self.robot_pos[0], self.robot_pos[1])]
        self.optimal_path = []
        self.target_position = None
        
        self.start_time = time.time()
        self.elapsed_time = 0
        self.cleaning_mode = "Q-Learning"
        self.returning_to_dock = False
        
        return self.get_state()
        
    def _create_apartment_layout(self):
        """1. Preset Apartment layout."""
        self.house_layout = np.ones((self.height, self.width)) * self.EMPTY
        self.house_layout[self.charging_dock_pos[1], self.charging_dock_pos[0]] = self.CHARGING_DOCK
        
        # Outer walls
        for x in range(self.width):
            self.house_layout[0, x] = self.WALL
            self.house_layout[self.height-1, x] = self.WALL
        for y in range(self.height):
            self.house_layout[y, 0] = self.WALL
            self.house_layout[y, self.width-1] = self.WALL
        
        # Living room / Kitchen divider
        for y in range(1, 9):
            self.house_layout[y, 10] = self.WALL
        self.house_layout[5, 10] = self.EMPTY
        
        # Hallway
        for x in range(4, 18):
            self.house_layout[9, x] = self.WALL
        self.house_layout[9, 7] = self.EMPTY
        
        # Bedroom 1
        for y in range(10, 14):
            self.house_layout[y, 8] = self.WALL
        self.house_layout[11, 8] = self.EMPTY
        
        # Bedroom 2
        for y in range(10, 14):
            self.house_layout[y, 15] = self.WALL
        self.house_layout[11, 15] = self.EMPTY
        
        # Bathroom wall
        for x in range(11, 18):
            self.house_layout[4, x] = self.WALL
        self.house_layout[4, 14] = self.EMPTY
        
        # Furniture
        for x in range(2, 6):
            self.house_layout[3, x] = self.WALL
        for y in range(3, 5):
            for x in range(12, 14):
                self.house_layout[y, x] = self.WALL
        for y in range(12, 14):
            for x in range(3, 7):
                self.house_layout[y, x] = self.WALL
        for y in range(12, 14):
            for x in range(16, 19):
                self.house_layout[y, x] = self.WALL

    def _create_l_shaped_layout(self):
        """2. L-Shaped Layout: Solid block in top-right creating an L-shaped room."""
        self.house_layout = np.ones((self.height, self.width)) * self.EMPTY
        self.house_layout[self.charging_dock_pos[1], self.charging_dock_pos[0]] = self.CHARGING_DOCK
        
        for x in range(self.width):
            self.house_layout[0, x] = self.WALL
            self.house_layout[self.height-1, x] = self.WALL
        for y in range(self.height):
            self.house_layout[y, 0] = self.WALL
            self.house_layout[y, self.width-1] = self.WALL
            
        # Top-right cutout block
        self.house_layout[1:8, 10:19] = self.WALL
        # Divider with door
        self.house_layout[8:14, 9] = self.WALL
        self.house_layout[10, 9] = self.EMPTY
        # Obstacle pillars
        self.house_layout[3:5, 4:6] = self.WALL
        self.house_layout[11:13, 14:16] = self.WALL

    def _create_open_arena_layout(self):
        """3. Open Arena: Large room with 4 symmetric obstacle pillars."""
        self.house_layout = np.ones((self.height, self.width)) * self.EMPTY
        self.house_layout[self.charging_dock_pos[1], self.charging_dock_pos[0]] = self.CHARGING_DOCK
        
        for x in range(self.width):
            self.house_layout[0, x] = self.WALL
            self.house_layout[self.height-1, x] = self.WALL
        for y in range(self.height):
            self.house_layout[y, 0] = self.WALL
            self.house_layout[y, self.width-1] = self.WALL
            
        # 4 Pillars
        self.house_layout[3:6, 5:8] = self.WALL
        self.house_layout[3:6, 12:15] = self.WALL
        self.house_layout[9:12, 5:8] = self.WALL
        self.house_layout[9:12, 12:15] = self.WALL

    def _create_maze_layout(self):
        """4. Maze Layout: Winding corridors testing advanced obstacle navigation."""
        self.house_layout = np.ones((self.height, self.width)) * self.EMPTY
        self.house_layout[self.charging_dock_pos[1], self.charging_dock_pos[0]] = self.CHARGING_DOCK
        
        for x in range(self.width):
            self.house_layout[0, x] = self.WALL
            self.house_layout[self.height-1, x] = self.WALL
        for y in range(self.height):
            self.house_layout[y, 0] = self.WALL
            self.house_layout[y, self.width-1] = self.WALL
            
        # Horizontal corridors
        self.house_layout[3, 1:16] = self.WALL
        self.house_layout[6, 4:19] = self.WALL
        self.house_layout[9, 1:16] = self.WALL
        self.house_layout[12, 4:19] = self.WALL
        
        # Doorways
        self.house_layout[1:4, 7] = self.WALL
        self.house_layout[2, 7] = self.EMPTY
        self.house_layout[7:10, 12] = self.WALL
        self.house_layout[8, 12] = self.EMPTY
    
    def _create_random_house_layout(self):
        """5. Procedural Random Layout."""
        self.house_layout = np.ones((self.height, self.width)) * self.EMPTY
        self.house_layout[self.charging_dock_pos[1], self.charging_dock_pos[0]] = self.CHARGING_DOCK
        
        for x in range(self.width):
            self.house_layout[0, x] = self.WALL
            self.house_layout[self.height-1, x] = self.WALL
        for y in range(self.height):
            self.house_layout[y, 0] = self.WALL
            self.house_layout[y, self.width-1] = self.WALL
        
        for _ in range(5):
            if random.random() < 0.5:
                y = random.randint(3, self.height - 4)
                wall_length = random.randint(5, self.width - 6)
                start_x = random.randint(1, self.width - wall_length - 1)
                for x in range(start_x, start_x + wall_length):
                    self.house_layout[y, x] = self.WALL
                door_pos = random.randint(start_x + 1, start_x + wall_length - 2)
                self.house_layout[y, door_pos] = self.EMPTY
            else:
                x = random.randint(3, self.width - 4)
                wall_length = random.randint(5, self.height - 6)
                start_y = random.randint(1, self.height - wall_length - 1)
                for y in range(start_y, start_y + wall_length):
                    self.house_layout[y, x] = self.WALL
                door_pos = random.randint(start_y + 1, start_y + wall_length - 2)
                self.house_layout[door_pos, x] = self.EMPTY
        
        for _ in range(8):
            furniture_width = random.randint(1, 3)
            furniture_height = random.randint(1, 3)
            x = random.randint(1, self.width - furniture_width - 1)
            y = random.randint(1, self.height - furniture_height - 1)
            if not (x <= self.charging_dock_pos[0] + 1 and y <= self.charging_dock_pos[1] + 1):
                for fy in range(y, min(y + furniture_height, self.height - 1)):
                    for fx in range(x, min(x + furniture_width, self.width - 1)):
                        self.house_layout[fy, fx] = self.WALL
    
    def _add_dirt(self):
        """Add dirt to all empty cells"""
        for y in range(self.height):
            for x in range(self.width):
                if self.house_layout[y, x] == self.EMPTY:
                    self.house_layout[y, x] = self.DIRTY
        self.house_layout[self.charging_dock_pos[1], self.charging_dock_pos[0]] = self.CHARGING_DOCK
    
    def calculate_coverage(self):
        total_dirty = np.sum(self.house_layout == self.DIRTY) + self.cleaned_cells
        if total_dirty == 0:
            return 1.0
        return self.cleaned_cells / total_dirty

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

    def _find_nearest_dirt_vector(self):
        dirty_indices = np.argwhere(self.house_layout == self.DIRTY)
        if len(dirty_indices) == 0:
            return (0, 0)
        rx, ry = self.robot_pos
        diffs = dirty_indices - np.array([ry, rx])
        dists = np.abs(diffs[:, 0]) + np.abs(diffs[:, 1])
        nearest_idx = np.argmin(dists)
        nearest_dy, nearest_dx = diffs[nearest_idx]
        sign_x = 1 if nearest_dx > 0 else (-1 if nearest_dx < 0 else 0)
        sign_y = 1 if nearest_dy > 0 else (-1 if nearest_dy < 0 else 0)
        return (sign_x, sign_y)

    def get_battery_category(self):
        if self.battery_level <= 20.0:
            return 0  # CRITICAL
        elif self.battery_level <= 45.0:
            return 1  # LOW
        elif self.battery_level <= 75.0:
            return 2  # MEDIUM
        else:
            return 3  # HIGH

    def get_rl_state(self):
        """Return hashable RL state tuple matching roomba_env.py"""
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
    
    def get_state(self):
        """Return the current state for visualization"""
        state = self.house_layout.copy()
        state[self.robot_pos[1], self.robot_pos[0]] = self.ROBOT
        
        rl_state = self.get_rl_state()
        q_vals = self.rl_agent.get_q_values(rl_state)
        
        return {
            'visual_state': state,
            'battery_level': self.battery_level,
            'is_charging': self.is_charging,
            'coverage': self.coverage,
            'facing': self.facing,
            'cleaned_cells': self.cleaned_cells,
            'total_dirty_cells': self.total_dirty_cells,
            'moves': self.moves,
            'elapsed_time': self.elapsed_time,
            'cleaning_mode': self.cleaning_mode,
            'map_layout': self.map_layout,
            'returning_to_dock': self.returning_to_dock,
            'q_values': q_vals,
            'q_states_count': len(self.rl_agent.q_table),
            'model_loaded': self.model_loaded
        }
    
    def update_battery(self, action_taken=True):
        if self.is_at_charging_dock():
            self.is_charging = True
            self.battery_level = min(100.0, self.battery_level + self.charging_rate)
        else:
            self.is_charging = False
            if action_taken:
                self.battery_level = max(0.0, self.battery_level - self.battery_drain_rate)
    
    def is_at_charging_dock(self):
        return self.robot_pos == self.charging_dock_pos
    
    def is_battery_low(self):
        return self.battery_level < self.low_battery_threshold
    
    def step(self, action):
        self.facing = action
        self.last_action = action
        self.animation_progress = 0
        
        if self.battery_level <= 0:
            return self.get_state(), -50.0, True
        
        self.elapsed_time = time.time() - self.start_time
        
        new_x = self.robot_pos[0] + self.ACTIONS[action][0]
        new_y = self.robot_pos[1] + self.ACTIONS[action][1]
        
        if 0 <= new_x < self.width and 0 <= new_y < self.height:
            cell_type = self.house_layout[new_y, new_x]
            if cell_type != self.WALL:
                self.robot_pos = (new_x, new_y)
                self.path_history.append((new_x, new_y))
                self.traffic_map[new_y, new_x] += 1
                
                reward = -0.02
                if cell_type == self.DIRTY:
                    self.house_layout[new_y, new_x] = self.CLEANED
                    self.cleaned_cells += 1
                    reward = 10.0
                
                if self.is_at_charging_dock():
                    reward += 0.5
                
                self.update_battery()
                self.knowledge_map[new_y, new_x] = self.house_layout[new_y, new_x]
                self.moves += 1
                self.coverage = self.calculate_coverage()
                done = self.coverage >= 0.99
                
                return self.get_state(), reward, done
            else:
                self.update_battery(action_taken=False)
                return self.get_state(), -2.0, False
        else:
            self.update_battery(action_taken=False)
            return self.get_state(), -2.0, False
    
    def find_path_to_charging_dock(self):
        if self.is_at_charging_dock():
            self.optimal_path = []
            return True
        start = self.robot_pos
        goal = self.charging_dock_pos
        open_set = []
        heapq.heappush(open_set, (0, start))
        came_from = {}
        g_score = {start: 0}
        f_score = {start: self._heuristic(start, goal)}
        open_set_hash = {start}
        
        while open_set:
            current = heapq.heappop(open_set)[1]
            open_set_hash.remove(current)
            if current == goal:
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start)
                path.reverse()
                self.optimal_path = path
                self.target_position = goal
                return True
            for dx, dy in self.ACTIONS:
                neighbor = (current[0] + dx, current[1] + dy)
                if (0 <= neighbor[0] < self.width and 0 <= neighbor[1] < self.height and 
                    self.house_layout[neighbor[1], neighbor[0]] != self.WALL):
                    tentative_g = g_score.get(current, float('inf')) + 1
                    if tentative_g < g_score.get(neighbor, float('inf')):
                        came_from[neighbor] = current
                        g_score[neighbor] = tentative_g
                        f_score[neighbor] = tentative_g + self._heuristic(neighbor, goal)
                        if neighbor not in open_set_hash:
                            heapq.heappush(open_set, (f_score[neighbor], neighbor))
                            open_set_hash.add(neighbor)
        self.optimal_path = []
        return False
    
    def get_next_move_to_charging_dock(self):
        if self.is_at_charging_dock():
            return None
        if not self.optimal_path or len(self.optimal_path) <= 1:
            success = self.find_path_to_charging_dock()
            if not success or not self.optimal_path:
                valid_actions = []
                for i, (dx, dy) in enumerate(self.ACTIONS):
                    nx, ny = self.robot_pos[0] + dx, self.robot_pos[1] + dy
                    if 0 <= nx < self.width and 0 <= ny < self.height and self.house_layout[ny, nx] != self.WALL:
                        valid_actions.append(i)
                return random.choice(valid_actions) if valid_actions else None
        if len(self.optimal_path) > 1:
            next_pos = self.optimal_path[1]
            dx = next_pos[0] - self.robot_pos[0]
            dy = next_pos[1] - self.robot_pos[1]
            for i, (action_dx, action_dy) in enumerate(self.ACTIONS):
                if dx == action_dx and dy == action_dy:
                    return i
        return None
    
    def _heuristic(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])
    
    def auto_clean(self):
        if self.is_battery_low() and not self.is_at_charging_dock():
            self.returning_to_dock = True
            next_move = self.get_next_move_to_charging_dock()
            if next_move is not None:
                return next_move
        if self.is_at_charging_dock() and self.battery_level > 90:
            self.returning_to_dock = False
        if self.returning_to_dock:
            next_move = self.get_next_move_to_charging_dock()
            if next_move is not None:
                return next_move
        valid_actions = []
        dirty_actions = []
        for i, (dx, dy) in enumerate(self.ACTIONS):
            nx, ny = self.robot_pos[0] + dx, self.robot_pos[1] + dy
            if 0 <= nx < self.width and 0 <= ny < self.height and self.house_layout[ny, nx] != self.WALL:
                valid_actions.append(i)
                if self.house_layout[ny, nx] == self.DIRTY:
                    dirty_actions.append(i)
        if dirty_actions:
            return random.choice(dirty_actions)
        elif valid_actions:
            least_traffic = float('inf')
            best_actions = []
            for action in valid_actions:
                dx, dy = self.ACTIONS[action]
                nx, ny = self.robot_pos[0] + dx, self.robot_pos[1] + dy
                traffic = self.traffic_map[ny, nx]
                if traffic < least_traffic:
                    least_traffic = traffic
                    best_actions = [action]
                elif traffic == least_traffic:
                    best_actions.append(action)
            return random.choice(best_actions)
        return None
    
    def spot_clean(self):
        if self.is_battery_low() and not self.is_at_charging_dock():
            self.returning_to_dock = True
            return self.get_next_move_to_charging_dock()
        dirty_actions = []
        for i, (dx, dy) in enumerate(self.ACTIONS):
            nx, ny = self.robot_pos[0] + dx, self.robot_pos[1] + dy
            if 0 <= nx < self.width and 0 <= ny < self.height and self.house_layout[ny, nx] == self.DIRTY:
                dirty_actions.append(i)
        if dirty_actions:
            return random.choice(dirty_actions)
        valid_actions = []
        for i, (dx, dy) in enumerate(self.ACTIONS):
            nx, ny = self.robot_pos[0] + dx, self.robot_pos[1] + dy
            if 0 <= nx < self.width and 0 <= ny < self.height and self.house_layout[ny, nx] != self.WALL:
                valid_actions.append((i, self.traffic_map[ny, nx]))
        if valid_actions:
            valid_actions.sort(key=lambda x: x[1])
            return valid_actions[0][0]
        return None
    
    def edge_clean(self):
        if self.is_battery_low() and not self.is_at_charging_dock():
            self.returning_to_dock = True
            return self.get_next_move_to_charging_dock()
        right_direction = (self.facing + 1) % 4
        dx, dy = self.ACTIONS[right_direction]
        right_x, right_y = self.robot_pos[0] + dx, self.robot_pos[1] + dy
        has_wall_on_right = (
            right_x < 0 or right_x >= self.width or
            right_y < 0 or right_y >= self.height or
            self.house_layout[right_y, right_x] == self.WALL
        )
        if has_wall_on_right:
            forward_x = self.robot_pos[0] + self.ACTIONS[self.facing][0]
            forward_y = self.robot_pos[1] + self.ACTIONS[self.facing][1]
            if 0 <= forward_x < self.width and 0 <= forward_y < self.height and self.house_layout[forward_y, forward_x] != self.WALL:
                return self.facing
            else:
                return (self.facing - 1) % 4
        else:
            return right_direction

    def q_learning_action(self):
        rl_state = self.get_rl_state()
        return self.rl_agent.get_action(rl_state, training=False)
    
    def get_action_auto(self):
        if self.cleaning_mode == "Q-Learning":
            return self.q_learning_action()
        elif self.cleaning_mode == "Auto":
            return self.auto_clean()
        elif self.cleaning_mode == "Spot":
            return self.spot_clean()
        elif self.cleaning_mode == "Edge":
            return self.edge_clean()
        else:
            return None
    
    def toggle_cleaning_mode(self):
        modes = ["Q-Learning", "Auto", "Spot", "Edge", "Manual"]
        current_index = modes.index(self.cleaning_mode) if self.cleaning_mode in modes else 0
        self.cleaning_mode = modes[(current_index + 1) % len(modes)]
        return self.cleaning_mode


class RoombaVisualizer:
    """Visualizes the Roomba vacuum environment with live RL telemetry."""
    
    # Colors
    WHITE = (255, 255, 255)
    BLACK = (0, 0, 0)
    GRAY = (200, 200, 200)
    DARK_GRAY = (80, 80, 80)
    RED = (235, 60, 60)
    BLUE = (60, 120, 240)
    GREEN = (46, 184, 87)
    YELLOW = (255, 200, 0)
    LIGHT_BROWN = (210, 180, 140)
    TEAL = (0, 140, 140)
    PURPLE = (142, 68, 173)
    ORANGE = (230, 126, 34)
    
    # Button colors
    BUTTON_BLUE = (52, 120, 220)
    BUTTON_GREEN = (40, 167, 69)
    BUTTON_RED = (220, 53, 69)
    BUTTON_PURPLE = (128, 0, 128)
    BUTTON_TEAL = (0, 130, 130)
    
    def __init__(self, cell_size=40):
        pygame.init()
        pygame.font.init()
        
        self.cell_size = cell_size
        self.font = pygame.font.SysFont('Arial', 18, bold=True)
        self.small_font = pygame.font.SysFont('Arial', 13)
        self.button_font = pygame.font.SysFont('Arial', 14, bold=True)
        
        self.robot_images = self.load_robot_images()
        self.screen = None
        self.width = 0
        self.height = 0
        self.path = []
        self.show_path = True
        self.buttons = {}
        self.control_buttons = {}
        self.dock_image = self.create_dock_image()
        self.animation_speed = 0.15
        
    def load_robot_images(self):
        images = []
        robot_size = int(self.cell_size * 0.8)
        for i in range(4):  # UP, RIGHT, DOWN, LEFT
            surface = pygame.Surface((robot_size, robot_size), pygame.SRCALPHA)
            pygame.draw.circle(surface, self.BLUE, (robot_size//2, robot_size//2), robot_size//2)
            if i == 0:  # UP
                points = [(robot_size//2, 2), (robot_size//4, robot_size//2), (3*robot_size//4, robot_size//2)]
            elif i == 1:  # RIGHT
                points = [(robot_size-2, robot_size//2), (robot_size//2, robot_size//4), (robot_size//2, 3*robot_size//4)]
            elif i == 2:  # DOWN
                points = [(robot_size//2, robot_size-2), (robot_size//4, robot_size//2), (3*robot_size//4, robot_size//2)]
            else:  # LEFT
                points = [(2, robot_size//2), (robot_size//2, robot_size//4), (robot_size//2, 3*robot_size//4)]
            pygame.draw.polygon(surface, self.YELLOW, points)
            images.append(surface)
        return images
    
    def create_dock_image(self):
        dock_size = self.cell_size
        surface = pygame.Surface((dock_size, dock_size), pygame.SRCALPHA)
        pygame.draw.rect(surface, self.TEAL, (0, dock_size//2, dock_size, dock_size//2))
        pygame.draw.rect(surface, self.YELLOW, (dock_size//4, dock_size//3, dock_size//2, dock_size//6))
        pygame.draw.circle(surface, self.GREEN, (dock_size//2, dock_size//4), dock_size//10)
        return surface
    
    def setup(self, env):
        self.width = env.width
        self.height = env.height
        grid_width = self.width * self.cell_size
        grid_height = self.height * self.cell_size
        panel_width = 330
        
        window_width = grid_width + panel_width
        window_height = max(grid_height, 660)
        
        self.screen = pygame.display.set_mode((window_width, window_height))
        pygame.display.set_caption("Roomba Reinforcement Learning Simulator")
        
        self.grid_x = 0
        self.grid_y = (window_height - grid_height) // 2 if window_height > grid_height else 0
        self.panel_x = grid_width
        self.panel_y = 0
        
        self.setup_control_buttons(panel_width, env)
        self.path = [(env.robot_pos[0], env.robot_pos[1])]
    
    def setup_control_buttons(self, panel_width, env):
        button_width = panel_width - 40
        button_height = 32
        button_spacing = 6
        y_pos = 12
        
        # Mode Button
        self.buttons['mode'] = {
            'rect': pygame.Rect(self.panel_x + 20, y_pos, button_width, button_height),
            'color': self.BUTTON_PURPLE,
            'text': f"Mode: {env.cleaning_mode}",
            'action': 'toggle_mode'
        }
        y_pos += button_height + button_spacing
        
        # Map Layout Button
        self.buttons['map'] = {
            'rect': pygame.Rect(self.panel_x + 20, y_pos, button_width, button_height),
            'color': self.BUTTON_TEAL,
            'text': f"Map: {env.map_layout.replace('_', ' ').title()}",
            'action': 'toggle_map'
        }
        y_pos += button_height + button_spacing
        
        # Path Button
        self.buttons['path'] = {
            'rect': pygame.Rect(self.panel_x + 20, y_pos, button_width, button_height),
            'color': self.BUTTON_GREEN,
            'text': 'Hide Path',
            'action': 'toggle_path'
        }
        y_pos += button_height + button_spacing
        
        # Reset Button
        self.buttons['reset'] = {
            'rect': pygame.Rect(self.panel_x + 20, y_pos, button_width, button_height),
            'color': self.BUTTON_RED,
            'text': 'Reset Simulation',
            'action': 'reset'
        }
        
        control_size = 45
        control_center_x = self.panel_x + panel_width // 2
        control_center_y = 590
        
        self.control_buttons['up'] = {'rect': pygame.Rect(control_center_x - control_size//2, control_center_y - control_size, control_size, control_size), 'color': self.BUTTON_BLUE, 'text': '↑', 'action': 0}
        self.control_buttons['right'] = {'rect': pygame.Rect(control_center_x + control_size//2, control_center_y - control_size//2, control_size, control_size), 'color': self.BUTTON_BLUE, 'text': '→', 'action': 1}
        self.control_buttons['down'] = {'rect': pygame.Rect(control_center_x - control_size//2, control_center_y + control_size//2, control_size, control_size), 'color': self.BUTTON_BLUE, 'text': '↓', 'action': 2}
        self.control_buttons['left'] = {'rect': pygame.Rect(control_center_x - control_size*3//2, control_center_y - control_size//2, control_size, control_size), 'color': self.BUTTON_BLUE, 'text': '←', 'action': 3}

    def draw(self, env_state, robot_pos, last_pos=None, animation_progress=0):
        self.screen.fill(self.WHITE)
        self.draw_grid(env_state['visual_state'], robot_pos, last_pos, animation_progress)
        self.draw_control_panel(env_state)
        pygame.display.flip()

    def draw_grid(self, state, robot_pos, last_pos=None, animation_progress=0):
        for y in range(self.height):
            for x in range(self.width):
                cell_x = self.grid_x + x * self.cell_size
                cell_y = self.grid_y + y * self.cell_size
                cell_value = state[y, x]
                
                if cell_value == RoombaEnvironment.WALL:
                    pygame.draw.rect(self.screen, self.DARK_GRAY, (cell_x, cell_y, self.cell_size, self.cell_size))
                elif cell_value == RoombaEnvironment.DIRTY:
                    pygame.draw.rect(self.screen, self.LIGHT_BROWN, (cell_x, cell_y, self.cell_size, self.cell_size))
                elif cell_value == RoombaEnvironment.CHARGING_DOCK:
                    pygame.draw.rect(self.screen, self.WHITE, (cell_x, cell_y, self.cell_size, self.cell_size))
                    self.screen.blit(self.dock_image, (cell_x, cell_y))
                else:
                    pygame.draw.rect(self.screen, self.WHITE, (cell_x, cell_y, self.cell_size, self.cell_size))
                
                pygame.draw.rect(self.screen, self.GRAY, (cell_x, cell_y, self.cell_size, self.cell_size), 1)
        
        # Path
        if self.show_path and len(self.path) > 1:
            for i in range(1, len(self.path)):
                p_start = (self.grid_x + self.path[i-1][0]*self.cell_size + self.cell_size//2, self.grid_y + self.path[i-1][1]*self.cell_size + self.cell_size//2)
                p_end = (self.grid_x + self.path[i][0]*self.cell_size + self.cell_size//2, self.grid_y + self.path[i][1]*self.cell_size + self.cell_size//2)
                pygame.draw.line(self.screen, (230, 80, 80), p_start, p_end, 2)
        
        # Robot
        facing = int(state.get('facing', 0)) % 4 if isinstance(state, dict) else 0
        if animation_progress > 0 and last_pos:
            interp_x = last_pos[0] + (robot_pos[0] - last_pos[0]) * animation_progress
            interp_y = last_pos[1] + (robot_pos[1] - last_pos[1]) * animation_progress
            rx = self.grid_x + interp_x * self.cell_size + (self.cell_size - self.robot_images[0].get_width()) // 2
            ry = self.grid_y + interp_y * self.cell_size + (self.cell_size - self.robot_images[0].get_height()) // 2
        else:
            rx = self.grid_x + robot_pos[0] * self.cell_size + (self.cell_size - self.robot_images[0].get_width()) // 2
            ry = self.grid_y + robot_pos[1] * self.cell_size + (self.cell_size - self.robot_images[0].get_height()) // 2
            
        self.screen.blit(self.robot_images[facing], (rx, ry))

    def draw_control_panel(self, state):
        panel_rect = pygame.Rect(self.panel_x, self.panel_y, self.screen.get_width() - self.panel_x, self.screen.get_height())
        pygame.draw.rect(self.screen, (245, 247, 250), panel_rect)
        pygame.draw.line(self.screen, self.DARK_GRAY, (self.panel_x, 0), (self.panel_x, self.screen.get_height()), 2)
        
        # Buttons
        for b_name, b_data in self.buttons.items():
            if b_name == 'mode':
                b_data['text'] = f"Mode: {state['cleaning_mode']}"
            elif b_name == 'map':
                b_data['text'] = f"Map: {state['map_layout'].replace('_', ' ').title()}"
            self.draw_button(b_data)
        
        y_pos = 170
        
        # Status Card
        card_rect = pygame.Rect(self.panel_x + 15, y_pos, 300, 160)
        pygame.draw.rect(self.screen, self.WHITE, card_rect, border_radius=8)
        pygame.draw.rect(self.screen, self.GRAY, card_rect, 1, border_radius=8)
        
        card_y = y_pos + 8
        # Battery
        bat = state['battery_level']
        bat_color = self.GREEN if bat > 20 else self.RED
        b_txt = self.font.render(f"Battery: {bat:.1f}%", True, bat_color)
        self.screen.blit(b_txt, (self.panel_x + 25, card_y))
        card_y += 24
        
        # Battery Bar
        pygame.draw.rect(self.screen, self.GRAY, (self.panel_x + 25, card_y, 280, 11), border_radius=4)
        fill_w = int(278 * (bat / 100))
        if fill_w > 0:
            pygame.draw.rect(self.screen, bat_color, (self.panel_x + 26, card_y + 1, fill_w, 9), border_radius=3)
        card_y += 20
        
        # Coverage
        cov = state['coverage'] * 100
        c_txt = self.font.render(f"Coverage: {cov:.1f}%", True, self.BLACK)
        self.screen.blit(c_txt, (self.panel_x + 25, card_y))
        card_y += 24
        
        # Coverage Bar
        pygame.draw.rect(self.screen, self.GRAY, (self.panel_x + 25, card_y, 280, 11), border_radius=4)
        cov_w = int(278 * (cov / 100))
        if cov_w > 0:
            pygame.draw.rect(self.screen, self.BLUE, (self.panel_x + 26, card_y + 1, cov_w, 9), border_radius=3)
        card_y += 18
        
        # Stats row
        st_txt = self.small_font.render(f"Cleaned: {state['cleaned_cells']}/{state['total_dirty_cells']}  |  Moves: {state['moves']}", True, self.DARK_GRAY)
        self.screen.blit(st_txt, (self.panel_x + 25, card_y))
        card_y += 18
        
        status_str = "Status: "
        if state['returning_to_dock']:
            status_str += "Returning to Dock"
        elif state['is_charging']:
            status_str += "Charging..." if bat < 100 else "Fully Charged"
        else:
            status_str += "Cleaning Active"
        stat_s = self.small_font.render(status_str, True, self.TEAL)
        self.screen.blit(stat_s, (self.panel_x + 25, card_y))
        
        y_pos += 175
        
        # RL Telemetry Card
        q_card = pygame.Rect(self.panel_x + 15, y_pos, 300, 155)
        pygame.draw.rect(self.screen, self.WHITE, q_card, border_radius=8)
        pygame.draw.rect(self.screen, self.GRAY, q_card, 1, border_radius=8)
        
        q_title = self.font.render("Q-Learning Agent Telemetry", True, self.PURPLE)
        self.screen.blit(q_title, (self.panel_x + 25, y_pos + 8))
        
        model_st = "Model: Trained Q-Table Loaded" if state.get('model_loaded') else "Model: Untrained"
        m_color = self.GREEN if state.get('model_loaded') else self.RED
        m_surf = self.small_font.render(f"{model_st} ({state.get('q_states_count', 0)} states)", True, m_color)
        self.screen.blit(m_surf, (self.panel_x + 25, y_pos + 32))
        
        q_vals = state.get('q_values', np.zeros(4))
        best_act = int(np.argmax(q_vals)) if len(q_vals) == 4 else -1
        
        action_names = ["UP", "RIGHT", "DOWN", "LEFT"]
        qy = y_pos + 54
        for i, name in enumerate(action_names):
            val = q_vals[i]
            is_best = (i == best_act)
            txt_color = self.GREEN if is_best else self.BLACK
            prefix = "[BEST] " if is_best else "       "
            line = self.small_font.render(f"{prefix}{name:5s}: {val:+.2f}", True, txt_color)
            self.screen.blit(line, (self.panel_x + 25, qy))
            qy += 22

        if state['cleaning_mode'] == "Manual":
            for b_name, b_data in self.control_buttons.items():
                self.draw_button(b_data)

    def draw_button(self, button_data):
        pygame.draw.rect(self.screen, button_data['color'], button_data['rect'], border_radius=6)
        pygame.draw.rect(self.screen, self.DARK_GRAY, button_data['rect'], 1, border_radius=6)
        text_surface = self.button_font.render(button_data['text'], True, self.WHITE)
        text_rect = text_surface.get_rect(center=button_data['rect'].center)
        self.screen.blit(text_surface, text_rect)

    def handle_button_click(self, pos, env):
        for button_name, button_data in self.buttons.items():
            if button_data['rect'].collidepoint(pos):
                if button_data['action'] == 'toggle_mode':
                    mode = env.toggle_cleaning_mode()
                    button_data['text'] = f"Mode: {mode}"
                    return True
                elif button_data['action'] == 'toggle_map':
                    new_map = env.toggle_map_layout()
                    button_data['text'] = f"Map: {new_map.replace('_', ' ').title()}"
                    self.path = [(env.robot_pos[0], env.robot_pos[1])]
                    return True
                elif button_data['action'] == 'toggle_path':
                    self.show_path = not self.show_path
                    button_data['text'] = "Show Path" if not self.show_path else "Hide Path"
                    return True
                elif button_data['action'] == 'reset':
                    return 'reset'
        
        if env.cleaning_mode == "Manual":
            for button_name, button_data in self.control_buttons.items():
                if button_data['rect'].collidepoint(pos):
                    return button_data['action']
        return False

    def update_path(self, robot_pos):
        self.path.append(robot_pos)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Roomba RL Simulation & Telemetry Visualizer")
    parser.add_argument("--model", type=str, default="trained_q_table.pkl", help="Path to trained Q-table model")
    parser.add_argument("--map", type=str, default="apartment", choices=["apartment", "l_shaped", "open_arena", "maze", "random"], help="Room layout shape")
    args = parser.parse_args()

    env = RoombaEnvironment(width=20, height=15, map_layout=args.map)
    if args.model != "trained_q_table.pkl" and os.path.exists(args.model):
        env.load_rl_model(args.model)
        
    visualizer = RoombaVisualizer(cell_size=40)
    visualizer.setup(env)
    
    clock = pygame.time.Clock()
    running = True
    done = False
    last_step_time = time.time()
    step_delay = 0.15
    
    last_pos = None
    action = None
    animation_progress = 0
    
    while running:
        current_time = time.time()
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    button_result = visualizer.handle_button_click(event.pos, env)
                    if button_result == 'reset':
                        env.reset()
                        if args.model and os.path.exists(args.model):
                            env.load_rl_model(args.model)
                        visualizer.path = [(env.robot_pos[0], env.robot_pos[1])]
                        done = False
                    elif isinstance(button_result, int):
                        action = button_result
                        last_pos = env.robot_pos
                        animation_progress = 0
                        state, reward, done = env.step(action)
                        visualizer.update_path((env.robot_pos[0], env.robot_pos[1]))
            
            elif event.type == pygame.KEYDOWN:
                if env.cleaning_mode == "Manual":
                    key_map = {pygame.K_UP: 0, pygame.K_RIGHT: 1, pygame.K_DOWN: 2, pygame.K_LEFT: 3}
                    if event.key in key_map:
                        action = key_map[event.key]
                        last_pos = env.robot_pos
                        animation_progress = 0
                        state, reward, done = env.step(action)
                        visualizer.update_path((env.robot_pos[0], env.robot_pos[1]))
        
        if not done and env.cleaning_mode != "Manual":
            if current_time - last_step_time >= step_delay:
                action = env.get_action_auto()
                if action is not None:
                    last_pos = env.robot_pos
                    animation_progress = 0
                    state, reward, done = env.step(action)
                    visualizer.update_path((env.robot_pos[0], env.robot_pos[1]))
                last_step_time = current_time
        
        if action is not None:
            animation_progress = min(1.0, (current_time - last_step_time) / visualizer.animation_speed)
        
        state = env.get_state()
        visualizer.draw(state, (env.robot_pos[0], env.robot_pos[1]), last_pos, animation_progress)
        clock.tick(60)
    
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()