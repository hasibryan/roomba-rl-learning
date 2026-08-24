import os
import pickle
from collections import defaultdict
import numpy as np


class QLearningAgent:
    """
    CPU-efficient Tabular Q-Learning Agent for the Roomba environment.
    
    Uses Bellman optimality equation for temporal difference learning:
    Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]
    """
    def __init__(
        self,
        num_actions=4,
        alpha=0.1,
        gamma=0.95,
        epsilon=1.0,
        epsilon_min=0.02,
        epsilon_decay=0.999
    ):
        self.num_actions = num_actions
        self.alpha = float(alpha)          # Learning rate
        self.gamma = float(gamma)          # Discount factor
        self.epsilon = float(epsilon)      # Exploration rate
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        
        # Q-table: maps state tuple -> np.ndarray of shape (num_actions,)
        self.q_table = defaultdict(lambda: np.zeros(self.num_actions, dtype=np.float32))
        
        # Metrics tracking
        self.total_updates = 0

    def get_action(self, state, training=True):
        """
        Select action using epsilon-greedy policy during training,
        or pure greedy policy during evaluation.
        """
        state_key = self._format_state(state)
        
        if training and np.random.rand() < self.epsilon:
            # Explore: random action
            return int(np.random.randint(self.num_actions))
        
        # Exploit: choose best action according to Q-table
        q_vals = self.q_table[state_key]
        max_q = np.max(q_vals)
        best_actions = np.where(q_vals == max_q)[0]
        return int(np.random.choice(best_actions))

    def update(self, state, action, reward, next_state, done):
        """
        Perform a Q-learning update step.
        """
        state_key = self._format_state(state)
        next_state_key = self._format_state(next_state)
        
        current_q = self.q_table[state_key][action]
        
        if done:
            target = reward
        else:
            best_next_q = np.max(self.q_table[next_state_key])
            target = reward + self.gamma * best_next_q
            
        td_error = target - current_q
        self.q_table[state_key][action] += self.alpha * td_error
        self.total_updates += 1
        return td_error

    def decay_epsilon(self):
        """Decay exploration rate epsilon towards epsilon_min."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def get_q_values(self, state):
        """Get array of Q-values for all actions in given state."""
        state_key = self._format_state(state)
        return self.q_table[state_key].copy()

    def _format_state(self, state):
        """Convert state representation into a hashable tuple."""
        if isinstance(state, tuple):
            return state
        elif isinstance(state, list):
            return tuple(self._format_state(x) if isinstance(x, (list, tuple)) else x for x in state)
        elif isinstance(state, np.ndarray):
            return tuple(state.flatten().tolist())
        return state

    def save(self, filepath):
        """Save Q-table and hyperparameters to a file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        data = {
            'q_table': dict(self.q_table),
            'num_actions': self.num_actions,
            'alpha': self.alpha,
            'gamma': self.gamma,
            'epsilon': self.epsilon,
            'epsilon_min': self.epsilon_min,
            'epsilon_decay': self.epsilon_decay,
            'total_updates': self.total_updates
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

    def load(self, filepath):
        """Load Q-table and hyperparameters from a file."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found at: {filepath}")
        
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            
        self.q_table = defaultdict(lambda: np.zeros(self.num_actions, dtype=np.float32), data['q_table'])
        self.num_actions = data.get('num_actions', 4)
        self.alpha = data.get('alpha', self.alpha)
        self.gamma = data.get('gamma', self.gamma)
        self.epsilon = data.get('epsilon', self.epsilon)
        self.epsilon_min = data.get('epsilon_min', self.epsilon_min)
        self.epsilon_decay = data.get('epsilon_decay', self.epsilon_decay)
        self.total_updates = data.get('total_updates', 0)
        return self
