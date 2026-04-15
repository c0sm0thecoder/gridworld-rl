"""Q-Learning Agent for GridWorld exploration.

Each world is 40x40 = 1600 states, 4 actions (N/S/E/W).
"""

import json
import random
import os
from collections import defaultdict

# Actions
ACTIONS = ['N', 'S', 'E', 'W']
ACTION_TO_IDX = {'N': 0, 'S': 1, 'E': 2, 'W': 3}

# Grid size
GRID_SIZE = 40

# Q-learning parameters
ALPHA = 0.2          # Learning rate (higher for faster learning)
GAMMA = 0.95         # Discount factor
EPSILON_START = 1.0  # Initial exploration rate
EPSILON_MIN = 0.1    # Minimum exploration rate
EPSILON_DECAY = 0.99 # Decay rate per episode


class QLearningAgent:
    """Q-Learning agent for GridWorld."""

    def __init__(self, world_id, q_dir="q_data"):
        """Initialize agent for a specific world."""
        self.world_id = str(world_id)
        self.q_dir = q_dir
        self.q_file = os.path.join(q_dir, f"world_{world_id}.json")

        # Create q_data directory if it doesn't exist
        os.makedirs(q_dir, exist_ok=True)

        # Q-table: {state_str: [q_N, q_S, q_E, q_W]}
        self.q_table = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])

        # Exploration rate (per world)
        self.epsilon = EPSILON_START

        # Statistics
        self.episodes = 0
        self.total_reward = 0
        self.total_moves = 0

        # Load existing Q-values if available
        self.load()

    def state_key(self, state):
        """Convert state (x, y) to string key."""
        return f"{state[0]}:{state[1]}"

    def get_q_values(self, state):
        """Get Q-values for a state."""
        return self.q_table[self.state_key(state)]

    def choose_action(self, state):
        """Choose action using epsilon-greedy policy."""
        # Exploration
        if random.random() < self.epsilon:
            return random.choice(ACTIONS)

        # Exploitation - choose best action
        q_vals = self.get_q_values(state)
        best_q = max(q_vals)
        best_actions = [a for a, q in zip(ACTIONS, q_vals) if q == best_q]
        return random.choice(best_actions)

    def update(self, state, action, reward, next_state, done=False):
        """Update Q-value using Q-learning update rule.

        Q(s,a) = Q(s,a) + alpha * (reward + gamma * max_a' Q(s',a') - Q(s,a))
        """
        state_key = self.state_key(state)
        action_idx = ACTION_TO_IDX[action]

        # Current Q-value
        current_q = self.q_table[state_key][action_idx]

        # Max Q-value for next state
        if done:
            max_next_q = 0
        else:
            max_next_q = max(self.get_q_values(next_state))

        # Q-learning update
        new_q = current_q + ALPHA * (reward + GAMMA * max_next_q - current_q)
        self.q_table[state_key][action_idx] = new_q

        # Track stats
        self.total_reward += reward
        self.total_moves += 1

    def end_episode(self):
        """Called at end of episode - decay epsilon and save."""
        self.episodes += 1
        self.epsilon = max(EPSILON_MIN, self.epsilon * EPSILON_DECAY)
        self.save()

    def save(self):
        """Save Q-values to file."""
        data = {
            'world_id': self.world_id,
            'q_table': dict(self.q_table),
            'epsilon': self.epsilon,
            'episodes': self.episodes,
            'total_reward': self.total_reward,
            'total_moves': self.total_moves,
        }
        with open(self.q_file, 'w') as f:
            json.dump(data, f, indent=2)

    def load(self):
        """Load Q-values from file."""
        if os.path.exists(self.q_file):
            try:
                with open(self.q_file, 'r') as f:
                    data = json.load(f)
                for k, v in data.get('q_table', {}).items():
                    self.q_table[k] = v
                self.epsilon = data.get('epsilon', EPSILON_START)
                self.episodes = data.get('episodes', 0)
                self.total_reward = data.get('total_reward', 0)
                self.total_moves = data.get('total_moves', 0)
                print(f"Loaded Q-values for world {self.world_id}:")
                print(f"  States: {len(self.q_table)}, Episodes: {self.episodes}")
                print(f"  Epsilon: {self.epsilon:.3f}, Total moves: {self.total_moves}")
            except Exception as e:
                print(f"Error loading Q-values: {e}")

    def print_stats(self):
        """Print agent statistics."""
        avg_reward = self.total_reward / max(1, self.total_moves)
        print(f"\nAgent Stats for World {self.world_id}:")
        print(f"  Episodes: {self.episodes}")
        print(f"  States explored: {len(self.q_table)}/1600")
        print(f"  Epsilon: {self.epsilon:.3f}")
        print(f"  Total moves: {self.total_moves}")
        print(f"  Total reward: {self.total_reward:.2f}")
        print(f"  Avg reward/move: {avg_reward:.4f}")

    def get_best_action(self, state):
        """Get the best action for a state (no exploration)."""
        q_vals = self.get_q_values(state)
        best_q = max(q_vals)
        best_actions = [a for a, q in zip(ACTIONS, q_vals) if q == best_q]
        return random.choice(best_actions)

    def get_policy_summary(self):
        """Get a summary of the learned policy."""
        if not self.q_table:
            return "No policy learned yet."

        summary = []
        for state_key, q_vals in sorted(self.q_table.items()):
            best_idx = q_vals.index(max(q_vals))
            best_action = ACTIONS[best_idx]
            summary.append(f"  {state_key}: {best_action} (Q={max(q_vals):.2f})")

        return "\n".join(summary[:20])  # Show first 20 states
