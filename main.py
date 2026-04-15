"""GridWorld Exploration using Reinforcement Learning.

Usage:
    python main.py location              # Get current world/state
    python main.py enter <world_id>      # Enter a world (0-9)
    python main.py move <world_id> <N|S|E|W>  # Make a move
    python main.py explore <world_id> [steps] # Auto-explore with Q-learning
    python main.py runs [count]          # Get last N runs with scores
    python main.py score                 # Get team score

Team ID: 1506
Worlds: 0-9 (40x40 each), World 0 is for testing
Rate limits: 1 enter/10min, 1 move/15sec
"""

import sys
import time
from api_client import get_gw, post_gw, get_score
from agent import QLearningAgent, ACTIONS

TEAM_ID = "1506"
MOVE_DELAY = 15  # seconds between moves (API rate limit)


def cmd_location():
    """Get current world and state."""
    result = get_gw({"type": "location", "teamId": TEAM_ID})
    print(f"Response: {result}")
    if result.get("world") == "-1":
        print("Not in any world. You can enter a world.")
    else:
        print(f"World: {result.get('world')}, State: {result.get('state')}")
    return result


def cmd_enter(world_id):
    """Enter a world."""
    print(f"Entering world {world_id}...")
    result = post_gw({
        "type": "enter",
        "worldId": world_id,
        "teamId": TEAM_ID,
    })
    print(f"Response: {result}")
    return result


def cmd_move(world_id, action):
    """Make a move in the world."""
    action = action.upper()
    if action not in ACTIONS:
        print(f"Invalid action: {action}. Use N/S/E/W")
        return None

    result = post_gw({
        "type": "move",
        "worldId": world_id,
        "teamId": TEAM_ID,
        "move": action,
    })
    print(f"Response: {result}")
    return result


def cmd_runs(count=10):
    """Get last N runs with scores."""
    result = get_score({
        "type": "runs",
        "teamId": TEAM_ID,
        "count": count,
    })
    print(f"Last {count} runs:")
    runs = result.get("runs", [])
    for run in runs:
        print(f"  Run {run.get('runId')}: World {run.get('gworldId')}, "
              f"Score: {run.get('score')}, Moves: {run.get('moves')}")
    return result


def cmd_score():
    """Get team score."""
    result = get_score({
        "type": "score",
        "teamId": TEAM_ID,
    })
    print(f"Score: {result}")
    return result


def cmd_explore(world_id, max_steps=100):
    """Auto-explore world using Q-learning."""
    print(f"Starting Q-learning exploration of world {world_id}")
    print(f"Max steps: {max_steps}, Move delay: {MOVE_DELAY}s")
    print("=" * 50)

    agent = QLearningAgent(world_id)
    agent.print_stats()

    # Check current location
    loc = get_gw({"type": "location", "teamId": TEAM_ID})
    current_world = loc.get("world", "-1")

    # Enter world if not already in it
    if current_world == "-1":
        print(f"\nEntering world {world_id}...")
        enter_result = post_gw({
            "type": "enter",
            "worldId": world_id,
            "teamId": TEAM_ID,
        })
        print(f"Enter result: {enter_result}")
        if enter_result.get("code") != "OK":
            print("Failed to enter world!")
            return

        # Get initial state after entering
        loc = get_gw({"type": "location", "teamId": TEAM_ID})
        print(f"Initial location: {loc}")
    elif current_world != str(world_id):
        print(f"Already in world {current_world}, need to finish that first!")
        return

    # Parse initial state
    state_str = loc.get("state", "0:0")
    state = parse_state(state_str)
    print(f"Starting state: {state}")

    episode_reward = 0
    steps = 0

    while steps < max_steps:
        # Choose action using Q-learning
        action = agent.choose_action(state)
        print(f"\nStep {steps + 1}: State={state}, Action={action}")

        # Make move
        result = post_gw({
            "type": "move",
            "worldId": world_id,
            "teamId": TEAM_ID,
            "move": action,
        })
        print(f"  Result: {result}")

        if result.get("code") != "OK":
            print("  Move failed!")
            break

        # Parse reward and new state
        reward = float(result.get("reward", 0))
        new_state_str = result.get("newState", {})

        # Handle different response formats
        if isinstance(new_state_str, dict):
            new_state = (int(new_state_str.get("x", 0)), int(new_state_str.get("y", 0)))
        elif isinstance(new_state_str, str):
            new_state = parse_state(new_state_str)
        else:
            new_state = state  # Stay in place if can't parse

        print(f"  Reward: {reward}, New State: {new_state}")

        # Update Q-values
        agent.update(state, action, reward, new_state)
        episode_reward += reward
        steps += 1
        state = new_state

        # Check if episode ended (might return to world -1)
        # For now, just continue until max_steps

        # Rate limiting - wait before next move
        if steps < max_steps:
            print(f"  Waiting {MOVE_DELAY}s before next move...")
            time.sleep(MOVE_DELAY)

    # Save Q-values
    agent.end_episode()
    print(f"\n{'=' * 50}")
    print(f"Exploration complete!")
    print(f"Steps: {steps}, Episode reward: {episode_reward:.2f}")
    agent.print_stats()


def parse_state(state_str):
    """Parse state string to (x, y) tuple."""
    if not state_str:
        return (0, 0)
    # Handle "x:y" format
    if ":" in str(state_str):
        parts = str(state_str).split(":")
        return (int(parts[0]), int(parts[1]))
    # Handle "x,y" format
    if "," in str(state_str):
        parts = str(state_str).split(",")
        return (int(parts[0]), int(parts[1]))
    return (0, 0)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return

    command = sys.argv[1].lower()

    if command == "location":
        cmd_location()
    elif command == "enter":
        if len(sys.argv) < 3:
            print("Usage: python main.py enter <world_id>")
            return
        cmd_enter(sys.argv[2])
    elif command == "move":
        if len(sys.argv) < 4:
            print("Usage: python main.py move <world_id> <N|S|E|W>")
            return
        cmd_move(sys.argv[2], sys.argv[3])
    elif command == "explore":
        if len(sys.argv) < 3:
            print("Usage: python main.py explore <world_id> [max_steps]")
            return
        steps = int(sys.argv[3]) if len(sys.argv) > 3 else 100
        cmd_explore(sys.argv[2], steps)
    elif command == "runs":
        count = int(sys.argv[2]) if len(sys.argv) > 2 else 10
        cmd_runs(count)
    elif command == "score":
        cmd_score()
    else:
        print(f"Unknown command: {command}")
        print(__doc__)


if __name__ == "__main__":
    main()
