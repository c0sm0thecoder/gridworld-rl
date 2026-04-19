"""GridWorld Exploration using Reinforcement Learning.

Usage:
    python main.py location              # Get current world/state
    python main.py enter <world_id>      # Enter a world (0-9)
    python main.py move <world_id> <N|S|E|W>  # Make a single move
    python main.py explore <world_id> [steps] # Auto-explore with Dyna-Q
    python main.py runs [count]          # Get last N runs with scores
    python main.py score                 # Get team score
    python main.py show <world_id>       # Print learned policy summary

Team ID: 1506. Worlds 0-9 (40x40). World 0 is for testing.
Rate limits: 1 enter / 10 min, 1 move / 15 sec.
"""

import sys
import time

from api_client import get_gw, post_gw, get_score
from agent import QLearningAgent, ACTIONS, GRID_SIZE

# Force line-buffered stdout so `tee` and log files see output in real time
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

TEAM_ID = "1506"
MOVE_DELAY = 15


# ---------- helpers ----------
def parse_state(raw):
    """Accept dict {'x':..,'y':..}, 'x:y', or 'x,y' and return (int,int)."""
    if raw is None or raw == "":
        return None
    if isinstance(raw, dict):
        return (int(raw.get("x", 0)), int(raw.get("y", 0)))
    s = str(raw)
    sep = ":" if ":" in s else ("," if "," in s else None)
    if sep is None:
        return (0, 0)
    a, b = s.split(sep)
    return (int(a), int(b))


def parse_move_result(result):
    """Extract (reward, scoreIncrement, new_state_or_None, done)."""
    reward = float(result.get("reward", 0))
    score_inc = float(result.get("scoreIncrement", 0))
    raw = result.get("newState")
    done = raw is None or raw == "" or raw == "null"
    new_state = None if done else parse_state(raw)
    return reward, score_inc, new_state, done


# ---------- CLI ----------
def cmd_location():
    r = get_gw({"type": "location", "teamId": TEAM_ID})
    print(r)
    return r


def cmd_enter(world_id):
    r = post_gw({"type": "enter", "worldId": world_id, "teamId": TEAM_ID})
    print(r)
    return r


def cmd_move(world_id, action):
    action = action.upper()
    if action not in ACTIONS:
        print(f"Invalid action {action}; use N/S/E/W")
        return None
    r = post_gw({"type": "move", "worldId": world_id, "teamId": TEAM_ID, "move": action})
    print(r)
    return r


def cmd_runs(count=10):
    r = get_score({"type": "runs", "teamId": TEAM_ID, "count": count})
    runs = r.get("runs", [])
    print(f"Last {len(runs)} runs:")
    for run in runs:
        print(f"  #{run.get('runId')}  w{run.get('gworldId')}  "
              f"score={float(run.get('score', 0)):+.4f}  moves={run.get('moves')}")
    return r


def cmd_score():
    r = get_score({"type": "score", "teamId": TEAM_ID})
    print(r)
    return r


def cmd_plan(world_id, steps=100000):
    """Offline priority-sweep planning from the saved model (no API calls)."""
    agent = QLearningAgent(world_id)
    agent.stats()
    # Force a full row-refresh: call _apply_update on every (s,a) in the model.
    # This ensures untried actions at every state get their V_MAX back,
    # propagating optimism / hazard values correctly.
    from agent import ACTION_TO_IDX, PRIORITY_THRESHOLD
    t0 = time.time()
    for mk in list(agent.model):
        sk, a = mk.split("|", 1)
        agent._apply_update(sk, a)
    print(f"Full row-refresh over {len(agent.model)} (s,a) pairs; {time.time()-t0:.2f}s")
    print(f"Running up to {steps} priority sweeps...")
    t0 = time.time()
    done = agent.plan(steps)
    print(f"Did {done} priority-sweep updates in {time.time()-t0:.2f}s")
    agent.save()
    agent.stats()


def cmd_show(world_id):
    agent = QLearningAgent(world_id)
    agent.stats()
    print("\nTop-valued states (first 30):")
    ranked = sorted(agent.q.items(), key=lambda kv: -max(kv[1]))[:30]
    for sk, q in ranked:
        best = ACTIONS[q.index(max(q))]
        print(f"  {sk}  best={best}  Q={max(q):+.3f}  "
              f"N={q[0]:+.2f} S={q[1]:+.2f} E={q[2]:+.2f} W={q[3]:+.2f}")
    if agent.goals:
        print(f"\nKnown goal transitions:")
        for mk, r in agent.goals.items():
            print(f"  {mk}  reward={r:+.2f}")


def cmd_exploit(world_id, max_steps=200):
    """Run world in pure exploit mode — follow learned policy to goal.

    Prerequisite: at least one goal found in this world. Agent uses
    non-optimistic Q and no exploration.
    """
    print(f"=== EXPLOIT run: world {world_id}, up to {max_steps} steps ===")
    agent = QLearningAgent(world_id)
    if not agent.goals:
        print("ERROR: no known goals for this world. Run 'explore' first.")
        return
    agent.exploit_mode = True
    print(f"Known goals: {agent.goals}")
    print("Recomputing Q without optimism...")
    # Seed pq from whole model, re-plan under non-optimistic rules
    from agent import ACTION_TO_IDX, PRIORITY_THRESHOLD
    for mk in agent.model:
        sk, a = mk.split("|", 1)
        old = agent.q[sk][ACTION_TO_IDX[a]]
        new = agent._expected_q(sk, a)
        if abs(new - old) >= PRIORITY_THRESHOLD:
            agent._enqueue(sk, a, abs(new - old))
    planned = agent.plan(500_000)
    print(f"  [re-planned {planned} updates under exploit mode]")
    _run_episode(world_id, agent, max_steps, label="exploit")


def _run_episode(world_id, agent, max_steps, label="explore"):
    """Run one episode: locate/enter world, step until terminal or max_steps."""
    loc = get_gw({"type": "location", "teamId": TEAM_ID})
    cur_world = str(loc.get("world", "-1"))
    state = None

    if cur_world == "-1":
        print(f"Entering world {world_id}...")
        enter = post_gw({"type": "enter", "worldId": world_id, "teamId": TEAM_ID})
        print(f"  -> {enter}")
        if enter.get("code") != "OK":
            print("Enter failed!")
            return
        agent.current_run_id = enter.get("runId")
        state = parse_state(enter.get("state", "0:0"))
    elif cur_world != str(world_id):
        print(f"Already in world {cur_world} — finish that run first.")
        return
    else:
        state = parse_state(loc.get("state", "0:0"))
        print(f"Resuming in world {world_id} at {state}")

    if state is None:
        state = (0, 0)

    ep_reward = 0.0
    ep_score = 0.0
    steps = 0
    done = False
    start = time.time()

    while steps < max_steps:
        action = agent.choose_action(state)
        agent.throttle(MOVE_DELAY)

        res = post_gw({"type": "move", "worldId": world_id,
                       "teamId": TEAM_ID, "move": action})
        if res.get("code") != "OK":
            print(f"  [move failed] {res}")
            break

        reward, score_inc, new_state, done = parse_move_result(res)
        new_state_for_update = state if done else new_state

        agent.update(state, action, reward, new_state_for_update, done, score_inc)
        ep_reward += reward
        ep_score += score_inc
        steps += 1

        tag = "GOAL" if done else ("WALL" if new_state_for_update == state else "    ")
        print(f"  [{steps:3d}] {state} -{action}-> "
              f"{'--' if done else new_state_for_update}  "
              f"r={reward:+.3f} sc={score_inc:+.3f}  {tag}")

        agent.save()
        if done:
            print(f"  Reached terminal at {state} via {action}, reward={reward}")
            break
        state = new_state_for_update

    if done:
        agent.end_episode()
    else:
        print(f"  [mid-run save — not decaying epsilon]")
        from agent import ACTION_TO_IDX, PRIORITY_THRESHOLD
        for mk in agent.model:
            sk, a = mk.split("|", 1)
            old = agent.q[sk][ACTION_TO_IDX[a]]
            new = agent._expected_q(sk, a)
            if abs(new - old) >= PRIORITY_THRESHOLD:
                agent._enqueue(sk, a, abs(new - old))
        planned = agent.plan(100_000)
        print(f"  [planned {planned} updates]")
        agent.save()

    elapsed = time.time() - start
    print(f"\n=== {label} done: steps={steps}, reward={ep_reward:+.3f}, "
          f"scoreIncrement={ep_score:+.3f}, elapsed={elapsed:.0f}s ===")
    agent.stats()


def cmd_explore(world_id, max_steps=100):
    print(f"=== Dyna-Q exploration: world {world_id}, up to {max_steps} steps ===")
    agent = QLearningAgent(world_id)
    agent.stats()
    _run_episode(world_id, agent, max_steps, label="explore")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cmd = sys.argv[1].lower()

    if cmd == "location":
        cmd_location()
    elif cmd == "enter":
        cmd_enter(sys.argv[2])
    elif cmd == "move":
        cmd_move(sys.argv[2], sys.argv[3])
    elif cmd == "explore":
        steps = int(sys.argv[3]) if len(sys.argv) > 3 else 100
        cmd_explore(sys.argv[2], steps)
    elif cmd == "runs":
        cmd_runs(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
    elif cmd == "score":
        cmd_score()
    elif cmd == "show":
        cmd_show(sys.argv[2])
    elif cmd == "plan":
        steps = int(sys.argv[3]) if len(sys.argv) > 3 else 100000
        cmd_plan(sys.argv[2], steps)
    elif cmd == "exploit":
        steps = int(sys.argv[3]) if len(sys.argv) > 3 else 200
        cmd_exploit(sys.argv[2], steps)
    else:
        print(f"Unknown command: {cmd}")
        print(__doc__)


if __name__ == "__main__":
    main()
