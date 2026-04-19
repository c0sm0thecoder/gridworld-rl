"""Priority-sweeping Dyna-Q agent for stochastic GridWorld.

Tracks empirical transition distribution per (s, a, s'), uses model-based
expected Bellman backups, and propagates TD errors via a priority queue
of predecessor (s, a) pairs. The 15-second rate-limit wait between real
API moves is spent doing planning updates, turning idle time into
free convergence.
"""

import heapq
import itertools
import json
import os
import random
import time
from collections import defaultdict, deque

ACTIONS = ['N', 'S', 'E', 'W']
ACTION_TO_IDX = {a: i for i, a in enumerate(ACTIONS)}
# (dx, dy) per action
DELTA = {'N': (0, 1), 'S': (0, -1), 'E': (1, 0), 'W': (-1, 0)}
GRID_SIZE = 40
DONE = "DONE"

GAMMA = 0.95
EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.80
PRIORITY_THRESHOLD = 1e-3
MAX_PLAN_PER_WAIT = 50_000
WALL_CONFIRM = 2  # observations needed to confirm a wall

# R-MAX optimism: undersampled (s,a) get Vmax until we've seen them enough
R_MAX = 10000.0
V_MAX = R_MAX / (1.0 - GAMMA)  # 200,000
KNOWN_THRESHOLD = 3  # visits needed before (s,a) considered "known"


class QLearningAgent:
    def __init__(self, world_id, q_dir="q_data"):
        self.world_id = str(world_id)
        self.q_dir = q_dir
        self.q_file = os.path.join(q_dir, f"world_{world_id}.json")
        os.makedirs(q_dir, exist_ok=True)

        # Q-table: state_key -> [N, S, E, W]
        self.q = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
        # Model: "sk|a" -> {"outcomes": {nk: {"count": int, "reward_sum": float}}, "n": int}
        self.model = {}
        # Predecessor graph: nk -> set of "sk|a"
        self.predecessors = defaultdict(set)
        # Confirmed walls: state_key -> set of action indices
        self.walls = defaultdict(set)
        # Goal transitions: "sk|a" -> mean terminal reward
        self.goals = {}
        self.visits = defaultdict(int)

        # Priority queue: list of (-|td|, counter, sk, action)
        self.pq = []
        self._counter = itertools.count()

        self.epsilon = EPSILON_START
        self.episodes = 0
        self.total_reward = 0.0
        self.total_score = 0.0
        self.total_moves = 0
        self.last_move_time = 0.0
        self.current_run_id = None

        # When True: disable R-MAX optimism + exploration branches, pure greedy.
        self.exploit_mode = False

        self.load()

    @staticmethod
    def key(state):
        return f"{state[0]}:{state[1]}"

    # ---------- policy: R-MAX greedy + Go-Explore frontier seeking ----------
    def _in_bounds(self, x, y):
        return 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE

    def _unvisited_neighbor_actions(self, sk):
        """Return list of actions leading to an unvisited in-bounds cardinal cell."""
        x, y = map(int, sk.split(":"))
        out = []
        for a, (dx, dy) in DELTA.items():
            nx, ny = x + dx, y + dy
            if not self._in_bounds(nx, ny):
                continue
            nk = f"{nx}:{ny}"
            if nk not in self.visits and ACTION_TO_IDX[a] not in self.walls[sk]:
                out.append(a)
        return out

    def _frontier_cells(self):
        """Visited cells that have at least one unvisited cardinal neighbor."""
        return [sk for sk in self.visits if self._unvisited_neighbor_actions(sk)]

    def _nearest_frontier_action(self, start_sk):
        """BFS outward in the model; return first action toward nearest frontier.

        A "frontier" is any reachable cell with an unvisited cardinal neighbor,
        OR an (s, a) pair we've never tried (unknown-action is itself novelty).
        Returns None if no frontier reachable.
        """
        seen = {start_sk}
        queue = deque([(start_sk, None)])
        while queue:
            sk, first = queue.popleft()
            for a in ACTIONS:
                if ACTION_TO_IDX[a] in self.walls[sk]:
                    continue
                mk = f"{sk}|{a}"
                step_first = first if first is not None else a
                m = self.model.get(mk)
                # Untried action from a reachable cell = frontier (information gain)
                if not m:
                    return step_first
                # Most-probable successor
                nk = max(m["outcomes"].items(), key=lambda kv: kv[1]["count"])[0]
                if nk == DONE or nk in seen:
                    continue
                # Reached a cell that can step into new territory?
                if self._unvisited_neighbor_actions(nk):
                    return step_first
                seen.add(nk)
                queue.append((nk, step_first))
        return None

    def choose_action(self, state):
        sk = self.key(state)
        blocked = self.walls[sk]
        valid = [i for i in range(4) if i not in blocked]
        if not valid:
            return random.choice(ACTIONS)

        # Exploit mode: pure greedy on learned Q (no optimism, no exploration).
        if self.exploit_mode:
            q_vals = [self._expected_q(sk, ACTIONS[i]) for i in valid]
            best = max(q_vals)
            ties = [valid[i] for i, q in enumerate(q_vals) if q == best]
            return ACTIONS[random.choice(ties)]

        # (1) Cardinal target is unvisited AND action is untried: best possible move.
        x, y = state
        double_good = []
        for a, (dx, dy) in DELTA.items():
            if ACTION_TO_IDX[a] in blocked:
                continue
            if f"{sk}|{a}" in self.model:
                continue
            nx, ny = x + dx, y + dy
            if self._in_bounds(nx, ny) and f"{nx}:{ny}" not in self.visits:
                double_good.append(a)
        if double_good:
            return random.choice(double_good)

        # (2) Any action whose cardinal target is unvisited (retry prior slip).
        frontier_here = self._unvisited_neighbor_actions(sk)
        if frontier_here:
            return random.choice(frontier_here)

        # (3) Go-Explore: BFS outward to nearest frontier.
        a = self._nearest_frontier_action(sk)
        if a is not None and ACTION_TO_IDX[a] not in blocked:
            return a

        # (4) Untried action even if target visited (fills model).
        untried = [a for a in ACTIONS
                   if f"{sk}|{a}" not in self.model
                   and ACTION_TO_IDX[a] not in blocked]
        if untried:
            return random.choice(untried)

        # (5) Fallback: greedy on expected Q.
        q_vals = [self._expected_q(sk, ACTIONS[i]) for i in valid]
        best = max(q_vals)
        ties = [valid[i] for i, q in enumerate(q_vals) if q == best]
        return ACTIONS[random.choice(ties)]

    # ---------- model-based value ----------
    def _expected_q(self, sk, action):
        """Bellman backup. R-MAX optimism unless exploit_mode is on.

        Special case: if we've ever observed a terminal outcome here, trust
        the data immediately — terminals cannot be misidentified, so no
        undersampling concern.
        """
        mk = f"{sk}|{action}"
        m = self.model.get(mk)
        if not m:
            return 0.0 if self.exploit_mode else V_MAX
        has_terminal = DONE in m["outcomes"]
        if (not self.exploit_mode and not has_terminal
                and m["n"] < KNOWN_THRESHOLD):
            return V_MAX
        total = m["n"]
        value = 0.0
        for nk, info in m["outcomes"].items():
            p = info["count"] / total
            r = info["reward_sum"] / info["count"]
            if nk == DONE:
                value += p * r
            else:
                if nk in self.q:
                    max_next = max(self.q[nk])
                else:
                    max_next = 0.0 if self.exploit_mode else V_MAX
                value += p * (r + GAMMA * max_next)
        return value

    def _enqueue(self, sk, action, priority):
        if priority >= PRIORITY_THRESHOLD:
            heapq.heappush(self.pq, (-priority, next(self._counter), sk, action))

    def _apply_update(self, sk, action):
        """Recompute full Q-row at sk so V(s) reflects R-MAX optimism for
        untried actions. Enqueue predecessors if V(s) changed."""
        old_v = max(self.q[sk]) if sk in self.q else 0.0
        for a_iter in ACTIONS:
            self.q[sk][ACTION_TO_IDX[a_iter]] = self._expected_q(sk, a_iter)
        new_v = max(self.q[sk])
        td = abs(new_v - old_v)
        if td >= PRIORITY_THRESHOLD:
            for pmk in self.predecessors.get(sk, ()):
                psk, pa = pmk.split("|", 1)
                p_old = self.q[psk][ACTION_TO_IDX[pa]]
                p_new = self._expected_q(psk, pa)
                self._enqueue(psk, pa, abs(p_new - p_old))
        return td

    # ---------- experience ----------
    def update(self, state, action, reward, next_state, done, score_inc=0.0):
        sk = self.key(state)
        ai = ACTION_TO_IDX[action]
        mk = f"{sk}|{action}"
        nk = DONE if done else self.key(next_state)

        # Record transition in model
        m = self.model.setdefault(mk, {"outcomes": {}, "n": 0})
        m["n"] += 1
        o = m["outcomes"].setdefault(nk, {"count": 0, "reward_sum": 0.0})
        o["count"] += 1
        o["reward_sum"] += reward

        if done:
            self.goals[mk] = o["reward_sum"] / o["count"]
        else:
            self.predecessors.setdefault(nk, set()).add(mk)

        # Wall: all observations stayed in place, and we've seen it twice
        if m["n"] >= WALL_CONFIRM and len(m["outcomes"]) == 1 and sk in m["outcomes"]:
            self.walls[sk].add(ai)
        elif ai in self.walls[sk] and (len(m["outcomes"]) > 1 or sk not in m["outcomes"]):
            self.walls[sk].discard(ai)

        self.visits[sk] += 1
        self._apply_update(sk, action)

        self.total_reward += reward
        self.total_score += score_inc
        self.total_moves += 1

    # ---------- planning ----------
    def plan(self, max_steps=100_000, deadline=None):
        """Pop from priority queue, apply expected Bellman backups, re-enqueue."""
        steps = 0
        while steps < max_steps and self.pq:
            if deadline is not None and time.time() >= deadline:
                break
            _, _, sk, action = heapq.heappop(self.pq)
            self._apply_update(sk, action)
            steps += 1
        return steps

    def end_episode(self):
        self.episodes += 1
        self.epsilon = max(EPSILON_MIN, self.epsilon * EPSILON_DECAY)
        # Seed pq with everything we know, then sweep
        for mk in self.model:
            sk, a = mk.split("|", 1)
            old = self.q[sk][ACTION_TO_IDX[a]]
            new = self._expected_q(sk, a)
            if abs(new - old) >= PRIORITY_THRESHOLD:
                self._enqueue(sk, a, abs(new - old))
        planned = self.plan(200_000)
        print(f"  [end_episode: {planned} planning updates]")
        self.current_run_id = None
        self.save()

    def throttle(self, min_interval=15):
        """Spend rate-limit wait on priority-sweep planning."""
        elapsed = time.time() - self.last_move_time
        if elapsed < min_interval:
            wait = min_interval - elapsed + 0.3
            deadline = time.time() + wait
            planned = self.plan(MAX_PLAN_PER_WAIT, deadline=deadline)
            remaining = deadline - time.time()
            if remaining > 0:
                time.sleep(remaining)
            print(f"  [wait {wait:.1f}s, planned {planned}]")
        self.last_move_time = time.time()

    # ---------- persistence ----------
    def save(self):
        data = {
            "world_id": self.world_id,
            "q": dict(self.q),
            "model": self.model,
            "predecessors": {k: sorted(list(v)) for k, v in self.predecessors.items() if v},
            "walls": {k: sorted(list(v)) for k, v in self.walls.items() if v},
            "goals": self.goals,
            "visits": dict(self.visits),
            "epsilon": self.epsilon,
            "episodes": self.episodes,
            "total_reward": self.total_reward,
            "total_score": self.total_score,
            "total_moves": self.total_moves,
            "last_move_time": self.last_move_time,
            "current_run_id": self.current_run_id,
        }
        tmp = self.q_file + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, self.q_file)

    def load(self):
        if not os.path.exists(self.q_file):
            return
        try:
            with open(self.q_file) as f:
                data = json.load(f)
            for k, v in data.get("q", {}).items():
                self.q[k] = v
            self.model = data.get("model", {})
            for k, v in data.get("predecessors", {}).items():
                self.predecessors[k] = set(v)
            for k, v in data.get("walls", {}).items():
                self.walls[k] = set(v)
            self.goals = data.get("goals", {})
            for k, v in data.get("visits", {}).items():
                self.visits[k] = v
            self.epsilon = data.get("epsilon", EPSILON_START)
            self.episodes = data.get("episodes", 0)
            self.total_reward = data.get("total_reward", 0.0)
            self.total_score = data.get("total_score", 0.0)
            self.total_moves = data.get("total_moves", 0)
            self.last_move_time = data.get("last_move_time", 0.0)
            self.current_run_id = data.get("current_run_id")
            self._migrate_model()
            self._rebuild_predecessors_if_missing()
        except Exception as e:
            print(f"[load error] {e}")

    def _migrate_model(self):
        """Convert any legacy `{next, reward, done, n}` entries to new schema."""
        migrated = 0
        for mk, m in list(self.model.items()):
            if "outcomes" in m:
                continue
            n = m.get("n", 1)
            r = m.get("reward", 0.0)
            nk = DONE if m.get("done") else m.get("next")
            if nk is None:
                nk = DONE
            self.model[mk] = {
                "outcomes": {nk: {"count": n, "reward_sum": r * n}},
                "n": n,
            }
            if m.get("done"):
                self.goals[mk] = r
            migrated += 1
        if migrated:
            print(f"  [migrated {migrated} model entries to stochastic format]")

    def _rebuild_predecessors_if_missing(self):
        if self.predecessors:
            return
        for mk, m in self.model.items():
            for nk in m["outcomes"]:
                if nk != DONE:
                    self.predecessors[nk].add(mk)
        if self.predecessors:
            print(f"  [rebuilt predecessors for {len(self.predecessors)} states]")

    # ---------- reporting ----------
    def stats(self):
        print(
            f"World {self.world_id}: states={len(self.q)}/1600 "
            f"model={len(self.model)} pq={len(self.pq)} "
            f"eps={self.episodes} moves={self.total_moves} "
            f"reward={self.total_reward:.2f} score={self.total_score:+.2f} "
            f"epsilon={self.epsilon:.3f} goals={len(self.goals)} "
            f"walls={sum(len(v) for v in self.walls.values())}"
        )
