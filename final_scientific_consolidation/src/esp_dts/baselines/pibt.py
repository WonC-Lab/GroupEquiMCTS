"""Genuine Canonical Priority Inheritance with Backtracking (PIBT).
Reference: Okumura et al., "Priority Inheritance with Backtracking for Multi-Agent Path Finding", IJCAI 2019 / AIJ 2022.
Adapted strictly for POGEMA / block_both simultaneous grid execution.
"""
from __future__ import annotations

import collections
from typing import Sequence
from esp_dts.environment import ACTION_VECTORS, GridState, Position, WAIT, UP, DOWN, LEFT, RIGHT

def compute_bfs_distances(height: int, width: int, obstacles: frozenset[Position], goal: Position) -> dict[Position, int]:
    """Compute exact backward BFS shortest path distance from all cells to goal."""
    dist = {goal: 0}
    queue = collections.deque([goal])
    blocked = set(obstacles)
    while queue:
        curr = queue.popleft()
        d = dist[curr]
        r, c = curr
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < height and 0 <= nc < width and (nr, nc) not in blocked and (nr, nc) not in dist:
                dist[(nr, nc)] = d + 1
                queue.append((nr, nc))
    return dist


class CanonicalPIBTPlanner:
    def __init__(self, height: int, width: int, obstacles: frozenset[Position], goals: Sequence[Position], block_both: bool = True):
        self.height = height
        self.width = width
        self.obstacles = obstacles
        self.goals = tuple(goals)
        self.num_agents = len(goals)
        self.block_both = block_both
        # Precompute BFS distance tables per agent
        self.dist_tables = [
            compute_bfs_distances(height, width, obstacles, g) for g in self.goals
        ]
        # Persistent wait counters for dynamic priority
        self.wait_steps = [0] * self.num_agents
        self.last_positions = [None] * self.num_agents

    def step(self, positions: Sequence[Position], tokens: Sequence[float] | None = None) -> list[int]:
        """Compute 1-step joint action via Priority Inheritance with Backtracking."""
        num_agents = len(positions)
        if tokens is None:
            tokens = [0.0] * num_agents

        # Update wait steps
        for i in range(num_agents):
            if self.last_positions[i] == positions[i] and positions[i] != self.goals[i]:
                self.wait_steps[i] += 1
            else:
                self.wait_steps[i] = 0
            self.last_positions[i] = positions[i]

        # Compute dynamic priority: agents farther from goal and waiting longer get higher priority
        # Tie-breaking with token
        priorities = []
        for i in range(num_agents):
            if positions[i] == self.goals[i]:
                p = -1e9 + tokens[i]
            else:
                d = self.dist_tables[i].get(positions[i], 9999)
                p = self.wait_steps[i] * 1000.0 + d + tokens[i]
            priorities.append((p, i))

        # Order of planning
        priorities.sort(key=lambda x: x[0], reverse=True)
        agent_order = [idx for _, idx in priorities]

        # PIBT State tracking for current step
        next_pos: list[Position | None] = [None] * num_agents
        reserved: dict[Position, int] = {}
        curr_pos_map = {positions[i]: i for i in range(num_agents)}

        def get_candidates(agent_id: int) -> list[tuple[Position, int]]:
            """Get neighboring free positions and action index, sorted by distance to goal."""
            r, c = positions[agent_id]
            candidates = []
            for a_idx, (dr, dc) in enumerate(ACTION_VECTORS):
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.height and 0 <= nc < self.width and (nr, nc) not in self.obstacles:
                    d = self.dist_tables[agent_id].get((nr, nc), 9999)
                    candidates.append(((nr, nc), a_idx, d))
            # Sort by distance ascending; favor movement over waiting if not at goal
            candidates.sort(key=lambda item: (item[2], item[1] == WAIT if positions[agent_id] != self.goals[agent_id] else False))
            return [(pos, a) for pos, a, _ in candidates]

        def pibt_func(i: int, visited_chain: set[int]) -> bool:
            """Recursive PIBT procedure with backtracking and cycle detection."""
            if i in visited_chain:
                return False
            visited_chain.add(i)

            candidates = get_candidates(i)
            for target_v, a_idx in candidates:
                # Rule 1: Vertex collision
                if target_v in reserved and reserved[target_v] != i:
                    continue

                # Rule 2: Swap conflict
                if target_v in curr_pos_map:
                    j = curr_pos_map[target_v]
                    if j != i and next_pos[j] == positions[i]:
                        continue

                # Rule 3: Target cell is currently occupied by another agent j
                if target_v in curr_pos_map and curr_pos_map[target_v] != i:
                    j = curr_pos_map[target_v]
                    if self.block_both:
                        # Under block_both, entering another agent's origin is forbidden in this step.
                        # Agent i can push j to move, while i waits at its current position.
                        if next_pos[j] is None and j not in visited_chain:
                            if pibt_func(j, visited_chain):
                                stay_v = positions[i]
                                if stay_v not in reserved or reserved[stay_v] == i:
                                    reserved[stay_v] = i
                                    next_pos[i] = stay_v
                                    return True
                        continue
                    else:
                        # Standard MAPF following move
                        if next_pos[j] is None and j not in visited_chain:
                            reserved[target_v] = i
                            next_pos[i] = target_v
                            if pibt_func(j, visited_chain):
                                return True
                            del reserved[target_v]
                            next_pos[i] = None
                        continue

                # Target cell is vacant
                reserved[target_v] = i
                next_pos[i] = target_v
                return True

            # If all candidates fail, stay in place if possible
            stay_v = positions[i]
            if stay_v not in reserved or reserved[stay_v] == i:
                reserved[stay_v] = i
                next_pos[i] = stay_v
                return True

            return False

        for i in agent_order:
            if next_pos[i] is None:
                chain: set[int] = set()
                pibt_func(i, chain)

        # Convert next_pos to action indices
        actions = []
        for i in range(num_agents):
            target = next_pos[i]
            if target is None or target == positions[i]:
                actions.append(WAIT)
            else:
                r, c = positions[i]
                tr, tc = target
                dr, dc = tr - r, tc - c
                act = WAIT
                for a_idx, (vdr, vdc) in enumerate(ACTION_VECTORS):
                    if (vdr, vdc) == (dr, dc):
                        act = a_idx
                        break
                actions.append(act)

        return actions
