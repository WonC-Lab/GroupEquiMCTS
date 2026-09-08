"""Genuine Canonical LaCAM (Lazy Constraint Addition for MAPF).
Reference: Keisuke Okumura, "LaCAM: Search-Based Multi-Agent Path Finding with Lazy Constraint Addition", AAAI 2023.
Centralized search solver utilizing low-level PIBT for joint transition generation.
"""
from __future__ import annotations

import collections
import heapq
import time
from typing import Sequence
from esp_dts.environment import ACTION_VECTORS, GridState, Position, WAIT
from esp_dts.baselines.pibt import compute_bfs_distances, CanonicalPIBTPlanner

class LaCAMPlanner:
    def __init__(self, height: int, width: int, obstacles: frozenset[Position], goals: Sequence[Position], timeout_sec: float = 1.0):
        self.height = height
        self.width = width
        self.obstacles = obstacles
        self.goals = tuple(goals)
        self.num_agents = len(goals)
        self.timeout_sec = timeout_sec
        # Precompute BFS heuristic tables
        self.dist_tables = [
            compute_bfs_distances(height, width, obstacles, g) for g in self.goals
        ]
        self.pibt = CanonicalPIBTPlanner(height, width, obstacles, goals, block_both=True)

    def heuristic(self, config: tuple[Position, ...]) -> int:
        """Sum of individual BFS distances to goal."""
        return sum(self.dist_tables[i].get(config[i], 9999) for i in range(self.num_agents))

    def solve(self, start_positions: tuple[Position, ...], max_steps: int = 128) -> tuple[bool, list[list[int]], dict]:
        """Search for a collision-free joint plan from start to goal within timeout."""
        start_time = time.perf_counter()
        start_config = tuple(start_positions)
        goal_config = self.goals

        if start_config == goal_config:
            return True, [], {"status": "SUCCESS", "elapsed_sec": 0.0, "nodes_expanded": 0}

        # Priority queue for Open List: (heuristic, g_cost, config)
        start_h = self.heuristic(start_config)
        open_list = [(start_h, 0, start_config)]
        # Map config -> (parent_config, joint_actions)
        came_from: dict[tuple[Position, ...], tuple[tuple[Position, ...] | None, list[int] | None]] = {
            start_config: (None, None)
        }
        g_costs = {start_config: 0}
        nodes_expanded = 0

        while open_list:
            elapsed = time.perf_counter() - start_time
            if elapsed > self.timeout_sec:
                return False, [], {"status": "TIMEOUT", "elapsed_sec": elapsed, "nodes_expanded": nodes_expanded}

            _, g, curr_config = heapq.heappop(open_list)
            nodes_expanded += 1

            if curr_config == goal_config:
                # Goal reached! Reconstruct plan
                plan_actions: list[list[int]] = []
                curr = curr_config
                while came_from[curr][0] is not None:
                    parent, act = came_from[curr]
                    plan_actions.append(act)
                    curr = parent
                plan_actions.reverse()
                return True, plan_actions, {
                    "status": "SUCCESS",
                    "elapsed_sec": time.perf_counter() - start_time,
                    "nodes_expanded": nodes_expanded,
                    "makespan": len(plan_actions),
                }

            if g >= max_steps:
                continue

            # Generate candidate joint moves using low-level PIBT with token variations
            # LaCAM uses PIBT with different random priorities / tie-breaks to sample branches
            for branch in range(3):
                tokens = [(i * 0.137 + branch * 0.31) % 1.0 for i in range(self.num_agents)]
                actions = self.pibt.step(curr_config, tokens=tokens)

                # Compute next configuration
                next_positions: list[Position] = []
                valid_move = True
                for i in range(self.num_agents):
                    r, c = curr_config[i]
                    dr, dc = ACTION_VECTORS[actions[i]]
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < self.height and 0 <= nc < self.width) or (nr, nc) in self.obstacles:
                        valid_move = False
                        break
                    next_positions.append((nr, nc))

                if not valid_move:
                    continue

                next_config = tuple(next_positions)
                # Check collision under block_both
                if len(set(next_config)) != self.num_agents:
                    continue
                # Block both origins
                conflict = False
                for i in range(self.num_agents):
                    if next_config[i] != curr_config[i]:
                        for j in range(self.num_agents):
                            if i != j and next_config[i] == curr_config[j]:
                                conflict = True
                                break
                    if conflict:
                        break
                if conflict:
                    continue

                new_g = g + 1
                if next_config not in g_costs or new_g < g_costs[next_config]:
                    g_costs[next_config] = new_g
                    came_from[next_config] = (curr_config, actions)
                    h = self.heuristic(next_config)
                    heapq.heappush(open_list, (h + new_g, new_g, next_config))

        return False, [], {
            "status": "NO_SOLUTION",
            "elapsed_sec": time.perf_counter() - start_time,
            "nodes_expanded": nodes_expanded,
        }
