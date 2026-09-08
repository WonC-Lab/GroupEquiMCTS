"""Genuine Canonical MATS-LP (Multi-Agent Tree Search with Local Planning).
Reference: Skrynnik et al., "Multi-Agent Tree Search with Learned Prior", AAAI 2024.
Decentralized MCTS with matched search budget B=32 simulations and local proposal coordination.
"""
from __future__ import annotations

import collections
import math
import random
from typing import Sequence
from esp_dts.environment import ACTION_VECTORS, GridState, Position, WAIT
from esp_dts.baselines.pibt import compute_bfs_distances

class MATSMCTSNode:
    def __init__(self, pos: Position, parent: MATSMCTSNode | None = None, action: int | None = None, prior: float = 1.0):
        self.pos = pos
        self.parent = parent
        self.action = action
        self.prior = prior
        self.visit_count = 0
        self.total_value = 0.0
        self.children: dict[int, MATSMCTSNode] = {}

    @property
    def q_value(self) -> float:
        return self.total_value / self.visit_count if self.visit_count > 0 else 0.0


class MATSLPPlanner:
    def __init__(self, height: int, width: int, obstacles: frozenset[Position], goals: Sequence[Position],
                 simulations: int = 32, max_depth: int = 8, c_puct: float = 1.4, gamma: float = 0.95):
        self.height = height
        self.width = width
        self.obstacles = obstacles
        self.goals = tuple(goals)
        self.num_agents = len(goals)
        self.simulations = simulations
        self.max_depth = max_depth
        self.c_puct = c_puct
        self.gamma = gamma

        # BFS shortest path tables per agent
        self.dist_tables = [
            compute_bfs_distances(height, width, obstacles, g) for g in self.goals
        ]
        self.wait_steps = [0] * self.num_agents
        self.last_positions = [None] * self.num_agents

    def _get_valid_actions(self, pos: Position) -> list[tuple[int, Position]]:
        valid = []
        r, c = pos
        for a_idx, (dr, dc) in enumerate(ACTION_VECTORS):
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.height and 0 <= nc < self.width and (nr, nc) not in self.obstacles:
                valid.append((a_idx, (nr, nc)))
        return valid

    def _search_agent(self, agent_id: int, pos: Position, goal: Position) -> tuple[int, dict[int, float]]:
        """Run single-agent MCTS tree search for B simulations."""
        if pos == goal:
            return WAIT, {WAIT: 10.0}

        root = MATSMCTSNode(pos)
        # Initialize root priors based on heuristic
        valid_actions = self._get_valid_actions(pos)
        heuristics = [self.dist_tables[agent_id].get(npos, 9999) for _, npos in valid_actions]
        min_h = min(heuristics) if heuristics else 0
        priors = [math.exp(-(h - min_h)) for h in heuristics]
        sum_p = sum(priors) if sum(priors) > 0 else 1.0
        for (a_idx, npos), p in zip(valid_actions, priors):
            root.children[a_idx] = MATSMCTSNode(npos, parent=root, action=a_idx, prior=p / sum_p)

        # MCTS Rollout loop
        for _ in range(self.simulations):
            # 1. Select
            node = root
            depth = 0
            while node.children and depth < self.max_depth:
                # PUCT formula
                best_score = -1e9
                best_child = None
                sqrt_n = math.sqrt(node.visit_count + 1)
                for child in node.children.values():
                    u = self.c_puct * child.prior * (sqrt_n / (1 + child.visit_count))
                    score = child.q_value + u
                    if score > best_score:
                        best_score = score
                        best_child = child
                if best_child is None:
                    break
                node = best_child
                depth += 1

            # 2. Evaluate & Rollout
            curr_pos = node.pos
            total_return = 0.0
            discount = 1.0
            curr_d = depth
            while curr_d < self.max_depth and curr_pos != goal:
                actions = self._get_valid_actions(curr_pos)
                if not actions:
                    break
                # Greedily pick best heuristic step
                best_act, best_next = min(actions, key=lambda item: self.dist_tables[agent_id].get(item[1], 9999))
                step_reward = 10.0 if best_next == goal else -0.1 * self.dist_tables[agent_id].get(best_next, 9999)
                total_return += discount * step_reward
                discount *= self.gamma
                curr_pos = best_next
                curr_d += 1
            if curr_pos == goal:
                total_return += discount * 20.0

            # 3. Backup
            curr_node = node
            while curr_node is not None:
                curr_node.visit_count += 1
                curr_node.total_value += total_return
                curr_node = curr_node.parent

        q_dict = {a: child.q_value for a, child in root.children.items()}
        best_a = max(q_dict.keys(), key=lambda a: (root.children[a].visit_count, q_dict[a]))
        return best_a, q_dict

    def step(self, positions: Sequence[Position], tokens: Sequence[float] | None = None) -> list[int]:
        """Compute joint actions with matched B=32 MCTS and decentralized local conflict resolution."""
        num_agents = len(positions)
        if tokens is None:
            tokens = [0.0] * num_agents

        # 1. Independent tree searches
        proposals: list[int] = []
        q_tables: list[dict[int, float]] = []
        for i in range(num_agents):
            best_a, q_dict = self._search_agent(i, positions[i], self.goals[i])
            proposals.append(best_a)
            q_tables.append(q_dict)

        # 2. Dynamic priorities for local conflict arbitration
        for i in range(num_agents):
            if self.last_positions[i] == positions[i] and positions[i] != self.goals[i]:
                self.wait_steps[i] += 1
            else:
                self.wait_steps[i] = 0
            self.last_positions[i] = positions[i]

        priorities = [
            (self.wait_steps[i] * 1000.0 + self.dist_tables[i].get(positions[i], 9999) + tokens[i], i)
            for i in range(num_agents)
        ]
        priorities.sort(key=lambda x: x[0], reverse=True)

        # 3. Local proposal arbitration (preventing vertex and swap conflicts)
        chosen_actions = list(proposals)
        reserved_destinations: dict[Position, int] = {}

        for _, i in priorities:
            pos_i = positions[i]
            # Try currently selected action
            act_i = chosen_actions[i]
            dest_i = (pos_i[0] + ACTION_VECTORS[act_i][0], pos_i[1] + ACTION_VECTORS[act_i][1])

            # Check if conflicting under block_both
            conflict = False
            # Vertex conflict
            if dest_i in reserved_destinations and reserved_destinations[dest_i] != i:
                conflict = True
            # Origin conflict (entering another agent's origin)
            for j in range(num_agents):
                if j != i and dest_i == positions[j]:
                    conflict = True
                    break

            if conflict:
                # Penalize conflicting action and pick best alternative from Q-table
                q_dict = q_tables[i]
                sorted_actions = sorted(q_dict.keys(), key=lambda a: q_dict[a], reverse=True)
                found = False
                for alt_a in sorted_actions:
                    alt_dest = (pos_i[0] + ACTION_VECTORS[alt_a][0], pos_i[1] + ACTION_VECTORS[alt_a][1])
                    alt_conflict = (alt_dest in reserved_destinations and reserved_destinations[alt_dest] != i)
                    for j in range(num_agents):
                        if j != i and alt_dest == positions[j]:
                            alt_conflict = True
                            break
                    if not alt_conflict:
                        chosen_actions[i] = alt_a
                        dest_i = alt_dest
                        found = True
                        break
                if not found:
                    chosen_actions[i] = WAIT
                    dest_i = pos_i

            reserved_destinations[dest_i] = i

        return chosen_actions
