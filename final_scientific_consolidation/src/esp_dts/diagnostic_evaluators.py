"""Obstacle-aware evaluators and oracle diagnostics for bounded pilots."""

from __future__ import annotations

import itertools
import math
from collections import deque
from functools import lru_cache
from typing import Callable, Sequence

from .commitments import TrajectoryCommitment
from .environment import ACTION_VECTORS, GridState, StepResult
from .heuristic import one_step_safe_actions


@lru_cache(maxsize=8192)
def _distance_map(height, width, obstacles, goal):
    distances = {goal: 0}
    queue = deque([goal])
    while queue:
        row, col = queue.popleft()
        for neighbor in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
            nr, nc = neighbor
            if 0 <= nr < height and 0 <= nc < width and neighbor not in obstacles and neighbor not in distances:
                distances[neighbor] = distances[(row, col)] + 1
                queue.append(neighbor)
    return distances


def shortest_path_distance(state: GridState, position, goal) -> float:
    return float(_distance_map(state.height, state.width, state.obstacles, goal).get(position, math.inf))


def local_agent_view(state: GridState, focal_agent: int, obs_radius: int):
    """Keep agents visible in POGEMA's square observation window."""

    focal_position = state.positions[focal_agent]
    visible = tuple(
        index
        for index, position in enumerate(state.positions)
        if max(abs(position[0] - focal_position[0]), abs(position[1] - focal_position[1])) <= obs_radius
    )
    local_focal = visible.index(focal_agent)
    local = GridState(
        height=state.height,
        width=state.width,
        obstacles=state.obstacles,
        positions=tuple(state.positions[index] for index in visible),
        goals=tuple(state.goals[index] for index in visible),
        coordination_tokens=tuple(state.coordination_tokens[index] for index in visible),
    )
    return local, local_focal, visible


class BFSHeuristicEvaluator:
    def __init__(self, transition: Callable[[GridState, Sequence[int]], StepResult]) -> None:
        self.transition = transition

    def _distribution(self, state: GridState, agent: int) -> tuple[float, ...]:
        if state.positions[agent] == state.goals[agent]:
            return (1.0, 0.0, 0.0, 0.0, 0.0)
        waiting = tuple(0 for _ in range(state.num_agents))
        safe = one_step_safe_actions(state, agent, waiting, transition=self.transition)
        if not safe:
            return (1.0, 0.0, 0.0, 0.0, 0.0)
        scores = {}
        for action in safe:
            dr, dc = ACTION_VECTORS[action]
            position = state.positions[agent]
            destination = position[0] + dr, position[1] + dc
            distance = shortest_path_distance(state, destination, state.goals[agent])
            scores[action] = -distance if math.isfinite(distance) else -1e6
        offset = max(scores.values())
        weights = {action: math.exp(score - offset) for action, score in scores.items()}
        total = sum(weights.values())
        probabilities = [0.0] * len(ACTION_VECTORS)
        for action, weight in weights.items():
            probabilities[action] = weight / total
        return tuple(probabilities)

    def evaluate(self, state: GridState):
        priors = tuple(self._distribution(state, agent) for agent in range(state.num_agents))
        normalizer = max(1, state.height * state.width)
        values = tuple(
            -min(shortest_path_distance(state, position, goal), normalizer) / normalizer
            for position, goal in zip(state.positions, state.goals)
        )
        return priors, values

    def intention_distributions(self, state: GridState, focal_agent: int, focal_action: int):
        priors, _ = self.evaluate(state)
        return tuple(
            tuple(1.0 if action == focal_action else 0.0 for action in range(5))
            if agent == focal_agent
            else distribution
            for agent, distribution in enumerate(priors)
        )


class StaticBFSHeuristicEvaluator(BFSHeuristicEvaluator):
    def intention_distributions(self, state: GridState, focal_agent: int, focal_action: int):
        return tuple(
            tuple(1.0 if action == (focal_action if agent == focal_agent else 0) else 0.0 for action in range(5))
            for agent in range(state.num_agents)
        )


class OracleIntentionEvaluator(BFSHeuristicEvaluator):
    """Central-information upper-bound diagnostic, not a deployable method."""

    def __init__(self, transition, oracle_actions: Sequence[int]) -> None:
        super().__init__(transition)
        self.oracle_actions = tuple(oracle_actions)

    def intention_distributions(self, state: GridState, focal_agent: int, focal_action: int):
        if len(self.oracle_actions) != state.num_agents:
            raise ValueError("Oracle actions must align with the local search state")
        return tuple(
            tuple(
                1.0 if action == (focal_action if agent == focal_agent else self.oracle_actions[agent]) else 0.0
                for action in range(5)
            )
            for agent in range(state.num_agents)
        )



class MultiStepOracleCommitmentEvaluator(BFSHeuristicEvaluator):
    """Central-information multi-step commitment diagnostic upper bound.

    Supplies precomputed multi-step commitments to the local PUCT search.
    """

    def __init__(
        self,
        transition: Callable[[GridState, Sequence[int]], StepResult],
        commitments: Sequence[TrajectoryCommitment],
    ) -> None:
        super().__init__(transition)
        self.commitments = tuple(commitments)

    def initial_commitments(self, state: GridState) -> tuple[TrajectoryCommitment, ...]:
        if len(self.commitments) != state.num_agents:
            raise ValueError("Commitments must align with the local search state agent count")
        return self.commitments


class HeuristicCommitmentEvaluator(BFSHeuristicEvaluator):
    """Generates non-oracle heuristic path commitments of horizon H."""

    def __init__(
        self,
        transition: Callable[[GridState, Sequence[int]], StepResult],
        horizon: int = 6,
    ) -> None:
        super().__init__(transition)
        self.horizon = horizon

    def initial_commitments(self, state: GridState) -> tuple[TrajectoryCommitment, ...]:
        # Plan individual shortest paths assuming static obstacles
        plans: list[list[int]] = []
        for agent in range(state.num_agents):
            pos = state.positions[agent]
            goal = state.goals[agent]
            agent_actions: list[int] = []
            curr = pos
            for _ in range(self.horizon):
                if curr == goal:
                    agent_actions.append(0)
                    continue
                # choose step that decreases shortest path distance
                best_action = 0
                best_dist = shortest_path_distance(state, curr, goal)
                for action in range(1, 5):
                    dr, dc = ACTION_VECTORS[action]
                    nxt = (curr[0] + dr, curr[1] + dc)
                    if 0 <= nxt[0] < state.height and 0 <= nxt[1] < state.width and nxt not in state.obstacles:
                        d = shortest_path_distance(state, nxt, goal)
                        if d < best_dist:
                            best_dist = d
                            best_action = action
                agent_actions.append(best_action)
                dr, dc = ACTION_VECTORS[best_action]
                curr = (curr[0] + dr, curr[1] + dc)
            plans.append(agent_actions)
        return tuple(TrajectoryCommitment(actions=tuple(p)) for p in plans)

def centralized_oracle_actions(state: GridState, transition: Callable[[GridState, Sequence[int]], StepResult]) -> tuple[int, ...]:
    """Exhaustively maximize one-step team progress with exchangeable ties."""

    before = tuple(shortest_path_distance(state, p, g) for p, g in zip(state.positions, state.goals))
    token_order = tuple(sorted(range(state.num_agents), key=lambda i: state.coordination_tokens[i], reverse=True))

    def score(actions):
        result = transition(state, actions)
        after = tuple(shortest_path_distance(state, p, g) for p, g in zip(result.state.positions, state.goals))
        progress = sum(b - a for b, a in zip(before, after) if math.isfinite(b) and math.isfinite(a))
        reached = sum(p == g for p, g in zip(result.state.positions, state.goals))
        collisions = sum(result.collided) + sum(result.invalid)
        moved = sum(result.moved)
        semantic_tie = tuple(-actions[index] for index in token_order)
        return progress, reached, -collisions, moved, semantic_tie

    return max(itertools.product(range(5), repeat=state.num_agents), key=score)

