"""Small-instance exact makespan reference under explicit goal semantics."""

from __future__ import annotations

import heapq
import itertools
import math
import time
from dataclasses import dataclass
from typing import Literal, Sequence

from .diagnostic_evaluators import shortest_path_distance
from .environment import ACTION_VECTORS, GridState, Position, WAIT
from .pogema_adapter import pogema_block_both_step


GoalSemantics = Literal["finish", "sticky"]
StateKey = tuple[tuple[int, ...], tuple[Position, ...]]


@dataclass(frozen=True)
class ExactJointPlanResult:
    success: bool
    optimal: bool
    joint_actions: tuple[tuple[int, ...], ...]
    steps: int
    expansions: int
    runtime_seconds: float
    termination_reason: str
    initial_lower_bound: int
    goal_semantics: GoalSemantics


class ExactMakespanJointAStar:
    """A* with an admissible max-distance heuristic.

    The result is certified makespan-optimal whenever a goal is popped before
    ``max_expansions``.  ``finish`` removes agents immediately after their first
    goal arrival, matching the pinned POGEMA default.  ``sticky`` keeps reached
    agents at their goals and forces them to WAIT, matching the legacy planner's
    internal model rather than POGEMA evaluation.
    """

    def __init__(self, max_expansions: int = 1_000_000) -> None:
        if max_expansions <= 0:
            raise ValueError("max_expansions must be positive")
        self.max_expansions = max_expansions

    @staticmethod
    def _valid_actions(state: GridState, agent: int, sticky: bool) -> list[int]:
        if sticky and state.positions[agent] == state.goals[agent]:
            return [WAIT]
        row, col = state.positions[agent]
        valid = []
        for action, (dr, dc) in enumerate(ACTION_VECTORS):
            destination = row + dr, col + dc
            if (
                0 <= destination[0] < state.height
                and 0 <= destination[1] < state.width
                and destination not in state.obstacles
            ):
                valid.append(action)
        return valid

    @staticmethod
    def _lower_bound(state: GridState) -> int:
        if state.num_agents == 0:
            return 0
        distances = [
            shortest_path_distance(state, position, goal)
            for position, goal in zip(state.positions, state.goals)
        ]
        if any(not math.isfinite(distance) for distance in distances):
            return math.inf  # type: ignore[return-value]
        return int(max(distances))

    @staticmethod
    def _reconstruct(
        parent: dict[StateKey, tuple[StateKey, tuple[int, ...]]],
        goal_key: StateKey,
    ) -> tuple[tuple[int, ...], ...]:
        reversed_actions: list[tuple[int, ...]] = []
        key = goal_key
        while key in parent:
            previous, action = parent[key]
            reversed_actions.append(action)
            key = previous
        return tuple(reversed(reversed_actions))

    def plan(self, state: GridState, goal_semantics: GoalSemantics = "finish") -> ExactJointPlanResult:
        if goal_semantics not in ("finish", "sticky"):
            raise ValueError(f"Unknown goal semantics: {goal_semantics}")
        started = time.perf_counter()
        total_agents = state.num_agents
        all_goals = state.goals
        all_tokens = state.coordination_tokens
        initial_indices = tuple(range(total_agents))
        if goal_semantics == "finish":
            initial_indices = tuple(
                index for index in initial_indices if state.positions[index] != state.goals[index]
            )
        initial_positions = tuple(state.positions[index] for index in initial_indices)
        start_key: StateKey = initial_indices, initial_positions

        initial_active = GridState(
            height=state.height,
            width=state.width,
            obstacles=state.obstacles,
            positions=initial_positions,
            goals=tuple(all_goals[index] for index in initial_indices),
            coordination_tokens=tuple(all_tokens[index] for index in initial_indices),
        )
        lower_bound = self._lower_bound(initial_active)
        if not math.isfinite(lower_bound):
            return ExactJointPlanResult(
                success=False,
                optimal=False,
                joint_actions=(),
                steps=0,
                expansions=0,
                runtime_seconds=time.perf_counter() - started,
                termination_reason="unreachable_static_goal",
                initial_lower_bound=lower_bound,
                goal_semantics=goal_semantics,
            )

        best_g: dict[StateKey, int] = {start_key: 0}
        parent: dict[StateKey, tuple[StateKey, tuple[int, ...]]] = {}
        # (f, h, token-ordered physical tie, g, state key)
        open_set: list[tuple[int, int, tuple, int, StateKey]] = [
            (lower_bound, lower_bound, (), 0, start_key)
        ]
        expansions = 0

        while open_set and expansions < self.max_expansions:
            _, _, _, g, key = heapq.heappop(open_set)
            if g != best_g.get(key):
                continue
            active_indices, positions = key
            expansions += 1
            if not active_indices or (
                goal_semantics == "sticky"
                and positions == tuple(all_goals[index] for index in active_indices)
            ):
                actions = self._reconstruct(parent, key)
                return ExactJointPlanResult(
                    success=True,
                    optimal=True,
                    joint_actions=actions,
                    steps=len(actions),
                    expansions=expansions,
                    runtime_seconds=time.perf_counter() - started,
                    termination_reason="goal_popped_with_admissible_heuristic",
                    initial_lower_bound=lower_bound,
                    goal_semantics=goal_semantics,
                )

            active_state = GridState(
                height=state.height,
                width=state.width,
                obstacles=state.obstacles,
                positions=positions,
                goals=tuple(all_goals[index] for index in active_indices),
                coordination_tokens=tuple(all_tokens[index] for index in active_indices),
            )
            per_agent = [
                self._valid_actions(active_state, local, sticky=goal_semantics == "sticky")
                for local in range(active_state.num_agents)
            ]
            token_order = tuple(
                sorted(
                    range(active_state.num_agents),
                    key=lambda local: active_state.coordination_tokens[local],
                    reverse=True,
                )
            )
            for active_actions in itertools.product(*per_agent):
                result = pogema_block_both_step(active_state, active_actions)
                if goal_semantics == "finish":
                    keep = tuple(
                        local
                        for local, (position, goal) in enumerate(
                            zip(result.state.positions, result.state.goals)
                        )
                        if position != goal
                    )
                else:
                    keep = tuple(range(active_state.num_agents))
                next_indices = tuple(active_indices[local] for local in keep)
                next_positions = tuple(result.state.positions[local] for local in keep)
                next_key: StateKey = next_indices, next_positions
                new_g = g + 1
                if new_g >= best_g.get(next_key, math.inf):
                    continue

                if keep:
                    next_state = GridState(
                        height=state.height,
                        width=state.width,
                        obstacles=state.obstacles,
                        positions=next_positions,
                        goals=tuple(all_goals[index] for index in next_indices),
                        coordination_tokens=tuple(all_tokens[index] for index in next_indices),
                    )
                    next_h = self._lower_bound(next_state)
                    if not math.isfinite(next_h):
                        continue
                else:
                    next_h = 0

                full_action = [WAIT] * total_agents
                for local, original in enumerate(active_indices):
                    full_action[original] = int(active_actions[local])
                full_action_tuple = tuple(full_action)
                action_tie = tuple(-active_actions[local] for local in token_order)
                physical_tie = tuple(
                    (
                        result.state.positions[local],
                        result.state.goals[local],
                        result.state.coordination_tokens[local],
                    )
                    for local in token_order
                )
                best_g[next_key] = new_g
                parent[next_key] = key, full_action_tuple
                heapq.heappush(
                    open_set,
                    (new_g + next_h, next_h, (action_tie, physical_tie), new_g, next_key),
                )

        reason = "expansion_limit" if open_set else "state_space_exhausted"
        return ExactJointPlanResult(
            success=False,
            optimal=not open_set,
            joint_actions=(),
            steps=0,
            expansions=expansions,
            runtime_seconds=time.perf_counter() - started,
            termination_reason=reason,
            initial_lower_bound=lower_bound,
            goal_semantics=goal_semantics,
        )
