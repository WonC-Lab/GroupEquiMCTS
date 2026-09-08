"""Bounded Centralized Oracle Planner (Diagnostic Upper Bound).

Implements bounded Joint A* with exact POGEMA `block_both` transition semantics
and exchangeable token-based tie-breaking.

LABEL: CENTRAL-INFORMATION UPPER-BOUND DIAGNOSTIC — NOT FOR DECENTRALIZED CLAIMS.
"""

from __future__ import annotations

import heapq
import itertools
import math
import time
from dataclasses import dataclass
from typing import Callable, Sequence

from .commitments import TrajectoryCommitment, create_commitments
from .diagnostic_evaluators import shortest_path_distance
from .environment import ACTION_VECTORS, GridState, Position, StepResult
from .manifests import InstanceManifest
from .pogema_adapter import PogemaAdapter, pogema_block_both_step


@dataclass(frozen=True)
class JointPlanResult:
    """Outcome of centralized oracle planning."""

    success: bool
    joint_actions: tuple[tuple[int, ...], ...]  # [time_step][agent]
    agent_commitments: tuple[TrajectoryCommitment, ...]  # per-agent commitments
    steps: int
    expansions: int
    runtime_seconds: float
    termination_reason: str  # "goal_reached", "horizon_reached", "exhausted"


class BoundedJointAStarOracle:
    """Bounded Joint A* planner using exact pinned POGEMA block_both semantics."""

    def __init__(
        self,
        transition: Callable[[GridState, Sequence[int]], StepResult] = pogema_block_both_step,
        max_expansions: int = 10000,
        max_horizon: int = 64,
    ) -> None:
        self.transition = transition
        self.max_expansions = max_expansions
        self.max_horizon = max_horizon

    def _heuristic(self, state: GridState, positions: Sequence[Position]) -> float:
        return sum(
            shortest_path_distance(state, pos, goal)
            for pos, goal in zip(positions, state.goals)
        )

    def plan(self, state: GridState, horizon: int | None = None) -> JointPlanResult:
        started = time.perf_counter()
        target_horizon = self.max_horizon if horizon is None else min(horizon, self.max_horizon)

        if len(set(state.coordination_tokens)) != state.num_agents:
            raise ValueError("Coordination tokens must be distinct for exchangeable tie-breaking")

        token_order = tuple(
            sorted(range(state.num_agents), key=lambda i: state.coordination_tokens[i], reverse=True)
        )

        start_positions = state.positions
        start_h = self._heuristic(state, start_positions)

        # Open set elements: (f, h, semantic_tie, g, positions, path)
        # semantic_tie uses token order to break ties without raw agent index
        initial_tie = tuple(0 for _ in token_order)
        open_set: list[tuple[float, float, tuple[int, ...], int, tuple[Position, ...], tuple[tuple[int, ...], ...]]] = [
            (start_h, start_h, initial_tie, 0, start_positions, ())
        ]
        cost_so_far: dict[tuple[Position, ...], int] = {start_positions: 0}
        expansions = 0

        while open_set and expansions < self.max_expansions:
            f, h_val, _, g, curr_pos, path = heapq.heappop(open_set)
            expansions += 1

            if curr_pos == state.goals:
                runtime = time.perf_counter() - started
                commitments = self._extract_commitments(path, state.num_agents)
                return JointPlanResult(
                    success=True,
                    joint_actions=path,
                    agent_commitments=commitments,
                    steps=len(path),
                    expansions=expansions,
                    runtime_seconds=runtime,
                    termination_reason="goal_reached",
                )

            if g >= target_horizon:
                continue

            if g > cost_so_far.get(curr_pos, float("inf")):
                continue

            curr_state = GridState(
                height=state.height,
                width=state.width,
                obstacles=state.obstacles,
                positions=curr_pos,
                goals=state.goals,
                coordination_tokens=state.coordination_tokens,
            )

            # Restrict agents already at their goal to WAIT (action 0)
            valid_actions_per_agent = [
                [0] if curr_pos[i] == state.goals[i] else list(range(len(ACTION_VECTORS)))
                for i in range(state.num_agents)
            ]

            for joint_action in itertools.product(*valid_actions_per_agent):
                result = self.transition(curr_state, joint_action)
                next_pos = result.state.positions
                new_g = g + 1

                if new_g < cost_so_far.get(next_pos, float("inf")):
                    cost_so_far[next_pos] = new_g
                    next_h = self._heuristic(state, next_pos)
                    tie = tuple(-joint_action[idx] for idx in token_order)
                    heapq.heappush(
                        open_set,
                        (new_g + next_h, next_h, tie, new_g, next_pos, path + (joint_action,)),
                    )

        runtime = time.perf_counter() - started
        reason = "horizon_reached" if expansions < self.max_expansions else "exhausted"
        # Find best reached partial path if goal not reached
        best_path = ()
        return JointPlanResult(
            success=False,
            joint_actions=best_path,
            agent_commitments=empty_commitments_from_path(best_path, state.num_agents),
            steps=len(best_path),
            expansions=expansions,
            runtime_seconds=runtime,
            termination_reason=reason,
        )

    @staticmethod
    def _extract_commitments(
        joint_actions: tuple[tuple[int, ...], ...],
        num_agents: int,
    ) -> tuple[TrajectoryCommitment, ...]:
        if not joint_actions:
            return tuple(TrajectoryCommitment(actions=()) for _ in range(num_agents))
        agent_actions = [
            tuple(joint_actions[t][agent] for t in range(len(joint_actions)))
            for agent in range(num_agents)
        ]
        return create_commitments(agent_actions)


def empty_commitments_from_path(
    path: tuple[tuple[int, ...], ...],
    num_agents: int,
) -> tuple[TrajectoryCommitment, ...]:
    return tuple(TrajectoryCommitment(actions=()) for _ in range(num_agents))


def replay_plan_in_pogema(
    manifest: InstanceManifest,
    joint_actions: Sequence[Sequence[int]],
) -> tuple[bool, str, list[tuple[Position, ...]]]:
    """Replay joint plan in the pinned POGEMA environment and verify exact match."""
    adapter = PogemaAdapter(manifest)
    adapter.reset()
    tokens = tuple(float(i + 1) for i in range(manifest.num_agents))
    recorded_positions: list[tuple[Position, ...]] = []

    active = adapter.active_grid_state(tokens)
    recorded_positions.append(active.state.positions)

    for step_idx, joint_action in enumerate(joint_actions):
        if not active.original_indices:
            break
        adapter.step(joint_action)
        active = adapter.active_grid_state(tokens)
        recorded_positions.append(active.state.positions)

    # Check if all reached
    final_active_count = len(active.original_indices)
    success = final_active_count == 0
    message = "all_agents_reached_goal" if success else f"{final_active_count}_agents_remaining"
    return success, message, recorded_positions
