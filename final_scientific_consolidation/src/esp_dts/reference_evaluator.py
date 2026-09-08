"""Auditable equivariant evaluator used only for theorem-alignment tests."""

from __future__ import annotations

import math
from typing import Callable, Sequence

from .environment import ACTION_VECTORS, GridState, StepResult, step
from .heuristic import build_safe_prior


class DistanceEvaluator:
    def __init__(
        self,
        transition: Callable[[GridState, Sequence[int]], StepResult] = step,
    ) -> None:
        self.transition = transition

    def evaluate(self, state: GridState):
        waiting = tuple(0 for _ in range(state.num_agents))
        priors = tuple(
            build_safe_prior(state, agent, waiting, transition=self.transition).probabilities
            for agent in range(state.num_agents)
        )
        scale = max(1, state.height + state.width - 2)
        values = tuple(
            -math.dist(position, goal) / scale
            for position, goal in zip(state.positions, state.goals)
        )
        return priors, values

    def intention_distributions(self, state: GridState, focal_agent: int, focal_action: int):
        priors, _ = self.evaluate(state)
        return tuple(
            tuple(1.0 if action == focal_action else 0.0 for action in range(len(ACTION_VECTORS)))
            if agent == focal_agent
            else distribution
            for agent, distribution in enumerate(priors)
        )
