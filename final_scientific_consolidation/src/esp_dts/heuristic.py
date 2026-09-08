"""Hard-support one-step safe heuristic prior."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

from .environment import ACTION_VECTORS, WAIT, GridState, StepResult, step

Transition = Callable[[GridState, Sequence[int]], StepResult]


@dataclass(frozen=True)
class SafePrior:
    probabilities: tuple[float, ...]
    safe_actions: tuple[int, ...]
    theorem_applicable: bool


def one_step_safe_actions(
    state: GridState,
    focal_agent: int,
    predicted_joint_actions: Sequence[int],
    transition: Transition = step,
) -> tuple[int, ...]:
    if not 0 <= focal_agent < state.num_agents:
        raise IndexError("Invalid focal agent")
    if len(predicted_joint_actions) != state.num_agents:
        raise ValueError("One predicted action is required per agent")
    if state.positions[focal_agent] == state.goals[focal_agent]:
        return (WAIT,)

    safe: list[int] = []
    for action in range(len(ACTION_VECTORS)):
        counterfactual = list(predicted_joint_actions)
        counterfactual[focal_agent] = action
        result = transition(state, counterfactual)
        if not result.invalid[focal_agent] and not result.collided[focal_agent]:
            safe.append(action)
    return tuple(safe)


def build_safe_prior(
    state: GridState,
    focal_agent: int,
    predicted_joint_actions: Sequence[int],
    temperature: float = 1.0,
    transition: Transition = step,
) -> SafePrior:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    safe = one_step_safe_actions(state, focal_agent, predicted_joint_actions, transition=transition)
    if not safe:
        fallback = [0.0] * len(ACTION_VECTORS)
        fallback[WAIT] = 1.0
        return SafePrior(tuple(fallback), tuple(), False)

    position = state.positions[focal_agent]
    goal = state.goals[focal_agent]
    scores: dict[int, float] = {}
    for action in safe:
        delta = ACTION_VECTORS[action]
        destination = position[0] + delta[0], position[1] + delta[1]
        scores[action] = -math.dist(destination, goal) / temperature
    offset = max(scores.values())
    weights = {action: math.exp(score - offset) for action, score in scores.items()}
    normalizer = sum(weights.values())
    probabilities = [0.0] * len(ACTION_VECTORS)
    for action, weight in weights.items():
        probabilities[action] = weight / normalizer
    return SafePrior(tuple(probabilities), safe, True)
