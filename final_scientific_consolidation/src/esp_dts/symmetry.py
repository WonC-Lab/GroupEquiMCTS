"""Agent-relabeling utilities with an explicit permutation convention."""

from __future__ import annotations

from typing import Sequence, TypeVar

from .environment import GridState

T = TypeVar("T")


def _validate_permutation(permutation: Sequence[int], size: int) -> None:
    if len(permutation) != size or set(permutation) != set(range(size)):
        raise ValueError("Expected a permutation of range(size)")


def permute_values(values: Sequence[T], permutation: Sequence[int]) -> tuple[T, ...]:
    """Return new rows in old-row order `permutation`.

    This matches tensor indexing such as ``x[list(permutation)]``.
    """

    _validate_permutation(permutation, len(values))
    return tuple(values[index] for index in permutation)


def permute_actions(actions: Sequence[int], permutation: Sequence[int]) -> tuple[int, ...]:
    return permute_values(actions, permutation)


def permute_state(state: GridState, permutation: Sequence[int]) -> GridState:
    _validate_permutation(permutation, state.num_agents)
    return GridState(
        height=state.height,
        width=state.width,
        obstacles=state.obstacles,
        positions=permute_values(state.positions, permutation),
        goals=permute_values(state.goals, permutation),
        coordination_tokens=permute_values(state.coordination_tokens, permutation),
    )

