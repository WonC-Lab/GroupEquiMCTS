"""Permutation-compatible simultaneous grid transition.

The implementation deliberately has no agent-index priority.  All conflict
decisions are functions of physical proposals and are therefore invariant to
the storage order of homogeneous agents.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

Position = tuple[int, int]

WAIT = 0
UP = 1
DOWN = 2
LEFT = 3
RIGHT = 4

ACTION_VECTORS: tuple[Position, ...] = (
    (0, 0),
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
)


@dataclass(frozen=True)
class GridState:
    """Immutable labelled state.

    Coordination tokens are agent-indexed random variables.  They are not
    permanent identifiers and must be permuted together with the agents.
    """

    height: int
    width: int
    obstacles: frozenset[Position]
    positions: tuple[Position, ...]
    goals: tuple[Position, ...]
    coordination_tokens: tuple[float, ...]

    def __post_init__(self) -> None:
        count = len(self.positions)
        if len(self.goals) != count or len(self.coordination_tokens) != count:
            raise ValueError("All agent-indexed fields must have equal length")
        if len(set(self.positions)) != count:
            raise ValueError("Agent positions must be distinct")
        if any(not (0 <= r < self.height and 0 <= c < self.width) for r, c in self.positions):
            raise ValueError("Agent position outside the grid")
        if any(position in self.obstacles for position in self.positions):
            raise ValueError("Agent position overlaps an obstacle")

    @property
    def num_agents(self) -> int:
        return len(self.positions)

    @property
    def done(self) -> bool:
        return self.positions == self.goals


@dataclass(frozen=True)
class StepResult:
    state: GridState
    rewards: tuple[float, ...]
    collided: tuple[bool, ...]
    invalid: tuple[bool, ...]
    moved: tuple[bool, ...]


def _in_bounds(state: GridState, position: Position) -> bool:
    row, col = position
    return 0 <= row < state.height and 0 <= col < state.width


def _add(position: Position, delta: Position) -> Position:
    return position[0] + delta[0], position[1] + delta[1]


def proposed_destinations(state: GridState, actions: Sequence[int]) -> tuple[tuple[Position, ...], tuple[bool, ...]]:
    if len(actions) != state.num_agents:
        raise ValueError("One action is required per agent")

    destinations: list[Position] = []
    invalid: list[bool] = []
    for position, goal, action in zip(state.positions, state.goals, actions):
        if not 0 <= action < len(ACTION_VECTORS):
            raise ValueError(f"Unknown action {action}")
        # A one-shot MAPF agent remains at its goal.
        destination = position if position == goal else _add(position, ACTION_VECTORS[action])
        is_invalid = not _in_bounds(state, destination) or destination in state.obstacles
        destinations.append(position if is_invalid else destination)
        invalid.append(is_invalid)
    return tuple(destinations), tuple(invalid)


def _duplicate_positions(positions: Iterable[Position]) -> set[Position]:
    seen: set[Position] = set()
    duplicates: set[Position] = set()
    for position in positions:
        if position in seen:
            duplicates.add(position)
        seen.add(position)
    return duplicates


def step(state: GridState, actions: Sequence[int]) -> StepResult:
    """Apply a simultaneous action with order-independent conflict rejection.

    Vertex conflicts, edge swaps, and secondary occupancy conflicts are rejected.
    Rejection is iterated to a fixed point because a rejected mover becomes a
    stationary obstacle for other proposed moves.
    """

    proposals, invalid = proposed_destinations(state, actions)
    rejected = {index for index, flag in enumerate(invalid) if flag}
    collided: set[int] = set()

    while True:
        next_positions = tuple(
            state.positions[index] if index in rejected else proposals[index]
            for index in range(state.num_agents)
        )
        new_rejections: set[int] = set()

        duplicate_cells = _duplicate_positions(next_positions)
        for index, destination in enumerate(next_positions):
            if destination in duplicate_cells and proposals[index] != state.positions[index]:
                new_rejections.add(index)

        for i in range(state.num_agents):
            if i in rejected or proposals[i] == state.positions[i]:
                continue
            for j in range(i + 1, state.num_agents):
                if j in rejected or proposals[j] == state.positions[j]:
                    continue
                if proposals[i] == state.positions[j] and proposals[j] == state.positions[i]:
                    new_rejections.update((i, j))

        new_rejections.difference_update(rejected)
        if not new_rejections:
            break
        collided.update(new_rejections)
        rejected.update(new_rejections)

    final_positions = tuple(
        state.positions[index] if index in rejected else proposals[index]
        for index in range(state.num_agents)
    )
    moved = tuple(final_positions[i] != state.positions[i] for i in range(state.num_agents))
    reached_now = tuple(
        final_positions[i] == state.goals[i] and state.positions[i] != state.goals[i]
        for i in range(state.num_agents)
    )
    rewards = tuple(
        1.0 if reached_now[i] else -1.0 if invalid[i] or i in collided else -0.01
        for i in range(state.num_agents)
    )
    next_state = GridState(
        height=state.height,
        width=state.width,
        obstacles=state.obstacles,
        positions=final_positions,
        goals=state.goals,
        coordination_tokens=state.coordination_tokens,
    )
    return StepResult(
        state=next_state,
        rewards=rewards,
        collided=tuple(i in collided for i in range(state.num_agents)),
        invalid=invalid,
        moved=moved,
    )

