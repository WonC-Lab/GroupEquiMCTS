"""Temporally extended, exchangeable teammate commitments.

Commitments represent short trajectory plans or option commitments for agents.
They are agent-indexed objects that transform equivariantly under relabeling:
upsilon'_{sigma(i)} = upsilon_i.

Includes explicit ResourceReservation for restricted single-resource bottlenecks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .environment import ACTION_VECTORS, WAIT, Position
from .symmetry import permute_values


@dataclass(frozen=True)
class TrajectoryCommitment:
    """Immutable sequence of planned primitive actions for an individual agent."""

    actions: tuple[int, ...]
    mode: str = "transit"  # "transit", "yield", "wait", "done", "interrupted"
    reserved_cells: tuple[Position, ...] = ()

    def __post_init__(self) -> None:
        for action in self.actions:
            if not 0 <= action < len(ACTION_VECTORS):
                raise ValueError(f"Invalid primitive action {action} in commitment")

    @property
    def horizon(self) -> int:
        return len(self.actions)

    @property
    def is_empty(self) -> bool:
        return len(self.actions) == 0

    @property
    def next_action(self) -> int:
        return self.actions[0] if self.actions else WAIT

    def peek_next_action(self) -> int:
        """Query the next intended action without mutating or popping the sequence."""
        return self.actions[0] if self.actions else WAIT

    def advance(self, at_goal: bool = False, blocked: bool = False) -> TrajectoryCommitment:
        """Return the updated commitment after one environment step."""
        if at_goal or self.is_empty:
            return TrajectoryCommitment(actions=(), mode="done", reserved_cells=())
        if blocked:
            # If an intended move was blocked by dynamic conflict, terminate option to allow replanning
            return TrajectoryCommitment(actions=(), mode="interrupted", reserved_cells=())
        remaining = self.actions[1:]
        rem_cells = self.reserved_cells[1:] if len(self.reserved_cells) > 1 else ()
        return TrajectoryCommitment(
            actions=remaining,
            mode="done" if not remaining else self.mode,
            reserved_cells=rem_cells,
        )


def empty_commitments(num_agents: int) -> tuple[TrajectoryCommitment, ...]:
    return tuple(TrajectoryCommitment(actions=()) for _ in range(num_agents))


def create_commitments(
    action_sequences: Sequence[Sequence[int]],
    modes: Sequence[str] | None = None,
    reserved_cells_seq: Sequence[Sequence[Position]] | None = None,
) -> tuple[TrajectoryCommitment, ...]:
    if modes is None:
        modes = ["transit"] * len(action_sequences)
    if reserved_cells_seq is None:
        reserved_cells_seq = [()] * len(action_sequences)
    if len(action_sequences) != len(modes):
        raise ValueError("action_sequences and modes must have equal length")
    return tuple(
        TrajectoryCommitment(
            actions=tuple(seq),
            mode=mode,
            reserved_cells=tuple(res),
        )
        for seq, mode, res in zip(action_sequences, modes, reserved_cells_seq)
    )


def advance_commitments(
    commitments: Sequence[TrajectoryCommitment],
    at_goal: Sequence[bool],
    blocked: Sequence[bool] | None = None,
) -> tuple[TrajectoryCommitment, ...]:
    """Advance all commitments by one step, respecting goal arrival and collision blockage."""
    if len(commitments) != len(at_goal):
        raise ValueError("commitments and at_goal must have equal length")
    if blocked is None:
        blocked = [False] * len(commitments)
    return tuple(
        c.advance(at_goal=g, blocked=b)
        for c, g, b in zip(commitments, at_goal, blocked)
    )


def permute_commitments(
    commitments: Sequence[TrajectoryCommitment],
    permutation: Sequence[int],
) -> tuple[TrajectoryCommitment, ...]:
    """Apply permutation sigma to agent commitments: upsilon'_{sigma(i)} = upsilon_i."""
    return permute_values(commitments, permutation)


def extract_active_reservations(commitments: Sequence[TrajectoryCommitment]) -> dict[Position, int]:
    """Extract mapping from reserved cell to holding agent index."""
    res_map: dict[Position, int] = {}
    for agent_idx, comm in enumerate(commitments):
        for cell in comm.reserved_cells:
            if cell not in res_map:
                res_map[cell] = agent_idx
    return res_map
