"""Exact, label-neutral resource-local clearance preparation."""
from __future__ import annotations

import heapq
import itertools
from collections import deque
from dataclasses import dataclass
from typing import Sequence

from .environment import ACTION_VECTORS, GridState, Position, WAIT
from .resources import SpatialResource


@dataclass(frozen=True)
class ClearancePlan:
    feasible: bool
    reason: str
    blocker_positions: tuple[Position, ...]
    safe_cells: tuple[Position, ...]
    first_actions_by_position: tuple[tuple[Position, int], ...] = ()
    targets_by_position: tuple[tuple[Position, Position], ...] = ()
    minimum_cell_moves: int | None = None
    minimum_joint_steps: int | None = None


def _neighbors(cell: Position, allowed: set[Position]) -> tuple[Position, ...]:
    row, col = cell
    return tuple(sorted(
        point for point in ((row - 1, col), (row, col - 1), (row, col + 1), (row + 1, col))
        if point in allowed
    ))


def _distances(starts: Sequence[Position], free: set[Position]) -> dict[Position, int]:
    distance = {point: 0 for point in starts}
    queue = deque(sorted(starts))
    while queue:
        current = queue.popleft()
        for nxt in _neighbors(current, free):
            if nxt not in distance:
                distance[nxt] = distance[current] + 1
                queue.append(nxt)
    return distance


def _component(start: Position, allowed: set[Position]) -> set[Position]:
    seen = {start}
    queue = deque([start])
    while queue:
        for nxt in _neighbors(queue.popleft(), allowed):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return seen


def _action(origin: Position, destination: Position) -> int:
    delta = destination[0] - origin[0], destination[1] - origin[1]
    return ACTION_VECTORS.index(delta)


def _traversal_exists(
    candidate_position: Position,
    resource: SpatialResource,
    entry_side: int,
    occupied: set[Position],
) -> bool:
    permitted = {
        candidate_position,
        *resource.cells,
        *resource.boundary_sides[1 - entry_side],
        *resource.clearance_sides[1 - entry_side],
    } - occupied
    targets = set(resource.clearance_sides[1 - entry_side])
    queue = deque([candidate_position])
    seen = {candidate_position}
    while queue:
        current = queue.popleft()
        if current in targets:
            return True
        for nxt in _neighbors(current, permitted):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return False


def safe_staging_cells(
    grid: GridState,
    resource: SpatialResource,
    entry_side: int,
    *,
    exclusive_interiors: frozenset[Position] = frozenset(),
) -> tuple[tuple[Position, ...], frozenset[Position]]:
    """Return `(safe, local_region)` for the directed exit side.

    The local region is the exit-side outside component at graph distance 1--3
    from C.  Safe cells are exactly its distance-3 layer, excluding every
    exclusive resource interior and cells occupied by agents that are already at
    their goals.
    """
    free = {
        (row, col)
        for row in range(grid.height)
        for col in range(grid.width)
        if (row, col) not in grid.obstacles
    }
    distance = _distances(resource.cells, free)
    outside = free - set(resource.cells)
    exit_side = 1 - entry_side
    exit_component = _component(resource.boundary_sides[exit_side][0], outside)
    local = frozenset(cell for cell in exit_component if distance.get(cell) in (1, 2, 3))
    permanent_goal_cells = {
        position for position, goal in zip(grid.positions, grid.goals) if position == goal
    }
    safe = tuple(sorted(
        cell for cell in local
        if distance.get(cell) == 3
        and cell not in resource.clearance_envelope(entry_side)
        and cell not in exclusive_interiors
        and cell not in permanent_goal_cells
    ))
    return safe, local


def plan_local_clearance(
    grid: GridState,
    resource: SpatialResource,
    entry_side: int,
    candidate_position: Position,
    *,
    exclusive_interiors: frozenset[Position] = frozenset(),
) -> ClearancePlan:
    """Find a minimum-move collision-free yield plan by exhaustive local search.

    Moving agents are represented by their physical positions, not array indices.
    Equal-cost solutions are resolved by canonical coordinate ordering.
    """
    envelope = resource.clearance_envelope(entry_side)
    blockers = tuple(sorted(
        position for position in grid.positions
        if position != candidate_position and position in envelope
    ))
    safe, local = safe_staging_cells(
        grid, resource, entry_side, exclusive_interiors=exclusive_interiors
    )
    if not blockers:
        return ClearancePlan(True, "ALREADY_CLEAR", (), safe, minimum_cell_moves=0, minimum_joint_steps=0)
    permanent = {
        position for position, goal in zip(grid.positions, grid.goals) if position == goal
    }
    if any(position in permanent for position in blockers):
        return ClearancePlan(False, "STAY_AT_GOAL_BLOCKER", blockers, safe)
    if any(position not in local for position in blockers):
        return ClearancePlan(False, "BLOCKER_OUTSIDE_LOCAL_YIELD_REGION", blockers, safe)

    fixed = set(grid.positions) - set(blockers)
    if len(set(safe) - fixed) < len(blockers):
        return ClearancePlan(False, "INSUFFICIENT_SAFE_STAGING_CAPACITY", blockers, safe)

    start = blockers
    best = {start: (0, 0)}
    parent: dict[
        tuple[Position, ...],
        tuple[tuple[Position, ...], tuple[tuple[Position, Position], ...]],
    ] = {}
    frontier = [(0, 0, start)]
    terminal = None
    while frontier:
        moves, steps, current = heapq.heappop(frontier)
        if best.get(current) != (moves, steps):
            continue
        if all(position in safe for position in current):
            if _traversal_exists(candidate_position, resource, entry_side, fixed | set(current)):
                terminal = current
                break
        current_set = set(current)
        options = [
            (position,) + tuple(p for p in _neighbors(position, set(local)) if p not in fixed)
            for position in current
        ]
        for proposed in itertools.product(*options):
            if len(set(proposed)) != len(proposed):
                continue
            if any(
                destination != origin and destination in current_set | fixed
                for origin, destination in zip(current, proposed)
            ):
                continue
            transitions = tuple(sorted(zip(current, proposed)))
            nxt = tuple(sorted(proposed))
            if nxt == current:
                continue
            added = sum(origin != destination for origin, destination in transitions)
            cost = moves + added, steps + 1
            if cost < best.get(nxt, (10**9, 10**9)):
                best[nxt] = cost
                parent[nxt] = current, transitions
                heapq.heappush(frontier, (*cost, nxt))

    if terminal is None:
        return ClearancePlan(False, "FINITE_LOCAL_STATE_SPACE_EXHAUSTED", blockers, safe)

    transitions_by_step = []
    cursor = terminal
    while cursor != start:
        previous, transitions = parent[cursor]
        transitions_by_step.append(transitions)
        cursor = previous
    transitions_by_step.reverse()

    labels = {position: position for position in start}
    for transitions in transitions_by_step:
        next_labels = {}
        for origin, destination in transitions:
            next_labels[destination] = labels[origin]
        labels = next_labels
    targets = tuple(sorted((origin, target) for target, origin in labels.items()))
    first = transitions_by_step[0]
    first_actions = tuple(sorted(
        (origin, _action(origin, destination)) for origin, destination in first
    ))
    minimum_moves, minimum_steps = best[terminal]
    return ClearancePlan(
        True,
        "EXACT_LOCAL_SEQUENCE_FOUND",
        blockers,
        safe,
        first_actions,
        targets,
        minimum_moves,
        minimum_steps,
    )
