"""Deterministic, agent-label-independent extraction of exclusive grid resources."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Iterable

from .environment import Position


@dataclass(frozen=True)
class SpatialResource:
    """A two-sided physical bottleneck with one-step exit staging.

    ``cells`` is the exclusive interior C, ``boundary_sides`` are B0/B1,
    and ``clearance_sides`` are the first free-cell layer beyond B0/B1.
    All sets are extracted from static geometry only.
    """

    resource_id: int
    cells: tuple[Position, ...]
    boundary_sides: tuple[tuple[Position, ...], tuple[Position, ...]]
    clearance_sides: tuple[tuple[Position, ...], tuple[Position, ...]]

    @property
    def service_bound(self) -> int:
        # Entry into C, traversal of C, B_out, then verified arrival in E_out.
        return len(self.cells) + 2

    def exit_side(self, entry_side: int) -> int:
        if entry_side not in (0, 1):
            raise ValueError("entry_side must be 0 or 1")
        return 1 - entry_side

    def exit_clearance(self, entry_side: int) -> frozenset[Position]:
        """Cells which must be vacant before a directed grant.

        The boundary layer is included because it is a mandatory physical transit
        cell between C and the outside staging layer E_out.
        """
        side = self.exit_side(entry_side)
        return frozenset((*self.boundary_sides[side], *self.clearance_sides[side]))

    def clearance_envelope(self, entry_side: int) -> frozenset[Position]:
        return frozenset((*self.cells, *self.exit_clearance(entry_side)))

    def entry_side(self, origin: Position, destination: Position) -> int | None:
        if destination not in self.cells:
            return None
        for side, boundary in enumerate(self.boundary_sides):
            if origin in boundary:
                return side
        return None

    def cleared(self, entry_side: int, origin: Position, destination: Position) -> bool:
        side = self.exit_side(entry_side)
        return origin in self.boundary_sides[side] and destination in self.clearance_sides[side]


def _neighbors(cell: Position, free: set[Position]) -> tuple[Position, ...]:
    row, col = cell
    return tuple(
        p for p in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1))
        if p in free
    )


def _articulation_points(free: set[Position]) -> set[Position]:
    discovery: dict[Position, int] = {}
    low: dict[Position, int] = {}
    parent: dict[Position, Position | None] = {}
    result: set[Position] = set()
    clock = 0

    def visit(u: Position) -> None:
        nonlocal clock
        clock += 1
        discovery[u] = low[u] = clock
        children = 0
        for v in sorted(_neighbors(u, free)):
            if v not in discovery:
                parent[v] = u
                children += 1
                visit(v)
                low[u] = min(low[u], low[v])
                if parent[u] is None and children > 1:
                    result.add(u)
                if parent[u] is not None and low[v] >= discovery[u]:
                    result.add(u)
            elif v != parent[u]:
                low[u] = min(low[u], discovery[v])

    for root in sorted(free):
        if root not in discovery:
            parent[root] = None
            visit(root)
    return result


def _components(cells: set[Position]) -> list[set[Position]]:
    remaining = set(cells)
    groups: list[set[Position]] = []
    while remaining:
        start = min(remaining)
        stack = [start]
        remaining.remove(start)
        group = {start}
        while stack:
            u = stack.pop()
            for v in _neighbors(u, cells):
                if v in remaining:
                    remaining.remove(v)
                    group.add(v)
                    stack.append(v)
        groups.append(group)
    return groups


def extract_spatial_resources(
    height: int, width: int, obstacles: Iterable[Position]
) -> tuple[SpatialResource, ...]:
    """Extract articulation corridor components with exactly two physical sides.

    Touching articulation cells are merged, so returned resources never overlap.
    Components with other than two outside connectivity components are rejected rather
    than assigned an ambiguous direction.
    """
    obstacle_set = set(obstacles)
    free = {(r, c) for r in range(height) for c in range(width)} - obstacle_set
    candidates = _articulation_points(free)
    resources: list[SpatialResource] = []
    for cells in sorted(_components(candidates), key=lambda x: tuple(sorted(x))):
        outside = free - cells
        outside_components = _components(outside)
        touching = []
        for component in outside_components:
            boundary = sorted({v for u in cells for v in _neighbors(u, free) if v in component})
            if boundary:
                touching.append(tuple(boundary))
        if len(touching) != 2:
            continue
        canonical_cells = tuple(sorted(cells))
        canonical_sides = tuple(sorted(touching))
        # E_s is the minimal one-step staging layer beyond B_s, restricted to the
        # same outside connected component.  It deliberately excludes C and both
        # boundary interfaces.  Side ordering is canonical and ID-independent.
        all_boundary = set(canonical_sides[0]) | set(canonical_sides[1])
        clearance = []
        for boundary in canonical_sides:
            boundary_set = set(boundary)
            component = next(c for c in outside_components if boundary_set <= c)
            staging = {
                v
                for b in boundary
                for v in _neighbors(b, free)
                if v in component and v not in all_boundary
            }
            clearance.append(tuple(sorted(staging)))
        canonical_clearance = tuple(clearance)
        digest = sha256(repr((canonical_cells, canonical_sides, canonical_clearance)).encode()).digest()
        resource_id = int.from_bytes(digest[:2], "big")
        resources.append(SpatialResource(resource_id, canonical_cells, canonical_sides, canonical_clearance))
    occupied: set[Position] = set()
    for resource in resources:
        overlap = occupied.intersection(resource.cells)
        if overlap:
            raise ValueError(f"overlapping resources are not admissible: {sorted(overlap)}")
        occupied.update(resource.cells)
    return tuple(sorted(resources, key=lambda r: r.resource_id))
