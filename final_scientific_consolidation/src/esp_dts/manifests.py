"""Versioned, hash-addressed MAPF instance manifests."""

from __future__ import annotations

import hashlib
import json
import random
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

Position = tuple[int, int]


@dataclass(frozen=True)
class InstanceManifest:
    schema_version: int
    family: str
    seed: int
    height: int
    width: int
    density: float
    obs_radius: int
    max_episode_steps: int
    collision_system: str
    obstacles: tuple[Position, ...]
    agents_xy: tuple[Position, ...]
    targets_xy: tuple[Position, ...]
    instance_id: str

    @property
    def num_agents(self) -> int:
        return len(self.agents_xy)

    def payload_without_id(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("instance_id")
        return payload

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json_dict(cls, payload: dict[str, Any]) -> "InstanceManifest":
        converted = dict(payload)
        for key in ("obstacles", "agents_xy", "targets_xy"):
            converted[key] = tuple(tuple(position) for position in converted[key])
        manifest = cls(**converted)
        expected = manifest_hash(manifest.payload_without_id())
        if manifest.instance_id != expected:
            raise ValueError(f"Manifest hash mismatch: expected {expected}")
        return manifest


def manifest_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _largest_free_component(height: int, width: int, obstacles: set[Position]) -> list[Position]:
    unvisited = {
        (row, col)
        for row in range(height)
        for col in range(width)
        if (row, col) not in obstacles
    }
    components: list[list[Position]] = []
    while unvisited:
        start = min(unvisited)
        queue = deque([start])
        unvisited.remove(start)
        component: list[Position] = []
        while queue:
            row, col = queue.popleft()
            component.append((row, col))
            for neighbor in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
                if neighbor in unvisited:
                    unvisited.remove(neighbor)
                    queue.append(neighbor)
        components.append(component)
    return max(components, key=len, default=[])


def generate_random_manifest(
    *,
    seed: int,
    height: int,
    width: int,
    density: float,
    num_agents: int,
    obs_radius: int,
    max_episode_steps: int,
    collision_system: str = "block_both",
) -> InstanceManifest:
    if not 0 <= density < 1:
        raise ValueError("density must lie in [0, 1)")
    if num_agents <= 0:
        raise ValueError("num_agents must be positive")
    rng = random.Random(seed)
    obstacles = {
        (row, col)
        for row in range(height)
        for col in range(width)
        if rng.random() < density
    }
    component = _largest_free_component(height, width, obstacles)
    if len(component) < 2 * num_agents:
        raise ValueError("Largest free component cannot hold distinct starts and targets")
    selected = rng.sample(component, 2 * num_agents)
    agents = tuple(selected[:num_agents])
    targets = tuple(selected[num_agents:])
    payload: dict[str, Any] = {
        "schema_version": 1,
        "family": "random",
        "seed": seed,
        "height": height,
        "width": width,
        "density": density,
        "obs_radius": obs_radius,
        "max_episode_steps": max_episode_steps,
        "collision_system": collision_system,
        "obstacles": tuple(sorted(obstacles)),
        "agents_xy": agents,
        "targets_xy": targets,
    }
    return InstanceManifest(**payload, instance_id=manifest_hash(payload))


def generate_bottleneck_manifest(
    *,
    seed: int,
    height: int = 9,
    width: int = 9,
    num_agents: int = 4,
    obs_radius: int = 3,
    max_episode_steps: int = 48,
    collision_system: str = "block_both",
) -> InstanceManifest:
    """Create two rooms connected by a one-cell central doorway."""

    if height < 7 or width < 9 or height % 2 == 0 or width % 2 == 0:
        raise ValueError("Bottleneck maps require odd height/width of at least 7x9")
    if num_agents < 2 or num_agents % 2:
        raise ValueError("Bottleneck pilot requires a positive even agent count")
    half = num_agents // 2
    door_row = height // 2
    wall_col = width // 2
    obstacles = {(row, wall_col) for row in range(height) if row != door_row}
    candidate_rows = [row for row in range(1, height - 1) if row != door_row]
    if len(candidate_rows) < half:
        raise ValueError("Map height is insufficient for the requested agents")
    rng = random.Random(seed)
    rows = sorted(rng.sample(candidate_rows, half))
    left = tuple((row, 1) for row in rows)
    right = tuple((row, width - 2) for row in reversed(rows))
    agents = left + right
    targets = tuple(reversed(right)) + tuple(reversed(left))
    payload: dict[str, Any] = {
        "schema_version": 1,
        "family": "bottleneck",
        "seed": seed,
        "height": height,
        "width": width,
        "density": len(obstacles) / (height * width),
        "obs_radius": obs_radius,
        "max_episode_steps": max_episode_steps,
        "collision_system": collision_system,
        "obstacles": tuple(sorted(obstacles)),
        "agents_xy": agents,
        "targets_xy": targets,
    }
    return InstanceManifest(**payload, instance_id=manifest_hash(payload))


def generate_corridor_manifest(
    *,
    seed: int,
    length: int = 9,
    num_agents: int = 2,
    obs_radius: int = 3,
    max_episode_steps: int = 48,
    collision_system: str = "block_both",
) -> InstanceManifest:
    """Create a 1-wide corridor with agents starting on opposite ends and passing bays."""
    height = 3
    width = length
    obstacles = set()
    # Obstacles on top and bottom rows except for a passing bay in the center
    bay_col = width // 2
    for c in range(width):
        if c != bay_col:
            obstacles.add((0, c))
            obstacles.add((2, c))
    agents = ((1, 0), (1, width - 1))
    targets = ((1, width - 1), (1, 0))
    payload: dict[str, Any] = {
        "schema_version": 1,
        "family": "corridor",
        "seed": seed,
        "height": height,
        "width": width,
        "density": len(obstacles) / (height * width),
        "obs_radius": obs_radius,
        "max_episode_steps": max_episode_steps,
        "collision_system": collision_system,
        "obstacles": tuple(sorted(obstacles)),
        "agents_xy": agents,
        "targets_xy": targets,
    }
    return InstanceManifest(**payload, instance_id=manifest_hash(payload))



def save_manifest(manifest: InstanceManifest, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.to_json_dict(), indent=2, sort_keys=True), encoding="utf-8")


def load_manifest(path: Path) -> InstanceManifest:
    return InstanceManifest.from_json_dict(json.loads(path.read_text(encoding="utf-8")))
