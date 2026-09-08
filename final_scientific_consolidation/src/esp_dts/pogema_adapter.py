"""Pinned POGEMA adapter and a matching block-both search transition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .environment import ACTION_VECTORS, GridState, StepResult, proposed_destinations
from .manifests import InstanceManifest

POGEMA_COMMIT = "2e27a16af86fe47dfa62ab2f685a659ed5dc9910"


def manifest_map(manifest: InstanceManifest) -> list[list[int]]:
    grid = [[0 for _ in range(manifest.width)] for _ in range(manifest.height)]
    for row, col in manifest.obstacles:
        grid[row][col] = 1
    return grid


def pogema_block_both_step(state: GridState, actions: Sequence[int]) -> StepResult:
    """Replicate POGEMA 2.0 `block_both` collision semantics.

    Every current agent cell is reserved. Moves into an origin, common
    destinations, obstacles, or boundaries are blocked. This intentionally
    disallows following moves and rotations, matching the pinned environment.
    """

    proposals, invalid = proposed_destinations(state, actions)
    destination_counts: dict[tuple[int, int], int] = {}
    for destination in proposals:
        destination_counts[destination] = destination_counts.get(destination, 0) + 1
    occupied = set(state.positions)
    blocked: list[bool] = []
    for index, destination in enumerate(proposals):
        moving = destination != state.positions[index]
        conflict = moving and (destination_counts[destination] > 1 or destination in occupied)
        blocked.append(invalid[index] or conflict)
    final_positions = tuple(
        state.positions[index] if blocked[index] else proposals[index]
        for index in range(state.num_agents)
    )
    moved = tuple(final_positions[i] != state.positions[i] for i in range(state.num_agents))
    reached_now = tuple(
        final_positions[i] == state.goals[i] and state.positions[i] != state.goals[i]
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
        rewards=tuple(1.0 if reached else 0.0 for reached in reached_now),
        collided=tuple(blocked[i] and not invalid[i] for i in range(state.num_agents)),
        invalid=invalid,
        moved=moved,
    )


@dataclass
class ActiveGridState:
    state: GridState
    original_indices: tuple[int, ...]


class PogemaAdapter:
    def __init__(self, manifest: InstanceManifest) -> None:
        if manifest.collision_system != "block_both":
            raise ValueError("The symmetry-preserving pilot requires collision_system='block_both'")
        try:
            from pogema import GridConfig, pogema_v0
        except ImportError as error:
            raise RuntimeError("Install the pinned POGEMA dependency before using this adapter") from error

        self.manifest = manifest
        config = GridConfig(
            map=manifest_map(manifest),
            agents_xy=[list(position) for position in manifest.agents_xy],
            targets_xy=[list(position) for position in manifest.targets_xy],
            num_agents=manifest.num_agents,
            obs_radius=manifest.obs_radius,
            collision_system=manifest.collision_system,
            max_episode_steps=manifest.max_episode_steps,
            seed=manifest.seed,
        )
        self.env = pogema_v0(config)
        self._active = [True] * manifest.num_agents

    def reset(self):
        observations, infos = self.env.reset(seed=self.manifest.seed)
        self._active = [bool(info.get("is_active", True)) for info in infos]
        return observations, infos

    def step(self, actions: Sequence[int]):
        result = self.env.step(list(actions))
        _, _, terminated, truncated, infos = result
        self._active = [not (terminated[i] or truncated[i]) for i in range(self.manifest.num_agents)]
        return result

    def active_grid_state(self, coordination_tokens: Sequence[float]) -> ActiveGridState:
        if len(coordination_tokens) != self.manifest.num_agents:
            raise ValueError("One coordination token is required per original agent")
        padding = self.manifest.obs_radius
        absolute_positions = self.env.unwrapped.get_agents_xy()
        original_indices = tuple(index for index, active in enumerate(self._active) if active)
        positions = tuple(
            (absolute_positions[index][0] - padding, absolute_positions[index][1] - padding)
            for index in original_indices
        )
        state = GridState(
            height=self.manifest.height,
            width=self.manifest.width,
            obstacles=frozenset(self.manifest.obstacles),
            positions=positions,
            goals=tuple(self.manifest.targets_xy[index] for index in original_indices),
            coordination_tokens=tuple(coordination_tokens[index] for index in original_indices),
        )
        return ActiveGridState(state=state, original_indices=original_indices)

