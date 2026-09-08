from __future__ import annotations

import itertools
import random
import tempfile
import unittest
from pathlib import Path

from esp_dts.manifests import generate_random_manifest, load_manifest, save_manifest
from esp_dts.pogema_adapter import PogemaAdapter, pogema_block_both_step
from esp_dts.symmetry import permute_actions, permute_state, permute_values


class ManifestAndPogemaTests(unittest.TestCase):
    def test_manifest_round_trip_and_hash_validation(self) -> None:
        manifest = generate_random_manifest(
            seed=101,
            height=11,
            width=11,
            density=0.15,
            num_agents=4,
            obs_radius=3,
            max_episode_steps=32,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "instance.json"
            save_manifest(manifest, path)
            self.assertEqual(load_manifest(path), manifest)

    def test_pogema_adapter_preserves_explicit_instance(self) -> None:
        manifest = generate_random_manifest(
            seed=102,
            height=11,
            width=11,
            density=0.15,
            num_agents=4,
            obs_radius=3,
            max_episode_steps=32,
        )
        adapter = PogemaAdapter(manifest)
        observations, infos = adapter.reset()
        self.assertEqual(len(observations), manifest.num_agents)
        self.assertEqual(len(infos), manifest.num_agents)
        active = adapter.active_grid_state((0.11, 0.37, 0.59, 0.83))
        self.assertEqual(active.state.positions, manifest.agents_xy)
        self.assertEqual(active.state.goals, manifest.targets_xy)

    def test_matching_block_both_transition_is_permutation_equivariant(self) -> None:
        manifest = generate_random_manifest(
            seed=103,
            height=9,
            width=9,
            density=0.1,
            num_agents=4,
            obs_radius=2,
            max_episode_steps=24,
        )
        adapter = PogemaAdapter(manifest)
        adapter.reset()
        state = adapter.active_grid_state((0.13, 0.29, 0.61, 0.97)).state
        actions = (1, 2, 3, 4)
        expected = pogema_block_both_step(state, actions)
        for permutation in itertools.permutations(range(state.num_agents)):
            actual = pogema_block_both_step(
                permute_state(state, permutation), permute_actions(actions, permutation)
            )
            self.assertEqual(actual.state, permute_state(expected.state, permutation))
            self.assertEqual(actual.rewards, permute_values(expected.rewards, permutation))
            self.assertEqual(actual.collided, permute_values(expected.collided, permutation))

    def test_matching_transition_agrees_with_pinned_pogema(self) -> None:
        manifest = generate_random_manifest(
            seed=111,
            height=9,
            width=9,
            density=0.1,
            num_agents=4,
            obs_radius=2,
            max_episode_steps=16,
        )
        rng = random.Random(9)
        action_profiles = [tuple(rng.randrange(5) for _ in range(4)) for _ in range(25)]
        for actions in action_profiles:
            adapter = PogemaAdapter(manifest)
            adapter.reset()
            state = adapter.active_grid_state((0.1, 0.2, 0.3, 0.4)).state
            expected = pogema_block_both_step(state, actions)
            _, rewards, _, _, _ = adapter.step(actions)
            padding = manifest.obs_radius
            actual_positions = tuple(
                (row - padding, col - padding)
                for row, col in adapter.env.unwrapped.get_agents_xy()
            )
            self.assertEqual(actual_positions, expected.state.positions)
            self.assertEqual(tuple(rewards), expected.rewards)


if __name__ == "__main__":
    unittest.main()
