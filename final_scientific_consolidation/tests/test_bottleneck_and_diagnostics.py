from __future__ import annotations

import itertools
import unittest

from esp_dts.diagnostic_evaluators import (
    BFSHeuristicEvaluator,
    centralized_oracle_actions,
    local_agent_view,
    shortest_path_distance,
)
from esp_dts.manifests import generate_bottleneck_manifest
from esp_dts.pogema_adapter import PogemaAdapter, pogema_block_both_step
from esp_dts.symmetry import permute_actions, permute_state


class BottleneckDiagnosticTests(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest = generate_bottleneck_manifest(
            seed=201, height=9, width=13, num_agents=4, obs_radius=3, max_episode_steps=64
        )
        adapter = PogemaAdapter(self.manifest)
        adapter.reset()
        self.state = adapter.active_grid_state((0.11, 0.37, 0.59, 0.83)).state

    def test_bottleneck_paths_cross_the_single_door(self) -> None:
        for position, goal in zip(self.state.positions, self.state.goals):
            self.assertGreater(shortest_path_distance(self.state, position, goal), abs(position[1] - goal[1]))

    def test_local_view_uses_square_observation_radius(self) -> None:
        local, focal, visible = local_agent_view(self.state, 0, obs_radius=3)
        self.assertEqual(visible[focal], 0)
        focal_position = self.state.positions[0]
        for position in local.positions:
            self.assertLessEqual(max(abs(position[0] - focal_position[0]), abs(position[1] - focal_position[1])), 3)

    def test_bfs_evaluator_is_permutation_equivariant(self) -> None:
        evaluator = BFSHeuristicEvaluator(pogema_block_both_step)
        expected_priors, expected_values = evaluator.evaluate(self.state)
        for permutation in itertools.permutations(range(self.state.num_agents)):
            priors, values = evaluator.evaluate(permute_state(self.state, permutation))
            self.assertEqual(priors, tuple(expected_priors[index] for index in permutation))
            self.assertEqual(values, tuple(expected_values[index] for index in permutation))

    def test_centralized_oracle_actions_commute_with_permutation(self) -> None:
        expected = centralized_oracle_actions(self.state, pogema_block_both_step)
        for permutation in itertools.permutations(range(self.state.num_agents)):
            actual = centralized_oracle_actions(permute_state(self.state, permutation), pogema_block_both_step)
            self.assertEqual(actual, permute_actions(expected, permutation))


if __name__ == "__main__":
    unittest.main()

