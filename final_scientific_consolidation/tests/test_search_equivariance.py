from __future__ import annotations

import itertools
import unittest

from esp_dts import DecentralizedPUCT, DistanceEvaluator, GridState, permute_state


class SearchEquivarianceTests(unittest.TestCase):
    def test_finite_budget_root_statistics_are_pathwise_equivariant(self) -> None:
        state = GridState(
            height=7,
            width=7,
            obstacles=frozenset({(0, 3), (3, 3), (6, 3)}),
            positions=((2, 1), (2, 3), (4, 2), (5, 5)),
            goals=((5, 5), (5, 1), (1, 2), (1, 5)),
            coordination_tokens=(0.83, 0.21, 0.67, 0.44),
        )
        search = DecentralizedPUCT(
            evaluator=DistanceEvaluator(),
            simulations=32,
            max_depth=10,
            c_puct=1.4,
            gamma=0.95,
        )

        for focal_agent in range(state.num_agents):
            expected = search.search(state, focal_agent)
            for permutation in itertools.permutations(range(state.num_agents)):
                new_focal_agent = permutation.index(focal_agent)
                actual = search.search(permute_state(state, permutation), new_focal_agent)
                self.assertEqual(actual.visits, expected.visits)
                for actual_q, expected_q in zip(actual.q_values, expected.q_values):
                    self.assertAlmostEqual(actual_q, expected_q, places=14)
                for actual_p, expected_p in zip(actual.policy, expected.policy):
                    self.assertAlmostEqual(actual_p, expected_p, places=14)


if __name__ == "__main__":
    unittest.main()

