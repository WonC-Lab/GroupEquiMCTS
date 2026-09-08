from __future__ import annotations

import itertools
import random
import unittest

from esp_dts import (
    GridState,
    arbitrate_proposals,
    build_safe_prior,
    one_step_safe_actions,
    permute_actions,
    permute_state,
    permute_values,
    step,
)


def base_state() -> GridState:
    return GridState(
        height=7,
        width=7,
        obstacles=frozenset({(0, 3), (3, 3), (6, 3)}),
        positions=((2, 1), (2, 3), (4, 2), (5, 5)),
        goals=((5, 5), (5, 1), (1, 2), (1, 5)),
        coordination_tokens=(0.83, 0.21, 0.67, 0.44),
    )


class FoundationalSymmetryTests(unittest.TestCase):
    def test_transition_commutes_with_all_agent_permutations(self) -> None:
        state = base_state()
        rng = random.Random(17)
        action_samples = [tuple(rng.randrange(5) for _ in range(state.num_agents)) for _ in range(50)]
        for permutation in itertools.permutations(range(state.num_agents)):
            permuted_state = permute_state(state, permutation)
            for actions in action_samples:
                original = step(state, actions)
                transformed = step(permuted_state, permute_actions(actions, permutation))
                self.assertEqual(transformed.state, permute_state(original.state, permutation))
                self.assertEqual(transformed.rewards, permute_values(original.rewards, permutation))
                self.assertEqual(transformed.collided, permute_values(original.collided, permutation))
                self.assertEqual(transformed.invalid, permute_values(original.invalid, permutation))
                self.assertEqual(transformed.moved, permute_values(original.moved, permutation))

    def test_arbitration_commutes_with_all_agent_permutations(self) -> None:
        state = base_state()
        actions = (4, 3, 1, 0)
        expected = arbitrate_proposals(state, actions)
        for permutation in itertools.permutations(range(state.num_agents)):
            actual = arbitrate_proposals(
                permute_state(state, permutation),
                permute_actions(actions, permutation),
            )
            self.assertEqual(actual, permute_actions(expected, permutation))

    def test_priority_breaks_a_symmetric_vertex_conflict_without_index_privilege(self) -> None:
        state = GridState(
            height=3,
            width=3,
            obstacles=frozenset(),
            positions=((1, 0), (1, 2)),
            goals=((1, 2), (1, 0)),
            coordination_tokens=(0.2, 0.9),
        )
        actions = (4, 3)
        self.assertEqual(arbitrate_proposals(state, actions), (0, 3))
        permutation = (1, 0)
        self.assertEqual(
            arbitrate_proposals(permute_state(state, permutation), permute_actions(actions, permutation)),
            (3, 0),
        )

    def test_safe_action_set_and_prior_commute_with_relabelling(self) -> None:
        state = base_state()
        predicted = (4, 3, 1, 0)
        for permutation in itertools.permutations(range(state.num_agents)):
            permuted_state = permute_state(state, permutation)
            permuted_actions = permute_actions(predicted, permutation)
            for new_index, old_index in enumerate(permutation):
                expected_safe = one_step_safe_actions(state, old_index, predicted)
                actual_safe = one_step_safe_actions(permuted_state, new_index, permuted_actions)
                self.assertEqual(actual_safe, expected_safe)
                expected_prior = build_safe_prior(state, old_index, predicted)
                actual_prior = build_safe_prior(permuted_state, new_index, permuted_actions)
                self.assertEqual(actual_prior.safe_actions, expected_prior.safe_actions)
                for actual, expected in zip(actual_prior.probabilities, expected_prior.probabilities):
                    self.assertAlmostEqual(actual, expected, places=14)

    def test_safe_prior_has_exact_zero_mass_outside_safe_set(self) -> None:
        state = base_state()
        prior = build_safe_prior(state, 0, (4, 3, 1, 0))
        self.assertTrue(prior.theorem_applicable)
        self.assertAlmostEqual(sum(prior.probabilities), 1.0)
        for action, probability in enumerate(prior.probabilities):
            if action not in prior.safe_actions:
                self.assertEqual(probability, 0.0)

    def test_agent_at_goal_has_wait_only_prior(self) -> None:
        at_goal = GridState(
            height=4,
            width=4,
            obstacles=frozenset(),
            positions=((0, 0), (3, 3)),
            goals=((0, 0), (0, 3)),
            coordination_tokens=(0.3, 0.7),
        )
        prior = build_safe_prior(at_goal, 0, (0, 0))
        self.assertEqual(prior.safe_actions, (0,))
        self.assertEqual(prior.probabilities, (1.0, 0.0, 0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
