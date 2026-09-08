"""Comprehensive test suite for neural network permutation equivariance.

Verifies Lemma 1 and Theorem 1 when using EquivariantPolicyValueNet in PUCT search.
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import itertools
import unittest
import torch

from esp_dts.commitments import TrajectoryCommitment, permute_commitments
from esp_dts.environment import GridState
from esp_dts.nn import EquivariantPolicyValueNet, NeuralEvaluator
from esp_dts.pogema_adapter import pogema_block_both_step
from esp_dts.search import DecentralizedPUCT
from esp_dts.symmetry import permute_state


class NeuralEquivarianceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = EquivariantPolicyValueNet(
            node_input_dim=12,
            hidden_dim=32,
            num_layers=2,
            num_heads=4,
            obs_radius=3,
        )
        self.model.eval()

        self.state = GridState(
            width=9,
            height=9,
            positions=((1, 1), (1, 7), (7, 1), (7, 7)),
            goals=((7, 7), (7, 1), (1, 7), (1, 1)),
            obstacles=frozenset({(4, 4), (4, 5)}),
            coordination_tokens=(0.12, 0.45, 0.78, 0.91),
        )

    def test_lemma1_exact_neural_equivariance_under_all_permutations(self):
        """Verify Lemma 1: network output permutes consistently across all 24 permutations."""
        with torch.no_grad():
            base_policy, base_intention, base_value = self.model.evaluate_state(self.state)

        for perm in itertools.permutations(range(4)):
            permuted_state = permute_state(self.state, perm)

            with torch.no_grad():
                p_policy, p_intention, p_value = self.model.evaluate_state(permuted_state)

            # In our permute_state convention: permuted_positions[new_i] = positions[perm[new_i]]
            for new_k in range(4):
                old_k = perm[new_k]
                torch.testing.assert_close(
                    p_policy[new_k],
                    base_policy[old_k],
                    rtol=1e-5,
                    atol=1e-5,
                    msg=f"Policy mismatch for perm {perm} at index {new_k}",
                )
                torch.testing.assert_close(
                    p_intention[new_k],
                    base_intention[old_k],
                    rtol=1e-5,
                    atol=1e-5,
                    msg=f"Intention mismatch for perm {perm} at index {new_k}",
                )
                torch.testing.assert_close(
                    p_value[new_k],
                    base_value[old_k],
                    rtol=1e-5,
                    atol=1e-5,
                    msg=f"Value mismatch for perm {perm} at index {new_k}",
                )

    def test_lemma1_with_active_commitments(self):
        """Verify equivariance holds when agents have active trajectory commitments."""
        commitments = (
            TrajectoryCommitment((1, 2, 3)),
            None,
            TrajectoryCommitment((4, 0)),
            None,
        )
        with torch.no_grad():
            base_policy, base_intention, base_value = self.model.evaluate_state(
                self.state, commitments=commitments
            )

        for perm in itertools.permutations(range(4)):
            permuted_state = permute_state(self.state, perm)
            permuted_commitments = permute_commitments(commitments, perm)

            with torch.no_grad():
                p_policy, p_intention, p_value = self.model.evaluate_state(
                    permuted_state, commitments=permuted_commitments
                )

            for new_k in range(4):
                old_k = perm[new_k]
                torch.testing.assert_close(
                    p_policy[new_k],
                    base_policy[old_k],
                    rtol=1e-5,
                    atol=1e-5,
                )

    def test_neural_puct_search_pathwise_equivariance(self):
        """Verify Theorem 1: PUCT search with NeuralEvaluator is exactly pathwise equivariant."""
        evaluator = NeuralEvaluator(self.model, device="cpu")
        searcher = DecentralizedPUCT(
            evaluator=evaluator,
            simulations=16,
            max_depth=4,
            c_puct=1.4,
            gamma=0.95,
            temperature=0.1,
            transition=pogema_block_both_step,
        )

        base_res = searcher.search(self.state, focal_agent=0)

        for perm in itertools.permutations(range(4)):
            permuted_state = permute_state(self.state, perm)
            new_focal = perm.index(0)

            perm_res = searcher.search(permuted_state, focal_agent=new_focal)

            self.assertEqual(base_res.visits, perm_res.visits)
            for a in range(5):
                self.assertAlmostEqual(base_res.q_values[a], perm_res.q_values[a], places=5)
                self.assertAlmostEqual(base_res.policy[a], perm_res.policy[a], places=5)

    def test_backprop_and_gradient_flow(self):
        """Verify that gradients flow properly through all layers without NaNs."""
        self.model.train()
        policy_logits, intention_logits, values = self.model.evaluate_state(self.state)

        loss = policy_logits.sum() + intention_logits.sum() + values.sum()
        loss.backward()

        for name, param in self.model.named_parameters():
            self.assertIsNotNone(param.grad, f"Missing gradient for {name}")
            self.assertFalse(torch.isnan(param.grad).any(), f"NaN gradient in {name}")


if __name__ == "__main__":
    unittest.main()
