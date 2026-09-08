"""Tests for search distillation loss and training step."""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import unittest
import torch

from esp_dts.environment import GridState
from esp_dts.heuristic import build_safe_prior
from esp_dts.nn import EquivariantPolicyValueNet
from esp_dts.nn.training import DistillationTrainer, TrainingSample


class NeuralTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = EquivariantPolicyValueNet(
            node_input_dim=12,
            hidden_dim=32,
            num_layers=2,
            num_heads=4,
            obs_radius=3,
        )
        self.trainer = DistillationTrainer(self.model, learning_rate=1e-3)

        self.state = GridState(
            width=9,
            height=9,
            positions=((1, 1), (1, 7), (7, 1), (7, 7)),
            goals=((7, 7), (7, 1), (1, 7), (1, 1)),
            obstacles=frozenset({(4, 4), (4, 5)}),
            coordination_tokens=(0.12, 0.45, 0.78, 0.91),
        )

    def test_distillation_train_step_decreases_loss(self):
        """Verify that training steps successfully optimize the network weights."""
        target_policy = (
            (0.1, 0.6, 0.1, 0.1, 0.1),
            (0.2, 0.1, 0.5, 0.1, 0.1),
            (0.1, 0.1, 0.1, 0.6, 0.1),
            (0.1, 0.1, 0.1, 0.1, 0.6),
        )
        target_values = (1.5, -0.5, 2.0, 0.8)

        safe_priors = tuple(
            build_safe_prior(self.state, i, (0, 0, 0, 0))
            for i in range(4)
        )

        sample = TrainingSample(
            state=self.state,
            target_policy=target_policy,
            target_values=target_values,
            safe_priors=safe_priors,
        )

        initial_metrics = self.trainer.train_step(sample)
        self.assertGreater(initial_metrics["loss_total"], 0.0)

        # Run 5 training steps on the same sample
        final_metrics = initial_metrics
        for _ in range(5):
            final_metrics = self.trainer.train_step(sample)

        self.assertLess(final_metrics["loss_total"], initial_metrics["loss_total"])


if __name__ == "__main__":
    unittest.main()
