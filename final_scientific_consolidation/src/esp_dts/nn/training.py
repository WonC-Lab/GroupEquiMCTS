"""Search-Policy Distillation and Value Regression Training for ESP-DTS.

Implements the loss formulation from Section 4 and Section 7 of method_specification.md:
L = D_KL(pi_target || pi_theta) + c_v * (V_target - V_theta)^2 + lambda_KL * D_KL(H || pi_theta) - c_ent * H(pi_theta).
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from dataclasses import dataclass
from typing import Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from ..environment import GridState
from ..commitments import TrajectoryCommitment
from ..heuristic import SafePrior, build_safe_prior
from .models import EquivariantPolicyValueNet


@dataclass
class TrainingSample:
    """A single training observation with targets."""
    state: GridState
    target_policy: tuple[tuple[float, ...], ...]  # [num_agents, 5]
    target_values: tuple[float, ...]               # [num_agents]
    commitments: tuple[TrajectoryCommitment | None, ...] | None = None
    safe_priors: tuple[SafePrior, ...] | None = None


class DistillationLoss(nn.Module):
    """Multi-objective distillation loss for ESP-DTS."""

    def __init__(
        self,
        c_value: float = 0.5,
        lambda_safe_kl: float = 0.1,
        c_entropy: float = 0.01,
    ):
        super().__init__()
        self.c_value = c_value
        self.lambda_safe_kl = lambda_safe_kl
        self.c_entropy = c_entropy

    def forward(
        self,
        policy_logits: torch.Tensor,     # [N, 5]
        value_preds: torch.Tensor,       # [N, 1]
        target_policy: torch.Tensor,     # [N, 5]
        target_values: torch.Tensor,     # [N, 1]
        safe_priors: torch.Tensor | None = None, # [N, 5]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        log_probs = F.log_softmax(policy_logits, dim=-1)
        probs = torch.softmax(policy_logits, dim=-1)

        # Policy cross-entropy / KL to search target
        policy_loss = -torch.sum(target_policy * log_probs, dim=-1).mean()

        # Value MSE loss
        value_loss = F.mse_loss(value_preds, target_values)

        # Safe-prior KL regularization: D_KL(H || pi_theta) = sum H * (log H - log pi_theta)
        safe_kl_loss = torch.tensor(0.0, device=policy_logits.device)
        if safe_priors is not None:
            # Mask out non-zero support
            mask = safe_priors > 1e-6
            h_safe = safe_priors
            log_h = torch.where(mask, torch.log(h_safe + 1e-9), torch.zeros_like(h_safe))
            kl_terms = torch.where(mask, h_safe * (log_h - log_probs), torch.zeros_like(h_safe))
            safe_kl_loss = torch.sum(kl_terms, dim=-1).mean()

        # Policy entropy regularization
        entropy = -torch.sum(probs * log_probs, dim=-1).mean()

        total_loss = (
            policy_loss
            + self.c_value * value_loss
            + self.lambda_safe_kl * safe_kl_loss
            - self.c_entropy * entropy
        )

        metrics = {
            "loss_total": float(total_loss.item()),
            "loss_policy": float(policy_loss.item()),
            "loss_value": float(value_loss.item()),
            "loss_safe_kl": float(safe_kl_loss.item()),
            "entropy": float(entropy.item()),
        }
        return total_loss, metrics


class DistillationTrainer:
    """Trainer for EquivariantPolicyValueNet using search data."""

    def __init__(
        self,
        model: EquivariantPolicyValueNet,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        loss_fn: DistillationLoss | None = None,
        device: torch.device | str = "cpu",
    ):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        self.loss_fn = loss_fn or DistillationLoss()

    def train_step(self, sample: TrainingSample) -> dict[str, float]:
        """Perform one training optimization step on a single sample state."""
        self.model.train()
        self.optimizer.zero_grad()

        policy_logits, _, value_preds = self.model.evaluate_state(
            sample.state, sample.commitments
        )

        n = sample.state.num_agents
        target_policy_t = torch.tensor(sample.target_policy, dtype=torch.float32, device=self.device)
        target_values_t = torch.tensor(sample.target_values, dtype=torch.float32, device=self.device).view(n, 1)

        safe_priors_t = None
        if sample.safe_priors is not None:
            safe_probs = [sp.probabilities for sp in sample.safe_priors]
            safe_priors_t = torch.tensor(safe_probs, dtype=torch.float32, device=self.device)

        loss, metrics = self.loss_fn(
            policy_logits=policy_logits,
            value_preds=value_preds,
            target_policy=target_policy_t,
            target_values=target_values_t,
            safe_priors=safe_priors_t,
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        return metrics
