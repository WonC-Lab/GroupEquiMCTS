"""Neural evaluator adapter for Decentralized PUCT search.

Converts network outputs into the probability distributions and scalar values
required by the tree search evaluator interface.
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from typing import Sequence
import torch

from ..environment import GridState
from ..commitments import TrajectoryCommitment
from .models import EquivariantPolicyValueNet


class NeuralEvaluator:
    """Evaluator backed by an EquivariantPolicyValueNet."""

    def __init__(
        self,
        model: EquivariantPolicyValueNet,
        device: torch.device | str = "cpu",
        temperature: float = 1.0,
    ):
        self.model = model.to(device)
        self.device = device
        self.temperature = temperature
        self.model.eval()

    def evaluate(
        self,
        state: GridState,
        commitments: Sequence[TrajectoryCommitment | None] | None = None,
    ) -> tuple[tuple[tuple[float, ...], ...], tuple[float, ...]]:
        """Evaluate local state and return (action_priors, agent_values) for all agents."""
        with torch.no_grad():
            policy_logits, _, values = self.model.evaluate_state(state, commitments)
            
            priors = []
            for i in range(state.num_agents):
                logits = policy_logits[i] / max(self.temperature, 1e-4)
                probs = torch.softmax(logits, dim=-1).cpu().tolist()
                priors.append(tuple(probs))

            vals = tuple(values[:, 0].cpu().tolist())
            return tuple(priors), vals

    def intention_distributions(
        self,
        state: GridState,
        focal_agent: int,
        focal_action: int,
        commitments: Sequence[TrajectoryCommitment | None] | None = None,
    ) -> tuple[tuple[float, ...], ...]:
        """Return teammate intention distributions conditioned on focal action."""
        with torch.no_grad():
            _, intention_logits, _ = self.model.evaluate_state(state, commitments)
            
            intentions = []
            for i in range(state.num_agents):
                if i == focal_agent:
                    intentions.append(
                        tuple(1.0 if a == focal_action else 0.0 for a in range(5))
                    )
                else:
                    logits = intention_logits[i] / max(self.temperature, 1e-4)
                    probs = torch.softmax(logits, dim=-1).cpu().tolist()
                    intentions.append(tuple(probs))
                    
            return tuple(intentions)
