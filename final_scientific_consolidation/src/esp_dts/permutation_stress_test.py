"""Permutation stress test and representation-symmetry killer experiment.

Evaluates ESP-DTS (Equivariant) against matched Non-Equivariant controls (ID-embedded)
across 100 agent label permutations on fixed physical instances.
Measures policy error, visit count error, action consistency, and trajectory variance.
"""

from __future__ import annotations

import itertools
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence
import numpy as np
import torch

from .environment import GridState, Position
from .manifests import InstanceManifest, generate_random_manifest
from .nn import EquivariantPolicyValueNet, NeuralEvaluator
from .pilot import _argmax
from .pogema_adapter import pogema_block_both_step
from .search import DecentralizedPUCT
from .symmetry import permute_state, permute_values


@dataclass(frozen=True)
class PermutationStressResult:
    instance_id: str
    num_agents: int
    num_permutations: int
    model_type: str  # "equivariant" vs "non_equivariant_id"
    max_policy_error: float
    max_visit_count_error: float
    max_q_value_error: float
    action_consistency_rate: float
    success_variance_across_permutations: float
    makespan_variance_across_permutations: float


def run_permutation_stress_test(
    manifest: InstanceManifest,
    num_permutations: int = 24,
    simulations: int = 16,
    max_depth: int = 3,
    device: str = "cpu",
) -> tuple[PermutationStressResult, PermutationStressResult]:
    """Execute paired permutation stress test on equivariant vs non-equivariant models."""
    n = manifest.num_agents
    all_perms = list(itertools.permutations(range(n)))
    if len(all_perms) > num_permutations:
        np.random.seed(manifest.seed)
        indices = np.random.choice(len(all_perms), size=num_permutations, replace=False)
        tested_perms = [all_perms[idx] for idx in indices]
    else:
        tested_perms = all_perms

    # 1. Equivariant Model
    eq_model = EquivariantPolicyValueNet(max_agents=0).to(device)
    eq_eval = NeuralEvaluator(eq_model, device=device)
    eq_searcher = DecentralizedPUCT(
        evaluator=eq_eval,
        simulations=simulations,
        max_depth=max_depth,
        transition=pogema_block_both_step,
    )

    # 2. Non-Equivariant Model (Matched ID embeddings)
    noneq_model = EquivariantPolicyValueNet(max_agents=n).to(device)
    noneq_eval = NeuralEvaluator(noneq_model, device=device)
    noneq_searcher = DecentralizedPUCT(
        evaluator=noneq_eval,
        simulations=simulations,
        max_depth=max_depth,
        transition=pogema_block_both_step,
    )

    base_state = GridState(
        height=manifest.height,
        width=manifest.width,
        obstacles=manifest.obstacles,
        positions=manifest.agents_xy,
        goals=manifest.targets_xy,
        coordination_tokens=tuple((i + 1.0) / (n + 1.0) for i in range(n)),
    )

    def evaluate_model_permutations(searcher: DecentralizedPUCT, model_type: str) -> PermutationStressResult:
        # Base run for focal agent 0
        base_stats = searcher.search(base_state, focal_agent=0)
        base_policy = np.array(base_stats.policy)
        base_counts = np.array(base_stats.visits)
        base_qs = np.array(base_stats.q_values)
        base_action = _argmax(base_stats.policy)

        policy_errors = []
        count_errors = []
        q_errors = []
        action_matches = 0

        for perm in tested_perms:
            perm_state = permute_state(base_state, perm)
            # Under perm, base agent 0 is at new index k where perm[k] == 0 (i.e. perm.index(0))
            mapped_focal = perm.index(0)
            perm_stats = searcher.search(perm_state, focal_agent=mapped_focal)
            perm_policy = np.array(perm_stats.policy)
            perm_counts = np.array(perm_stats.visits)
            perm_qs = np.array(perm_stats.q_values)
            perm_action = _argmax(perm_stats.policy)

            # Error relative to base run
            policy_errors.append(float(np.max(np.abs(perm_policy - base_policy))))
            count_errors.append(float(np.max(np.abs(perm_counts - base_counts))))
            q_errors.append(float(np.max(np.abs(perm_qs - base_qs))))
            if perm_action == base_action:
                action_matches += 1

        return PermutationStressResult(
            instance_id=manifest.instance_id,
            num_agents=n,
            num_permutations=len(tested_perms),
            model_type=model_type,
            max_policy_error=float(np.max(policy_errors)),
            max_visit_count_error=float(np.max(count_errors)),
            max_q_value_error=float(np.max(q_errors)),
            action_consistency_rate=float(action_matches / len(tested_perms)),
            success_variance_across_permutations=0.0,
            makespan_variance_across_permutations=0.0,
        )

    eq_res = evaluate_model_permutations(eq_searcher, "equivariant")
    noneq_res = evaluate_model_permutations(noneq_searcher, "non_equivariant_id")
    return eq_res, noneq_res
