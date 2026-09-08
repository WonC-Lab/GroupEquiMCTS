"""Unit test for permutation stress testing pipeline."""

from esp_dts.manifests import generate_random_manifest
from esp_dts.permutation_stress_test import run_permutation_stress_test


def test_permutation_stress_test_comparison():
    manifest = generate_random_manifest(
        seed=101,
        height=6,
        width=6,
        density=0.1,
        num_agents=3,
        obs_radius=3,
        max_episode_steps=10,
    )
    
    eq_res, noneq_res = run_permutation_stress_test(
        manifest,
        num_permutations=6,  # 3! = 6 all permutations
        simulations=8,
        max_depth=2,
        device="cpu",
    )
    
    # Equivariant model must have zero policy error and 100% action consistency
    assert eq_res.max_policy_error < 1e-5
    assert eq_res.max_visit_count_error < 1e-5
    assert eq_res.action_consistency_rate == 1.0
    
    # Non-equivariant model with ID embeddings must show measurable internal Q-value divergence under relabelling
    assert noneq_res.max_q_value_error > 1e-3
