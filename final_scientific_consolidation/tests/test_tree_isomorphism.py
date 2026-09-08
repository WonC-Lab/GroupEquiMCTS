import itertools

import pytest

from esp_dts import DecentralizedPUCT, DistanceEvaluator, GridState, PsiSigma, permute_state
from esp_dts.pogema_adapter import pogema_block_both_step


def make_state():
    return GridState(
        height=6,
        width=6,
        obstacles=frozenset({(2, 2), (3, 3)}),
        positions=((1, 1), (1, 4), (4, 1)),
        goals=((4, 4), (4, 1), (1, 4)),
        coordination_tokens=(0.13, 0.37, 0.61),
    )


def make_search():
    return DecentralizedPUCT(
        DistanceEvaluator(transition=pogema_block_both_step),
        simulations=12,
        max_depth=4,
        c_puct=1.4,
        gamma=0.95,
        temperature=0.5,
        transition=pogema_block_both_step,
    )


@pytest.mark.parametrize("permutation", list(itertools.permutations(range(3))))
def test_explicit_psi_sigma_preserves_tree_pv_and_commitment(permutation):
    original = make_state()
    left, right = make_search(), make_search()
    left_stats = left.search(original, focal_agent=0)
    right_stats = right.search(permute_state(original, permutation), focal_agent=permutation.index(0))
    psi = PsiSigma.verify(left.last_root, right.last_root, permutation)
    assert psi.nodes
    assert left_stats.visits == right_stats.visits
    assert left_stats.q_values == pytest.approx(right_stats.q_values, abs=1e-14)
    assert left_stats.policy == pytest.approx(right_stats.policy, abs=1e-14)
    assert left_stats.principal_variation == right_stats.principal_variation
    k = 2
    assert left_stats.principal_variation[:k] == right_stats.principal_variation[:k]
