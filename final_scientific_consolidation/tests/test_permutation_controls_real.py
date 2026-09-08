from esp_dts import DecentralizedPUCT, DistanceEvaluator, GridState, permute_state
from esp_dts.pogema_adapter import pogema_block_both_step


def _state():
    return GridState(
        5, 5, frozenset(),
        ((1, 1), (1, 3), (3, 2)),
        ((3, 3), (3, 1), (1, 2)),
        (0.11, 0.53, 0.89),
    )


def _search(variant):
    return DecentralizedPUCT(
        DistanceEvaluator(transition=pogema_block_both_step),
        simulations=16, max_depth=3, c_puct=1.4, gamma=0.95,
        temperature=0.5, transition=pogema_block_both_step,
        control_variant=variant, id_perturbation_lambda=0.1,
    )


def test_equivariant_control_matches_under_relabelling():
    original = _state()
    permutation = (2, 0, 1)
    expected = _search("equivariant").search(original, 0)
    actual = _search("equivariant").search(permute_state(original, permutation), permutation.index(0))
    assert actual.visits == expected.visits
    assert actual.principal_variation == expected.principal_variation


def test_each_control_is_executable_with_identical_search_interface():
    for variant in ("fixed_id_tiebreak", "row_order", "id_perturbed"):
        result = _search(variant).search(_state(), 0)
        assert sum(result.visits) == 15
        assert len(result.q_values) == 5
        assert result.principal_variation
