"""Pathwise search checks across cardinalities, maps, budgets, and permutations."""

import itertools

import pytest

from esp_dts import DecentralizedPUCT, DistanceEvaluator, GridState, permute_state
from esp_dts.pogema_adapter import pogema_block_both_step


def _state(num_agents):
    positions = ((1, 1), (1, 4), (4, 1), (4, 4))[:num_agents]
    goals = tuple(reversed(positions))
    tokens = (0.13, 0.37, 0.61, 0.89)[:num_agents]
    return GridState(
        height=6,
        width=6,
        obstacles=frozenset({(2, 2), (3, 3)}),
        positions=positions,
        goals=goals,
        coordination_tokens=tokens,
    )


@pytest.mark.parametrize("num_agents", [2, 3])
@pytest.mark.parametrize("budget,depth", [(4, 2), (11, 4)])
def test_puct_statistics_commute_over_a_small_configuration_matrix(
    num_agents, budget, depth
):
    state = _state(num_agents)
    search = DecentralizedPUCT(
        evaluator=DistanceEvaluator(transition=pogema_block_both_step),
        simulations=budget,
        max_depth=depth,
        c_puct=1.4,
        gamma=0.95,
        temperature=0.5,
        transition=pogema_block_both_step,
    )
    focal = 0
    expected = search.search(state, focal)
    for permutation in itertools.permutations(range(num_agents)):
        actual = search.search(
            permute_state(state, permutation), permutation.index(focal)
        )
        assert actual.visits == expected.visits
        assert actual.q_values == pytest.approx(expected.q_values, abs=1e-14)
        assert actual.policy == pytest.approx(expected.policy, abs=1e-14)

