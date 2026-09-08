"""Finite implementation checks relevant to distributional equivariance."""

from collections import Counter

from esp_dts.arbitration import arbitrate_proposals
from esp_dts.environment import GridState, LEFT, RIGHT, WAIT
from esp_dts.pilot import _tokens
from esp_dts.symmetry import permute_actions, permute_state


def _symmetric_state(tokens):
    return GridState(
        height=3,
        width=3,
        obstacles=frozenset(),
        positions=((1, 0), (1, 2)),
        goals=((1, 2), (1, 0)),
        coordination_tokens=tokens,
    )


def test_exchangeable_token_samples_have_paired_permutation_outputs():
    permutation = (1, 0)
    counts = Counter()
    for seed in range(128):
        state = _symmetric_state(_tokens(seed, 2))
        actions = (RIGHT, LEFT)
        output = arbitrate_proposals(state, actions)
        transformed = arbitrate_proposals(
            permute_state(state, permutation), permute_actions(actions, permutation)
        )
        assert transformed == permute_actions(output, permutation)
        counts[output.index(WAIT)] += 1
    # This is a deterministic smoke check of a balanced IID sample, not a proof.
    assert 40 <= counts[0] <= 88
    assert 40 <= counts[1] <= 88

