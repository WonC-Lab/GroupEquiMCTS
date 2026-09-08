"""Deterministic manifests and agent-attached coupled random streams."""

from esp_dts.manifests import generate_random_manifest
from esp_dts.pilot import _tokens
from esp_dts.search import CoupledRandomness


def test_manifest_and_tokens_repeat_exactly_for_a_seed():
    kwargs = dict(
        seed=701,
        height=9,
        width=9,
        density=0.15,
        num_agents=4,
        obs_radius=3,
        max_episode_steps=32,
    )
    assert generate_random_manifest(**kwargs) == generate_random_manifest(**kwargs)
    assert _tokens(701, 4) == _tokens(701, 4)
    assert len(set(_tokens(701, 4))) == 4


def test_coupled_stream_moves_with_token_not_row():
    tokens = _tokens(702, 4)
    permutation = (2, 0, 3, 1)  # new-row to old-row lookup
    permuted = tuple(tokens[old] for old in permutation)
    for new_row, old_row in enumerate(permutation):
        for simulation in (0, 3, 11):
            for depth in (0, 2, 5):
                assert CoupledRandomness.uniform(
                    permuted[new_row], simulation, depth, 4
                ) == CoupledRandomness.uniform(tokens[old_row], simulation, depth, 4)

