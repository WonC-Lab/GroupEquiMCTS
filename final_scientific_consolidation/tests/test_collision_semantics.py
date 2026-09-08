"""POGEMA block_both semantics and the known post-goal model gap."""

import pytest

from esp_dts.environment import GridState
from esp_dts.manifests import InstanceManifest, manifest_hash
from esp_dts.pogema_adapter import PogemaAdapter, pogema_block_both_step


def _manifest(name, starts, goals=((2, 3), (2, 0)), max_steps=5):
    payload = {
        "schema_version": 1,
        "family": name,
        "seed": 9801,
        "height": 3,
        "width": 4,
        "density": 0.0,
        "obs_radius": 1,
        "max_episode_steps": max_steps,
        "collision_system": "block_both",
        "obstacles": (),
        "agents_xy": starts,
        "targets_xy": goals,
    }
    return InstanceManifest(**payload, instance_id=manifest_hash(payload))


@pytest.mark.parametrize(
    "name,starts,actions",
    [
        ("vertex", ((1, 0), (1, 2)), (4, 3)),
        ("swap", ((1, 1), (1, 2)), (4, 3)),
        ("wait_occupancy", ((1, 1), (1, 2)), (0, 3)),
        ("disjoint", ((1, 0), (1, 3)), (4, 3)),
        ("following", ((1, 0), (1, 1)), (4, 4)),
    ],
)
def test_one_step_internal_transition_matches_pinned_pogema(name, starts, actions):
    manifest = _manifest(name, starts)
    adapter = PogemaAdapter(manifest)
    adapter.reset()
    state = adapter.active_grid_state((0.7, 0.2)).state
    expected = pogema_block_both_step(state, actions).state.positions
    adapter.step(actions)
    pad = manifest.obs_radius
    actual = tuple(
        (row - pad, col - pad) for row, col in adapter.env.unwrapped.get_agents_xy()
    )
    assert actual == expected


@pytest.mark.xfail(
    strict=True,
    reason="Phase 3 gap: full-agent internal transition retains a POGEMA-finished goal occupant",
)
def test_multistep_internal_transition_matches_finish_goal_removal():
    manifest = _manifest(
        "goal_removal",
        starts=((1, 1), (1, 0)),
        goals=((1, 2), (1, 3)),
        max_steps=6,
    )
    adapter = PogemaAdapter(manifest)
    adapter.reset()
    internal = adapter.active_grid_state((0.7, 0.2)).state
    for actions in ((4, 0), (0, 4), (0, 4)):
        internal = pogema_block_both_step(internal, actions).state
        adapter.step(actions)
    pad = manifest.obs_radius
    actual = tuple(
        (row - pad, col - pad) for row, col in adapter.env.unwrapped.get_agents_xy()
    )
    assert internal.positions == actual

