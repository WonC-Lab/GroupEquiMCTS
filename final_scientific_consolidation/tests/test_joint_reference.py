"""Proof-obligation tests for the exact small-instance makespan reference."""

from esp_dts.centralized_planner import BoundedJointAStarOracle, replay_plan_in_pogema
from esp_dts.diagnostic_evaluators import shortest_path_distance
from esp_dts.environment import GridState
from esp_dts.exact_reference import ExactMakespanJointAStar
from esp_dts.manifests import generate_random_manifest
from esp_dts.pilot import _tokens


def _state(manifest):
    return GridState(
        height=manifest.height,
        width=manifest.width,
        obstacles=frozenset(manifest.obstacles),
        positions=manifest.agents_xy,
        goals=manifest.targets_xy,
        coordination_tokens=_tokens(manifest.seed, manifest.num_agents),
    )


def test_random_101_has_a_replayed_optimal_makespan_nine_certificate():
    manifest = generate_random_manifest(
        seed=101,
        height=8,
        width=8,
        num_agents=4,
        density=0.1,
        obs_radius=3,
        max_episode_steps=48,
    )
    state = _state(manifest)
    lower_bound = max(
        shortest_path_distance(state, position, goal)
        for position, goal in zip(state.positions, state.goals)
    )
    exact = ExactMakespanJointAStar(max_expansions=100_000).plan(
        state, goal_semantics="finish"
    )
    assert lower_bound == 9
    assert exact.success and exact.optimal and exact.steps == 9
    assert replay_plan_in_pogema(manifest, exact.joint_actions)[0]

    legacy = BoundedJointAStarOracle(max_expansions=500).plan(state, horizon=48)
    assert legacy.success and legacy.steps == 14
    assert replay_plan_in_pogema(manifest, legacy.joint_actions)[0]


def test_expansion_cap_is_unresolved_not_optimal():
    manifest = generate_random_manifest(
        seed=102,
        height=8,
        width=8,
        num_agents=4,
        density=0.15,
        obs_radius=3,
        max_episode_steps=48,
    )
    result = ExactMakespanJointAStar(max_expansions=1).plan(
        _state(manifest), goal_semantics="finish"
    )
    assert not result.success
    assert not result.optimal
    assert result.termination_reason == "expansion_limit"

