"""Tests for temporally extended commitments, centralized oracle planner, and PUCT equivariance."""

from __future__ import annotations

import itertools
import pytest

from esp_dts.arbitration import arbitrate_proposals
from esp_dts.centralized_planner import BoundedJointAStarOracle, replay_plan_in_pogema
from esp_dts.commitments import (
    TrajectoryCommitment,
    advance_commitments,
    create_commitments,
    empty_commitments,
    permute_commitments,
)
from esp_dts.diagnostic_evaluators import (
    HeuristicCommitmentEvaluator,
    MultiStepOracleCommitmentEvaluator,
    shortest_path_distance,
)
from esp_dts.environment import ACTION_VECTORS, GridState, StepResult, step
from esp_dts.manifests import generate_bottleneck_manifest, generate_random_manifest
from esp_dts.pogema_adapter import PogemaAdapter, pogema_block_both_step
from esp_dts.search import DecentralizedPUCT
from esp_dts.symmetry import permute_actions, permute_state, permute_values


def test_commitment_permutation_transformation():
    """Commitments must permute equivariantly: upsilon'_{sigma(i)} = upsilon_i."""
    commitments = (
        TrajectoryCommitment(actions=(1, 2, 3), mode="transit"),
        TrajectoryCommitment(actions=(4, 0), mode="yield"),
        TrajectoryCommitment(actions=(2, 2, 2, 2), mode="transit"),
    )
    for perm in itertools.permutations(range(3)):
        permuted = permute_commitments(commitments, perm)
        for new_idx, old_idx in enumerate(perm):
            assert permuted[new_idx] == commitments[old_idx]


def test_commitment_advance_and_option_termination():
    """Commitments must advance primitive action and terminate on goal or blockage."""
    c1 = TrajectoryCommitment(actions=(1, 2, 3))
    c2 = TrajectoryCommitment(actions=(4,))
    c3 = TrajectoryCommitment(actions=())

    # Advance normal
    c1_next = c1.advance(at_goal=False, blocked=False)
    assert c1_next.actions == (2, 3)
    assert c1_next.mode == "transit"

    # Advance to empty
    c2_next = c2.advance(at_goal=False, blocked=False)
    assert c2_next.actions == ()
    assert c2_next.mode == "done"

    # Termination on goal
    c1_goal = c1.advance(at_goal=True, blocked=False)
    assert c1_goal.actions == ()
    assert c1_goal.mode == "done"

    # Termination on blocked move
    c1_blocked = c1.advance(at_goal=False, blocked=True)
    assert c1_blocked.actions == ()
    assert c1_blocked.mode == "interrupted"

    # Batch advance
    commitments = (c1, c2, c3)
    advanced = advance_commitments(commitments, at_goal=(False, True, False), blocked=(True, False, False))
    assert advanced[0].mode == "interrupted"
    assert advanced[1].mode == "done"
    assert advanced[2].mode == "done"


def test_centralized_planner_permutation_compatibility():
    """Permuting agents in the input state must permute the returned joint plan."""
    manifest = generate_bottleneck_manifest(
        seed=201, height=9, width=13, num_agents=4, obs_radius=3, max_episode_steps=64
    )
    state = GridState(
        height=manifest.height,
        width=manifest.width,
        obstacles=frozenset(manifest.obstacles),
        positions=manifest.agents_xy,
        goals=manifest.targets_xy,
        coordination_tokens=(0.91, 0.45, 0.73, 0.12),
    )

    oracle = BoundedJointAStarOracle(transition=pogema_block_both_step, max_expansions=2000)
    base_plan = oracle.plan(state)
    assert base_plan.success

    # Test under all permutations
    for perm in itertools.permutations(range(4)):
        p_state = permute_state(state, perm)
        p_plan = oracle.plan(p_state)
        assert p_plan.success
        assert len(p_plan.joint_actions) == len(base_plan.joint_actions)

        for t in range(len(base_plan.joint_actions)):
            base_joint_action = base_plan.joint_actions[t]
            permuted_joint_action = p_plan.joint_actions[t]
            expected_permuted = permute_actions(base_joint_action, perm)
            assert permuted_joint_action == expected_permuted


def test_simulator_vs_pogema_replay_agreement():
    """Joint plans found by the centralized oracle must replay identically in POGEMA."""
    for seed in (201, 202):
        manifest = generate_bottleneck_manifest(
            seed=seed, height=9, width=13, num_agents=4, obs_radius=3, max_episode_steps=64
        )
        state = GridState(
            height=manifest.height,
            width=manifest.width,
            obstacles=frozenset(manifest.obstacles),
            positions=manifest.agents_xy,
            goals=manifest.targets_xy,
            coordination_tokens=(0.88, 0.22, 0.65, 0.41),
        )
        oracle = BoundedJointAStarOracle(transition=pogema_block_both_step)
        plan = oracle.plan(state)
        assert plan.success

        success, msg, replayed_positions = replay_plan_in_pogema(manifest, plan.joint_actions)
        assert success
        assert msg == "all_agents_reached_goal"


def test_puct_search_equivariance_with_commitments():
    """Decentralized PUCT with commitments must have equivariant root statistics under coupled randomness."""
    manifest = generate_bottleneck_manifest(
        seed=201, height=9, width=13, num_agents=4, obs_radius=3, max_episode_steps=64
    )
    state = GridState(
        height=manifest.height,
        width=manifest.width,
        obstacles=frozenset(manifest.obstacles),
        positions=manifest.agents_xy,
        goals=manifest.targets_xy,
        coordination_tokens=(0.85, 0.15, 0.72, 0.44),
    )

    oracle = BoundedJointAStarOracle(transition=pogema_block_both_step)
    plan = oracle.plan(state, horizon=6)
    commitments = plan.agent_commitments

    evaluator = MultiStepOracleCommitmentEvaluator(pogema_block_both_step, commitments)
    search = DecentralizedPUCT(
        evaluator=evaluator,
        simulations=10,
        max_depth=5,
        c_puct=1.4,
        gamma=0.95,
        temperature=0.5,
        transition=pogema_block_both_step,
    )

    base_stats = [search.search(state, agent, initial_commitments=commitments) for agent in range(4)]

    # Permute state and commitments
    perm = (2, 0, 3, 1)
    p_state = permute_state(state, perm)
    p_commitments = permute_commitments(commitments, perm)
    p_evaluator = MultiStepOracleCommitmentEvaluator(pogema_block_both_step, p_commitments)
    p_search = DecentralizedPUCT(
        evaluator=p_evaluator,
        simulations=10,
        max_depth=5,
        c_puct=1.4,
        gamma=0.95,
        temperature=0.5,
        transition=pogema_block_both_step,
    )

    for new_agent, old_agent in enumerate(perm):
        p_stats = p_search.search(p_state, new_agent, initial_commitments=p_commitments)
        assert p_stats.visits == base_stats[old_agent].visits
        for q_p, q_b in zip(p_stats.q_values, base_stats[old_agent].q_values):
            assert abs(q_p - q_b) < 1e-9
        for pi_p, pi_b in zip(p_stats.policy, base_stats[old_agent].policy):
            assert abs(pi_p - pi_b) < 1e-9


def test_exchangeable_right_of_way_arbitration():
    """Proposal arbitration must strictly follow coordination tokens and conflict graph."""
    state = GridState(
        height=5,
        width=5,
        obstacles=frozenset(),
        positions=((1, 1), (1, 3)),
        goals=((1, 3), (1, 1)),
        coordination_tokens=(0.8, 0.3),  # Agent 0 has higher token
    )
    # Both try to move into (1, 2)
    actions = (4, 3)  # RIGHT (action 4), LEFT (action 3)
    arbitrated = arbitrate_proposals(state, actions)
    assert arbitrated == (4, 0)  # Agent 0 moves, Agent 1 waits

    # Invert tokens
    state_inv = GridState(
        height=5,
        width=5,
        obstacles=frozenset(),
        positions=((1, 1), (1, 3)),
        goals=((1, 3), (1, 1)),
        coordination_tokens=(0.3, 0.8),  # Agent 1 has higher token
    )
    arbitrated_inv = arbitrate_proposals(state_inv, actions)
    assert arbitrated_inv == (0, 3)  # Agent 1 moves, Agent 0 waits


def test_no_raw_agent_index_in_tie_handling():
    """Reordering agent rows with identical tokens must yield the identical permuted decision."""
    state = GridState(
        height=5,
        width=5,
        obstacles=frozenset(),
        positions=((1, 1), (1, 3), (3, 3)),
        goals=((1, 3), (1, 1), (3, 1)),
        coordination_tokens=(0.75, 0.25, 0.50),
    )
    actions = (4, 3, 3)
    base_arbitrated = arbitrate_proposals(state, actions)

    for perm in itertools.permutations(range(3)):
        p_state = permute_state(state, perm)
        p_actions = permute_actions(actions, perm)
        p_arbitrated = arbitrate_proposals(p_state, p_actions)
        expected = permute_actions(base_arbitrated, perm)
        assert p_arbitrated == expected


def test_deterministic_reproduction_from_manifest():
    """Evaluating the same manifest twice must produce identical results."""
    from esp_dts.multistep_oracle_gate import evaluate_multistep_gate_episode

    manifest = generate_bottleneck_manifest(
        seed=201, height=9, width=13, num_agents=4, obs_radius=3, max_episode_steps=64
    )
    config = {
        "simulations": 6,
        "max_depth": 4,
        "c_puct": 1.4,
        "gamma": 0.95,
        "temperature": 0.1,
        "oracle_max_expansions": 1000,
    }

    rec1 = evaluate_multistep_gate_episode(manifest, "centralized_multistep_oracle", config)
    rec2 = evaluate_multistep_gate_episode(manifest, "centralized_multistep_oracle", config)

    assert rec1.success == rec2.success
    assert rec1.steps == rec2.steps
    assert rec1.reached_agents == rec2.reached_agents
    assert rec1.planner_expansions == rec2.planner_expansions


def test_agent_goal_reach_and_deactivation():
    """When agents reach their goals, they must be properly handled without index corruption."""
    manifest = generate_bottleneck_manifest(
        seed=202, height=9, width=13, num_agents=4, obs_radius=3, max_episode_steps=64
    )
    oracle = BoundedJointAStarOracle(transition=pogema_block_both_step)
    plan = oracle.plan(GridState(
        height=manifest.height,
        width=manifest.width,
        obstacles=frozenset(manifest.obstacles),
        positions=manifest.agents_xy,
        goals=manifest.targets_xy,
        coordination_tokens=(0.1, 0.2, 0.3, 0.4),
    ))
    assert plan.success

    adapter = PogemaAdapter(manifest)
    adapter.reset()
    tokens = (0.1, 0.2, 0.3, 0.4)

    for joint_action in plan.joint_actions:
        active = adapter.active_grid_state(tokens)
        if not active.original_indices:
            break
        adapter.step(joint_action)

    final_active = adapter.active_grid_state(tokens)
    assert len(final_active.original_indices) == 0
