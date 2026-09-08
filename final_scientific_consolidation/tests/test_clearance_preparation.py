"""Regression tests for constructive, resource-local clearance preparation."""
from dataclasses import replace

from esp_dts import (
    AgentELRP,
    ELRPProtocol,
    ELRPState,
    GridState,
    SpatialResource,
    TrajectoryCommitment,
    plan_local_clearance,
    safe_staging_cells,
)
from esp_dts.environment import DOWN, LEFT, RIGHT, UP, WAIT
from esp_dts.pogema_adapter import pogema_block_both_step


RESOURCE = SpatialResource(
    61937,
    ((4, 3), (4, 4), (4, 5)),
    (((3, 3), (4, 2), (5, 3)), ((3, 5), (4, 6), (5, 5))),
    (((2, 3), (3, 2), (4, 1), (5, 2), (6, 3)),
     ((2, 5), (3, 6), (4, 7), (5, 6), (6, 5))),
)
WALL = frozenset((row, 4) for row in range(9) if row != 4)


def grid(positions, goals=None, *, height=9, width=9, obstacles=WALL):
    goals = goals or tuple(
        (position[0], width - 2 if position[1] < width // 2 else 1)
        for position in positions
    )
    return GridState(height, width, obstacles, tuple(positions), tuple(goals), (0.1,) * len(positions))


def protocol(resource=RESOURCE, lease=8):
    return ELRPProtocol((resource,), seed=42, communication_radius=9, lease_steps=lease)


def commitments(n):
    return tuple(TrajectoryCommitment(()) for _ in range(n))


def forced_opposite_states(extra=0):
    return (
        AgentELRP(ELRPState.REQUEST, RESOURCE.resource_id, 1, 0.9, request_epoch=1),
        AgentELRP(ELRPState.REQUEST, RESOURCE.resource_id, 0, 0.1, request_epoch=1),
        *(AgentELRP() for _ in range(extra)),
    )


def transition(p, current, result):
    physical = pogema_block_both_step(current, result.actions)
    states, comms, post = p.advance_after_transition(
        current, physical.state, result.states, result.commitments, result.actions
    )
    return physical.state, states, comms, post


def test_safe_staging_target_construction_is_minimal_and_physical():
    current = grid(((4, 6), (4, 2), (3, 2)))
    safe, local = safe_staging_cells(
        current, RESOURCE, 1, exclusive_interiors=frozenset(RESOURCE.cells)
    )
    assert safe
    assert set(safe).isdisjoint(RESOURCE.clearance_envelope(1))
    assert set(safe) <= set(local)
    plan = plan_local_clearance(
        current, RESOURCE, 1, (4, 6), exclusive_interiors=frozenset(RESOURCE.cells)
    )
    assert plan.feasible
    assert plan.minimum_cell_moves == 3
    assert plan.minimum_joint_steps == 2
    assert len(plan.targets_by_position) == 2


def test_tentative_winner_freezes_and_new_requester_cannot_replace_it():
    p = protocol()
    current = grid(((4, 6), (4, 2), (3, 5)))
    first = p.resolve(
        current, (LEFT, RIGHT, WAIT), forced_opposite_states(extra=1), commitments(3), timestep=0
    )
    owner = next(i for i, state in enumerate(first.states) if state.state == ELRPState.PREPARE)
    owner_position = current.positions[owner]
    current, states, comms, _ = transition(p, current, first)
    altered = tuple(
        replace(state, token=0.0, wait_age=0) if i == owner
        else replace(state, token=0.99, wait_age=99) if state.state == ELRPState.REQUEST
        else state
        for i, state in enumerate(states)
    )
    # Agent at (3,5) newly proposes DOWN into C during the frozen round.
    second = p.resolve(current, (WAIT, WAIT, DOWN), altered, comms, timestep=1)
    frozen = next(i for i, state in enumerate(second.states) if state.state == ELRPState.PREPARE)
    assert current.positions[frozen] == owner_position
    assert second.actions[2] == WAIT
    assert any(e["event"] == "REQUEST_WAIT_PREPARATION" for e in second.events)


def test_single_blocker_yields_before_hold():
    p = protocol()
    current = grid(((4, 6), (4, 2)))
    first = p.resolve(current, (LEFT, RIGHT), forced_opposite_states(), commitments(2), timestep=0)
    assert any(s.state == ELRPState.PREPARE for s in first.states)
    assert not any(s.state == ELRPState.HOLD for s in first.states)
    assert sum(e["event"] == "YIELD_ACTION" for e in first.events) == 1


def test_two_blockers_prepare_then_holder_reaches_verified_release():
    p = protocol()
    current = grid(((4, 6), (4, 2), (3, 2)))
    states = forced_opposite_states(extra=1)
    comms = commitments(3)
    first = p.resolve(current, (LEFT, RIGHT, WAIT), states, comms, timestep=0)
    assert sum(e["event"] == "YIELD_ACTION" for e in first.events) == 2
    owner_position = current.positions[next(i for i, s in enumerate(first.states) if s.state == ELRPState.PREPARE)]
    current, states, comms, _ = transition(p, current, first)

    second = p.resolve(current, (WAIT,) * 3, states, comms, timestep=1)
    assert current.positions[next(i for i, s in enumerate(second.states) if s.state == ELRPState.PREPARE)] == owner_position
    current, states, comms, _ = transition(p, current, second)

    grant = p.resolve(current, (WAIT,) * 3, states, comms, timestep=2)
    owner = next(i for i, s in enumerate(grant.states) if s.state == ELRPState.HOLD)
    assert any(e["event"] == "PREPARATION_SUCCEEDED" for e in grant.events)
    current, states, comms, _ = transition(p, current, grant)

    release_seen = False
    for timestep in range(3, 8):
        proposals = [WAIT] * 3
        proposals[owner] = LEFT
        resolved = p.resolve(current, proposals, states, comms, timestep=timestep)
        current, states, comms, post = transition(p, current, resolved)
        if any(e["event"] == "RELEASE" for e in post):
            release_seen = True
            break
    assert release_seen
    assert states[owner].state == ELRPState.RELEASE


def test_insufficient_staging_capacity_is_exactly_infeasible():
    narrow = SpatialResource(
        88, ((0, 2),), (((0, 1),), ((0, 3),)), (((0, 0),), ((0, 4),))
    )
    current = grid(((0, 3), (0, 1)), ((0, 4), (0, 4)), height=1, width=5, obstacles=frozenset())
    plan = plan_local_clearance(current, narrow, 1, (0, 3), exclusive_interiors=frozenset(narrow.cells))
    assert not plan.feasible
    assert plan.reason == "INSUFFICIENT_SAFE_STAGING_CAPACITY"


def test_goal_blocker_causes_preparation_abort_not_timeout():
    p = protocol()
    current = grid(((4, 6), (4, 2)), ((4, 1), (4, 2)))
    result = p.resolve(current, (LEFT, WAIT), forced_opposite_states(), commitments(2), timestep=0)
    failure = next(e for e in result.events if e["event"] == "PREPARATION_FAILED")
    assert failure["reason"] == "STAY_AT_GOAL_BLOCKER"
    assert not any(s.state in (ELRPState.PREPARE, ELRPState.HOLD, ELRPState.TIMEOUT_HALT) for s in result.states)


def test_preparation_horizon_abort_never_creates_timeout_halt():
    p = protocol()
    current = grid(((4, 6), (4, 2)))
    states = (
        AgentELRP(ELRPState.PREPARE, RESOURCE.resource_id, 1, 0.9, timer=1, prepare_limit=1),
        AgentELRP(),
    )
    result = p.resolve(current, (WAIT, WAIT), states, commitments(2), timestep=5)
    assert next(e for e in result.events if e["event"] == "PREPARATION_FAILED")["reason"] == "PREPARATION_HORIZON_EXCEEDED"
    assert not any(s.state == ELRPState.TIMEOUT_HALT for s in result.states)


def test_permutation_relabelling_preserves_winner_and_staging_targets():
    p = protocol()
    current = grid(((4, 6), (4, 2), (3, 2)))
    states = forced_opposite_states(extra=1)
    original = p.resolve(current, (LEFT, RIGHT, WAIT), states, commitments(3), timestep=0)
    original_winner = next(e["candidate_position"] for e in original.events if e["event"] == "TENTATIVE_WINNER")
    original_targets = {
        tuple(e["position"]): tuple(e["target"])
        for e in original.events if e["event"] == "YIELD_ACTION"
    }

    permuted = grid(tuple(reversed(current.positions)), tuple(reversed(current.goals)))
    relabelled = p.resolve(
        permuted,
        tuple(reversed((LEFT, RIGHT, WAIT))),
        tuple(reversed(states)),
        commitments(3),
        timestep=0,
    )
    relabelled_winner = next(e["candidate_position"] for e in relabelled.events if e["event"] == "TENTATIVE_WINNER")
    relabelled_targets = {
        tuple(e["position"]): tuple(e["target"])
        for e in relabelled.events if e["event"] == "YIELD_ACTION"
    }
    assert relabelled_winner == original_winner
    assert relabelled_targets == original_targets
