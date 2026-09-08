"""Executable ELRP unit and property tests required before real campaigns."""

import pytest

from esp_dts import (
    AgentELRP,
    ELRPProtocol,
    ELRPState,
    GridState,
    ProtocolMessage,
    SpatialResource,
    TrajectoryCommitment,
    WireState,
    extract_spatial_resources,
    serialize_message,
)


RESOURCE = SpatialResource(
    7,
    ((1, 2), (1, 3)),
    (((1, 1), (0, 2)), ((1, 4),)),
    (((0, 1), (0, 3), (1, 0), (2, 1), (2, 2)), ((0, 4), (1, 5), (2, 4))),
)


def state(positions, goals=None, height=3, width=6, obstacles=frozenset()):
    goals = goals or tuple(reversed(positions))
    return GridState(
        height, width, frozenset(obstacles), tuple(positions), tuple(goals),
        tuple(0.1 + i / 10 for i in range(len(positions))),
    )


def protocol(radius=9, lease=6, resources=(RESOURCE,), aging=True):
    return ELRPProtocol(
        resources, seed=42, communication_radius=radius, lease_steps=lease,
        commitment_horizon=2, aging_enabled=aging,
    )


def commitments(n):
    return tuple(TrajectoryCommitment(()) for _ in range(n))


def event(result, name):
    return next(e for e in result.events if e["event"] == name)


def test_payload_lengths_and_self_excluding_neighbors():
    base = dict(source=0, position=(1, 1), goal=(1, 4), wait_age=0, token=0.25,
                state=WireState.IDLE, resource_id=None, timer=0, proposal=4)
    assert len(serialize_message(ProtocolMessage(**base))) == 17
    assert len(serialize_message(ProtocolMessage(**base, commitment=(4,)))) == 18
    assert len(serialize_message(ProtocolMessage(**base, commitment=(4, 4)))) == 19
    assert protocol().neighbor_sets(((1, 1), (1, 4))) == ((1,), (0,))


def test_two_agent_opposite_traversal_is_pending_when_each_occupies_other_exit():
    grid = state(((1, 1), (1, 4)))
    result = protocol().resolve(grid, (4, 3), protocol().initial_states(2), commitments(2), timestep=0)
    assert sum(s.state == ELRPState.PREPARE for s in result.states) == 1
    assert sum(s.state == ELRPState.REQUEST for s in result.states) == 1
    assert event(result, "PREPARATION_STARTED")["blocker_positions"]
    assert not any(e["event"] == "GRANT_HOLD" for e in result.events)


def test_original_four_agent_opposite_failure_is_rejected_before_grant():
    resource = SpatialResource(
        61937,
        ((4, 3), (4, 4), (4, 5)),
        (((3, 3), (4, 2), (5, 3)), ((3, 5), (4, 6), (5, 5))),
        (((2, 3), (3, 2), (4, 1), (5, 2), (6, 3)),
         ((2, 5), (3, 6), (4, 7), (5, 6), (6, 5))),
    )
    p = protocol(resources=(resource,))
    # Exact t=3 positions/proposals from real run 2bf4332a96b542997a16.
    grid = state(((3, 2), (4, 2), (4, 6), (3, 6)), height=9, width=9)
    result = p.resolve(grid, (2, 4, 3, 3), p.initial_states(4), commitments(4), timestep=3)
    assert sum(s.state == ELRPState.HOLD for s in result.states) == 0
    assert sum(s.state == ELRPState.PREPARE for s in result.states) == 1
    blockers = event(result, "PREPARATION_STARTED")["blocker_positions"]
    assert set(blockers) & {(3, 2), (4, 2), (4, 6), (3, 6)}


def test_exit_buffer_occupied_before_grant_and_stay_at_goal_blocker():
    grid = state(((1, 1), (1, 5)), ((1, 5), (1, 5)))
    result = protocol().resolve(grid, (4, 0), protocol().initial_states(2), commitments(2), timestep=0)
    assert result.states[0].state == ELRPState.IDLE
    assert result.actions[0] == 0
    assert event(result, "PREPARATION_FAILED")["reason"] == "STAY_AT_GOAL_BLOCKER"
    assert not any(s.state == ELRPState.TIMEOUT_HALT for s in result.states)


def test_loser_waiting_on_future_holder_exit_prevents_ownership():
    grid = state(((1, 1), (1, 4)))
    result = protocol().resolve(grid, (4, 3), protocol().initial_states(2), commitments(2), timestep=0)
    assert not any(s.state == ELRPState.HOLD for s in result.states)
    assert sum(s.state == ELRPState.PREPARE for s in result.states) == 1


def test_same_direction_requesters_get_one_holder_and_safe_loser_wait():
    grid = state(((1, 1), (0, 2)), ((1, 5), (1, 5)))
    result = protocol().resolve(grid, (4, 2), protocol().initial_states(2), commitments(2), timestep=0)
    assert sum(s.state == ELRPState.HOLD for s in result.states) == 1
    loser = next(i for i, s in enumerate(result.states) if s.state == ELRPState.REQUEST)
    holder = 1 - loser
    assert result.actions[loser] == 0
    assert grid.positions[loser] not in RESOURCE.clearance_envelope(result.states[holder].entry_side)


def test_three_agent_same_side_contention_has_one_label_neutral_holder():
    resource = SpatialResource(
        17,
        ((1, 2), (1, 3)),
        (((1, 1), (0, 2), (2, 2)), ((1, 4),)),
        (((0, 1), (1, 0), (2, 1)), ((0, 4), (1, 5), (2, 4))),
    )
    p = protocol(resources=(resource,))
    grid = state(((1, 1), (0, 2), (2, 2)), ((1, 5),) * 3)
    result = p.resolve(grid, (4, 2, 1), p.initial_states(3), commitments(3), timestep=0)
    assert sum(s.state == ELRPState.HOLD for s in result.states) == 1
    assert sum(s.state == ELRPState.REQUEST for s in result.states) == 2


def test_request_loser_persistence_and_cancellation():
    p = protocol()
    grid = state(((1, 1), (0, 2)), ((1, 5), (1, 5)))
    first = p.resolve(grid, (4, 2), p.initial_states(2), commitments(2), timestep=0)
    loser = next(i for i, s in enumerate(first.states) if s.state == ELRPState.REQUEST)
    second = p.resolve(grid, (4, 2), first.states, first.commitments, timestep=1)
    assert second.states[loser].state == ELRPState.REQUEST
    assert second.states[loser].wait_age > first.states[loser].wait_age
    cancel_actions = [4, 2]
    cancel_actions[loser] = 0
    third = p.resolve(grid, cancel_actions, second.states, second.commitments, timestep=2)
    assert third.states[loser].state == ELRPState.IDLE


def test_active_hold_excludes_new_requester_and_timeout_halt_rejects_second_grant():
    p = protocol(lease=1)
    grid = state(((1, 2), (1, 4)))
    states = (
        AgentELRP(ELRPState.HOLD, 7, 0, 0.2, timer=0),
        AgentELRP(ELRPState.REQUEST, 7, 1, 0.9, wait_age=10, request_epoch=1),
    )
    result = p.resolve(grid, (4, 3), states, commitments(2), timestep=0)
    assert result.actions[1] == 0
    assert any(e["event"] == "REQUEST_WAIT_ACTIVE_HOLDER" for e in result.events)
    after_states, _, events = p.advance_after_transition(grid, grid, result.states, result.commitments, result.actions)
    assert after_states[0].state == ELRPState.TIMEOUT_HALT
    assert any(e["event"] == "TIMEOUT_HALT" for e in events)
    halted = p.resolve(grid, (4, 3), after_states, commitments(2), timestep=1)
    assert halted.actions == (0, 0)
    assert not any(e["event"] == "GRANT_HOLD" for e in halted.events)


@pytest.mark.parametrize(
    ("entry_side", "before_position", "after_position"),
    ((0, (1, 4), (1, 5)), (1, (1, 1), (1, 0))),
)
def test_verified_release_works_in_both_traversal_directions(entry_side, before_position, after_position):
    p = protocol()
    before = state((before_position,), ((2, 5),))
    after = state((after_position,), ((2, 5),))
    holder = (AgentELRP(ELRPState.HOLD, 7, entry_side, 0.2),)
    states, _, events = p.advance_after_transition(before, after, holder, commitments(1), (4,))
    assert states[0].state == ELRPState.RELEASE
    assert any(e["event"] == "RELEASE" for e in events)


def test_active_holder_excludes_nonowner_new_entry_to_exit_envelope():
    p = protocol()
    grid = state(((1, 2), (0, 5)), ((1, 5), (2, 5)))
    states = (AgentELRP(ELRPState.HOLD, 7, 0, 0.2), AgentELRP())
    result = p.resolve(grid, (4, 2), states, commitments(2), timestep=0)
    assert result.actions[1] == 0
    assert any(e["event"] == "ACTIVE_CLEARANCE_EXCLUSION" for e in result.events)


def test_commitment_blocked_advancement_is_interrupted():
    p = protocol()
    before = state(((1, 3),), ((1, 5),))
    holder = (AgentELRP(ELRPState.HOLD, 7, 0, 0.2),)
    states, updated, events = p.advance_after_transition(
        before, before, holder, (TrajectoryCommitment((4, 4)),), (4,)
    )
    assert states[0].state == ELRPState.HOLD
    assert updated[0].is_empty
    assert any(e["event"] == "COMMITMENT_BLOCKED" for e in events)


def test_exact_token_collision_redraw_is_label_neutral_even_when_grant_pending():
    p = protocol()
    grid = state(((1, 1), (1, 4)))
    tied = (
        AgentELRP(ELRPState.REQUEST, 7, 0, 0.5, 3, request_epoch=1),
        AgentELRP(ELRPState.REQUEST, 7, 1, 0.5, 3, request_epoch=1),
    )
    result = p.resolve(grid, (4, 3), tied, commitments(2), timestep=1)
    assert sum(s.collision_count for s in result.states) == 2
    assert result.states[0].token != result.states[1].token
    original_candidate = grid.positions[event(result, "TENTATIVE_WINNER")["candidate"]]

    swapped_grid = state(tuple(reversed(grid.positions)), tuple(reversed(grid.goals)))
    swapped = tuple(reversed(tied))
    swapped_result = p.resolve(swapped_grid, (3, 4), swapped, commitments(2), timestep=1)
    swapped_candidate = swapped_grid.positions[event(swapped_result, "TENTATIVE_WINNER")["candidate"]]
    assert swapped_candidate == original_candidate


def test_boundary_overlap_allowed_but_interior_overlap_rejected():
    shared_boundary = SpatialResource(
        8, ((1, 5),), (((1, 4),), ((1, 6),)), (((0, 4),), ((0, 6),))
    )
    protocol(resources=(RESOURCE, shared_boundary))
    overlapping = SpatialResource(
        9, ((1, 3),), (((0, 3),), ((2, 3),)), (((0, 2),), ((2, 2),))
    )
    with pytest.raises(ValueError, match="overlapping"):
        protocol(resources=(RESOURCE, overlapping))


def test_two_adjacent_resources_respect_active_clearance_envelope():
    left = SpatialResource(
        20, ((1, 2),), (((1, 1),), ((1, 3),)), (((1, 0),), ((1, 4),))
    )
    right = SpatialResource(
        21, ((1, 4),), (((1, 3),), ((1, 5),)), (((1, 2),), ((1, 6),))
    )
    p = protocol(resources=(left, right))
    grid = state(((1, 2), (1, 5)), ((1, 6), (1, 0)), width=7)
    states = (AgentELRP(ELRPState.HOLD, 20, 0, 0.2), AgentELRP())
    result = p.resolve(grid, (4, 3), states, commitments(2), timestep=0)
    assert result.actions[1] == 0
    assert not any(s.state == ELRPState.HOLD and s.resource_id == 21 for s in result.states)


def test_resource_extraction_builds_directional_clearance_without_overlap():
    obstacles = {(row, 3) for row in range(7) if row != 3}
    resources = extract_spatial_resources(7, 7, obstacles)
    assert resources
    assert all(len(resource.boundary_sides) == len(resource.clearance_sides) == 2 for resource in resources)
    assert all(resource.clearance_sides[0] and resource.clearance_sides[1] for resource in resources)
    cells = [cell for resource in resources for cell in resource.cells]
    assert len(cells) == len(set(cells))


def test_protocol_relabelling_preserves_physical_grant_candidate():
    p = protocol()
    grid = state(((1, 1), (1, 4)))
    original = p.resolve(grid, (4, 3), p.initial_states(2), commitments(2), timestep=0)
    candidate_position = grid.positions[event(original, "TENTATIVE_WINNER")["candidate"]]
    permuted_grid = state(tuple(reversed(grid.positions)), tuple(reversed(grid.goals)))
    permuted = p.resolve(permuted_grid, (3, 4), p.initial_states(2), commitments(2), timestep=0)
    permuted_position = permuted_grid.positions[event(permuted, "TENTATIVE_WINNER")["candidate"]]
    assert permuted_position == candidate_position
