"""Executable Exchangeable Local Resource Reservation Protocol (ELRP)."""
from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, replace
from enum import IntEnum
from typing import Sequence

from .clearance import ClearancePlan, plan_local_clearance
from .commitments import TrajectoryCommitment
from .environment import ACTION_VECTORS, GridState, Position, WAIT
from .resources import SpatialResource
from .serialization import ProtocolMessage, WireState, communication_load, serialize_message


class ELRPState(IntEnum):
    IDLE = 0
    REQUEST = 1
    HOLD = 2
    RELEASE = 3
    TIMEOUT_HALT = 4
    PREPARE = 5


@dataclass(frozen=True)
class AgentELRP:
    state: ELRPState = ELRPState.IDLE
    resource_id: int | None = None
    entry_side: int | None = None
    token: float | None = None
    wait_age: int = 0
    timer: int = 0
    request_epoch: int = 0
    collision_count: int = 0
    redraw_count: int = 0
    prepare_limit: int = 0


@dataclass(frozen=True)
class ELRPResolution:
    actions: tuple[int, ...]
    states: tuple[AgentELRP, ...]
    commitments: tuple[TrajectoryCommitment, ...]
    events: tuple[dict[str, object], ...]
    serialized_messages: tuple[bytes, ...]
    communication: dict[str, object]


class ExchangeableTokenSource:
    """Physical-keyed float32 random tape; agent labels never enter the key."""

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)

    def sample(
        self, *, resource: SpatialResource, position: Position, request_epoch: int, redraw: int
    ) -> float:
        material = repr((self.seed, resource.cells, position, request_epoch, redraw)).encode()
        integer = int.from_bytes(hashlib.blake2b(material, digest_size=8, person=b"elrp-token").digest(), "big")
        value = (integer + 0.5) / 2**64
        return struct.unpack("!f", struct.pack("!f", value))[0]


class ELRPProtocol:
    def __init__(
        self,
        resources: Sequence[SpatialResource],
        *,
        seed: int,
        communication_radius: int,
        lease_steps: int,
        commitment_horizon: int = 0,
        aging_enabled: bool = True,
        max_redraws: int = 1024,
    ) -> None:
        self.resources = tuple(resources)
        cells: set[Position] = set()
        for resource in self.resources:
            overlap = cells.intersection(resource.cells)
            if overlap:
                raise ValueError(f"overlapping resource cells are unsupported: {sorted(overlap)}")
            cells.update(resource.cells)
        self.by_id = {r.resource_id: r for r in self.resources}
        self.exclusive_interiors = frozenset(cell for r in self.resources for cell in r.cells)
        self.token_source = ExchangeableTokenSource(seed)
        self.communication_radius = communication_radius
        self.lease_steps = lease_steps
        if commitment_horizon < 0:
            raise ValueError("commitment_horizon must be non-negative")
        self.commitment_horizon = commitment_horizon
        self.aging_enabled = bool(aging_enabled)
        self.max_redraws = max_redraws

    @staticmethod
    def initial_states(num_agents: int) -> tuple[AgentELRP, ...]:
        return tuple(AgentELRP() for _ in range(num_agents))

    def neighbor_sets(self, positions: Sequence[Position]) -> tuple[tuple[int, ...], ...]:
        return tuple(
            tuple(
                j for j, other in enumerate(positions)
                if j != i and max(abs(pos[0] - other[0]), abs(pos[1] - other[1])) <= self.communication_radius
            )
            for i, pos in enumerate(positions)
        )

    def _entry(self, origin: Position, action: int) -> tuple[SpatialResource, int] | None:
        dr, dc = ACTION_VECTORS[action]
        destination = origin[0] + dr, origin[1] + dc
        matches = []
        for resource in self.resources:
            side = resource.entry_side(origin, destination)
            if side is not None:
                matches.append((resource, side))
        if len(matches) > 1:
            raise RuntimeError("a move cannot enter multiple exclusive resources")
        return matches[0] if matches else None

    @staticmethod
    def _destination(origin: Position, action: int) -> Position:
        dr, dc = ACTION_VECTORS[action]
        return origin[0] + dr, origin[1] + dc

    def _grant_blockers(
        self,
        *,
        candidate: int,
        resource: SpatialResource,
        entry_side: int,
        positions: Sequence[Position],
    ) -> tuple[tuple[int, Position], ...]:
        """Return nonowners currently blocking C or the directed exit buffer."""
        required = frozenset(resource.cells) | resource.exit_clearance(entry_side)
        return tuple(
            (j, position)
            for j, position in enumerate(positions)
            if j != candidate and position in required
        )

    def _entry_action(self, resource: SpatialResource, entry_side: int, origin: Position) -> int | None:
        destinations = sorted(
            destination for destination in resource.cells
            if abs(destination[0] - origin[0]) + abs(destination[1] - origin[1]) == 1
        )
        if not destinations or origin not in resource.boundary_sides[entry_side]:
            return None
        destination = destinations[0]
        delta = destination[0] - origin[0], destination[1] - origin[1]
        return ACTION_VECTORS.index(delta)

    @staticmethod
    def _prepare_bound(resource: SpatialResource, entry_side: int, plan: ClearancePlan) -> int:
        exit_side = 1 - entry_side
        local_capacity = (
            len(resource.boundary_sides[exit_side])
            + len(resource.clearance_sides[exit_side])
            + len(plan.safe_cells)
        )
        return max(1, local_capacity * max(1, len(plan.blocker_positions)))

    @staticmethod
    def _interrupt(index: int, actions, commitments) -> None:
        actions[index] = WAIT
        commitments[index] = TrajectoryCommitment((), mode="interrupted")

    def _abort_preparation(
        self,
        resource: SpatialResource,
        next_states: list[AgentELRP],
        actions: list[int],
        commitments: list[TrajectoryCommitment],
        events: list[dict[str, object]],
        *,
        owner: int,
        reason: str,
    ) -> None:
        for i, state in enumerate(next_states):
            if state.resource_id == resource.resource_id and state.state in (ELRPState.REQUEST, ELRPState.PREPARE):
                next_states[i] = AgentELRP(request_epoch=state.request_epoch)
                self._interrupt(i, actions, commitments)
        events.append({
            "event": "PREPARATION_FAILED",
            "agent": owner,
            "position": None,
            "resource_id": resource.resource_id,
            "reason": reason,
        })

    def _apply_yield_plan(
        self,
        grid: GridState,
        resource: SpatialResource,
        owner: int,
        plan: ClearancePlan,
        next_states: list[AgentELRP],
        actions: list[int],
        commitments: list[TrajectoryCommitment],
        events: list[dict[str, object]],
    ) -> None:
        action_by_position = dict(plan.first_actions_by_position)
        target_by_position = dict(plan.targets_by_position)
        blocker_set = set(plan.blocker_positions)
        step_moves = []
        for i, position in enumerate(grid.positions):
            if position not in blocker_set:
                continue
            action = action_by_position.get(position, WAIT)
            actions[i] = action
            commitments[i] = TrajectoryCommitment((), mode="interrupted")
            destination = self._destination(position, action)
            step_moves.append((position, destination))
            events.append({
                "event": "YIELD_ACTION",
                "agent": i,
                "position": position,
                "destination": destination,
                "target": target_by_position[position],
                "resource_id": resource.resource_id,
                "tentative_winner_position": grid.positions[owner],
            })
        events.append({
            "event": "PREPARATION_YIELD_STEP",
            "agent": owner,
            "position": grid.positions[owner],
            "resource_id": resource.resource_id,
            "moves": tuple(sorted(step_moves)),
        })

    def _unique_tokens(
        self,
        contender_indices: Sequence[int],
        states: list[AgentELRP],
        positions: Sequence[Position],
        resource: SpatialResource,
        events: list[dict[str, object]],
    ) -> None:
        redraw_round = 0
        while True:
            buckets: dict[tuple[int, float], list[int]] = {}
            for i in contender_indices:
                assert states[i].token is not None
                age_key = states[i].wait_age if self.aging_enabled else 0
                buckets.setdefault((age_key, states[i].token), []).append(i)
            tied = [indices for indices in buckets.values() if len(indices) > 1]
            if not tied:
                return
            redraw_round += 1
            if redraw_round > self.max_redraws:
                raise RuntimeError("exchangeable token redraw failed to produce a unique key")
            for indices in tied:
                for i in indices:
                    old = states[i]
                    new_count = old.redraw_count + 1
                    token = self.token_source.sample(
                        resource=resource,
                        position=positions[i],
                        request_epoch=old.request_epoch,
                        redraw=new_count,
                    )
                    states[i] = replace(
                        old,
                        token=token,
                        collision_count=old.collision_count + 1,
                        redraw_count=new_count,
                    )
                    events.append({"event": "TOKEN_REDRAW", "position": positions[i], "resource_id": resource.resource_id})

    def resolve(
        self,
        grid: GridState,
        proposed_actions: Sequence[int],
        states: Sequence[AgentELRP],
        commitments: Sequence[TrajectoryCommitment],
        *,
        timestep: int,
    ) -> ELRPResolution:
        n = grid.num_agents
        if not (len(proposed_actions) == len(states) == len(commitments) == n):
            raise ValueError("all agent-indexed inputs must have equal length")
        next_states = list(states)
        next_commitments = list(commitments)
        actions = list(proposed_actions)
        events: list[dict[str, object]] = []

        for i, state in enumerate(states):
            if state.state == ELRPState.RELEASE:
                next_states[i] = AgentELRP(request_epoch=state.request_epoch)
                events.append({"event": "RELEASE_TO_IDLE", "agent": i})
                state = next_states[i]
            if state.state == ELRPState.IDLE:
                entry = self._entry(grid.positions[i], proposed_actions[i])
                if entry is not None:
                    resource, side = entry
                    epoch = state.request_epoch + 1
                    token = self.token_source.sample(
                        resource=resource, position=grid.positions[i], request_epoch=epoch, redraw=0
                    )
                    next_states[i] = AgentELRP(
                        state=ELRPState.REQUEST,
                        resource_id=resource.resource_id,
                        entry_side=side,
                        token=token,
                        request_epoch=epoch,
                    )
                    events.append({"event": "REQUEST", "agent": i, "resource_id": resource.resource_id, "side": side})
            elif state.state == ELRPState.REQUEST:
                entry = self._entry(grid.positions[i], proposed_actions[i])
                if entry is None or entry[0].resource_id != state.resource_id:
                    next_states[i] = AgentELRP(request_epoch=state.request_epoch)
                    events.append({"event": "REQUEST_CANCELLED", "agent": i, "resource_id": state.resource_id})

        neighbor_sets = self.neighbor_sets(grid.positions)

        # Executable active-owner exclusion.  It is evaluated from physical
        # positions and directed geometry; numerical agent identifiers are used
        # only to index the corresponding state/action records.
        active_owners = [
            (i, state, self.by_id[state.resource_id])
            for i, state in enumerate(next_states)
            if state.state in (ELRPState.HOLD, ELRPState.TIMEOUT_HALT)
        ]
        for owner, owner_state, resource in active_owners:
            assert owner_state.entry_side is not None
            envelope = resource.clearance_envelope(owner_state.entry_side)
            for i, position in enumerate(grid.positions):
                if i == owner:
                    continue
                destination = self._destination(position, actions[i])
                if position not in envelope and destination in envelope:
                    actions[i] = WAIT
                    next_commitments[i] = TrajectoryCommitment((), mode="interrupted")
                    events.append({
                        "event": "ACTIVE_CLEARANCE_EXCLUSION",
                        "agent": i,
                        "holder": owner,
                        "resource_id": resource.resource_id,
                        "destination": destination,
                    })
                elif position in envelope and actions[i] == WAIT:
                    # This cannot arise after a clearance-feasible grant, but is
                    # retained as an explicit diagnostic for imported/bad states.
                    events.append({
                        "event": "CLEARANCE_ENVELOPE_VIOLATION",
                        "agent": i,
                        "holder": owner,
                        "resource_id": resource.resource_id,
                        "position": position,
                    })

        # A tentative winner freezes the contention round but owns no physical
        # resource yet.  New agents may not enter its directed envelope while
        # the existing occupants are yielding out of it.
        active_preparers = [
            (i, state, self.by_id[state.resource_id])
            for i, state in enumerate(next_states)
            if state.state == ELRPState.PREPARE
        ]
        for owner, owner_state, resource in active_preparers:
            assert owner_state.entry_side is not None
            envelope = resource.clearance_envelope(owner_state.entry_side)
            for i, position in enumerate(grid.positions):
                if i == owner:
                    continue
                destination = self._destination(position, actions[i])
                if position not in envelope and destination in envelope:
                    self._interrupt(i, actions, next_commitments)
                    events.append({
                        "event": "PREPARE_CLEARANCE_EXCLUSION",
                        "agent": i,
                        "tentative_winner": owner,
                        "tentative_winner_position": grid.positions[owner],
                        "resource_id": resource.resource_id,
                        "destination": destination,
                    })

        for resource in self.resources:
            holders = [i for i, s in enumerate(next_states) if s.resource_id == resource.resource_id and s.state in (ELRPState.HOLD, ELRPState.TIMEOUT_HALT)]
            preparers = [i for i, s in enumerate(next_states) if s.resource_id == resource.resource_id and s.state == ELRPState.PREPARE]
            contenders = [i for i, s in enumerate(next_states) if s.resource_id == resource.resource_id and s.state == ELRPState.REQUEST]
            if len(holders) > 1:
                raise RuntimeError("ELRP invariant violated: multiple active holders")
            if len(preparers) > 1 or (holders and preparers):
                raise RuntimeError("ELRP invariant violated: inconsistent preparation ownership")
            if holders:
                for i in contenders:
                    actions[i] = WAIT
                    next_states[i] = replace(next_states[i], wait_age=next_states[i].wait_age + 1)
                    next_commitments[i] = TrajectoryCommitment((), mode="interrupted")
                    events.append({"event": "REQUEST_WAIT_ACTIVE_HOLDER", "agent": i, "resource_id": resource.resource_id})
                continue
            if preparers:
                owner = preparers[0]
                owner_state = next_states[owner]
                assert owner_state.entry_side is not None
                for i in contenders:
                    self._interrupt(i, actions, next_commitments)
                    next_states[i] = replace(next_states[i], wait_age=next_states[i].wait_age + 1)
                    events.append({
                        "event": "REQUEST_WAIT_PREPARATION",
                        "agent": i,
                        "resource_id": resource.resource_id,
                        "tentative_winner_position": grid.positions[owner],
                    })
                self._interrupt(owner, actions, next_commitments)
                plan = plan_local_clearance(
                    grid,
                    resource,
                    owner_state.entry_side,
                    grid.positions[owner],
                    exclusive_interiors=self.exclusive_interiors,
                )
                if owner_state.timer >= owner_state.prepare_limit:
                    self._abort_preparation(
                        resource, next_states, actions, next_commitments, events,
                        owner=owner, reason="PREPARATION_HORIZON_EXCEEDED",
                    )
                    continue
                if not plan.feasible:
                    self._abort_preparation(
                        resource, next_states, actions, next_commitments, events,
                        owner=owner, reason=plan.reason,
                    )
                    continue
                if plan.blocker_positions:
                    self._apply_yield_plan(
                        grid, resource, owner, plan, next_states, actions,
                        next_commitments, events,
                    )
                    continue
                entry_action = self._entry_action(resource, owner_state.entry_side, grid.positions[owner])
                if entry_action is None:
                    self._abort_preparation(
                        resource, next_states, actions, next_commitments, events,
                        owner=owner, reason="TENTATIVE_WINNER_LEFT_ENTRY_BOUNDARY",
                    )
                    continue
                actions[owner] = entry_action
                next_states[owner] = replace(
                    owner_state, state=ELRPState.HOLD, wait_age=0, timer=0, prepare_limit=0
                )
                events.append({
                    "event": "PREPARATION_SUCCEEDED",
                    "agent": owner,
                    "position": grid.positions[owner],
                    "resource_id": resource.resource_id,
                    "preparation_steps": owner_state.timer,
                })
                events.append({
                    "event": "GRANT_HOLD",
                    "agent": owner,
                    "position": grid.positions[owner],
                    "resource_id": resource.resource_id,
                    "after_preparation": True,
                })
                continue
            if not contenders:
                continue
            agreement = all(all(j in neighbor_sets[i] for j in contenders if j != i) for i in contenders)
            if not agreement:
                for i in contenders:
                    actions[i] = WAIT
                    next_states[i] = replace(next_states[i], wait_age=next_states[i].wait_age + 1)
                    next_commitments[i] = TrajectoryCommitment((), mode="interrupted")
                events.append({"event": "AGREEMENT_FAILED", "resource_id": resource.resource_id})
                continue
            self._unique_tokens(contenders, next_states, grid.positions, resource, events)
            def priority_key(i: int):
                return (next_states[i].wait_age if self.aging_enabled else 0, next_states[i].token)
            best_key = max(priority_key(i) for i in contenders)
            winners = [i for i in contenders if priority_key(i) == best_key]
            if len(winners) != 1:
                raise RuntimeError("winner key is not unique after collision redraw")
            winner = winners[0]
            winner_state = next_states[winner]
            assert winner_state.entry_side is not None
            blockers = self._grant_blockers(
                candidate=winner,
                resource=resource,
                entry_side=winner_state.entry_side,
                positions=grid.positions,
            )
            destination = self._destination(grid.positions[winner], actions[winner])
            immediate_safe = destination in resource.cells
            if blockers or not immediate_safe:
                for i in contenders:
                    self._interrupt(i, actions, next_commitments)
                    next_states[i] = replace(next_states[i], wait_age=next_states[i].wait_age + 1)
                plan = plan_local_clearance(
                    grid,
                    resource,
                    winner_state.entry_side,
                    grid.positions[winner],
                    exclusive_interiors=self.exclusive_interiors,
                )
                events.append({
                    "event": "TENTATIVE_WINNER",
                    "candidate": winner,
                    "candidate_position": grid.positions[winner],
                    "contenders": tuple(contenders),
                    "resource_id": resource.resource_id,
                    "entry_side": winner_state.entry_side,
                    "blockers": tuple(blockers),
                    "immediate_safe": immediate_safe,
                })
                events.append({
                    "event": "PREPARATION_STARTED",
                    "agent": winner,
                    "position": grid.positions[winner],
                    "resource_id": resource.resource_id,
                    "entry_side": winner_state.entry_side,
                    "blocker_positions": plan.blocker_positions,
                    "safe_cells": plan.safe_cells,
                    "minimum_cell_moves": plan.minimum_cell_moves,
                    "minimum_joint_steps": plan.minimum_joint_steps,
                })
                if not immediate_safe or not plan.feasible:
                    self._abort_preparation(
                        resource, next_states, actions, next_commitments, events,
                        owner=winner,
                        reason="INVALID_ENTRY_ACTION" if not immediate_safe else plan.reason,
                    )
                    continue
                prepare_limit = self._prepare_bound(resource, winner_state.entry_side, plan)
                next_states[winner] = replace(
                    winner_state,
                    state=ELRPState.PREPARE,
                    wait_age=0,
                    timer=0,
                    prepare_limit=prepare_limit,
                )
                self._apply_yield_plan(
                    grid, resource, winner, plan, next_states, actions,
                    next_commitments, events,
                )
                continue
            events.append({
                "event": "TENTATIVE_WINNER",
                "candidate": winner,
                "candidate_position": grid.positions[winner],
                "contenders": tuple(contenders),
                "resource_id": resource.resource_id,
                "entry_side": winner_state.entry_side,
                "blockers": (),
                "immediate_safe": True,
            })
            events.append({
                "event": "PREPARATION_STARTED",
                "agent": winner,
                "position": grid.positions[winner],
                "resource_id": resource.resource_id,
                "entry_side": winner_state.entry_side,
                "blocker_positions": (),
                "safe_cells": (),
                "minimum_cell_moves": 0,
                "minimum_joint_steps": 0,
            })
            events.append({
                "event": "PREPARATION_SUCCEEDED",
                "agent": winner,
                "position": grid.positions[winner],
                "resource_id": resource.resource_id,
                "preparation_steps": 0,
            })
            next_states[winner] = replace(next_states[winner], state=ELRPState.HOLD, wait_age=0, timer=0)
            events.append({
                "event": "GRANT_HOLD", "agent": winner,
                "position": grid.positions[winner],
                "resource_id": resource.resource_id,
                "after_preparation": True,
            })
            for i in contenders:
                if i == winner:
                    continue
                actions[i] = WAIT
                next_states[i] = replace(next_states[i], wait_age=next_states[i].wait_age + 1)
                next_commitments[i] = TrajectoryCommitment((), mode="interrupted")
                events.append({"event": "REQUEST_LOST", "agent": i, "resource_id": resource.resource_id})

        for i, state in enumerate(next_states):
            if state.state == ELRPState.TIMEOUT_HALT:
                actions[i] = WAIT

        messages = tuple(
            serialize_message(ProtocolMessage(
                source=i,
                position=grid.positions[i],
                goal=grid.goals[i],
                wait_age=next_states[i].wait_age,
                token=next_states[i].token or 0.0,
                state=WireState(next_states[i].state),
                resource_id=next_states[i].resource_id,
                timer=next_states[i].timer,
                proposal=proposed_actions[i],
                commitment=(commitments[i].actions[:self.commitment_horizon] +
                            (WAIT,) * max(0, self.commitment_horizon - len(commitments[i].actions))),
            ))
            for i in range(n)
        )
        return ELRPResolution(
            tuple(actions), tuple(next_states), tuple(next_commitments), tuple(events), messages,
            communication_load(messages, neighbor_sets),
        )

    def advance_after_transition(
        self,
        before: GridState,
        after: GridState,
        states: Sequence[AgentELRP],
        commitments: Sequence[TrajectoryCommitment],
        executed_actions: Sequence[int],
    ) -> tuple[tuple[AgentELRP, ...], tuple[TrajectoryCommitment, ...], tuple[dict[str, object], ...]]:
        next_states = list(states)
        next_commitments = list(commitments)
        events: list[dict[str, object]] = []
        for i, state in enumerate(states):
            moved = before.positions[i] != after.positions[i]
            if state.state == ELRPState.PREPARE:
                next_states[i] = replace(state, timer=state.timer + 1)
            elif state.state == ELRPState.HOLD:
                resource = self.by_id[state.resource_id]
                if resource.cleared(state.entry_side, before.positions[i], after.positions[i]):
                    next_states[i] = replace(state, state=ELRPState.RELEASE, token=None, wait_age=0, timer=0)
                    events.append({"event": "RELEASE", "agent": i, "resource_id": state.resource_id})
                else:
                    timer = state.timer + 1
                    if timer >= self.lease_steps:
                        next_states[i] = replace(state, state=ELRPState.TIMEOUT_HALT, timer=timer)
                        events.append({"event": "TIMEOUT_HALT", "agent": i, "resource_id": state.resource_id})
                    else:
                        next_states[i] = replace(state, timer=timer)
            commitment = commitments[i]
            if commitment.is_empty:
                continue
            blocked = executed_actions[i] != WAIT and not moved
            next_commitments[i] = commitment.advance(
                at_goal=after.positions[i] == after.goals[i], blocked=blocked
            )
            if blocked:
                events.append({"event": "COMMITMENT_BLOCKED", "agent": i})
        return tuple(next_states), tuple(next_commitments), tuple(events)
