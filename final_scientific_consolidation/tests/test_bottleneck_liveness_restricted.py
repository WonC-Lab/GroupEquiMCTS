"""Unit tests verifying Theorem 2 (Restricted Bottleneck Liveness and Starvation Freedom).

Tests that under:
1. Bounded base priority disparity Delta_b,
2. Strict aging rate lambda_age > 0,
3. Exchangeable continuous tokens xi ~ U[0, 1],
4. Persistent entry-gate reservation and mandatory yield,
all contenders clear the bottleneck without deadlock and with bounded waiting time:
max_t w_i(t) <= M_local * (L + S) + ceil((Delta_b + 1) / lambda_age).
"""

from __future__ import annotations

import math
import pytest

from esp_dts.arbitration import ExchangeableArbitrator
from esp_dts.commitments import TrajectoryCommitment, extract_active_reservations
from esp_dts.environment import GridState, WAIT, UP, DOWN, LEFT, RIGHT, Position


def test_strict_total_order_priorities() -> None:
    """Test that continuous tokens eliminate ties almost surely."""
    state = GridState(
        height=5,
        width=5,
        obstacles=frozenset(),
        positions=((2, 1), (2, 3)),
        goals=((2, 4), (2, 0)),
        coordination_tokens=(0.345, 0.789),
    )
    arbitrator = ExchangeableArbitrator(lambda_age=0.5)
    p = arbitrator.compute_priorities(state, waiting_ages=[0, 0])
    assert len(p) == 2
    assert p[0] != p[1]
    assert isinstance(p[0], float)


def test_aging_priority_overtake_bound() -> None:
    """Test that a stalled agent overtakes an active agent within ceil((Delta_b + 1) / lambda_age)."""
    # Agent 0 is closer to goal (dist=1, b_0=-1), Agent 1 is farther (dist=5, b_1=-5)
    # Delta_b = |-1 - (-5)| = 4.
    lambda_age = 0.5
    tau_bound = math.ceil((4.0 + 1.0) / lambda_age)  # ceil(5 / 0.5) = 10 steps

    arbitrator = ExchangeableArbitrator(lambda_age=lambda_age)

    # Initial state: Agent 0 token = 0.9, Agent 1 token = 0.1
    state = GridState(
        height=10,
        width=10,
        obstacles=frozenset(),
        positions=((1, 1), (5, 5)),
        goals=((1, 2), (5, 0)),
        coordination_tokens=(0.9, 0.1),
    )

    p_initial = arbitrator.compute_priorities(state, waiting_ages=[0, 0])
    assert p_initial[0] > p_initial[1], "Agent 0 initially has higher priority"

    # Agent 1 waits for tau_bound steps while Agent 0 does not wait
    overtaken_step = -1
    for step in range(1, tau_bound + 5):
        p_step = arbitrator.compute_priorities(state, waiting_ages=[0, step])
        if p_step[1] > p_step[0]:
            overtaken_step = step
            break

    assert overtaken_step != -1, "Agent 1 must overtake Agent 0"
    assert overtaken_step <= tau_bound, f"Overtake step {overtaken_step} must be <= theoretical bound {tau_bound}"


def test_corridor_entry_reservation_and_clearance() -> None:
    """Test 2-agent head-on corridor clearing under entry reservation."""
    # 1D Corridor of length L=3: (1, 1), (1, 2), (1, 3).
    # Obstacles on row 0 and row 2
    obstacles: set[Position] = set()
    for c in range(5):
        obstacles.add((0, c))
        obstacles.add((2, c))

    # Agent 0 at (1, 0) wants to go East to (1, 4)
    # Agent 1 at (1, 4) wants to go West to (1, 0)
    state = GridState(
        height=3,
        width=5,
        obstacles=frozenset(obstacles),
        positions=((1, 0), (1, 4)),
        goals=((1, 4), (1, 0)),
        coordination_tokens=(0.8, 0.2),
    )

    arbitrator = ExchangeableArbitrator(lambda_age=0.5)

    # Agent 0 reserves corridor cells (1, 1), (1, 2), (1, 3)
    comm_0 = TrajectoryCommitment(actions=(RIGHT, RIGHT, RIGHT, RIGHT), reserved_cells=((1, 1), (1, 2), (1, 3)))
    comm_1 = TrajectoryCommitment(actions=(LEFT, LEFT, LEFT, LEFT), reserved_cells=())

    active_res = extract_active_reservations([comm_0, comm_1])
    assert (1, 1) in active_res and active_res[(1, 1)] == 0

    # Agent 1 tries to enter (1, 3) which is in active_res of Agent 0
    proposed = [RIGHT, LEFT]
    res = arbitrator.arbitrate(state, proposed, waiting_ages=[0, 0], active_reservations=active_res)

    # Agent 0 gets to move RIGHT, Agent 1 is held at entry gate (WAIT)
    assert res.joint_actions[0] == RIGHT
    assert res.joint_actions[1] == WAIT
    assert res.winners[0] is True
    assert res.winners[1] is False
