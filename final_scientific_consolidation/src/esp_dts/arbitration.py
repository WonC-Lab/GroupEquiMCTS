"""Exchangeable right-of-way arbitration and starvation-free bottleneck coordination.

Implements Theorem 3 and Proposition 1:
Priority_i(t) = -||x_i(t) - g_i||_1 + lambda_age * w_i(t) + xi_i,
where w_i(t) is consecutive waiting age and xi_i ~ U[0, 1] is continuous exchangeable token.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np

from .environment import ACTION_VECTORS, GridState, Position, WAIT
from .symmetry import permute_values


@dataclass(frozen=True)
class ArbitrationResult:
    """Result of exchangeable conflict arbitration."""

    joint_actions: tuple[int, ...]
    winners: tuple[bool, ...]
    conflicted: tuple[bool, ...]
    next_waiting_ages: tuple[int, ...]
    priorities: tuple[float, ...]


class ExchangeableArbitrator:
    """Permutation-equivariant conflict arbitrator with starvation-free aging priority."""

    def __init__(self, lambda_age: float = 0.5) -> None:
        if lambda_age < 0.0:
            raise ValueError(f"lambda_age must be non-negative, got {lambda_age}")
        self.lambda_age = lambda_age

    def compute_priorities(
        self,
        state: GridState,
        waiting_ages: Sequence[int],
        tokens: Sequence[float] | None = None,
        base_disparity_bound: float | None = None,
    ) -> tuple[float, ...]:
        """Compute strict total-order priorities: b_i(t) + lambda_age * wait_age + xi_i."""
        num_agents = state.num_agents
        if len(waiting_ages) != num_agents:
            raise ValueError(f"waiting_ages length {len(waiting_ages)} != num_agents {num_agents}")
        if tokens is None:
            tokens = state.coordination_tokens
        if len(tokens) != num_agents:
            raise ValueError(f"tokens length {len(tokens)} != num_agents {num_agents}")

        priorities = []
        for i in range(num_agents):
            dist = float(abs(state.positions[i][0] - state.goals[i][0]) + abs(state.positions[i][1] - state.goals[i][1]))
            # Bounded base priority b_i(t) = -dist
            b_i = -dist
            if base_disparity_bound is not None:
                b_i = float(np.clip(b_i, -base_disparity_bound, 0.0))
            p = b_i + self.lambda_age * float(waiting_ages[i]) + float(tokens[i])
            priorities.append(p)
        return tuple(priorities)

    def arbitrate(
        self,
        state: GridState,
        proposed_actions: Sequence[int],
        waiting_ages: Sequence[int],
        tokens: Sequence[float] | None = None,
        active_reservations: dict[Position, int] | None = None,
    ) -> ArbitrationResult:
        """Arbitrate vertex and swap conflicts without agent-index privilege."""
        num_agents = state.num_agents
        if len(proposed_actions) != num_agents:
            raise ValueError(f"proposed_actions length {len(proposed_actions)} != {num_agents}")

        priorities = self.compute_priorities(state, waiting_ages, tokens)

        # Compute intended target cells
        intended_cells: list[Position] = []
        for i, a in enumerate(proposed_actions):
            if a == WAIT or state.positions[i] == state.goals[i]:
                intended_cells.append(state.positions[i])
            else:
                dr, dc = ACTION_VECTORS[a]
                intended_cells.append((state.positions[i][0] + dr, state.positions[i][1] + dc))

        resolved_actions = list(proposed_actions)
        winners = [True] * num_agents
        conflicted = [False] * num_agents
        next_waiting_ages = list(waiting_ages)

        # 1. Respect persistent bottleneck reservations if provided
        if active_reservations:
            for i, target in enumerate(intended_cells):
                if target in active_reservations and active_reservations[target] != i:
                    # Target is reserved by another agent: forced yield outside bottleneck
                    resolved_actions[i] = WAIT
                    winners[i] = False
                    conflicted[i] = True

        # 2. Check edge swap conflicts (head-on collision)
        for i in range(num_agents):
            for j in range(i + 1, num_agents):
                if (
                    intended_cells[i] == state.positions[j]
                    and intended_cells[j] == state.positions[i]
                    and intended_cells[i] != state.positions[i]
                ):
                    conflicted[i] = True
                    conflicted[j] = True
                    # Higher priority gets right-of-way; lower priority must yield and avoid blocking
                    if priorities[i] > priorities[j]:
                        resolved_actions[j] = WAIT
                        winners[j] = False
                    else:
                        resolved_actions[i] = WAIT
                        winners[i] = False

        # 3. Group by intended target cell (Vertex conflicts)
        target_map: dict[Position, list[int]] = {}
        for i, cell in enumerate(intended_cells):
            if resolved_actions[i] != WAIT:
                target_map.setdefault(cell, []).append(i)
            else:
                # Agent is waiting at current position: check if another agent tries to move into its cell
                target_map.setdefault(state.positions[i], []).append(i)

        for cell, agents in target_map.items():
            if len(agents) > 1:
                for idx in agents:
                    conflicted[idx] = True
                winner_idx = max(agents, key=lambda idx: priorities[idx])
                for idx in agents:
                    if idx != winner_idx:
                        resolved_actions[idx] = WAIT
                        winners[idx] = False

        # 4. Update waiting ages: reset if moved towards goal, increment if forced to wait
        for i in range(num_agents):
            if state.positions[i] == state.goals[i]:
                next_waiting_ages[i] = 0
            elif resolved_actions[i] == WAIT and proposed_actions[i] != WAIT:
                next_waiting_ages[i] += 1
            elif resolved_actions[i] != WAIT:
                next_waiting_ages[i] = 0

        return ArbitrationResult(
            joint_actions=tuple(resolved_actions),
            winners=tuple(winners),
            conflicted=tuple(conflicted),
            next_waiting_ages=tuple(next_waiting_ages),
            priorities=priorities,
        )


def arbitrate_proposals(
    state: GridState,
    proposed_actions: Sequence[int],
    tokens: Sequence[float] | None = None,
    lambda_age: float = 0.5,
    waiting_ages: Sequence[int] | None = None,
) -> tuple[int, ...]:
    """Top-level convenience function for exchangeable conflict arbitration."""
    if waiting_ages is None:
        waiting_ages = [0] * state.num_agents
    arbitrator = ExchangeableArbitrator(lambda_age=lambda_age)
    res = arbitrator.arbitrate(state, proposed_actions, waiting_ages, tokens=tokens)
    return res.joint_actions

