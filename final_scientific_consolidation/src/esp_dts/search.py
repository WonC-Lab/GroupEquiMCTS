"""Finite-budget decentralized PUCT with permutation-coupled randomness and teammate commitments."""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence

from .arbitration import arbitrate_proposals
from .commitments import TrajectoryCommitment, advance_commitments, empty_commitments
from .environment import ACTION_VECTORS, GridState, StepResult, step

ActionDistribution = tuple[float, ...]


class SearchEvaluator(Protocol):
    def evaluate(self, state: GridState) -> tuple[tuple[ActionDistribution, ...], tuple[float, ...]]:
        """Return per-agent focal priors and values."""

    def intention_distributions(
        self,
        state: GridState,
        focal_agent: int,
        focal_action: int,
    ) -> tuple[ActionDistribution, ...]:
        """Return per-agent action distributions conditioned on a focal action."""


@dataclass
class SearchNode:
    state: GridState
    commitments: tuple[TrajectoryCommitment, ...] = ()
    visits: int = 0
    edges: dict[int, "ActionEdge"] = field(default_factory=dict)

    @property
    def expanded(self) -> bool:
        return bool(self.edges)


@dataclass
class ActionEdge:
    prior: float
    visits: int = 0
    value_sum: float = 0.0
    outcomes: dict[tuple[GridState, tuple[TrajectoryCommitment, ...]], SearchNode] = field(default_factory=dict)

    @property
    def q_value(self) -> float:
        return 0.0 if self.visits == 0 else self.value_sum / self.visits


@dataclass(frozen=True)
class RootStatistics:
    visits: tuple[int, ...]
    q_values: tuple[float, ...]
    policy: tuple[float, ...]
    principal_variation: tuple[int, ...] = ()


class CoupledRandomness:
    """Stateless exchangeable random stream keyed by a coordination token."""

    @staticmethod
    def uniform(token: float, simulation: int, depth: int, focal_action: int) -> float:
        payload = struct.pack("!diii", token, simulation, depth, focal_action)
        digest = hashlib.blake2b(payload, digest_size=8, person=b"esp-dts").digest()
        integer = int.from_bytes(digest, byteorder="big", signed=False)
        return (integer + 0.5) / 2**64


def _normalized(distribution: Sequence[float]) -> ActionDistribution:
    if len(distribution) != len(ACTION_VECTORS):
        raise ValueError("Distribution has the wrong action dimension")
    if any(value < 0 or not math.isfinite(value) for value in distribution):
        raise ValueError("Action probabilities must be finite and nonnegative")
    total = sum(distribution)
    if total <= 0:
        return tuple(1.0 / len(ACTION_VECTORS) for _ in ACTION_VECTORS)
    return tuple(value / total for value in distribution)


def _sample(distribution: Sequence[float], uniform: float) -> int:
    cumulative = 0.0
    for action, probability in enumerate(_normalized(distribution)):
        cumulative += probability
        if uniform < cumulative:
            return action
    return len(distribution) - 1


class DecentralizedPUCT:
    def __init__(
        self,
        evaluator: SearchEvaluator,
        simulations: int,
        max_depth: int = 16,
        c_puct: float = 1.5,
        gamma: float = 0.95,
        temperature: float = 1.0,
        transition: Callable[[GridState, Sequence[int]], StepResult] = step,
        control_variant: str = "equivariant",
        id_perturbation_lambda: float = 0.1,
    ) -> None:
        if simulations <= 0 or max_depth <= 0:
            raise ValueError("simulations and max_depth must be positive")
        if c_puct < 0 or not 0 <= gamma < 1 or temperature <= 0:
            raise ValueError("Invalid search hyperparameter")
        self.evaluator = evaluator
        self.simulations = simulations
        self.max_depth = max_depth
        self.c_puct = c_puct
        self.gamma = gamma
        self.temperature = temperature
        self.transition = transition
        allowed = {"equivariant", "fixed_id_tiebreak", "row_order", "id_perturbed"}
        if control_variant not in allowed:
            raise ValueError(f"unknown search control variant: {control_variant}")
        self.control_variant = control_variant
        self.id_perturbation_lambda = float(id_perturbation_lambda)
        self.last_root: SearchNode | None = None

    @staticmethod
    def _outcome_key(node: SearchNode) -> tuple:
        physical_agents = tuple(sorted(zip(
            node.state.coordination_tokens, node.state.positions, node.state.goals
        )))
        commitment_multiset = tuple(sorted((c.actions, c.mode, c.reserved_cells) for c in node.commitments))
        return node.visits, physical_agents, commitment_multiset

    def _principal_variation(self, root: SearchNode) -> tuple[int, ...]:
        actions: list[int] = []
        node = root
        for _ in range(self.max_depth):
            if not node.edges:
                break
            action, edge = max(node.edges.items(), key=lambda item: (item[1].visits, -item[0]))
            if edge.visits == 0:
                break
            actions.append(action)
            if not edge.outcomes:
                break
            node = max(edge.outcomes.values(), key=self._outcome_key)
        return tuple(actions)

    def _expand_and_evaluate(self, node: SearchNode, focal_agent: int) -> float:
        priors, values = self.evaluator.evaluate(node.state)
        if len(priors) != node.state.num_agents or len(values) != node.state.num_agents:
            raise ValueError("Evaluator returned the wrong number of agent outputs")
        focal_prior = _normalized(priors[focal_agent])
        if self.control_variant == "id_perturbed":
            weights = tuple(
                probability * math.exp(
                    self.id_perturbation_lambda * math.sin((focal_agent + 1) * (action + 1))
                )
                for action, probability in enumerate(focal_prior)
            )
            focal_prior = _normalized(weights)
        node.edges = {action: ActionEdge(prior=focal_prior[action]) for action in range(len(ACTION_VECTORS))}
        return float(values[focal_agent])

    def _select_edge(self, node: SearchNode, focal_agent: int) -> tuple[int, ActionEdge]:
        scale = math.sqrt(max(1, node.visits))
        scored = []
        for action, edge in node.edges.items():
            exploration = self.c_puct * edge.prior * scale / (1 + edge.visits)
            scored.append((edge.q_value + exploration, action, edge))
        best = max(value for value, _, _ in scored)
        tied = sorted((action, edge) for value, action, edge in scored if abs(value - best) <= 1e-12)
        if self.control_variant == "fixed_id_tiebreak":
            return tied[focal_agent % len(tied)]
        # Geometric action order is label independent.
        return tied[0]

    def _joint_action(
        self,
        state: GridState,
        commitments: tuple[TrajectoryCommitment, ...],
        focal_agent: int,
        focal_action: int,
        simulation: int,
        depth: int,
    ) -> tuple[int, ...]:
        distributions = self.evaluator.intention_distributions(state, focal_agent, focal_action)
        if len(distributions) != state.num_agents:
            raise ValueError("Intention evaluator returned the wrong number of agents")
        actions: list[int] = []
        for agent in range(state.num_agents):
            if agent == focal_agent:
                actions.append(focal_action)
                continue
            if commitments and agent < len(commitments) and not commitments[agent].is_empty:
                actions.append(commitments[agent].next_action)
                continue
            uniform = CoupledRandomness.uniform(
                state.coordination_tokens[agent], simulation, depth, focal_action
            )
            actions.append(_sample(distributions[agent], uniform))
        if self.control_variant == "row_order":
            occupied = set(state.positions)
            claimed: set[tuple[int, int]] = set()
            for agent, action in enumerate(tuple(actions)):
                dr, dc = ACTION_VECTORS[action]
                destination = state.positions[agent][0] + dr, state.positions[agent][1] + dc
                if action != 0 and (destination in occupied or destination in claimed):
                    actions[agent] = 0
                    destination = state.positions[agent]
                claimed.add(destination)
        return arbitrate_proposals(state, actions)

    def search(
        self,
        state: GridState,
        focal_agent: int,
        initial_commitments: Sequence[TrajectoryCommitment] | None = None,
    ) -> RootStatistics:
        if not 0 <= focal_agent < state.num_agents:
            raise IndexError("Invalid focal agent")

        if initial_commitments is None:
            if hasattr(self.evaluator, "initial_commitments"):
                init_c = self.evaluator.initial_commitments(state)
            else:
                init_c = empty_commitments(state.num_agents)
        else:
            if len(initial_commitments) != state.num_agents:
                raise ValueError("initial_commitments length mismatch with state")
            init_c = tuple(initial_commitments)

        root = SearchNode(state=state, commitments=init_c)

        for simulation in range(self.simulations):
            node = root
            traversed: list[tuple[SearchNode, ActionEdge, float]] = []
            depth = 0

            while node.expanded and not node.state.done and depth < self.max_depth:
                action, edge = self._select_edge(node, focal_agent)
                joint_action = self._joint_action(
                    node.state, node.commitments, focal_agent, action, simulation, depth
                )
                result = self.transition(node.state, joint_action)
                at_goal = tuple(p == g for p, g in zip(result.state.positions, result.state.goals))
                next_commitments = advance_commitments(
                    node.commitments, at_goal=at_goal, blocked=result.collided
                )
                child_key = (result.state, next_commitments)
                child = edge.outcomes.get(child_key)
                if child is None:
                    child = SearchNode(state=result.state, commitments=next_commitments)
                    edge.outcomes[child_key] = child
                traversed.append((node, edge, result.rewards[focal_agent]))
                node = child
                depth += 1
                if child.visits == 0:
                    break

            if node.state.done:
                leaf_value = 0.0
            elif depth >= self.max_depth:
                _, values = self.evaluator.evaluate(node.state)
                leaf_value = float(values[focal_agent])
            else:
                leaf_value = self._expand_and_evaluate(node, focal_agent)

            node.visits += 1
            backed_up = leaf_value
            for parent, edge, reward in reversed(traversed):
                backed_up = reward + self.gamma * backed_up
                edge.visits += 1
                edge.value_sum += backed_up
                parent.visits += 1

        visits = tuple(root.edges[action].visits for action in range(len(ACTION_VECTORS)))
        q_values = tuple(root.edges[action].q_value for action in range(len(ACTION_VECTORS)))
        powered = tuple(visit ** (1.0 / self.temperature) for visit in visits)
        total = sum(powered)
        policy = (
            tuple(value / total for value in powered)
            if total > 0
            else tuple(1.0 / len(ACTION_VECTORS) for _ in ACTION_VECTORS)
        )
        self.last_root = root
        return RootStatistics(
            visits=visits,
            q_values=q_values,
            policy=policy,
            principal_variation=self._principal_variation(root),
        )
