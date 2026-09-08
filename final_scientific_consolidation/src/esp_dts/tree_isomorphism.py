"""Explicit node correspondence for permutation-coupled PUCT trees."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .commitments import permute_commitments
from .search import SearchNode
from .symmetry import permute_state


@dataclass(frozen=True)
class NodeCorrespondence:
    action_history: tuple[int, ...]
    left_node_id: int
    right_node_id: int


@dataclass(frozen=True)
class PsiSigma:
    """A checked correspondence Psi_sigma between two realized search trees."""

    permutation: tuple[int, ...]
    nodes: tuple[NodeCorrespondence, ...]

    @classmethod
    def verify(
        cls,
        left_root: SearchNode,
        right_root: SearchNode,
        permutation: Sequence[int],
        *,
        tolerance: float = 1e-12,
    ) -> "PsiSigma":
        permutation = tuple(permutation)
        inverse = tuple(permutation.index(old) for old in range(len(permutation)))
        correspondences: list[NodeCorrespondence] = []

        def normalized_right(node: SearchNode):
            return permute_state(node.state, inverse), permute_commitments(node.commitments, inverse)

        def walk(left: SearchNode, right: SearchNode, history: tuple[int, ...]) -> None:
            right_state, right_commitments = normalized_right(right)
            if left.state != right_state or left.commitments != right_commitments:
                raise AssertionError(f"physical node mismatch at action history {history}")
            if left.visits != right.visits or set(left.edges) != set(right.edges):
                raise AssertionError(f"node/child mismatch at action history {history}")
            correspondences.append(NodeCorrespondence(history, id(left), id(right)))
            for action in sorted(left.edges):
                le, re = left.edges[action], right.edges[action]
                if le.visits != re.visits or abs(le.q_value - re.q_value) > tolerance or abs(le.prior - re.prior) > tolerance:
                    raise AssertionError(f"N/Q/prior mismatch at {history + (action,)}")
                unmatched = list(re.outcomes.values())
                for left_child in le.outcomes.values():
                    match = next(
                        (
                            candidate for candidate in unmatched
                            if normalized_right(candidate) == (left_child.state, left_child.commitments)
                        ),
                        None,
                    )
                    if match is None:
                        raise AssertionError(f"missing child correspondence at {history + (action,)}")
                    unmatched.remove(match)
                    walk(left_child, match, history + (action,))
                if unmatched:
                    raise AssertionError(f"extra right-tree outcomes at {history + (action,)}")

        walk(left_root, right_root, ())
        return cls(permutation, tuple(correspondences))
