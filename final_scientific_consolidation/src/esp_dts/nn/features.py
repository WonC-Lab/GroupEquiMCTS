"""Feature extraction utilities for permutation-equivariant neural architectures.

All features are extracted strictly from physical relations and exchangeable tokens.
No agent row index, numerical ID, or asymmetric ego flag is included in the node features.
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from typing import Sequence
import torch
from torch import Tensor

from ..environment import ACTION_VECTORS, GridState, Position
from ..commitments import TrajectoryCommitment


def node_feature_dim(num_actions: int = len(ACTION_VECTORS), max_agents: int = 0) -> int:
    """Compute the exact feature dimension for an agent node.
    
    4 relative goal & status features + 1 token + 2 commitment flags + num_actions one-hot
    + optional max_agents one-hot for non-equivariant ablation control.
    """
    base_dim = 4 + 1 + 2 + num_actions
    if max_agents > 0:
        return base_dim + max_agents
    return base_dim


def extract_agent_node_features(
    state: GridState,
    commitments: Sequence[TrajectoryCommitment | None] | None = None,
    num_actions: int = len(ACTION_VECTORS),
    max_agents: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Extract intrinsic node features, pairwise relative coordinates, and adjacency mask.
    
    Args:
        state: GridState instance.
        commitments: Optional tuple of remaining trajectory commitments.
        num_actions: Number of discrete primitive actions.
        
    Returns:
        node_features: Tensor of shape [num_agents, node_feature_dim(num_actions)].
            - rel_goal_y: (goal[0] - pos[0])
            - rel_goal_x: (goal[1] - pos[1])
            - dist_to_goal: Manhattan distance to goal
            - at_goal: 1.0 if pos == goal else 0.0
            - coordination_token: continuous token xi in [0, 1]
            - has_commitment: 1.0 if active commitment else 0.0
            - commitment_horizon: remaining steps in commitment
            - commitment_next_action_one_hot: num_actions-dim one-hot of next action (or 0s)
        relative_coords: Tensor of shape [num_agents, num_agents, 2] containing (y_k - y_j, x_k - x_j).
        adj_mask: Boolean Tensor of shape [num_agents, num_agents] for fully connected graph.
    """
    n = state.num_agents
    
    features = []
    for i in range(n):
        pos = state.positions[i]
        goal = state.goals[i]
        rel_goal_y = float(goal[0] - pos[0])
        rel_goal_x = float(goal[1] - pos[1])
        dist_goal = float(abs(goal[0] - pos[0]) + abs(goal[1] - pos[1]))
        at_goal = 1.0 if pos == goal else 0.0
        token = float(state.coordination_tokens[i])
        
        has_commit = 0.0
        commit_len = 0.0
        commit_act = [0.0] * num_actions
        if commitments is not None and i < len(commitments) and commitments[i] is not None:
            c = commitments[i]
            assert c is not None
            if not c.is_empty:
                has_commit = 1.0
                commit_len = float(c.horizon)
                next_a = c.next_action
                if 0 <= next_a < num_actions:
                    commit_act[next_a] = 1.0
                
        id_feat = []
        if max_agents > 0:
            id_feat = [0.0] * max_agents
            if i < max_agents:
                id_feat[i] = 1.0

        feat = [
            rel_goal_y,
            rel_goal_x,
            dist_goal,
            at_goal,
            token,
            has_commit,
            commit_len,
            *commit_act,
            *id_feat,
        ]
        features.append(feat)
        
    node_features = torch.tensor(features, dtype=torch.float32)
    
    # Relative coordinates between all pairs: (dy, dx)
    coords = torch.zeros((n, n, 2), dtype=torch.float32)
    for j in range(n):
        for k in range(n):
            coords[j, k, 0] = float(state.positions[k][0] - state.positions[j][0])
            coords[j, k, 1] = float(state.positions[k][1] - state.positions[j][1])
            
    adj_mask = torch.ones((n, n), dtype=torch.bool)
    return node_features, coords, adj_mask


def extract_local_obstacle_crops(
    state: GridState,
    radius: int = 3,
) -> Tensor:
    """Extract local obstacle crops for all agents in the state.
    
    Returns:
        Tensor of shape [N, 1, 2*radius+1, 2*radius+1].
    """
    n = state.num_agents
    size = 2 * radius + 1
    crops = torch.zeros((n, 1, size, size), dtype=torch.float32)
    
    for i in range(n):
        pos = state.positions[i]
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                gy = pos[0] + dy
                gx = pos[1] + dx
                cy = dy + radius
                cx = dx + radius
                if gy < 0 or gy >= state.height or gx < 0 or gx >= state.width:
                    crops[i, 0, cy, cx] = 1.0
                elif (gy, gx) in state.obstacles:
                    crops[i, 0, cy, cx] = 1.0
                    
    return crops
