"""Permutation-Equivariant Policy-Value-Intention Network.

Implements the neural architecture specified in Lemma 1 and method_specification.md.
Provides exact mathematical equivariance under agent index relabelling.
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from typing import Sequence
import torch
import torch.nn as nn
from torch import Tensor

from ..environment import ACTION_VECTORS, GridState
from ..commitments import TrajectoryCommitment
from .features import extract_agent_node_features, extract_local_obstacle_crops, node_feature_dim
from .layers import EquivariantGraphAttentionLayer, RelativePositionalEncoder


class EquivariantPolicyValueNet(nn.Module):
    """Permutation-equivariant GNN for decentralized MAPF tree search."""

    def __init__(
        self,
        node_input_dim: int | None = None,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        num_actions: int = len(ACTION_VECTORS),
        obs_radius: int = 3,
        max_agents: int = 0,
    ):
        super().__init__()
        self.max_agents = max_agents
        if node_input_dim is None:
            node_input_dim = node_feature_dim(num_actions, max_agents=max_agents)
        self.node_input_dim = node_input_dim
        self.hidden_dim = hidden_dim
        self.obs_radius = obs_radius
        self.num_actions = num_actions

        # Local obstacle CNN encoder (applied independently to each agent's local crop)
        crop_size = 2 * obs_radius + 1
        conv_body = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, crop_size, crop_size)
            flat_dim = conv_body(dummy).shape[-1]

        self.obstacle_cnn = nn.Sequential(
            conv_body,
            nn.Linear(flat_dim, hidden_dim),
            nn.GELU(),
        )

        # Agent node feature encoder
        self.node_encoder = nn.Sequential(
            nn.Linear(node_input_dim + hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Relative positional encoder
        self.edge_encoder = RelativePositionalEncoder(hidden_dim)

        # Equivariant message passing stack
        self.layers = nn.ModuleList([
            EquivariantGraphAttentionLayer(hidden_dim, num_heads=num_heads)
            for _ in range(num_layers)
        ])

        # Row-wise output heads (shared across all agent rows)
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_actions),
        )

        self.intention_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_actions),
        )

        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        node_features: Tensor,
        rel_coords: Tensor,
        obstacle_crops: Tensor,
        adj_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Forward pass over a state graph.
        
        Args:
            node_features: [N, node_input_dim]
            rel_coords: [N, N, 2]
            obstacle_crops: [N, 1, crop_size, crop_size]
            adj_mask: Optional [N, N]
            
        Returns:
            policy_logits: [N, num_actions] - action logits for each agent
            intention_logits: [N, num_actions] - intention logits for each agent
            values: [N, 1] - individual value predictions
        """
        # Obstacle context for each agent [N, hidden_dim]
        obs_emb = self.obstacle_cnn(obstacle_crops)

        # Combine with node features [N, node_input_dim + hidden_dim]
        combined = torch.cat([node_features, obs_emb], dim=-1)
        h = self.node_encoder(combined)  # [N, hidden_dim]

        # Relative edge embeddings [N, N, hidden_dim]
        edge_emb = self.edge_encoder(rel_coords)

        # Message passing
        for layer in self.layers:
            h = layer(h, edge_emb, mask=adj_mask)

        # Output heads (applied row-wise)
        policy_logits = self.policy_head(h)  # [N, num_actions]
        intention_logits = self.intention_head(h)  # [N, num_actions]
        values = self.value_head(h)  # [N, 1]

        return policy_logits, intention_logits, values

    def evaluate_state(
        self,
        state: GridState,
        commitments: Sequence[TrajectoryCommitment | None] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Convenience wrapper for GridState input."""
        node_feats, rel_coords, adj_mask = extract_agent_node_features(
            state, commitments, num_actions=self.num_actions, max_agents=self.max_agents
        )
        obs_crops = extract_local_obstacle_crops(state, radius=self.obs_radius)
        device = next(self.parameters()).device
        return self.forward(
            node_feats.to(device),
            rel_coords.to(device),
            obs_crops.to(device),
            adj_mask.to(device) if adj_mask is not None else None,
        )
