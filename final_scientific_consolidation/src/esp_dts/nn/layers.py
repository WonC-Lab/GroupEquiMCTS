"""Permutation-equivariant neural network layers.

Implements graph attention and message-passing layers where row permutations
commute exactly through all operations (Lemma 1).
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import math
import torch
import torch.nn as nn
from torch import Tensor


class RelativePositionalEncoder(nn.Module):
    """Encodes 2D relative coordinate offsets into continuous edge embeddings."""

    def __init__(self, output_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, rel_coords: Tensor) -> Tensor:
        # rel_coords: [N, N, 2] -> [N, N, output_dim]
        return self.mlp(rel_coords)


class EquivariantGraphAttentionLayer(nn.Module):
    """Permutation-equivariant multi-head graph self-attention layer."""

    def __init__(self, hidden_dim: int, num_heads: int = 4):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.edge_proj = nn.Linear(hidden_dim, num_heads)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.GELU(),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )

    def forward(self, h: Tensor, edge_emb: Tensor, mask: Tensor | None = None) -> Tensor:
        """Forward pass.
        
        Args:
            h: Node embeddings of shape [N, hidden_dim].
            edge_emb: Edge embeddings of shape [N, N, hidden_dim].
            mask: Optional boolean attention mask [N, N].
            
        Returns:
            Updated node embeddings of shape [N, hidden_dim].
        """
        n = h.shape[0]
        h_norm = self.norm1(h)

        q = self.q_proj(h_norm).view(n, self.num_heads, self.head_dim).transpose(0, 1)  # [heads, N, d_k]
        k = self.k_proj(h_norm).view(n, self.num_heads, self.head_dim).transpose(0, 1)  # [heads, N, d_k]
        v = self.v_proj(h_norm).view(n, self.num_heads, self.head_dim).transpose(0, 1)  # [heads, N, d_k]

        # Scaled dot-product attention [heads, N, N]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Add relative positional edge bias [heads, N, N]
        edge_bias = self.edge_proj(edge_emb).permute(2, 0, 1)  # [num_heads, N, N]
        scores = scores + edge_bias

        if mask is not None:
            mask_expanded = mask.unsqueeze(0).expand(self.num_heads, -1, -1)
            scores = scores.masked_fill(~mask_expanded, -1e9)

        attn_weights = torch.softmax(scores, dim=-1)  # [heads, N, N]
        out = torch.matmul(attn_weights, v)  # [heads, N, d_k]

        # Concatenate heads and project [N, hidden_dim]
        out = out.transpose(0, 1).contiguous().view(n, self.hidden_dim)
        out = self.out_proj(out)

        # Residual connection 1
        h = h + out

        # Residual connection 2 with row-wise FFN
        h = h + self.ffn(self.norm2(h))
        return h
