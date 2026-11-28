"""Single-head causal self-attention module."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

__all__ = ["SelfAttention"]


class SelfAttention(nn.Module):
    """Single-head scaled dot-product causal self-attention.

    Computes Query (Q), Key (K), and Value (V) projections, scales dot-product
    scores by ``1 / sqrt(embedding_dim)``, applies an upper-triangular causal
    mask so position ``t`` cannot attend to positions ``> t``, and aggregates
    values with softmax weights.

    Args:
        embedding_dim: Input and output feature dimension ``C``.
        dropout: Dropout probability applied to attention weights.

    Shapes:
        - Input ``x``: ``(B, T, C)``.
        - Output: ``(B, T, C)``.
    """

    def __init__(self, embedding_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError(
                f"embedding_dim must be positive, got {embedding_dim}."
            )

        self.embedding_dim = embedding_dim
        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply single-head causal self-attention to ``x``."""
        sequence_length = x.shape[1]

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale

        mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                device=x.device,
                dtype=torch.bool,
            ),
            diagonal=1,
        )
        scores = scores.masked_fill(mask, float("-inf"))

        attention_weights = torch.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        return torch.matmul(attention_weights, v)
