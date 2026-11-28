"""Multi-head causal self-attention module."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

__all__ = ["MultiHeadAttention"]


class MultiHeadAttention(nn.Module):
    """Multi-head scaled dot-product causal self-attention.

    Projects input ``x`` of shape ``(B, T, C)`` into ``num_heads`` parallel
    heads of dimension ``head_dim = C // num_heads``, applies causal masked
    attention per head, concatenates the heads back to ``(B, T, C)``, and
    applies a learned output linear projection.

    Args:
        embedding_dim: Model embedding dimension ``C``.
        num_heads: Number of parallel attention heads ``H``. Must divide ``C``.
        dropout: Dropout probability applied to attention weights.

    Shapes:
        - Input ``x``: ``(B, T, C)``.
        - ``Q, K, V`` after head split: ``(B, H, T, head_dim)``.
        - Attention scores & weights: ``(B, H, T, T)``.
        - Output: ``(B, T, C)``.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError(
                f"embedding_dim must be positive, got {embedding_dim}."
            )
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}.")
        if embedding_dim % num_heads != 0:
            raise ValueError(
                f"embedding_dim ({embedding_dim}) must be divisible by "
                f"num_heads ({num_heads})."
            )

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)
        self.output_projection = nn.Linear(embedding_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply multi-head causal self-attention to ``x``."""
        batch_size, sequence_length, _ = x.shape

        q = (
            self.query(x)
            .view(batch_size, sequence_length, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.key(x)
            .view(batch_size, sequence_length, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.value(x)
            .view(batch_size, sequence_length, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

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

        output = torch.matmul(attention_weights, v)
        output = (
            output.transpose(1, 2)
            .contiguous()
            .view(batch_size, sequence_length, self.embedding_dim)
        )
        return self.output_projection(output)
