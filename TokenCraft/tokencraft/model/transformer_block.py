"""Single decoder-only transformer block with Post-LN residual connections."""

from __future__ import annotations

import torch
import torch.nn as nn

from .feed_forward import FeedForward
from .multi_head_attention import MultiHeadAttention

__all__ = ["TransformerBlock"]


class TransformerBlock(nn.Module):
    """Decoder-only transformer block combining causal MHA and an FFN.

    Uses Post-LN residual connections:
        1. ``x = norm1(x + dropout(attention(x)))``
        2. ``x = norm2(x + dropout(feed_forward(x)))``

    Args:
        embedding_dim: Model embedding dimension ``C``.
        num_heads: Number of parallel attention heads ``H``.
        hidden_dim: Intermediate dimension of the feed-forward network.
        dropout: Dropout probability applied to attention and FFN outputs.

    Shapes:
        - Input ``x``: ``(B, T, C)``.
        - Output: ``(B, T, C)``.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        hidden_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.attention = MultiHeadAttention(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.feed_forward = FeedForward(
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
        )
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run causal self-attention and feed-forward sublayers with residuals."""
        attention_output = self.attention(x)
        x = self.norm1(x + self.dropout(attention_output))

        feed_forward_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(feed_forward_output))
        return x
