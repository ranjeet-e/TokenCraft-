"""Position-wise feed-forward network (MLP) used in transformer blocks."""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["FeedForward"]


class FeedForward(nn.Module):
    """Two-layer position-wise feed-forward network with GELU activation.

    Applies ``Linear(C -> hidden_dim) -> GELU -> Linear(hidden_dim -> C)``
    independently to each token position.

    Args:
        embedding_dim: Input and output embedding dimension ``C``.
        hidden_dim: Intermediate expanded dimension (typically ``4 * C``).
        dropout: Optional dropout probability after the final linear layer.

    Shapes:
        - Input ``x``: ``(B, T, C)``.
        - Output: ``(B, T, C)``.
    """

    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError(
                f"embedding_dim must be positive, got {embedding_dim}."
            )
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")

        self.network = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform each token representation independently."""
        return self.network(x)
