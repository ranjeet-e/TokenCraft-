"""Learned absolute positional embedding layer."""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["PositionalEmbedding"]


class PositionalEmbedding(nn.Module):
    """Learned positional lookup table for sequence indices ``0 .. T - 1``.

    Args:
        context_length: Maximum supported sequence length.
        embedding_dim: Dimensionality ``C`` of each positional vector.

    Shapes:
        - Input ``token_ids``: ``(B, T)`` where ``T <= context_length``.
        - Output: ``(T, C)`` broadcastable across the batch dimension ``B``.
    """

    def __init__(self, context_length: int, embedding_dim: int) -> None:
        super().__init__()
        if context_length <= 0:
            raise ValueError(
                f"context_length must be positive, got {context_length}."
            )
        if embedding_dim <= 0:
            raise ValueError(
                f"embedding_dim must be positive, got {embedding_dim}."
            )

        self.context_length = context_length
        self.embedding_dim = embedding_dim
        self.position_embedding = nn.Embedding(
            num_embeddings=context_length,
            embedding_dim=embedding_dim,
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return positional embeddings for sequence positions ``0 .. T - 1``."""
        sequence_length = token_ids.shape[1]
        if sequence_length > self.context_length:
            raise ValueError(
                f"Sequence length ({sequence_length}) exceeds "
                f"context_length ({self.context_length})."
            )

        positions = torch.arange(sequence_length, device=token_ids.device)
        return self.position_embedding(positions)
