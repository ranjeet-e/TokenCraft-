"""Combined token and positional input embedding layer."""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["InputEmbedding"]


class InputEmbedding(nn.Module):
    """Sum of learned token embeddings and learned positional embeddings.

    Args:
        vocab_size: Number of distinct tokens in the vocabulary.
        context_length: Maximum supported sequence length.
        embedding_dim: Dimensionality ``C`` of each embedding vector.
        dropout: Dropout probability applied to the summed embeddings.

    Shapes:
        - Input ``token_ids``: ``(B, T)`` of dtype ``torch.long`` with ``T <= context_length``.
        - Output: ``(B, T, C)``.
    """

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        embedding_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}.")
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
        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
        )
        self.position_embedding = nn.Embedding(
            num_embeddings=context_length,
            embedding_dim=embedding_dim,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Compute ``dropout(token_embedding(token_ids) + position_embedding(0..T-1))``."""
        sequence_length = token_ids.shape[1]
        if sequence_length > self.context_length:
            raise ValueError(
                f"Sequence length ({sequence_length}) exceeds "
                f"context_length ({self.context_length})."
            )

        positions = torch.arange(sequence_length, device=token_ids.device)
        token_vectors = self.token_embedding(token_ids)
        position_vectors = self.position_embedding(positions)
        return self.dropout(token_vectors + position_vectors)
