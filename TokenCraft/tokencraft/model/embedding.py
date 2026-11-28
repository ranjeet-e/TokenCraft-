"""Token embedding layer mapping integer token IDs to dense vectors."""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["TokenEmbedding"]


class TokenEmbedding(nn.Module):
    """Learned lookup table mapping token IDs to dense embedding vectors.

    Args:
        vocab_size: Number of distinct tokens in the vocabulary.
        embedding_dim: Dimensionality ``C`` of each embedding vector.

    Shapes:
        - Input ``token_ids``: ``(B, T)`` or ``(T,)`` of dtype ``torch.long``.
        - Output: ``(B, T, C)`` or ``(T, C)`` of dtype ``torch.float32``.
    """

    def __init__(self, vocab_size: int, embedding_dim: int) -> None:
        super().__init__()
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}.")
        if embedding_dim <= 0:
            raise ValueError(
                f"embedding_dim must be positive, got {embedding_dim}."
            )

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Look up token embeddings for ``token_ids``."""
        return self.embedding(token_ids)
