"""Decoder-only GPT language model."""

from __future__ import annotations

import torch
import torch.nn as nn

from .input_embedding import InputEmbedding
from .transformer_block import TransformerBlock

__all__ = ["GPT"]


class GPT(nn.Module):
    """Educational decoder-only GPT language model.

    Architecture:
        ``InputEmbedding -> N x TransformerBlock -> LayerNorm -> Linear LM Head``

    Args:
        vocab_size: Number of tokens in the vocabulary.
        context_length: Maximum context window length ``T_max``.
        embedding_dim: Embedding dimension ``C``.
        num_heads: Number of attention heads ``H`` per transformer block.
        hidden_dim: Hidden dimension of each feed-forward network.
        num_layers: Number of stacked ``TransformerBlock`` layers ``N``.
        dropout: Dropout probability used in embeddings and transformer blocks.

    Shapes:
        - Input ``token_ids``: ``(B, T)`` of dtype ``torch.long`` with ``1 <= T <= context_length``.
        - Output ``logits``: ``(B, T, vocab_size)``.
    """

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        embedding_dim: int,
        num_heads: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}.")

        self.vocab_size = vocab_size
        self.context_length = context_length
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = InputEmbedding(
            vocab_size=vocab_size,
            context_length=context_length,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )
        self.transformer_blocks = nn.Sequential(
            *[
                TransformerBlock(
                    embedding_dim=embedding_dim,
                    num_heads=num_heads,
                    hidden_dim=hidden_dim,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(embedding_dim)
        self.output_head = nn.Linear(embedding_dim, vocab_size, bias=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Compute next-token logits for every position in ``token_ids``.

        Args:
            token_ids: Integer tensor of shape ``(B, T)``.

        Returns:
            Unnormalized vocabulary logits of shape ``(B, T, vocab_size)``.

        Raises:
            ValueError: If ``token_ids`` is not 2D or ``T > context_length``.
        """
        if token_ids.ndim != 2:
            raise ValueError(
                f"Expected 2D token_ids of shape (B, T), got shape {tuple(token_ids.shape)}."
            )
        if token_ids.shape[1] > self.context_length:
            raise ValueError(
                f"Sequence length ({token_ids.shape[1]}) exceeds "
                f"context_length ({self.context_length})."
            )

        x = self.embedding(token_ids)
        x = self.transformer_blocks(x)
        x = self.final_norm(x)
        return self.output_head(x)

    @torch.no_grad()
    def generate(
        self,
        token_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Autoregressively sample ``max_new_tokens`` tokens given a prompt.

        Args:
            token_ids: Prompt token IDs of shape ``(B, T)``.
            max_new_tokens: Number of new tokens to append.
            temperature: Sampling temperature. ``0.0`` selects greedy argmax;
                values ``< 1.0`` sharpen the distribution; values ``> 1.0``
                increase randomness.
            top_k: Optional integer restricting sampling to the ``top_k``
                highest-scoring tokens at each step.

        Returns:
            Tensor of shape ``(B, T + max_new_tokens)`` containing the prompt
            followed by the generated token IDs.

        Raises:
            ValueError: If ``max_new_tokens < 0``, ``temperature < 0``, or
                ``top_k <= 0``.
        """
        if max_new_tokens < 0:
            raise ValueError(
                f"max_new_tokens must be non-negative, got {max_new_tokens}."
            )
        if temperature < 0.0:
            raise ValueError(
                f"temperature must be non-negative, got {temperature}."
            )
        if top_k is not None and top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}.")
        if token_ids.ndim != 2:
            raise ValueError(
                f"Expected 2D token_ids of shape (B, T), got shape {tuple(token_ids.shape)}."
            )

        was_training = self.training
        self.eval()
        generated = token_ids

        try:
            for _ in range(max_new_tokens):
                context = generated[:, -self.context_length :]
                logits = self(context)[:, -1, :]

                if top_k is not None:
                    k = min(top_k, logits.size(-1))
                    values, _ = torch.topk(logits, k)
                    logits = logits.masked_fill(
                        logits < values[:, [-1]],
                        float("-inf"),
                    )

                if temperature == 0.0:
                    next_token = torch.argmax(logits, dim=-1, keepdim=True)
                else:
                    probs = torch.softmax(logits / temperature, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                generated = torch.cat([generated, next_token], dim=1)
        finally:
            self.train(was_training)

        return generated
