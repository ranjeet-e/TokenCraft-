"""Dataset utilities for next-token language modeling."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.utils.data import Dataset

__all__ = ["TextDataset"]


class TextDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Sliding-window dataset producing ``(input_ids, target_ids)`` pairs.

    For each starting index ``i``, ``input_ids`` is ``token_ids[i : i + context_length]``
    and ``target_ids`` is ``token_ids[i + 1 : i + context_length + 1]``.

    Args:
        token_ids: Sequence of integer token IDs.
        context_length: Number of tokens per training window.

    Raises:
        ValueError: If ``context_length <= 0``.
    """

    def __init__(self, token_ids: Sequence[int], context_length: int) -> None:
        if context_length <= 0:
            raise ValueError(
                f"context_length must be positive, got {context_length}."
            )
        self.token_ids = list(token_ids)
        self.context_length = context_length

    def __len__(self) -> int:
        return max(0, len(self.token_ids) - self.context_length)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        input_ids = self.token_ids[index : index + self.context_length]
        target_ids = self.token_ids[index + 1 : index + self.context_length + 1]
        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(target_ids, dtype=torch.long),
        )
