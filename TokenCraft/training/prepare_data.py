"""Inspect tokenized input/target pairs from data/data.txt."""

from __future__ import annotations

from pathlib import Path

import torch

from tokencraft import Tokenizer


def main() -> None:
    """Load data/data.txt, fit Tokenizer, and print shifted IDs."""
    data_path = Path(__file__).resolve().parent.parent / "data" / "data.txt"
    text = data_path.read_text(encoding="utf-8")

    tokenizer = Tokenizer().fit(text)
    token_ids = tokenizer.encode(text)

    input_ids = torch.tensor(token_ids[:-1], dtype=torch.long)
    target_ids = torch.tensor(token_ids[1:], dtype=torch.long)

    print("Vocabulary:", tokenizer.vocab)
    print("Token IDs:", token_ids)
    print("Input IDs:", input_ids)
    print("Target IDs:", target_ids)


if __name__ == "__main__":
    main()
