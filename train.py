"""Example training script for TokenCraft on data/data.txt."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from tokencraft import GPT, TextDataset, Tokenizer

PROJECT_ROOT = Path(__file__).resolve().parent

CONTEXT_LENGTH = 5
BATCH_SIZE = 2
EPOCHS = 100
LEARNING_RATE = 1e-3

EMBEDDING_DIM = 32
NUM_HEADS = 4
HIDDEN_DIM = 128
NUM_LAYERS = 2


def select_device() -> torch.device:
    """Select MPS, CUDA, or CPU automatically."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main() -> None:
    """Train a small GPT model on data/data.txt and save a checkpoint."""
    torch.manual_seed(42)
    device = select_device()
    print("Using device:", device)

    data_path = PROJECT_ROOT / "data" / "data.txt"
    text = data_path.read_text(encoding="utf-8")

    tokenizer = Tokenizer().fit(text)
    token_ids = tokenizer.encode(text)
    vocab_size = tokenizer.vocab_size

    print("Vocabulary size:", vocab_size)
    print("Total tokens:", len(token_ids))

    dataset = TextDataset(token_ids=token_ids, context_length=CONTEXT_LENGTH)
    if len(dataset) == 0:
        raise ValueError(
            "Dataset is too small for this context length. "
            "Add more text or reduce CONTEXT_LENGTH."
        )

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = GPT(
        vocab_size=vocab_size,
        context_length=CONTEXT_LENGTH,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0.0
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(
                logits.reshape(-1, vocab_size),
                targets.reshape(-1),
            )
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        average_loss = total_loss / len(loader)
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch + 1}/{EPOCHS}] Loss: {average_loss:.4f}")

    checkpoint_path = PROJECT_ROOT / "tokencraft_model.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocab": tokenizer.vocab,
            "config": {
                "vocab_size": vocab_size,
                "context_length": CONTEXT_LENGTH,
                "embedding_dim": EMBEDDING_DIM,
                "num_heads": NUM_HEADS,
                "hidden_dim": HIDDEN_DIM,
                "num_layers": NUM_LAYERS,
            },
        },
        checkpoint_path,
    )
    print("Training complete! Model saved to:", checkpoint_path)


if __name__ == "__main__":
    main()
