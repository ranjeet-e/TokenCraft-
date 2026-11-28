"""Smoke tests for TextDataset and next-token training convergence."""

import unittest

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from tokencraft import GPT, TextDataset, Tokenizer


class TestTrainingSmoke(unittest.TestCase):
    """Verify dataset alignment and loss decrease on a tiny synthetic corpus."""

    def test_dataset_shifted_targets(self) -> None:
        dataset = TextDataset(token_ids=[10, 11, 12, 13, 14], context_length=3)
        self.assertEqual(len(dataset), 2)
        x0, y0 = dataset[0]
        self.assertTrue(torch.equal(x0, torch.tensor([10, 11, 12])))
        self.assertTrue(torch.equal(y0, torch.tensor([11, 12, 13])))

    def test_training_loss_decreases(self) -> None:
        torch.manual_seed(42)
        corpus = (
            "the model learns patterns from text "
            "the model predicts the next token "
        ) * 6

        tokenizer = Tokenizer().fit(corpus)
        token_ids = tokenizer.encode(corpus)
        dataset = TextDataset(token_ids=token_ids, context_length=4)
        loader = DataLoader(dataset, batch_size=4, shuffle=True)

        model = GPT(
            vocab_size=tokenizer.vocab_size,
            context_length=4,
            embedding_dim=16,
            num_heads=4,
            hidden_dim=32,
            num_layers=1,
            dropout=0.0,
        )
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)

        losses: list[float] = []
        model.train()
        for _ in range(25):
            epoch_loss = 0.0
            for inputs, targets in loader:
                optimizer.zero_grad()
                logits = model(inputs)
                loss = criterion(
                    logits.reshape(-1, tokenizer.vocab_size),
                    targets.reshape(-1),
                )
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            losses.append(epoch_loss / len(loader))

        self.assertLess(losses[-1], losses[0] * 0.5)

        prompt_ids = torch.tensor([tokenizer.encode("the model")], dtype=torch.long)
        generated = model.generate(prompt_ids, max_new_tokens=3, temperature=0.0)
        decoded = tokenizer.decode(generated[0].tolist())
        self.assertTrue(decoded.startswith("the model"))


if __name__ == "__main__":
    unittest.main()
