"""Unit tests for TokenCraft model components, causal masking, and generation."""

import unittest

import torch

import tokencraft
from tokencraft import (
    GPT,
    MultiHeadAttention,
    SelfAttention,
    Tokenizer,
)


class TestModel(unittest.TestCase):
    """Tests for shapes, causal masking, validation, and autoregressive generation."""

    def setUp(self) -> None:
        torch.manual_seed(0)

    def test_gpt_forward_shape(self) -> None:
        model = GPT(
            vocab_size=25,
            context_length=8,
            embedding_dim=16,
            num_heads=4,
            hidden_dim=32,
            num_layers=2,
        )
        tokens = torch.randint(0, 25, (3, 6))
        logits = model(tokens)
        self.assertEqual(logits.shape, (3, 6, 25))

    def test_causal_masking_no_future_leakage(self) -> None:
        """Changing tokens at positions > t must not affect outputs at <= t."""
        model = GPT(
            vocab_size=20,
            context_length=8,
            embedding_dim=16,
            num_heads=4,
            hidden_dim=32,
            num_layers=2,
            dropout=0.0,
        )
        model.eval()

        seq_a = torch.tensor([[1, 2, 3, 4, 5, 6]])
        seq_b = torch.tensor([[1, 2, 3, 19, 18, 17]])

        with torch.no_grad():
            logits_a = model(seq_a)
            logits_b = model(seq_b)

        # Positions 0, 1, 2 are identical in both sequences; future tokens differ.
        self.assertTrue(
            torch.allclose(logits_a[:, :3, :], logits_b[:, :3, :], atol=1e-6)
        )
        # Position 3+ should differ.
        self.assertFalse(
            torch.allclose(logits_a[:, 3:, :], logits_b[:, 3:, :], atol=1e-6)
        )

    def test_attention_modules_causal_masking(self) -> None:
        x_a = torch.randn(1, 5, 16)
        x_b = x_a.clone()
        x_b[:, 3:, :] += 5.0

        for attn in (SelfAttention(16), MultiHeadAttention(16, num_heads=4)):
            attn.eval()
            with torch.no_grad():
                out_a = attn(x_a)
                out_b = attn(x_b)
            self.assertTrue(
                torch.allclose(out_a[:, :3, :], out_b[:, :3, :], atol=1e-6)
            )

    def test_generate_shape_and_context_cropping(self) -> None:
        model = GPT(
            vocab_size=15,
            context_length=4,
            embedding_dim=16,
            num_heads=4,
            hidden_dim=32,
            num_layers=1,
        )
        prompt = torch.tensor([[1, 2, 3]])
        out = model.generate(prompt, max_new_tokens=5, temperature=0.8, top_k=5)
        self.assertEqual(out.shape, (1, 8))
        self.assertTrue(torch.equal(out[:, :3], prompt))

    def test_generate_greedy_deterministic(self) -> None:
        model = GPT(
            vocab_size=12,
            context_length=6,
            embedding_dim=16,
            num_heads=4,
            hidden_dim=32,
            num_layers=1,
        )
        prompt = torch.tensor([[2, 4]])
        out1 = model.generate(prompt, max_new_tokens=4, temperature=0.0)
        out2 = model.generate(prompt, max_new_tokens=4, temperature=0.0)
        self.assertTrue(torch.equal(out1, out2))

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            GPT(
                vocab_size=10,
                context_length=4,
                embedding_dim=15,
                num_heads=4,
                hidden_dim=32,
                num_layers=1,
            )

        model = GPT(
            vocab_size=10,
            context_length=4,
            embedding_dim=16,
            num_heads=4,
            hidden_dim=32,
            num_layers=1,
        )
        with self.assertRaises(ValueError):
            model(torch.randint(0, 10, (1, 5)))
        with self.assertRaises(ValueError):
            model(torch.randint(0, 10, (5,)))

    def test_public_exports_and_docstrings(self) -> None:
        self.assertIn("GPT", tokencraft.__all__)
        self.assertIn("Tokenizer", tokencraft.__all__)
        self.assertIsNotNone(GPT.__doc__)
        self.assertIsNotNone(Tokenizer.__doc__)


if __name__ == "__main__":
    unittest.main()
