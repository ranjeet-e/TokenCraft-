"""Unit tests for tokencraft.Tokenizer."""

import unittest

from tokencraft import Tokenizer


class TestTokenizer(unittest.TestCase):
    """Tests for whitespace tokenization, round-trips, and error handling."""

    def test_fit_encode_decode_round_trip(self) -> None:
        text = "the model learns from text"
        tokenizer = Tokenizer().fit(text)

        ids = tokenizer.encode(text)
        self.assertEqual(len(ids), 5)
        self.assertEqual(tokenizer.decode(ids), text)
        self.assertIn("<UNK>", tokenizer.vocab)
        self.assertEqual(tokenizer.vocab_size, len(tokenizer.vocab))

    def test_unknown_token_mapping(self) -> None:
        tokenizer = Tokenizer().fit("alpha beta")
        ids = tokenizer.encode("alpha gamma beta")
        unk_id = tokenizer.vocab["<UNK>"]
        self.assertEqual(ids[1], unk_id)
        self.assertEqual(tokenizer.decode(ids), "alpha <UNK> beta")

    def test_encode_decode_before_fit_raises(self) -> None:
        tokenizer = Tokenizer()
        with self.assertRaises(RuntimeError):
            tokenizer.encode("hello")
        with self.assertRaises(RuntimeError):
            tokenizer.decode([0])

    def test_from_vocab_round_trip(self) -> None:
        original = Tokenizer().fit("one two three")
        restored = Tokenizer.from_vocab(original.vocab)
        self.assertEqual(
            restored.encode("three one"),
            original.encode("three one"),
        )
        self.assertEqual(restored.decode([0, 2]), "one three")

    def test_from_vocab_missing_unk_raises(self) -> None:
        with self.assertRaises(ValueError):
            Tokenizer.from_vocab({"hello": 0})


if __name__ == "__main__":
    unittest.main()
