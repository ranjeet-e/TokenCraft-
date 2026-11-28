"""Simple whitespace tokenizer for educational GPT experiments."""

from __future__ import annotations

from collections.abc import Sequence

__all__ = ["Tokenizer"]


class Tokenizer:
    """Whitespace-based word tokenizer with an explicit unknown token.

    Maps whitespace-delimited tokens to contiguous integer IDs and back.
    Intended for transparent, small-scale educational experiments rather than
    subword BPE production tokenization.

    Args:
        unknown_token: Token string used for out-of-vocabulary words.
    """

    def __init__(self, unknown_token: str = "<UNK>") -> None:
        self.unknown_token: str = unknown_token
        self.vocab: dict[str, int] = {}
        self.reverse_vocab: dict[int, str] = {}

    @property
    def vocab_size(self) -> int:
        """Return the number of tokens in the fitted vocabulary."""
        return len(self.vocab)

    def fit(self, text: str) -> Tokenizer:
        """Build the token-to-ID vocabulary from a training corpus.

        Args:
            text: Raw training text to split on whitespace.

        Returns:
            The fitted ``Tokenizer`` instance (for method chaining).
        """
        tokens = text.split()
        unique_tokens = dict.fromkeys(tokens)

        self.vocab = {token: idx for idx, token in enumerate(unique_tokens)}
        if self.unknown_token not in self.vocab:
            self.vocab[self.unknown_token] = len(self.vocab)

        self.reverse_vocab = {idx: token for token, idx in self.vocab.items()}
        return self

    @classmethod
    def from_vocab(
        cls,
        vocab: dict[str, int],
        unknown_token: str = "<UNK>",
    ) -> Tokenizer:
        """Reconstruct a ``Tokenizer`` from an existing vocabulary mapping.

        Args:
            vocab: Mapping from token strings to integer IDs.
            unknown_token: Unknown token string present in ``vocab``.

        Returns:
            A ready-to-use ``Tokenizer`` instance.

        Raises:
            ValueError: If ``unknown_token`` is missing from ``vocab``.
        """
        if unknown_token not in vocab:
            raise ValueError(
                f"unknown_token {unknown_token!r} must exist in vocab."
            )
        tokenizer = cls(unknown_token=unknown_token)
        tokenizer.vocab = dict(vocab)
        tokenizer.reverse_vocab = {idx: token for token, idx in vocab.items()}
        return tokenizer

    def encode(self, text: str) -> list[int]:
        """Convert text into a list of integer token IDs.

        Args:
            text: Input string to tokenize on whitespace.

        Returns:
            List of integer token IDs. Unknown tokens map to ``unknown_token``.

        Raises:
            RuntimeError: If the tokenizer has not been fitted yet.
        """
        if not self.vocab:
            raise RuntimeError(
                "Tokenizer must be fitted before calling encode(). "
                "Call fit(text) or Tokenizer.from_vocab(vocab) first."
            )
        unk_id = self.vocab[self.unknown_token]
        return [self.vocab.get(token, unk_id) for token in text.split()]

    def decode(self, token_ids: Sequence[int]) -> str:
        """Convert a sequence of token IDs back into a whitespace-joined string.

        Args:
            token_ids: Sequence of integer token IDs.

        Returns:
            Decoded string with tokens joined by single spaces.

        Raises:
            RuntimeError: If the tokenizer has not been fitted yet.
        """
        if not self.vocab:
            raise RuntimeError(
                "Tokenizer must be fitted before calling decode(). "
                "Call fit(text) or Tokenizer.from_vocab(vocab) first."
            )
        if not self.reverse_vocab:
            self.reverse_vocab = {
                idx: token for token, idx in self.vocab.items()
            }
        tokens = [
            self.reverse_vocab.get(int(token_id), self.unknown_token)
            for token_id in token_ids
        ]
        return " ".join(tokens)
