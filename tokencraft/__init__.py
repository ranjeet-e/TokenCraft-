"""TokenCraft: an educational decoder-only GPT language model in PyTorch."""

from .dataset import TextDataset
from .model import (
    GPT,
    FeedForward,
    InputEmbedding,
    MultiHeadAttention,
    PositionalEmbedding,
    SelfAttention,
    TokenEmbedding,
    TransformerBlock,
)
from .tokenizer import Tokenizer

__version__ = "0.2.1"

__all__ = [
    "__version__",
    "Tokenizer",
    "TextDataset",
    "GPT",
    "TokenEmbedding",
    "PositionalEmbedding",
    "InputEmbedding",
    "SelfAttention",
    "MultiHeadAttention",
    "FeedForward",
    "TransformerBlock",
]
