# Changelog

All notable changes to `tokencraft-gpt` are documented in this file.

## [0.2.1] - 2026-11-28

### Fixed
- Updated architecture diagram links in `README.md` to absolute `raw.githubusercontent.com` URLs so images render on PyPI.
- Added project Homepage and Repository URLs in `pyproject.toml`.

## [0.2.0] - 2026-11-28

### Added
- `GPT.generate(token_ids, max_new_tokens, temperature=1.0, top_k=None)` for autoregressive text generation with context cropping, greedy decoding (`temperature=0.0`), temperature scaling, and `top_k` filtering.
- `tokencraft.dataset.TextDataset` exported directly from `tokencraft`.
- `Tokenizer.vocab_size` property and `Tokenizer.from_vocab(vocab, unknown_token="<UNK>")` classmethod for checkpoint restoration.
- Full type annotations, `__all__` exports, and `Args`/`Returns`/`Shapes` docstrings across all `tokencraft` modules.
- Input validation in `Tokenizer`, `PositionalEmbedding`, `InputEmbedding`, `MultiHeadAttention`, `FeedForward`, `TextDataset`, and `GPT`.
- Publication-grade architecture diagrams in `assets/`.
- Unit and smoke tests in `tests/` covering tokenization, causal masking, tensor shapes, training convergence, and autoregressive generation.

### Fixed
- Synchronized `__version__` in `tokencraft/__init__.py` with `pyproject.toml`.
- Fixed `Tokenizer.encode()` / `Tokenizer.decode()` raising opaque `KeyError` when called before `fit()`.
- Updated `train.py` and `training/` scripts to import from `tokencraft` instead of stale root-level duplicates.
- Removed corrupted/duplicate root-level `model/`, `tokenizer.py`, and empty placeholder directories.

## [0.1.1] - 2025-11-01

- Initial PyPI release of `tokencraft-gpt`.
