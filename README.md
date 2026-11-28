# TokenCraft

**Learn how decoder-only GPT language models work from scratch — every tensor shape, attention mask, and training step in clean PyTorch.**

```bash
pip install tokencraft-gpt
```

> **What TokenCraft is (and is NOT):**
> `tokencraft-gpt` (import name: `tokencraft`) is a compact, transparent **educational** GPT implementation designed to help you read, trace, train, and inspect every component of a decoder-only transformer. It is **not** a pretrained frontier model or production chatbot, and it does not download external weights.

---

## Quickstart: Train, Save, Load, and Generate

The snippet below runs end-to-end with zero external files: it fits `Tokenizer`, builds shifted next-token pairs with `TextDataset`, trains a small `GPT` model, saves a checkpoint, reloads it, and generates text with `GPT.generate(...)`.

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import tokencraft
from tokencraft import GPT, TextDataset, Tokenizer

print("TokenCraft version:", tokencraft.__version__)

# 1. Prepare a small corpus and fit the whitespace tokenizer
corpus = (
    "a language model learns patterns from text "
    "a transformer uses causal attention to predict the next token "
) * 10

tokenizer = Tokenizer().fit(corpus)
token_ids = tokenizer.encode(corpus)

# 2. Build sliding-window (input, target) pairs
context_length = 6
dataset = TextDataset(token_ids=token_ids, context_length=context_length)
loader = DataLoader(dataset, batch_size=4, shuffle=True)

# 3. Initialize a compact GPT model
config = {
    "vocab_size": tokenizer.vocab_size,
    "context_length": context_length,
    "embedding_dim": 32,
    "num_heads": 4,
    "hidden_dim": 128,
    "num_layers": 2,
    "dropout": 0.1,
}
model = GPT(**config)

# 4. Train with next-token cross-entropy loss
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

model.train()
for epoch in range(40):
    for inputs, targets in loader:
        optimizer.zero_grad()
        logits = model(inputs)  # (B, T, vocab_size)
        loss = criterion(logits.reshape(-1, tokenizer.vocab_size), targets.reshape(-1))
        loss.backward()
        optimizer.step()

# 5. Save checkpoint
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "vocab": tokenizer.vocab,
        "config": config,
    },
    "tokencraft_model.pth",
)

# 6. Reload checkpoint and generate text autoregressively
ckpt = torch.load("tokencraft_model.pth", map_location="cpu")
loaded_tokenizer = Tokenizer.from_vocab(ckpt["vocab"])
loaded_model = GPT(**ckpt["config"])
loaded_model.load_state_dict(ckpt["model_state_dict"])

prompt = torch.tensor([loaded_tokenizer.encode("a language model")], dtype=torch.long)
generated_ids = loaded_model.generate(
    prompt,
    max_new_tokens=6,
    temperature=0.8,
    top_k=5,
)
print(loaded_tokenizer.decode(generated_ids[0].tolist()))
```

You can also inspect any class interactively:

```python
help(GPT)
help(Tokenizer)
```

---

## Visual Architecture & Mechanism Breakdown

### 1. End-to-End Decoder-Only GPT Dataflow

![TokenCraft decoder-only GPT architecture](https://raw.githubusercontent.com/ranjeet-e/TokenCraft-/main/assets/gpt-architecture.png)

**What to look for:**
- **Input:** Integer token IDs of shape `(B, T)` where `B` is batch size and `T <= context_length`.
- **Embeddings:** `InputEmbedding` sums learned token vectors and learned position vectors (`0 .. T - 1`) into `(B, T, C)`.
- **Transformer Stack:** `N` sequential `TransformerBlock` layers refine representations while preserving shape `(B, T, C)`.
- **Output Head:** `final_norm` (`LayerNorm`) followed by `output_head` (`Linear(C -> V, bias=False)`) projects each position to vocabulary logits `(B, T, V)`.
- **Two Modes:** During training, `CrossEntropyLoss` scores all `T` positions against targets shifted by `+1`. During inference (`GPT.generate`), only the last-step logits `[:, -1, :]` are sampled and appended back into the loop.

---

### 2. Causal Self-Attention Mask & Q, K, V Dimensions

![Causal self-attention mask and QKV dimensions](https://raw.githubusercontent.com/ranjeet-e/TokenCraft-/main/assets/causal-mask-qkv.png)

**What to look for:**
- **Left (Causal Mask):** Position `t` can attend to `0 .. t` (green) and is blocked from future positions `> t` (gray) by setting pre-softmax scores to `-inf` using `torch.triu(..., diagonal=1)`. After `softmax`, blocked positions receive weight `0.0`.
- **Right (Per-Head Shapes):** Each head operates on `d_k = C / H`. Computing `Q @ K^T / sqrt(d_k)` produces a `(B, H, T, T)` score matrix, which softmax turns into attention weights that combine `V` back into `(B, H, T, d_k)`.

---

### 3. Multi-Head Causal Self-Attention

![Multi-head causal self-attention](https://raw.githubusercontent.com/ranjeet-e/TokenCraft-/main/assets/multi-head-attention.png)

**What to look for:**
- `MultiHeadAttention` projects `(B, T, C)` into `Q`, `K`, `V`, reshapes them into `H` parallel heads `(B, H, T, d_k)` (requiring `embedding_dim % num_heads == 0`), applies causal attention independently per head, concatenates heads back to `(B, T, C)`, and mixes them with `output_projection` (`Linear(C -> C)`).

---

### 4. Single Transformer Block (Post-LN Residual Stream)

![Transformer block Post-LN residual architecture](https://raw.githubusercontent.com/ranjeet-e/TokenCraft-/main/assets/transformer-block.png)

**What to look for:**
- `TransformerBlock` uses **Post-LN** residual connections:
  1. `x1 = norm1(x + dropout(attention(x)))`
  2. `x2 = norm2(x1 + dropout(feed_forward(x1)))`
- `FeedForward` applies `Linear(C -> hidden_dim) -> GELU -> Linear(hidden_dim -> C)` independently to each token position.

---

## Step-by-Step Tensor-Shape Walkthrough

Suppose `B = 2`, `T = 4`, `V = 12`, `C = 16`, `H = 4` (`d_k = 4`), `hidden_dim = 64`, `N = 2`:

| Stage | Operation | Output Shape | Notes |
|---|---|---|---|
| 1. Tokenize | `tokenizer.encode("the model learns fast")` | `[0, 1, 2, 3]` | Mapped via `vocab` (`<UNK>` for OOV) |
| 2. Batch | `TextDataset` + `DataLoader` | `(2, 4)` | `targets` are `inputs` shifted by `+1` |
| 3. Embed | `InputEmbedding(token_ids)` | `(2, 4, 16)` | `token_emb(2, 4, 16) + pos_emb(4, 16)` |
| 4. QKV Split | `view(B, T, H, d_k).transpose(1, 2)` | `(2, 4, 4, 4)` | `4` heads, each with `d_k = 4` |
| 5. Scores | `Q @ K^T / sqrt(4) + mask` | `(2, 4, 4, 4)` | Upper triangle (`j > i`) filled with `-inf` |
| 6. Attention | `softmax(scores, dim=-1) @ V` | `(2, 4, 4, 4)` | Context-weighted values per head |
| 7. Concat & Proj | `transpose(1, 2).view(B, T, C)` + Linear | `(2, 4, 16)` | Restores `(B, T, C)` |
| 8. Block Output | `N x TransformerBlock` + `final_norm` | `(2, 4, 16)` | Shape invariant across all `N` blocks |
| 9. LM Head | `output_head(x)` | `(2, 4, 12)` | Unnormalized logits over `vocab_size = 12` |
| 10. Loss / Sample | `CrossEntropyLoss` or `generate(..., temperature)` | scalar or `(2, 4 + k)` | `temperature=0.0` is greedy; `> 1.0` adds variety |

---

## Module Map

| File | Responsibility |
|---|---|
| [`tokencraft/__init__.py`](tokencraft/__init__.py) | Public package exports (`__all__`) and `__version__` |
| [`tokencraft/tokenizer.py`](tokencraft/tokenizer.py) | `Tokenizer`: whitespace `fit`, `encode`, `decode`, `from_vocab`, and `<UNK>` handling |
| [`tokencraft/dataset.py`](tokencraft/dataset.py) | `TextDataset`: sliding-window `(input_ids, target_ids)` dataset for next-token prediction |
| [`tokencraft/model/__init__.py`](tokencraft/model/__init__.py) | Exports all model building blocks |
| [`tokencraft/model/embedding.py`](tokencraft/model/embedding.py) | `TokenEmbedding`: learned token ID lookup table |
| [`tokencraft/model/positional_embedding.py`](tokencraft/model/positional_embedding.py) | `PositionalEmbedding`: learned position lookup table (`0 .. context_length - 1`) |
| [`tokencraft/model/input_embedding.py`](tokencraft/model/input_embedding.py) | `InputEmbedding`: summed token + positional embeddings with optional dropout |
| [`tokencraft/model/self_attention.py`](tokencraft/model/self_attention.py) | `SelfAttention`: single-head scaled dot-product causal self-attention |
| [`tokencraft/model/multi_head_attention.py`](tokencraft/model/multi_head_attention.py) | `MultiHeadAttention`: multi-head causal self-attention with head splitting and output projection |
| [`tokencraft/model/feed_forward.py`](tokencraft/model/feed_forward.py) | `FeedForward`: 2-layer position-wise MLP (`Linear -> GELU -> Linear`) |
| [`tokencraft/model/transformer_block.py`](tokencraft/model/transformer_block.py) | `TransformerBlock`: Post-LN causal MHA + FeedForward block with residual connections |
| [`tokencraft/model/gpt.py`](tokencraft/model/gpt.py) | `GPT`: full decoder-only model (`forward` and autoregressive `generate`) |

---

## Running Tests & Training Script

```bash
# Run the test suite
python -m unittest discover -s tests -v

# Run the example training script on data/data.txt
python train.py
```

---

## Limitations & Reproducibility

- **Educational scope:** `Tokenizer` splits on whitespace rather than subword BPE; `GPT` uses learned absolute positional embeddings and a fixed `context_length`.
- **Small datasets:** Training on tiny text files (such as `data/data.txt`) demonstrates loss convergence and next-token mechanics, not general language fluency.
- **Reproducibility:** Set `torch.manual_seed(...)` before model initialization and data shuffling, and use `temperature=0.0` in `GPT.generate()` for deterministic greedy decoding.

---

## Author & License

**Author:** Ranjeet Epili  
**License:** MIT
