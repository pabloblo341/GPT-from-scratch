# 🧠 GPT From Scratch — Character-Level Language Model

A from-scratch implementation of a GPT-style Transformer in PyTorch, built step by step from a simple bigram model up to a multi-head self-attention language model. Trained on a custom text corpus for character-level text generation.

---

## Overview

This project follows the full journey of building a language model from the ground up:

1. **Bigram model** — simplest baseline: predict next character from current one
2. **Self-attention mechanism** — manual implementation of key/query/value attention
3. **Multi-head attention** — parallel attention heads with scaled dot-product
4. **Full Transformer** — stacked decoder blocks with layer norm, dropout, residual connections
5. **RNN baseline** — comparison with a recurrent architecture

The goal is to deeply understand how modern LLMs work by implementing every component manually, without relying on high-level abstractions.

---

## Architecture

**Transformer (GPT-style decoder):**
- Character-level tokenization
- Token + positional embeddings
- `n_layer` stacked decoder blocks, each with:
  - Multi-head causal self-attention (masked)
  - Feed-forward MLP
  - Layer normalization + residual connections
- Linear head → softmax → next character distribution

**Self-attention (single head):**
```
k = Key(x),  q = Query(x),  v = Value(x)
wei = q @ k.T / sqrt(head_size)
wei = masked_fill(tril == 0, -inf)   # causal mask
wei = softmax(wei)
out = wei @ v
```

---

## Hyperparameters

| Parameter | Small config | Full config |
|---|---|---|
| batch_size | 64 | 64 |
| block_size (context) | 64 | 256 |
| n_embd | 128 | 384 |
| n_heads | 4 | 6 |
| n_layer | 4 | 6 |
| dropout | 0.2 | 0.2 |
| learning_rate | 3e-4 | 3e-4 |
| max_iters | 1000 | 5000 |

---

## Key Concepts Implemented

- **Causal masking** — lower triangular mask to prevent attention to future tokens
- **Scaled dot-product attention** — normalization by √head_size to stabilize softmax
- **Generalized Advantage Estimation** — multi-head parallelism
- **Positional encoding** — learned embeddings for sequence position
- **Dropout regularization** — applied to attention weights and MLP layers
- **Apple MPS support** — optimized for Apple Silicon (M-series chips)

---

## Stack

| Component | Technology |
|---|---|
| Framework | PyTorch |
| Hardware | Apple MPS (M4) / CUDA |
| Tokenization | Character-level (custom encoder/decoder) |
| Model persistence | torch.save / torch.load |

---

## Usage

```python
# Load trained model
model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()

# Generate text
context = torch.tensor([encode("How are you doing?")], dtype=torch.long)
print(decode(model.generate(idx=context, max_new_tokens=1000)[0].tolist()))
```

---

## Notes

This notebook is both an implementation and a learning reference — it includes annotated PyTorch fundamentals (tensor manipulation, autograd, decorators, OOP patterns) alongside the model code.
