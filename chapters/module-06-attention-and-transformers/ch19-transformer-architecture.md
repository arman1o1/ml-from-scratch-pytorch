# Chapter 19: Transformer Architecture

## Overview

Transformers replace recurrence with stacked attention blocks. Each block mixes information across the sequence with attention, then refines representations with a feed-forward network. Residual connections and layer normalization make deep stacks trainable.

## Learning Objectives

- Explain the main transformer components: attention, FFN, residuals, LayerNorm.
- Implement a minimal transformer encoder block in PyTorch.
- Implement sinusoidal positional encoding.
- Distinguish encoder-only, decoder-only, and encoder-decoder models conceptually.

## Prerequisites

- Chapter 18 (attention).
- Chapter 10 (residuals, normalization).

## Core Concepts

### Why positional encoding?

Self-attention has no built-in notion of order. Positional encodings inject position information so the model can distinguish token order.

### Encoder vs decoder

- **Encoder-only** (e.g., BERT-like): good for understanding tasks (classification, tagging).
- **Decoder-only** (e.g., GPT-like): good for generation; uses *causal masking* so each token attends only to the past.
- **Encoder-decoder**: good for sequence-to-sequence (translation, summarization).

### LayerNorm + residual connections

Each sub-layer typically uses:

- residual connection: `x + sublayer(x)`
- normalization: LayerNorm before or after sublayers (pre-norm is common for stability)

## Worked Example (Sinusoidal positional encoding)

```python
from __future__ import annotations

import math

import torch


def sinusoidal_positional_encoding(max_len: int, d_model: int, device: torch.device) -> torch.Tensor:
    # Returns (max_len, d_model)

    pos = torch.arange(max_len, device=device).unsqueeze(1)  # (L, 1)

    i = torch.arange(d_model, device=device).unsqueeze(0)  # (1, D)

    angle_rates = 1.0 / (10000.0 ** (2 * (i // 2) / d_model))
    angles = pos * angle_rates
    pe = torch.zeros(max_len, d_model, device=device)
    pe[:, 0::2] = torch.sin(angles[:, 0::2])
    pe[:, 1::2] = torch.cos(angles[:, 1::2])
    return pe


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pe = sinusoidal_positional_encoding(max_len=8, d_model=16, device=device)
print("pe shape:", pe.shape)
```

## Worked Example (Minimal transformer encoder block)

```python
from __future__ import annotations

import torch
from torch import nn


class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        # Pre-norm attention

        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop(attn_out)

        # Pre-norm FFN

        h = self.ln2(x)
        x = x + self.drop(self.ff(h))
        return x


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

B, T, D = 2, 12, 64
x = torch.randn(B, T, D, device=device)
block = TransformerEncoderBlock(d_model=D, num_heads=8, d_ff=256).to(device)
y = block(x)
print("y shape:", y.shape)
```

## Check Your Work

- Positional encoding has shape `(max_len, d_model)`.
- The encoder block preserves shape: `(B, T, D)` → `(B, T, D)`.
- You can stack multiple blocks to build a deeper encoder.

## Further Reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [torch.nn.Transformer](https://pytorch.org/docs/stable/generated/torch.nn.Transformer.html)
- [nn.MultiheadAttention](https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html)
