# Chapter 18: Attention Mechanisms

## Overview

Attention lets a model *choose what to focus on* when producing an output. Instead of compressing all information into a single vector, attention computes a weighted combination of inputs that is tailored to the current query. This idea is the foundation of transformers.

## Learning Objectives

- Explain Query/Key/Value (Q/K/V) and how attention computes weighted averages.
- Implement scaled dot-product attention from scratch with PyTorch.
- Implement multi-head self-attention and verify shapes.
- Understand why scaling by $\sqrt{d_k}$ matters for stability.

## Prerequisites

- Chapter 02 (tensors, broadcasting).
- Chapter 09 (building `nn.Module`).

## Core Concepts

### Q, K, V (the core idea)

Given:

- **Query** $Q$: “what am I looking for?”
- **Key** $K$: “what does this token offer?”
- **Value** $V$: “what information do I take if I attend here?”

Scaled dot-product attention:

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

### Self-attention

In **self-attention**, Q/K/V are derived from the same input sequence $X$. This lets each token attend to other tokens in the same sequence.

### Multi-head attention

Instead of a single attention operation, we run multiple “heads” in parallel with smaller dimensions, then concatenate:

- each head can specialize (syntax, locality, etc.)
- improves expressiveness without exploding compute too much

## Worked Example (Scaled dot-product attention from scratch)

```python
from __future__ import annotations

import math

import torch


def scaled_dot_product_attention(
    q: torch.Tensor,  # (B, H, Tq, D)

    k: torch.Tensor,  # (B, H, Tk, D)

    v: torch.Tensor,  # (B, H, Tk, Dv) usually Dv==D

    mask: torch.Tensor | None = None,  # (B, 1, Tq, Tk) with True = keep, False = mask

) -> tuple[torch.Tensor, torch.Tensor]:
    d = q.size(-1)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d)  # (B, H, Tq, Tk)

    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    attn = torch.softmax(scores, dim=-1)  # (B, H, Tq, Tk)

    out = attn @ v  # (B, H, Tq, Dv)

    return out, attn


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

B, H, T, D = 2, 4, 8, 16
q = torch.randn(B, H, T, D, device=device)
k = torch.randn(B, H, T, D, device=device)
v = torch.randn(B, H, T, D, device=device)

out, attn = scaled_dot_product_attention(q, k, v)
print("out shape:", out.shape)
print("attn shape:", attn.shape)
print("attn row sums (should be 1):", attn[0, 0, 0].sum().item())
```

## Worked Example (Multi-head self-attention module)

```python
from __future__ import annotations

import math

import torch
from torch import nn


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, T, D)

        b, t, d = x.shape
        qkv = self.qkv(x)  # (B, T, 3D)

        q, k, v = qkv.chunk(3, dim=-1)

        def split_heads(z: torch.Tensor) -> torch.Tensor:
            return z.view(b, t, self.num_heads, self.d_head).transpose(1, 2)  # (B, H, T, Dh)

        q = split_heads(q)
        k = split_heads(k)
        v = split_heads(v)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B, H, T, T)

        if mask is not None:
            # mask: (B, 1, T, T) where True = keep

            scores = scores.masked_fill(~mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        out = attn @ v  # (B, H, T, Dh)

        out = out.transpose(1, 2).contiguous().view(b, t, d)  # (B, T, D)

        return self.out(out)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

x = torch.randn(2, 10, 64, device=device)
mha = MultiHeadSelfAttention(d_model=64, num_heads=8).to(device)
y = mha(x)
print("y shape:", y.shape)
```

## Check Your Work

- The attention example prints `out shape: (2, 4, 8, 16)` and `attn shape: (2, 4, 8, 8)`.
- `attn row sums` is ~1.0.
- The MHA module returns output with the same shape as the input `(B, T, D)`.

## Further Reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [torch.nn.MultiheadAttention](https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html)
