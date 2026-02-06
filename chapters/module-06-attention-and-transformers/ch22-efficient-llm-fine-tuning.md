# Chapter 22: Efficient LLM Fine-tuning

## Overview

Large language models can be expensive to fine-tune because most parameters participate in training. Parameter-efficient fine-tuning (PEFT) methods reduce cost by updating a small number of additional parameters while freezing the pretrained backbone. This chapter focuses on the core ideas (especially LoRA) and provides a from-scratch LoRA implementation in PyTorch.

## Learning Objectives

- Explain why full fine-tuning is expensive (memory for optimizer states + gradients).
- Describe PEFT approaches: LoRA, adapters, prompt tuning (high level).
- Implement LoRA for a linear layer and freeze base weights.
- Count trainable parameters and verify that only LoRA params update.

## Prerequisites

- Chapter 19 (transformer blocks).
- Chapter 07 (optimizers).

## Core Concepts

### Why fine-tuning is memory-heavy

Training typically stores:

- model parameters
- gradients
- optimizer states (often 2x parameters for Adam-like optimizers)

For large models, optimizer state dominates memory.

### LoRA (Low-Rank Adaptation)

Instead of updating $W$ directly, LoRA learns a low-rank update:

$$
W' = W + \Delta W,\quad \Delta W = BA
$$

where:

- $A \in \mathbb{R}^{r \times d_\text{in}}$
- $B \in \mathbb{R}^{d_\text{out} \times r}$
- rank $r$ is small (e.g., 4–16)

### QLoRA (high-level)

QLoRA combines:

- quantized base weights (e.g., 4-bit) to reduce memory
- LoRA adapters for training
This usually relies on specialized kernels and libraries; conceptually, the adapter logic is the same.

## Worked Example (LoRA Linear layer from scratch)

```python
from __future__ import annotations

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float = 1.0, dropout: float = 0.0) -> None:
        super().__init__()
        if base.bias is not None:
            # Keep bias behavior, but base weights remain frozen.

            self.base = base
        else:
            self.base = base

        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Freeze base weights

        for p in self.base.parameters():
            p.requires_grad = False

        in_dim = base.in_features
        out_dim = base.out_features

        # A: (rank, in_dim), B: (out_dim, rank)

        self.A = nn.Parameter(torch.zeros(rank, in_dim))
        self.B = nn.Parameter(torch.zeros(out_dim, rank))

        # Common init: A small random, B zeros (so start as no-op)

        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)
        nn.init.zeros_(self.B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # base(x) + (x @ A^T @ B^T) * scaling

        base_out = self.base(x)
        x_d = self.drop(x)
        lora_out = (x_d @ self.A.t()) @ self.B.t()
        return base_out + self.scaling * lora_out


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

base = nn.Linear(32, 64, bias=True).to(device)
layer = LoRALinear(base=base, rank=8, alpha=16.0, dropout=0.05).to(device)

print("trainable params:", count_trainable_params(layer))

# One training step on random data

x = torch.randn(128, 32, device=device)
target = torch.randn(128, 64, device=device)

opt = torch.optim.Adam(layer.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

opt.zero_grad(set_to_none=True)
out = layer(x)
loss = loss_fn(out, target)
loss.backward()
opt.step()

print("loss:", loss.item())

# Verify base weights are frozen (no grad)

print("base.weight requires_grad:", layer.base.weight.requires_grad)
print("A grad is None?", layer.A.grad is None)
print("B grad is None?", layer.B.grad is None)
```

## Check Your Work

- `trainable params` is small relative to the base layer’s full parameter count.
- `base.weight requires_grad` prints `False`.
- `loss` is finite and the step runs without error.

## Further Reading

- [LoRA paper](https://arxiv.org/abs/2106.09685)
- [PEFT (Hugging Face)](https://github.com/huggingface/peft)
