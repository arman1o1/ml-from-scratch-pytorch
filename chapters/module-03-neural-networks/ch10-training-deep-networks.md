# Chapter 10: Training Deep Networks

## Overview

Training deep networks is less about writing the forward pass and more about stability: preventing exploding/vanishing gradients, regularizing to avoid overfitting, and choosing techniques that improve optimization.

## Learning Objectives

- Use BatchNorm and Dropout correctly in training/eval modes.
- Apply L1/L2 regularization (and understand weight decay).
- Recognize vanishing/exploding gradients and mitigate them.
- Implement a simple residual (skip) connection.

## Prerequisites

- Chapter 09 (MLPs).
- Chapter 07 (optimizers).

## Core Concepts

### Batch Normalization

BatchNorm normalizes activations and learns scale/shift parameters.

- Can speed up training and improve stability.
- Use `model.train()` and `model.eval()` appropriately.

### Dropout

Dropout randomly zeroes activations during training to reduce co-adaptation.

- Enable in `train()` mode; disabled in `eval()` mode.

### Regularization

- **L2 regularization**: commonly implemented as `weight_decay` in optimizers.
- **L1 regularization**: often added explicitly to the loss.

### Gradient issues

- **Vanishing gradients**: gradients shrink through many layers (common with saturating activations).
- **Exploding gradients**: gradients grow too large (common in RNNs; also possible in deep MLPs).
Mitigations: better init, normalization, residual connections, gradient clipping.

### Skip connections (residual learning)

Residual blocks learn a “delta”:

$$
y = x + f(x)
$$

This improves gradient flow and enables deeper networks.

## Worked Example (Residual MLP + BatchNorm + Dropout + clipping)

```python
from __future__ import annotations

import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class ResidualMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, blocks: int, dropout: float) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.blocks = nn.Sequential(*[ResidualBlock(hidden_dim, dropout) for _ in range(blocks)])
        self.out = nn.Linear(hidden_dim, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(x)
        x = self.blocks(x)
        return self.out(x)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

# Synthetic nonlinear classification

n, d = 4096, 12
X = torch.randn(n, d, device=device)
y = ((X[:, 0] * X[:, 1] + 0.2 * X[:, 2] - 0.1 * X[:, 3]) > 0).to(torch.int64)

model = ResidualMLP(input_dim=d, hidden_dim=128, blocks=3, dropout=0.1).to(device)

# L2 regularization via weight_decay

opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
loss_fn = nn.CrossEntropyLoss()

model.train()
for step in range(200):
    opt.zero_grad(set_to_none=True)
    logits = model(X)
    loss = loss_fn(logits, y)

    # Optional L1 regularization (keep small)

    l1 = torch.zeros((), device=device)
    for p in model.parameters():
        l1 = l1 + p.abs().sum()
    loss = loss + 1e-7 * l1

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    opt.step()

model.eval()
with torch.no_grad():
    logits = model(X)
    acc = (logits.argmax(dim=-1) == y).float().mean().item()

print("final_loss:", loss.item())
print("train_acc:", acc)
```

## Check Your Work

- The model trains without NaNs.
- If you set `max_norm` extremely large, results should be similar; if you set it very small, learning slows.
- Switching to `model.eval()` disables Dropout and uses BatchNorm running stats.

## Further Reading

- [BatchNorm](https://pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html)
- [Dropout](https://pytorch.org/docs/stable/generated/torch.nn.Dropout.html)
- [AdamW](https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html)
