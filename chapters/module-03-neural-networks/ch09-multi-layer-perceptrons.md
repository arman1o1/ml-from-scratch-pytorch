# Chapter 09: Multi-Layer Perceptrons (MLP)

## Overview

Multi-Layer Perceptrons stack linear layers with nonlinear activations. Adding depth allows the model to represent complex functions. In practice, an MLP is often the default choice for tabular data and a baseline for many problems.

## Learning Objectives

- Explain why depth + nonlinearity increases representational power.
- Build an MLP in PyTorch using `nn.Module`.
- Apply sensible weight initialization (Xavier / Kaiming).
- Write a small, modular model that is easy to test and extend.

## Prerequisites

- Chapter 08 (activations, forward pass).
- Chapter 02 (autograd).

## Core Concepts

### Universal approximation (intuition)

Even a single hidden layer can approximate many functions, but depth often:

- reduces the number of units needed
- improves parameter efficiency
- matches hierarchical structure in data (especially images, language)

### Weight initialization

Initialization affects gradient flow.

- **Xavier/Glorot**: often used with `tanh` / `sigmoid`.
- **Kaiming/He**: often used with `ReLU`-family activations.

## Worked Example (A small, configurable MLP)

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
from torch import nn


@dataclass(frozen=True)
class MLPConfig:
    input_dim: int
    hidden_dims: List[int]
    output_dim: int
    dropout: float = 0.0


class MLP(nn.Module):
    def __init__(self, cfg: MLPConfig) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        dims = [cfg.input_dim] + cfg.hidden_dims
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.ReLU())
            if cfg.dropout > 0:
                layers.append(nn.Dropout(cfg.dropout))
        layers.append(nn.Linear(dims[-1], cfg.output_dim))
        self.net = nn.Sequential(*layers)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

# Synthetic classification problem: label based on a nonlinear rule

n, d = 2048, 8
X = torch.randn(n, d, device=device)
y = ((X[:, 0] * X[:, 1] + 0.25 * X[:, 2]) > 0).to(torch.int64)  # class indices 0/1

model = MLP(MLPConfig(input_dim=d, hidden_dims=[64, 64], output_dim=2, dropout=0.1)).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

for step in range(300):
    opt.zero_grad(set_to_none=True)
    logits = model(X)
    loss = loss_fn(logits, y)
    loss.backward()
    opt.step()

model.eval()
with torch.no_grad():
    logits_eval = model(X)
    preds = logits_eval.argmax(dim=-1)
    acc = (preds == y).float().mean().item()

print("final_loss:", loss.item())
print("train_acc:", acc)
```

## Check Your Work

- The example runs and `train_acc` should be meaningfully above 0.5 on this synthetic task.
- If you remove the hidden layers (a single linear layer), performance often drops because the rule is nonlinear.

## Further Reading

- [nn.Module](https://pytorch.org/docs/stable/generated/torch.nn.Module.html)
- [Initialization](https://pytorch.org/docs/stable/nn.init.html)
