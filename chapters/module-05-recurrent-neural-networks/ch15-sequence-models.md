# Chapter 15: Sequence Models

## Overview

Sequence models process ordered data: text, time series, audio, and more. Recurrent Neural Networks (RNNs) maintain a hidden state that updates step-by-step. Training uses Backpropagation Through Time (BPTT), where gradients flow through the unrolled sequence of computations.

## Learning Objectives

- Explain the RNN hidden state update.
- Describe BPTT at a high level (unroll + backprop through the chain).
- Implement a vanilla RNN cell “from scratch” in PyTorch.
- Understand key limitations of vanilla RNNs (vanishing gradients, long-term dependencies).

## Prerequisites

- Chapter 02 (autograd).
- Chapter 10 (gradient clipping concept).

## Core Concepts

### Vanilla RNN update

At time step $t$:

$$
h_t = \tanh(W_{xh}x_t + W_{hh}h_{t-1} + b)
$$

### BPTT (intuition)

- The RNN is the same cell applied repeatedly over time.
- Autograd can compute gradients through the unrolled computation graph.
- Long sequences can cause gradients to vanish/explode; clipping often helps.

## Worked Example (Vanilla RNN cell from scratch + toy training)

The task: given a sequence, predict whether the sum of all values is positive.

```python
from __future__ import annotations

import math

import torch
from torch import nn


class VanillaRNNCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        # Simple initialization for stability

        self.W_xh = nn.Parameter(torch.randn(input_size, hidden_size) / math.sqrt(input_size))
        self.W_hh = nn.Parameter(torch.randn(hidden_size, hidden_size) / math.sqrt(hidden_size))
        self.b = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x_t @ self.W_xh + h_prev @ self.W_hh + self.b)


def run_rnn(cell: VanillaRNNCell, x: torch.Tensor) -> torch.Tensor:
    # x: (batch, seq, input)

    batch, seq, _ = x.shape
    h = torch.zeros(batch, cell.b.numel(), device=x.device)
    for t in range(seq):
        h = cell(x[:, t], h)
    return h  # final hidden state


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

batch, seq, input_size = 512, 20, 8
x = torch.randn(batch, seq, input_size, device=device)
y = (x.sum(dim=(1, 2)) > 0).float().unsqueeze(1)  # (batch, 1)

cell = VanillaRNNCell(input_size=input_size, hidden_size=64).to(device)
head = nn.Linear(64, 1).to(device)

params = list(cell.parameters()) + list(head.parameters())
opt = torch.optim.Adam(params, lr=3e-3)
loss_fn = nn.BCEWithLogitsLoss()

for step in range(200):
    opt.zero_grad(set_to_none=True)
    h_T = run_rnn(cell, x)
    logits = head(h_T)
    loss = loss_fn(logits, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
    opt.step()

with torch.no_grad():
    h_T = run_rnn(cell, x)
    logits_eval = head(h_T)
    probs = torch.sigmoid(logits_eval)
    preds = (probs > 0.5).float()
    acc = (preds == y).float().mean().item()

print("final_loss:", loss.item())
print("train_acc:", acc)
```

## Check Your Work

- The code runs without NaNs.
- `train_acc` should rise above random guessing on this toy task.
- If you increase `seq` significantly, training may become harder (longer dependency).

## Further Reading

- [nn.RNN](https://pytorch.org/docs/stable/generated/torch.nn.RNN.html)
- [Gradient clipping](https://pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html)
