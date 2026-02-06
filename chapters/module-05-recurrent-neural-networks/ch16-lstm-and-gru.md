# Chapter 16: LSTM & GRU

## Overview

Vanilla RNNs struggle with long-term dependencies due to vanishing/exploding gradients. LSTMs and GRUs introduce gating mechanisms that help preserve and control information over time, making training more stable for many sequence tasks.

## Learning Objectives

- Understand the intuition of gates (control information flow).
- Use `nn.LSTM` and `nn.GRU` in PyTorch.
- Interpret common tensor shapes for sequence models.
- Build a simple sequence classifier with an LSTM or GRU.

## Prerequisites

- Chapter 15 (RNNs and BPTT).

## Core Concepts

### LSTM intuition

LSTM maintains:

- hidden state $h_t$
- cell state $c_t$
Gates decide what to write, erase, and output.

### GRU intuition

GRU is a simpler gated RNN variant:

- combines some gate mechanisms
- often similar performance with fewer parameters

### Shapes in PyTorch

With `batch_first=True`:

- input: `(batch, seq, input_size)`
- output: `(batch, seq, hidden_size)` plus final states

## Worked Example (LSTM vs GRU on a toy sequence task)

```python
from __future__ import annotations

import torch
from torch import nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

batch, seq, input_size = 512, 30, 6
x = torch.randn(batch, seq, input_size, device=device)
y = (x.sum(dim=(1, 2)) > 0).to(torch.int64)  # class 0/1


def train_model(model: nn.Module) -> float:
    head = nn.Linear(64, 2).to(device)
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=2e-3)
    loss_fn = nn.CrossEntropyLoss()

    for step in range(150):
        opt.zero_grad(set_to_none=True)
        out, h = model(x)  # out: (batch, seq, hidden)

        # For LSTM: h is a tuple (h_n, c_n); for GRU: h is h_n

        if isinstance(h, tuple):
            h_n, _c_n = h
        else:
            h_n = h
        last = h_n[-1]  # (batch, hidden)

        logits = head(last)
        loss = loss_fn(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
        opt.step()

    with torch.no_grad():
        out, h = model(x)
        if isinstance(h, tuple):
            h_n, _c_n = h
        else:
            h_n = h
        last = h_n[-1]  # (batch, hidden)

        logits_eval = head(last)
        preds = logits_eval.argmax(dim=-1)
        acc = (preds == y).float().mean().item()
    print(model.__class__.__name__, "acc:", acc)
    return acc


lstm = nn.LSTM(input_size=input_size, hidden_size=64, num_layers=1, batch_first=True).to(device)
gru = nn.GRU(input_size=input_size, hidden_size=64, num_layers=1, batch_first=True).to(device)

train_model(lstm)
train_model(gru)
```

## Check Your Work

- The script runs and prints two accuracies between 0 and 1.
- Both models should learn above chance on this toy task.

## Further Reading

- [nn.LSTM](https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html)
- [nn.GRU](https://pytorch.org/docs/stable/generated/torch.nn.GRU.html)
