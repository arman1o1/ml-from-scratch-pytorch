# Chapter 17: Sequence Applications

## Overview

Sequence models show up across domains:

- **Text generation**: predict the next token repeatedly.
- **Sentiment analysis**: classify a sequence into categories.
- **Time series forecasting**: predict future values from past windows.
- **Seq2Seq (preview)**: map one sequence to another (translation, summarization), often with attention.

This chapter focuses on “how to shape the problem” and provides minimal code patterns you can reuse.

## Learning Objectives

- Turn a sequence model into a classifier or generator.
- Understand decoding as iterative sampling from model outputs.
- Build a small time series forecasting pipeline with an LSTM.
- Understand what attention adds (high-level preview).

## Prerequisites

- Chapters 14–16 (embeddings, RNN/LSTM/GRU).

## Core Concepts

### Text generation pattern

1. Encode context (tokens) → hidden state.
2. Predict next-token logits.
3. Sample a token and append to context.
4. Repeat.

### Sentiment analysis pattern

1. Embed tokens.
2. Run sequence model.
3. Use final hidden state (or pooled outputs) for classification.

### Time series forecasting pattern

1. Create sliding windows from a 1D series.
2. Use the window as input, predict the next value.
3. Evaluate with MSE/MAE, and inspect plots (in notebooks).

### Seq2Seq + attention (preview)

Attention lets the decoder focus on relevant encoder states rather than compressing the entire input into one vector. In transformers, attention replaces recurrence entirely.

## Worked Example (Sampling from logits)

```python
from __future__ import annotations

import torch


def sample_from_logits(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    # logits: (..., vocab)

    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    probs = torch.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


torch.manual_seed(0)
logits = torch.randn(5)  # pretend vocab size = 5

print("sample:", int(sample_from_logits(logits, temperature=1.0)))
```

## Worked Example (Tiny LSTM forecaster on a synthetic sine wave)

```python
from __future__ import annotations

import torch
from torch import nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

# Create a synthetic time series

t = torch.linspace(0, 50, steps=2000, device=device)
series = torch.sin(t) + 0.1 * torch.randn_like(t)

window = 40
X = torch.stack([series[i : i + window] for i in range(series.numel() - window)], dim=0)  # (N, window)

y = series[window:]  # (N,)

# Shape for LSTM: (batch, seq, features)

X = X.unsqueeze(-1)  # (N, window, 1)

y = y.unsqueeze(-1)  # (N, 1)

model = nn.LSTM(input_size=1, hidden_size=32, num_layers=1, batch_first=True).to(device)
head = nn.Linear(32, 1).to(device)
opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=3e-3)
loss_fn = nn.MSELoss()

# Mini-batch training loop

batch_size = 256
for step in range(200):
    idx = torch.randint(0, X.size(0), (batch_size,), device=device)
    xb, yb = X[idx], y[idx]
    opt.zero_grad(set_to_none=True)
    _out, (h_n, _c_n) = model(xb)
    pred = head(h_n[-1])
    loss = loss_fn(pred, yb)
    loss.backward()
    opt.step()

print("final_loss:", loss.item())
```

## Check Your Work

- Both examples run without errors.
- The forecasting loss becomes finite and typically decreases with more steps.

## Further Reading

- [Sequence-to-sequence learning (classic)](https://arxiv.org/abs/1409.3215)
- [Attention mechanism overview](https://arxiv.org/abs/1706.03762)
