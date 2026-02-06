# Chapter 07: Optimization Algorithms

## Overview

Optimization is how we actually fit model parameters. The same model can train very differently depending on the optimizer, learning rate, batch size, and scheduling. This chapter introduces common gradient descent variants and the most widely used optimizers in deep learning.

## Learning Objectives

- Distinguish batch, stochastic (SGD), and mini-batch gradient descent.
- Explain momentum and why it can speed up training.
- Describe adaptive methods (AdaGrad, RMSprop, Adam) and their tradeoffs.
- Use learning rate schedules to improve convergence.

## Prerequisites

- Chapters 05–06 (losses + training loops).

## Core Concepts

### Gradient descent variants

- **Batch GD**: compute gradient on the full dataset per step (stable, can be slow).
- **SGD**: gradient per example (noisy, can escape shallow minima, very noisy).
- **Mini-batch**: practical default (balance of speed and stability).

### Momentum

Momentum accumulates a velocity vector so updates keep moving in consistent directions:

- helps reduce oscillation in narrow valleys
- often speeds up convergence for SGD

### Adaptive optimizers

- **AdaGrad**: adapts per-parameter learning rates; can decay too aggressively.
- **RMSprop**: fixes AdaGrad’s rapid decay with an exponential moving average.
- **Adam**: momentum + RMSprop-style adaptivity; common default.

### Learning rate scheduling

Even with a good optimizer, you often need to reduce the learning rate over time.
Common schedules:

- Step decay (`StepLR`)
- Cosine annealing (`CosineAnnealingLR`)
- Warmup + decay (common for transformers)

## Worked Example (Compare optimizers on the same problem)

```python
from __future__ import annotations

from typing import Callable, Iterable

import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

# Synthetic linear regression dataset

n, d = 4096, 10
X = torch.randn(n, d, device=device)
true_w = torch.randn(d, 1, device=device)
y = X @ true_w + 0.1 * torch.randn(n, 1, device=device)


def run(optimizer_factory: Callable[[Iterable[torch.nn.Parameter]], torch.optim.Optimizer]) -> float:
    model = torch.nn.Linear(d, 1).to(device)
    opt = optimizer_factory(model.parameters())
    loss_fn = torch.nn.MSELoss()

    for step in range(200):
        opt.zero_grad(set_to_none=True)
        pred = model(X)
        loss = loss_fn(pred, y)
        loss.backward()
        opt.step()

    return float(loss.detach().cpu())


loss_sgd = run(lambda params: torch.optim.SGD(params, lr=0.1))
loss_mom = run(lambda params: torch.optim.SGD(params, lr=0.1, momentum=0.9))
loss_adam = run(lambda params: torch.optim.Adam(params, lr=0.05))

print("final losses:")
print("  SGD:      ", loss_sgd)
print("  SGD+mom:  ", loss_mom)
print("  Adam:     ", loss_adam)
```

## Worked Example (Learning rate scheduling)

```python
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

n, d = 2048, 5
X = torch.randn(n, d, device=device)
y = torch.randn(n, 1, device=device)

model = torch.nn.Linear(d, 1).to(device)
opt = torch.optim.SGD(model.parameters(), lr=0.2, momentum=0.9)
scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=50, gamma=0.5)
loss_fn = torch.nn.MSELoss()

for step in range(150):
    opt.zero_grad(set_to_none=True)
    loss = loss_fn(model(X), y)
    loss.backward()
    opt.step()
    scheduler.step()

print("final_lr:", scheduler.get_last_lr()[0])
print("final_loss:", loss.item())
```

## Check Your Work

- All examples run and produce finite scalar losses.
- In the scheduler example, `final_lr` is lower than the starting learning rate.

## Further Reading

- [torch.optim](https://pytorch.org/docs/stable/optim.html)
- [Learning rate schedulers](https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate)
