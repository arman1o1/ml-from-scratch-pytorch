# Appendix A: Mathematics for ML

## Overview

You don’t need to be a mathematician to build ML systems, but a small set of math ideas shows up everywhere: vectors and matrices, derivatives, and probability. This appendix provides a compact reference for the concepts used throughout the course.

## Learning Objectives

- Use linear algebra notation (vectors, matrices, dot products).
- Understand gradients and the chain rule at a practical level.
- Interpret common probability/statistics quantities (mean, variance, likelihood).

## Prerequisites

- High school algebra.

## Core Concepts

### Linear algebra essentials

- Vector: $x \in \mathbb{R}^d$
- Matrix: $X \in \mathbb{R}^{n \times d}$
- Dot product: $x^\top w = \sum_i x_i w_i$
- Matrix-vector: $Xw$ produces a vector of length $n$

Useful norms:

- $\|x\|_2 = \sqrt{\sum_i x_i^2}$

### Calculus essentials

Derivative: rate of change.
Gradient: vector of partial derivatives:

$$
\nabla_x f(x) = \left[\frac{\partial f}{\partial x_1}, \dots, \frac{\partial f}{\partial x_d}\right]
$$

Chain rule (intuition): gradients flow through composed functions.

### Probability & statistics

- Random variable $X$
- Expectation: $\mathbb{E}[X]$
- Variance: $\mathrm{Var}(X) = \mathbb{E}[(X-\mu)^2]$

Likelihood vs probability:

- Probability: $p(y \mid x)$
- Likelihood: treat parameters as variable, e.g. $p_\theta(y \mid x)$ as a function of $\theta$

## Worked Example (Gradient check with finite differences)

```python
from __future__ import annotations

import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)


def f(x: torch.Tensor) -> torch.Tensor:
    # scalar function

    return (x**2).sum() + 0.5 * torch.sin(x).sum()


x = torch.randn(5, device=device, requires_grad=True)
y = f(x)
y.backward()
grad_autograd = x.grad.detach().clone()

eps = 1e-4
grad_fd = torch.zeros_like(x)
with torch.no_grad():
    for i in range(x.numel()):
        x_pos = x.detach().clone()
        x_neg = x.detach().clone()
        x_pos[i] += eps
        x_neg[i] -= eps
        grad_fd[i] = (f(x_pos) - f(x_neg)) / (2 * eps)

max_diff = (grad_autograd - grad_fd).abs().max().item()
print("max_abs_diff:", max_diff)
```

## Check Your Work

- `max_abs_diff` should be small (often around 1e-3 or lower depending on `eps` and float precision).
- If you increase `eps` too much, approximation gets worse; if too small, numerical error increases.

## Further Reading

- [Matrix calculus (overview)](https://en.wikipedia.org/wiki/Matrix_calculus)
- [PyTorch autograd](https://pytorch.org/docs/stable/autograd.html)
