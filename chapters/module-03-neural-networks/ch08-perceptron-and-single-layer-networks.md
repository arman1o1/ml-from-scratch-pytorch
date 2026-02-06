# Chapter 08: Perceptron & Single Layer Networks

## Overview

The perceptron is one of the earliest neural models: a linear decision rule that learns by correcting mistakes. While limited to linearly separable problems, it introduces the core neural network pattern: compute a weighted sum, apply an activation, and update parameters based on errors.

## Learning Objectives

- Describe the perceptron decision function.
- Explain common activation functions (ReLU, Tanh, Sigmoid, LeakyReLU).
- Understand forward propagation as function composition.
- Connect the perceptron learning rule to gradient-based learning (conceptually).

## Prerequisites

- Chapters 05–06 (linear models and training loops).

## Core Concepts

### Perceptron model

Compute a score:

$$
z = w^\top x + b
$$

Predict:

$$
\hat{y} = \mathbf{1}[z > 0]
$$

### Activation functions (modern view)

In gradient-based neural nets, you replace the hard threshold with differentiable (or piecewise differentiable) activations:

- **Sigmoid**: outputs (0,1), common for probabilities in binary classification.
- **Tanh**: outputs (-1,1), zero-centered.
- **ReLU**: `max(0, x)`, default workhorse for deep nets.
- **LeakyReLU**: small slope for negative inputs to reduce “dead ReLUs”.

## Worked Example (Perceptron learning rule from scratch)

This example trains a perceptron on linearly separable 2D data using the classic mistake-driven update rule (no autograd).

```python
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

# Linearly separable synthetic data

n = 200
x_pos = torch.randn(n // 2, 2) + torch.tensor([2.0, 2.0])
x_neg = torch.randn(n // 2, 2) + torch.tensor([-2.0, -2.0])
X = torch.cat([x_pos, x_neg], dim=0).to(device)
y = torch.cat([torch.ones(n // 2), torch.zeros(n // 2)], dim=0).to(device)

w = torch.zeros(2, device=device)
b = torch.zeros((), device=device)
lr = 0.1

for epoch in range(15):
    # Shuffle each epoch

    perm = torch.randperm(n, device=device)
    for i in perm:
        score = X[i] @ w + b
        y_pred = (score > 0).float()
        err = y[i] - y_pred
        w += lr * err * X[i]
        b += lr * err

with torch.no_grad():
    preds = ((X @ w + b) > 0).float()
    acc = (preds == y).float().mean().item()

print("train_acc:", acc)
print("w:", w.detach().cpu(), "b:", float(b.detach().cpu()))
```

### What you should notice

- The update happens only when the model is wrong (`err != 0`).
- This works well only when data is linearly separable (or nearly so).

## Check Your Work

- `train_acc` should be close to 1.0 for this separable dataset.
- If you increase overlap (move the class centers closer), accuracy will drop.

## Further Reading

- [Perceptron (Wikipedia)](https://en.wikipedia.org/wiki/Perceptron)
- [Activation functions](https://pytorch.org/docs/stable/nn.html#non-linear-activations-weighted-sum-nonlinearity)
