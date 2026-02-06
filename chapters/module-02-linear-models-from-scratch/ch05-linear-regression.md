# Chapter 05: Linear Regression

## Overview

Linear regression is the simplest supervised learning model: predict a real-valued target as a weighted sum of input features. Despite its simplicity, it introduces core ML ideas you will reuse everywhere: a hypothesis function, a loss function, and an optimization loop.

## Learning Objectives

- Write the linear regression model $\hat{y} = Xw + b$.
- Explain Mean Squared Error (MSE) as an optimization objective.
- Implement gradient descent updates for $w$ and $b$.
- Train a linear regression model using PyTorch tensors (with and without `nn.Module`).

## Prerequisites

- Chapter 02 (tensors, autograd).
- Basic linear algebra notation (vectors, dot products).

## Core Concepts

### Model (hypothesis)

For a feature vector $x \in \mathbb{R}^d$:

$$
\hat{y} = w^\top x + b
$$

For a batch $X \in \mathbb{R}^{n \times d}$:

$$
\hat{y} = Xw + b
$$

### Loss (cost function)

Mean Squared Error:

$$
\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i - y_i)^2
$$

### Optimization (gradient descent)

Update parameters by moving opposite the gradient:

$$
w \leftarrow w - \eta \nabla_w \text{MSE}, \quad b \leftarrow b - \eta \nabla_b \text{MSE}
$$

## Worked Example (PyTorch “from scratch” with autograd)

This uses plain tensors for parameters and performs manual SGD updates. Autograd computes gradients; the update rule is yours.

```python
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

# Synthetic data: y = Xw + b + noise

n, d = 2000, 3
X = torch.randn(n, d, device=device)
true_w = torch.tensor([2.0, -1.0, 0.5], device=device)
true_b = 0.7
y = X @ true_w + true_b + 0.1 * torch.randn(n, device=device)

# Parameters (learnable)

w = torch.zeros(d, device=device, requires_grad=True)
b = torch.zeros((), device=device, requires_grad=True)  # scalar

lr = 0.1
for step in range(300):
    y_hat = X @ w + b
    loss = torch.mean((y_hat - y) ** 2)
    loss.backward()

    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad
        w.grad.zero_()
        b.grad.zero_()

print("final_loss:", loss.item())
print("learned_w:", w.detach().cpu())
print("learned_b:", float(b.detach().cpu()))
```

### Notes

- This is “from scratch” in the sense that you own the parameters and update rule.
- In later chapters you’ll often use `torch.nn.Linear` and an optimizer, but the math is the same.

## Check Your Work

- `final_loss` decreases as training progresses (you can print it every 50 steps to confirm).
- `learned_w` is close to `[2.0, -1.0, 0.5]` and `learned_b` close to `0.7` (within noise).

## Further Reading

- [Linear regression (Wikipedia)](https://en.wikipedia.org/wiki/Linear_regression)
- [torch.optim](https://pytorch.org/docs/stable/optim.html)
