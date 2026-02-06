# Chapter 06: Logistic Regression

## Overview

Logistic regression is a linear model for classification. It outputs a probability for the positive class using the sigmoid function. The key shift from linear regression is the loss: we use cross-entropy-style objectives that match classification likelihoods.

## Learning Objectives

- Explain sigmoid as a squashing function mapping logits to probabilities.
- Train binary logistic regression using `BCEWithLogitsLoss`.
- Extend to multi-class classification with softmax and `CrossEntropyLoss`.
- Understand the difference between probabilities and decision thresholds.

## Prerequisites

- Chapter 05 (linear model, gradient descent).
- Chapter 04 (classification metrics and losses).

## Core Concepts

### Binary logistic regression

Model:

$$
z = w^\top x + b \quad (\text{logit})
$$

Probability of class 1:

$$
p(y=1\mid x) = \sigma(z) = \frac{1}{1 + e^{-z}}
$$

Loss:

- Use **binary cross-entropy** on logits (numerically stable): `torch.nn.BCEWithLogitsLoss`.

### Multi-class logistic regression (softmax regression)

For $K$ classes, the model outputs logits $z \in \mathbb{R}^K$.
Softmax converts logits to a distribution over classes.

- Use `torch.nn.CrossEntropyLoss` with **raw logits** and **integer class labels**.

## Worked Example (Binary logistic regression from scratch)

```python
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

n, d = 2000, 2
X = torch.randn(n, d, device=device)

# Create labels from a hidden linear rule

true_w = torch.tensor([1.5, -2.0], device=device)
true_b = -0.25
logits = X @ true_w + true_b + 0.3 * torch.randn(n, device=device)
y = (logits > 0).float().unsqueeze(1)  # shape (n, 1)

# Parameters

w = torch.zeros(d, device=device, requires_grad=True)
b = torch.zeros((), device=device, requires_grad=True)

loss_fn = torch.nn.BCEWithLogitsLoss()
lr = 0.2

for step in range(200):
    pred_logits = X @ w + b
    loss = loss_fn(pred_logits.unsqueeze(1), y)
    loss.backward()
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad
        w.grad.zero_()
        b.grad.zero_()

with torch.no_grad():
    probs = torch.sigmoid((X @ w + b)).unsqueeze(1)
    preds = (probs > 0.5).float()
    acc = (preds == y).float().mean().item()

print("final_loss:", loss.item())
print("train_acc:", acc)
```

## Worked Example (Multi-class softmax + cross-entropy)

```python
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

n, d, k = 1024, 5, 3
X = torch.randn(n, d, device=device)
y = torch.randint(0, k, (n,), device=device)  # integer class labels

model = torch.nn.Linear(d, k).to(device)
opt = torch.optim.SGD(model.parameters(), lr=0.1)
loss_fn = torch.nn.CrossEntropyLoss()

for step in range(100):
    opt.zero_grad(set_to_none=True)
    logits = model(X)  # (n, k)

    loss = loss_fn(logits, y)
    loss.backward()
    opt.step()

print("final_loss:", loss.item())
```

## Check Your Work

- In the binary example, `train_acc` should end up comfortably above 0.7 on this synthetic data.
- In the multi-class example, the code runs and the loss prints as a finite scalar.

## Further Reading

- [BCEWithLogitsLoss](https://pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html)
- [CrossEntropyLoss](https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
