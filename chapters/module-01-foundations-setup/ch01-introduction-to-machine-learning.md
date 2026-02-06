# Chapter 01: Introduction to Machine Learning

## Overview

Machine Learning (ML) is the practice of building systems that improve their performance on a task by learning patterns from data, rather than being explicitly programmed with rules. In this chapter you will learn the main types of ML, the standard end-to-end workflow, and how to think about real-world ML problems.

## Learning Objectives

- Define machine learning and distinguish it from rule-based programming.
- Explain supervised, unsupervised, and reinforcement learning with concrete examples.
- Describe a practical ML workflow from problem framing to deployment.
- Identify common real-world applications and the constraints that shape them.

## Prerequisites

- Basic Python (variables, functions, lists, classes).
- High school algebra (functions, graphs).
- No prior PyTorch knowledge required (we use a tiny example to preview the workflow).

## Core Concepts

### What is Machine Learning?

- **Inputs (features)**: the information you use to make a prediction (e.g., pixels, tabular columns).
- **Outputs (targets/labels)**: what you want to predict (e.g., spam vs not spam).
- **Model**: a parameterized function that maps inputs to outputs.
- **Training**: adjusting parameters to minimize a **loss** on training data.
- **Generalization**: performing well on unseen data (the real goal).

### Types of ML

- **Supervised learning**: learn from labeled examples. Tasks: classification, regression.
- **Unsupervised learning**: learn structure from unlabeled data. Tasks: clustering, dimensionality reduction.
- **Reinforcement learning (RL)**: learn by interacting with an environment and receiving rewards.

### The ML Workflow (practical view)

1. Frame the problem and success metric.
2. Collect and understand data (what is available, what is missing, what is biased).
3. Split data (train/validation/test).
4. Preprocess and build baselines.
5. Choose a model and training procedure.
6. Train, evaluate, iterate.
7. Deploy and monitor (data drift, performance decay, latency/cost).

### Real-World Applications (and constraints)

- Recommendations, search, ranking.
- Computer vision (classification, detection, segmentation).
- NLP (classification, generation, extraction).
- Forecasting and anomaly detection.

Common constraints: limited labels, shifting distributions, fairness, privacy, compute cost, and latency.

## Worked Example (PyTorch preview)

The goal: learn a simple linear boundary on synthetic data (binary classification). This is not about model quality; it's about seeing the end-to-end loop.

```python
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

# Synthetic data: points in R^2, labels based on a noisy linear rule

n = 1000
x = torch.randn(n, 2, device=device)
true_w = torch.tensor([2.0, -1.0], device=device)
true_b = 0.5
logits = x @ true_w + true_b + 0.3 * torch.randn(n, device=device)
y = (logits > 0).float().unsqueeze(1)

# Model: logistic regression (linear layer + sigmoid), trained via BCEWithLogitsLoss

model = torch.nn.Linear(2, 1).to(device)
opt = torch.optim.SGD(model.parameters(), lr=0.1)
loss_fn = torch.nn.BCEWithLogitsLoss()

for step in range(200):
    opt.zero_grad(set_to_none=True)
    pred_logits = model(x)
    loss = loss_fn(pred_logits, y)
    loss.backward()
    opt.step()

with torch.no_grad():
    probs = model(x).sigmoid()
    preds = (probs > 0.5).float()
    acc = (preds == y).float().mean().item()

print(f"final_loss={loss.item():.4f}  train_acc={acc:.3f}")
```

### What you should notice

- We defined a loss function to optimize.
- We updated parameters with an optimizer.
- We evaluated with an accuracy metric (separate from the loss).

## Check Your Work

- The script runs without errors on CPU or CUDA.
- `final_loss` should be noticeably lower than the initial loss (you can print it every 50 steps if curious).
- `train_acc` should typically end up well above random guessing (often > 0.8).

## Further Reading

- [PyTorch Tutorials](https://pytorch.org/tutorials/)
- [scikit-learn: Machine Learning Basics](https://scikit-learn.org/stable/tutorial/basic/tutorial.html)
