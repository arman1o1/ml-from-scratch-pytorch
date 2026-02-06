# Chapter 27: Model Interpretability

## Overview

Interpretability methods help you answer questions like:

- “What features drove this prediction?”
- “Is the model relying on spurious correlations?”
- “How does performance change when inputs are perturbed?”

This chapter introduces practical interpretability tools and provides a simple gradient-based saliency example in PyTorch.

## Learning Objectives

- Distinguish local explanations (one example) from global explanations (overall behavior).
- Implement gradient-based saliency for a model prediction.
- Understand the intuition behind Grad-CAM and SHAP (high level).
- Use interpretability as a debugging tool (not just a reporting tool).

## Prerequisites

- Chapter 02 (autograd).
- Chapter 09 (basic models).

## Core Concepts

### Local vs global interpretability

- **Local**: why did the model predict *this* output for *this* input?
- **Global**: which features matter overall? what patterns does the model learn?

### Gradient-based saliency (core idea)

For a differentiable model $f(x)$, the gradient $\nabla_x f(x)$ tells you how sensitive the output is to small changes in each input dimension.
Common variants:

- raw gradient
- gradient * input
- integrated gradients (averages gradients along a path)

### Grad-CAM (high level)

For CNNs, Grad-CAM produces a spatial heatmap by:

- computing gradients of a target class w.r.t. feature maps
- using those gradients as weights to combine feature maps into a heatmap

### SHAP (high level)

SHAP values approximate each feature’s contribution by comparing predictions with and without that feature across many coalitions. Powerful but often compute-heavy.

## Worked Example (Gradient-based saliency for a classifier)

```python
from __future__ import annotations

import torch
from torch import nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

# Simple tabular classifier

model = nn.Sequential(
    nn.Linear(8, 32),
    nn.ReLU(),
    nn.Linear(32, 2),
).to(device)

# One input example

x = torch.randn(1, 8, device=device, requires_grad=True)
logits = model(x)
target_class = int(logits.argmax(dim=-1).item())

# Score for the chosen class

score = logits[0, target_class]
score.backward()

saliency = x.grad.detach().abs().squeeze(0)         # (8,)

grad_x_input = (x.detach().squeeze(0) * x.grad.detach().squeeze(0)).abs()

print("target_class:", target_class)
print("saliency:", saliency)
print("grad_x_input:", grad_x_input)
```

### Practical tips

- For stability, average saliency over multiple noisy perturbations of the input (“SmoothGrad”).
- Always sanity-check: randomize labels or weights and ensure explanations degrade accordingly.

## Check Your Work

- The script runs and prints two length-8 tensors.
- If you change the input `x`, the saliency values change.
- If you wrap inference in `torch.no_grad()`, gradients are not available (saliency won’t work).

## Further Reading

- [Grad-CAM paper](https://arxiv.org/abs/1610.02391)
- [SHAP paper](https://arxiv.org/abs/1705.07874)
- [Integrated Gradients](https://arxiv.org/abs/1703.01365)
