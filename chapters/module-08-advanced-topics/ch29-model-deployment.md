# Chapter 29: Model Deployment

## Overview

Deployment turns a trained model into something usable: a saved artifact, a repeatable inference pipeline, and a serving interface (batch jobs, APIs, on-device). The practical goal is consistent, fast, and correct predictions under real-world constraints.

## Learning Objectives

- Save and load PyTorch models safely with `state_dict`.
- Use TorchScript to create a portable model artifact.
- Understand the role of ONNX export, quantization, and pruning (high level).
- Apply basic deployment hygiene (versioning, input validation, monitoring).

## Prerequisites

- Chapter 09 (models) and Chapter 07 (training).

## Core Concepts

### Saving and loading

Best practice in PyTorch:

- Save `model.state_dict()` (weights).
- Save a small config (architecture hyperparams) separately if needed.

### TorchScript (JIT)

TorchScript can convert a model into an intermediate representation for optimized execution and deployment scenarios.
Two common approaches:

- `torch.jit.trace` (records ops from example inputs)
- `torch.jit.script` (compiles Python control flow; more flexible, sometimes harder)

### ONNX (high level)

ONNX is a cross-framework model format that can run in different runtimes. Export often works, but real deployments require validating numerics and supported ops.

### Quantization and pruning (high level)

- **Quantization**: use lower precision (e.g., int8) to speed inference and reduce size.
- **Pruning**: remove weights/structures to reduce compute.

These can change accuracy—always measure before shipping.

## Worked Example (Save/load + TorchScript tracing)

```python
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)


class SmallNet(nn.Module):
    def __init__(self, in_dim: int = 16, hidden: int = 32, out_dim: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


model = SmallNet().to(device)
model.eval()

# Save weights

Path("artifacts").mkdir(exist_ok=True)
torch.save(model.state_dict(), "artifacts/smallnet_state_dict.pt")

# Load weights into a new instance (must match architecture)

model2 = SmallNet().to(device)
model2.load_state_dict(torch.load("artifacts/smallnet_state_dict.pt", map_location=device))
model2.eval()

# TorchScript trace

example = torch.randn(1, 16, device=device)
traced = torch.jit.trace(model2, example)
traced.save("artifacts/smallnet_traced.pt")

# Inference

with torch.no_grad():
    y = traced(example)
print("output shape:", y.shape)
print("saved artifacts/*.pt")
```

## Check Your Work

- The script creates `artifacts/smallnet_state_dict.pt` and `artifacts/smallnet_traced.pt`.
- `output shape` is `(1, 4)`.
- Loading the state dict into a mismatched architecture should raise an error (good safety signal).

## Further Reading

- [Saving and loading models](https://pytorch.org/tutorials/beginner/saving_loading_models.html)
- [TorchScript](https://pytorch.org/docs/stable/jit.html)
- [ONNX export](https://pytorch.org/docs/stable/onnx.html)
