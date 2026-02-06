# Chapter 02: PyTorch Fundamentals

## Overview

PyTorch is a tensor library with automatic differentiation and a deep learning ecosystem. In this chapter you will learn how to create and manipulate tensors, run on GPU when available, and use autograd to compute gradients.

## Learning Objectives

- Create tensors with specific shapes, dtypes, and devices.
- Perform common tensor operations (broadcasting, indexing, reshaping).
- Move tensors and models between CPU and CUDA safely.
- Use autograd to compute gradients and understand when to disable it.

## Prerequisites

- Chapter 01 concepts (model, loss, training loop).
- Basic Python.

## Core Concepts

### Tensors

A `torch.Tensor` is a multi-dimensional array with a dtype, shape, and device. Key properties:

- `tensor.shape`
- `tensor.dtype`
- `tensor.device`

Common creation:

- `torch.tensor([...])` (from Python data)
- `torch.zeros(...)`, `torch.ones(...)`, `torch.randn(...)` (random / constant)
- `torch.arange(...)`, `torch.linspace(...)`

### Devices (CPU vs CUDA)

- Use `torch.device("cuda" if torch.cuda.is_available() else "cpu")`.
- Move tensors: `x = x.to(device)`.
- Move models: `model.to(device)`.

### Autograd (automatic differentiation)

- Tensors with `requires_grad=True` track operations to build a computation graph.
- Calling `loss.backward()` populates gradients in `.grad`.
- Use `torch.no_grad()` for evaluation/inference to save memory and compute.

## Worked Example (tensors + autograd)

```python
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Tensors: create, reshape, broadcast

x = torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3)
w = torch.tensor([0.1, 0.2, 0.3], device=device)  # shape (3,)

y = (x * w).sum(dim=1)  # broadcast w over rows

print("x:", x)
print("y:", y)

# Autograd: compute gradient of a simple scalar function

a = torch.tensor([1.0, 2.0, 3.0], device=device, requires_grad=True)
b = torch.tensor([0.1, 0.2, 0.3], device=device)
c = (a * b).sum()
c.backward()
print("grad(a) should equal b:", a.grad)

# Disable autograd for inference-like code

with torch.no_grad():
    logits = torch.randn(4, 5, device=device)
    probs = torch.softmax(logits, dim=-1)
    print("row sums (should be ~1):", probs.sum(dim=-1))
```

## Check Your Work

- `grad(a)` prints approximately `[0.1, 0.2, 0.3]`.
- `probs.sum(dim=-1)` prints values close to 1.0 for each row.
- If you have a GPU, `device` resolves to `cuda`; otherwise `cpu`.

## Further Reading

- [Tensors](https://pytorch.org/docs/stable/tensors.html)
- [Autograd](https://pytorch.org/docs/stable/autograd.html)
- [CUDA semantics](https://pytorch.org/docs/stable/notes/cuda.html)
