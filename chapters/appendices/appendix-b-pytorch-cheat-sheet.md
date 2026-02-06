# Appendix B: PyTorch Cheat Sheet

## Overview

This appendix is a quick reference for common PyTorch patterns used throughout the course: tensor operations, `nn.Module` structure, training loops, and debugging.

## Learning Objectives

- Recall common tensor creation and manipulation APIs.
- Use the standard training loop structure (train/eval, grads, optimizer).
- Debug shape/device/dtype issues quickly.

## Prerequisites

- Chapter 02 (PyTorch fundamentals).

## Common tensor ops

- Create:
  - `torch.tensor([...])`, `torch.zeros`, `torch.ones`, `torch.randn`, `torch.arange`
- Shape:
  - `x.shape`, `x.view(...)`, `x.reshape(...)`, `x.permute(...)`, `x.transpose(...)`
- Combine:
  - `torch.cat`, `torch.stack`
- Reductions:
  - `x.sum(dim=...)`, `x.mean(dim=...)`, `x.max(dim=...)`
- Device:
  - `x.to(device)`, `x.cpu()`, `x.cuda()`

## `nn.Module` patterns

- Parameters live in modules (e.g., `nn.Linear`, `nn.Conv2d`).
- Use `model.train()` for training and `model.eval()` for evaluation.
- Use `torch.no_grad()` during evaluation/inference.

## Worked Example (Training loop template)

```python
from __future__ import annotations

import torch
from torch import nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 3)).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(3):
    model.train()
    x = torch.randn(256, 20, device=device)
    y = torch.randint(0, 3, (256,), device=device)

    opt.zero_grad(set_to_none=True)
    logits = model(x)
    loss = loss_fn(logits, y)
    loss.backward()
    opt.step()

    model.eval()
    with torch.no_grad():
        logits_eval = model(x)
        preds = logits_eval.argmax(dim=-1)
        acc = (preds == y).float().mean().item()
    print(f"epoch={epoch} loss={loss.item():.4f} acc={acc:.3f}")
```

## Debugging checklist

- **Shapes**: print `x.shape` before/after each block.
- **Device**: ensure model + tensors share `device`.
- **Dtype**: classification targets for `CrossEntropyLoss` must be `int64` class indices.
- **NaNs**: check `torch.isfinite(loss)`, reduce LR, use gradient clipping.

## Further Reading

- [PyTorch docs](https://pytorch.org/docs/stable/index.html)
- [PyTorch tutorials](https://pytorch.org/tutorials/)
