# Appendix D: Python & NumPy Refresher

## Overview

Most of the course is PyTorch-based, but Python and NumPy still matter—especially for understanding “from scratch” implementations and for sanity-checking results.

## Learning Objectives

- Recall essential Python patterns used in ML code (functions, classes, dataclasses).
- Understand NumPy arrays, shapes, and broadcasting.
- Convert between NumPy arrays and PyTorch tensors safely.

## Prerequisites

- Basic Python familiarity.

## Core Concepts

### Python essentials (ML-flavored)

- Prefer small pure functions for data transforms.
- Use classes (`nn.Module`) for models and stateful components.
- Use `dataclasses` to manage configuration cleanly.

### NumPy arrays

- `ndarray` has `shape` and `dtype`.
- Broadcasting lets you combine arrays of compatible shapes without manual loops.

Broadcasting rule (informal):

- align shapes from the right
- dimensions must match or be 1

### NumPy â†” PyTorch

- From NumPy to Torch (shares memory): `torch.from_numpy(arr)` (CPU only)
- From Torch to NumPy (CPU): `tensor.detach().cpu().numpy()`

## Worked Example (NumPy shapes + broadcasting + Torch interop)

```python
from __future__ import annotations

import numpy as np
import torch

np.random.seed(0)

x = np.random.randn(4, 3).astype(np.float32)
w = np.array([0.1, 0.2, 0.3], dtype=np.float32)  # (3,)

# Broadcasting: w applies to each row

y = (x * w).sum(axis=1)  # (4,)

print("y:", y)

# NumPy -> Torch (CPU)

xt = torch.from_numpy(x)
wt = torch.from_numpy(w)
yt = (xt * wt).sum(dim=1)
print("max_abs_diff:", float(torch.max(torch.abs(yt - torch.from_numpy(y)))))
```

## Check Your Work

- The script prints a length-4 vector `y`.
- `max_abs_diff` is ~0 (same computation).
- If you try `torch.from_numpy` on a non-contiguous array, PyTorch may copy or raise depending on the case—keep arrays simple.

## Further Reading

- [NumPy broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html)
- [torch.from_numpy](https://pytorch.org/docs/stable/generated/torch.from_numpy.html)
