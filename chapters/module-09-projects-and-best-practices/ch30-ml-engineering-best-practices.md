# Chapter 30: ML Engineering Best Practices

## Overview

Training a model is only part of building an ML system. Good ML engineering makes results reproducible, experiments comparable, debugging faster, and deployment safer. This chapter focuses on practical habits you can apply from day one.

## Learning Objectives

- Set up reproducibility basics (seeds, deterministic settings, versioning).
- Track experiments (metrics, configs, artifacts) in a lightweight way.
- Understand cross-validation and when it is appropriate.
- Apply debugging tactics for ML models (sanity checks, overfit a batch, gradient checks).

## Prerequisites

- Earlier chapters with training loops (Modules 2–8).

## Core Concepts

### Reproducibility

Reproducibility is layered:

- same code + same data + same random seeds
- fixed environment (Python/PyTorch versions, CUDA driver, dependencies)
- controlled nondeterminism (some GPU ops are inherently nondeterministic)

### Experiment tracking (lightweight)

At minimum, log:

- run ID
- git commit hash (if using git)
- hyperparameters
- train/val metrics over time
- model checkpoint paths

Tools:

- TensorBoard
- Weights & Biases (W&B)
- simple CSV/JSON logs (fine for “from scratch” projects)

### Hyperparameter tuning (high level)

Common strategies:

- grid search (small spaces)
- random search (strong baseline)
- Bayesian optimization (e.g., Optuna)

### Cross-validation

Useful when data is small. Be careful with leakage:

- standard k-fold for iid data
- time series CV must respect time ordering
- group CV when examples share entities (users/patients)

### Debugging tactics

- **Overfit a tiny subset** (e.g., 32 examples): if you can’t, something is wrong.
- **Check labels** (shape/dtype, class mapping).
- **Inspect loss**: does it decrease? are gradients non-zero?
- **Baseline**: compare to a simple model (linear/logistic).

## Worked Example (Reproducible setup + structured logging)

```python
from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RunConfig:
    seed: int = 0
    lr: float = 1e-3
    batch_size: int = 128


def set_reproducible(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Optional: stronger determinism (can slow training)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_logger() -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    return logging.getLogger("train")


cfg = RunConfig(seed=42, lr=3e-4, batch_size=256)
set_reproducible(cfg.seed)
log = make_logger()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log.info("device=%s seed=%d lr=%g batch=%d", device, cfg.seed, cfg.lr, cfg.batch_size)
```

## Check Your Work

- Runs print a consistent config header at startup.
- If you rerun with the same seed and fixed environment, early training curves should be similar.

## Further Reading

- [Reproducibility (PyTorch docs)](https://pytorch.org/docs/stable/notes/randomness.html)
- [TensorBoard with PyTorch](https://pytorch.org/tutorials/recipes/recipes/tensorboard_with_pytorch.html)
