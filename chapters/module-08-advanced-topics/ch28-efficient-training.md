# Chapter 28: Efficient Training

## Overview

Training efficiency is about speed *and* stability under hardware constraints. Techniques like mixed precision, gradient accumulation, checkpointing, and early stopping help you train larger models or train faster on the same hardware.

## Learning Objectives

- Use mixed precision safely with `torch.amp` (when CUDA is available).
- Implement gradient accumulation to simulate larger batch sizes.
- Save and load checkpoints for recovery and reproducibility.
- Understand early stopping at a high level and when to apply it.

## Prerequisites

- Chapter 07 (optimizers).
- Chapter 09 (models).

## Core Concepts

### Mixed precision (FP16/BF16)

Mixed precision runs parts of the model in lower precision to speed up training and reduce memory, while keeping critical parts (like loss scaling) stable.

In PyTorch:

- `autocast` runs eligible ops in lower precision.
- `GradScaler` prevents underflow in FP16 gradients.

### Gradient accumulation

If GPU memory limits batch size, you can accumulate gradients over multiple micro-batches:

1. forward/backward on micro-batch
2. do *not* step optimizer yet
3. repeat `accum_steps` times
4. step optimizer once

### Checkpointing

Save:

- model weights (`state_dict`)
- optimizer state
- epoch/step counters
Optionally also save RNG states for exact reproducibility.

### Early stopping (high level)

Stop training when validation metric stops improving for `patience` epochs/steps. Prevents overfitting and saves compute.

## Worked Example (AMP + gradient accumulation + checkpointing)

```python
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

model = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 10)).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

use_amp = device.type == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

accum_steps = 4
batch = 128

for step in range(40):
    # fake data

    x = torch.randn(batch, 64, device=device)
    y = torch.randint(0, 10, (batch,), device=device)

    with torch.amp.autocast("cuda", enabled=use_amp):
        logits = model(x)
        loss = loss_fn(logits, y) / accum_steps

    scaler.scale(loss).backward()

    if (step + 1) % accum_steps == 0:
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

ckpt = {
    "model": model.state_dict(),
    "optimizer": opt.state_dict(),
}
Path("checkpoints").mkdir(exist_ok=True)
torch.save(ckpt, "checkpoints/example.pt")
print("saved checkpoints/example.pt")
```

## Check Your Work

- The script runs on CPU or CUDA.
- On CUDA, AMP is enabled; on CPU, it silently runs in full precision.
- A file `checkpoints/example.pt` is created.

## Further Reading

- [AMP recipe](https://pytorch.org/docs/stable/amp.html)
- [Checkpointing tutorial](https://pytorch.org/tutorials/beginner/saving_loading_models.html)
