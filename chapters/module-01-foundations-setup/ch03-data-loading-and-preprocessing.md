# Chapter 03: Data Loading & Preprocessing

## Overview

Good data pipelines are the difference between a model that trains reliably and a model that is "mysteriously broken." In this chapter you will learn PyTorch's `Dataset` and `DataLoader`, common dataset splitting patterns, normalization/standardization, and practical ways to handle imbalanced data. We also introduce augmentation as a controlled way to expand effective dataset diversity.

## Learning Objectives

- Implement a custom `torch.utils.data.Dataset`.
- Use `DataLoader` to batch, shuffle, and iterate efficiently.
- Create train/validation/test splits reproducibly.
- Normalize features using statistics computed on the training split only.
- Apply simple strategies for class imbalance (weighting, sampling).
- Explain what data augmentation is and when it helps.

## Prerequisites

- Chapter 02 (tensors, devices, autograd basics).

## Core Concepts

### Dataset vs DataLoader

- **Dataset**: defines how to get one example (and its label) by index.
- **DataLoader**: handles batching, shuffling, multiprocessing, and collation into tensors.

### Train/Validation/Test splits

Splits prevent you from "grading your homework" on the same data you trained on.

- **Train**: used to fit parameters.
- **Validation**: used for model selection/hyperparameters.
- **Test**: used once at the end for a final estimate.

Make splits reproducible by seeding randomness.

### Normalization / Standardization

For many models, scaling inputs makes optimization easier.

- Standardization: `x_std = (x - mean) / std`
- Compute `mean` and `std` on the **training split only**, then apply to all splits.

### Imbalanced datasets

If positives are rare, accuracy can be misleading. Common tactics:

- **Class weighting** in the loss (e.g., `pos_weight` for binary BCE).
- **Re-sampling** (over-sample rare class, under-sample common class).
- Use appropriate metrics (precision/recall/F1, PR-AUC).

### Data augmentation (basics)

Augmentation applies label-preserving transformations to inputs.

- Images: random crop/flip/color jitter (often via `torchvision.transforms`).
- Text: token dropout, synonym replacement (careful with meaning).
- Tabular/time series: small noise, jitter, masking (domain-dependent).

## Worked Example (Dataset + DataLoader + normalization + imbalance)

This example uses synthetic tabular data to keep dependencies minimal.

```python
import torch
from torch.utils.data import Dataset, DataLoader

torch.manual_seed(0)

# Synthetic dataset: 10 features, 10% positive class (imbalanced)

n, d = 2000, 10
x = torch.randn(n, d)
y = (torch.rand(n) < 0.10).float().unsqueeze(1)

# Reproducible split

perm = torch.randperm(n)
train_n = int(0.8 * n)
train_idx = perm[:train_n]
val_idx = perm[train_n:]

# Compute normalization stats on training split only

x_train = x[train_idx]
mean = x_train.mean(dim=0)
std = x_train.std(dim=0).clamp_min(1e-6)


class TabularDataset(Dataset):
    def __init__(self, x, y, indices, mean, std, augment=False):
        self.x = x
        self.y = y
        self.indices = indices
        self.mean = mean
        self.std = std
        self.augment = augment

    def __len__(self):
        return self.indices.numel()

    def __getitem__(self, idx):
        i = self.indices[idx]
        xi = (self.x[i] - self.mean) / self.std
        if self.augment:
            xi = xi + 0.01 * torch.randn_like(xi)
        return xi, self.y[i]


train_ds = TabularDataset(x, y, train_idx, mean, std, augment=True)
val_ds = TabularDataset(x, y, val_idx, mean, std, augment=False)

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
xb, yb = next(iter(train_loader))
print("batch shapes:", xb.shape, yb.shape)
print("batch label mean (should be ~0.10):", yb.float().mean().item())

# Handle imbalance with pos_weight in BCEWithLogitsLoss

y_train = y[train_idx]
pos = y_train.sum()
neg = y_train.numel() - pos
pos_weight = (neg / pos.clamp_min(1)).to(torch.float32).reshape(1)
loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
print("pos_weight:", pos_weight.item())
```

### What you should notice

- The `Dataset` is responsible for normalization (and optional augmentation).
- Normalization stats come only from the training split.
- `pos_weight` increases the penalty for misclassifying rare positives.

## Check Your Work

- The script prints a batch shape like `(64, 10)` for features and `(64, 1)` for labels.
- `batch label mean` is near 0.10 (it will vary slightly by batch).
- `pos_weight` is > 1.0 for imbalanced positives.

## Further Reading

- [torch.utils.data](https://pytorch.org/docs/stable/data.html)
- [DataLoader](https://pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader)
