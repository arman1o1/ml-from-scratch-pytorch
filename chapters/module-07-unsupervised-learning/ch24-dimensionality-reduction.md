# Chapter 24: Dimensionality Reduction

## Overview

Dimensionality reduction maps high-dimensional data to a lower-dimensional representation while preserving useful structure. It helps with visualization, compression, noise reduction, and sometimes improves downstream learning.

## Learning Objectives

- Explain PCA and implement it using SVD in PyTorch.
- Understand the purpose of t-SNE and UMAP at a high level (visualization-focused).
- Build a simple autoencoder for learned compression.
- Know when each approach is appropriate (linear vs nonlinear, global vs local structure).

## Prerequisites

- Chapter 02 (tensors).
- Chapter 09 (basic neural networks).

## Core Concepts

### PCA (Principal Component Analysis)

PCA finds orthogonal directions (components) that capture maximum variance.
Key properties:

- linear method
- fast and stable via SVD
- useful baseline for compression/visualization

### t-SNE and UMAP (high level)

- **t-SNE**: emphasizes local neighborhoods, great for 2D/3D visualization; distances are not globally meaningful.
- **UMAP**: also neighborhood-based, often faster and preserves more global structure than t-SNE.

In practice, both are usually applied after PCA to ~50 dims first.

### Autoencoders

Autoencoders learn an encoder $f$ and decoder $g$:

$$
z = f(x),\quad \hat{x} = g(z)
$$

They can learn nonlinear compressions but may overfit; regularization helps.

## Worked Example (PCA with SVD)

```python
from __future__ import annotations

import torch


def pca(x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    PCA via SVD on centered data.

    Returns:
      z: (N, k) projected data
      components: (k, D) principal directions
      mean: (D,) data mean used for centering
    """
    if x.dim() != 2:
        raise ValueError("x must be (N, D)")
    n, d = x.shape
    if not (1 <= k <= d):
        raise ValueError("k must be between 1 and D")

    mean = x.mean(dim=0)
    xc = x - mean
    # SVD: xc = U S Vh, components are rows of Vh

    _u, _s, vh = torch.linalg.svd(xc, full_matrices=False)
    components = vh[:k]  # (k, D)

    z = xc @ components.t()  # (N, k)

    return z, components, mean


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

x = torch.randn(1024, 20, device=device)
z, comps, mean = pca(x, k=3)
print("z shape:", z.shape)
print("components shape:", comps.shape)
```

## Worked Example (Autoencoder compression)

```python
from __future__ import annotations

import torch
from torch import nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

# Synthetic data

x = torch.randn(4096, 50, device=device)

encoder = nn.Sequential(nn.Linear(50, 32), nn.ReLU(), nn.Linear(32, 8)).to(device)
decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 50)).to(device)

opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=1e-3)
loss_fn = nn.MSELoss()

for step in range(200):
    opt.zero_grad(set_to_none=True)
    z = encoder(x)
    x_hat = decoder(z)
    loss = loss_fn(x_hat, x)
    loss.backward()
    opt.step()

print("recon_loss:", loss.item())
print("z shape:", z.shape)
```

## Check Your Work

- PCA example prints `z shape: (1024, 3)`.
- Autoencoder example prints a finite reconstruction loss and `z shape: (4096, 8)`.
- If you reduce the bottleneck from 8 → 2, reconstruction becomes worse (loss increases).

## Further Reading

- [PCA (Wikipedia)](https://en.wikipedia.org/wiki/Principal_component_analysis)
- [t-SNE paper](https://www.jmlr.org/papers/v9/vandermaaten08a.html)
- [UMAP paper](https://arxiv.org/abs/1802.03426)
