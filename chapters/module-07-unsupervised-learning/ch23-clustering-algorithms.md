# Chapter 23: Clustering Algorithms

## Overview

Clustering groups data points so that items in the same group are more similar to each other than to items in other groups. Unlike classification, there are no labels—so evaluation and “correctness” depend heavily on domain context.

## Learning Objectives

- Explain what clustering is and when it is appropriate.
- Implement K-Means from scratch using PyTorch tensors.
- Understand the high-level ideas behind hierarchical clustering and DBSCAN.
- Know common failure modes (scale sensitivity, non-spherical clusters, noise/outliers).

## Prerequisites

- Chapter 02 (tensors, broadcasting).
- Basic geometry (distance, norms).

## Core Concepts

### K-Means

K-Means alternates between:

1. **Assign** each point to the nearest centroid.
2. **Update** each centroid as the mean of assigned points.

Assumptions/limitations:

- Prefers roughly spherical clusters in Euclidean space.
- Sensitive to feature scaling.
- Requires choosing $K$.

### Hierarchical clustering (high level)

Build a tree of clusters:

- **Agglomerative**: start with each point as a cluster; repeatedly merge closest clusters.
- Linkage choices (single/complete/average) change results.

### DBSCAN (high level)

Density-based clustering:

- Finds dense regions separated by low-density gaps.
- Can identify noise/outliers.
- Works well for non-spherical clusters, but needs sensible distance scale (`eps`).

## Worked Example (K-Means from scratch in PyTorch)

```python
from __future__ import annotations

import torch


def kmeans(
    x: torch.Tensor,  # (N, D)

    k: int,
    iters: int = 20,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
      centroids: (K, D)
      assignments: (N,) int64 in [0, K)
    """
    if x.dim() != 2:
        raise ValueError("x must be (N, D)")
    n = x.size(0)
    if not (1 <= k <= n):
        raise ValueError("k must be between 1 and N")

    g = torch.Generator(device=x.device)
    g.manual_seed(seed)
    idx = torch.randperm(n, generator=g, device=x.device)[:k]
    centroids = x[idx].clone()

    for _ in range(iters):
        # distances: (N, K)

        # using (x - c)^2 = x^2 + c^2 - 2xc for efficiency

        x2 = (x ** 2).sum(dim=1, keepdim=True)          # (N, 1)

        c2 = (centroids ** 2).sum(dim=1).unsqueeze(0)   # (1, K)

        distances = x2 + c2 - 2.0 * (x @ centroids.t())

        assignments = distances.argmin(dim=1)  # (N,)

        # Update centroids

        new_centroids = torch.zeros_like(centroids)
        counts = torch.zeros(k, device=x.device, dtype=torch.long)
        for j in range(k):
            mask = assignments == j
            counts[j] = mask.sum()
            if counts[j] > 0:
                new_centroids[j] = x[mask].mean(dim=0)
            else:
                # Reinitialize empty cluster to a random point

                new_centroids[j] = x[torch.randint(0, n, (1,), generator=g, device=x.device)].squeeze(0)
        centroids = new_centroids

    return centroids, assignments


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

# Synthetic 2D blobs

n = 1500
c1 = torch.randn(n // 3, 2, device=device) + torch.tensor([2.0, 2.0], device=device)
c2 = torch.randn(n // 3, 2, device=device) + torch.tensor([-2.0, 2.0], device=device)
c3 = torch.randn(n // 3, 2, device=device) + torch.tensor([0.0, -2.0], device=device)
x = torch.cat([c1, c2, c3], dim=0)

centroids, assign = kmeans(x, k=3, iters=25, seed=0)
print("centroids:", centroids.detach().cpu())
print("cluster sizes:", torch.bincount(assign).detach().cpu())
```

## Check Your Work

- The script runs and prints 3 centroids and 3 cluster sizes that sum to `n`.
- If you set `k=2`, two clusters may merge blobs.
- If you scale one feature strongly, K-Means results can change (feature scaling matters).

## Further Reading

- [K-means (Wikipedia)](https://en.wikipedia.org/wiki/K-means_clustering)
- [DBSCAN (Wikipedia)](https://en.wikipedia.org/wiki/DBSCAN)
