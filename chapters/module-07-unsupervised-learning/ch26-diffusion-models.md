# Chapter 26: Diffusion Models

## Overview

Diffusion models generate data by starting from noise and iteratively denoising. Training teaches a neural network to predict the noise (or score) added at each step. Modern text-to-image systems (like Stable Diffusion) are built on diffusion principles.

## Learning Objectives

- Explain the forward noising process and the reverse denoising process.
- Implement a tiny DDPM-style noise prediction model on synthetic data.
- Understand the role of a noise schedule $\beta_t$.
- Recognize why U-Nets are common for image diffusion (high level).

## Prerequisites

- Chapter 09 (MLPs) and Chapter 11 (for image diffusion context).

## Core Concepts

### Forward process (noising)

At each step $t$, add a little noise:

$$
x_t = \sqrt{\alpha_t} x_{t-1} + \sqrt{1-\alpha_t}\,\epsilon,\quad \epsilon \sim \mathcal{N}(0, I)
$$

where $\alpha_t = 1 - \beta_t$.

### Reverse process (denoising)

Learn a model $\epsilon_\theta(x_t, t)$ that predicts the noise $\epsilon$. If the model can predict noise well, you can iteratively remove it to sample from the data distribution.

### Noise schedules

$\beta_t$ controls how quickly you destroy signal. Schedules can be linear or cosine; schedule choice affects sample quality and stability.

## Worked Example (Tiny diffusion noise predictor on 2D data)

This is an educational demo that predicts noise on simple 2D points.

```python
from __future__ import annotations

import torch
from torch import nn


def make_linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, steps=timesteps)


class NoisePredictor(nn.Module):
    def __init__(self, x_dim: int = 2, t_dim: int = 32, hidden: int = 128) -> None:
        super().__init__()
        self.t_embed = nn.Embedding(1024, t_dim)
        self.net = nn.Sequential(
            nn.Linear(x_dim + t_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, x_dim),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        te = self.t_embed(t)  # (B, t_dim)

        h = torch.cat([x_t, te], dim=-1)
        return self.net(h)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

# Data: mixture of Gaussians (2D)

n = 8192
centers = torch.tensor([[2.0, 2.0], [-2.0, 2.0], [0.0, -2.0]], device=device)
idx = torch.randint(0, centers.size(0), (n,), device=device)
x0 = centers[idx] + 0.5 * torch.randn(n, 2, device=device)

T = 100
betas = make_linear_beta_schedule(T).to(device)
alphas = 1.0 - betas
alpha_bar = torch.cumprod(alphas, dim=0)  # (T,)

model = NoisePredictor().to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

batch = 256
for step in range(800):
    opt.zero_grad(set_to_none=True)
    bidx = torch.randint(0, n, (batch,), device=device)
    t = torch.randint(0, T, (batch,), device=device)

    eps = torch.randn(batch, 2, device=device)
    ab = alpha_bar[t].unsqueeze(1)  # (B, 1)

    x_t = torch.sqrt(ab) * x0[bidx] + torch.sqrt(1.0 - ab) * eps

    eps_hat = model(x_t, t)
    loss = loss_fn(eps_hat, eps)
    loss.backward()
    opt.step()

print("train_loss:", loss.item())
```

## Check Your Work

- The script runs and prints a finite `train_loss`.
- If you increase training steps, loss typically decreases (slowly).
- Sampling (reverse process) requires additional math; start with noise prediction training first.

## Further Reading

- [DDPM paper](https://arxiv.org/abs/2006.11239)
- [Stable Diffusion](https://arxiv.org/abs/2112.10752)
