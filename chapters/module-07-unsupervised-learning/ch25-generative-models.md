# Chapter 25: Generative Models

## Overview

Generative models learn to model the data distribution $p(x)$ (or a related objective) so they can generate new samples that resemble the training data. This chapter covers two major families:

- **Variational Autoencoders (VAE)**: probabilistic autoencoders with a latent space.
- **Generative Adversarial Networks (GAN)**: a generator trained via an adversarial discriminator.

## Learning Objectives

- Explain the latent variable view of VAEs and the ELBO objective (high level).
- Implement a minimal VAE on synthetic data.
- Explain GAN training as a minimax game and implement a tiny GAN.
- Recognize common GAN stability issues and practical mitigations.

## Prerequisites

- Chapter 09 (MLPs).
- Chapter 04 (losses, metrics).

## Core Concepts

### VAE intuition (high level)

VAE learns:

- encoder $q_\phi(z \mid x)$: maps data to a distribution over latents
- decoder $p_\theta(x \mid z)$: reconstructs data from latent samples

Objective: reconstruction + KL regularization to keep latents close to a prior (often standard normal).

### GAN intuition

GAN trains:

- **Generator** $G(z)$: maps noise $z$ to samples
- **Discriminator** $D(x)$: outputs a score/probability that $x$ is real

Training is fragile because both networks co-evolve.

Common stability tips:

- use non-saturating loss for the generator
- avoid overly powerful discriminator early
- use gradient penalty / spectral norm (advanced)
- monitor mode collapse (generator outputs little diversity)

## Worked Example (Tiny VAE on 2D data)

```python
from __future__ import annotations

import torch
from torch import nn


class VAE(nn.Module):
    def __init__(self, x_dim: int = 2, z_dim: int = 2, hidden: int = 64) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(x_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.mu = nn.Linear(hidden, z_dim)
        self.logvar = nn.Linear(hidden, z_dim)

        self.dec = nn.Sequential(nn.Linear(z_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, x_dim))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(x)
        return self.mu(h), self.logvar(h)

    def reparam(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparam(mu, logvar)
        x_hat = self.dec(z)
        return x_hat, mu, logvar


def vae_loss(x: torch.Tensor, x_hat: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    recon = torch.mean((x_hat - x) ** 2)
    # KL divergence between N(mu, sigma^2) and N(0,1)

    kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
    return recon + 0.1 * kl


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

# Synthetic "two moons"-ish blobs (simple)

n = 4096
x1 = torch.randn(n // 2, 2, device=device) + torch.tensor([2.0, 0.0], device=device)
x2 = torch.randn(n // 2, 2, device=device) + torch.tensor([-2.0, 0.0], device=device)
x = torch.cat([x1, x2], dim=0)

model = VAE(x_dim=2, z_dim=2, hidden=64).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

for step in range(300):
    opt.zero_grad(set_to_none=True)
    x_hat, mu, logvar = model(x)
    loss = vae_loss(x, x_hat, mu, logvar)
    loss.backward()
    opt.step()

with torch.no_grad():
    # sample from prior

    z = torch.randn(1024, 2, device=device)
    samples = model.dec(z)

print("loss:", loss.item())
print("samples shape:", samples.shape)
```

## Worked Example (Tiny GAN on 2D points)

```python
from __future__ import annotations

import torch
from torch import nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

# Real data: mixture of Gaussians in 2D

n = 4096
centers = torch.tensor([[2.0, 2.0], [-2.0, 2.0], [0.0, -2.0]], device=device)
idx = torch.randint(0, centers.size(0), (n,), device=device)
real = centers[idx] + 0.5 * torch.randn(n, 2, device=device)

z_dim = 8
G = nn.Sequential(nn.Linear(z_dim, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2)).to(device)
D = nn.Sequential(nn.Linear(2, 64), nn.LeakyReLU(0.2), nn.Linear(64, 64), nn.LeakyReLU(0.2), nn.Linear(64, 1)).to(device)

opt_g = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_d = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
loss_fn = nn.BCEWithLogitsLoss()

batch = 256
for step in range(500):
    # --- Discriminator ---

    opt_d.zero_grad(set_to_none=True)
    ridx = torch.randint(0, n, (batch,), device=device)
    x_real = real[ridx]
    z = torch.randn(batch, z_dim, device=device)
    x_fake = G(z).detach()

    d_real = D(x_real)
    d_fake = D(x_fake)
    y_real = torch.ones_like(d_real)
    y_fake = torch.zeros_like(d_fake)
    d_loss = loss_fn(d_real, y_real) + loss_fn(d_fake, y_fake)
    d_loss.backward()
    opt_d.step()

    # --- Generator (non-saturating) ---

    opt_g.zero_grad(set_to_none=True)
    z = torch.randn(batch, z_dim, device=device)
    x_fake = G(z)
    g_loss = loss_fn(D(x_fake), torch.ones(batch, 1, device=device))
    g_loss.backward()
    opt_g.step()

print("d_loss:", d_loss.item(), "g_loss:", g_loss.item())
```

## Check Your Work

- Both scripts run and print finite losses.
- For the GAN, losses will fluctuate; training is not monotonic.
- If the discriminator becomes perfect early (very low `d_loss`), generator learning can stall.

## Further Reading

- [VAE paper](https://arxiv.org/abs/1312.6114)
- [GAN paper](https://arxiv.org/abs/1406.2661)
- [DCGAN paper](https://arxiv.org/abs/1511.06434)
