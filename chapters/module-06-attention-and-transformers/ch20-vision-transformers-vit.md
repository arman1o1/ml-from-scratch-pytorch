# Chapter 20: Vision Transformers (ViT)

## Overview

Vision Transformers (ViT) apply the transformer idea to images by turning an image into a sequence of patch embeddings. Instead of convolutions, ViT relies on self-attention to mix information globally across patches.

## Learning Objectives

- Explain how images are converted into patch tokens.
- Implement a patch embedding layer in PyTorch.
- Build a minimal ViT forward pass (class token + positional embeddings + encoder blocks).
- Understand the tradeoffs vs CNNs (data requirements, inductive bias).

## Prerequisites

- Chapter 11 (image tensors `(N, C, H, W)`).
- Chapter 19 (transformer blocks).

## Core Concepts

### Patching images

Given an image `(C, H, W)` and patch size `P`, split into `(H/P) * (W/P)` patches.
Each patch is flattened and projected into a `d_model` embedding.

### Class token

A learned `[CLS]` token is prepended to the patch sequence; its final representation is used for classification.

### Positional embeddings

Because attention is permutation-invariant, add positional embeddings for patch positions (learned or sinusoidal).

### CNN vs ViT (intuition)

- CNNs bake in locality and translation invariance (strong inductive bias).
- ViTs are more flexible but often need more data/regularization to match CNNs.

## Worked Example (Patch embedding + minimal ViT forward)

```python
from __future__ import annotations

import torch
from torch import nn


class PatchEmbed(nn.Module):
    def __init__(self, img_size: int, patch_size: int, in_chans: int, d_model: int) -> None:
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError("img_size must be divisible by patch_size")
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2

        # Conv2d with stride=patch_size is an efficient patchify + linear projection

        self.proj = nn.Conv2d(in_chans, d_model, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)

        x = self.proj(x)  # (B, D, H/P, W/P)

        x = x.flatten(2).transpose(1, 2)  # (B, N, D)

        return x


class TinyViT(nn.Module):
    def __init__(self, img_size: int = 32, patch_size: int = 4, d_model: int = 64, num_heads: int = 8) -> None:
        super().__init__()
        self.patch = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=3, d_model=d_model)
        n = self.patch.num_patches

        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, n + 1, d_model))

        self.block = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=4 * d_model, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 10)

        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        x = self.patch(x)  # (B, N, D)

        cls = self.cls.expand(b, -1, -1)  # (B, 1, D)

        x = torch.cat([cls, x], dim=1)  # (B, 1+N, D)

        x = x + self.pos
        x = self.block(x)
        x = self.norm(x)
        cls_out = x[:, 0]
        return self.head(cls_out)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

model = TinyViT(img_size=32, patch_size=4, d_model=64, num_heads=8).to(device)
imgs = torch.randn(8, 3, 32, 32, device=device)
logits = model(imgs)
print("logits shape:", logits.shape)
```

## Check Your Work

- `logits shape` is `(8, 10)`.
- If you change `patch_size`, `num_patches` changes accordingly.
- The model runs on CPU or CUDA.

## Further Reading

- [An Image is Worth 16x16 Words (ViT paper)](https://arxiv.org/abs/2010.11929)
- [torchvision ViT models](https://pytorch.org/vision/stable/models.html)
