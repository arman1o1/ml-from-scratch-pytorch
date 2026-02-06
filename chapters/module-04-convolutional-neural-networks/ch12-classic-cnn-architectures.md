# Chapter 12: Classic CNN Architectures

## Overview

CNN architecture design evolved quickly from shallow networks (LeNet) to deep stacks (VGG) and then to residual learning (ResNet). Modern families (EfficientNet, ConvNeXt) emphasize scaling, optimization stability, and architectural simplicity.

## Learning Objectives

- Recognize the design ideas behind LeNet, VGG, and ResNet.
- Understand why skip connections enable deeper networks.
- Implement a simple residual block in PyTorch.
- Know when to choose small vs large architectures based on constraints.

## Prerequisites

- Chapter 11 (Conv2d, pooling).
- Chapter 10 (residual connections concept).

## Core Concepts

### LeNet (historical context)

Key ideas:

- small conv layers + pooling
- fully connected classifier head
- designed for early digit recognition tasks

### AlexNet and VGG

Key ideas:

- deeper networks and more channels
- heavy use of ReLU
- VGG: repeated `3x3` conv blocks, simple and uniform

### ResNet (skip connections)

Key idea:

- learn residuals: `x + f(x)`
- improves gradient flow and training stability

### EfficientNet and ConvNeXt (modern notes)

- **EfficientNet**: compound scaling of depth/width/resolution + mobile-friendly blocks.
- **ConvNeXt**: modernizes CNNs with transformer-inspired training/normalization choices.

## Worked Example (A minimal ResNet-style block)

```python
from __future__ import annotations

import torch
from torch import nn


class BasicResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(x + out)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
block = BasicResBlock(channels=32).to(device)
x = torch.randn(4, 32, 16, 16, device=device)
y = block(x)
print("out shape:", y.shape)
```

## Check Your Work

- The block runs and preserves shape: input `(N, C, H, W)` → output `(N, C, H, W)`.
- If you remove the skip connection (`x + out`), very deep stacks tend to train worse.

## Further Reading

- [Deep Residual Learning for Image Recognition (ResNet paper)](https://arxiv.org/abs/1512.03385)
- [LeNet-5](http://yann.lecun.com/exdb/lenet/)
- [ConvNeXt paper](https://arxiv.org/abs/2201.03545)
