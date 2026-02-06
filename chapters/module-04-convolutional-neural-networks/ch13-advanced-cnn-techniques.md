# Chapter 13: Advanced CNN Techniques

## Overview

Modern CNN practice is often less about inventing a new architecture and more about training strategies: transfer learning, fine-tuning, augmentation, and selecting the right model for the problem. This chapter introduces these patterns and previews detection and segmentation concepts.

## Learning Objectives

- Explain transfer learning vs fine-tuning and when each makes sense.
- Freeze and unfreeze parts of a model safely in PyTorch.
- Describe common augmentation strategies and why they help generalization.
- Understand the high-level goals of object detection and segmentation.

## Prerequisites

- Chapter 11 (CNN basics).
- Chapter 07 (optimizers).

## Core Concepts

### Transfer learning & fine-tuning

- **Feature extraction**: freeze a pretrained backbone; train a new head.
- **Fine-tuning**: unfreeze some/all of the backbone and train with a small LR.

Why it works:

- pretrained features capture useful low/mid-level patterns
- you need fewer labeled examples for your task

### Data augmentation

Augmentation should preserve labels while adding realistic variability:

- random crops and flips
- color jitter (for natural images)
- mixup/cutmix (more advanced; requires care)

### Object detection (YOLO concept)

Detection predicts:

- class label(s)
- bounding boxes (x, y, w, h)
YOLO-style models predict many boxes in one forward pass and then apply non-max suppression.

### Segmentation

Segmentation predicts a label per pixel:

- **semantic** segmentation: class per pixel
- **instance** segmentation: separate masks per object
U-Net is a classic architecture for segmentation.

## Worked Example (Freeze a backbone, train a head, then fine-tune)

This example uses a small CNN backbone to illustrate the workflow. In real projects, the backbone is often a pretrained model.

```python
from __future__ import annotations

import torch
from torch import nn


class TinyBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net(x)
        return x.flatten(1)  # (N, 32)


class Classifier(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.backbone = TinyBackbone()
        self.head = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.head(feats)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

model = Classifier(num_classes=10).to(device)

# Fake "dataset"

X = torch.randn(256, 3, 32, 32, device=device)
y = torch.randint(0, 10, (256,), device=device)

# 1) Feature extraction: freeze backbone

for p in model.backbone.parameters():
    p.requires_grad = False

opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

model.train()
for step in range(50):
    opt.zero_grad(set_to_none=True)
    loss = loss_fn(model(X), y)
    loss.backward()
    opt.step()

# 2) Fine-tune: unfreeze backbone with smaller LR

for p in model.backbone.parameters():
    p.requires_grad = True

opt = torch.optim.Adam(model.parameters(), lr=1e-4)
for step in range(20):
    opt.zero_grad(set_to_none=True)
    loss = loss_fn(model(X), y)
    loss.backward()
    opt.step()

print("final_loss:", loss.item())
```

## Check Your Work

- The code runs end-to-end.
- When the backbone is frozen, only the head’s parameters should have gradients.
- When fine-tuning, gradients flow through the entire model.

## Further Reading

- [Transfer learning tutorial (PyTorch)](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
- [torchvision models](https://pytorch.org/vision/stable/models.html)
