# Chapter 11: CNN Fundamentals

## Overview

Convolutional Neural Networks (CNNs) are designed for grid-like data such as images. They exploit local structure with convolution kernels and share parameters across spatial locations. This chapter covers the convolution operation, strides/padding, pooling, and how to build CNNs in PyTorch.

## Learning Objectives

- Explain convolution as a sliding-window dot product (cross-correlation in practice).
- Understand kernels, strides, and padding and how they affect output shapes.
- Implement a simple conv2d operation “from scratch” using `unfold`.
- Build a basic CNN with `nn.Conv2d` and pooling layers.

## Prerequisites

- Chapters 08–09 (layers, activations).
- Basic understanding of tensors with shapes `(N, C, H, W)`.

## Core Concepts

### Convolution (cross-correlation)

In deep learning libraries, “convolution” typically uses cross-correlation:

- a kernel slides over the input
- each output value is a dot product between the kernel and the local patch

### Stride and padding

- **Stride**: how far the kernel moves each step.
- **Padding**: add zeros around borders so the kernel can cover edges.

For input height $H$, kernel height $K$, padding $P$, stride $S$:

$$
H_{\text{out}} = \left\lfloor\frac{H + 2P - K}{S}\right\rfloor + 1
$$

(same formula for width).

### Pooling

Pooling reduces spatial resolution:

- `MaxPool2d`: takes maximum in each window
- `AvgPool2d`: takes average in each window

## Worked Example (Conv2d from scratch with unfold)

This demonstrates the mechanics of convolution by turning image patches into columns.

```python
from __future__ import annotations

import torch
import torch.nn.functional as F


def conv2d_from_scratch(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    stride: int = 1,
    padding: int = 0,
) -> torch.Tensor:
    # x: (N, C_in, H, W)

    # weight: (C_out, C_in, K_h, K_w)

    n, c_in, h, w = x.shape
    c_out, c_in_w, k_h, k_w = weight.shape
    if c_in_w != c_in:
        raise ValueError("weight C_in must match x C_in")

    x_cols = F.unfold(x, kernel_size=(k_h, k_w), padding=padding, stride=stride)  # (N, C_in*k_h*k_w, L)

    w_mat = weight.reshape(c_out, -1)  # (C_out, C_in*k_h*k_w)

    # (N, C_out, L)

    out = torch.einsum("oc,ncl->nol", w_mat, x_cols)
    if bias is not None:
        out = out + bias.reshape(1, c_out, 1)

    out_h = (h + 2 * padding - k_h) // stride + 1
    out_w = (w + 2 * padding - k_w) // stride + 1
    return out.reshape(n, c_out, out_h, out_w)


torch.manual_seed(0)
x = torch.randn(2, 1, 5, 5)
w = torch.randn(3, 1, 3, 3)
b = torch.randn(3)

y_ref = F.conv2d(x, w, b, stride=1, padding=1)
y_scratch = conv2d_from_scratch(x, w, b, stride=1, padding=1)

print("max_abs_diff:", (y_ref - y_scratch).abs().max().item())
```

## Worked Example (A tiny CNN in PyTorch)

```python
import torch
from torch import nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = nn.Sequential(
    nn.Conv2d(3, 16, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2),  # H,W / 2

    nn.Conv2d(16, 32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.AdaptiveAvgPool2d((1, 1)),
    nn.Flatten(),
    nn.Linear(32, 10),
).to(device)

x = torch.randn(8, 3, 32, 32, device=device)
logits = model(x)
print("logits shape:", logits.shape)
```

## Check Your Work

- In the from-scratch example, `max_abs_diff` should be near 0 (floating-point tolerance).
- In the CNN example, `logits shape` is `(8, 10)`.

## Further Reading

- [Conv2d](https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html)
- [Pooling layers](https://pytorch.org/docs/stable/nn.html#pooling-layers)
- [unfold](https://pytorch.org/docs/stable/generated/torch.nn.functional.unfold.html)
