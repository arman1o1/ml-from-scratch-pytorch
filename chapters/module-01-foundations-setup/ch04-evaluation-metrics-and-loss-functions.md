# Chapter 04: Evaluation Metrics & Loss Functions

## Overview

Loss functions and metrics answer different questions:

- A **loss** is what you optimize during training (via gradients).
- A **metric** is what you report to understand model performance (often non-differentiable).

In this chapter you will learn common classification and regression metrics, how to interpret a confusion matrix, and how to write simple custom loss functions in PyTorch.

## Learning Objectives

- Distinguish losses from metrics and choose each appropriately.
- Compute common classification metrics (accuracy, precision, recall, F1).
- Interpret a confusion matrix and understand threshold effects.
- Compute common regression metrics (MSE, MAE, RMSE, R^2).
- Explain what ROC-AUC measures and compute a simple ROC-AUC from scores.
- Implement a custom loss function in PyTorch.

## Prerequisites

- Chapter 02 (tensors, no_grad).
- Comfort with basic probability/ratios is helpful.

## Core Concepts

### Classification metrics

For binary classification (positive/negative), define:

- **TP**: predicted positive, actually positive
- **TN**: predicted negative, actually negative
- **FP**: predicted positive, actually negative
- **FN**: predicted negative, actually positive

From these:

- **Accuracy** = (TP + TN) / (TP + TN + FP + FN)
- **Precision** = TP / (TP + FP) (how many predicted positives were correct?)
- **Recall** = TP / (TP + FN) (how many actual positives did we find?)
- **F1** = harmonic mean of precision and recall

**AUC-ROC** measures how well scores rank positives above negatives across all thresholds. It is especially useful when you care about ranking quality, not a single threshold.

### Regression metrics

- **MSE**: mean squared error (penalizes large errors).
- **MAE**: mean absolute error (more robust to outliers than MSE).
- **RMSE**: sqrt(MSE) in original units.
- **R^2**: "variance explained" relative to predicting the mean.

### Loss functions (training objective)

Common choices:

- Classification: `BCEWithLogitsLoss`, `CrossEntropyLoss`
- Regression: `MSELoss`, `L1Loss`, `SmoothL1Loss` (Huber)

Losses are differentiable; metrics often are not (due to thresholds/argmax).

## Worked Example (metrics + custom loss)

```python
import torch


def confusion_matrix_binary(y_true, y_pred):
    y_true = y_true.to(torch.int64)
    y_pred = y_pred.to(torch.int64)
    tp = ((y_true == 1) & (y_pred == 1)).sum().to(torch.float32)
    tn = ((y_true == 0) & (y_pred == 0)).sum().to(torch.float32)
    fp = ((y_true == 0) & (y_pred == 1)).sum().to(torch.float32)
    fn = ((y_true == 1) & (y_pred == 0)).sum().to(torch.float32)
    return tp, tn, fp, fn


def classification_metrics(tp, tn, fp, fn):
    precision = tp / (tp + fp).clamp_min(1.0)
    recall = tp / (tp + fn).clamp_min(1.0)
    f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1e-12)
    acc = (tp + tn) / (tp + tn + fp + fn).clamp_min(1.0)
    return acc.item(), precision.item(), recall.item(), f1.item()


def roc_auc(y_true, y_score):
    # Minimal ROC-AUC for binary labels (0/1) and continuous scores.

    # For production, consider torchmetrics or sklearn for more features/edge cases.

    y_true = y_true.to(torch.float32).detach().cpu()
    y_score = y_score.to(torch.float32).detach().cpu()

    order = torch.argsort(y_score, descending=True)
    y_true = y_true[order]

    pos = y_true.sum()
    neg = y_true.numel() - pos
    tpr = torch.cumsum(y_true, dim=0) / pos.clamp_min(1.0)
    fpr = torch.cumsum(1.0 - y_true, dim=0) / neg.clamp_min(1.0)

    # Include the origin (0,0) for integration.

    tpr = torch.cat([torch.tensor([0.0]), tpr])
    fpr = torch.cat([torch.tensor([0.0]), fpr])
    return torch.trapz(tpr, fpr).item()


def regression_metrics(y_true, y_pred):
    y_true = y_true.to(torch.float32)
    y_pred = y_pred.to(torch.float32)
    mse = torch.mean((y_true - y_pred) ** 2)
    mae = torch.mean((y_true - y_pred).abs())
    rmse = torch.sqrt(mse)
    ss_res = torch.sum((y_true - y_pred) ** 2)
    ss_tot = torch.sum((y_true - y_true.mean()) ** 2).clamp_min(1e-12)
    r2 = 1.0 - (ss_res / ss_tot)
    return mse.item(), mae.item(), rmse.item(), r2.item()


def weighted_mse(y_pred, y_true, weights):
    # Example custom loss: per-example weights (same shape as y).

    return (weights * (y_pred - y_true) ** 2).mean()


torch.manual_seed(0)

# Binary classification demo

y_true = torch.tensor([0, 1, 0, 1, 1, 0, 0, 1])
scores = torch.rand(y_true.numel())
y_pred = (scores > 0.5).to(torch.int64)

tp, tn, fp, fn = confusion_matrix_binary(y_true, y_pred)
acc, prec, rec, f1 = classification_metrics(tp, tn, fp, fn)
auc = roc_auc(y_true, scores)
print(f"confusion: TP={int(tp)} TN={int(tn)} FP={int(fp)} FN={int(fn)}")
print(f"accuracy={acc:.3f} precision={prec:.3f} recall={rec:.3f} f1={f1:.3f} auc={auc:.3f}")

# Regression demo

yt = torch.linspace(0, 1, steps=20)
yp = yt + 0.1 * torch.randn_like(yt)
mse, mae, rmse, r2 = regression_metrics(yt, yp)
print(f"mse={mse:.4f} mae={mae:.4f} rmse={rmse:.4f} r2={r2:.3f}")

# Custom loss demo

weights = torch.ones_like(yt)
weights[:5] = 5.0  # emphasize early points

print("weighted_mse:", weighted_mse(yp, yt, weights).item())
```

### What you should notice

- Metrics depend on thresholds (e.g., `scores > 0.5`), so they can change without the model changing.
- AUC uses scores directly and summarizes ranking quality across thresholds.
- Custom losses are just PyTorch tensor expressions (they must return a scalar).

## Check Your Work

- Confusion matrix counts add up to 8 in the demo.
- All classification metrics print values between 0 and 1.
- `auc` prints a value between 0 and 1.
- Regression metrics print reasonable numbers; `rmse` is `sqrt(mse)`.

## Further Reading

- [PyTorch losses](https://pytorch.org/docs/stable/nn.html#loss-functions)
- [TorchMetrics](https://torchmetrics.readthedocs.io/)
- [scikit-learn metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)
