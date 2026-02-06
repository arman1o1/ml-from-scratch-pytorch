# Chapter 32: Capstone Project

## Overview

The capstone is where you demonstrate that you can build an ML system thoughtfully: you define a real problem, collect and clean data, choose baselines, train models, evaluate honestly, and communicate results.

## Learning Objectives

- Define a problem with a measurable success metric and constraints.
- Design a data + modeling approach with baseline(s) first.
- Run iterative experiments while preventing leakage and overfitting.
- Produce a clear final report and reproducible artifact.

## Prerequisites

- Modules 1–9 (or equivalent experience).

## Core Concepts

### Problem framing

Write down:

- What is the input? What is the output?
- Who uses it and how?
- What is the cost of false positives/false negatives?
- What is the latency/cost constraint?

### Data plan

- Where does data come from?
- How will it be labeled (and validated)?
- How will you split data to reflect deployment reality?
- What privacy/security constraints exist?

### Modeling plan

Start simple:

- baseline (linear/logistic, small CNN/RNN)
- then incrementally add complexity

### Evaluation plan

- choose primary metric(s) and secondary diagnostics
- include calibration if probabilities matter
- run ablations to understand what matters

## Worked Example (Capstone checklist template)

```md

## Capstone Checklist

### 1) Problem

- [ ] One-sentence problem statement
- [ ] Input/output definition
- [ ] Success metric(s)
- [ ] Constraints (latency, memory, cost, fairness)

### 2) Data

- [ ] Data source documented
- [ ] Train/val/test split strategy documented (no leakage)
- [ ] Baseline exploratory analysis done
- [ ] Preprocessing documented and reproducible

### 3) Baseline

- [ ] Simple baseline implemented
- [ ] Baseline metrics reported

### 4) Iteration

- [ ] 3–10 experiments with clear hypotheses
- [ ] Best model selected using validation only
- [ ] Final test evaluation run once

### 5) Deliverables

- [ ] Model artifact saved (weights + config)
- [ ] Inference script or notebook
- [ ] Report (methods, results, limitations)
```

## Check Your Work

- You can reproduce the final training run from scratch with documented commands.
- The test set is not used repeatedly during iteration.
- Limitations and failure modes are explicitly documented.

## Further Reading

- [PyTorch model saving/loading](https://pytorch.org/tutorials/beginner/saving_loading_models.html)
- [PyTorch randomness/reproducibility](https://pytorch.org/docs/stable/notes/randomness.html)
