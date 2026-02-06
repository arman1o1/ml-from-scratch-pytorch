# Chapter 21: Modern NLP with Transformers

## Overview

Transformers are the dominant architecture for NLP because they scale well and handle long-range dependencies through attention. Two major families are:

- **Encoder-only** models (BERT-like): great for understanding tasks.
- **Decoder-only** models (GPT-like): great for generation.

This chapter focuses on the modeling patterns (inputs → embeddings → transformer → logits) and provides a minimal causal language model example in pure PyTorch.

## Learning Objectives

- Understand tokenization at a high level (BPE/WordPiece) and why it matters.
- Explain the difference between encoder-only and decoder-only pretraining objectives.
- Build a tiny decoder-only transformer for next-token prediction.
- Compute cross-entropy loss for language modeling.

## Prerequisites

- Chapter 19 (transformer architecture).

## Core Concepts

### Tokenization (why subwords?)

Natural language has a huge vocabulary. Subword tokenizers (BPE, WordPiece):

- reduce vocabulary size
- handle rare/unknown words by splitting them
- enable sharing morpheme-level structure

### Objectives

- **Masked Language Modeling (MLM)** (BERT-like): predict masked tokens using both left and right context.
- **Causal Language Modeling (CLM)** (GPT-like): predict the next token using only past context (causal mask).

## Worked Example (Tiny causal language model)

This is a minimal educational model trained on random data to show shapes and loss.

```python
from __future__ import annotations

import math

import torch
from torch import nn


def causal_mask(t: int, device: torch.device) -> torch.Tensor:
    # True = keep, False = mask

    m = torch.tril(torch.ones(t, t, device=device, dtype=torch.bool))
    return m


class TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, num_layers: int, num_heads: int) -> None:
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(2048, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=4 * d_model, batch_first=True
        )
        self.blocks = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.ln = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # input_ids: (B, T)

        b, t = input_ids.shape
        device = input_ids.device
        positions = torch.arange(t, device=device).unsqueeze(0).expand(b, t)
        x = self.tok(input_ids) + self.pos(positions)  # (B, T, D)

        # nn.TransformerEncoder expects a float mask with -inf or a bool mask depending on version.

        # Here we use a bool mask where True means "mask out".

        keep = causal_mask(t, device=device)  # (T, T) keep=True on/below diag

        attn_mask = ~keep  # True = mask out

        x = self.blocks(x, mask=attn_mask)
        x = self.ln(x)
        logits = self.lm_head(x)  # (B, T, V)

        return logits


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

vocab_size = 256
model = TinyCausalLM(vocab_size=vocab_size, d_model=64, num_layers=2, num_heads=8).to(device)

B, T = 32, 32
input_ids = torch.randint(0, vocab_size, (B, T), device=device)

logits = model(input_ids)  # (B, T, V)

# Next-token loss: predict token t+1 from position t

targets = input_ids[:, 1:].contiguous()
pred = logits[:, :-1].contiguous().view(-1, vocab_size)
loss = nn.CrossEntropyLoss()(pred, targets.view(-1))
print("loss:", loss.item())
```

## Check Your Work

- The script runs and prints a finite scalar loss.
- `logits` has shape `(B, T, vocab_size)`.
- The loss uses shifted targets (next-token prediction).

## Further Reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [BERT paper](https://arxiv.org/abs/1810.04805)
- [GPT-2 paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
