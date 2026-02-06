# Chapter 14: Embeddings & Representations

## Overview

An embedding is a learned vector representation of an item (a word, a token, an image, a user, etc.). Good representations make downstream tasks easier by clustering similar items and separating dissimilar ones in vector space.

## Learning Objectives

- Explain what an embedding is and why it’s useful.
- Use `nn.Embedding` to map token IDs to vectors.
- Build simple sequence representations (mean pooling, last hidden state).
- Understand similarity in embedding space (cosine similarity).

## Prerequisites

- Chapter 09 (MLPs).
- Basic understanding of categorical vs continuous inputs.

## Core Concepts

### Why embeddings?

Categorical IDs (like word IDs) have no inherent numeric meaning. Embeddings learn a continuous space where:

- related items end up nearby
- arithmetic and similarity can become meaningful for downstream models

### Token embeddings

`nn.Embedding(vocab_size, dim)` is a lookup table:

- input: integer token IDs
- output: vectors of size `dim`

### Representing sequences

Common simple strategies:

- mean pool: average over token embeddings
- max pool: max over tokens
- use a sequence model (RNN/LSTM/Transformer) to produce contextual representations

## Worked Example (Token embeddings + pooled sentence vectors)

```python
import torch
import torch.nn.functional as F
from torch import nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

vocab_size = 1000
embed_dim = 64
embedding = nn.Embedding(vocab_size, embed_dim).to(device)

# Batch of token IDs: (batch, seq)

tokens = torch.randint(0, vocab_size, (32, 20), device=device)
tok_vecs = embedding(tokens)  # (32, 20, 64)

# Simple sequence representation: mean pooling

sent_vecs = tok_vecs.mean(dim=1)  # (32, 64)

# Similarity between two sequences

cos_sim = F.cosine_similarity(sent_vecs[0], sent_vecs[1], dim=0).item()
print("cosine_similarity:", cos_sim)
```

## Check Your Work

- The code runs and prints a cosine similarity between -1 and 1.
- `tok_vecs` has shape `(32, 20, 64)` and `sent_vecs` has shape `(32, 64)`.

## Further Reading

- [nn.Embedding](https://pytorch.org/docs/stable/generated/torch.nn.Embedding.html)
- [Cosine similarity](https://pytorch.org/docs/stable/generated/torch.nn.functional.cosine_similarity.html)
