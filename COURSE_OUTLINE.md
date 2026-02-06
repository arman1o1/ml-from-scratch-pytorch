# 🧠 ML from Scratch using PyTorch

> A comprehensive course building machine learning algorithms from the ground up using PyTorch

---

## Course Overview

| Attribute | Details |
| :--- | :--- |
| **Duration** | 16-24 weeks |
| **Chapters** | 33 |
| **Prerequisites** | Basic Python, High School Math |
| **Tools** | Python 3.10+, PyTorch 2.x, Jupyter |

---

## Module 1: Foundations & Setup

> **Duration:** 2 weeks

### Chapter 01: Introduction to Machine Learning

- What is Machine Learning?
- Types: Supervised, Unsupervised, Reinforcement Learning
- ML Workflow overview
- Real-world applications

### Chapter 02: PyTorch Fundamentals

- Setting up PyTorch environment
- Tensors: creation, operations, manipulation
- GPU acceleration with CUDA
- Autograd & automatic differentiation

### Chapter 03: Data Loading & Preprocessing

- PyTorch `Dataset` and `DataLoader`
- Data normalization & standardization
- Train/Validation/Test splits
- Handling imbalanced datasets
- Data augmentation basics

### Chapter 04: Evaluation Metrics & Loss Functions

- Classification metrics: Accuracy, Precision, Recall, F1, AUC-ROC
- Regression metrics: MSE, MAE, RMSE, R²
- Confusion matrix interpretation
- Custom loss functions in PyTorch

---

## Module 2: Linear Models from Scratch

> **Duration:** 2 weeks

### Chapter 05: Linear Regression

- Mathematical foundation (hypothesis, cost function)
- Implementing from scratch with NumPy
- Building with PyTorch tensors
- Gradient descent step-by-step
- Mean Squared Error loss

### Chapter 06: Logistic Regression

- Binary classification fundamentals
- Sigmoid activation function
- Binary Cross-Entropy loss
- Implementation from scratch
- Multi-class: Softmax & Cross-Entropy

### Chapter 07: Optimization Algorithms

- Gradient Descent variants (Batch, SGD, Mini-batch)
- Momentum optimizer
- AdaGrad, RMSprop
- Adam optimizer
- Learning rate scheduling strategies

---

## Module 3: Neural Networks

> **Duration:** 3 weeks

### Chapter 08: Perceptron & Single Layer Networks

- The perceptron model
- Activation functions (ReLU, Tanh, Sigmoid, LeakyReLU)
- Forward propagation mechanics
- Backpropagation mathematics

### Chapter 09: Multi-Layer Perceptrons (MLP)

- Building deep networks from scratch
- Universal approximation theorem
- Weight initialization (Xavier, Kaiming)
- Using PyTorch `nn.Module`
- Building custom layers

### Chapter 10: Training Deep Networks

- Batch normalization
- Dropout regularization
- L1 and L2 regularization
- Vanishing/exploding gradients
- Skip connections and residual learning

---

## Module 4: Convolutional Neural Networks (CNNs)

> **Duration:** 3 weeks

### Chapter 11: CNN Fundamentals

- Convolution operation from scratch
- Kernels, strides, padding
- Pooling layers (Max, Average, Global)
- Building CNNs in PyTorch

### Chapter 12: Classic CNN Architectures

- LeNet (historical context)
- AlexNet & VGG
- ResNet & skip connections
- Modern: EfficientNet, ConvNeXt
- When to use which architecture

### Chapter 13: Advanced CNN Techniques

- Transfer learning & fine-tuning
- Feature extraction
- Data augmentation strategies
- Object detection introduction (YOLO concept)
- Image segmentation basics

---

## Module 5: Recurrent Neural Networks (RNNs)

> **Duration:** 2 weeks

### Chapter 14: Embeddings & Representations

- Word embeddings (Word2Vec, GloVe)
- Learning embeddings from scratch
- Image embeddings and feature vectors
- Embedding layers in PyTorch
- Visualizing embeddings with t-SNE

### Chapter 15: Sequence Models

- RNN fundamentals & architecture
- Backpropagation through time (BPTT)
- Implementing vanilla RNN from scratch
- Limitations and challenges

### Chapter 16: LSTM & GRU

- Long-term dependencies problem
- LSTM architecture (gates, cell state)
- GRU: simplified variant
- Bidirectional RNNs
- Stacked RNN layers

### Chapter 17: Sequence Applications

- Text generation
- Sentiment analysis
- Time series forecasting
- Seq2Seq models with attention preview

---

## Module 6: Attention & Transformers

> **Duration:** 4 weeks

### Chapter 18: Attention Mechanisms

- Attention intuition & mathematics
- Query, Key, Value concept
- Self-attention from scratch
- Multi-head attention implementation

### Chapter 19: Transformer Architecture

- Positional encoding
- Encoder-decoder structure
- Layer normalization
- Building transformers in PyTorch
- Pre-training vs fine-tuning concepts

### Chapter 20: Vision Transformers (ViT)

- Patching images for transformers
- ViT architecture
- Implementation from scratch
- Comparison with CNNs
- Hybrid approaches

### Chapter 21: Modern NLP with Transformers

- BERT architecture & concepts
- GPT and autoregressive models
- Tokenization strategies (BPE, WordPiece)
- Using HuggingFace Transformers
- Fine-tuning for custom tasks

### Chapter 22: Efficient LLM Fine-tuning

- Parameter-efficient fine-tuning (PEFT)
- LoRA and QLoRA techniques
- Adapters and prompt tuning
- Memory-efficient training
- Practical fine-tuning workflow

---

## Module 7: Unsupervised Learning

> **Duration:** 2 weeks

### Chapter 23: Clustering Algorithms

- K-Means from scratch
- Hierarchical clustering
- DBSCAN
- Implementing with PyTorch tensors

### Chapter 24: Dimensionality Reduction

- PCA (Principal Component Analysis)
- t-SNE visualization
- UMAP basics
- Autoencoders for compression

### Chapter 25: Generative Models

- Variational Autoencoders (VAE)
- GAN fundamentals
- Generator & Discriminator networks
- DCGAN implementation
- Training stability tips

### Chapter 26: Diffusion Models

- Diffusion process intuition
- Forward and reverse diffusion
- Denoising score matching
- U-Net architecture for diffusion
- Implementing basic diffusion model
- Stable Diffusion concepts

---

## Module 8: Advanced Topics

> **Duration:** 3 weeks

### Chapter 27: Model Interpretability

- Why interpretability matters
- Feature importance methods
- GradCAM for CNNs
- SHAP values
- Attention visualization

### Chapter 28: Efficient Training

- Mixed precision training (FP16)
- Gradient accumulation
- Distributed training basics
- Model checkpointing
- Early stopping strategies

### Chapter 29: Model Deployment

- Saving & loading models
- TorchScript & JIT compilation
- ONNX export
- Quantization & pruning
- REST API serving basics

---

## Module 9: Projects & Best Practices

> **Duration:** 3-4 weeks

### Chapter 30: ML Engineering Best Practices

- Experiment tracking (TensorBoard, W&B)
- Hyperparameter tuning (Grid, Random, Optuna)
- Cross-validation strategies
- Debugging ML models
- Reproducibility (seeds, versioning)

### Chapter 31: End-to-End Projects

- **Project 1**: Image Classifier (CIFAR-10)
- **Project 2**: Sentiment Analyzer (IMDB/Twitter)
- **Project 3**: Time Series Forecaster
- **Project 4**: Image Generator (GAN)

### Chapter 32: Capstone Project

- Problem definition
- Data collection & preprocessing
- Model selection & training
- Evaluation & iteration
- Documentation & presentation

### Chapter 33: Next Steps

- Research paper reading guide
- Staying updated with ML
- Contributing to open source
- Career paths in ML

---

## Appendices

### Appendix A: Mathematics for ML

- Linear Algebra essentials
- Calculus (derivatives, chain rule)
- Probability & statistics basics

### Appendix B: PyTorch Cheat Sheet

- Common tensor operations
- `nn.Module` patterns
- Training loop template
- Debugging commands

### Appendix C: Environment Setup

- Installing PyTorch (CPU/GPU)
- Jupyter Lab configuration
- Virtual environments
- Common installation issues

### Appendix D: Python & NumPy Refresher

- Python essentials for ML
- NumPy arrays and operations
- Broadcasting rules

---

## Course Philosophy

| Principle | Description |
| :--- | :--- |
| **From Scratch First** | Implement algorithms manually before using PyTorch abstractions |
| **Theory + Practice** | Every concept includes mathematical foundation AND code |
| **Progressive Complexity** | Each chapter builds on previous knowledge |
| **Production Ready** | Learn best practices from day one |

---

## Recommended Learning Path

```text
Week 1-2   → Module 1 (Foundations)
Week 3-4   → Module 2 (Linear Models)
Week 5-7   → Module 3 (Neural Networks)
Week 8-10  → Module 4 (CNNs)
Week 11-12 → Module 5 (RNNs)
Week 13-16 → Module 6 (Transformers)
Week 17-18 → Module 7 (Unsupervised)
Week 19-21 → Module 8 (Advanced)
Week 22-24 → Module 9 (Projects)
```

---

## Prerequisites Checklist

- [ ] Python basics (functions, classes, loops)
- [ ] Basic math (algebra, functions, graphs)
- [ ] Jupyter Notebook familiarity
- [ ] (Optional) NumPy basics
- [ ] (Optional) Linear algebra

---
