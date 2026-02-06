# Appendix C: Environment Setup

## Overview

This appendix helps you set up a clean Python + PyTorch environment for the course, including Jupyter, and provides quick troubleshooting tips for common issues (CUDA, drivers, mismatched versions).

## Learning Objectives

- Create an isolated Python environment for the project.
- Install PyTorch (CPU or GPU) and verify the installation.
- Run Jupyter Lab/Notebook for experiments.
- Diagnose common installation failures.

## Prerequisites

- Python 3.10+ installed.

## Core Concepts

### Use an isolated environment

Avoid “global Python” conflicts by using a virtual environment per project.

### CPU vs GPU installs

- CPU install is simplest and works everywhere.
- GPU install requires compatible NVIDIA driver + CUDA runtime support.

PyTorch installation commands can change over time; prefer the official install selector.

## Worked Example (Windows PowerShell setup)

```powershell

# From the repo root:

cd C:\Users\admin\Downloads\new-projects\ml-from-scratch-pytorch

# Create and activate a venv

python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Upgrade pip

python -m pip install --upgrade pip

# Install Jupyter

python -m pip install jupyter

# Install PyTorch (example CPU install; prefer official selector for your machine)

python -m pip install torch torchvision torchaudio

# Verify

python -c "import torch; print(torch.__version__); print('cuda?', torch.cuda.is_available())"

# Run Jupyter

jupyter lab
```

### If you prefer `uv`

If `uv` is available on your machine, you can use it instead of pip. Keep the same idea: isolated env + pinned deps.

## Common issues (quick fixes)

- **CUDA is not available**: ensure NVIDIA driver is installed; install a CUDA-enabled PyTorch build; confirm with `torch.cuda.is_available()`.
- **ImportError / DLL load failed on Windows**: reinstall in a clean venv; ensure Python architecture matches (64-bit).
- **Version mismatch**: pin versions in a `requirements.txt` or `pyproject.toml` and reinstall fresh.

## Check Your Work

- `python -c "import torch; print(torch.__version__)"` works.
- `torch.cuda.is_available()` is `True` if you have a compatible GPU setup; otherwise `False` is expected.
- Jupyter starts and can import `torch` inside a notebook.

## Further Reading

- [PyTorch install](https://pytorch.org/get-started/locally/)
- [Jupyter Lab](https://jupyter.org/)
