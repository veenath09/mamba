# Mamba: Linear-Time Sequence Modeling with Selective State Spaces

This is a PyTorch implementation of **Mamba**, based on the paper "Mamba: Linear-Time Sequence Modeling with Selective State Spaces" by Albert Gu and Tri Dao.

## Overview

Mamba is a new architecture for sequence modeling that combines:
- **Selective State Space Models (SSMs)** - input-dependent parameters that allow the model to selectively remember or forget information
- **Linear-time complexity** - scales linearly with sequence length, unlike Transformers which are quadratic
- **Hardware-aware implementation** - efficient parallel scan algorithm optimized for modern GPUs
- **No attention mechanism** - achieves Transformer-quality performance without attention

### Key Features

- **Selection Mechanism**: Parameters Δ, B, C are functions of the input, allowing content-based reasoning
- **Efficient Training & Inference**: Linear time complexity O(L) vs O(L²) for attention
- **Long Context**: Can handle sequences up to 1M tokens
- **State-of-the-art Performance**: Matches or exceeds Transformers on language, audio, and genomics tasks

## Architecture

The Mamba model consists of:

1. **Selective SSM Layer** (`SelectiveSSM`): Core component that performs selective state space modeling
   - Input-dependent discretization (Δ parameter)
   - Selective input projection (B parameter)
   - Selective output projection (C parameter)
   - Diagonal state transition matrix (A parameter)

2. **Mamba Block** (`MambaBlock`): Combines SSM with normalization and residual connections

3. **Full Model** (`Mamba`): Stacks multiple Mamba blocks with embeddings and output head

## Installation

```bash
pip install -r requirements.txt
```

Requirements:
- PyTorch >= 2.0.0
- einops >= 0.7.0
- numpy >= 1.24.0

## Usage

### Basic Usage

```python
from mamba import Mamba

# Create a Mamba model
model = Mamba(
    d_model=256,        # Model dimension
    n_layers=12,        # Number of layers
    vocab_size=50000,   # Vocabulary size
    d_state=16,         # SSM state dimension
    d_conv=4,           # Convolution kernel size
    expand=2            # Expansion factor
)

# Forward pass
import torch
input_ids = torch.randint(0, 50000, (2, 128))  # (batch, length)
logits = model(input_ids)  # (batch, length, vocab_size)
```

### Pre-built Model Sizes

```python
from mamba import create_mamba_model

# Available sizes: 130M, 370M, 790M, 1.4B
model = create_mamba_model(model_size='130M')
```

### Generation

```python
# Autoregressive generation
prompt = torch.tensor([[1, 2, 3, 4, 5]])
generated = model.generate(
    prompt,
    max_length=100,
    temperature=1.0,
    top_k=50
)
```

### Custom Embeddings

```python
# Use with continuous inputs (no embedding layer)
model = Mamba(
    d_model=256,
    n_layers=12,
    vocab_size=None  # No embedding layer
)

# Provide your own embeddings
embeddings = torch.randn(2, 128, 256)  # (batch, length, d_model)
output = model(inputs_embeds=embeddings)
```

## Examples

Run the example script to see various use cases:

```bash
python example.py
```

This includes:
1. Basic model creation and forward pass
2. Pre-built model sizes
3. Training on a copying task
4. Autoregressive generation
5. Using custom embeddings

## Implementation Notes

### Differences from Paper

This implementation includes:
- ✅ Selective SSM with input-dependent Δ, B, C parameters
- ✅ Parallel scan algorithm for efficient computation
- ✅ Mamba block architecture with gating
- ✅ Support for different model sizes
- ⚠️  **Simplified scan**: Uses PyTorch loop instead of custom CUDA kernel (slower but more portable)

For production use at scale, the paper's custom CUDA kernel for the selective scan would provide significant speedups (20-40x).

### Key Equations

**Selective SSM (continuous):**
```
h'(t) = Ah(t) + Bx(t)
y(t) = Ch(t)
```

**Discretization (ZOH):**
```
A_bar = exp(ΔA)
B_bar = (ΔA)^-1 * (exp(ΔA) - I) * ΔB
```

**Recurrence:**
```
h_t = A_bar * h_{t-1} + B_bar * x_t
y_t = C * h_t
```

Where Δ, B, C are now functions of the input x!

## Model Sizes

| Size | Layers | d_model | Parameters |
|------|--------|---------|------------|
| 130M | 12     | 768     | ~125M      |
| 370M | 24     | 1024    | ~350M      |
| 790M | 24     | 1536    | ~760M      |
| 1.4B | 48     | 2048    | ~1.3B      |

## Paper Results

From the paper, Mamba achieves:
- **Language**: Matches Transformers at 2x the size (e.g., Mamba-1.4B ≈ Transformer-2.8B)
- **Speed**: 5x higher throughput than Transformers at inference
- **Long Context**: Performance improves up to 1M token sequences
- **Benchmarks**: State-of-the-art on language, audio, and genomics tasks

## Citation

If you use this implementation, please cite the original paper:

```bibtex
@article{gu2023mamba,
  title={Mamba: Linear-Time Sequence Modeling with Selective State Spaces},
  author={Gu, Albert and Dao, Tri},
  journal={arXiv preprint arXiv:2312.00752},
  year={2023}
}
```

## License

This implementation is for educational purposes. See the original paper and official implementation at https://github.com/state-spaces/mamba for more details.

## Acknowledgments

This implementation is based on the paper:
- **Mamba: Linear-Time Sequence Modeling with Selective State Spaces**
- Authors: Albert Gu and Tri Dao
- Paper: https://arxiv.org/abs/2312.00752
- Official Code: https://github.com/state-spaces/mamba
