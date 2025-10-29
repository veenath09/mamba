import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
import math


class SelectiveSSM(nn.Module):
    """
    Selective State Space Model (S6) - Core component of Mamba

    Implements the selective SSM with input-dependent parameters:
    - Δ (delta): discretization step size
    - B: input projection
    - C: output projection
    """
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)

        # Input projections
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # Convolutional layer for temporal processing
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            bias=True,
            groups=self.d_inner,
            padding=d_conv - 1
        )

        # SSM parameters - note these are now input-dependent (selective)
        # x_proj projects input to create selective parameters
        self.x_proj = nn.Linear(self.d_inner, d_state * 2 + 1, bias=False)

        # dt_proj projects to delta (discretization step size)
        self.dt_proj = nn.Linear(1, self.d_inner, bias=True)

        # Initialize A (state transition matrix) - diagonal structure
        # A is the only parameter that's not input-dependent
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32),
            'n -> d n',
            d=self.d_inner
        )
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # Output projection
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        """
        x: (B, L, D) - batch, length, dimension
        """
        B, L, D = x.shape

        # Input projection and split
        x_and_res = self.in_proj(x)  # (B, L, 2*d_inner)
        x, res = x_and_res.split(split_size=[self.d_inner, self.d_inner], dim=-1)

        # Convolution (with causal padding)
        x = rearrange(x, 'b l d -> b d l')
        x = self.conv1d(x)[:, :, :L]  # Truncate to original length
        x = rearrange(x, 'b d l -> b l d')

        # Activation
        x = F.silu(x)

        # SSM computation with selective parameters
        y = self.selective_scan(x)

        # Gating mechanism
        y = y * F.silu(res)

        # Output projection
        output = self.out_proj(y)
        return output

    def selective_scan(self, x):
        """
        Selective SSM scan with input-dependent parameters
        x: (batch, length, d_inner)
        """
        batch_size, seq_len, _ = x.shape

        # Generate selective parameters from input
        x_proj_out = self.x_proj(x)  # (batch, length, d_state*2 + 1)

        # Split into delta, B_ssm, and C_ssm components
        delta, B_ssm, C_ssm = torch.split(
            x_proj_out,
            [1, self.d_state, self.d_state],
            dim=-1
        )

        # delta: (batch, length, 1) -> (batch, length, d_inner)
        delta = F.softplus(self.dt_proj(delta))

        # Get A from log space
        A = -torch.exp(self.A_log.float())  # (d_inner, d_state)

        # Discretization: ZOH (Zero-Order Hold)
        # A_bar = exp(delta * A)
        # B_bar = (delta * A)^-1 * (exp(delta * A) - I) * delta * B
        deltaA = torch.exp(torch.einsum('bld,dn->bldn', delta, A))  # (batch, length, d_inner, d_state)
        deltaB = torch.einsum('bld,bln->bldn', delta, B_ssm)  # (batch, length, d_inner, d_state)

        # Perform selective scan (parallel associative scan)
        # This is a simplified version - full implementation would use custom CUDA kernel
        h = torch.zeros(batch_size, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
        ys = []

        for i in range(seq_len):
            # h: (batch, d_inner, d_state)
            # deltaA[:, i]: (batch, d_inner, d_state)
            # deltaB[:, i]: (batch, d_inner, d_state)
            # x[:, i, :]: (batch, d_inner)
            h = deltaA[:, i] * h + deltaB[:, i] * x[:, i, :].unsqueeze(-1)

            # y: (batch, d_inner) = sum over d_state dimension
            # h: (batch, d_inner, d_state)
            # C_ssm[:, i, :]: (batch, d_state)
            y = torch.einsum('bdn,bn->bd', h, C_ssm[:, i, :])
            ys.append(y)

        y = torch.stack(ys, dim=1)  # (batch, length, d_inner)

        # Add skip connection (D parameter)
        y = y + x * self.D.unsqueeze(0).unsqueeze(0)

        return y


class MambaBlock(nn.Module):
    """
    Mamba block - combines selective SSM with normalization and residual connection
    """
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = SelectiveSSM(d_model, d_state, d_conv, expand)

    def forward(self, x):
        """
        x: (B, L, D)
        """
        return x + self.ssm(self.norm(x))


class Mamba(nn.Module):
    """
    Full Mamba model for sequence modeling
    """
    def __init__(
        self,
        d_model,
        n_layers,
        vocab_size=None,
        d_state=16,
        d_conv=4,
        expand=2,
        pad_vocab_size_multiple=8
    ):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers

        # Adjust vocab size to be multiple of pad_vocab_size_multiple for efficiency
        if vocab_size is not None:
            if vocab_size % pad_vocab_size_multiple != 0:
                vocab_size += pad_vocab_size_multiple - (vocab_size % pad_vocab_size_multiple)

        self.vocab_size = vocab_size

        # Embedding layer (for language modeling)
        if vocab_size is not None:
            self.embedding = nn.Embedding(vocab_size, d_model)

        # Mamba layers
        self.layers = nn.ModuleList([
            MambaBlock(d_model, d_state, d_conv, expand)
            for _ in range(n_layers)
        ])

        # Output normalization
        self.norm_f = nn.LayerNorm(d_model)

        # LM head (for language modeling)
        if vocab_size is not None:
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            # Tie weights with embedding
            self.lm_head.weight = self.embedding.weight

    def forward(self, input_ids=None, inputs_embeds=None):
        """
        input_ids: (B, L) - token indices
        inputs_embeds: (B, L, D) - pre-computed embeddings
        """
        if inputs_embeds is None:
            assert input_ids is not None, "Must provide either input_ids or inputs_embeds"
            x = self.embedding(input_ids)
        else:
            x = inputs_embeds

        # Apply Mamba blocks
        for layer in self.layers:
            x = layer(x)

        # Final normalization
        x = self.norm_f(x)

        # Language modeling head (if applicable)
        if hasattr(self, 'lm_head'):
            logits = self.lm_head(x)
            return logits

        return x

    def generate(self, input_ids, max_length, temperature=1.0, top_k=None):
        """
        Autoregressive generation
        """
        self.eval()
        B, L = input_ids.shape

        with torch.no_grad():
            for _ in range(max_length - L):
                # Forward pass
                logits = self(input_ids)

                # Get next token logits
                next_token_logits = logits[:, -1, :] / temperature

                # Apply top-k filtering if specified
                if top_k is not None:
                    indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                    next_token_logits[indices_to_remove] = float('-inf')

                # Sample from distribution
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

                # Append to sequence
                input_ids = torch.cat([input_ids, next_token], dim=1)

        return input_ids


def create_mamba_model(
    model_size='130M',
    vocab_size=50277,  # GPT-2 vocab size
    d_state=16,
    d_conv=4,
    expand=2
):
    """
    Create a Mamba model with predefined sizes

    Available sizes:
    - 130M: 12 layers, d_model=768
    - 370M: 24 layers, d_model=1024
    - 790M: 24 layers, d_model=1536
    - 1.4B: 24 layers, d_model=2048
    """
    size_configs = {
        '130M': {'n_layers': 12, 'd_model': 768},
        '370M': {'n_layers': 24, 'd_model': 1024},
        '790M': {'n_layers': 24, 'd_model': 1536},
        '1.4B': {'n_layers': 48, 'd_model': 2048},
    }

    if model_size not in size_configs:
        raise ValueError(f"model_size must be one of {list(size_configs.keys())}")

    config = size_configs[model_size]

    return Mamba(
        d_model=config['d_model'],
        n_layers=config['n_layers'],
        vocab_size=vocab_size,
        d_state=d_state,
        d_conv=d_conv,
        expand=expand
    )


if __name__ == "__main__":
    # Test the model
    print("Creating Mamba model...")
    model = create_mamba_model(model_size='130M')

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,} ({total_params/1e6:.1f}M)")

    # Test forward pass
    batch_size = 2
    seq_len = 128
    input_ids = torch.randint(0, model.vocab_size, (batch_size, seq_len))

    print(f"\nInput shape: {input_ids.shape}")
    logits = model(input_ids)
    print(f"Output shape: {logits.shape}")

    print("\n✓ Mamba model implementation complete!")
