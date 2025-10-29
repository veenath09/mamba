"""
Example usage of the Mamba model implementation

This script demonstrates:
1. Creating a Mamba model
2. Training on a simple sequence task
3. Generating sequences autoregressively
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba import Mamba, create_mamba_model


def example_1_basic_usage():
    """Example 1: Basic model creation and forward pass"""
    print("="*60)
    print("Example 1: Basic Usage")
    print("="*60)

    # Create a small Mamba model
    model = Mamba(
        d_model=256,
        n_layers=4,
        vocab_size=1000,
        d_state=16,
        d_conv=4,
        expand=2
    )

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    # Create random input
    batch_size = 4
    seq_len = 32
    input_ids = torch.randint(0, 1000, (batch_size, seq_len))

    # Forward pass
    with torch.no_grad():
        logits = model(input_ids)

    print(f"Input shape: {input_ids.shape}")
    print(f"Output shape: {logits.shape}")
    print("✓ Forward pass successful!\n")


def example_2_prebuilt_sizes():
    """Example 2: Using pre-built model sizes"""
    print("="*60)
    print("Example 2: Pre-built Model Sizes")
    print("="*60)

    sizes = ['130M', '370M', '790M', '1.4B']

    for size in sizes:
        model = create_mamba_model(model_size=size)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"{size:6s} model: {total_params:,} parameters ({total_params/1e6:.1f}M)")

    print()


def example_3_simple_training():
    """Example 3: Simple copying task training"""
    print("="*60)
    print("Example 3: Training on Copying Task")
    print("="*60)

    # Create model
    vocab_size = 20
    model = Mamba(
        d_model=128,
        n_layers=4,
        vocab_size=vocab_size,
        d_state=16
    )

    # Get actual vocab size (may be padded)
    actual_vocab_size = model.vocab_size

    # Move to GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"Using device: {device}")
    print(f"Vocab size (padded): {actual_vocab_size}")

    # Create optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # Training loop
    model.train()
    num_steps = 100

    print(f"\nTraining for {num_steps} steps...")
    for step in range(num_steps):
        # Generate random copying task
        # Input: [token1, token2, ..., tokenN, 0, 0, ..., 0]
        # Target: [0, 0, ..., 0, token1, token2, ..., tokenN]
        batch_size = 8
        seq_len = 32
        copy_len = 8

        # Generate random tokens to copy (use only valid vocab range)
        tokens = torch.randint(1, vocab_size, (batch_size, copy_len), device=device)

        # Create input and target sequences
        input_seq = torch.cat([
            tokens,
            torch.zeros(batch_size, seq_len - copy_len, dtype=torch.long, device=device)
        ], dim=1)

        target_seq = torch.cat([
            torch.zeros(batch_size, seq_len - copy_len, dtype=torch.long, device=device),
            tokens
        ], dim=1)

        # Forward pass
        logits = model(input_seq)

        # Compute loss (use actual vocab size for logits)
        loss = F.cross_entropy(
            logits.reshape(-1, actual_vocab_size),
            target_seq.reshape(-1)
        )

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (step + 1) % 20 == 0:
            print(f"Step {step+1}/{num_steps}, Loss: {loss.item():.4f}")

    print("✓ Training complete!\n")


def example_4_generation():
    """Example 4: Autoregressive generation"""
    print("="*60)
    print("Example 4: Autoregressive Generation")
    print("="*60)

    # Create model
    vocab_size = 100
    model = Mamba(
        d_model=256,
        n_layers=6,
        vocab_size=vocab_size,
        d_state=16
    )

    # Move to GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    # Create prompt
    prompt = torch.randint(0, vocab_size, (1, 10), device=device)
    print(f"Prompt: {prompt[0].tolist()}")

    # Generate
    model.eval()
    with torch.no_grad():
        generated = model.generate(
            prompt,
            max_length=30,
            temperature=1.0,
            top_k=50
        )

    print(f"Generated: {generated[0].tolist()}")
    print("✓ Generation complete!\n")


def example_5_custom_embeddings():
    """Example 5: Using custom embeddings (e.g., for continuous inputs)"""
    print("="*60)
    print("Example 5: Custom Embeddings for Continuous Inputs")
    print("="*60)

    # Create model without vocab (for continuous inputs)
    model = Mamba(
        d_model=128,
        n_layers=4,
        vocab_size=None,  # No embedding layer
        d_state=16
    )

    # Create continuous input embeddings
    batch_size = 4
    seq_len = 64
    d_model = 128
    inputs_embeds = torch.randn(batch_size, seq_len, d_model)

    # Forward pass with embeddings
    with torch.no_grad():
        output = model(inputs_embeds=inputs_embeds)

    print(f"Input embeddings shape: {inputs_embeds.shape}")
    print(f"Output shape: {output.shape}")
    print("✓ Custom embeddings work!\n")


def main():
    print("\n" + "="*60)
    print("Mamba Model Examples")
    print("="*60 + "\n")

    # Run all examples
    example_1_basic_usage()
    example_2_prebuilt_sizes()
    example_3_simple_training()
    example_4_generation()
    example_5_custom_embeddings()

    print("="*60)
    print("All examples completed successfully!")
    print("="*60)


if __name__ == "__main__":
    main()
