"""
Simple test script with a tiny Mamba model for debugging
"""

import torch
from mamba import Mamba

print("="*60)
print("Simple Mamba Test - Tiny Model")
print("="*60)

# Create a very small model for testing
model = Mamba(
    d_model=64,      # Small dimension
    n_layers=2,      # Just 2 layers
    vocab_size=100,  # Small vocab
    d_state=8,       # Small state
    d_conv=4,
    expand=2
)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"\nModel parameters: {total_params:,} ({total_params/1e6:.3f}M)")

# Create small input
batch_size = 2
seq_len = 16  # Short sequence
input_ids = torch.randint(0, 100, (batch_size, seq_len))

print(f"\nInput shape: {input_ids.shape}")
print(f"Input: {input_ids[0, :8].tolist()}...")

try:
    # Forward pass
    print("\nRunning forward pass...")
    with torch.no_grad():
        logits = model(input_ids)

    print(f"✓ Success! Output shape: {logits.shape}")
    print(f"Output logits range: [{logits.min():.2f}, {logits.max():.2f}]")

    # Test generation
    print("\nTesting generation...")
    prompt = input_ids[:1, :4]  # Just first 4 tokens
    generated = model.generate(prompt, max_length=10, temperature=1.0)
    print(f"✓ Generated sequence: {generated[0].tolist()}")

    print("\n" + "="*60)
    print("All tests passed!")
    print("="*60)

except Exception as e:
    print(f"\n✗ Error: {e}")
    import traceback
    traceback.print_exc()
