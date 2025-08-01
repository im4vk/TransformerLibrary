#!/usr/bin/env python3
"""
Quick start script for the transformer implementation.
This runs a minimal training example that completes quickly.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
from simple_transformer import SimpleTransformer, CharDataset
from torch.utils.data import DataLoader

def quick_train_demo():
    """Run a quick training demo with minimal parameters"""
    print("🚀 Quick Transformer Demo")
    print("=" * 50)
    
    # Minimal hyperparameters for quick demo
    BLOCK_SIZE = 32  # Shorter context
    BATCH_SIZE = 8   # Smaller batches
    LEARNING_RATE = 1e-3
    NUM_EPOCHS = 20  # Fewer epochs for demo
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create a very simple training text
    simple_text = "hello world. this is a simple test. " * 20
    print(f"Training text length: {len(simple_text)} characters")
    
    # Create dataset
    dataset = CharDataset(simple_text, BLOCK_SIZE)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    print(f"Vocabulary size: {dataset.vocab_size}")
    print(f"Vocabulary: {''.join(dataset.itos[i] for i in range(dataset.vocab_size))}")
    
    # Create a tiny model
    model = SimpleTransformer(
        vocab_size=dataset.vocab_size,
        d_model=64,      # Very small
        num_heads=4,     # Fewer heads
        num_layers=2,    # Fewer layers
        d_ff=128,        # Smaller feed-forward
        max_length=BLOCK_SIZE
    ).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    
    print("\n🎯 Starting training...")
    print("-" * 30)
    
    # Training loop
    model.train()
    start_time = time.time()
    
    for epoch in range(NUM_EPOCHS):
        total_loss = 0
        num_batches = 0
        
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            logits, loss = model(x, y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        
        if epoch % 5 == 0 or epoch == NUM_EPOCHS - 1:
            print(f"Epoch {epoch:2d}/{NUM_EPOCHS} | Loss: {avg_loss:.4f}")
    
    training_time = time.time() - start_time
    print(f"\n✅ Training completed in {training_time:.1f} seconds")
    
    # Generate some text
    print("\n🎨 Generating text samples...")
    print("-" * 30)
    
    model.eval()
    
    def generate_quick(prompt="h", max_length=50):
        context = torch.tensor([dataset.stoi.get(c, 0) for c in prompt], 
                              dtype=torch.long).unsqueeze(0).to(device)
        
        generated = []
        
        with torch.no_grad():
            for _ in range(max_length):
                logits, _ = model(context)
                logits = logits[0, -1, :] / 0.8  # Temperature
                
                probs = F.softmax(logits, dim=-1)
                next_char_idx = torch.multinomial(probs, num_samples=1)
                
                context = torch.cat([context, next_char_idx.unsqueeze(0)], dim=1)
                next_char = dataset.itos[next_char_idx.item()]
                generated.append(next_char)
                
                if context.size(1) > 40:
                    context = context[:, -20:]
                    
        return prompt + ''.join(generated)
    
    # Generate samples
    prompts = ["h", "t", "w"]
    for prompt in prompts:
        generated = generate_quick(prompt, 40)
        print(f"'{prompt}' → {generated}")
    
    print("\n" + "=" * 50)
    print("🎉 Quick demo completed!")
    print("\nNext steps:")
    print("1. Run 'python simple_transformer.py' for full training")
    print("2. Run 'python generate_text.py' for interactive generation")
    print("3. Check README.md for detailed documentation")

if __name__ == "__main__":
    try:
        quick_train_demo()
    except KeyboardInterrupt:
        print("\n⏹ Demo interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Make sure you have PyTorch installed: pip install torch")