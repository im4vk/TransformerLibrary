#!/usr/bin/env python3
"""
Simple demo showing how to train with the combined data files.
This is a lightweight version for quick testing.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import time
import os

from simple_transformer import SimpleTransformer, CharDataset

def demo_combined_training():
    """Quick demo training with combined data"""
    print("🎯 Training Demo with Combined Data")
    print("=" * 50)
    
    # Check if combined data exists
    if not os.path.exists("combined_training_data.txt"):
        print("❌ Combined training data not found!")
        print("Please run: python data_combiner.py")
        return
    
    # Load the combined training data
    with open("combined_training_data.txt", 'r', encoding='utf-8') as f:
        text = f.read()
    
    print(f"📚 Loaded training data: {len(text):,} characters")
    
    # Demo parameters (small for quick testing)
    BLOCK_SIZE = 64      # Context length
    BATCH_SIZE = 16      # Batch size
    LEARNING_RATE = 1e-3 # Learning rate
    NUM_EPOCHS = 15      # Number of epochs
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔧 Using device: {device}")
    
    # Create dataset and dataloader
    dataset = CharDataset(text, BLOCK_SIZE)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    print(f"📊 Dataset size: {len(dataset)} examples")
    print(f"📝 Vocabulary size: {dataset.vocab_size} characters")
    print(f"🔤 Sample characters: {''.join(list(dataset.stoi.keys())[:30])}")
    
    # Create model (smaller for demo)
    model = SimpleTransformer(
        vocab_size=dataset.vocab_size,
        d_model=128,         # Smaller model
        num_heads=4,         # Fewer heads
        num_layers=3,        # Fewer layers
        d_ff=256,            # Smaller feed-forward
        max_length=BLOCK_SIZE
    ).to(device)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"🏗️  Model parameters: {num_params:,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    
    print(f"\n🚀 Training for {NUM_EPOCHS} epochs...")
    print("-" * 50)
    
    # Training loop
    model.train()
    start_time = time.time()
    
    for epoch in range(NUM_EPOCHS):
        epoch_loss = 0
        num_batches = 0
        
        for batch_idx, (x, y) in enumerate(dataloader):
            x, y = x.to(device), y.to(device)
            
            # Forward pass
            logits, loss = model(x, y)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
        
        avg_loss = epoch_loss / num_batches
        
        # Print progress every few epochs
        if epoch % 3 == 0 or epoch == NUM_EPOCHS - 1:
            print(f"Epoch {epoch+1:2d}/{NUM_EPOCHS} | Average Loss: {avg_loss:.4f}")
    
    total_time = time.time() - start_time
    print(f"\n✅ Training completed in {total_time:.1f} seconds!")
    
    # Generate some sample text
    print(f"\n🎨 Sample text generation:")
    print("-" * 50)
    
    model.eval()
    sample_prompts = ["The", "In the", "Neural networks", "Once upon"]
    
    for prompt in sample_prompts:
        generated = generate_text_sample(model, dataset, device, prompt, max_length=100, block_size=BLOCK_SIZE)
        print(f"'{prompt}' → {generated}")
    
    # Save the model
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'vocab_size': dataset.vocab_size,
        'stoi': dataset.stoi,
        'itos': dataset.itos,
    }
    torch.save(checkpoint, 'demo_model.pth')
    print(f"\n💾 Model saved as 'demo_model.pth'")

def generate_text_sample(model, dataset, device, prompt, max_length=100, temperature=0.8, block_size=64):
    """Generate a short text sample"""
    # Convert prompt to tensor
    context = torch.tensor([dataset.stoi.get(c, 0) for c in prompt], 
                          dtype=torch.long).unsqueeze(0).to(device)
    
    generated = list(prompt)
    
    with torch.no_grad():
        for _ in range(max_length):
            if context.size(1) >= block_size:
                context = context[:, -block_size+1:]
            
            # Get predictions
            logits, _ = model(context)
            
            # Focus on the last time step
            logits = logits[0, -1, :] / temperature
            
            # Sample from the distribution
            probs = torch.softmax(logits, dim=-1)
            next_char_idx = torch.multinomial(probs, num_samples=1)
            
            # Convert back to character
            next_char = dataset.itos[next_char_idx.item()]
            generated.append(next_char)
            
            # Update context
            context = torch.cat([context, next_char_idx.unsqueeze(0)], dim=1)
            
            # Stop at natural breakpoints
            if next_char in '.!?' and len(generated) > 20:
                break
    
    return ''.join(generated)

if __name__ == "__main__":
    demo_combined_training()