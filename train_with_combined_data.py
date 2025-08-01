#!/usr/bin/env python3
"""
Example script showing how to use the combined training data with the transformer.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import time
import os

from simple_transformer import SimpleTransformer, CharDataset
from data_combiner import create_training_corpus

def train_with_combined_data():
    """Train the transformer using combined training data"""
    print("🚀 Training Transformer with Combined Data")
    print("=" * 60)
    
    # First, create the combined training corpus
    print("Step 1: Combining training data...")
    combined_text = create_training_corpus(
        data_dir="training_data",
        output_file="combined_training_data.txt",
        shuffle=True,
        chunk_size=1000,  # Break into 1000-character chunks for good mixing
        repeat_factor=2   # Repeat corpus twice for more training data
    )
    
    if not combined_text:
        print("Error: No training data created!")
        return
    
    print(f"\nStep 2: Setting up training...")
    
    # Hyperparameters
    BLOCK_SIZE = 128     # Longer context for better learning
    BATCH_SIZE = 32      # Larger batches
    LEARNING_RATE = 1e-4 # Lower learning rate for stability
    NUM_EPOCHS = 50      # More epochs for comprehensive training
    EVAL_INTERVAL = 5    # Evaluate every 5 epochs
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create dataset
    dataset = CharDataset(combined_text, BLOCK_SIZE)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    
    print(f"Dataset size: {len(dataset)} examples")
    print(f"Vocabulary size: {dataset.vocab_size}")
    print(f"Vocabulary: {''.join(dataset.itos[i] for i in range(min(50, dataset.vocab_size)))}")
    if dataset.vocab_size > 50:
        print("...")
    
    # Create model
    model = SimpleTransformer(
        vocab_size=dataset.vocab_size,
        d_model=256,        # Larger model for better capacity
        num_heads=8,        # More attention heads
        num_layers=6,       # Deeper network
        d_ff=1024,          # Larger feed-forward
        max_length=BLOCK_SIZE
    ).to(device)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    
    print(f"\nStep 3: Training for {NUM_EPOCHS} epochs...")
    print("-" * 60)
    
    # Training loop
    model.train()
    start_time = time.time()
    
    for epoch in range(NUM_EPOCHS):
        epoch_loss = 0
        epoch_start = time.time()
        
        for batch_idx, (x, y) in enumerate(dataloader):
            x, y = x.to(device), y.to(device)
            
            # Forward pass
            logits, loss = model(x, y)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            epoch_loss += loss.item()
            
            # Print progress every 50 batches
            if batch_idx % 50 == 0:
                print(f"Epoch {epoch+1:2d}, Batch {batch_idx:3d}/{len(dataloader)}, "
                      f"Loss: {loss.item():.4f}")
        
        scheduler.step()
        epoch_time = time.time() - epoch_start
        avg_loss = epoch_loss / len(dataloader)
        
        print(f"Epoch {epoch+1:2d} completed - Avg Loss: {avg_loss:.4f}, "
              f"Time: {epoch_time:.1f}s, LR: {scheduler.get_last_lr()[0]:.6f}")
        
        # Generate sample text every EVAL_INTERVAL epochs
        if (epoch + 1) % EVAL_INTERVAL == 0:
            print(f"\n--- Sample generation after epoch {epoch+1} ---")
            generate_sample(model, dataset, device, prompt="The", max_length=200)
            print("-" * 60)
    
    total_time = time.time() - start_time
    print(f"\n✅ Training completed in {total_time/60:.1f} minutes!")
    
    # Save the trained model
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'vocab_size': dataset.vocab_size,
        'stoi': dataset.stoi,
        'itos': dataset.itos,
        'hyperparameters': {
            'd_model': 256,
            'num_heads': 8,
            'num_layers': 6,
            'd_ff': 1024,
            'max_length': BLOCK_SIZE
        }
    }
    
    torch.save(checkpoint, 'trained_transformer_combined.pth')
    print("Model saved as 'trained_transformer_combined.pth'")
    
    # Final generation sample
    print("\n🎉 Final generation sample:")
    print("=" * 60)
    generate_sample(model, dataset, device, prompt="Once upon a time", max_length=300)

def generate_sample(model, dataset, device, prompt="The", max_length=200, temperature=0.8):
    """Generate a sample text with the model"""
    model.eval()
    
    # Convert prompt to tensor
    context = torch.tensor([dataset.stoi.get(c, 0) for c in prompt], 
                          dtype=torch.long).unsqueeze(0).to(device)
    
    generated = list(prompt)
    
    with torch.no_grad():
        for _ in range(max_length):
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
            
            # Update context (keep last max_length characters)
            next_token = next_char_idx.unsqueeze(0)
            context = torch.cat([context, next_token], dim=1)
            
            # Trim context if too long
            if context.size(1) > model.max_length:
                context = context[:, -model.max_length:]
    
    model.train()
    print(''.join(generated))

if __name__ == "__main__":
    # Make sure we have the training data directory
    os.makedirs("training_data", exist_ok=True)
    
    # Check if training data files exist
    data_files = [
        "story_data.txt", "dialogue_data.txt", "descriptive_data.txt",
        "technical_data.txt", "poetry_data.txt", "casual_data.txt", "science_data.txt"
    ]
    
    missing_files = []
    for file in data_files:
        if not os.path.exists(f"training_data/{file}"):
            missing_files.append(file)
    
    if missing_files:
        print(f"Missing training data files: {missing_files}")
        print("Please make sure all training data files are in the training_data/ directory")
    else:
        train_with_combined_data()