import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
import random
from torch.utils.data import Dataset, DataLoader
import time

# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_length=5000):
        super().__init__()
        
        pe = torch.zeros(max_length, d_model)
        position = torch.arange(0, max_length, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        return x + self.pe[:x.size(0), :]

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
            
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        output = torch.matmul(attention_weights, V)
        return output, attention_weights
    
    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        
        # Linear transformations and split into heads
        Q = self.W_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Apply attention
        attn_output, attention_weights = self.scaled_dot_product_attention(Q, K, V, mask)
        
        # Concatenate heads
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model)
        
        # Final linear layer
        output = self.W_o(attn_output)
        
        return output

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))

class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        # Self-attention with residual connection
        attn_output = self.attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Feed-forward with residual connection
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x

class SimpleTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=128, num_heads=8, num_layers=6, 
                 d_ff=512, max_length=1000, dropout=0.1):
        super().__init__()
        
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_length)
        
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout) 
            for _ in range(num_layers)
        ])
        
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
        
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            
    def create_causal_mask(self, size):
        mask = torch.tril(torch.ones(size, size))
        return mask.unsqueeze(0).unsqueeze(0)  # Add batch and head dimensions
        
    def forward(self, x, targets=None):
        seq_length = x.size(1)
        
        # Create causal mask for autoregressive generation
        mask = self.create_causal_mask(seq_length).to(x.device)
        
        # Embedding and positional encoding
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.positional_encoding(x)
        x = self.dropout(x)
        
        # Apply transformer blocks
        for transformer_block in self.transformer_blocks:
            x = transformer_block(x, mask)
            
        x = self.ln_f(x)
        logits = self.head(x)
        
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            
        return logits, loss

class CharDataset(Dataset):
    def __init__(self, text, block_size):
        chars = sorted(list(set(text)))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)
        
        self.data = torch.tensor([self.stoi[c] for c in text], dtype=torch.long)
        self.block_size = block_size
        
    def __len__(self):
        return len(self.data) - self.block_size
    
    def __getitem__(self, idx):
        chunk = self.data[idx:idx + self.block_size + 1]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y

def create_sample_text():
    """Create a sample text corpus for training"""
    sample_text = """
    Once upon a time, in a land far away, there lived a young programmer who loved artificial intelligence.
    Every day, the programmer would study the mysteries of neural networks and deep learning.
    The programmer discovered that transformers were magical architectures that could understand language.
    With attention mechanisms and self-attention, the model could focus on important parts of text.
    The programmer learned about embeddings, positional encoding, and layer normalization.
    Through practice and patience, the programmer built their first transformer model.
    The model learned to generate text by predicting the next character in a sequence.
    As the training progressed, the generated text became more and more coherent.
    The programmer was amazed by the power of artificial intelligence and machine learning.
    And they lived happily ever after, building more and more sophisticated AI models.
    """
    
    # Repeat the text to make it longer for better training
    return (sample_text * 10).replace('\n', ' ').replace('    ', ' ')

def train_model():
    # Hyperparameters
    BLOCK_SIZE = 64  # Context length
    BATCH_SIZE = 16
    LEARNING_RATE = 3e-4
    NUM_EPOCHS = 100
    EVAL_INTERVAL = 10
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Prepare data
    text = create_sample_text()
    print(f"Text length: {len(text)} characters")
    
    # Split into train and validation
    split_idx = int(0.9 * len(text))
    train_text = text[:split_idx]
    val_text = text[split_idx:]
    
    # Create datasets
    train_dataset = CharDataset(train_text, BLOCK_SIZE)
    val_dataset = CharDataset(val_text, BLOCK_SIZE)
    
    print(f"Vocabulary size: {train_dataset.vocab_size}")
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Create model
    model = SimpleTransformer(
        vocab_size=train_dataset.vocab_size,
        d_model=128,
        num_heads=8,
        num_layers=4,
        d_ff=512,
        max_length=BLOCK_SIZE
    ).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    
    # Training loop
    model.train()
    for epoch in range(NUM_EPOCHS):
        total_loss = 0
        num_batches = 0
        
        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            logits, loss = model(x, y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
        avg_loss = total_loss / num_batches
        
        # Validation
        if epoch % EVAL_INTERVAL == 0:
            model.eval()
            val_loss = 0
            val_batches = 0
            
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(device), y.to(device)
                    logits, loss = model(x, y)
                    val_loss += loss.item()
                    val_batches += 1
                    
            avg_val_loss = val_loss / val_batches if val_batches > 0 else 0
            
            print(f"Epoch {epoch:3d} | Train Loss: {avg_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
            
            # Generate sample text
            if epoch % (EVAL_INTERVAL * 2) == 0:
                sample_text = generate_text(model, train_dataset, device, max_length=100)
                print(f"Generated: {sample_text}")
                print("-" * 50)
            
            model.train()
    
    return model, train_dataset

def generate_text(model, dataset, device, prompt="Once", max_length=200, temperature=1.0):
    """Generate text using the trained model"""
    model.eval()
    
    # Convert prompt to tensor
    context = torch.tensor([dataset.stoi.get(c, 0) for c in prompt], 
                          dtype=torch.long).unsqueeze(0).to(device)
    
    generated = []
    
    with torch.no_grad():
        for _ in range(max_length):
            # Get predictions
            logits, _ = model(context)
            
            # Focus on the last time step
            logits = logits[0, -1, :] / temperature
            
            # Sample from the distribution
            probs = F.softmax(logits, dim=-1)
            next_char_idx = torch.multinomial(probs, num_samples=1)
            
            # Append to context
            context = torch.cat([context, next_char_idx.unsqueeze(0)], dim=1)
            
            # Convert to character and add to generated text
            next_char = dataset.itos[next_char_idx.item()]
            generated.append(next_char)
            
            # Keep context within reasonable bounds
            if context.size(1) > 100:
                context = context[:, -50:]
                
    return prompt + ''.join(generated)

def main():
    print("Training a simple character-level transformer...")
    print("=" * 60)
    
    # Train the model
    start_time = time.time()
    model, dataset = train_model()
    training_time = time.time() - start_time
    
    print(f"\nTraining completed in {training_time:.2f} seconds")
    print("=" * 60)
    
    # Generate some sample text
    print("\nGenerating sample text:")
    print("-" * 40)
    
    prompts = ["Once upon a time", "The programmer", "Artificial intelligence"]
    
    for prompt in prompts:
        generated = generate_text(model, dataset, 
                                torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
                                prompt=prompt, max_length=150, temperature=0.8)
        print(f"Prompt: '{prompt}'")
        print(f"Generated: {generated}")
        print("-" * 40)
    
    # Save the model
    torch.save({
        'model_state_dict': model.state_dict(),
        'vocab_size': dataset.vocab_size,
        'stoi': dataset.stoi,
        'itos': dataset.itos
    }, 'simple_transformer.pth')
    
    print("\nModel saved as 'simple_transformer.pth'")
    print("You can load it later using torch.load()")

if __name__ == "__main__":
    main()