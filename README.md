# Simple Transformer Implementation

A complete, educational implementation of a transformer model for character-level text generation. This implementation is designed to be easy to understand and run in small-scale environments.

## Features

- **Complete Transformer Architecture**: Includes self-attention, positional encoding, layer normalization, and feed-forward networks
- **Character-Level Generation**: Learns to predict the next character in a sequence
- **Small Scale**: Designed to run on modest hardware (CPU or small GPU)
- **Educational**: Well-commented code with clear structure
- **Interactive**: Built-in text generation interface

## Architecture Details

- **Model Size**: 128-dimensional embeddings
- **Attention Heads**: 8 heads
- **Layers**: 4 transformer blocks
- **Context Length**: 64 characters
- **Parameters**: ~500K parameters (small enough for quick training)

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python simple_transformer.py
```

This will:
- Train a transformer on a sample text corpus
- Show training progress with loss metrics
- Generate sample text during training
- Save the trained model as `simple_transformer.pth`

### 3. Generate Text

```bash
python generate_text.py
```

This provides an interactive interface to:
- Enter custom prompts
- Choose from preset prompts
- Adjust generation parameters (length, temperature)

## Files Description

- `simple_transformer.py`: Main implementation with training code
- `generate_text.py`: Interactive text generation script
- `requirements.txt`: Python dependencies
- `README.md`: This documentation

## Model Components

### 1. Multi-Head Attention
```python
class MultiHeadAttention(nn.Module):
    # Implements scaled dot-product attention
    # with multiple attention heads
```

### 2. Transformer Block
```python
class TransformerBlock(nn.Module):
    # Combines attention + feed-forward
    # with residual connections and layer norm
```

### 3. Positional Encoding
```python
class PositionalEncoding(nn.Module):
    # Adds positional information using
    # sinusoidal functions
```

## Training Details

- **Dataset**: Built-in sample text (repeated for more data)
- **Training Time**: ~2-5 minutes on CPU, faster on GPU
- **Loss Function**: Cross-entropy loss
- **Optimizer**: AdamW with learning rate 3e-4
- **Batch Size**: 16 sequences

## Customization

You can easily modify the model by changing parameters in `simple_transformer.py`:

```python
model = SimpleTransformer(
    vocab_size=dataset.vocab_size,
    d_model=128,        # Embedding dimension
    num_heads=8,        # Attention heads
    num_layers=4,       # Transformer blocks
    d_ff=512,          # Feed-forward dimension
    max_length=BLOCK_SIZE
)
```

## Using Your Own Data

To train on your own text data:

1. Replace the `create_sample_text()` function with your text
2. Or modify the code to read from a file:

```python
def load_text_file(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.read()

# In train_model():
text = load_text_file('your_text_file.txt')
```

## Generation Parameters

When generating text, you can control:

- **Temperature**: Controls randomness (0.1 = conservative, 2.0 = creative)
- **Max Length**: Number of characters to generate
- **Prompt**: Starting text for generation

## Performance Tips

1. **GPU Usage**: Model automatically uses GPU if available
2. **Memory**: Reduce batch size if you run out of memory
3. **Training Time**: Increase epochs for better quality (diminishing returns after ~100-200 epochs)
4. **Quality**: Larger models generally produce better text but take longer to train

## Understanding the Output

During training, you'll see:
- **Train Loss**: How well the model fits the training data (lower is better)
- **Val Loss**: How well the model generalizes (should be close to train loss)
- **Generated Samples**: Examples of what the model has learned so far

## Next Steps

Once you understand this implementation, you can:

1. **Scale Up**: Increase model size, add more layers
2. **Different Tasks**: Adapt for classification, translation, etc.
3. **Advanced Features**: Add techniques like gradient clipping, learning rate scheduling
4. **Pre-training**: Train on larger datasets like books, Wikipedia, etc.

## Troubleshooting

- **CUDA out of memory**: Reduce batch size or model dimensions
- **Slow training**: Enable GPU acceleration or reduce model size
- **Poor generation quality**: Train for more epochs or increase model size
- **Import errors**: Ensure PyTorch is installed correctly

This implementation provides a solid foundation for understanding transformers and can be extended for more complex applications!