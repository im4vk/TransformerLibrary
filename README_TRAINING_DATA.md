# Training Data System for Transformer

This directory contains a comprehensive training data system for the transformer model with multiple text files that can be combined in various ways.

## 📁 Training Data Files

The `training_data/` directory contains diverse text samples:

- **`story_data.txt`** - Fantasy narrative about Princess Elena and magical adventures
- **`dialogue_data.txt`** - Natural conversations between characters (hiking dialogue)
- **`descriptive_data.txt`** - Rich descriptive prose about natural landscapes
- **`technical_data.txt`** - Technical explanations about neural networks and AI
- **`poetry_data.txt`** - Various poems and poetic expressions
- **`casual_data.txt`** - Everyday conversational text and informal writing
- **`science_data.txt`** - Scientific explanations covering biology, physics, and chemistry

**Total**: ~19,000 characters across 7 diverse text files

## 🔧 Data Combination Tool

### `data_combiner.py`

A flexible script to combine multiple text files into training corpora:

```bash
# Basic combination (default)
python data_combiner.py

# Advanced options
python data_combiner.py --chunk-size 500 --repeat 3 --output large_corpus.txt
python data_combiner.py --no-shuffle --output sequential_corpus.txt
```

**Options:**
- `--data_dir`: Directory containing text files (default: `training_data`)
- `--output`: Output filename (default: `combined_training_data.txt`)
- `--chunk-size`: Break texts into chunks for better mixing
- `--repeat`: Repeat the corpus multiple times
- `--no-shuffle`: Disable shuffling for sequential combination

## 🎯 Training Scripts

### Quick Demo Training
```bash
python demo_combined_training.py
```
- Lightweight training demo (~7 minutes)
- Uses combined training data
- Generates sample text
- Creates `demo_model.pth`

### Full Training Pipeline
```bash
python train_with_combined_data.py
```
- Comprehensive training with larger model
- Advanced hyperparameters
- Detailed progress tracking
- Creates `trained_transformer_combined.pth`

## 📊 Training Results

After running `demo_combined_training.py`:

- **Training Data**: 19,101 characters
- **Vocabulary**: 70 unique characters
- **Model Parameters**: 415,686
- **Training Time**: ~7 minutes (CPU)
- **Final Loss**: ~1.13

### Sample Outputs
The model learns to generate text in different styles:
- Fantasy narrative style from story data
- Technical explanations from technical data  
- Conversational patterns from dialogue data
- Descriptive language from nature descriptions

## 🚀 Usage Examples

### 1. Create Custom Training Corpus
```bash
# Mix data with 500-character chunks, repeat 3x
python data_combiner.py --chunk-size 500 --repeat 3

# Sequential combination without shuffling
python data_combiner.py --no-shuffle --output ordered_corpus.txt
```

### 2. Train with Different Data Combinations
```bash
# Quick training test
python demo_combined_training.py

# Full training pipeline
python train_with_combined_data.py
```

### 3. Add Your Own Data
1. Create new `.txt` files in `training_data/` directory
2. Run `python data_combiner.py` to include them
3. Train with `python demo_combined_training.py`

## 🔍 Data Statistics

| File | Characters | Content Type |
|------|-----------|--------------|
| story_data.txt | 2,626 | Fantasy narrative |
| dialogue_data.txt | 2,455 | Conversational |
| technical_data.txt | 3,269 | Technical/AI |
| science_data.txt | 3,353 | Scientific |
| casual_data.txt | 2,865 | Informal text |
| descriptive_data.txt | 2,617 | Nature descriptions |
| poetry_data.txt | 1,995 | Poetic expressions |

## 💡 Tips for Best Results

1. **Diverse Content**: Mix different text types for versatile generation
2. **Chunk Mixing**: Use `--chunk-size` to interleave different styles
3. **Repetition**: Use `--repeat` to increase training data size
4. **Progressive Training**: Start with demo, then use full training
5. **Custom Data**: Add domain-specific text files for specialized models

## 🎨 Text Generation Quality

The model learns patterns from all data types:
- **Narrative flow** from story data
- **Natural dialogue** from conversation data  
- **Technical terminology** from AI/science content
- **Descriptive language** from nature writing
- **Rhythmic patterns** from poetry

Training with diverse data creates a more versatile text generator!