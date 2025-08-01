#!/usr/bin/env python3
"""
Data combiner script for transformer training.
Combines multiple text files into a single training corpus.
"""

import os
import random
import argparse
from pathlib import Path

def load_text_files(data_dir):
    """Load all text files from the training data directory"""
    text_files = {}
    data_path = Path(data_dir)
    
    if not data_path.exists():
        print(f"Error: Directory {data_dir} does not exist!")
        return {}
    
    for file_path in data_path.glob("*.txt"):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                text_files[file_path.name] = content
                print(f"Loaded {file_path.name}: {len(content)} characters")
        except Exception as e:
            print(f"Error loading {file_path.name}: {e}")
    
    return text_files

def combine_texts(text_files, shuffle_chunks=True, chunk_size=None):
    """
    Combine multiple text files into a single corpus.
    
    Args:
        text_files: Dictionary of filename -> content
        shuffle_chunks: Whether to shuffle the order of text chunks
        chunk_size: If specified, break texts into chunks of this size
    """
    if not text_files:
        return ""
    
    combined_parts = []
    
    if chunk_size:
        # Break each text into chunks and mix them
        all_chunks = []
        for filename, content in text_files.items():
            # Split content into chunks
            for i in range(0, len(content), chunk_size):
                chunk = content[i:i + chunk_size]
                if len(chunk) > 100:  # Only include substantial chunks
                    all_chunks.append((filename, chunk))
        
        if shuffle_chunks:
            random.shuffle(all_chunks)
        
        combined_parts = [chunk for _, chunk in all_chunks]
    else:
        # Combine entire files
        file_order = list(text_files.keys())
        if shuffle_chunks:
            random.shuffle(file_order)
        
        combined_parts = [text_files[filename] for filename in file_order]
    
    # Join with double newlines to separate sections
    return "\n\n".join(combined_parts)

def clean_text(text):
    """Clean and normalize the combined text"""
    # Remove excessive whitespace
    lines = text.split('\n')
    cleaned_lines = []
    
    for line in lines:
        line = line.strip()
        if line:  # Skip empty lines
            cleaned_lines.append(line)
    
    # Join with single spaces and normalize
    cleaned = ' '.join(cleaned_lines)
    
    # Remove excessive spaces
    while '  ' in cleaned:
        cleaned = cleaned.replace('  ', ' ')
    
    return cleaned.strip()

def create_training_corpus(data_dir="training_data", output_file="combined_training_data.txt", 
                          shuffle=True, chunk_size=None, repeat_factor=1):
    """
    Create a combined training corpus from multiple text files.
    
    Args:
        data_dir: Directory containing text files
        output_file: Output filename for combined corpus
        shuffle: Whether to shuffle the order of content
        chunk_size: Size of chunks to break texts into (None for whole files)
        repeat_factor: How many times to repeat the corpus
    """
    print("🔄 Combining training data files...")
    print("=" * 50)
    
    # Load all text files
    text_files = load_text_files(data_dir)
    
    if not text_files:
        print("No text files found! Please add some .txt files to the training_data directory.")
        return
    
    print(f"\nFound {len(text_files)} text files:")
    total_chars = sum(len(content) for content in text_files.values())
    print(f"Total characters: {total_chars:,}")
    
    # Set random seed for reproducible shuffling
    random.seed(42)
    
    # Combine texts
    combined = combine_texts(text_files, shuffle_chunks=shuffle, chunk_size=chunk_size)
    
    # Clean the text
    combined = clean_text(combined)
    
    # Repeat if requested
    if repeat_factor > 1:
        combined = (combined + "\n\n") * repeat_factor
        combined = combined.strip()
    
    # Save combined corpus
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(combined)
    
    print(f"\n✅ Combined corpus saved to '{output_file}'")
    print(f"Final corpus length: {len(combined):,} characters")
    
    # Show vocabulary preview
    chars = sorted(list(set(combined)))
    print(f"Vocabulary size: {len(chars)} unique characters")
    print(f"Character set: {''.join(chars[:50])}" + ("..." if len(chars) > 50 else ""))
    
    return combined

def main():
    parser = argparse.ArgumentParser(description="Combine text files for transformer training")
    parser.add_argument("--data_dir", default="training_data", 
                       help="Directory containing text files")
    parser.add_argument("--output", default="combined_training_data.txt",
                       help="Output filename for combined corpus")
    parser.add_argument("--no-shuffle", action="store_true",
                       help="Don't shuffle the order of content")
    parser.add_argument("--chunk-size", type=int,
                       help="Break texts into chunks of this size")
    parser.add_argument("--repeat", type=int, default=1,
                       help="How many times to repeat the corpus")
    
    args = parser.parse_args()
    
    create_training_corpus(
        data_dir=args.data_dir,
        output_file=args.output,
        shuffle=not args.no_shuffle,
        chunk_size=args.chunk_size,
        repeat_factor=args.repeat
    )

if __name__ == "__main__":
    main()