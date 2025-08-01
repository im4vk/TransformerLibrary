#!/usr/bin/env python3
"""
Quick test script to verify the transformer setup works correctly.
Run this before training to make sure everything is properly installed.
"""

import sys
import torch
import numpy as np

def test_pytorch_installation():
    """Test PyTorch installation and basic functionality"""
    print("Testing PyTorch installation...")
    
    try:
        # Test basic tensor operations
        x = torch.randn(2, 3)
        y = torch.randn(3, 2)
        z = torch.mm(x, y)
        
        print(f"✓ PyTorch version: {torch.__version__}")
        print(f"✓ Basic tensor operations work")
        
        # Test CUDA availability
        if torch.cuda.is_available():
            print(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
            device = torch.device('cuda')
        else:
            print("⚠ CUDA not available, will use CPU")
            device = torch.device('cpu')
            
        return device
        
    except Exception as e:
        print(f"✗ PyTorch test failed: {e}")
        return None

def test_transformer_import():
    """Test that our transformer module can be imported"""
    print("\nTesting transformer module import...")
    
    try:
        from simple_transformer import SimpleTransformer, CharDataset
        print("✓ Transformer modules imported successfully")
        return True
    except Exception as e:
        print(f"✗ Import failed: {e}")
        return False

def test_model_creation():
    """Test that we can create a transformer model"""
    print("\nTesting model creation...")
    
    try:
        from simple_transformer import SimpleTransformer
        
        model = SimpleTransformer(
            vocab_size=50,
            d_model=64,
            num_heads=4,
            num_layers=2,
            d_ff=256,
            max_length=32
        )
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        print(f"✓ Model created successfully with {total_params:,} parameters")
        
        return model
        
    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        return None

def test_forward_pass(model, device):
    """Test a forward pass through the model"""
    print("\nTesting forward pass...")
    
    try:
        model.to(device)
        model.eval()
        
        # Create dummy input
        batch_size = 2
        seq_length = 16
        vocab_size = 50
        
        x = torch.randint(0, vocab_size, (batch_size, seq_length)).to(device)
        
        with torch.no_grad():
            logits, _ = model(x)
            
        expected_shape = (batch_size, seq_length, vocab_size)
        assert logits.shape == expected_shape, f"Expected {expected_shape}, got {logits.shape}"
        
        print(f"✓ Forward pass successful, output shape: {logits.shape}")
        return True
        
    except Exception as e:
        print(f"✗ Forward pass failed: {e}")
        return False

def test_dataset_creation():
    """Test dataset creation and data loading"""
    print("\nTesting dataset creation...")
    
    try:
        from simple_transformer import CharDataset
        from torch.utils.data import DataLoader
        
        # Create a small test dataset
        test_text = "hello world this is a test"
        dataset = CharDataset(test_text, block_size=8)
        
        print(f"✓ Dataset created with vocab size: {dataset.vocab_size}")
        
        # Test data loader
        dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
        
        for x, y in dataloader:
            print(f"✓ Data loader works, batch shapes: x={x.shape}, y={y.shape}")
            break
            
        return True
        
    except Exception as e:
        print(f"✗ Dataset test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("=" * 60)
    print("Testing Transformer Setup")
    print("=" * 60)
    
    # Test PyTorch
    device = test_pytorch_installation()
    if device is None:
        print("\n❌ PyTorch installation test failed!")
        sys.exit(1)
    
    # Test imports
    if not test_transformer_import():
        print("\n❌ Module import test failed!")
        sys.exit(1)
    
    # Test model creation
    model = test_model_creation()
    if model is None:
        print("\n❌ Model creation test failed!")
        sys.exit(1)
    
    # Test forward pass
    if not test_forward_pass(model, device):
        print("\n❌ Forward pass test failed!")
        sys.exit(1)
    
    # Test dataset
    if not test_dataset_creation():
        print("\n❌ Dataset test failed!")
        sys.exit(1)
    
    print("\n" + "=" * 60)
    print("🎉 All tests passed! Your setup is ready.")
    print("You can now run:")
    print("  python simple_transformer.py  # to train the model")
    print("  python generate_text.py       # to generate text (after training)")
    print("=" * 60)

if __name__ == "__main__":
    main()