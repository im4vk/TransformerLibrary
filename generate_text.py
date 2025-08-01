import torch
import torch.nn.functional as F
from simple_transformer import SimpleTransformer

def load_model(model_path='simple_transformer.pth'):
    """Load a trained transformer model"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    
    # Create model with same architecture
    model = SimpleTransformer(
        vocab_size=checkpoint['vocab_size'],
        d_model=128,
        num_heads=8,
        num_layers=4,
        d_ff=512,
        max_length=64
    )
    
    # Load state dict
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    return model, checkpoint['stoi'], checkpoint['itos'], device

def generate_text_interactive(model, stoi, itos, device, prompt="Once", max_length=200, temperature=0.8):
    """Generate text with the loaded model"""
    # Convert prompt to tensor
    context = torch.tensor([stoi.get(c, 0) for c in prompt], 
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
            next_char = itos[next_char_idx.item()]
            generated.append(next_char)
            
            # Keep context within reasonable bounds
            if context.size(1) > 100:
                context = context[:, -50:]
                
    return prompt + ''.join(generated)

def main():
    try:
        print("Loading trained transformer model...")
        model, stoi, itos, device = load_model()
        print(f"Model loaded successfully on {device}")
        print(f"Vocabulary size: {len(stoi)}")
        print("-" * 50)
        
        while True:
            print("\nText Generation Options:")
            print("1. Enter custom prompt")
            print("2. Use preset prompts")
            print("3. Quit")
            
            choice = input("\nEnter your choice (1-3): ").strip()
            
            if choice == '1':
                prompt = input("Enter your prompt: ").strip()
                if not prompt:
                    prompt = "Once"
                    
                length = input("Enter max length (default 150): ").strip()
                try:
                    max_length = int(length) if length else 150
                except ValueError:
                    max_length = 150
                    
                temp = input("Enter temperature 0.1-2.0 (default 0.8): ").strip()
                try:
                    temperature = float(temp) if temp else 0.8
                    temperature = max(0.1, min(2.0, temperature))
                except ValueError:
                    temperature = 0.8
                
                print(f"\nGenerating with prompt: '{prompt}'")
                print("-" * 40)
                generated = generate_text_interactive(model, stoi, itos, device, 
                                                    prompt, max_length, temperature)
                print(generated)
                
            elif choice == '2':
                preset_prompts = [
                    "Once upon a time",
                    "The programmer", 
                    "Artificial intelligence",
                    "In a world where",
                    "The future of"
                ]
                
                print("\nPreset prompts:")
                for i, prompt in enumerate(preset_prompts, 1):
                    print(f"{i}. {prompt}")
                    
                try:
                    prompt_choice = int(input("Choose a prompt (1-5): ")) - 1
                    if 0 <= prompt_choice < len(preset_prompts):
                        prompt = preset_prompts[prompt_choice]
                        print(f"\nGenerating with prompt: '{prompt}'")
                        print("-" * 40)
                        generated = generate_text_interactive(model, stoi, itos, device, 
                                                            prompt, 150, 0.8)
                        print(generated)
                    else:
                        print("Invalid choice!")
                except ValueError:
                    print("Invalid input!")
                    
            elif choice == '3':
                print("Goodbye!")
                break
                
            else:
                print("Invalid choice! Please enter 1, 2, or 3.")
                
    except FileNotFoundError:
        print("Error: No trained model found!")
        print("Please run 'python simple_transformer.py' first to train a model.")
    except Exception as e:
        print(f"Error loading model: {e}")

if __name__ == "__main__":
    main()