import torch
import torch.nn as nn
import sys
import os
import readline
import re
from transformers import AutoTokenizer

# Path setup
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import HDC_LLM
from hdc.hypervector import Hypervector

# Accelerator Setup (must be same as training)
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experimental_accel"))
try:
    from custom_acc import CustomLinear
    print("SUCCESS: Loaded custom accelerator 'custom_acc'.")
except ImportError as e:
    print(f"ERROR: Failed to load custom_acc: {e}")
    sys.exit(1)

# Tiny Config Patch
Hypervector.D = 1024

class TinyHDCAssistant:
    def __init__(self, model_path="hdc-llm/hdc_llm_tiny.pth"):
        self.device = torch.device("cpu")
        print("Loading Tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-9b-it")
        
        # Tiny Config
        dim = 64
        hdc_dim = 1024
        depth = 2
        heads = 2
        
        print(f"Initializing Tiny HDC-LLM (Dim={dim}, HDC={hdc_dim})...")
        self.model = HDC_LLM(
            num_tokens=self.tokenizer.vocab_size + 1000,
            dim=dim,
            depth=depth,
            heads=heads,
            hdc_dim=hdc_dim,
            linear_cls=CustomLinear
        ).to(self.device)
        
        print(f"Loading weights from {model_path}...")
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print("Weights loaded successfully!")
            
            # Move to GPU for inference
            print("Moving weights to Persistent GPU Memory...")
            for name, module in self.model.named_modules():
                if isinstance(module, CustomLinear):
                    module.ensure_gpu()
        else:
            print("WARNING: Model weights not found! Using random initialization.")
            
        self.model.eval()
        
    def generate(self, prompt, max_len=50):
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        
        # Simple generation loop
        curr_ids = input_ids
        for _ in range(max_len):
            with torch.no_grad():
                logits = self.model(curr_ids)
            
            next_token_logits = logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(0)
            
            curr_ids = torch.cat([curr_ids, next_token], dim=1)
            
            if next_token.item() == self.tokenizer.eos_token_id:
                break
                
        return self.tokenizer.decode(curr_ids[0], skip_special_tokens=True)
        
    def learn(self, fact):
        """
        Online Learning: Project fact to HDC memory.
        """
        # For simplicity in this demo, just call the model's learn feature if implemented
        # or simulate it. HDC_LLM doesn't expose a simple .learn() method yet in model.py, 
        # it has `brain_to_hdc` and `memory.add`.
        # Let's verify model.py.
        pass

def chat_loop():
    print("\n" + "="*40)
    print("🤖 Tiny HDC-LLM Chat (Accelerated) 🤖")
    print("Type '/exit' to quit.")
    print("="*40 + "\n")
    
    bot = TinyHDCAssistant()
    
    while True:
        try:
            user_input = input("You: ")
            if user_input.strip().lower() == '/exit':
                print("Goodbye!")
                break
            
            if not user_input.strip():
                continue
                
            response = bot.generate(user_input)
            print(f"Bot: {response}")
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    chat_loop()
