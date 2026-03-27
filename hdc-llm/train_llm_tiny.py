import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, IterableDataset
from transformers import AutoTokenizer
from datasets import load_dataset
import sys
import os
import re

# Path setup
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import HDC_LLM
from hdc.hypervector import Hypervector

# Accelerator Setup
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experimental_accel"))
try:
    from custom_acc import CustomLinear
    print("SUCCESS: Loaded custom accelerator 'custom_acc'.")
except ImportError as e:
    print(f"ERROR: Failed to load custom_acc: {e}")
    sys.exit(1)

# Tiny Config for 512MB VRAM
BATCH_SIZE = 32 # Backoff from 64
SEQ_LEN = 32
LR = 1e-3
STEPS = 500
SAVE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hdc_llm_tiny.pth")

# Custom Patching
Hypervector.D = 1024
print(f"Patched Hypervector Dimension to {Hypervector.D}")

class ThaiWikiDataset(IterableDataset):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.dataset = load_dataset("pythainlp/thai_wikipedia_clean_20230101", split="train", streaming=True)
        
    def __iter__(self):
        buffer = []
        for row in self.dataset:
            text = row['text']
            if not text: continue
            text = re.sub(r'[^ก-๙a-zA-Z0-9\s]', '', text)
            if len(text) < 10: continue
            tokens = self.tokenizer.encode(text)
            buffer.extend(tokens)
            while len(buffer) >= SEQ_LEN + 1:
                yield torch.tensor(buffer[:SEQ_LEN+1])
                buffer = buffer[SEQ_LEN:]

def main():
    device = torch.device("cpu") # PyTorch logic on CPU, Linear Ops on GPU via Accelerator
    print(f"Training on {device} with AMD OpenCL Accelerator (Tiny Config)...")
    
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-9b-it")
    
    # Tiny Model Parameters
    dim = 64
    hdc_dim = 1024
    depth = 2
    heads = 2
    
    print(f"Model Config: Dim={dim}, HDC_Dim={hdc_dim}, Depth={depth}, Heads={heads}")
    
    model = HDC_LLM(
        num_tokens=tokenizer.vocab_size + 1000, 
        dim=dim, 
        depth=depth, 
        heads=heads, 
        hdc_dim=hdc_dim, 
        linear_cls=CustomLinear
    ).to(device)
    
    model.train()
    
    optimizer = optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    
    ds = ThaiWikiDataset(tokenizer)
    dl = DataLoader(ds, batch_size=BATCH_SIZE)
    
    print(f"Starting TINY training for {STEPS} steps...")
    step = 0
    
    for batch in dl:
        batch = batch.to(device)
        inputs = batch[:, :-1]
        targets = batch[:, 1:]
        
        optimizer.zero_grad()
        logits = model(inputs)
        
        logits_flat = logits.reshape(-1, logits.size(-1))
        targets_flat = targets.reshape(-1)
        
        loss = loss_fn(logits_flat, targets_flat)
        loss.backward()
        optimizer.step()
        
        step += 1
        if step % 10 == 0:
            print(f"Step {step}/{STEPS} | Loss: {loss.item():.4f}")
            
        if step >= STEPS:
            break
            
    print("Training Complete.")
    print(f"Saving tiny weights to {SAVE_PATH}...")
    torch.save(model.state_dict(), SAVE_PATH)
    print("Saved!")

if __name__ == "__main__":
    main()
