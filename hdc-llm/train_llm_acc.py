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

# Accelerator Setup
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experimental_accel"))
try:
    from custom_acc import CustomLinear
    print("SUCCESS: Loaded custom accelerator 'custom_acc'.")
except ImportError as e:
    print(f"ERROR: Failed to load custom_acc: {e}")
    sys.exit(1)

# Config
BATCH_SIZE = 4
SEQ_LEN = 64
LR = 1e-4
STEPS = 200 # Accelerated training!
SAVE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hdc_llm_acc_weights.pth")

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
    device = torch.device("cpu") # Accelerators handle their own compute
    print(f"Training on {device} with AMD OpenCL Accelerator...")
    
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-9b-it")
    
    print("Initializing HDC-LLM with CustomLinear...")
    # Inject CustomLinear for the 256 <-> 10000 projections
    model = HDC_LLM(num_tokens=tokenizer.vocab_size + 1000, linear_cls=CustomLinear).to(device)
    model.train()
    
    optimizer = optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    
    ds = ThaiWikiDataset(tokenizer)
    dl = DataLoader(ds, batch_size=BATCH_SIZE)
    
    print(f"Starting ACCELERATED training for {STEPS} steps...")
    step = 0
    total_loss = 0
    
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
    print(f"Saving accelerated weights to {SAVE_PATH}...")
    torch.save(model.state_dict(), SAVE_PATH)
    print("Saved!")

if __name__ == "__main__":
    main()
