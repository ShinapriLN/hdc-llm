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
# Since we are in the same dir, direct import works if run as script
# But we need to handle the case where "model" namespace collides with "trainable-projection/model"
# Let's import directly from file path to be safe, or just "from model import HDC_LLM"
# Because we are running this script directly, cwd is likely project root, but sys.path[0] might be the script dir.
# Let's trust standard import if possible.
from model import HDC_LLM
from hdc.semantic_memory import SemanticTokenMemory

# Config
BATCH_SIZE = 4
SEQ_LEN = 64
LR = 1e-4
STEPS = 500  # Enough to show loss drop on CPU, effectively "training"
SAVE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hdc_llm_weights.pth")

class ThaiWikiDataset(IterableDataset):
    def __init__(self, tokenizer, max_steps=1000):
        self.tokenizer = tokenizer
        self.max_steps = max_steps
        self.dataset = load_dataset("pythainlp/thai_wikipedia_clean_20230101", split="train", streaming=True)
        
    def __iter__(self):
        buffer = []
        for row in self.dataset:
            text = row['text']
            if not text: continue
            
            # Clean
            text = re.sub(r'[^ก-๙a-zA-Z0-9\s]', '', text)
            if len(text) < 10: continue
            
            tokens = self.tokenizer.encode(text)
            buffer.extend(tokens)
            
            while len(buffer) >= SEQ_LEN + 1:
                yield torch.tensor(buffer[:SEQ_LEN+1])
                buffer = buffer[SEQ_LEN:]

def main():
    device = torch.device("cpu") # CPU for consistent behavior without GPU
    print(f"Training on {device}...")
    
    # 1. Tokenizer
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-9b-it")
    
    # 2. Model
    print("Initializing HDC-LLM...")
    model = HDC_LLM(num_tokens=tokenizer.vocab_size + 1000).to(device)
    model.train()
    
    # 3. Optimizer
    optimizer = optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    
    # 4. Data
    ds = ThaiWikiDataset(tokenizer)
    dl = DataLoader(ds, batch_size=BATCH_SIZE)
    
    # 5. Loop
    print(f"Starting training for {STEPS} steps...")
    step = 0
    total_loss = 0
    
    for batch in dl:
        batch = batch.to(device)
        # Input: [0..N-1], Target: [1..N]
        inputs = batch[:, :-1]
        targets = batch[:, 1:]
        
        optimizer.zero_grad()
        
        # Forward
        logits = model(inputs)
        
        # Loss
        # Flatten
        logits_flat = logits.reshape(-1, logits.size(-1))
        targets_flat = targets.reshape(-1)
        
        loss = loss_fn(logits_flat, targets_flat)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        step += 1
        
        if step % 10 == 0:
            print(f"Step {step}/{STEPS} | Loss: {loss.item():.4f}")
            
        if step >= STEPS:
            break
            
    print("Training Complete.")
    
    # 6. Save
    print(f"Saving weights to {SAVE_PATH}...")
    torch.save(model.state_dict(), SAVE_PATH)
    print("Saved!")

if __name__ == "__main__":
    main()
