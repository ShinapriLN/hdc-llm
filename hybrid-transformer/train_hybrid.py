import torch
import torch.optim as optim
from torch.utils.data import DataLoader, IterableDataset
from transformers import AutoTokenizer
from datasets import load_dataset
import sys
import os
import numpy as np

# Path hacks to import from parent
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hdc.hypervector import Hypervector
from hdc.distributed_memory import LSHDistributedMemory
from hdc.semantic_memory import SemanticTokenMemory
from hdc.token_memory import TokenMemory

from model import HybridPerformerHDC

# --- Configuration ---
BATCH_SIZE = 4
SEQ_LEN = 64
LEARNING_RATE = 1e-4
EPOCHS = 1
PREFILL_TOKENS = 50000  # How much knowledge to put in HDC
TRAIN_TOKENS = 50000    # How much to train the NN
BUCKETS = 1024          # Keep it small for quick demo (can go to 65k)
DIM = 256
DEPTH = 2               # Shallow network
HEADS = 4

class TextStreamDataset(IterableDataset):
    def __init__(self, tokenizer, limit_tokens=50000):
        self.tokenizer = tokenizer
        self.limit = limit_tokens
        self.dataset = load_dataset("pythainlp/thai_wikipedia_clean_20230101", split="train", streaming=True)
        
    def __iter__(self):
        count = 0
        buffer = []
        for row in self.dataset:
            text = row['text']
            if not text or len(text) < 10: continue
            
            # Simple cleaning
            import re
            text = re.sub(r'[^ก-๙a-zA-Z0-9\s]', '', text)
            
            tokens = self.tokenizer.encode(text)
            buffer.extend(tokens)
            
            # Yield sequences
            while len(buffer) >= SEQ_LEN + 1:
                yield torch.tensor(buffer[:SEQ_LEN+1]) # Input + Target
                buffer = buffer[SEQ_LEN:] # Slide window
                
            count += len(tokens)
            if count >= self.limit:
                break

def prefill_memory(memory, tokenizer):
    """
    Fills the LSH Memory with N-gram associations (Context -> Target).
    This creates the "Knowledge Base".
    """
    print("--- Pre-filling HDC Memory (The Knowledge Base) ---")
    dataset = load_dataset("pythainlp/thai_wikipedia_clean_20230101", split="train", streaming=True)
    
    ngram_size = 5
    count = 0
    buffer_ids = []
    
    # We need a way to turn ID -> Vector
    # We reuse the same Semantic Memory logic?
    # Actually, for the Neural Bridge, the "Query" comes from the NN.
    # The "Memory" stores (Context_Vector + Target_Vector).
    # NN Query ~ Context_Vector.
    # NN Value ~ Target_Vector.
    
    # Crucially: ideally the NN's "Query Projector" learns to match the HDC's "Context Representation".
    # BUT HDC contexts are built from permutations of atomic vectors.
    # The NN just outputs a blob.
    # It might be hard for the NN to match the EXACT permutation logic of manual HDC.
    # EASIER APPROACH: 
    # Let the NN learn to match the keys.
    # But we need stable keys.
    # Let's just use Standard HDC encoding to fill the memory.
    # The NN will eventually learn that "State X" maps to "HDC Vector Y" which retrieves "Z".
    
    # To keep it simple for this script, we assume the TokenMemory (Atomic) is available globally
    # or passed around.
    pass # We will do this logic inside main using the semantic memory object.

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Tokenizer
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-9b-it")
    vocab_size = tokenizer.vocab_size + 1000 # Safety buffer
    
    # 2. HDC Components
    print("Initializing HDC Memory...")
    # Semantic Atoms
    semantic_mem = SemanticTokenMemory(model_name="google/embeddinggemma-300m")
    # LSH Storage
    lsh_mem = LSHDistributedMemory(k_bits=10) # 1024 buckets
    
    # 3. Pre-fill Memory
    # We read text, encode typical HDC 5-grams, and store in LSH.
    print(f"Reading {PREFILL_TOKENS} tokens to populate memory...")
    ds_iter = iter(TextStreamDataset(tokenizer, limit_tokens=PREFILL_TOKENS))
    
    # Helper to encode context
    def encode_context(buffer_ids):
        # P^4(A) * P^3(B) * ...
        dim = Hypervector.D
        ctx_vec = Hypervector(np.zeros(dim, dtype=np.int32))
        
        # We need atomic vectors
        vectors = []
        for token_id in buffer_ids:
            # We assume we can get text? Or just ID?
            # SemanticMemory needs text for best results, but cache handles ID.
            # Using raw ID lookup for speed here (assuming cache populated or fallback)
            # Actually SemanticMemory.get_vector returns projections.
            v = semantic_mem.get_vector(token_id) 
            vectors.append(v)
            
        # Bind permuted
        # A B C D -> predict E
        # Context = P(A)*P(B)*P(C)*P(D) roughly
        # Standard: sum(P^i(V_i)) or prod
        # Let's use product (binding)
        
        result = vectors[0] # Start with first
        for i in range(1, len(vectors)):
             # shift accumulated? or shift each?
             # Standard N-gram: P^n-1(t1) * ... P^0(tn)
             result = result.permute(1).bind(vectors[i])
             
        return result

    # Loop for pre-fill
    total_toks = 0
    buffer = []
    
    # Just raw streaming for pre-fill
    # This is slightly inefficient re-tokenizing, but safe.
    raw_ds = load_dataset("pythainlp/thai_wikipedia_clean_20230101", split="train", streaming=True)
    ngram = 5
    
    for row in raw_ds:
        if total_toks >= PREFILL_TOKENS: break
        text = row['text']
        if not text: continue
        ids = tokenizer.encode(text)
        
        for t_id in ids:
            buffer.append(t_id)
            if len(buffer) >= ngram + 1: # Context + Target
                ctx = buffer[-(ngram+1):-1]
                target = buffer[-1]
                
                # HDC Ops
                ctx_v = encode_context(ctx)
                tgt_v = semantic_mem.get_vector(target)
                
                # Store in LSH
                lsh_mem.bundle(ctx_v, tgt_v)
            
            total_toks += 1
            if total_toks >= PREFILL_TOKENS: break
            
    print(f"Memory populated with knowledge from {total_toks} tokens.")
            
    # 4. Neural Model
    print("Initializing Hybrid Model...")
    model = HybridPerformerHDC(
        num_tokens=vocab_size,
        dim=DIM,
        depth=DEPTH,
        heads=HEADS,
        hdc_dim=Hypervector.D,
        memory_backend=lsh_mem # Inject the filled memory
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # 5. Training Loop
    print("Starting Neural Training...")
    model.train()
    
    train_loader = DataLoader(
        TextStreamDataset(tokenizer, limit_tokens=TRAIN_TOKENS),
        batch_size=BATCH_SIZE
    )
    
    step = 0
    total_loss = 0
    
    for batch in train_loader:
        # batch: (B, Seq)
        batch = batch.to(device)
        
        optimizer.zero_grad()
        loss = model(batch, return_loss=True)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        step += 1
        
        if step % 10 == 0:
            print(f"Step {step}, Loss: {loss.item():.4f}")
            
    print("Training Complete.")
    
    # 6. Generation Test
    print("\n--- Generating with Hybrid Logic ---")
    model.eval()
    prompts = ["ประเทศไทย", "วิทยาศาสตร์", "คอมพิวเตอร์"]
    
    for p in prompts:
        input_ids = tokenizer.encode(p, return_tensors='pt').to(device)
        generated = input_ids[0].tolist()
        
        # Simple greedy generation
        curr_in = input_ids
        for _ in range(30):
            outputs = model(curr_in) # Logits (1, Seq, Vocab)
            next_token_logits = outputs[0, -1, :]
            next_token = torch.argmax(next_token_logits).item()
            
            generated.append(next_token)
            curr_in = torch.tensor([generated]).to(device) # Inefficient but easy
            
        text = tokenizer.decode(generated)
        print(f"Prompt: {p}")
        print(f"Result: {text}")
        print("-" * 20)

if __name__ == "__main__":
    main()
