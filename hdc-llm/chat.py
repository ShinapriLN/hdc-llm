import torch
import numpy as np
import sys
import os
from transformers import AutoTokenizer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hdc.hypervector import Hypervector
from model import HDC_LLM
from hdc.semantic_memory import SemanticTokenMemory

def main():
    print("Initializing HDC-LLM (The Neuro-Symbolic Assistant)...")
    device = torch.device("cpu") # Performer CPU fallback
    
    # 1. Components
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-9b-it")
    # Semantic Encoder (The "Eyes")
    # used to creating strong representations for memory storage
    semantic_mem = SemanticTokenMemory(model_name="google/embeddinggemma-300m")
    
    # The Model
    model = HDC_LLM(num_tokens=tokenizer.vocab_size + 1000).to(device)
    
    # Load Weights if exist
    weights_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hdc_llm_weights.pth")
    if os.path.exists(weights_path):
        print(f"Loading trained weights from {weights_path}...")
        try:
            model.load_state_dict(torch.load(weights_path, map_location=device))
            print("Weights loaded successfully!")
        except Exception as e:
            print(f"Failed to load weights: {e}")
            print("Starting with random weights.")
    else:
        print("No weights found. Starting with random weights.")
    
    print("\n--- SYSTEM ONLINE ---")
    print("Type something. The model will try to complete it.")
    print("Type '/learn [fact]' to teach it something explicitly.")
    print("Type 'exit' to quit.")
    
    # Conversation History
    history_ids = []
    
    while True:
        user_input = input("\nUSER> ")
        if user_input.lower() in ["exit", "quit"]: break
        
        if user_input.startswith("/learn "):
            # Explicit Learning Mode
            fact = user_input[7:]
            print(f"Memorizing: '{fact}'...")
            
            # How to store? 
            # Context = First half, Target = Second half?
            # Or Context = "Question?", Target = "Answer."
            # Simple heuristic:
            parts = fact.split("->")
            if len(parts) == 2:
                q_txt, a_txt = parts[0].strip(), parts[1].strip()
                
                # Encode (using Semantic Memory for high quality vectors)
                # We need a vector for the whole strings.
                # We can sum token vectors.
                def text_to_vec(txt):
                    ids = tokenizer.encode(txt)
                    v = Hypervector(np.zeros(Hypervector.D, dtype=np.int32))
                    for i in ids:
                        v = v.bundle(semantic_mem.get_vector(i))
                    return v
                
                q_vec = text_to_vec(q_txt)
                a_vec = text_to_vec(a_txt)
                
                # Bundle into Memory
                model.memorize(q_vec, a_vec)
                print(f"Stored: {q_txt} -> {a_vec.similarity(model.memory.query(q_vec)):.2f} (retrievable)")
            else:
                print("Usage: /learn Question -> Answer")
            continue

        # Chat Mode
        # 1. Update Short Term Learning (Episodic)
        # Everything user says is context -> next user input?
        # Let's keep it simple: Just generate.
        
        input_ids = tokenizer.encode(user_input, return_tensors='pt').to(device)
        generated = input_ids[0].tolist()
        
        curr_in = input_ids
        print("AI> ", end="", flush=True)
        
        for _ in range(20):
            with torch.no_grad():
                logits = model(curr_in)
                next_token = torch.argmax(logits[0, -1, :]).item()
                
            generated.append(next_token)
            token_str = tokenizer.decode([next_token])
            print(token_str, end="", flush=True)
            
            curr_in = torch.tensor([generated]).to(device)
            
            # Stop token?
            if token_str == "." or token_str == "\n": break
            
        print() # Newline

if __name__ == "__main__":
    main()
