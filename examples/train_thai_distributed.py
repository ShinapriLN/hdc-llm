import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from datasets import load_dataset
from hdc.token_model import HDCTokenModel
from hdc.semantic_memory import SemanticTokenMemory
from hdc.distributed_memory import LSHDistributedMemory
import torch

import re

def dataset_generator(dataset):
    """Yields text content from the dataset."""
    # Keep only Thai, English, Digits, and whitespace
    pattern = re.compile(r'[^ก-๙a-zA-Z0-9\s]')
    
    for row in dataset:
        text = row['text']
        if text and len(text) > 20:
            # Clean noise
            cleaned = pattern.sub('', text)
            # Collapse multiple spaces
            cleaned = ' '.join(cleaned.split())
            if len(cleaned) > 20:
                yield cleaned

def main():
    print("Initializing Distributed Semantic HDC Model (Refined)...")
    
    embedding_model_name = "google/embeddinggemma-300m"
    tokenizer_model_name = "google/gemma-2-9b-it"
    
    try:
        # 1. Semantic Atomic Memory
        memory = SemanticTokenMemory(model_name=embedding_model_name)
    except Exception as e:
        print(f"Failed to load semantic model: {e}")
        return

    # 2. Distributed Associative Memory
    # Scaling Up! 65,536 buckets (16 bits)
    # This requires significant RAM (~2.6GB for buckets alone + embeddings)
    dist_memory = LSHDistributedMemory(k_bits=16)
    print("Distributed Memory Initialized (65,536 Scaling).")

    # 3. Model
    # N-gram 6: Context is 5 words deep.
    model = HDCTokenModel(
        model_name=tokenizer_model_name, 
        ngram_size=6, 
        memory=memory,
        distributed_memory=dist_memory
    )
    
    print("Loading Thai Wikipedia dataset...")
    dataset = load_dataset("pythainlp/thai_wikipedia_clean_20230101", split="train", streaming=True)
    
    # Train
    # Massive Scale: 1,000,000 Tokens
    TARGET_TOKENS = 1000000 
    
    model.train_stream(dataset_generator(dataset), limit_tokens=TARGET_TOKENS)
    
    # Generate
    # With 6-gram, we need at least 5 tokens of context.
    # Using longer prompts for valid context.
    prompts = [
        "ประเทศไทยเป็นประเทศที่",  # Thailand is a country that
        "ประวัติศาสตร์ของประเทศไทย",  # History of Thailand
        "วิทยาศาสตร์และเทคโนโลยี",  # Science and Technology
        "คอมพิวเตอร์และอินเทอร์เน็ต",  # Computer and Internet
        "มหาวิทยาลัยในประเทศไทย",  # Universities in Thailand
    ]
    
    print("\n--- Distributed Semantic Generation Results ---")
    for p in prompts:
        try:
            output = model.generate(p, length=50) # Increased length to see stability
            print(f"Prompt: {p}")
            print(f"Generated: {output}")
            print("-" * 20)
        except Exception as e:
            print(f"Error generating for {p}: {e}")

if __name__ == "__main__":
    main()
