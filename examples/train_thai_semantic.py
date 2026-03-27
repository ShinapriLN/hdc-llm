import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from datasets import load_dataset
from hdc.token_model import HDCTokenModel
from hdc.semantic_memory import SemanticTokenMemory
import torch

def dataset_generator(dataset):
    """Yields text content from the dataset."""
    for row in dataset:
        text = row['text']
        if text and len(text) > 10:
            yield text

def main():
    print("Initializing Semantic HDC Model...")
    
    # Using Semantic Token Memory
    # Embeddings model: google/embeddinggemma-300m (compatible with sentence-transformers? needs verification)
    # Usually sentence-transformers loads via HF name if supported.
    embedding_model_name = "google/embeddinggemma-300m"
    
    # Tokenizer model
    tokenizer_model_name = "google/gemma-2-9b-it"
    
    try:
        memory = SemanticTokenMemory(model_name=embedding_model_name)
    except Exception as e:
        print(f"Failed to load semantic model {embedding_model_name}: {e}")
        print("Falling back to standard TokenMemory? No, exiting.")
        return

    model = HDCTokenModel(model_name=tokenizer_model_name, ngram_size=3, memory=memory)
    
    print("Loading Thai Wikipedia dataset...")
    dataset = load_dataset("pythainlp/thai_wikipedia_clean_20230101", split="train", streaming=True)
    
    # Train Scale Up
    # User asked for scaling. 50k was "baby". Let's try 200k-500k.
    # Note: 500k tokens might take a few minutes.
    TARGET_TOKENS = 200000 
    
    model.train_stream(dataset_generator(dataset), limit_tokens=TARGET_TOKENS)
    
    # Generate
    prompts = [
        "ประเทศไทย", 
        "ประวัติศาสตร์", 
        "วิทยาศาสตร์", # Science
        "คอมพิวเตอร์", # Computer
    ]
    
    print("\n--- Semantic Generation Results ---")
    for p in prompts:
        try:
            output = model.generate(p, length=40)
            print(f"Prompt: {p}")
            print(f"Generated: {output}")
            print("-" * 20)
        except Exception as e:
            print(f"Error generating for {p}: {e}")

if __name__ == "__main__":
    main()
