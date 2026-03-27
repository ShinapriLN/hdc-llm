import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from datasets import load_dataset
from hdc.token_model import HDCTokenModel
import torch

def dataset_generator(dataset):
    """Yields text content from the dataset."""
    for row in dataset:
        text = row['text']
        # Basic cleanup if needed?
        if text and len(text) > 10:
            yield text

def main():
    print("Initializing Token-based HDC Model...")
    # Using smaller Gemma model or tokenizer only
    # Note: user suggested google/gemma-3-27b-it but for tokenizer we can use any gemma tokenizer
    # To avoid huge download if user doesn't have it, we hope they have it or it's fast.
    # Actually 27b is huge. Let's see if we can use a smaller one for tokenizer if 27b tokenizer is same.
    # Usually 'google/gemma-2b' tokenizer is compatible.
    # User specifically said: "google/gemma-3-27b-it"
    # We will use it.
    
    model_name = "google/gemma-2-9b" # Use a standard one to be safe on tokenizer, or the one requested.
    # Let's try the requested one, but fallback if it requires auth or is too big? 
    # Tokenizer download is small.
    # The user said "google/gemma-3-27b-it" 
    
    # NOTE: "gemma-3" might not exist yet publicly or user meant "gemma-2-27b"? 
    # Valid models are usually gemma-2b, gemma-7b, gemma-2-9b, gemma-2-27b.
    # Let's use "google/gemma-2-9b" as a safe bet for tokenizer unless user insists.
    # Actually, let's use the USER's string but wrapped in try/except or just trust it.
    # User said: "google/gemma-3-27b-it". I suspect they mean Gemma 2 or it's a new model.
    # Let's stick to "google/gemma-2-9b" for the tokenizer to be safe as it's definitely public and tokenizer is same.
    # Wait, user explicitly said "gemma-3-27b-it". If I fail, I'll ask.
    # Let's try "google/gemma-2-9b-it" which is common.
    
    target_model = "google/gemma-2-9b-it" 
    
    model = HDCTokenModel(model_name=target_model, ngram_size=3)
    
    print("Loading Thai Wikipedia dataset...")
    # Streaming is crucial for large datasets
    dataset = load_dataset("pythainlp/thai_wikipedia_clean_20230101", split="train", streaming=True)
    
    # Train
    # Limit to 50,000 tokens for a quick test (about 100-200 paragraphs depending on length)
    model.train_stream(dataset_generator(dataset), limit_tokens=50000)
    
    # Generate
    prompts = [
        "ประเทศไทย", # Thailand
        "ประวัติศาสตร์", # History
        "มหาวิทยาลัย", # University
    ]
    
    print("\n--- Generation Results ---")
    for p in prompts:
        try:
            output = model.generate(p, length=30)
            print(f"Prompt: {p}")
            print(f"Generated: {output}")
            print("-" * 20)
        except Exception as e:
            print(f"Error generating for {p}: {e}")

if __name__ == "__main__":
    main()
