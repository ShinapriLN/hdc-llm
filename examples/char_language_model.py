import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from hdc.char_model import HDCLanguageModel

def main():
    print("Initializing HDC Language Model...")
    model = HDCLanguageModel(ngram_size=3)
    
    # Training Data
    # A simple repetitive pattern to prove it works.
    training_text = "ABC ABC ABC ABC ABC ABC ABC ABC"
    
    # Or something more complex if we want, but HDC needs LOTS of data or clear patterns.
    # Let's try a sentence.
    text_2 = "the quick brown fox jumps over the lazy dog " * 20
    
    print(f"Training on: '{text_2[:50]}...'")
    model.train(text_2)
    
    # Generation
    seed = "the quick "
    print(f"\nPrompt: '{seed}'")
    
    try:
        output = model.generate(seed, length=50)
        print(f"Generated: {output}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
