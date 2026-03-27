from hdc.hypervector import Hypervector
from hdc.memory import ItemMemory
import numpy as np

class HDCLanguageModel:
    def __init__(self, ngram_size=3):
        self.ngram_size = ngram_size  # Total N (e.g., 3 means 2 context + 1 target)
        self.item_memory = ItemMemory()
        self.memory_vector = Hypervector(np.zeros(Hypervector.D, dtype=np.int8)) # Initialize as 0s for accumulation
        self.trained = False

    def encode_sequence(self, sequence: str) -> Hypervector:
        """
        Encodes a sequence of characters into a single hypervector.
        E.g., "AB" -> Perm(A) * B
        """
        # Ensure items exist in memory
        vectors = [self.item_memory.get_vector(char) for char in sequence]
        
        # Apply permutations and bind
        # Example: Size 3 sequence "ABC" -> Perm^2(A) * Perm^1(B) * Perm^0(C)
        encoded = None
        
        for i, vec in enumerate(vectors):
            shifts = len(vectors) - 1 - i
            permuted = vec.permute(shifts)
            
            if encoded is None:
                encoded = permuted
            else:
                encoded = encoded.bind(permuted)
                
        return encoded

    def train(self, text: str):
        print(f"Training on text length: {len(text)}")
        
        # We need at least ngram_size chars
        if len(text) < self.ngram_size:
            return

        # N-gram window
        # Context is N-1 chars. Target is Nth char.
        context_len = self.ngram_size - 1
        
        for i in range(len(text) - context_len):
            context_str = text[i : i + context_len]
            target_char = text[i + context_len]
            
            # Encode Context
            ctx_vec = self.encode_sequence(context_str)
            
            # Get Target Vector
            target_vec = self.item_memory.get_vector(target_char)
            
            # Bind Context * Target (Key-Value pair)
            pair_vec = ctx_vec.bind(target_vec)
            
            # Bundle into Memory (Addition)
            # Since memory_vector initialized with 0s, this is just addition.
            self.memory_vector = self.memory_vector.bundle(pair_vec)
            
        self.trained = True
        print("Training complete.")

    def generate(self, seed: str, length: int = 50) -> str:
        if not self.trained:
            raise RuntimeError("Model not trained yet.")
            
        current_ctx = seed
        generated = seed
        
        context_len = self.ngram_size - 1
        
        for _ in range(length):
            # Take last context_len chars
            if len(current_ctx) < context_len:
                # Pad? Or just error? Let's assume seed is sufficient or pad with space
                # For simplicity, if seed is short, we can't properly permute.
                # Let's just carry on or break.
                break
                
            ctx_touse = current_ctx[-context_len:]
            
            # Encode Context
            ctx_vec = self.encode_sequence(ctx_touse)
            
            # Query Memory: M * ctx_vec => Target + Noise
            # Because (Ctx * Target) * Ctx = Target
            query_result = self.memory_vector.bind(ctx_vec)
            
            # Cleanup
            next_char, conf = self.item_memory.cleanup(query_result)
            
            generated += next_char
            current_ctx += next_char
            
        return generated
