from hdc.hypervector import Hypervector
from hdc.token_memory import TokenMemory
# Optional import to avoid circular dependency if we dynamically load, 
# but for now we will inject the memory instance or check type.
import numpy as np
from transformers import AutoTokenizer

class HDCTokenModel:
    def __init__(self, model_name="google/gemma-3-27b-it", ngram_size=3, memory=None, distributed_memory=None):
        self.ngram_size = ngram_size
        if memory:
            self.token_memory = memory
        else:
            self.token_memory = TokenMemory()
            
        self.distributed_memory = distributed_memory
        
        # Use single vector if no distributed memory provided
        if self.distributed_memory is None:
            self.memory_vector = Hypervector(np.zeros(Hypervector.D, dtype=np.int32)) 
        
        self.trained = False
        
        print(f"Loading tokenizer: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        print("Tokenizer loaded.")

    def encode_context(self, token_ids: list[int]) -> Hypervector:
        """
        Encodes a sequence of token IDs into a single context hypervector.
        """
        encoded = None
        
        # We need text for semantic memory if it's the first time, 
        # but encode_context is typically called during inference where tokens might be known.
        # If we are using SemanticMemory, we ideally want to pass text.
        # However, getting text for every ID is slow if we do decode.
        # OPTIMIZATION: In training, we have the text chunk. In inference, we have ids.
        # For now, let's assume get_vector handles missing text (fallback) or we do a lookup.
        
        # In this simplistic implementation, we just pass ID. 
        # SemanticMemory.get_vector will fallback to random if text not provided AND ID not in memory.
        # But usually we populated memory during training where we had text.
        
        vectors = [self.token_memory.get_vector(tid) for tid in token_ids]
        
        for i, vec in enumerate(vectors):
            shifts = len(vectors) - 1 - i
            permuted = vec.permute(shifts)
            
            if encoded is None:
                encoded = permuted
            else:
                encoded = encoded.bind(permuted)
                
        return encoded

    def train_stream(self, text_iterator, limit_tokens=10000):
        """
        Trains on a stream of text.
        text_iterator: Iterable yielding strings.
        """
        print(f"Training on stream (limit: {limit_tokens} tokens)...")
        token_count = 0
        context_len = self.ngram_size - 1
        
        buffer_ids = []
        buffer_text = [] # Keep track of text for tokens
        
        for text_chunk in text_iterator:
            if token_count >= limit_tokens:
                break
                
            # We need to know which text corresponds to which ID to feed Semantic Memory.
            # Tokenizer.encode returns IDs. We can verify using tokenize() to get tokens.
            # But direct mapping is tricky with BPE/SentencePiece.
            # Workaround: For every new ID encountered, we decode it to get its text representation.
            # This is slow but accurate for vocabulary building.
            
            new_ids = self.tokenizer.encode(text_chunk, add_special_tokens=False)
            
            for tid in new_ids:
                # Pre-populate memory if needed (this ensures we have the vector ready with semantic content)
                # We interpret the single token ID back to string
                if hasattr(self.token_memory, 'embedding_model') and tid not in self.token_memory.memory:
                    token_str = self.tokenizer.decode([tid])
                    self.token_memory.get_vector(tid, token_text=token_str)
            
            buffer_ids.extend(new_ids)
            
            # Process buffer
            while len(buffer_ids) >= self.ngram_size:
                # Extract N-gram
                current_ngram_ids = buffer_ids[:self.ngram_size]
                
                context_ids = current_ngram_ids[:-1]
                target_id = current_ngram_ids[-1]
                
                # Encode Context
                ctx_vec = self.encode_context(context_ids)
                
                # Get Target Vector (already populated)
                target_vec = self.token_memory.get_vector(target_id)
                
                # Bind & Bundle
                if self.distributed_memory:
                    # Distributed Memory handles binding and storage
                    # We pass (Context, Target)
                    self.distributed_memory.bundle(ctx_vec, target_vec)
                else:
                    # Standard Single Vector
                    pair_vec = ctx_vec.bind(target_vec)
                    self.memory_vector = self.memory_vector.bundle(pair_vec)
                
                # Slide window
                buffer_ids.pop(0)
                token_count += 1
                
                if token_count % 5000 == 0:
                    print(f"Processed {token_count} tokens... (Vocab Size: {len(self.token_memory)})")
                    
                if token_count >= limit_tokens:
                    break
        
        self.trained = True
        print(f"Training complete. Unique tokens in memory: {len(self.token_memory)}")

    def generate(self, prompt: str, length: int = 20) -> str:
        if not self.trained:
            raise RuntimeError("Model not trained yet.")
            
        input_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        generated_ids = list(input_ids)
        
        context_len = self.ngram_size - 1
        
        print(f"Generating from prompt: '{prompt}'")
        
        for _ in range(length):
            # Get last tokens for context
            if len(generated_ids) < context_len:
                break
                
            ctx_ids = generated_ids[-context_len:]
            
            # Encode
            ctx_vec = self.encode_context(ctx_ids)
            
            # Query
            if self.distributed_memory:
                query_result = self.distributed_memory.query(ctx_vec)
            else:
                query_result = self.memory_vector.bind(ctx_vec)
            
            # Retrieve closest token
            # Note: Ideally we only search tokens we've seen (in self.token_memory)
            next_id, sim = self.token_memory.cleanup(query_result)
            
            if next_id == -1: # Should not happen if memory populated
                break
                
            generated_ids.append(next_id)
            
        # Decode
        return self.tokenizer.decode(generated_ids)
