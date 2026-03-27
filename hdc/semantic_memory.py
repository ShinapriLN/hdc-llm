from typing import Dict, Optional, Tuple
from .hypervector import Hypervector
from .token_memory import TokenMemory
import numpy as np
from sentence_transformers import SentenceTransformer
import torch

class SemanticTokenMemory(TokenMemory):
    """
    Associative Memory where Token IDs are mapped to Hypervectors initialized 
    from semantic embeddings.
    """
    def __init__(self, model_name="google/embeddinggemma-300m"):
        super().__init__()
        
        print(f"Loading Semantic Model for Projection: {model_name}...")
        # device="cpu" or "cuda" depending on availability, let's auto detect or safe cpu for now if small
        # user env has cuda potentially
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.embedding_model = SentenceTransformer(model_name, device=device)
        
        # Projection Matrix: 768 -> 10000
        # We want to map dense float embedding to binary hypervector.
        # Random Projection: H = sign(E * P)
        # where E is (1, 768) and P is (768, 10000)
        embedding_dim = 768 # Standard for generic models, but allow check later if needed
        # We can dynamically set this on first call if we want to be safe, but 768 is standard for BERT/Gemma-small usually?
        # Gemma dimensions might vary, let's check output shape dynamically on first run or assume 768 if standard.
        # For 'google/embeddinggemma-300m', usually it's larger? 
        # User example said shape is (768,). So we are good.
        
        self.dim_in = 768
        self.dim_out = Hypervector.D # 10000
        
        # Initialize Projection Matrix
        # Random Gaussian matrix is standard for LSH / Projection.
        np.random.seed(42) # Reproducibility
        self.projection_matrix = np.random.randn(self.dim_in, self.dim_out).astype(np.float32)
        
        print("Semantic Memory Initialized.")

    def get_vector(self, token_id: int, token_text: str = "") -> Hypervector:
        """
        Overrides generic get_vector. 
        Requires token_text to generate embedding on first miss.
        """
        if token_id not in self.memory:
            if not token_text:
                # If we don't have text, we can't create semantic vector.
                # Fallback to random? Or raising error? 
                # For this implementation model, we always pass text.
                # Fallback:
                return super().get_vector(token_id)
            
            # Generate Embedding
            # encode returns numpy array by default
            embedding = self.embedding_model.encode(token_text)
            
            # Projection: (768,) @ (768, 10000) -> (10000,)
            projected = np.dot(embedding, self.projection_matrix)
            
            # Binarize/Sign
            # sign returns -1, 0, +1. We map 0 to 1.
            signs = np.sign(projected)
            signs[signs == 0] = 1
            
            self.memory[token_id] = Hypervector(signs.astype(np.int32))
            
        return self.memory[token_id]
