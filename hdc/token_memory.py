from typing import Dict, Optional, Tuple
from .hypervector import Hypervector
import numpy as np

class TokenMemory:
    """
    Associative Memory to store vectors for Token IDs (integers).
    """
    def __init__(self):
        # Map token_id (int) -> Hypervector
        self.memory: Dict[int, Hypervector] = {}

    def get_vector(self, token_id: int) -> Hypervector:
        if token_id not in self.memory:
            self.memory[token_id] = Hypervector()
        return self.memory[token_id]

    def cleanup(self, noisy_vector: Hypervector, candidate_ids: Optional[list] = None) -> Tuple[int, float]:
        """
        Finds the closest token in memory.
        """
        best_id = -1
        best_sim = -1.0
        
        # Optimization: If we have a limited set of candidates (e.g. from tokenizer vocab), iterate those.
        # Otherwise iterate all known memory.
        search_space = self.memory.keys()
        
        for tid in search_space:
            vec = self.memory[tid]
            sim = noisy_vector.similarity(vec)
            if sim > best_sim:
                best_sim = sim
                best_id = tid
                
        return best_id, best_sim

    def __len__(self):
        return len(self.memory)
