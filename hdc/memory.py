from typing import Dict, Optional, Tuple
from .hypervector import Hypervector
import numpy as np

class ItemMemory:
    """
    Associative Memory to store atomic concepts (e.g., characters).
    """
    def __init__(self):
        self.memory: Dict[str, Hypervector] = {}

    def add_item(self, key: str):
        """Creates a random hypervector for a key if it doesn't exist."""
        if key not in self.memory:
            self.memory[key] = Hypervector()

    def get_vector(self, key: str) -> Hypervector:
        if key not in self.memory:
            self.add_item(key)
        return self.memory[key]

    def cleanup(self, noisy_vector: Hypervector) -> Tuple[str, float]:
        """
        Finds the closest item in memory to the noisy_vector (search/retrieve).
        Returns (key, similarity).
        """
        best_key = None
        best_sim = -1.0
        
        for key, vec in self.memory.items():
            sim = noisy_vector.similarity(vec)
            if sim > best_sim:
                best_sim = sim
                best_key = key
                
        return best_key, best_sim

    def cleanup_k(self, noisy_vector: Hypervector, k: int=3):
         """Returns top k matches"""
         results = []
         for key, vec in self.memory.items():
             sim = noisy_vector.similarity(vec)
             results.append((key, sim))
         
         results.sort(key=lambda x: x[1], reverse=True)
         return results[:k]
