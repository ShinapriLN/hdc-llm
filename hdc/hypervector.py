import numpy as np

class Hypervector:
    D = 10000  # Dimensionality

    def __init__(self, data=None):
        """
        Initialize a Hypervector.
        If data is None, generates a random bipolar vector (-1, 1).
        Uses int32 to allow for bundling (addition) without immediate overflow.
        """
        if data is None:
            self.data = np.random.choice([-1, 1], size=self.D).astype(np.int32)
        else:
            self.data = np.array(data, dtype=np.int32)
            if self.data.shape[0] != self.D:
                 raise ValueError(f"Vector dimension mismatch: expected {self.D}, got {self.data.shape[0]}")

    def bind(self, other: 'Hypervector') -> 'Hypervector':
        """
        Binding operation (XOR equivalent for bipolar: element-wise multiplication).
        H = A * B
        """
        return Hypervector(self.data * other.data)

    def bundle(self, other: 'Hypervector') -> 'Hypervector':
        """
        Bundling operation (Superposition).
        S = A + B (Element-wise addition).
        """
        return Hypervector(self.data + other.data)

    def permute(self, shifts: int = 1) -> 'Hypervector':
        """
        Permutation (Cyclic Shift).
        """
        return Hypervector(np.roll(self.data, shifts))

    def threshold(self) -> 'Hypervector':
        """
        Normalizes vector back to bipolar {-1, 1} via sign function.
        0 becomes 1.
        """
        signs = np.sign(self.data)
        signs[signs == 0] = 1
        return Hypervector(signs.astype(np.int32))
    
    def similarity(self, other: 'Hypervector') -> float:
        """
        Cosine Similarity.
        """
        # Ensure float calculation
        dot = np.dot(self.data, other.data)
        norm_a = np.linalg.norm(self.data)
        norm_b = np.linalg.norm(other.data)
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
            
        return float(dot / (norm_a * norm_b))

    def __repr__(self):
        return f"Hypervector(dim={self.D}, head={self.data[:5]}...)"
