from .hypervector import Hypervector
import numpy as np

class LSHDistributedMemory:
    """
    Distributed Associative Memory using Locality Sensitive Hashing (LSH).
    Splits the single superposition vector into 2^K buckets.
    """
    def __init__(self, k_bits=10):
        self.k_bits = k_bits
        self.num_buckets = 2 ** k_bits
        # Initialize buckets with empty (zero) vectors
        # Note: Depending on memory constraints, we can use a dict (sparse) if many buckets are empty.
        # But with 1024 buckets, dense list is fine. (1024 * 10000 ints is ~40MB -> negligible)
        self.buckets = [Hypervector(np.zeros(Hypervector.D, dtype=np.int32)) for _ in range(self.num_buckets)]
        
        # We need a fixed random projection for LSH? 
        # Actually, HD vectors are already high dimensional.
        # Simplest LSH for Angular Distance (Cosine) on Hypervectors:
        # Just take the sign of K random dimensions.
        # To be stable, we pick K fixed indices.
        np.random.seed(42)
        self.lsh_indices = np.random.choice(Hypervector.D, size=self.k_bits, replace=False)

    def hash(self, vector: Hypervector) -> int:
        """
        Computes LSH index for a vector.
        Takes values at `lsh_indices`.
        Positive (>0) -> 1, else 0.
        Converts binary sequence to integer.
        """
        # vector.data is int32. 
        # We handle 0 as 0 (or -1 effectively for hash, but let's stick to sign bit).
        # sign(v) > 0 -> 1.
        
        values = vector.data[self.lsh_indices]
        bits = (values > 0).astype(int)
        
        # Convert bits to int
        # e.g. [1, 0, 1] -> 4 + 0 + 1 = 5
        # Fast generic way:
        idx = 0
        for b in bits:
            idx = (idx << 1) | b
        return idx

    def bundle(self, context_vec: Hypervector, target_vec: Hypervector):
        """
        Associates Contex -> Target.
        Finds bucket for Context. Adds (Context * Target) to that bucket.
        """
        # Note: Standard HDC usually adds the PAIR to the superposition.
        # But if we want to query by Context later, we usually need Reversibility.
        # If we just add 'Target' to the bucket specific to 'Context', we don't need to Bind?
        # WAIT. That's a hash map.
        # The power of HDC is fuzziness.
        # If we hash Context -> Bucket_i. And we store Target in Bucket_i.
        # Then during query, we go to Bucket_i and retrieve Target.
        # BUT, many contexts map to Bucket_i.
        # So Bucket_i = T1 + T2 + T3...
        # If we query with C1, we get Sum(T).
        # This is bad unless we bind.
        # Standard Associative Memory: Memory = Sum(Context * Target).
        # Distributed: Memory_i = Sum(Context_j * Target_j) for all j where hash(Context_j) == i.
        
        # So YES, we MUST Bind.
        idx = self.hash(context_vec)
        pair = context_vec.bind(target_vec)
        self.buckets[idx] = self.buckets[idx].bundle(pair)

    def query(self, context_vec: Hypervector) -> Hypervector:
        """
        Queries memory with Context.
        Returns noisy Target vector.
        """
        idx = self.hash(context_vec)
        memory_slice = self.buckets[idx]
        
        # Unbind: (Context * Target) * Context = Target
        result = memory_slice.bind(context_vec)
        return result
