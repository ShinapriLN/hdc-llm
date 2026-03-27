import torch
import torch.nn as nn
import numpy as np
import sys
import os

# Ensure we can import from parent directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hdc.hypervector import Hypervector
from hdc.distributed_memory import LSHDistributedMemory

class HDCMemoryBridge(nn.Module):
    """
    Bridges the Neural World (Float Tensors) and the Symbolic World (HDC Hypervectors).
    """
    def __init__(self, hidden_dim, hdc_dim=10000, memory_backend=None):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.hdc_dim = hdc_dim
        self.memory = memory_backend  # LSHDistributedMemory instance
        
        # Projection: Neural -> HDC
        # We project to a large dimension, then sign() to get bipolar
        self.query_proj = nn.Linear(hidden_dim, hdc_dim)
        
        # Projection: HDC -> Neural
        # We project the retrieved bipolar vector back to neural space
        self.value_proj = nn.Linear(hdc_dim, hidden_dim)
        
    def forward(self, hidden_states):
        """
        Args:
            hidden_states: (Batch, Seq, HiddenDim)
        Returns:
            memory_context: (Batch, Seq, HiddenDim) - content retrieved from HDC
        """
        # 1. Project to HDC space
        # (Batch, Seq, HdcDim)
        hdc_projection = self.query_proj(hidden_states)
        
        # 2. Binarize (Soft approximation for gradient? Or Hard for querying?)
        # Since the external memory is non-differentiable anyway, we use Hard Sign.
        # We can use straight-through estimator if we wanted to train the memory,
        # but here the memory is fixed/static.
        # But we DO want to train query_proj to fetch useful things.
        # So we use a surrogate gradient for sign?
        # Let's keep it simple: We treat the retrieval as a black box function.
        # We just project, detach, query, re-inject.
        
        # Detach from graph for the discrete lookup part
        hdc_query_tensors = torch.sign(hdc_projection).detach().cpu().numpy().astype(np.int32)
        
        batch_size, seq_len, _ = hdc_query_tensors.shape
        retrieved_vectors = np.zeros_like(hdc_query_tensors)
        
        # 3. Query External Memory (Slow Loop)
        # TODO: Optimize this with vectorized LSH if possible. For now, simple loop.
        if self.memory:
            for b in range(batch_size):
                for s in range(seq_len):
                    # Create context hypervector
                    # Note: hdc_query_tensors values are -1 or 1 (or 0)
                    query_vec = Hypervector(hdc_query_tensors[b, s])
                    
                    # Retrieve
                    # result = Memory * Query (Unbind)
                    result_vec = self.memory.query(query_vec)
                    
                    # Allow thresholding or cleanup here? 
                    # For now, just take the raw noisy vector.
                    retrieved_vectors[b, s] = result_vec.data

        # 4. Convert back to Tensor
        retrieved_tensor = torch.tensor(retrieved_vectors, dtype=torch.float32, device=hidden_states.device)
        
        # 5. Project back to Neural Space
        # This part IS differentiable. The network learns how to USE the retrieved info.
        memory_output = self.value_proj(retrieved_tensor)
        
        return memory_output
