import torch
import torch.nn as nn
from performer_pytorch import Performer
from sentence_transformers import SentenceTransformer
import numpy as np
import sys
import os

# Path hacks
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hdc.hypervector import Hypervector
from hdc.distributed_memory import LSHDistributedMemory

# Re-define LearnedProjection locally or import? 
# To stay clean, let's just define the class here or import logic.
# Importing from trainable-projection might ideally be a module, but let's copy class for self-containment/ease.
# Actually, let's use the one we made.
# We need to import LearnedProjection from trainable-projection/model.py
# But "model.py" conflicts with current file name "model.py" if we are not careful.
# Since we appended the path, "import model" might grab the local one OR the remote one.
# Cleaner way:
import importlib.util
spec = importlib.util.spec_from_file_location("LearnedProjectionModule", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "trainable-projection/model.py"))
learned_proj_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(learned_proj_module)
LearnedProjection = learned_proj_module.LearnedProjection

# Import CustomTransformer from local file
from custom_transformer import CustomTransformer

class HDC_LLM(nn.Module):
    """
    The Unified Model.
    Brain: Performer
    Eyes: SentenceTransformer + LearnedProjection
    Memory: LSHDistributedMemory
    """
    def __init__(self, num_tokens, dim=256, depth=4, heads=4, hdc_dim=10000, linear_cls=nn.Linear):
        super().__init__()
        
        # 1. Neural Brain (Syntax/Logic)
        self.token_emb = nn.Embedding(num_tokens, dim)
        self.pos_emb = nn.Embedding(2048, dim)
        # Using CustomTransformer for full acceleration support
        self.performer = CustomTransformer(
            dim=dim,
            depth=depth,
            heads=heads,
            dim_head=64,
            linear_cls=linear_cls
        )
        self.to_logits = nn.Linear(dim, num_tokens)
        
        # 2. HDC Interface (Semantics)
        # 256 -> 10000 (BIG Matrix - Good for Accelerator)
        self.brain_to_hdc = linear_cls(dim, hdc_dim)
        
        # 3. External Memory
        self.memory = LSHDistributedMemory(k_bits=10) # 1024 buckets for demo
        
        # 4. Fusion
        # Project back from HDC to Brain
        self.hdc_to_brain = linear_cls(hdc_dim, dim)
        self.gate = nn.Sequential(nn.Linear(dim*2, dim), nn.Sigmoid()) # Gate is small, keep standard
        
    def forward(self, x, input_text_chunks=None):
        """
        x: (Batch, Seq) integers
        input_text_chunks: Optional list of strings corresponding to batch (for memory updates)
        """
        b, n = x.shape
        
        # Embed
        tokens = self.token_emb(x)
        pos = self.pos_emb(torch.arange(n, device=x.device))
        x_emb = tokens + pos
        
        # Brain Process
        # (Batch, Seq, Dim)
        hidden = self.performer(x_emb)
        
        # Structure Query
        # Project hidden state to HDC query
        # (Batch, Seq, HDC)
        hdc_query_raw = self.brain_to_hdc(hidden)
        # Binarize for query
        hdc_query = torch.sign(hdc_query_raw).detach().cpu().numpy().astype(np.int32)
        
        # Retrieve from Memory
        # In a real model, this is efficient C++ index. Here, loop.
        retrieved_vs = np.zeros_like(hdc_query)
        for i in range(b):
            for t in range(n):
                q = Hypervector(hdc_query[i, t])
                r = self.memory.query(q)
                retrieved_vs[i, t] = r.data
                
        retrieved_tensor = torch.tensor(retrieved_vs, dtype=torch.float32, device=x.device)
        
        # Fuse
        memory_signal = self.hdc_to_brain(retrieved_tensor)
        
        # Gated Residual
        combined = torch.cat([hidden, memory_signal], dim=-1)
        g = self.gate(combined)
        final = hidden + g * memory_signal
        
        return self.to_logits(final)

    def memorize(self, context_vec, target_vec):
        """
        Explicit memory update.
        User input -> Context.
        System response -> Target.
        """
        # In this simplistic model, we manually bundle vectors.
        # context_vec and target_vec should be Hypervector objects.
        self.memory.bundle(context_vec, target_vec)
