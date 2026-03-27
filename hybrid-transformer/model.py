import torch
import torch.nn as nn
from performer_pytorch import Performer
from memory_bridge import HDCMemoryBridge

class HybridPerformerHDC(nn.Module):
    """
    Hybrid Neuro-Symbolic Model.
    Uses Performer for efficient sequence modeling (Syntax/Logic).
    Uses HDC Memory for external knowledge retrieval.
    """
    def __init__(self, 
                 num_tokens, 
                 dim=256, 
                 depth=4, 
                 heads=4, 
                 max_seq_len=2048,
                 hdc_dim=10000,
                 memory_backend=None):
        super().__init__()
        
        self.dim = dim
        
        # 1. Token Embeddings
        self.token_emb = nn.Embedding(num_tokens, dim)
        self.pos_emb = nn.Embedding(max_seq_len, dim)
        
        # 2. Performer (The "Brain")
        # Efficient Linear Attention
        self.performer = Performer(
            dim=dim,
            depth=depth,
            heads=heads,
            dim_head=64,
            causal=True
        )
        
        # 3. HDC Memory Bridge (The "Librarian")
        self.memory_bridge = HDCMemoryBridge(
            hidden_dim=dim,
            hdc_dim=hdc_dim,
            memory_backend=memory_backend
        )
        
        # 4. Fusion Gate
        # Learn how much to trust the memory vs the brain
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid()
        )
        
        # 5. Output Head
        self.to_logits = nn.Linear(dim, num_tokens)
        
    def forward(self, x, return_loss=False):
        # x: (Batch, Seq) integers
        b, n = x.shape
        
        # Embeddings
        positions = torch.arange(n, device=x.device)
        tokens = self.token_emb(x)
        pos = self.pos_emb(positions)
        x_emb = tokens + pos
        
        # Performer Processing
        # (Batch, Seq, Dim)
        hidden = self.performer(x_emb)
        
        # Memory Retrieval
        # (Batch, Seq, Dim)
        memory_content = self.memory_bridge(hidden)
        
        # Fusion
        # Logic: Combined = Gate * Memory + (1-Gate) * Hidden?
        # Or just Additive? Let's try Gated Addition.
        # Simply: Output = Hidden + Gate(Hidden, Memory) * Memory
        
        # Concatenate for gate decision
        combined_features = torch.cat([hidden, memory_content], dim=-1)
        g = self.gate(combined_features)
        
        # Final State
        # If gate is 1, we fully trust memory. If 0, we ignore it.
        # But we shouldn't lose the 'hidden' context.
        # So: Final = Hidden + g * Memory
        final_state = hidden + (g * memory_content)
        
        # Logits
        logits = self.to_logits(final_state)
        
        if return_loss:
            # Shift labels for causal prediction
            # Logits: [0, ... N-1] predicting [1, ... N]
            logits_view = logits[:, :-1, :]
            labels_view = x[:, 1:]
            
            # Cross Entropy
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits_view.reshape(-1, logits_view.size(-1)), labels_view.reshape(-1))
            return loss
            
        return logits
