import torch
import torch.nn as nn
import torch.nn.functional as F

class LearnedProjection(nn.Module):
    """
    Learns a projection matrix from Embedding Space (768) to HDC Space (10000).
    Ideally, semantic neighbors in 768 space should become structural neighbors in 10000 space.
    """
    def __init__(self, input_dim=768, hdc_dim=10000):
        super().__init__()
        # The projection matrix W
        self.projection = nn.Linear(input_dim, hdc_dim, bias=False)
        
        # Initialize with random gaussian (Standard HDC start)
        nn.init.normal_(self.projection.weight, mean=0, std=1.0)
        
    def forward(self, x, binary=False):
        """
        x: (Batch, InputDim)
        """
        # Linear project
        out = self.projection(x)
        
        # Activation
        # For training, use Tanh to approximate sign while keeping gradients.
        if not binary:
            return torch.tanh(out)
        else:
            # For inference, use hard sign
            return torch.sign(out)

