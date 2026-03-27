import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class CustomSelfAttention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=64, linear_cls=nn.Linear):
        super().__init__()
        self.heads = heads
        self.scale = dim_head ** -0.5
        inner_dim = heads * dim_head
        
        # Use injected linear class
        self.to_q = linear_cls(dim, inner_dim)
        self.to_k = linear_cls(dim, inner_dim)
        self.to_v = linear_cls(dim, inner_dim)
        
        self.to_out = linear_cls(inner_dim, dim)
        
    def forward(self, x):
        # x: (b, n, dim)
        b, n, _, h = *x.shape, self.heads
        
        # Projections
        q = self.to_q(x) # (b, n, inner_dim)
        k = self.to_k(x)
        v = self.to_v(x)
        
        # Split heads: (b, n, h * d_head) -> (b, n, h, d_head) -> (b, h, n, d_head)
        q = q.view(b, n, h, -1).transpose(1, 2)
        k = k.view(b, n, h, -1).transpose(1, 2)
        v = v.view(b, n, h, -1).transpose(1, 2)
        
        # Attention: (b, h, n, d) @ (b, h, d, n) -> (b, h, n, n)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        
        # Causal Mask
        mask = torch.ones(n, n, device=x.device).triu(1).bool()
        dots.masked_fill_(mask, -torch.finfo(dots.dtype).max)
        
        attn = F.softmax(dots, dim=-1)
        
        # Weighted Sum: (b, h, n, n) @ (b, h, n, d) -> (b, h, n, d)
        out = torch.matmul(attn, v)
        
        # Merge heads: (b, h, n, d) -> (b, n, h, d) -> (b, n, h*d)
        out = out.transpose(1, 2).reshape(b, n, -1)
        
        return self.to_out(out)

class CustomFeedForward(nn.Module):
    def __init__(self, dim, mult=4, linear_cls=nn.Linear):
        super().__init__()
        self.net = nn.Sequential(
            linear_cls(dim, dim * mult),
            nn.GELU(),
            linear_cls(dim * mult, dim)
        )
        
    def forward(self, x):
        return self.net(x)

class CustomTransformerBlock(nn.Module):
    def __init__(self, dim, heads, dim_head, linear_cls=nn.Linear):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = CustomSelfAttention(dim, heads=heads, dim_head=dim_head, linear_cls=linear_cls)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = CustomFeedForward(dim, linear_cls=linear_cls)
        
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x

class CustomTransformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head=64, linear_cls=nn.Linear):
        super().__init__()
        self.layers = nn.ModuleList([
            CustomTransformerBlock(dim, heads, dim_head, linear_cls) for _ in range(depth)
        ])
        
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
