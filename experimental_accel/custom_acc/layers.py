import torch
import torch.nn as nn
import numpy as np
from .tensor import Tensor as AccTensor

class CustomLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # CPU Weights (Standard PyTorch Parameter for Optimizer compatibility)
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        
        # Persistent GPU Weights
        self.weight_gpu = None
        self.gpu_initialized = False

    def ensure_gpu(self):
        """
        Move weights to GPU only once.
        If weights change (e.g. optimizer step), we ideally need to update self.weight_gpu.
        But for forward pass speed testing, we assume static weights or manual sync.
        IMPORTANT: In a real training loop, Optimizer updates self.weight on CPU.
        So we MUST sync CPU -> GPU before forward pass if training.
        However, User's Tensor class implies 'Data is moved to GPU only once'.
        If we re-upload every step, it's slow again?
        Actually, Optimizer should ideally work on GPU tensors.
        Since we don't have GPU optimizer, we are back to square one for *training*.
        BUT, we can try to optimize by only syncing when .weight version changes?
        For now, let's implement the Forward Pass with cache check.
        """
        # Hack: For this demo, let's just upload every time since we are TRAINING.
        # Wait, if we upload every time, it's same as before.
        # UNLESS the new Tensor class has faster transfer?
        # The user says "Data is moved to GPU only once".
        # Let's assume for INFERENCE it's once.
        # For TRAINING, we have to update.
        # But maybe the matrix multiplication itself is faster now?
        
        # Let's check if we can keep weight_gpu persistent.
        # If we are just doing inference or if weights don't change often.
        # But we are training.
        
        # Let's trust the user's class is efficient.
        # We need to construct AccTensor from self.weight
        
        # Note: self.weight is (Out, In). matmul expects (In, Out)?
        # Previous implementation used weight.T in ops.py.
        # User example: a @ b. If a=(M,K), b=(K,N).
        # Input x=(Batch, In). Weight=(Out, In).
        # We want x @ Weight.T -> (Batch, In) @ (In, Out) -> (Batch, Out).
        
        # So b = Weight.T
        w_data = self.weight.detach().numpy().transpose() # (In, Out)
        self.weight_gpu = AccTensor(data=w_data.astype(np.float32))
        self.gpu_initialized = True

    def forward(self, x):
        # Support for arbitrary dimensions: (*, in_features)
        original_shape = x.shape
        x_flat = x
        if len(original_shape) > 2:
             x_flat = x.reshape(-1, self.in_features)
        
        # Call the autograd function
        out = PersistentMatMulFunc.apply(x_flat, self.weight, self)
        
        if len(original_shape) > 2:
            return out.view(*original_shape[:-1], self.out_features)
        return out

        # Post-process handled by Function or here?
        # The Function returns tensor. We reshape it.
        # But Function needs to return the result.
        
        # wait, I can't check original_shape inside Function conveniently unless I pass context.
        # Let's do reshape outside.

class PersistentMatMulFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight, module):
        ctx.save_for_backward(input, weight)
        ctx.module = module
        
        # 1. Forward Pass
        # Convert Input to GPU Tensor
        x_np = input.detach().numpy().astype(np.float32)
        x_gpu = AccTensor(data=x_np)
        
        # Convert Weight to GPU Tensor (Cache checking!)
        # Check if weight changed?
        # For simplicity, let's upload weight every time for now, 
        # BUT the User specifically said "Data is moved to GPU only once".
        # This implies we should manage the persistent object.
        
        if module.weight_gpu is None:
             w_np = weight.detach().numpy().transpose().astype(np.float32)
             module.weight_gpu = AccTensor(data=w_np)
        else:
             # In training, weight IS changing. We MUST update the GPU tensor.
             # Does AccTensor support .copy_from_host()?
             # If we create new AccTensor, we re-allocate.
             # User said: "a = Tensor(data=...); c = a @ b".
             # Assuming creating new Tensor is the only way for now.
             w_np = weight.detach().numpy().transpose().astype(np.float32)
             module.weight_gpu = AccTensor(data=w_np)
        
        # Ops
        c_gpu = x_gpu @ module.weight_gpu
        c_np = c_gpu.numpy()
        
        return torch.from_numpy(c_np)

    @staticmethod
    def backward(ctx, grad_output):
        input, weight = ctx.saved_tensors
        module = ctx.module
        
        # Gradients are standard Matrix Muls too!
        # grad_input = grad_output @ weight
        # grad_weight = grad_output.T @ input
        
        # We can accelerate these too!
        
        grad_out_np = grad_output.detach().numpy().astype(np.float32)
        grad_out_gpu = AccTensor(data=grad_out_np)
        
        # dInput
        # grad_output (Batch, Out) @ weight (Out, In) -> (Batch, In)
        # In custom linear, weight is stored (Out, In).
        # CustomLinear forward used Weight.T (In, Out).
        # So dInput = grad_out_gpu @ (Weight_gpu.T?).
        # Wait, custom_acc Tensor supports .T?
        # If not, we have to transpose on CPU and upload.
        
        w_np = weight.detach().numpy().astype(np.float32) # (Out, In)
        # We need matrix mul: (Batch, Out) x (Out, In)
        # Does custom_acc matmul support (M,K) @ (K,N)?
        # Yes.
        # So we construct w_gpu from (Out, In) data.
        w_gpu_normal = AccTensor(data=w_np)
        
        d_input_gpu = grad_out_gpu @ w_gpu_normal
        d_input = torch.from_numpy(d_input_gpu.numpy())
        
        # dWeight
        # grad_output.T (Out, Batch) @ input (Batch, In) -> (Out, In)
        grad_out_T_np = grad_out_np.transpose() # (Out, Batch)
        grad_out_T_gpu = AccTensor(data=grad_out_T_np)
        
        input_np = input.detach().numpy().astype(np.float32) # (Batch, In)
        input_gpu = AccTensor(data=input_np)
        
        d_weight_gpu = grad_out_T_gpu @ input_gpu
        d_weight = torch.from_numpy(d_weight_gpu.numpy())
        
        return d_input, d_weight, None


