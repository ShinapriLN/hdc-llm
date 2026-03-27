import torch
import ctypes
import os

# Load the shared library
# Assuming the build directory is parallel to the package or in a standard location
# For this specific project structure: custom_acc-acc-amd/custom_acc/ops.py -> custom_acc-acc-amd/build/libmatrix_mul_lib.so
_LIB_PATH = os.path.join(os.path.dirname(__file__), "..", "build", "libmatrix_mul_lib.so")
_LIB_PATH = os.path.abspath(_LIB_PATH)

if not os.path.exists(_LIB_PATH):
    raise FileNotFoundError(f"OpenCL Shared Library not found at {_LIB_PATH}. Please build the project first.")

_cl_lib = ctypes.CDLL(_LIB_PATH)

# Define generic C function signature
# void launch_matmul(const float* A, const float* B, float* C, int M, int N, int K)
_cl_lib.launch_matmul.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int
]

def _opencl_matmul_impl(A, B):
    """
    Computes C = A @ B using OpenCL.
    A: (M, K)
    B: (K, N)
    Returns C: (M, N)
    """
    M, K = A.shape
    K_B, N = B.shape
    assert K == K_B, f"Dimension mismatch: {A.shape} vs {B.shape}"
    
    # Ensure contiguous and float32
    if not A.is_contiguous(): A = A.contiguous()
    if not B.is_contiguous(): B = B.contiguous()
    
    # Ensure inputs are float32
    if A.dtype != torch.float32: A = A.to(torch.float32)
    if B.dtype != torch.float32: B = B.to(torch.float32)

    # Calculate padding needed to be multiple of 16
    pad_M = (16 - M % 16) % 16
    pad_K = (16 - K % 16) % 16
    pad_N = (16 - N % 16) % 16

    # Apply padding if necessary
    # Pad args are (left, right, top, bottom) for 2D
    # We want to pad the bottom of A (rows M) and right of A (cols K)
    # A is (M, K). pad width: (0, pad_K, 0, pad_M) - wait, torch.nn.functional.pad uses (last_dim_left, last_dim_right, 2nd_last_left, 2nd_last_right)
    # So for A (M rows, K cols): pad K (last dim), then M (2nd last dim).
    # Pad A: (0, pad_K, 0, pad_M)
    
    if pad_M > 0 or pad_K > 0:
        A_padded = torch.nn.functional.pad(A, (0, pad_K, 0, pad_M))
    else:
        A_padded = A

    # For B (K rows, N cols): pad N (last dim), then K (2nd last dim).
    # Pad B: (0, pad_N, 0, pad_K)
    if pad_K > 0 or pad_N > 0:
        B_padded = torch.nn.functional.pad(B, (0, pad_N, 0, pad_K))
    else:
        B_padded = B

    M_pad, K_pad = A_padded.shape
    K_pad_B, N_pad = B_padded.shape

    C_padded = torch.empty((M_pad, N_pad), dtype=torch.float32)
    
    A_ptr = A_padded.data_ptr()
    B_ptr = B_padded.data_ptr()
    C_ptr = C_padded.data_ptr()
    
    # Cast to ctypes pointers
    a_p = ctypes.cast(A_ptr, ctypes.POINTER(ctypes.c_float))
    b_p = ctypes.cast(B_ptr, ctypes.POINTER(ctypes.c_float))
    c_p = ctypes.cast(C_ptr, ctypes.POINTER(ctypes.c_float))
    
    _cl_lib.launch_matmul(a_p, b_p, c_p, M_pad, N_pad, K_pad)
    
    # Slice back to original size
    if pad_M > 0 or pad_N > 0:
        C = C_padded[:M, :N]
    else:
        C = C_padded
        
    return C

class OpenCLMatMulFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight):
        # input: (Batch, In_Features)
        # weight: (Out_Features, In_Features) -> PyTorch Layer stores weights as (Out, In)
        
        ctx.save_for_backward(input, weight)
        
        # Matrix Mul: C = A @ B
        # Here A = input (Batch, In)
        # B = weight.T (In, Out)
        
        weight_T = weight.t() # (In, Out)
        
        output = _opencl_matmul_impl(input, weight_T)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        # grad_output: (Batch, Out)
        input, weight = ctx.saved_tensors
        # weight: (Out, In)
        
        # dInput = grad_output @ weight (Batch, Out) @ (Out, In) -> (Batch, In)
        grad_input = _opencl_matmul_impl(grad_output, weight)
        
        # dWeight = grad_output.T @ input -> (Out, Batch) @ (Batch, In) -> (Out, In)
        grad_output_T = grad_output.t()
        grad_weight = _opencl_matmul_impl(grad_output_T, input)
        
        return grad_input, grad_weight

def matmul(input, weight):
    """
    Apply OpenCL Matrix Multiplication for a Linear layer forward pass.
    input: Tensor (Batch, In_Features)
    weight: Tensor (Out_Features, In_Features)
    """
    return OpenCLMatMulFunction.apply(input, weight)
