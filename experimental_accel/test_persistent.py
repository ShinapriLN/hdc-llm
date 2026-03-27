import torch
import numpy as np
from custom_acc import Tensor
import time

def test_persistent_matmul():
    print("Testing Persistent GPU Tensor Matmul...")
    
    M, K, N = 1024, 1024, 1024
    
    # Create random data
    a_host = np.random.rand(M, K).astype(np.float32)
    b_host = np.random.rand(K, N).astype(np.float32)
    
    # Move to GPU once
    start_transfer = time.time()
    a_gpu = Tensor(data=a_host)
    b_gpu = Tensor(data=b_host)
    end_transfer = time.time()
    print(f"Transfer to GPU: {end_transfer - start_transfer:.4f}s")
    
    # Perform matmul on GPU
    start_compute = time.time()
    c_gpu = a_gpu @ b_gpu
    # Wait for completion? The current implementation is async submit but we don't block until we read.
    # To time correctly we needed finish(), but for now let's just read back.
    end_compute = time.time() # This is just launch time
    
    # Read back
    start_read = time.time()
    c_host = c_gpu.numpy()
    end_read = time.time()
    
    print(f"Compute launch: {end_compute - start_compute:.4f}s")
    print(f"Read from GPU: {end_read - start_read:.4f}s")
    
    # Verify
    print("Verifying...")
    c_ref = a_host @ b_host
    
    diff = np.abs(c_host - c_ref).max()
    print(f"Max difference: {diff}")
    
    if diff < 1e-3:
        print("PASS")
    else:
        print("FAIL")

if __name__ == "__main__":
    test_persistent_matmul()
