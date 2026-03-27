import torch
import torch.nn as nn
import time
import sys
import os
import numpy as np

# Path setup
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import HDC_LLM
# from custom_acc import CustomLinear # Now exposed correctly
# But wait, we need to import CustomLinear from custom_acc
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experimental_accel"))
from custom_acc import CustomLinear 

def benchmark():
    dim = 256
    seq_len = 64
    batch_size = 1
    
    print("Initializing Model for Inference Benchmark...")
    # Smaller vocab for benchmark speed
    model = HDC_LLM(num_tokens=1000, dim=dim, linear_cls=CustomLinear)
    model.eval()
    
    # 1. Warmup / Upload Weights
    print("Uploading Weights to GPU (Persistent Storage)...")
    start_load = time.time()
    count = 0
    for name, module in model.named_modules():
        if isinstance(module, CustomLinear):
            module.ensure_gpu()
            count += 1
    end_load = time.time()
    print(f"Uploaded {count} Linear layers in {end_load - start_load:.4f}s")
    
    # 2. Prepare Input
    input_ids = torch.randint(0, 1000, (batch_size, seq_len))
    
    print("Starting Benchmark Loop (100 iters)...")
    start_bench = time.time()
    
    with torch.no_grad():
        for i in range(100):
            _ = model(input_ids)
            
    end_bench = time.time()
    duration = end_bench - start_bench
    tps = (batch_size * seq_len * 100) / duration
    
    print(f"Total Time: {duration:.4f}s")
    print(f"Throughput: {tps:.2f} tokens/sec")
    print("Validation: SUCCESS if > 1000 tps (approx)")

if __name__ == "__main__":
    benchmark()
