import torch
import torch.nn as nn
import time
import sys
import os
import numpy as np

# Path setup
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import HDC_LLM
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experimental_accel"))
from custom_acc import CustomLinear 
# Patch HDC dimension for tiny benchmark
from hdc.hypervector import Hypervector
Hypervector.D = 1024

def benchmark_tiny():
    # Tiny Config to fit in 512MB VRAM easily
    dim = 64        # Reduced from 256
    seq_len = 32    # Reduced from 64
    hdc_dim = 1024  # Reduced from 10000
    
    print("Initializing TINY Model for Low VRAM Benchmark...")
    # num_tokens=500, dim=64, depth=2, heads=2, hdc_dim=1024
    model = HDC_LLM(num_tokens=500, dim=dim, depth=2, heads=2, hdc_dim=hdc_dim, linear_cls=CustomLinear)
    model.eval()
    
    # 1. Warmup / Upload Weights
    print("Uploading Weights to GPU...")
    start_load = time.time()
    count = 0
    for name, module in model.named_modules():
        if isinstance(module, CustomLinear):
            module.ensure_gpu()
            count += 1
            # Add small delay to let driver breathe
            time.sleep(0.01)
            
    end_load = time.time()
    print(f"Uploaded {count} Linear layers in {end_load - start_load:.4f}s")
    
    # 2. Prepare Input
    input_ids = torch.randint(0, 500, (1, seq_len))
    
    print("Starting Tiny Benchmark Loop (50 iters)...")
    start_bench = time.time()
    
    with torch.no_grad():
        for i in range(50):
            _ = model(input_ids)
            if i % 10 == 0:
                print(f"Step {i}...")
                
    end_bench = time.time()
    duration = end_bench - start_bench
    tps = (1 * seq_len * 50) / duration
    
    print(f"Total Time: {duration:.4f}s")
    print(f"Throughput: {tps:.2f} tokens/sec")
    print("Use this config for your 512MB Card! 🚀")

if __name__ == "__main__":
    benchmark_tiny()
