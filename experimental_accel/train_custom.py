import torch
import torch.nn as nn
import torch.optim as optim
from custom_acc import CustomLinear

def main():
    torch.manual_seed(42)
    
    # Dummy Model: Input(64) -> Hidden(128) -> Output(10)
    # Using our CustomLinear for the hidden layer
    # Batch=32 (mul 16), Input=64 (mul 16) -> Hidden=128 (mul 16) -> Output=16 (changed 10->16 for compatibility)
    
    BATCH_SIZE = 32
    INPUT_DIM = 64
    HIDDEN_DIM = 127 # Odd number to test padding
    OUTPUT_DIM = 10  # Original requested dim, non-multiple of 16    
    # Recreate model with compatible dimensions
    model = nn.Sequential(
        CustomLinear(INPUT_DIM, HIDDEN_DIM),
        nn.ReLU(),
        CustomLinear(HIDDEN_DIM, OUTPUT_DIM)
    )
    
    # Optimizer
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()
    
    print(f"Training dummy model with OpenCL Matrix Multiplication (via custom_acc)...")
    print(f"Dimensions: Batch={BATCH_SIZE}, In={INPUT_DIM}, Hidden={HIDDEN_DIM}, Out={OUTPUT_DIM}")
    
    for epoch in range(5):
        # Generate random data
        inputs = torch.randn(BATCH_SIZE, INPUT_DIM)
        targets = torch.randn(BATCH_SIZE, OUTPUT_DIM)
        
        # Forward
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        print(f"Epoch {epoch+1}, Loss: {loss.item():.6f}")

    print("Training finished successfully.")

if __name__ == "__main__":
    main()
