# Hyperdimensional Computing (HDC) & Neuro-Symbolic AI

> **A Scalable, Self-Learning Cognitive Architecture on Custom Hardware**

This project explores the frontier of **Neuro-Symbolic AI**, combining the deep learning capabilities of Neural Networks with the fast, explicit reasoning power of Hyperdimensional Computing (HDC). We successfully implemented this from abstract mathematics to a fully functioning engine running on a **custom AMD OpenCL Accelerator**.

## 🚀 Key Achievements

### 1. Hybrid Neuro-Symbolic Architecture (`hdc-llm`)
We designed a unified cognitive architecture consisting of:
- **System 1 (Neural Brain)**: A Performer/Transformer network that learns syntax and implicit text representations.
- **System 2 (Symbolic Memory)**: An HDC Memory block designed for high-dimensional, fast-associative recall and persistent fact storage.

### 2. Real-Time Online Learning
Unlike frozen LLMs, this architecture learns structurally via hypervector manipulation.
- **Mechanism**: Knowledge is dynamically encoded into 10,000-dimensional binary vectors and directly injected into an **LSH Distributed Memory**.
- **Result**: Immediate recall of new facts without the need for compute-intensive backpropagation.

### 3. Custom AMD Accelerator (`experimental_accel`)
Bypassing external frameworks, we implemented execution directly on bare-metal hardware.
- Written custom **OpenCL Matrix Multiplication Kernels**.
- Provided a C++ PyTorch bridge integrating our OpenCL runtime directly into custom Transformer layers.

### 4. Extreme Resource Optimization
Achieved modern AI inference on heavily constrained hardware (512MB VRAM).
- Persistent `custom_acc.Tensor` memory management eliminating PCIe transfer bottlenecks.
- Sustained high throughput of **~1729 Tokens/Sec**.

---

## 📂 Project Structure

A clean, modular structure isolates core HDC logic from neural implementations and hardware drivers.

- **`hdc/`**: The core Hyperdimensional Computing library. Contains implementations for `Hypervector`, spatial/semantic `Memory`, and `CharModel`/`TokenModel` interfaces.
- **`hdc-llm/`**: The integrated hybrid model. Contains the `HDC_LLM` (PyTorch+HDC), training scripts, and interactive chat inferencing.
- **`experimental_accel/`**: **The Crown Jewel.** Custom C++/OpenCL accelerator source code.
- **`examples/`**: Standalone scripts demonstrating pure explicit-HDC text generation on both character and token levels.
- **`tests/`**: Unit tests validating orthogonality, binding properties, and core matrix math.
- **`graph/`**: Experimental Graph-based reasoning using role vectors and bindings.
- **`hybrid-transformer/`**: Early prototypes of Neural-HDC fusion layers.
- **`trainable-projection/`**: Sandbox for testing differentiable projection schemas.

---

## 💻 Usage

### 1. Programmatic Usage (Python)
The pure HDC library is highly modular. You can instantiate an associative memory and query it instantly:

```python
from hdc.char_model import HDCLanguageModel

# Initialize an N-Gram Associative Memory 
model = HDCLanguageModel(ngram_size=3)

# Train instantly via Hypervector Binding
model.train("the quick brown fox jumps over the lazy dog ")

# Query the Memory
output = model.generate("th", length=20)
print(output)
```

### 2. Running the Pure HDC Examples
Explore text generation purely driven by High-Dimensional Vector mathematics:
```bash
# Character-based inference
python -m examples.char_language_model

# Token-based Semantic Training
python -m examples.train_thai_semantic
```

### 2. Training the Hybrid LLM Model
Train the full neuro-symbolic engine on the custom accelerator. Focus on the low VRAM footprint.
```bash
python -m hdc-llm.train_llm_tiny
```
*   **Result**: Generates system weights mapped to `hdc-llm/hdc_llm_tiny.pth`

### 3. Chat with the AI
Engage with the hybrid model and incrementally evaluate its semantic recall.
```bash
python -m hdc-llm.chat_tiny
```
> **Performance Note**: You may notice low GPU utilization (~10%). This is highly optimized! The GPU calculates vectors so rapidly it often waits for the CPU bus, creating a "Ferrari in Traffic" effect.

### 4. Run Unit Tests
Validate the mathematical properties (involution, orthogonality distance bounds) of the HDC core.
```bash
python -m unittest tests.test_hdc
```

---

> *"We taught the silicon to think with symbols, and then we taught it to run on light."*
