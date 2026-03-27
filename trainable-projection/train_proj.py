import torch
import torch.nn as nn
import torch.optim as optim
from sentence_transformers import SentenceTransformer
from model import LearnedProjection
import random

# --- Configuration ---
HDC_DIM = 10000
STEPS = 500
BATCH_SIZE = 32
MARGIN = 0.5  # Cosine distance margin

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Load Embedder (The Teacher)
    print("Loading Semantic Teacher...")
    embedder = SentenceTransformer("google/embeddinggemma-300m")
    
    # 2. Initialize Student (The Learned Projector)
    print("Initializing Learned Projection...")
    student = LearnedProjection(input_dim=768, hdc_dim=HDC_DIM).to(device)
    optimizer = optim.Adam(student.parameters(), lr=1e-3)
    
    # 3. Create Toy Dataset (Words)
    # Ideally use Wikipedia. For demo speed, use a list of concepts.
    concepts = [
        "king", "queen", "prince", "monarch", # Cluster 1
        "apple", "banana", "fruit", "orange", # Cluster 2
        "computer", "software", "hardware", "internet", # Cluster 3
        "car", "truck", "vehicle", "drive" # Cluster 4
    ]
    
    # Pre-compute embeddings
    print("Embedding concepts...")
    embeddings = embedder.encode(concepts, convert_to_tensor=True).to(device)
    
    # 4. Training Loop (Triplet Loss)
    # Triplet: Anchor, Positive (Same Cluster), Negative (Different Cluster)
    loss_fn = nn.TripletMarginWithDistanceLoss(
        distance_function=lambda x, y: 1.0 - F.cosine_similarity(x, y),
        margin=MARGIN
    )
    
    print("Training Projection...")
    student.train()
    
    for step in range(STEPS):
        optimizer.zero_grad()
        
        # Sample Batch
        # We manually pick pairs based on clusters (assumption: every 4 items is a cluster)
        anchors = []
        positives = []
        negatives = []
        
        for _ in range(BATCH_SIZE):
            cluster_idx = random.randint(0, 3)
            # Anchor
            a_idx = cluster_idx * 4 + random.randint(0, 3)
            # Positive (Same cluster, different word)
            p_idx = cluster_idx * 4 + random.randint(0, 3)
            while p_idx == a_idx: p_idx = cluster_idx * 4 + random.randint(0, 3)
            # Negative (Different cluster)
            n_idx = random.randint(0, 15)
            while (n_idx // 4) == cluster_idx: n_idx = random.randint(0, 15)
            
            anchors.append(embeddings[a_idx])
            positives.append(embeddings[p_idx])
            negatives.append(embeddings[n_idx])
            
        a_emb = torch.stack(anchors)
        p_emb = torch.stack(positives)
        n_emb = torch.stack(negatives)
        
        # Project (Continuous Tanh)
        a_proj = student(a_emb)
        p_proj = student(p_emb)
        n_proj = student(n_emb)
        
        # Loss
        loss = loss_fn(a_proj, p_proj, n_proj)
        loss.backward()
        optimizer.step()
        
        if step % 50 == 0:
            print(f"Step {step}, Loss: {loss.item():.4f}")
            
    print("Training Complete.")
    
    # 5. Evaluation
    print("\n--- Evaluation (Cosine Similarity in 10k HDC Space) ---")
    student.eval()

    with torch.no_grad():
        def get_sim(w1, w2):
            e1 = embedder.encode(w1, convert_to_tensor=True).to(device).unsqueeze(0)
            e2 = embedder.encode(w2, convert_to_tensor=True).to(device).unsqueeze(0)
            
            # Hard Binarization (Real HDC Mode)
            # Ensure inputs are standard float32 if needed
            h1 = student(e1, binary=True)
            h2 = student(e2, binary=True)
            
            return F.cosine_similarity(h1, h2).item()
            
        pairs = [
            ("king", "queen"),       # Semantic
            ("king", "banana"),      # Random
            ("apple", "orange"),     # Semantic
            ("computer", "truck")    # Random
        ]
        
        for w1, w2 in pairs:
            sim = get_sim(w1, w2)
            print(f"Sim({w1}, {w2}) = {sim:.4f}")

if __name__ == "__main__":
    import torch.nn.functional as F # Import inside for safety
    main()
