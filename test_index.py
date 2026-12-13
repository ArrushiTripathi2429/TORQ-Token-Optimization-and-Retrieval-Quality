import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

print("1. Loading chunks...")
with open(r"data\chunks\chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)
print(f"Loaded {len(chunks)} chunks.")

print("2. Loading model...")
model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
print("Model loaded.")

print("3. Creating embeddings (This is the heavy step)...")
embeddings = model.encode(chunks, show_progress_bar=True)
print(f"Embeddings created! Shape: {embeddings.shape}")

print("4. Building FAISS index...")
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings).astype('float32'))

print("5. Saving index...")
import os
os.makedirs(r"data\index", exist_ok=True)
faiss.write_index(index, r"data\index\faiss_index.bin")
print("SUCCESS! Index saved.")