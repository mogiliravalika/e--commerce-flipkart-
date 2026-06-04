import json
from sentence_transformers import SentenceTransformer
import numpy as np

# -----------------------------------
# CONFIGURATION
# -----------------------------------
INPUT_CHUNK_FILE = "chunked_output.json"
OUTPUT_EMBEDDING_FILE = "embedded_chunks.json"

MODEL_NAME = "all-MiniLM-L6-v2"

# -----------------------------------
# LOAD CHUNKED JSON
# -----------------------------------
with open(INPUT_CHUNK_FILE, "r", encoding="utf-8") as f:
    chunked_data = json.load(f)

# -----------------------------------
# LOAD EMBEDDING MODEL
# -----------------------------------
print("Loading embedding model...")
model = SentenceTransformer(MODEL_NAME)

# -----------------------------------
# GENERATE EMBEDDINGS
# -----------------------------------
embedded_data = []

for item in chunked_data:
    text = item["chunk_text"]

    # Generate embedding
    embedding = model.encode(text).tolist()

    embedded_data.append({
        "source_path": item["source_path"],
        "chunk_id": item["chunk_id"],
        "chunk_text": text,
        "embedding": embedding
    })

# -----------------------------------
# SAVE EMBEDDINGS
# -----------------------------------
with open(OUTPUT_EMBEDDING_FILE, "w", encoding="utf-8") as f:
    json.dump(embedded_data, f, indent=4)

print("Embedding generation completed.")
print(f"Total embedded chunks: {len(embedded_data)}")
print(f"Saved to: {OUTPUT_EMBEDDING_FILE}")