import json
import faiss
import numpy as np

# ---------------------------------
# LOAD EMBEDDED JSON
# ---------------------------------
with open("embedded_chunks.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# ---------------------------------
# EXTRACT EMBEDDINGS
# ---------------------------------
embeddings = []

for item in data:
    embeddings.append(item["embedding"])

embeddings = np.array(embeddings).astype("float32")

# ---------------------------------
# CREATE FAISS INDEX
# ---------------------------------
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

# ---------------------------------
# ADD EMBEDDINGS
# ---------------------------------
index.add(embeddings)

print("FAISS index created.")
print(f"Total vectors stored: {index.ntotal}")

# ---------------------------------
# SAVE INDEX
# ---------------------------------
faiss.write_index(index, "faiss_index.index")

print("FAISS index saved.")