import json
import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ------------------------------------------------
# CONFIGURATION
# ------------------------------------------------
INPUT_JSON = r"E:\vs\chatbot json.json"
OUTPUT_JSON = "semantic_chunked_output.json"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

SIMILARITY_THRESHOLD = 0.70
MAX_CHUNK_LENGTH = 1200

# ------------------------------------------------
# LOAD JSON
# ------------------------------------------------
with open(INPUT_JSON, "r", encoding="utf-8") as f:
    data = json.load(f)

# ------------------------------------------------
# LOAD EMBEDDING MODEL
# ------------------------------------------------
print("Loading embedding model...")
model = SentenceTransformer(EMBEDDING_MODEL)

# ------------------------------------------------
# EXTRACT TEXT FROM JSON
# ------------------------------------------------
def extract_text(obj, parent_key=""):
    extracted = []

    if isinstance(obj, dict):
        for key, value in obj.items():
            new_key = f"{parent_key}.{key}" if parent_key else key
            extracted.extend(extract_text(value, new_key))

    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            new_key = f"{parent_key}[{idx}]"
            extracted.extend(extract_text(item, new_key))

    elif isinstance(obj, str):
        cleaned = obj.strip()

        if cleaned:
            extracted.append({
                "path": parent_key,
                "text": cleaned
            })

    return extracted

# ------------------------------------------------
# SENTENCE SPLITTER
# ------------------------------------------------
def split_sentences(text):
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]

# ------------------------------------------------
# SEMANTIC CHUNKING
# ------------------------------------------------
def semantic_chunking(text):

    sentences = split_sentences(text)

    if len(sentences) <= 1:
        return [text]

    embeddings = model.encode(sentences)

    chunks = []
    current_chunk = sentences[0]

    for i in range(1, len(sentences)):

        prev_embedding = embeddings[i - 1].reshape(1, -1)
        curr_embedding = embeddings[i].reshape(1, -1)

        similarity = cosine_similarity(
            prev_embedding,
            curr_embedding
        )[0][0]

        next_sentence = sentences[i]

        # Merge semantically similar sentences
        if (
            similarity >= SIMILARITY_THRESHOLD
            and len(current_chunk) + len(next_sentence) < MAX_CHUNK_LENGTH
        ):
            current_chunk += " " + next_sentence

        else:
            chunks.append(current_chunk)
            current_chunk = next_sentence

    chunks.append(current_chunk)

    return chunks

# ------------------------------------------------
# PROCESS JSON
# ------------------------------------------------
print("Extracting text from JSON...")
extracted_data = extract_text(data)

final_chunks = []

for item in extracted_data:

    semantic_chunks = semantic_chunking(item["text"])

    for idx, chunk in enumerate(semantic_chunks):

        final_chunks.append({
            "source_path": item["path"],
            "chunk_id": idx,
            "chunk_text": chunk
        })

# ------------------------------------------------
# SAVE OUTPUT
# ------------------------------------------------
with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(final_chunks, f, indent=4, ensure_ascii=False)

# ------------------------------------------------
# SUMMARY
# ------------------------------------------------
print("\nSemantic Chunking Completed")
print(f"Total chunks created: {len(final_chunks)}")
print(f"Saved to: {OUTPUT_JSON}")