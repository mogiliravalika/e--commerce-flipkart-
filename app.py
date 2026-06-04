
# ============================================================
# FLIPKART AI CHATBOT
# STREAMLIT + RAG + NVIDIA API
# ============================================================


# ============================================================
# IMPORT LIBRARIES
# ============================================================

import streamlit as st
import json
import faiss
import numpy as np

from openai import OpenAI
from sentence_transformers import SentenceTransformer


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(

    page_title="Flipkart AI Chatbot",

    page_icon="🤖",

    layout="centered"
)


# ============================================================
# NVIDIA API CONFIGURATION
# ============================================================

client = OpenAI(

    api_key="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",

    base_url="https://integrate.api.nvidia.com/v1"
)


# ============================================================
# LOAD EMBEDDING MODEL
# ============================================================

@st.cache_resource

def load_embedding_model():

    model = SentenceTransformer("all-MiniLM-L6-v2")

    return model


embedding_model = load_embedding_model()


# ============================================================
# LOAD EMBEDDED CHUNKS
# ============================================================

@st.cache_data

def load_embedded_chunks():

    with open("final_embedded_chunks.json", "r", encoding="utf-8") as f:

        data = json.load(f)

    return data


embedded_chunks = load_embedded_chunks()


# ============================================================
# LOAD FAISS INDEX
# ============================================================

@st.cache_resource

def load_faiss_index():

    index = faiss.read_index("final_faiss_index.index")

    return index


index = load_faiss_index()


# ============================================================
# RETRIEVER FUNCTION
# ============================================================

def retrieve_chunks(query, top_k=3):

    # Convert query to embedding
    query_embedding = embedding_model.encode([query])

    query_embedding = np.array(query_embedding).astype("float32")

    # Search FAISS
    distances, indices = index.search(query_embedding, top_k)

    # Retrieve chunks
    retrieved_texts = []

    for idx in indices[0]:

        retrieved_texts.append(

            embedded_chunks[idx]["chunk_text"]
        )

    return "\n\n".join(retrieved_texts)


# ============================================================
# GENERATE AI ANSWER
# ============================================================

def generate_answer(user_query):

    # Retrieve relevant context
    retrieved_context = retrieve_chunks(user_query)

    # Prompt
    prompt = f"""
You are a helpful Flipkart AI Assistant.

Answer the user question ONLY from the provided context.

If answer is not available in context,
say:

"I could not find the information in the knowledge base."

================ CONTEXT ================

{retrieved_context}

================ QUESTION ================

{user_query}

================ ANSWER ================
"""

    # NVIDIA API Response
    response = client.chat.completions.create(

        model="meta/llama-3.1-70b-instruct",

        messages=[

            {
                "role": "system",

                "content": "You are a helpful AI assistant."
            },

            {
                "role": "user",

                "content": prompt
            }
        ],

        temperature=0.2,

        max_tokens=512
    )

    answer = response.choices[0].message.content

    return answer


# ============================================================
# STREAMLIT UI
# ============================================================

st.title("🤖 Flipkart AI Chatbot")

st.write("Ask questions about Flipkart policies")


# ============================================================
# USER INPUT
# ============================================================

user_query = st.text_input(

    "Enter your question:"
)


# ============================================================
# ASK BUTTON
# ============================================================

if st.button("Ask AI"):

    if user_query:

        with st.spinner("Generating Answer..."):

            answer = generate_answer(user_query)

        st.success("Answer Generated Successfully")

        st.subheader("Bot Response")

        st.write(answer)
