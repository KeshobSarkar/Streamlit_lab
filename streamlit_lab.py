import streamlit as st
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


# Step 1: Create sample documents
documents = [
    "Large Language Models (LLMs) enable advanced text generation.",
    "Transformers use self-attention for better NLP performance.",
    "Fine-tuning LLMs improves accuracy for specific domains.",
    "Ethical AI involves fairness, transparency, and accountability.",
    "Zero-shot learning allows LLMs to handle unseen tasks.",
    "Embedding techniques convert words into numerical vectors.",
    "LLMs can assist in chatbots, writing, and summarization.",
    "Evaluation metrics like BLEU score assess text quality.",
    "The future of AI includes multimodal models integrating text and images.",
    "Mistral AI optimizes LLM performance for efficiency."
]


# Step 2: Generate random embeddings-
embedding_dim = 512
document_embeddings = np.random.rand(len(documents), embedding_dim).astype(np.float32)


# Step 3: Retrieval Function
def retrieve_top_k(query_embedding, embeddings, k=5):
    similarities = cosine_similarity(
        query_embedding.reshape(1, -1), embeddings
    )[0]
    top_k_indices = similarities.argsort()[-k:][::-1]
    return [(documents[i], similarities[i]) for i in top_k_indices]


# Step 4: Streamlit UI
st.title("Information Retrieval using Document Embeddings")

query = st.text_input("Enter your query:")

def get_query_embedding(query):
    # Random embedding (for demo)
    return np.random.rand(embedding_dim)

if st.button("Search"):
    query_embedding = get_query_embedding(query)
    results = retrieve_top_k(query_embedding, document_embeddings)

    st.write("### Top Relevant Documents:")
    for doc, score in results:
        st.write(f"- **{doc}** (Score: {score:.4f})")
