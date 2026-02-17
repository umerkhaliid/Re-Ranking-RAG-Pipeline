import streamlit as st
import pandas as pd
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer, CrossEncoder

# ==============================
# CONFIG
# ==============================
INDEX_DIR = Path("faiss_index")
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_K_RETRIEVAL = 10
TOP_K_FINAL = 3

# ==============================
# PAGE SETUP
# ==============================
st.set_page_config(
    page_title="RAG Research Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Research Paper Question Answering (RAG)")
st.markdown(
    """
    **Retrieval-Augmented Generation System**  
    Search & analyze **100k+ arXiv research papers** using FAISS + Cross-Encoder re-ranking.
    """
)

# ==============================
# LOAD MODELS (CACHED)
# ==============================
@st.cache_resource(show_spinner=False)
def load_embedding_model():
    return SentenceTransformer(EMBED_MODEL_NAME)

@st.cache_resource(show_spinner=False)
def load_reranker():
    return CrossEncoder(RERANK_MODEL_NAME)

@st.cache_resource(show_spinner=False)
def load_index_and_docs():
    index = faiss.read_index(str(INDEX_DIR / "faiss.index"))
    docs = pd.read_csv(INDEX_DIR / "documents.csv")
    return index, docs

embedder = load_embedding_model()
reranker = load_reranker()
faiss_index, documents = load_index_and_docs()

# ==============================
# SIDEBAR
# ==============================
st.sidebar.header("⚙️ Retrieval Settings")

top_k_retrieve = st.sidebar.slider(
    "FAISS candidates",
    min_value=5,
    max_value=50,
    value=TOP_K_RETRIEVAL,
    step=5
)

top_k_final = st.sidebar.slider(
    "Final answers after re-ranking",
    min_value=1,
    max_value=10,
    value=TOP_K_FINAL
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    **Models Used**
    - Sentence-BERT (Embeddings)
    - FAISS (Vector Search)
    - Cross-Encoder (Re-ranking)
    """
)

# ==============================
# QUERY INPUT
# ==============================
query = st.text_input(
    "🔍 Ask a research question:",
    placeholder="e.g. How does attention mechanism work in transformers?"
)

search_btn = st.button("Search Papers")

# ==============================
# SEARCH PIPELINE
# ==============================
if search_btn and query.strip():

    with st.spinner("Retrieving relevant papers..."):
        # Encode query
        query_embedding = embedder.encode(
            [query],
            convert_to_numpy=True
        ).astype("float32")

        faiss.normalize_L2(query_embedding)

        scores, indices = faiss_index.search(
            query_embedding,
            top_k_retrieve
        )

        retrieved_docs = [
            documents.iloc[i]["document"]
            for i in indices[0]
        ]

    with st.spinner("Re-ranking using Cross-Encoder..."):
        pairs = [(query, doc) for doc in retrieved_docs]
        rerank_scores = reranker.predict(pairs)

        ranked_results = sorted(
            zip(retrieved_docs, rerank_scores),
            key=lambda x: x[1],
            reverse=True
        )

        final_docs = ranked_results[:top_k_final]

    # ==============================
    # RESULTS
    # ==============================
    st.success("Results retrieved successfully!")

    st.subheader("📄 Top Relevant Papers")

    for i, (doc, score) in enumerate(final_docs, start=1):
        with st.expander(f"Result {i} | Re-rank Score: {score:.4f}"):
            st.write(doc)

    # ==============================
    # MOCK ANSWER (LLM PLACEHOLDER)
    # ==============================
    st.subheader("🧠 Generated Answer (RAG Output)")

    st.info(
        f"""
        **Question:** {query}

        **Answer Summary:**
        - The retrieved papers provide theoretical and experimental insights.
        - Key methods, architectures, and findings are discussed in the abstracts.
        - This response is generated using retrieved context (RAG).

        ⚠️ *LLM generation is mocked. Plug in OpenAI / LLaMA / Gemini for full generation.*
        """
    )

# ==============================
# FOOTER
# ==============================
st.markdown("---")
st.caption(
    "Semester Project – Big Data Analytics | FAISS + RAG + Cross-Encoder"
)
