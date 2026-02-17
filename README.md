# 📚 Re-Ranking RAG Pipeline (FAISS Top-50 → Cross-Encoder Top-3)

A two-stage **Retrieval-Augmented Generation (Re-RAG)** system for research paper question answering over **100k+ arXiv papers**.  
The pipeline uses:

- **Sentence-BERT embeddings + FAISS** for fast dense retrieval (Top-50)
- **Cross-Encoder re-ranking** for high-precision final results (Top-3)
- **Streamlit UI** for interactive querying
- **Evaluation suite** using IR metrics (Recall@K, Precision@K, NDCG@K, MRR)
- Large datasets and FAISS index files are excluded from the repository due to GitHub size limits.
Run preprocessing + indexing scripts locally to regenerate them.

---

## 🚀 Key Features

- ✅ Preprocesses raw arXiv metadata JSON into structured CSV
- ✅ Builds a FAISS index using SentenceTransformer embeddings
- ✅ Hybrid retrieval:
  - Stage 1: FAISS retrieves top-k candidate papers
  - Stage 2: Cross-Encoder re-ranks candidates and selects top results
- ✅ Streamlit web app for searching and viewing retrieved papers
- ✅ Evaluation module with retrieval benchmarking metrics

---

## 🧠 System Architecture

**Pipeline Flow:**

1. **Data Preprocessing**
   - Loads arXiv metadata JSON dataset
   - Cleans abstracts (removes LaTeX, extra whitespace)
   - Filters short abstracts
   - Saves processed CSV

2. **Vector Indexing**
   - Embeds each paper using `all-MiniLM-L6-v2`
   - Builds FAISS index using cosine similarity (`IndexFlatIP`)
   - Stores index + metadata for later retrieval

3. **Hybrid Retrieval (Re-RAG)**
   - Retrieves top-50 candidate papers via FAISS
   - Re-ranks using cross-encoder: `ms-marco-MiniLM-L-6-v2`
   - Returns top-3 final papers

4. **Answer Generation (Optional)**
   - Supports Anthropic Claude API (can be replaced with OpenAI / Gemini / local LLM)
   - Mock generation available for testing without API

---

## 📊 Evaluation

The project includes an evaluation module that computes:

- Recall@K
- Precision@K
- NDCG@K
- MRR (Mean Reciprocal Rank)

Example benchmark results (50-query dataset):

- **Precision@1 = 0.72**
- **MRR = 0.73**

---

## 🛠️ Tech Stack

- Python 3.10+
- SentenceTransformers
- FAISS (CPU)
- Transformers + Torch
- Streamlit
- Pandas, NumPy
- ROUGE Score (for optional generation evaluation)

---

## 📁 Project Structure

```txt
.
├── data_preprocessing.py        # arXiv dataset cleaning + CSV export
├── faiss_indexing.py            # embedding + FAISS indexing
├── cross_encoder_reranker.py    # cross-encoder reranker + hybrid retriever
├── rag_pipeline.py              # full Re-RAG pipeline (retrieval + generation)
├── evaluation.py                # IR metric evaluation + benchmarking
├── evaluation_results.json      # saved benchmark results
├── streamlit_app.py             # Streamlit UI demo
├── requirements.txt             # dependencies
└── faiss_index/                 # saved index + documents metadata

⚙️ Installation
1) Clone the repository
git clone https://github.com/USERNAME/rerag-arxiv-assistant.git
cd rerag-arxiv-assistant

2) Create and activate a virtual environment
python -m venv venv


Windows

venv\Scripts\activate


Linux / Mac

source venv/bin/activate

3) Install dependencies
pip install -r requirements.txt

▶️ Usage
Step 1: Preprocess Dataset

Download the arXiv metadata dataset (arxiv-metadata-oai-snapshot.json) and place it in the project directory.

Run:

python data_preprocessing.py


This generates:

processed_data/arxiv_processed.csv

Step 2: Build FAISS Index
python faiss_indexing.py


This creates:

faiss_index/faiss.index
faiss_index/documents.csv
faiss_index/config.pkl

Step 3: Run the RAG Pipeline Demo
python rag_pipeline.py

Step 4: Launch the Streamlit App
streamlit run streamlit_app.py

🔑 Optional: Enable Claude (Anthropic API)

To generate real answers using Claude, set:

Windows (PowerShell)

setx ANTHROPIC_API_KEY "your_api_key"


Linux / Mac

export ANTHROPIC_API_KEY="your_api_key"


Then update the pipeline provider:

pipeline = RAGPipeline(indexer, reranker, llm_provider="anthropic")

🧪 Run Evaluation
python evaluation.py


This outputs metrics and saves them to:

evaluation_results.json

🔮 Future Improvements

Add chunking for full paper PDFs (not just abstracts)

Replace mock generation with OpenAI / Gemini / local LLM

Improve evaluation dataset with human-annotated relevance labels

Add caching + async batching for faster re-ranking

👤 Author

Umer Khalid
BS Data Science, GIKI
umerkh00@gmail.com
