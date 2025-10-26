# WikiChatbot

A Streamlit chatbot that retrieves and answers from curated web pages using a hybrid search pipeline (BM25 + FAISS) with a cross-encoder reranker.

## Quickstart

1. Create and activate a virtual environment (already present as `.venv`).
2. Install dependencies:
   - `pip install -r requirements.txt`
3. Configure environment variables in `.env`:
   - `OPENAI_API_KEY=...`
   - Optional Ollama embedding model and base URL:
     - `EMBED_MODEL=nomic-embed-text`
     - `OLLAMA_BASE_URL=http://localhost:11434`
4. Run the app:
   - `streamlit run app.py`

## Tech Stack
- Streamlit UI
- LangChain 0.3 (retrievers, rerankers)
- Hybrid retrieval: BM25 (`rank_bm25` + `jieba` for CN tokenization) + FAISS dense vectors
- Cross-encoder reranker: HuggingFace `cross-encoder/ms-marco-MiniLM-L-6-v2`

## Project Structure
- `app.py` — UI and session management
- `models.py` — LLM and embeddings
- `retrieval.py` — splitting, retrievers, hybrid/ensemble, reranking
- `chains.py` — prompt and retrieval chain
- `loaders.py` — document loading helpers

## Notes
- Adjust `weights` in `EnsembleRetriever` to bias lexical vs dense search.
- Tune `k`, `fetch_k`, and `lambda_mult` (MMR) for diversity and recall.
- Reranker `top_n` controls how many chunks survive to the LLM.