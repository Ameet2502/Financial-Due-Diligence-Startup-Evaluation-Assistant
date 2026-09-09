# Architecture Notes

Placeholder — will be filled in as each subsystem (ingestion, retrieval,
observability, evaluation) is implemented in later steps.

## Decisions locked in Step 1–2

- **Vector store: Qdrant over ChromaDB.** Qdrant supports named vectors in a
  single collection (one for dense embeddings, one for sparse/BM25-style
  vectors), has a documented production deployment path, and gives us a
  proper gRPC/REST client with filtering — a better fit for an
  "industry-level" system than Chroma's simpler embedded/local-first model.
- **Reranker runs in-process in the backend** via `sentence-transformers`
  (`BAAI/bge-reranker-base`), not through Ollama — Ollama does not serve
  cross-encoder rerankers.
- **Frontend is a pure HTTP client.** Streamlit never touches Qdrant/Ollama
  directly; all state lives behind the FastAPI backend so the two services
  can be scaled/redeployed independently.
