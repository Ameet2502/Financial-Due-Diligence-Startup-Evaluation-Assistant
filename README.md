# Financial Due Diligence & Startup Evaluation Assistant

A modular, containerized Hybrid RAG system for retrieving and synthesizing
information from SEC filings, financial memos, and pitch decks — entirely on
local models (Ollama) for data privacy.

> Status: **Code-complete and offline-verified.** Ingestion, chunking,
> hybrid retrieval, reranking, generation, the API, the Streamlit UI, and
> the RAGAS harness are all implemented. 12/12 backend tests pass, and the
> full pipeline was exercised end-to-end with a synthetic PDF using an
> embedded vector store (see "What's been verified" below) — but it has
> **not** been run against real Ollama/Qdrant/Docker yet, since that wasn't
> possible in the environment this was built in. Do that first, per
> Quickstart.

## Architecture at a glance

| Concern | Choice | Why |
|---|---|---|
| API | FastAPI (async) | typed, high-throughput REST layer |
| UI | Streamlit (separate service) | fast iteration, decoupled from API |
| Vector store | Qdrant | native hybrid (dense+sparse) search, production-grade, horizontally scalable |
| Embeddings / LLM | Ollama (`nomic-embed-text`, `llama3`) | fully local, no data leaves the host |
| Ingestion | Semantic chunking + Parent-Document Retrieval | preserves financial table/paragraph context |
| Retrieval | Dense (Qdrant) + Sparse (BM25) → Cross-Encoder re-rank (`bge-reranker`) | precision on numeric/table-heavy content |
| Observability | Arize Phoenix (OTel) | traces LLM calls + retrieval latency |
| Evaluation | RAGAS (standalone script) | Context Precision / Recall, Faithfulness |
| Deployment | Docker Compose | one command brings up the full stack |

See `docker-compose.yml` for the service topology and `.env.example` for
configuration knobs.

## Quickstart

Requires Docker + Docker Compose. The `llama3` pull alone is a multi-GB
download, so the first `make up` will take a while — that's expected.

```bash
cp .env.example .env
make up          # builds + starts ollama, qdrant, phoenix, backend, frontend
make pull-models # only if the ollama-model-init sidecar didn't finish first
```

Then open:
- Frontend: http://localhost:8501
- Backend docs: http://localhost:8000/docs
- Qdrant dashboard: http://localhost:6333/dashboard
- Phoenix traces: http://localhost:6006

Check `docker compose ps` and `make logs` if a service doesn't come up —
`backend` and `frontend` both wait on Qdrant/Ollama healthchecks, so a slow
first-time model pull can make `backend` look stuck when it's just waiting.

Run the test suite locally (no Docker needed — it's fully offline):

```bash
cd backend && pip install -r requirements.txt && pytest -v
```

## What's been verified vs. what hasn't

The environment this was built in had no Docker daemon and a locked-down
network (couldn't reach Ollama, a live Qdrant server, or Hugging Face), so
verification was necessarily partial:

- **Verified**: all modules import cleanly against the real pinned
  dependencies; the full ingestion → chunking → parent-store → BM25 →
  Qdrant (embedded) → hybrid fusion → parent-context-expansion pipeline
  runs correctly end-to-end against a synthetic financial-memo PDF (see
  `backend/tests/`, 12/12 passing); the FastAPI route contracts (request
  validation, response shape) are tested via `TestClient`; the Streamlit
  frontend boots and degrades gracefully when the backend is unreachable;
  `docker compose config` validates the full compose file.
- **Not verified**: actual answer quality from `llama3`/`nomic-embed-text`,
  the `BAAI/bge-reranker-base` download and inference, and a real
  multi-container `docker compose up` — these all need Ollama, a live
  Qdrant server, and Hugging Face access, none of which were reachable
  here. Please run `make up` and try a real document before trusting
  answer quality.

## Project layout

See the folder tree in the project chat / architecture doc (`docs/architecture.md`).
