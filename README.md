# FinanceRAG

**Due-diligence answers from your own deal documents, with citations to the exact page.**

Analysts upload filings, investment memos and pitch decks, then ask questions like *"What is the net burn and runway?"* or *"Who owns what on the cap table?"*. FinanceRAG finds the relevant passages with hybrid search, reranks them, and streams back an answer in which every claim is cited (`[1]`, `[2]`) to a document and page the analyst can check in seconds.

This is version 2: a multi-user, deployable rebuild of the original local Docker/Ollama prototype. See [What changed from v1](docs/architecture.md#what-changed-from-v1).

## Features

- **Accounts and isolation.** Supabase Auth login. Every user sees only their own documents, enforced in the API *and* by Postgres Row Level Security.
- **Hybrid retrieval inside Postgres.** pgvector semantic search plus full-text keyword search, fused with weighted Reciprocal Rank Fusion in a single SQL function.
- **Cross-encoder reranking.** An ONNX MiniLM reranker baked into the image (no GPU, no PyTorch), or Cohere Rerank.
- **Parent-child chunking.** Small page-exact chunks for search, larger sections for the answer, and tables that are never split mid-row.
- **Grounded, cited answers.** Numbered sources, page ranges, instructions to say "not in your documents" instead of guessing, defences against prompt injection, and a token budget so the prompt never overflows.
- **Arithmetic done by code.** The model writes `{{calc: 620000 - 410000}}`; the server computes it while the answer streams and shows the working. It never does sums in its head.
- **Every figure checked.** After each answer, code confirms that each number appears in a source (or was calculated from numbers that do) and that each citation exists. Anything else is flagged "check before you rely on this".
- **"Not in your documents" is a real answer.** Off-topic questions are stopped by a calibrated relevance cut-off before the model is called; on-topic questions the documents don't answer are declined.
- **Tables with their context.** Ruled and borderless statements are read as tables, and every piece keeps its heading, units ("in thousands") and column names.
- **Follow-up questions.** Chat history rewrites "and last year?" into a standalone search.
- **Streaming.** Answers arrive token by token over Server-Sent Events.
- **Background ingestion.** Uploads return immediately. A Postgres job queue (`FOR UPDATE SKIP LOCKED`) processes them with exponential-backoff retries, lease heartbeats and recovery, with no Redis needed.
- **Optional live web results** (Tavily), cited separately from document sources.
- **Any LLM provider.** Gemini by default; OpenAI, Groq, OpenRouter or a self-hosted Ollama via one OpenAI-compatible setting.
- **Operations.** JSON logs with request ids, `/healthz` and `/readyz`, an audit log of every answer with per-stage timings, rate limits, upload validation, optional Sentry.
- **Quality gates.** 112 automated tests (the backend ones on real Postgres + pgvector), a 44-question test set with known answers, a CI job that runs it through the real reranker, and a **Quality check** page in the app that scores the live system.

## Architecture

```mermaid
flowchart LR
    U[Analyst browser] --> W[Streamlit web app]
    W -- login --> A[Supabase Auth]
    W -- Bearer JWT --> API[FastAPI backend]
    API -- verify JWT via JWKS --> A
    API --> S[(Supabase Storage<br/>private PDFs)]
    API --> DB[(Supabase Postgres<br/>pgvector + full-text<br/>+ job queue + audit log)]
    API --> E[Gemini embeddings]
    API --> L[LLM via OpenAI-compatible API]
    API -.optional.-> T[Tavily web search]
    subgraph API process
      Q[Query pipeline]
      K[Ingestion worker thread]
    end
```

**Query path:** rewrite follow-up, embed, run `hybrid_search()` in Postgres (dense + keyword, RRF), rerank the top 20 to 5, expand to parent sections (deduplicated, within a token budget), optionally add web results, stream a cited answer, and write an audit record.

**Ingestion path:** validate the PDF (magic bytes, size, pages, encryption), store it privately, queue it, and return 202. The worker then extracts text and tables, chunks, embeds in batches, and saves everything in one transaction before marking the document ready.

Details and design decisions are in [docs/architecture.md](docs/architecture.md).

## Tech stack

| Layer | Choice |
|---|---|
| API | FastAPI, Pydantic v2, psycopg 3 connection pool |
| Database | Supabase Postgres + pgvector (HNSW) + Postgres full-text search |
| Auth / files | Supabase Auth (JWT, JWKS) / Supabase Storage |
| LLM | Gemini (`gemini-3.5-flash-lite`) through the OpenAI-compatible API |
| Embeddings | `gemini-embedding-001`, 768 dimensions |
| Reranker | `ms-marco-MiniLM-L-6-v2` via fastembed (ONNX) |
| Web app | Streamlit |
| Deploy | Docker, Render Blueprint, GitHub Actions CI |

## Run it locally

You need Docker Desktop. Get a free Gemini API key, or use the fake providers to run offline.

```bash
cp .env.example .env          # put your key in LLM_API_KEY
docker compose up --build
```

Open the web app at http://localhost:8501 and the API docs at http://localhost:8000/docs. Locally, login is switched off and a demo user is used.

## Run the tests

```bash
cd backend
pip install -r requirements-dev.txt
# needs a Postgres with pgvector, e.g.: docker run -p 5432:5432 -e POSTGRES_PASSWORD=postgres pgvector/pgvector:pg16
TEST_DATABASE_URL=postgresql://postgres:postgres@localhost:5432/postgres pytest
```

The tests use fake model providers, so they need no API keys. They do run against real Postgres + pgvector, executing the same SQL that runs on Supabase.

## Deploy

Follow **[docs/DEPLOY.md](docs/DEPLOY.md)**, a step-by-step guide covering Supabase, a Gemini key and Render. It can run on free tiers.

## Evaluate

In the web app, open **Quality check**, add the sample documents and run it. It asks 44 questions with known answers (facts, tables, calculations, and questions the documents can't answer) and shows the score and every miss. From a terminal: `python evaluation/run_eval.py --help`.

CI runs the same questions through the real reranker on every push and prints the retrieval scores on the run page (`retrieval-quality` job).

## Known limitations

- No OCR yet: scanned PDFs are rejected with a clear message.
- Rate limits are per process. Running several API replicas needs a shared store (Redis).
- Free hosting sleeps when idle, so the first request after a pause takes about a minute.
- Postgres full-text ranking (`ts_rank_cd`) approximates BM25 but has no corpus-level IDF.

More detail is in [docs/architecture.md](docs/architecture.md#known-limitations-and-next-steps).
