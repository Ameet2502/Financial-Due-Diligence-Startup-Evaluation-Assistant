# Architecture and design decisions

## Components

| Component | Where it runs | Responsibility |
|---|---|---|
| Web app (`frontend/`) | Render (Docker) | Login via Supabase Auth, uploads, document status, streaming chat. Pure HTTP client: never touches the database, storage or models |
| API (`backend/`) | Render (Docker) | Verifies JWTs, validates uploads, runs the query pipeline, hosts the ingestion worker thread |
| Postgres (Supabase) | Managed | Documents, chunks with vectors and full-text indexes, job queue, audit log, the `hybrid_search()` function, Row Level Security |
| Storage (Supabase) | Managed | Private bucket for original PDFs |
| Auth (Supabase) | Managed | Sign-up and login; issues signed JWTs |
| Gemini API | Google | Embeddings (`gemini-embedding-001`, 768-d) and answers (`gemini-3.5-flash-lite`) |
| Reranker | Inside the API image | ONNX cross-encoder, no network at runtime |

## Request flows

### Upload (synchronous part, fast)

1. The JWT is verified (JWKS, cached) and the upload rate limit is checked.
2. The file is read up to the size cap, then validated: `%PDF-` magic bytes, opens cleanly, not encrypted, page limit.
3. A SHA-256 hash is computed. If this user already uploaded the same file, the existing document is returned (`duplicate: true`).
4. The file is saved to Storage at `<user_id>/<document_id>.pdf`; the user's filename is display-only.
5. A row is inserted with `status = 'pending'` and the API answers **202 Accepted**.

### Ingestion (background worker)

1. `claim_next_job` atomically takes one `pending` document whose backoff has passed, or one stuck in `processing` past its 15-minute lease, using `FOR UPDATE SKIP LOCKED`.
2. Download, then extract per-page narrative and tables (PyMuPDF), then parent-child chunking, then batched embeddings.
3. The worker renews its lease (heartbeat) between stages. Parents and children are written in **one transaction**, replacing any partial earlier attempt, and the document is marked `ready`. Every write checks that this worker still owns the job (same attempt number), so a slow worker whose lease expired can never overwrite a newer attempt.
4. Failures:
   - A bad PDF (no text, corrupt) is marked `failed` immediately, with a readable reason.
   - A transient failure (API down, rate limited) goes back to `pending` after an exponential backoff (30 s, 60 s, 120 s, 240 s), and is marked `failed` after 5 attempts. The user can click **Retry**.

### Question

1. **Rewrite:** if there is chat history, the LLM turns the follow-up into a standalone question.
2. **Embed** the question with the `RETRIEVAL_QUERY` task type.
3. **`hybrid_search()`** runs inside Postgres:
   - the top 40 by cosine distance (HNSW),
   - the top 40 by full-text rank on an OR-query of the question's terms,
   - weighted RRF `0.6/(60+dense_rank) + 0.4/(60+keyword_rank)`, keeping the top 20.
   - Everything is filtered by `user_id` and optionally by selected documents.
4. **Rerank** the 20 with the cross-encoder and keep the top 5.
5. **Build the context:** expand to parents, deduplicate parents, add sources until `MAX_CONTEXT_TOKENS` (6,000), and trim the last one.
6. **Web** (optional): Tavily results are appended as further numbered sources marked WEB.
7. **No sources?** If no chunk matches at all (no documents ready, or nothing in the selected documents), the answer is a fixed message and the LLM is not called. When chunks are found but don't contain the answer, the system prompt makes the model say so instead of guessing. There is no similarity threshold yet, so an unrelated question still reaches the model.
8. **Generate** with a grounded, cite-everything system prompt and stream the tokens over SSE.
9. **Audit:** write the question, the rewritten question, the answer, the sources (without text), per-stage timings, the model and the status to `query_log`.

## Design decisions (and the alternatives considered)

**Supabase Postgres + pgvector instead of a separate vector DB (v1 used Qdrant).**
One managed service holds vectors, keyword indexes, metadata, the job queue and the audit log, so there is a single source of truth, transactional writes and one bill. pgvector's HNSW index serves this scale (thousands to low millions of chunks per tenant) comfortably. A dedicated vector DB becomes worth it at much larger scale, or when you need features like built-in multi-vector search.

**Hybrid search inside SQL instead of an in-process BM25 index.**
v1 kept BM25 in a pickle file in the API's memory. That breaks with more than one replica, and it has to be rebuilt on every upload. Postgres full-text search is indexed (GIN), shared and transactional. RRF in SQL avoids moving 40 candidates to Python just to fuse them. Trade-off: `ts_rank_cd` lacks BM25's corpus-level IDF. A BM25 extension, or reranking, compensates.

**Keyword query as OR of terms.**
`websearch_to_tsquery` ANDs every word, so a natural question rarely matches anything. ORing the terms lets partial matches rank by how many terms they contain. Only `[a-z0-9]` terms are kept, which makes tsquery injection impossible.

**Child chunks of about 350 tokens that never cross pages.**
This fixes two v1 bugs. The reranker's 512-token window used to truncate 1,000-token children; now the question plus the chunk fits. And citations used to be approximate; now every hit has an exact page. Parents of about 1,500 tokens carry page ranges.

**The `documents` table as the job queue (`SKIP LOCKED`) instead of Celery/Redis.**
There is no extra infrastructure, jobs survive restarts and free-tier sleeps, and multiple workers are safe. At high throughput, a dedicated queue would add priorities, fan-out and backpressure.

**Worker thread inside the API process.**
Free hosting allows one service per app tier. The same code runs standalone (`python -m app.services.worker`) as a separate Render background worker, so ingestion can scale independently.

**Hosted LLM through the OpenAI-compatible protocol.**
Moving from local Ollama removes the GPU requirement and the multi-minute CPU generation. One client works with Gemini, OpenAI, Groq, OpenRouter or self-hosted Ollama. Trade-off: document text is sent to the model provider, so use a provider tier that does not train on API data, and tell users.

**ONNX reranker baked into the image.**
There is no PyTorch (smaller image, about 150 MB extra RAM instead of about 2 GB) and no runtime download. If it fails to load, the API degrades to RRF order and reports that on `/readyz` instead of crashing.

**JWT verification via JWKS.**
Tokens are verified offline against Supabase's public keys, with no network call per request. Legacy HS256 projects are also supported. Issuer, audience, expiry and `role = authenticated` are all checked.

**Endpoints are sync `def`.**
They do blocking I/O, so FastAPI runs them in its thread pool. v1 declared `async def` and blocked the event loop, which meant one user at a time.

## Data model

```
auth.users 1 ── * documents 1 ── * parent_chunks 1 ── * chunks (embedding vector(768), fts tsvector)
auth.users 1 ── * query_log
```

Deleting a document cascades to its chunks, and the API also deletes the stored file. Deleting a user in Supabase cascades to everything they own.

## What changed from v1

| v1 (local prototype) | v2 (deployable) |
|---|---|
| Single user, no login | Supabase Auth; per-user isolation in the API and by RLS |
| Ollama llama3 on local CPU (minutes per answer) | Hosted Gemini via the OpenAI-compatible API (seconds) |
| Qdrant + BM25 pickle in memory | Postgres: pgvector + full-text + RRF in one SQL function |
| Ingestion blocked the upload request | 202 + background worker with retries, leases and status |
| 1,000-token children, truncated by the 512-token reranker | 350-token, page-exact children |
| Up to 20k tokens of context could overflow the model | Deduplicated parents under a 6k-token budget |
| No follow-ups | History plus question rewriting |
| `async` endpoints blocking the event loop | Thread-pool endpoints, streaming SSE |
| Extension-only upload check, no size limit | Magic bytes, size, page and encryption checks; dedup by hash |
| Duplicate uploads re-indexed | SHA-256 dedup per user |
| Phoenix tracing half-working | JSON logs with request ids, audit table with stage timings, Sentry hook |
| 12 tests, in-memory Qdrant | 50 tests on real Postgres + pgvector, CI, fact-recall evaluation |

## Known limitations and next steps

1. **OCR** for scanned PDFs, for example a vision model on page images.
2. **Structured extraction** of financial tables into typed rows, so numeric questions are answered by SQL, plus a calculator tool for arithmetic.
3. **A shared rate limiter** (Redis) and a separate worker service once there is more than one API replica.
4. **Evaluation at scale:** a 50+ question golden set across real filings, tracked in CI.
5. **Due-diligence scorecard:** run a standard question set per document and flag red flags such as runway under 12 months or customer concentration above 40%.
6. **Tenancy for teams:** organisations and shared deal rooms, so far only per-user ownership.
7. **Relevance threshold:** skip the model when even the best reranked chunk scores below a calibrated cut-off.
8. **Rate-limit-aware embedding:** honour `Retry-After` and pace batches for very large filings on free API tiers.
