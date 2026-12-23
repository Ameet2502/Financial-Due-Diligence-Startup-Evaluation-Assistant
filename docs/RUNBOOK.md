# Operations runbook

## Health

| Check | Meaning |
|---|---|
| `GET /healthz` = 200 | The process is alive (Render's health check; failing it restarts the container) |
| `GET /readyz` = 200 | The database is reachable. The body also shows which reranker loaded, whether web search is on, the LLM model and the worker |
| `GET /readyz` = 503 | The database is unreachable. Check Supabase status and `DATABASE_URL` |

## Logs

The API logs one JSON object per line on Render, under **ameet-financerag-api** then **Logs**. Useful searches:

| Search for | When |
|---|---|
| `"request_id":"<id>"` | Every line from one request. The id is in the `X-Request-ID` response header |
| `"msg":"document processing failed"` | Ingestion errors. `permanent: true` means a bad file |
| `"msg":"query answered"` | Per-question `timings_ms` (embed / search / rerank / generate) |
| `"level":"ERROR"` | Everything that needs attention |

## Useful SQL (Supabase, then SQL Editor)

```sql
-- Ingestion queue health
select status, count(*), max(updated_at) from documents group by status;

-- Recent failures and why
select filename, attempts, error, updated_at from documents
where status = 'failed' order by updated_at desc limit 20;

-- Latency over the last day (p50 / p95, in ms)
select percentile_cont(0.5) within group (order by (timings_ms->>'total')::float) as p50,
       percentile_cont(0.95) within group (order by (timings_ms->>'total')::float) as p95,
       count(*) as questions
from query_log where created_at > now() - interval '1 day';

-- Questions that found nothing (content gaps or retrieval misses)
select question, created_at from query_log where status = 'no_context' order by created_at desc limit 20;

-- Re-queue every failed document (for example after fixing an API key)
update documents set status = 'pending', attempts = 0, error = null, available_at = now()
where status = 'failed';
```

## Common incidents

| Symptom | Check | Fix |
|---|---|---|
| All answers fail with `upstream_error` | Logs for `llm call failed` | The Gemini key is invalid or has hit its quota. Replace `LLM_API_KEY` or raise limits |
| Uploads stay `pending` | `/readyz` shows `"worker": true`? Logs for `worker loop error` | Restart the service. Check that the embedding key works |
| Many `rate_limited` (429) responses | Expected under abuse or heavy use | Tune `RATE_LIMIT_*` variables |
| Out-of-memory restarts | Render metrics | `RERANKER_PROVIDER=cohere` or `none`, or a bigger plan |
| Slow first request | The free plan sleeps after 15 minutes idle | Upgrade the plan, or accept a cold start of about 1 minute |

## Changing configuration

All settings are environment variables (see `backend/app/core/config.py`). Change them in Render under **Environment**. Saving them redeploys. Invalid combinations stop startup with a message listing every problem.

## Schema changes

Add a new file in `supabase/migrations/` (never edit an applied one). Run it in the Supabase SQL Editor, or with `supabase db push`, **before** deploying code that needs it. CI applies all migrations to a fresh database on every push, so a broken migration fails CI first.

## Scaling path

1. Upgrade the API plan (more CPU makes reranking faster).
2. Run the worker as its own Render **Background Worker** (`python -m app.services.worker`) and set `WORKER_ENABLED=false` on the API.
3. Add API replicas, then move the rate limiter to Redis.
4. Use the Supabase compute add-on, or the transaction pooler (port 6543) for many connections. The code already disables prepared statements for it.
