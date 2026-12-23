# Security model

## Secrets

| Secret | Lives in | Never in |
|---|---|---|
| `SUPABASE_SECRET_KEY` (bypasses RLS) | API environment on Render | Frontend, GitHub, logs |
| `DATABASE_URL` (includes DB password) | API environment | Frontend, GitHub, logs |
| `LLM_API_KEY`, `COHERE_API_KEY`, `TAVILY_API_KEY` | API environment | Frontend, GitHub |
| `SUPABASE_PUBLISHABLE_KEY` | Web app environment | (safe to expose by design) |

- Settings are `SecretStr`, so they are masked if printed. Logs never include tokens, keys or document text.
- `.env` is git-ignored, and `.env.example` contains no values.
- **Rotation:** create a new key in the provider's dashboard, update it in Render (which redeploys), then revoke the old one.

## Authentication

- Users log in with Supabase Auth. The API receives only the resulting JWT, never passwords.
- The API verifies every request:
  - the signature, via the JWKS public keys (or the legacy HS256 secret),
  - `exp`, with 30 seconds of leeway,
  - `aud = authenticated`,
  - `iss = <SUPABASE_URL>/auth/v1`,
  - `role = authenticated`.
- `AUTH_DISABLED` exists only for local development and **cannot** be enabled when `ENVIRONMENT=production`; startup fails.

## Authorization and isolation

- Every query in `app/db/repository.py` filters by the authenticated `user_id`. Another user's document id returns 404, never 403, so ids are not confirmed to exist.
- **Row Level Security** is enabled on every table. Through Supabase's public Data API a signed-in user can only *read* their own rows and can write nothing. Tests prove this under Supabase-like grants.
- `hybrid_search()` takes a user id parameter, so `EXECUTE` is revoked from `anon` and `authenticated`. Only the backend's database role can call it. This is tested too.
- Storage is a private bucket, accessed only by the backend. The paths are server-generated.

## Input handling

- **Uploads:**
  - size cap enforced while reading,
  - `%PDF-` magic bytes,
  - must open cleanly,
  - encrypted PDFs rejected,
  - page cap,
  - per-user upload rate limit,
  - display filename sanitized.
- **Questions:** length limits, history length limits, `top_k` bounds, per-user query rate limit.
- **SQL:** all queries are parameterized. The full-text query only contains `[a-z0-9]` terms.
- **Prompt injection:** document and web text is wrapped as untrusted `<source>` data, and the system prompt tells the model to ignore instructions found inside sources. This reduces risk but cannot eliminate it, so answers are always cited for human verification.

## Transport and headers

- HTTPS is terminated by Render. CORS is limited to the web app's origin.
- Responses carry `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer` and `X-Request-ID`.
- Containers run as a non-root user.

## Data handling and privacy

- Document text is sent to the configured LLM and embedding providers. Use API tiers that do not train on your data, and disclose the providers to users.
- Deleting a document removes the file, all its chunks and its embeddings.
- Deleting a user in Supabase removes all their database rows (documents, chunks, query log) by cascade. Their files in the Storage bucket (folder `<user_id>/`) are **not** removed automatically; delete that folder in Supabase Storage as well.
- The `query_log` keeps questions and answers for audit until the user is deleted.

## Reporting

If you find a vulnerability, email the maintainer rather than opening a public issue.
