-- FinanceRAG schema: documents, parent chunks, searchable child chunks,
-- query audit log, and the hybrid search function.
--
-- Runs unchanged on Supabase (SQL editor, `supabase db push`, or the
-- Supabase MCP) and on plain Postgres 16 + pgvector (local dev and CI,
-- after scripts/local_auth_shim.sql creates the `auth` schema Supabase
-- normally provides).
--
-- Embedding size is fixed at 768 here and in EMBEDDING_DIM. Changing the
-- embedding model to a different size means a new migration.

create schema if not exists extensions;
create extension if not exists vector with schema extensions;
create extension if not exists pgcrypto with schema extensions;

-- ---------------------------------------------------------------------------
-- documents: one row per uploaded PDF, also the ingestion job queue
-- ---------------------------------------------------------------------------
create table if not exists public.documents (
    id            uuid primary key default extensions.gen_random_uuid(),
    user_id       uuid not null references auth.users (id) on delete cascade,
    filename      text not null check (char_length(filename) between 1 and 255),
    storage_path  text not null,
    sha256        text not null check (char_length(sha256) = 64),
    size_bytes    integer not null check (size_bytes > 0),
    page_count    integer,
    status        text not null default 'pending'
                  check (status in ('pending', 'processing', 'ready', 'failed')),
    error         text,
    attempts      integer not null default 0,
    locked_at     timestamptz,
    available_at  timestamptz not null default now(),  -- retry backoff: not claimable before this
    num_parents   integer not null default 0,
    num_chunks    integer not null default 0,
    num_tables    integer not null default 0,
    created_at    timestamptz not null default now(),
    updated_at    timestamptz not null default now(),
    -- the same file uploaded twice by one user is stored once
    unique (user_id, sha256)
);

create index if not exists documents_user_idx on public.documents (user_id, created_at desc);
-- the worker polls this partial index for jobs to claim
create index if not exists documents_queue_idx on public.documents (created_at)
    where status in ('pending', 'processing');

-- ---------------------------------------------------------------------------
-- parent_chunks: large sections handed to the LLM as context
-- ---------------------------------------------------------------------------
create table if not exists public.parent_chunks (
    id            uuid primary key default extensions.gen_random_uuid(),
    document_id   uuid not null references public.documents (id) on delete cascade,
    user_id       uuid not null references auth.users (id) on delete cascade,
    content       text not null,
    content_type  text not null check (content_type in ('narrative', 'table')),
    page_start    integer not null,
    page_end      integer not null,
    token_count   integer not null,
    created_at    timestamptz not null default now(),
    check (page_end >= page_start)
);

create index if not exists parent_chunks_document_idx on public.parent_chunks (document_id);

-- ---------------------------------------------------------------------------
-- chunks: small pieces that are embedded and keyword-indexed for search
-- ---------------------------------------------------------------------------
create table if not exists public.chunks (
    id            uuid primary key default extensions.gen_random_uuid(),
    document_id   uuid not null references public.documents (id) on delete cascade,
    parent_id     uuid not null references public.parent_chunks (id) on delete cascade,
    user_id       uuid not null references auth.users (id) on delete cascade,
    content       text not null,
    content_type  text not null check (content_type in ('narrative', 'table')),
    page_start    integer not null,
    page_end      integer not null,
    token_count   integer not null,
    embedding     extensions.vector(768) not null,
    fts           tsvector generated always as (to_tsvector('english', content)) stored,
    created_at    timestamptz not null default now()
);

create index if not exists chunks_user_idx on public.chunks (user_id);
create index if not exists chunks_document_idx on public.chunks (document_id);
create index if not exists chunks_fts_idx on public.chunks using gin (fts);
create index if not exists chunks_embedding_idx on public.chunks
    using hnsw (embedding extensions.vector_cosine_ops);

-- ---------------------------------------------------------------------------
-- query_log: audit trail of every answer (question, sources, timings)
-- ---------------------------------------------------------------------------
create table if not exists public.query_log (
    id            uuid primary key default extensions.gen_random_uuid(),
    user_id       uuid not null references auth.users (id) on delete cascade,
    question      text not null,
    rewritten     text,
    answer        text,
    sources       jsonb not null default '[]'::jsonb,
    timings_ms    jsonb not null default '{}'::jsonb,
    used_web      boolean not null default false,
    model         text,
    status        text not null default 'ok' check (status in ('ok', 'error', 'no_context')),
    created_at    timestamptz not null default now()
);

create index if not exists query_log_user_idx on public.query_log (user_id, created_at desc);

-- ---------------------------------------------------------------------------
-- updated_at maintenance
-- ---------------------------------------------------------------------------
create or replace function public.touch_updated_at()
returns trigger
language plpgsql
set search_path = ''
as $$
begin
    new.updated_at := now();
    return new;
end;
$$;

drop trigger if exists documents_touch_updated_at on public.documents;
create trigger documents_touch_updated_at
    before update on public.documents
    for each row execute function public.touch_updated_at();

-- ---------------------------------------------------------------------------
-- Row Level Security
--
-- The backend connects with the database owner role and always filters by
-- user_id itself. RLS is defence in depth: if anyone talks to these tables
-- through Supabase's public Data API with a user's token, they can read
-- only their own rows and can write nothing (all writes go through the
-- backend, which validates and processes them).
-- ---------------------------------------------------------------------------
alter table public.documents     enable row level security;
alter table public.parent_chunks enable row level security;
alter table public.chunks        enable row level security;
alter table public.query_log     enable row level security;

drop policy if exists "own documents readable" on public.documents;
create policy "own documents readable" on public.documents
    for select to authenticated using ((select auth.uid()) = user_id);

drop policy if exists "own parents readable" on public.parent_chunks;
create policy "own parents readable" on public.parent_chunks
    for select to authenticated using ((select auth.uid()) = user_id);

drop policy if exists "own chunks readable" on public.chunks;
create policy "own chunks readable" on public.chunks
    for select to authenticated using ((select auth.uid()) = user_id);

drop policy if exists "own queries readable" on public.query_log;
create policy "own queries readable" on public.query_log
    for select to authenticated using ((select auth.uid()) = user_id);

-- ---------------------------------------------------------------------------
-- hybrid_search: dense (pgvector cosine) + keyword (Postgres full-text)
-- fused with weighted Reciprocal Rank Fusion, entirely inside the database.
--
--   score = semantic_weight / (rrf_k + dense_rank)
--         + keyword_weight  / (rrf_k + keyword_rank)
--
-- The keyword query is an OR of the question's terms (built by the backend),
-- so long natural-language questions still match partially, like BM25.
--
-- SECURITY: the function takes p_user_id as an argument, so it must never be
-- callable by end users through the Data API (they could pass someone
-- else's id). Execute is revoked from anon/authenticated below; only the
-- backend's database role can call it.
-- ---------------------------------------------------------------------------
create or replace function public.hybrid_search(
    p_user_id        uuid,
    p_query_embedding extensions.vector(768),
    p_keyword_query  text,
    p_match_count    integer default 20,
    p_document_ids   uuid[] default null,
    p_semantic_weight double precision default 0.6,
    p_keyword_weight double precision default 0.4,
    p_rrf_k          integer default 60
)
returns table (
    chunk_id      uuid,
    parent_id     uuid,
    document_id   uuid,
    filename      text,
    content       text,
    content_type  text,
    page_start    integer,
    page_end      integer,
    dense_rank    bigint,
    keyword_rank  bigint,
    rrf_score     double precision
)
language plpgsql
stable
set search_path = public, extensions
as $$
declare
    candidate_pool integer := greatest(p_match_count, 1) * 2;
begin
    -- pgvector >= 0.8: keep scanning the HNSW graph until enough rows pass
    -- the user_id filter (otherwise a filtered ANN search can return too few
    -- rows). Older pgvector versions reject the setting, so it is optional.
    begin
        perform set_config('hnsw.iterative_scan', 'relaxed_order', true);
    exception when others then
        null;
    end;

    return query
    with semantic as (
        select c.id,
               row_number() over (order by c.embedding <=> p_query_embedding) as rank_ix
        from public.chunks c
        where c.user_id = p_user_id
          and (p_document_ids is null or c.document_id = any (p_document_ids))
        order by c.embedding <=> p_query_embedding
        limit candidate_pool
    ),
    keyword as (
        select c.id,
               row_number() over (
                   order by ts_rank_cd(c.fts, to_tsquery('english', p_keyword_query)) desc
               ) as rank_ix
        from public.chunks c
        where p_keyword_query is not null
          and p_keyword_query <> ''
          and c.user_id = p_user_id
          and (p_document_ids is null or c.document_id = any (p_document_ids))
          and c.fts @@ to_tsquery('english', p_keyword_query)
        order by ts_rank_cd(c.fts, to_tsquery('english', p_keyword_query)) desc
        limit candidate_pool
    ),
    fused as (
        select coalesce(s.id, k.id) as id,
               s.rank_ix as d_rank,
               k.rank_ix as k_rank,
               coalesce(p_semantic_weight / (p_rrf_k + s.rank_ix), 0.0)
             + coalesce(p_keyword_weight  / (p_rrf_k + k.rank_ix), 0.0) as score
        from semantic s
        full outer join keyword k on s.id = k.id
    )
    select c.id, c.parent_id, c.document_id, d.filename, c.content, c.content_type,
           c.page_start, c.page_end, f.d_rank, f.k_rank, f.score
    from fused f
    join public.chunks c on c.id = f.id
    join public.documents d on d.id = c.document_id
    order by f.score desc, c.id
    limit p_match_count;
end;
$$;

revoke all on function public.hybrid_search(
    uuid, extensions.vector, text, integer, uuid[], double precision, double precision, integer
) from public;

do $$
begin
    if exists (select 1 from pg_roles where rolname = 'anon') then
        execute 'revoke all on function public.hybrid_search(uuid, extensions.vector, text, integer, uuid[], double precision, double precision, integer) from anon';
    end if;
    if exists (select 1 from pg_roles where rolname = 'authenticated') then
        execute 'revoke all on function public.hybrid_search(uuid, extensions.vector, text, integer, uuid[], double precision, double precision, integer) from authenticated';
    end if;
end;
$$;
