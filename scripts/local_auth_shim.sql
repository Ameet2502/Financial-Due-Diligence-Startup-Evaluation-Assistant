-- Local dev / CI only. Supabase provides the `auth` schema, `auth.users`
-- and `auth.uid()`; plain Postgres does not. This shim creates minimal
-- stand-ins so the real migrations run unchanged. NEVER run on Supabase.
create schema if not exists auth;
create table if not exists auth.users (
    id    uuid primary key,
    email text
);
create or replace function auth.uid() returns uuid
language sql stable
as $$ select nullif(current_setting('request.jwt.claim.sub', true), '')::uuid $$;
do $$
begin
    if not exists (select 1 from pg_roles where rolname = 'authenticated') then
        create role authenticated nologin;
    end if;
    if not exists (select 1 from pg_roles where rolname = 'anon') then
        create role anon nologin;
    end if;
end;
$$;
-- The fixed demo user used when AUTH_DISABLED=true (local development only).
insert into auth.users (id, email)
values ('00000000-0000-0000-0000-000000000001', 'demo@localhost')
on conflict (id) do nothing;
-- Mirror Supabase's default grants (table and function access for the API
-- roles; Row Level Security and explicit revokes do the restricting), so
-- tests prove our policies hold under Supabase-like permissions.
grant usage on schema public to anon, authenticated;
create schema if not exists extensions;
grant usage on schema extensions to anon, authenticated;
alter default privileges in schema public grant all on tables to anon, authenticated;
alter default privileges in schema public grant execute on functions to anon, authenticated;
