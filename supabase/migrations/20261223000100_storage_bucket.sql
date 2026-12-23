-- Private Storage bucket for uploaded PDFs. Only the backend (secret key)
-- reads and writes it; no public access and no client policies.
-- Skipped automatically on plain Postgres (local dev / CI), which has no
-- Supabase `storage` schema.
do $$
begin
    if exists (select 1 from information_schema.tables
               where table_schema = 'storage' and table_name = 'buckets') then
        insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
        values ('documents', 'documents', false, 26214400, array['application/pdf'])
        on conflict (id) do nothing;
    end if;
end;
$$;
