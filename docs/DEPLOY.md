# Deploy FinanceRAG (step by step, beginner friendly)

By the end you'll have two live websites:

- **Web app** (what users open): `https://financerag-web.onrender.com`
- **API** (the brain behind it): `https://financerag-api.onrender.com`

Plan for about 45 minutes the first time. Everything below has a free tier.

**You need four accounts.** Create any you don't have before starting:

| Service | What it does here | Sign up |
|---|---|---|
| GitHub | Holds your code; Render deploys from it | github.com |
| Supabase | Database, vector search, logins, file storage | supabase.com |
| Google AI Studio | The AI model (answers + embeddings) | aistudio.google.com |
| Render | Runs your API and web app on the internet | render.com (sign up *with GitHub*) |

> **Keep a notepad open.** You'll copy about 6 values from one site to another. Treat anything labelled *secret* like a password: never post it, never commit it to GitHub.

---

## Step 1: Put the code on GitHub

You already have the repo `Ameet2502/financerag` with the old version. These commands replace its contents with v2 **while keeping the history** (nothing is force-pushed).

1. Extract the `financerag-v2.zip` you downloaded, for example to `C:\Users\tapan\financerag-v2`.
2. Open **PowerShell** and run these commands one at a time:

```powershell
cd $HOME
git clone https://github.com/Ameet2502/financerag.git financerag-repo
cd financerag-repo

# delete the old files (the hidden .git folder, which holds the history, is kept)
Get-ChildItem -Force | Where-Object { $_.Name -ne ".git" } | Remove-Item -Recurse -Force

# copy the new version in (change the path if you extracted somewhere else)
Copy-Item -Recurse -Force "$HOME\financerag-v2\financerag\*" .

# check: you should see .github, backend, frontend, supabase, docs, render.yaml ...
Get-ChildItem -Force

git add -A
git commit -m "v2: production rebuild (Supabase, hosted LLM, auth, CI)"
git push
```

3. Open your repo on github.com and click the **Actions** tab. A run called **CI** should start and turn green within a few minutes. CI runs all the tests on every push.

**Checkpoint:** the CI run is green. If it's red, click it and read the first error (or paste it to Claude).

---

## Step 2: Create the Supabase project

1. Go to supabase.com, then **New project**.
   - **Name:** `financerag`
   - **Database password:** click *Generate*, then **copy it to your notepad** (you need it in Step 2.4)
   - **Region:** *South Asia (Mumbai)*
2. Wait about 2 minutes for it to finish setting up.

### 2.1 Create the tables (run the migrations)

1. In the left menu, open **SQL Editor**, then **New query**.
2. On your computer, open `supabase/migrations/20261223000000_init.sql` in Notepad, select everything (Ctrl+A), copy, paste it into the editor, and click **Run**. You should see *Success. No rows returned*.
3. Do the same with `supabase/migrations/20261223000100_storage_bucket.sql`.
4. Check: **Table Editor** should now list `documents`, `parent_chunks`, `chunks` and `query_log`. **Storage** should show a private bucket called `documents`.

> Never run `scripts/local_auth_shim.sql` on Supabase. It is only for local testing.

### 2.2 Copy the project URL and keys

Go to **Project Settings** (gear icon), then **API Keys**:

- **Publishable key** (starts `sb_publishable_`): notepad, label it `SUPABASE_PUBLISHABLE_KEY`
- **Secret key**: click *Reveal*; it starts `sb_secret_`. Notepad, label it `SUPABASE_SECRET_KEY` (**secret**)

Then go to **Project Settings**, then **Data API** (or the **Connect** button at the top), and copy:

- **Project URL** (`https://xxxx.supabase.co`): label it `SUPABASE_URL`

### 2.3 Login settings

1. Go to **Authentication**, then **Sign In / Providers**, and make sure **Email** is enabled.
2. Go to **Authentication**, then **URL Configuration**, and set **Site URL** to your web app address (`https://financerag-web.onrender.com`, or the real one from Step 4). Without this, confirmation emails link to `localhost`.

*Optional, for easy testing:* turn off **Confirm email**, so new accounts can log in without clicking an email link. Turn it back on before real users join.

### 2.4 Database connection string

1. Click **Connect** (top of the dashboard), then the **Connection String** tab.
2. Under **Method**, choose **Session pooler**. This version works from Render; the "Direct connection" does not.
3. Copy the URI. It looks like:
   `postgresql://postgres.abcd1234:[YOUR-PASSWORD]@aws-0-ap-south-1.pooler.supabase.com:5432/postgres`
4. Replace `[YOUR-PASSWORD]` (brackets included) with the database password from Step 2.
5. Notepad, label it `DATABASE_URL` (**secret**).

**Checkpoint:** your notepad has `SUPABASE_URL`, `SUPABASE_PUBLISHABLE_KEY`, `SUPABASE_SECRET_KEY` and `DATABASE_URL`.

---

## Step 3: Get a Gemini API key

1. Go to aistudio.google.com, then **Get API key**, then **Create API key**.
2. Copy it into your notepad as `LLM_API_KEY` (**secret**).

This one key is used for both answers and embeddings. The free tier is enough for testing and demos.

---

## Step 4: Deploy on Render

1. Go to render.com, click **New +**, then **Blueprint**.
2. Connect your GitHub account if asked, and pick the **financerag** repo.
3. Render reads `render.yaml` and shows two services, **financerag-api** and **financerag-web**, then asks for the values marked as secret. Fill them in:

| Key | Service | Value |
|---|---|---|
| `DATABASE_URL` | api | from notepad |
| `SUPABASE_URL` | api **and** web | from notepad |
| `SUPABASE_SECRET_KEY` | api | from notepad |
| `LLM_API_KEY` | api | from notepad |
| `CORS_ALLOWED_ORIGINS` | api | `https://financerag-web.onrender.com` |
| `SUPABASE_PUBLISHABLE_KEY` | web | from notepad |
| `BACKEND_URL` | web | `https://financerag-api.onrender.com` |

4. Click **Apply** (or **Deploy Blueprint**). The first build takes about 5 to 10 minutes, because it downloads the reranker model into the image.

> **About the free plan (0.1 CPU, 512 MB).** The built-in reranker fits in memory, but on 0.1 CPU it adds a few seconds per question, and very large PDFs can push memory close to the limit. If answers feel slow or the API restarts with *out of memory*, set `RERANKER_PROVIDER=none` on **financerag-api** (hybrid search still works, just without the second-stage rerank), or move the API to a paid plan.

> **If Render gives a service a different URL** (for example `financerag-api-x1y2.onrender.com`, which happens when the name is taken), copy the real URLs from the Render dashboard. Then go to **financerag-web**, then **Environment**, set `BACKEND_URL` to the real API URL, and do the same for `CORS_ALLOWED_ORIGINS` on the API. Click **Save, rebuild and deploy**.

**Checkpoint:** open `https://<your-api>.onrender.com/readyz` in a browser. You should see something like:

```json
{"status":"ok","database":true,"reranker":"local:Xenova/ms-marco-MiniLM-L-6-v2","web_search":false,"llm_model":"gemini-3.5-flash-lite","worker":true}
```

---

## Step 5: Use it

1. Open the web app URL.
2. Open **Create account**, sign up, and confirm the email if confirmation is on. Then log in.
3. Upload `evaluation/sample_startup_memo.pdf` and wait until it shows **✅ ready** (about 10 to 30 seconds).
4. Ask: *What is the monthly cash burn rate and runway?* The answer should show $620,000 gross, $210,000 net and about 18 months, with `[1]`-style citations. Open **Sources** to check the pages.

**Measure quality** (optional). From the repo folder on your computer (Python installed, then `pip install httpx`), log in as the user who uploaded the memo:

```powershell
python evaluation/fact_recall_eval.py --api https://<your-api>.onrender.com `
  --supabase-url https://<ref>.supabase.co --publishable-key sb_publishable_... `
  --email you@example.com --password "your-password"
```

It prints retrieval recall, answer fact recall, citation coverage and latency for the 6 golden questions.

---

## Optional extras

- **Live web results:** get a key at tavily.com. On **financerag-api**, set `WEB_SEARCH_PROVIDER=tavily` and add `TAVILY_API_KEY`. The *Include live web results* switch then works in the app.
- **Error alerts:** create a free project at sentry.io and set `SENTRY_DSN` on the API.
- **Different model:** change `LLM_MODEL`. For OpenAI, also set `LLM_BASE_URL=https://api.openai.com/v1` and `LLM_API_KEY`. Embeddings can stay on Gemini by setting `EMBEDDING_API_KEY` to your Gemini key.

## Troubleshooting

| Symptom | Likely cause, and the fix |
|---|---|
| CI red on GitHub | Click the failed step and read the first error line |
| API deploy fails: *Invalid configuration* | A required variable is empty. The log lists exactly which one |
| `/readyz` shows `"database": false` | `DATABASE_URL` is wrong. Use the **Session pooler** URI and make sure the password replaced `[YOUR-PASSWORD]` |
| *Embedding model returned N dimensions…* | `EMBEDDING_DIM` must be `768` (it matches the database) |
| Web app says the server is unreachable | Free services sleep after 15 minutes idle. Wait about a minute and refresh. Also check `BACKEND_URL` |
| Login works but every action says *unauthorized* | `SUPABASE_URL` on the API and on the web app must be the same project. Older Supabase projects that still sign tokens with the legacy JWT secret also need `SUPABASE_JWT_SECRET` on the API (Project Settings, then JWT Keys) |
| Document stuck on *queued* | Look at the API logs on Render. On errors the worker retries up to 5 times with growing waits (30 s to 4 min), then shows the error and a Retry button |
| Confirmation email opens `localhost` | Set the Site URL (Step 2.3) |
| API restarts with *out of memory* | The free plan has 512 MB. Set `RERANKER_PROVIDER=none` (or `cohere`), or upgrade the API to a paid plan |

## Costs, honestly

The free tiers are fine for a demo or portfolio project. Free Render services sleep when idle, and the free Gemini tier has rate limits. For real users, budget roughly:

- Render API on a paid plan (more CPU and RAM, no sleeping)
- Supabase Pro (more database and storage, daily backups)
- Pay-as-you-go Gemini usage, which is small per question at flash-lite prices
