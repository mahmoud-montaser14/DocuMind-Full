# Disaster recovery — manual plan (no paid tier, no cards)

Created §98 (2026-12-07, audit finding N-11).
Single points of failure, stated honestly: **one Supabase
project (`documind`, eu-west-1), one Vercel Hobby deployment
(`docu-mind-full`), Groq as the primary for text AND speech**.
There is no hot standby for any of them, and there cannot be
one without cost or a payment card — the user has no cards
at all (`MEMORY.md`), so every paid tier is blocked. What
this file gives is the manual recovery plan: what to do when
each one fails, what is lost, and what cannot be fixed.

## 0. What cannot be fixed without cost/cards (read first)

- **No automatic Supabase backups on the Free tier.**
  Point-in-time restore does not exist; if the project is
  deleted or its data is corrupted, the only copy is whatever
  was exported by hand (see §1). A Pro project ($25/month)
  would give daily backups kept 7 days — blocked: no cards.
- **No second Vercel deployment as standby.** A second
  project is free to create, but keeping it warm, in sync and
  DNS-switched is manual work, and the Hobby 60 s cap applies
  to it too. The recovery path is "redeploy from the mirror"
  (§2), not failover.
- **No second Groq key.** Multiple Groq keys are DECLINED —
  Groq's AUP forbids multi-account limit circumvention and
  the risk is termination of all keys (`MEMORY.md`). When
  Groq is down or its daily quota is spent, the app falls
  back to NVIDIA → Gemini → OpenAI (§3); there is no way to
  buy more Groq headroom.
- **Free Supabase projects pause after 7 days of
  inactivity.** A paused project is not a disaster — resume
  it from the dashboard — but it looks exactly like one
  ("Supabase is down"). Check this FIRST when the app cannot
  reach Supabase and nothing else changed.

## 1. Supabase is down / data is lost

### 1a. Diagnose (5 minutes)

1. Supabase dashboard → project `documind` → is the project
   **Paused**? If yes: Resume, wait for it to come up, and
   re-check the app. That is the whole incident.
2. Dashboard → Settings → Usage: is the database at/over
   500 MB, storage over 1 GB, or egress over 5 GB? Free-tier
   overages do not bill — the project throttles or
   read-onlys. See `docs/quotas.md` §1.
3. `GET /health` on the app + the Vercel runtime logs: is
   the failure "Supabase unreachable" (network/project) or a
   403/42703 (a grant / a missing column — a migration
   problem, not an outage; see `MIGRATIONS.md` §5)?
4. Check Supabase status (https://status.supabase.com) — a
   regional eu-west-1 outage is the only case where waiting
   is the plan.

### 1b. What the app does while Supabase is down

By design it keeps working degraded, not dead: chat sync
returns empty / 503 on writes, the library answers from the
in-memory index, memory reads fail open, tutor state falls
back to the local checkpointer. **Do not "fix" this by
clearing app data or localStorage** — the local copies may
be the only copies of chats the server has not seen (the
2026-12-07 incident: 6 chats existed only in the phone's
localStorage). Nothing is deleted during an outage.

### 1c. Export (do this BEFORE you need it — monthly)

There is no scheduled export (nothing in the tree does
one). By hand, from the Supabase SQL editor, once a month
and before any risky migration:

```sql
-- Row counts, so a restore can be checked afterwards:
select 'documents' as t, count(*) from public.documents
union all select 'chunks', count(*) from public.chunks
union all select 'chat_sessions', count(*) from public.chat_sessions
union all select 'user_memories', count(*) from public.user_memories
union all select 'notebooks', count(*) from public.notebooks
union all select 'notebook_documents', count(*) from public.notebook_documents
union all select 'flashcards', count(*) from public.flashcards
union all select 'share_links', count(*) from public.share_links
union all select 'audit_events', count(*) from public.audit_events;
```

A full dump needs `pg_dump` against the project's Postgres
connection string (dashboard → Settings → Database →
Connection string, URI mode) from a machine with
PostgreSQL client tools — the working tree has no dump
script and no stored connection string, and **no key or
connection string is ever written into the repo**. Keep the
dump file in `~/workspace/` (never in the working tree that
gets pushed), and note its date in `MIGRATIONS.md` §1.
Storage objects (the `documind-uploads` bucket) are NOT in
a `pg_dump` — copy them from the dashboard → Storage, or
re-upload from the user's `uploads/` folder; the durable
copies of library files are the Storage objects, so a
database-only restore still leaves the files to re-add.

### 1d. Restore (project lost / corrupted)

1. Create a new Supabase project (Free tier allows 2 active
   projects — the lost one no longer counts once deleted).
2. Re-run the migrations in `MIGRATIONS.md` §1 order, one
   file at a time, with the §5 verification queries after
   each. **Do not skip the order warnings** (§84/§73 after
   §91 wipes contracts).
3. Restore the dump (`psql` / dashboard import), then
   re-check the row counts from §1c.
4. Re-create the Storage bucket `documind-uploads`
   (private) and re-upload the files; re-run the ingest for
   any document whose chunks are missing.
5. Update the Vercel env vars (`SUPABASE_URL`,
   `SUPABASE_SERVICE_ROLE_KEY`, `SUPABASE_ANON_KEY`) to the
   new project and redeploy (§2).
6. Every user must sign in again (Google OAuth — the
   accounts live in the old project's Auth, not in the
   dump). Their chats survive only if they were in the dump
   or in their own localStorage (restore via the
   "استعادة المحادثات" dialog).

**Honest limit:** user accounts, OAuth identities and Auth
logs cannot be restored from a database dump. A lost project
means lost accounts; the data can come back, the identities
cannot.

## 2. Vercel deployment is down / bad deploy

### 2a. Diagnose

1. Vercel dashboard → project `docu-mind-full` →
   Deployments: is the latest deployment **Ready** or
   **Failed**? A failed build means the previous deployment
   is still serving — the site is not down, it is stale.
2. If Ready but the site errors: check the runtime logs for
   the failing route, and `GET /health` (it reports
   `{"status": "ok", "llm_available": ...}`).
3. If the UI looks stale after a good deploy: hard-refresh
   with a cache-buster — `/index.html?v=NNN` (a plain `?v=`
   on `/` does NOT beat the cache).

### 2b. Roll back

Vercel keeps every deployment: dashboard → Deployments →
the previous good deployment → **Promote to Production**.
No code change, no push. Verify with the live checklist
(`docs/decisions.md` — free chat, Documents pill, tutor
quiz, voice, deep research, signed in with Google).

### 2c. Redeploy from scratch (project lost)

1. The source of truth is the working tree
   (`~/workspace/goals/aspirant-league-generative-ai-intern-assessment/files/aspirant-genai-assessment/`),
   NOT a git checkout. The git mirror is
   `~/workspace/job-applications/github-sync/DocuMind-Full/`
   and the repo is `mahmoud-montaser14/DocuMind-Full`
   (branch `main`).
2. Push procedure (full detail in the workflow skill,
   `~/workspace/custom-skills/documind-workflow/SKILL.md`):
   secret scan → `git fetch` in the mirror (check for his
   local edits to `web/index.html` first, never push over
   them) → rsync the working tree → mirror (excluding
   `.git` / `.env` / `uploads/` / `__pycache__` /
   `eval-results/` / `job_store/` / `voiceprints/` /
   `sessions/` / `*.pyc` / `.pytest_cache`) → commit as
   `mahmoud-montaser14` → push → wait for Vercel Ready →
   live-verify with a hard refresh.
3. If the Vercel project itself is gone: re-import the repo
   as a new Vercel project (dashboard defaults; no
   `vercel.json` in the repo), re-enter every env var from
   `DEPLOY.md` §2 (keys live ONLY in Vercel env vars and
   the Gemini key in the secure vault — never in `.env`,
   code or GitHub), and redeploy.
4. **Local fallback while Vercel is down:** `uvicorn
   main:app` from the working tree serves the same app on
   `http://127.0.0.1:8000` (see `DEPLOY.md`, "Run locally").
   It is single-user and local-only, but it keeps the app
   usable for a demo or a test.

### 2d. localStorage export (user-side backup)

The browser's localStorage holds the offline chat cache and
may hold chats the server never saw. Before any risky
operation (clearing site data, switching browsers, a bulk
delete), export it: open DevTools → Application →
Local Storage → the app origin → copy the keys, or run in
the console:

```js
JSON.stringify(Object.fromEntries(
  Object.entries(localStorage)))
```

Save the output to a file. **Never clear app data until the
6-chats question is settled** (the 2026-12-07 incident —
see `MEMORY.md`): clearing it destroys the only copies.

## 3. Groq is down / quota spent

The failover chain is Groq (Qwen) → Groq
(`openai/gpt-oss-120b`, same endpoint/key — falls with
Groq) → NVIDIA → Gemini → OpenAI
(`problem1_rag/llm.py`). When Groq is down entirely, the
first two hops fail together and the request reaches NVIDIA
— that is expected, not a bug. What to do:

1. Check whether it is quota or outage: a 429 with
   `OTPM: Limit 1000` is the hidden output-tokens/min cap
   (wait ~65 s and retry — the code already fails over on
   OTPM 429s); a 429 with TPD near 200,000 is the daily
   quota (spent 199,769/200,000 on 2026-12-07 — nothing to
   do until it resets at midnight UTC); a 5xx / timeout is
   an outage (the failover chain handles it).
2. ASR has its own fallback: Groq `whisper-large-v3-turbo`
   → local faster-whisper `small` (downloads ~500 MB into
   `HF_HOME` on first use per instance).
3. TTS: Orpheus (100 req/day/model, in-app budget 80) →
   gTTS by design when the budget is spent; long scripts
   need 12–16 Orpheus requests, over the 10/min cap, so
   gTTS is the honest fallback, labelled `voice_note`.
4. Search: Gemini grounding (500 req/day) → Serper →
   Tavily → Exa → Firecrawl → SearXNG.
5. **There is no monitoring/alerting on quota** (N-02):
   nothing warns before the 429s. Until a `/health`
   quota endpoint exists, the only signal is the live
   failure itself — check the Vercel logs for `429` /
   `OTPM` when voice or chat starts failing late in the
   day (UTC).

## 4. Recovery checklist (print this)

- [ ] Supabase paused? → Resume (dashboard).
- [ ] Supabase usage over a Free limit? → See quotas (§1).
- [ ] Vercel deployment Failed? → Promote the previous good one.
- [ ] UI stale? → Hard refresh `/index.html?v=NNN`.
- [ ] Groq 429? → OTPM (wait/retry) or TPD (wait for UTC midnight) or outage (failover handles it).
- [ ] Data lost? → Restore from the monthly dump (§1d); accounts cannot be restored.
- [ ] Before ANY destructive step → export localStorage (§2d) and take the §1c row counts.
- [ ] After ANY recovery → live-verify signed in with Google (email/password login is rejected live; Google is the working path) and update `MIGRATIONS.md` §1 with what ran.
