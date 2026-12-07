# Quotas, limits and per-instance state

Created §98 (2026-12-07, audit findings N-24 / F-37 / N-22).
This is the one place that says, in numbers, what the free
tiers allow and what breaks first. Nothing here is a guess
from the code: numbers taken from a provider page are cited;
numbers taken from the tree are cited to the file; anything
that could not be verified is marked **unverified**.

## 1. Supabase free tier (project `documind`, eu-west-1)

Sources: Supabase pricing page (https://supabase.com/pricing —
the page render fetched 2026-12-07 returned the FAQ, not the
limits table, so the figures below are **not verified against
the live table render**; they are consistent across seven
independent secondary sources checked the same day —
jetadmin.io, dev.to, cloudzero.com, thenanosoft.com,
fastero.com, browsehosting.com, wowsql.com — all reading the
same Supabase pricing page, July–November 2026). Re-check
against https://supabase.com/pricing before quoting a number
to anyone.

| Resource | Free limit | What it means for DocuMind |
|---|---|---|
| Active projects | 2 per organisation | `documind` is one of two; a second project (staging) is possible, a third is not |
| Database size | 500 MB per project | `supabase_schema.sql` header already notes ~5,000 × 10 MB PDFs to matter; chunks are ~2 KB/row. Current library is far under — **unverified** (no live size reading in the tree) |
| File storage | 1 GB (50 MB max per file) | Bucket `documind-uploads`; uploads are capped 10 MB by the app, so the per-file limit never binds |
| Egress | 5 GB uncached + 5 GB cached / month | Library reads + chat sync; small today, the binding constraint if the library grows |
| Monthly active users | 50,000 | Auth MAUs; irrelevant at current scale |
| Edge Function invocations | 500,000 / month | Not used (no Edge Functions in the tree) |
| Realtime | 200 concurrent connections, 2M messages / month | Not used |
| Compute | Shared CPU, 0.5 GB RAM (Nano); 60 direct / 200 pooled connections | Keep queries paged (`_PAGE = 500` in `supabase_store.py`); a single un-paged list is the only realistic way to hit this |
| Backups | **None** (automatic backups are Pro+) | See `docs/disaster-recovery.md` — there is no point-in-time restore on Free |
| Log retention | 1 day | Auth/DB logs older than a day are gone; the §98 `audit_events` table is the durable replacement for app-level events |
| Pausing | **Projects pause after 7 days of inactivity** | A paused project answers nothing until resumed from the dashboard — the first thing to check when "Supabase is down" and nothing else changed |

What to watch (no meter exists in the tree — check the
Supabase dashboard → Usage): database size (500 MB) first,
then storage (1 GB), then egress (5 GB). There is no
in-app usage counter; adding one is a later round, not §98.

## 2. LLM / voice / search budgets (already in the tree)

These are the numbers the code already enforces or assumes;
they are repeated here so nobody has to grep for them.

| Budget | Number | Source in the tree |
|---|---|---|
| Groq text (Qwen `qwen/qwen3.8-27b`) | 30 RPM / 1,000 RPD / 8K TPM / 200K TPD (free tier, live-read 2026-12-06) | `MEMORY.md`; `problem1_rag/llm.py:208-240` |
| Groq hidden output cap | **1,000 output-tokens/min** — the live bottleneck, not the advertised RPM | `MEMORY.md`; `problem1_rag/llm.py:28-36`; live 429s 2026-12-07 (`OTPM: Limit 1000, Used 992, Requested 75`) |
| Groq TPD, observed | **199,769 / 200,000 spent on 2026-12-07** — the day's quota was effectively gone by ~14:30 EET | `MEMORY.md` (§97 live verify) |
| Groq failover model (`openai/gpt-oss-120b`) | Same Groq endpoint + key — falls with Groq (N-01) | `problem1_rag/llm.py:165-238` |
| Groq ASR (`whisper-large-v3-turbo`) | Groq STT; fallback local faster-whisper `small` | `problem1_rag/llm.py`, `problem2_audio/asr.py` |
| Orpheus TTS | 100 req/day per model (live-read Groq console 2026-12-06); 10 RPM; 1.2K TPM; 3.6K TPD; wav only; 200 chars/request | `problem1_rag/orpheus_budget.py`; `DEPLOY.md` §2 |
| Orpheus in-app budget | **80/day per model** (safety margin under the 100 cap; env `DOCUMIND_ORPHEUS_DAILY_LIMIT`, 0 disables) | `problem1_rag/orpheus_budget.py` |
| Orpheus per-user budget | **20/day per model per user** (default; one long audio overview is up to ~16 requests) — **dashboard-editable, no redeploy** (see below) | `problem1_rag/orpheus_budget.py`; `supabase_schema_99_orpheus_quota.sql` (§99, N-23) |
| Gemini grounding (`gemini-3.5-flash-lite`) | 500 req/day (count limit, not rate) — died ~12:31–12:33 on 2026-12-06 after working 12:27; ~19 h wait | `docs/decisions.md:1152` (N-37) |
| Search chain | Serper → Tavily → Exa → Firecrawl → SearXNG, no cost budget, no cache | `problem3_agent/search.py:49-55` (N-38) |
| Multiple Groq keys | **DECLINED** — Groq AUP forbids multi-account limit circumvention; risk is termination of all keys | `MEMORY.md` |

### Changing the per-user Orpheus limit — dashboard, no redeploy (§99, N-23)

The per-user limit lives in the **`orpheus_quota_limits`** table (one row per model: columns `model`, `daily_limit`, `updated_at`), not in code. To change it:

1. Supabase dashboard → project `documind` → **Table Editor** → table **`orpheus_quota_limits`**.
2. Find the row for the model (`canopylabs/orpheus-v1-english` or `canopylabs/orpheus-arabic-saudi`) and edit **`daily_limit`** to the new number. A model with **no row** falls back to the 20/day default; a row with `daily_limit = 0` blocks that model for every user (an admin off-switch, not "unlimited").
3. To add a limit for a new model, insert a row with that model's exact name in `model` and the limit in `daily_limit`. To restore the default for a model, either set its row back to 20 or delete the row.
4. **No code change, no redeploy, no new migration.** The `orpheus_consume` RPC reads the table on every call, so the new limit applies to the very next voice request. (One lag: the app caches the last-seen limit for at most 5 minutes for its local pre-check — the RPC itself is always authoritative, and a stale cached limit never refuses a call, it just asks the RPC.)
5. Verify the change took effect with the SQL Editor: `select * from orpheus_consume('canopylabs/orpheus-v1-english', 0, 'smoke-user');` — the returned `daily_limit` must be the new value. (The `0` reads without consuming.)

Until the §99 migration runs live (`MIGRATIONS.md` §1 row 20, AFTER the §96 file), the dashboard table does not exist and the in-memory cap rules instead: env `DOCUMIND_ORPHEUS_PER_USER_DAILY_LIMIT`, default 20 — that env var is only the fallback, it does not override the table once the migration is live.

## 3. Vercel Hobby: the 60-second cap (N-22)

Vercel Hobby caps a serverless request at **~60 s** and the
platform kills anything past it. There is **no `vercel.json`
in the repo**, so no `maxDuration` is pinned anywhere — the
deployment uses the dashboard defaults (`DEPLOY.md` §1).
No upgrade is possible: the user has no payment cards at
all (`MEMORY.md`), so every paid tier is blocked and the
design rule is "fit in 60 s or split into async jobs".

Per-path budgets, audited 2026-12-07 (§98) against the code:

| Path | Budget in code | Under 60 s? |
|---|---|---|
| `POST /qa/ask` | One 45 s deadline (`_QA_REQUEST_BUDGET_S = 45.0`, `problem1_rag/app.py:66`); per-call `timeout_s` shrinks against it, `max_attempts=1` | Yes |
| Agent free turns | One 50 s turn deadline (`_FREE_TURN_BUDGET_S`, `problem3_agent/agent.py:4780`) | Yes |
| Agent `handle_message` | One 55 s per-turn deadline (`problem3_agent/agent.py:6871-6882`) | Yes |
| Deep research | One 45 s deadline (plan 15 s, synthesis 25 s) | Yes |
| Audio overview | Script ≤15 s + synthesis ≤40 s = ≤55 s; short-text TTS 10 s | Yes |
| Flashcards / notebooks / memory calls | 15–25 s, one attempt | Yes |
| **Agent slip-repair (F-03)** | **One shared 55 s turn deadline (`problem3_agent/agent.py`, §98 F-03) — the repair reuses the turn's deadline instead of minting a fresh 55 s window** | **Yes** |

The F-03 path used to exceed the cap (~110 s: a fresh 55 s repair window after the turn's own 55 s) and is fixed in §98 by the RAG worker — one shared deadline covering the whole turn. All per-path budgets now fit the 60 s cap; the residual is the in-call chain walk inside `chat_with_reasoning`, bounded per provider rather than by an overall deadline (N-13, partially fixed — see `hidden_files/section98-rag.md`).

## 4. Per-instance vs durable state inventory (F-37)

Vercel is stateless and multi-instance: anything an instance
keeps in memory or in `/tmp` is lost on redeploy or instance
recycle, and another instance never sees it. What is lost,
and what it costs:

| State | Where it lives | Lost on redeploy / recycle? | What it costs | Durable fix |
|---|---|---|---|---|
| Orpheus per-day counter | In-memory dict (`problem1_rag/orpheus_budget.py:44-56`) | **Yes** — a second instance can spend 80 more over the 100/day cap; a cold start resets the count | Overspend of the Groq Orpheus quota; later voice replies fail honestly with "budget used up" | §96 migration `supabase_schema_96_orpheus_budget.sql` — **NOT RUN live** (N-10, deferred by decision). Until it runs, the counter is per-instance |
| Orpheus per-user counter | In-memory dict (`problem1_rag/orpheus_budget.py`, per-user counts) + dashboard-editable `orpheus_quota_limits` once live | **Yes, while the §99 migration is unrun** — the in-memory per-user cap resets on cold start, like the global one | One heavy user can spend past 20/day on a fresh instance until the global 80 cap binds | §99 migration `supabase_schema_99_orpheus_quota.sql` — **NOT RUN live** (N-23). Until it runs, the cap is the env/default 20 in memory; once live, the per-user count is durable in `orpheus_user_daily_usage` and the limit is the dashboard table (change it without a redeploy — see §2 above) |
| Notebook overview cache | In-memory dict, max 200 entries (`problem1_rag/notebooks.py:522-548, 933-942`) | **Yes** | One extra LLM call (~30 s live) to regenerate; never a stale summary (the key is the doc fingerprint) | None needed — regeneration is the fix |
| LangGraph checkpointer (tutor/quiz state) | `/tmp` SQLite (`problem3_agent/agent.py:111, 256-261`; `sessions/checkpoints.db` locally) | **Yes** — per-container; turns bouncing between instances can rewind state | A quiz started on one instance is gone on the next; a bare "a" answer comes back "no active quiz" | §88 migration `supabase_schema_88_tutor_sessions.sql` — **NOT RUN live** (F-04). The code already restores from Supabase when the local checkpointer is empty (`agent.py:313-360`), fail-open |
| Tutor session documents (uploaded PDFs) | In-memory dict, max 100 sessions (`problem3_agent/session_docs.py:31-40`); chunked-upload parts max 20 sessions, 1 h TTL (`:38-41`) | **Yes** | An uploaded PDF vanishes; the tutor loses its grounding source mid-session | None in the tree — a durable fix would need the §88 table or Supabase Storage; recorded, not built |
| Auth verification cache | In-memory dict, 60 s TTL, max 1,000 entries, LRU (`problem1_rag/auth.py:34-36`) | **Yes** | One extra GoTrue round-trip per token; a revoked token stays valid up to 60 s per instance (N-20, accepted explicitly) | None needed — the window is documented and accepted |
| Chat-sync watermarks | In-memory dict, per user (`problem1_rag/supabase_store.py:212-230`) | **Yes** | The next sync re-fetches from epoch (fail-open); a slow first sync after a cold start, no data loss | None needed — the watermark is an optimisation, not state |
| `_EXPLAIN_CACHE` | In-memory dict, max 50 entries (`problem3_agent/agent.py:99-100`) | **Yes** | Recompute of an explanation; no user-visible loss | None needed |
| Uploads / voiceprints / audio jobs | `uploads/`, `problem2_audio/job_store`, `problem2_audio/voiceprints` (disk) | **Yes on Vercel** (ephemeral); persist on Railway only with an attached volume | Local files lost on redeploy; the durable copies are the Supabase rows (documents, chunks, chat sessions) | Railway volume (`DEPLOY.md`, "Deploy on Railway") or Supabase Storage (already the durable path for library files) |

Cross-references (not duplicated here): the durable fixes
themselves belong to siblings — F-04 / §88 migration and
N-10 / §96 Orpheus counter. The rule for new features: **if
it must survive a redeploy, it goes in Supabase, not in
memory and not in `/tmp`.**

## 5. App-level caps already in the code

| Cap | Value | Where |
|---|---|---|
| Messages per chat session | 200 | `problem1_rag/chat_sync.py: MAX_SESSION_MESSAGES` |
| Chars per message | 20,000 | `problem1_rag/chat_sync.py: MAX_MESSAGE_CHARS` |
| Message metadata (excl. thinking/audio) | 4 KB serialized | `problem1_rag/chat_sync.py: MAX_METADATA_BYTES` |
| Sessions listed by default / max | 100 / 200 | `problem1_rag/chat_sync.py: DEFAULT_LIST_LIMIT / MAX_LIST_LIMIT` |
| Memories per user | 100 facts | `problem1_rag/memory.py: MAX_MEMORIES` (RPC enforces) |
| Session documents (tutor) | 100 sessions; 20 unfinished chunked uploads; 1 h TTL | `problem3_agent/session_docs.py` — verified §98 (N-26) |
| Uploads | `.pdf/.txt` 10 MB; `.wav/.mp3` 25 MB, 10 min | `problem1_rag/app.py`, `problem2_audio/app.py` |
| Library documents per user | **No cap** (N-25, open) | — |
| Soft-deleted chats restorable | 30 days | `supabase_schema_91_chat_soft_delete.sql` |
