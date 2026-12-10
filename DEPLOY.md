# Deploying DocuMind

One FastAPI app serves all five problems plus the web UI (`web/`,
served at `GET /`). The language model is configured at runtime
through environment variables only — no key is ever baked into the
image, the UI, or the repo. The live deployment is **Vercel**
(project `docu-mind-full`, Hobby plan, no card):
https://docu-mind-full.vercel.app — that is the deployment this
file describes first. Railway is a secondary option, below.

## Deploy on Vercel (live)

### 1. The project

Import the repo (`mahmoud-montaser14/DocuMind-Full`, branch
`main`) as a Vercel project. There is no `vercel.json` in the
repo — the deployment uses the dashboard defaults: the Python
runtime installs from the root `requirements.txt` (Vercel reads
ONLY that file; the per-problem `requirements.txt` files are
for local dev / CI) and serves `main:app`. The working tree
(`~/workspace/goals/aspirant-league-generative-ai-intern-assessment/files/aspirant-genai-assessment/`)
is the source of truth, not a git checkout — the push procedure
is: secret scan → `git fetch` in the mirror (check for his
local edits to `web/index.html` first, never push over them) →
rsync the working tree → mirror → commit as
mahmoud-montaser14 → push → wait for Vercel Ready → live-verify
with a hard refresh. Full test suite green first.

### 2. Environment variables (Vercel dashboard → Settings → Environment Variables)

Keys live ONLY here (and the Gemini key in the secure vault for
local use) — never in `.env`, code, or GitHub. `.env` /
`.env.example` hold placeholder text only.

| Variable | Purpose |
| --- | --- |
| `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` | Primary text LLM. Live this is Groq (`https://api.groq.com/openai/v1`, Qwen `qwen/qwen3.8-27b`). A custom endpoint wins; without it the app falls back to `OPENAI_API_KEY` then `LLM_API_KEY` → Gemini defaults. |
| `NVIDIA_API_KEY` (+ optional `NVIDIA_MODEL`) | Failover provider 2. |
| `GEMINI_API_KEY` | Failover provider 3. |
| `OPENAI_API_KEY` | Failover provider 4. |
| `GROQ_FAILOVER_MODEL` | Groq-side failover model (`openai/gpt-oss-120b`); empty disables it. |
| `GROQ_ASR_MODEL` | Speech-to-text model (Groq `whisper-large-v3-turbo`); without Groq the app falls back to local faster-whisper `small`. |
| `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `SUPABASE_ANON_KEY` | Supabase project `documind` (eu-west-1). Accounts, library, notebooks, chat sync, flashcards all persist here. Without these the app runs local-only (writes 503, reads empty). |
| `SERPER_API_KEY`, `TAVILY_API_KEY`, `EXA_API_KEY`, `FIRECRAWL_API_KEY` | Web-search chain for deep research (Gemini grounding first, then these). Any subset works — a missing key just skips that provider. |
| `SUPADATA_API_KEY` | YouTube transcript import ("Add source" links). |
| `ORPHEUS_MODEL_AR`, `ORPHEUS_VOICE_AR`, `ORPHEUS_MODEL_EN`, `ORPHEUS_VOICE_EN` | Optional Orpheus TTS overrides. Defaults: Arabic `canopylabs/orpheus-arabic-saudi` / voice `fahad`; English `canopylabs/orpheus-v1-english` / voice `autumn`. |
| `DOCUMIND_ORPHEUS_DAILY_LIMIT` | Optional per-model per-day Orpheus budget override (default 80 of the 100/day Groq cap; 0 disables the counter). |
| `DOCUMIND_ENABLE_FORCE_ERROR` | Test hook only: `1` enables the `[force-tool-error]` hook in the agent. Off by default — never set on Vercel. |

With no LLM key at all the app still runs: every problem has a
labelled no-key fallback (extractive answers, rule-based notes
and quizzes, rule-based simplification, rule-based extraction).

### 3. The 60-second function timeout — budget every request

Vercel caps a serverless request at **~60 s** and the platform
kills anything past it, so no request may run open-ended. The
code budgets every request against a single deadline and
returns an honest "model did not answer in time" note instead
of being killed (§96, P0-2):

- `/qa/ask` generation + retry + free fallback: one 45 s
  deadline; `timeout_s` shrinks as the deadline approaches,
  `max_attempts=1`, intra-request calls pass `min_interval=0.0`
  (the 7 s per-call throttle would otherwise eat the budget).
- Agent free turns: one 50 s turn deadline; quiz/explain/plan
  JSON calls: 15 s (utility) / 25 s (content), one attempt,
  inside a 55 s per-turn deadline in `handle_message`.
- Deep research: one 45 s deadline (plan 15 s, synthesis 25 s,
  searches pass the remaining budget; past the deadline the
  template report answers).
- Audio overview: script ≤15 s + synthesis ≤40 s = ≤55 s
  (Orpheus 25 s of it, gTTS the rest); short-text TTS: 10 s.
- Flashcards / notebooks / memory calls: 15–25 s, one attempt.

When you add a new LLM call, give it a `timeout_s` /
`max_attempts=1` and a deadline to shrink against — never an
unbounded `llm.chat()` in a request path.

### 4. `/tmp` is ephemeral — nothing durable lives on disk

A Vercel instance is stateless and multi-instance: **any file
an instance writes can vanish, and another instance never sees
it.** Concretely:

- Tutor/quiz checkpoints (`src/problem3_agent/sessions`, `/tmp`
  SQLite): two instances each hold their own copy, so turns
  bouncing between instances can rewind state. The code defends
  with newer-wins restore by `updated_at` (§95) and
  persist-only-when-winner (§96, P0-1); a monotonic
  version/counter + compare-and-swap is the longer-term fix.
- Uploads (`uploads/`), voiceprints, audio jobs: local only,
  lost on redeploy. The durable copies are the Supabase rows
  (documents, chunks, chat sessions) — the server re-indexes
  saved uploads on startup where it can.
- The Orpheus per-day counter is in-memory per instance
  (§96, P1-9): each instance counts its own 80/day. The
  durable counter table (`migrations/supabase_schema_96_orpheus_budget.sql`)
  is written but NOT run — it is the follow-up.
- The faster-whisper `small` model (~500 MB) has no volume
  to persist in: on Vercel it downloads into the cache
  (`HF_HOME`, default `/tmp`) on first use per instance, or
  the Groq ASR path is used instead. Do not rely on a local
  model file surviving a deploy.

### 5. Supabase migrations — run by hand, in order

Vercel never runs SQL. Every `migrations/supabase_schema_*.sql`
is applied by hand in the Supabase dashboard → SQL Editor, in
filename order, one file at a time — the editor does NOT roll
back the whole script on one error, and an RPC's body errors
surface only on its first CALL, so every new RPC needs a real
live call as a smoke test. Current files (2026-12-07):

`supabase_schema_70` · `73` · `74` · `74_memory_ui` · `75` ·
`78_flashcards` · `80_share_links` · `84_unified_modes` ·
`88_tutor_sessions` · `91_chat_soft_delete` (ran live clean
2026-12-07 ~04:13 EET) · `96_orpheus_budget` (**written, NOT
run** — the durable Orpheus counter is a follow-up; the live
app uses the in-memory counter) · plus the dated fix files
`supabase_schema_fix_2026-12-06` ·
`supabase_schema_fix_round3_2026-12-06` ·
`supabase_schema_fix_round5_2026-12-06`.

Service-role RPCs need explicit GRANTs, and `CREATE OR REPLACE`
cannot change a return type — DROP the function first.

### 6. Verify after a deploy

- `GET /health` reports `{"status": "ok", "llm_available": ...}`.
- Hard-refresh the UI with a cache-buster:
  `/index.html?v=NNN` (a plain `?v=` on `/` does NOT beat the
  cache). The version gate in the UI must show the new commit.
- Sign in with **Google** — the saved email/password login was
  rejected live; Google sign-in is the working path.
- Live-verify the changed paths (free chat, Documents pill,
  tutor quiz, voice, deep research) signed-in; the full
  verification checklist lives in `docs/decisions.md`.

## Run locally

```bash
uvicorn main:app --reload          # http://127.0.0.1:8000
```

Create a `.env` next to `main.py` with the same variables as
above (placeholder text only in `.env.example` — never a real
key). Locally the faster-whisper model downloads once into
`$HF_HOME` and persists; uploads and sessions live on disk.

Or the full stack (app + OmniRoute) with Docker Compose — see
`docker-compose.yml`. First create a `.env` next to it with:

```env
OMNIROUTE_INITIAL_PASSWORD=choose-a-strong-dashboard-password
OMNIROUTE_GATEWAY_KEY=<key created in the OmniRoute dashboard>
```

then `docker compose up --build`. The UI is at http://127.0.0.1:8000.

## Deploy on Railway (secondary)

Railway runs the same app via the `Dockerfile`
(`railway.json` pins the Docker builder and the `/health`
healthcheck); Railway provides `$PORT` automatically and the
container honours it. Differences from Vercel:

- Attach a volume mounted at `/app/data` and set
  `HF_HOME=/app/data/hf-cache` — the speech model (~500 MB)
  downloads once on first transcription and then persists
  instead of re-downloading on every deploy.
- Uploads, voiceprints, audio jobs and tutor sessions live on
  disk (`uploads/`, `src/problem2_audio/job_store`,
  `src/problem2_audio/voiceprints`, `src/problem3_agent/sessions`) and
  persist only on an attached volume — without one they are
  lost on redeploy.
- The same environment variables as §2 above apply.
- The OmniRoute gateway can run as a second service in the
  same Railway project (one-click template, official image
  `diegosouzapw/omniroute`, port 20128, persistent volume for
  `/app/data`): sign in with the generated
  `INITIAL_PASSWORD`, add a provider key under **Providers**,
  create a gateway key under **API Keys**, then point the app
  at it with `LLM_BASE_URL=https://<omniroute-domain>/v1`,
  `LLM_MODEL=<model>`, `LLM_API_KEY=<gateway key>`. With Gemini
  as primary and OpenAI as fallback in the OmniRoute
  dashboard, a Gemini 429 routes to the fallback instead of
  failing the app. Direct keys (no gateway) work too — set
  `LLM_API_KEY` (Gemini) or `OPENAI_API_KEY`, never both
  `LLM_BASE_URL` and a direct key unless you mean it (a custom
  endpoint wins).

## What to expect on first deploy

- The build installs the full Python stack (FastAPI, faster-whisper,
  LangGraph, onnxruntime, scikit-learn) and ffmpeg — a few minutes.
- The first transcription downloads the faster-whisper `small`
  model (~500 MB) into `$HF_HOME`. Later transcriptions reuse it
  (on Railway, only with the volume attached).
- `GET /health` reports `{"status": "ok", "llm_available": ...}` —
  use it to confirm the service and the LLM wiring after deploy.
