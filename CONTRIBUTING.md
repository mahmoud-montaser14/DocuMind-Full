# Contributing to DocuMind

## Layout

Standard GitHub project layout (restructure 2026-12-09):

- `src/` — Python packages. Import names are unchanged (`import
  problem1_rag`); `src/` is on `sys.path` via `main.py` and via
  `pythonpath` in `pyproject.toml`. The five problem packages
  (`problem1_rag`, `problem2_audio`, `problem3_agent`,
  `problem4_inclusive`, `problem5_extraction`) plus `shared_llm.py`
  and `tools/` live here.
- `tests/` — all pytest suites, one directory per problem, plus the
  jsdom branch harness `tests/test-libraries-ui.js`.
- `migrations/` — Supabase SQL. Applied records: never edit a file
  after it has run live; a fix is a NEW file. Applied by hand in the
  Supabase SQL Editor, in the order in `MIGRATIONS.md`.
- `web/` — the single-page frontend (`index.html` + `tts/` assets).
  Kept as `web/` (not `frontend/`): `main.py` mounts it, `vercel.json`
  sets its cache headers, and both jsdom harnesses take its path.
- `docs/` — architecture, decisions, and the refactor log
  (`docs/refactor-20261209.md`).

## Running the suite (local gate — must be green before any push)

```bash
# from the repo root, with the project venv active
HF_HUB_OFFLINE=1 python -m pytest -q          # full suite (tests/)
node tests/test-libraries-ui.js web/index.html # branch harness: 125/125
node ~/workspace/test-notebooks-ui.js web/index.html  # shared harness: 483/483
```

A bare `pytest` runs everything. Slices: `pytest -m "not slow"` (fast
dev loop), `pytest -m slow` (slow files only). Never run two full
suites concurrently.

## Running one problem standalone

```bash
cd src/problem1_rag   # or problem2_audio, problem3_agent, ...
python run.py         # serves that problem only on 127.0.0.1:8000
```

Or the whole app from the repo root: `uvicorn main:app --reload`.

## Rules

- **Nothing is pushed, deployed, submitted, or spent without the
  owner's explicit go-ahead after review.** This repo has no remote
  in refactor copies; never add one to a copy.
- **Behavior-identical moves first.** A restructure/split phase must
  not change behavior; prove it with the suite + both harnesses.
- **Do not touch generated/vendored files** (`web/tts/frontend.js`,
  `web/highlight.min.js`, `web/tts/espeak_wasm.js`) beyond moving them
  with their directory.
- **Do not edit applied SQL migrations.** New fix = new file.
- **API keys never go in code, chat, or `.env` files in the repo.**
  `.env` holds placeholders only; real keys live in the secure vault
  (Gemini) or Vercel env vars.
- **Prefer smart, intent-based solutions over hardcoded pattern
  lists** — design for generalisation and prove it with unlisted
  cases in tests.
- Keep the UI split into modules; all UI in a single undivided file
  is a known mistake in this codebase (see the audit).
