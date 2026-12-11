# DocuMind

**A bilingual (Arabic/English) AI workspace** — chat with your documents,
study with a tutor, research the web and classical Arabic libraries, write,
code, and talk, all in one place. Answers follow the language of your
session, sources are cited in a dedicated pill instead of cluttering the
reply, and the Egyptian Arabic voice runs entirely in your browser.

**Live demo:** https://docu-mind-full.vercel.app

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)

## What it does

Seven modes, one composer, and a three-way source selector
(**Model | Search | Documents**) that decides where each answer comes from —
an explicit instruction in your question ("search for…") always wins over
the selector.

- **Free chat** — general conversation with streaming replies, optional
  DeepThink reasoning, file attachments as working material, and long-term
  memory you control.
- **Documents** — upload PDFs, text, code files, images (OCR), audio, or
  links; hybrid dense + keyword retrieval answers with citations and
  explicit abstention when the documents don't contain the answer.
- **Tutor** — teaches step by step in your session's language, checks
  understanding with questions, and can ground lessons in search or your
  documents.
- **Deep Research** — decomposes a question, searches multiple providers in
  parallel, and synthesizes a cited report.
- **Writing** — drafting and editing that uses facts from your attached
  files instead of placeholders.
- **Libraries** — live retrieval over two classical Arabic libraries,
  [Al-Maktaba Al-Shamela](https://shamela.ws) and [Turath](https://turath.io):
  search, read, compare positions across schools of thought, and run
  multi-step research — every claim grounded in verbatim passages with
  book/page citations, and an explicit "not found in the sources" instead
  of an invented answer. Nothing is scraped, mirrored, or permanently
  indexed; retrieval is live-only.
- **Coding** — explain, write, debug, review, refactor, and convert code
  with syntax-highlighted fenced blocks; your uploaded code files are
  retrieved as context when relevant.

### Notebooks & Studio

Notebooks scope chat to a set of sources (RAG with citations). Studio turns
them into study material: **flashcards** (with Anki export), **quizzes**,
**slide decks** (present view + PDF), a graphical **mind map**, **audio
overviews**, and summaries — in Arabic or English.

### Voice

- **Live voice** — turn-based spoken conversation: speak, get a spoken
  reply, mic re-arms. Speech recognition follows a language priority —
  Egyptian voice on means Arabic, else the session's language, else the
  UI language — so Arabic speech is understood even with an English UI,
  and a garbled transcript automatically retries once in the other
  language.
- **Egyptian Arabic TTS (tiny-voca)** — a small neural voice that runs
  on-device in the browser via ONNX Runtime Web, with LLM diacritization
  for correct Egyptian pronunciation and chunked pipelining for fast
  time-to-first-audio. Model assets download once with visible progress
  (slow connections included), persist in Cache Storage, and load from
  disk on every later visit.
- **Server voice** — Orpheus TTS (Arabic/English) for signed-in users;
  signed-out requests get a clear sign-in note instead of a generic
  failure. Dictation drops the transcript into the composer without
  auto-sending.

### Also included

Google sign-in, chat history with soft-delete/restore, share links,
document extraction to structured JSON (missing values stay `null`, never
guessed), YouTube transcript sources, and a fully RTL interface that
opens in Arabic for Arabic browsers (your saved choice always wins).

## Tech stack

| Layer | Choice |
|---|---|
| Backend | Python 3.10+, FastAPI, Pydantic, uvicorn |
| Frontend | Modular vanilla JS (`web/js/`), no build step, RTL-first CSS |
| Data & auth | Supabase (Postgres, Auth, Storage) |
| Text LLMs | Failover chain: Groq (Qwen) → NVIDIA → Gemini → OpenAI, each used only if configured; Gemini-first for diacritization |
| Speech | Groq Whisper STT (local faster-whisper fallback); Orpheus TTS server-side; tiny-voca ONNX in-browser |
| Search | Gemini grounding + Serper / Tavily / Exa / Firecrawl |
| Arabic libraries | Shamela official MCP + Turath REST (both keyless, live-only) |
| Hosting | Vercel serverless (Python runtime) |

## Repository layout

```
main.py                  # FastAPI app: mounts all routers, serves web/
src/
  problem1_rag/          # documents RAG, notebooks, libraries, voice, TTS
    libraries/           # Shamela + Turath providers, compare/research
    notebooks/           # notebook sources, Studio generators
  problem2_audio/        # audio intelligence (ASR, diarization)
  problem3_agent/        # agent + modes (free/tutor/writing/coding/…)
  problem4_inclusive/    # inclusive reading support
  problem5_extraction/   # document extraction to structured JSON
  shared_llm.py          # shared LLM client core (failover, deadlines)
web/
  index.html             # app shell
  js/                    # 17 JS modules (core, modes, composer, tts, …)
  css/                   # design tokens, RTL layout
  tts/                   # in-browser tiny-voca (ONNX + espeak-ng WASM)
tests/                   # pytest suites + JS UI harnesses
migrations/              # Supabase SQL migrations (applied in order)
docs/                    # architecture, decisions, libraries design notes
```

## Local setup

Requires **Python 3.10+**.

```bash
git clone https://github.com/mahmoud-montaser14/DocuMind-Full.git
cd DocuMind-Full
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in your keys (see below)
uvicorn main:app --reload
```

Open http://127.0.0.1:8000. With no keys set, the app still boots in a
labelled fallback mode (no LLM calls are made).

### Environment variables

Names and purpose only — never commit real values (`.env` is gitignored;
production values live in the Vercel dashboard).

| Variable | Purpose |
|---|---|
| `LLM_API_KEY` | Primary LLM key (Gemini by default; point `LLM_BASE_URL`/`LLM_MODEL` at Groq or any OpenAI-compatible endpoint) |
| `LLM_MODEL`, `LLM_BASE_URL` | Optional model / endpoint override |
| `OPENAI_API_KEY` | OpenAI as primary or failover |
| `NVIDIA_API_KEY` | NVIDIA hosted models (failover / reasoning) |
| `GEMINI_API_KEY` | Gemini (grounding, diacritization, failover) |
| `SERPER_API_KEY`, `TAVILY_API_KEY`, `EXA_API_KEY`, `FIRECRAWL_API_KEY` | Web search providers (any subset) |
| `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY` | Database, auth, and document storage |
| `SUPADATA_API_KEY` | YouTube transcripts (optional) |
| `SHAMELA_ENABLED`, `TURATH_ENABLED` | Arabic libraries on/off switches (keyless providers) |

See `.env.example` for the full annotated list, including library tuning
knobs.

### Tests

```bash
python -m pytest -q
```

The suite currently runs **2,718 tests passing** (14 skipped), plus JS UI
harnesses for the frontend modules and the Libraries interface. Tests are
offline by default; live-provider checks are opt-in.

## Deployment

Deployed on **Vercel** as a Python serverless app (`vercel.json`),
continuously from the `main` branch; all secrets are configured as
Vercel environment variables. Note: there is
deliberately **no `pyproject.toml`** — with one present, Vercel's Python
runtime installs the project with zero dependencies and ignores
`requirements.txt`. Database schema lives in `migrations/` and is applied
to Supabase in order (see `MIGRATIONS.md`).

## Origin

DocuMind started as a Generative AI engineering assessment — five
standalone problems (RAG/document QA, audio intelligence, an agentic study
assistant, inclusive learning, and document extraction), each still
runnable on its own under `src/`. It then grew into the full bilingual
product described above: modes, notebooks, live voice, and grounded
Arabic-library research.

## License

[MIT](LICENSE) © 2026 Mahmoud Mohamed Montaser Helmy
