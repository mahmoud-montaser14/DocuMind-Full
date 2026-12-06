"""Thin launcher: one FastAPI app mounting all five standalone problems.

Each problem runs alone from its own folder (see problem1_rag/README.md,
problem2_audio/README.md, problem3_agent/README.md,
problem4_inclusive/README.md and problem5_extraction/README.md). This
file only mounts the routers together for a single demo server; it is
not required for submission, and no problem imports another — or this
file.

Run from the repo root: uvicorn main:app --reload

On startup (FastAPI lifespan) the saved files in the shared uploads/
folder at the repo root are re-indexed for Problem 1 automatically
(load_saved_uploads), so nothing has to be re-uploaded after a
restart. Loading never happens on import.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

# Load .env (repo root) if python-dotenv is installed. Real
# environment variables always win (override=False). No-op if
# python-dotenv is missing.
try:
    from dotenv import load_dotenv as _load_dotenv
    _env_file = Path(__file__).resolve().parent / ".env"
    if _env_file.is_file():
        _load_dotenv(_env_file, override=False)
except ImportError:
    pass

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from problem1_rag.app import load_saved_uploads, router as qa_router
from problem1_rag.chat_sync import router as chat_sync_router
from problem1_rag.memory import router as memory_router
from problem1_rag.notebooks import router as notebooks_router
from problem1_rag.deep_research import router as deep_research_router
from problem1_rag.export_share import public_router as share_public_router
from problem1_rag.export_share import router as export_share_router
from problem1_rag.flashcards import router as flashcards_router
from problem1_rag.audio_overview import router as audio_overview_router
from problem1_rag.tts import router as tts_router
from problem2_audio.app import router as audio_router
from problem3_agent.app import router as agent_router
from problem4_inclusive.app import router as learn_router
# NOTE (decision 40): the invoice-extraction UI and endpoint were
# removed at the user's request. The problem5_extraction package
# stays in the repo (portfolio code + tests) but is no longer
# mounted in the web app.


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Startup only: re-index the shared uploads/ folder for Problem 1.
    # Never on import — TestClient(app) without a lifespan context (as
    # used by tools/run_evaluations.py) must not change behaviour.
    load_saved_uploads()
    yield


app = FastAPI(title="Aspirant League — GenAI Intern Assessment (Problems 1–5)",
              lifespan=lifespan,
              # Decision 61: disable FastAPI native telemetry. Vercel's
              # runtime injects an old opentelemetry-api whose
              # _logs.get_logger() takes 1 positional arg, while
              # FastAPI 0.162's telemetry calls it with 3 positionals
              # + 1 kwarg; when the runtime configures a logger
              # provider the telemetry middleware crashes EVERY request
              # with TypeError before any handler runs (production
              # outage 2026-12-04). Disabling it removes that path
              # entirely; the app uses no OTel telemetry.
              telemetry={"tracing": False, "metrics": False,
                         "logs": False})
app.include_router(qa_router)
app.include_router(chat_sync_router)
app.include_router(memory_router)
app.include_router(notebooks_router)
app.include_router(deep_research_router)
app.include_router(export_share_router)
app.include_router(share_public_router)
app.include_router(flashcards_router)
app.include_router(audio_overview_router)
app.include_router(tts_router)
app.include_router(audio_router)
app.include_router(agent_router)
app.include_router(learn_router)


@app.get("/health")
def health():
    from problem1_rag import llm
    return {"status": "ok", "llm_available": llm.available(),
            "llm_model": llm.model_name()}


@app.get("/config")
def config():
    """Public client config (decision 70): whether the Supabase
    library is configured, and the public Supabase URL + anon
    key the browser needs for GoTrue sign-in. The anon key is
    public by design (every Supabase JS app ships it); the
    service key is never here."""
    from problem1_rag.supabase_store import supabase as _sb
    if not _sb.enabled():
        return {"supabase_configured": False,
                "supabase_url": None, "supabase_anon_key": None}
    return {"supabase_configured": True,
            "supabase_url": _sb.url, "supabase_anon_key": _sb.anon_key}


# Web UI (web/index.html) — mounted last so every API route above
# keeps precedence; GET / serves the UI. Static only; no problem
# code is involved.
_WEB_DIR = Path(__file__).resolve().parent / "web"
if _WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=_WEB_DIR, html=True),
              name="web-ui")
