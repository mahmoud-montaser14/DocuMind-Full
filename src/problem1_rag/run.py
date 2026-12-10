"""Run Problem 1 alone, from inside this folder: python run.py

Serves only this problem's /qa API on http://127.0.0.1:8000
(/health, /qa/upload, /qa/ask, /qa/documents, /docs). No other problem,
no shared package: everything this problem needs lives in this folder.

On startup (FastAPI lifespan, and again in __main__ below) the saved
files in the shared uploads/ folder at the repo root are re-indexed
automatically (load_saved_uploads), so nothing has to be re-uploaded
after a restart. Loading never happens on import.
"""
from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Load .env (this folder or the repo root) if python-dotenv is
# installed. Real environment variables always win (override=False).
# No-op if python-dotenv is missing.
try:
    from dotenv import load_dotenv as _load_dotenv
    for _d in (Path(__file__).resolve().parent,
               Path(__file__).resolve().parent.parent,
               Path(__file__).resolve().parents[2]):
        _f = _d / ".env"
        if _f.is_file():
            _load_dotenv(_f, override=False)
except ImportError:
    pass

import uvicorn
from fastapi import FastAPI

from problem1_rag.app import load_saved_uploads, router as qa_router


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Startup only: re-index the shared uploads/ folder. Never on
    # import — TestClient(app) without a lifespan context (as used by
    # src/tools/run_evaluations.py) must not change behaviour.
    load_saved_uploads()
    yield


def build_app() -> FastAPI:
    app = FastAPI(title="Problem 1 — RAG / Document QA (standalone)",
                  lifespan=lifespan)
    app.include_router(qa_router)

    @app.get("/health")
    def health():
        from problem1_rag import llm
        return {"status": "ok", "llm_available": llm.available(),
                "llm_model": llm.model_name()}

    return app


app = build_app()

if __name__ == "__main__":
    # Load saved uploads before serving (the lifespan handler loads
    # them again on startup; load_saved_uploads is idempotent, so the
    # second load just rebuilds the same index).
    load_saved_uploads()
    uvicorn.run(app, host="127.0.0.1", port=8000)
