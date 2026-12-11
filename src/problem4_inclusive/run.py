"""Run Problem 4 alone, from inside this folder: python run.py

Serves only this problem's /learn API on http://127.0.0.1:8000
(/health, /learn/simplify, /learn/sample, /docs). No other problem,
no shared package: everything this problem needs lives in this
folder.
"""
from __future__ import annotations

import sys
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

from problem4_inclusive.app import router as learn_router


def build_app() -> FastAPI:
    app = FastAPI(title="Problem 4 — Inclusive Learning for Children (standalone)")
    app.include_router(learn_router)

    @app.get("/health")
    def health():
        from problem4_inclusive import llm
        return {"status": "ok", "llm_available": llm.available(),
                "llm_model": llm.model_name()}

    return app


app = build_app()

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
