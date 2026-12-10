"""Run Problem 2 alone, from inside this folder: python run.py

Serves only this problem's /audio API on http://127.0.0.1:8000
(/health, /audio/upload, /docs). No other problem, no shared
package: everything this problem needs lives in this folder.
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
from contextlib import asynccontextmanager
from fastapi import FastAPI

from problem2_audio.app import router as audio_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm the Whisper model at startup so the first upload does
    # not pay the ~14 s model load inside its own request (a warm
    # 2-minute file transcribes in ~28 s). A failed warmup is not
    # fatal: uploads then answer 503 with a plain message, as
    # before — the server still starts.
    try:
        from problem2_audio import asr
        asr.warmup()
    except Exception:
        pass
    yield


def build_app() -> FastAPI:
    app = FastAPI(title="Problem 2 — Real-Time Audio Intelligence (standalone)",
                  lifespan=lifespan)
    app.include_router(audio_router)

    @app.get("/health")
    def health():
        from problem2_audio import llm
        return {"status": "ok", "llm_available": llm.available(),
                "llm_model": llm.model_name()}

    return app


app = build_app()

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
