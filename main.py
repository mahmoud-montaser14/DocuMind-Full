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

import json
import logging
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


# --- Structured (JSON) logging (§98, N-35) ------------------------
# Logs existed only as plain lines in the Vercel runtime logs,
# with no durable store and no structure to query. The app's
# loggers (problem1_rag / problem3_agent logging_config,
# llm, auth, orpheus_budget) now emit one JSON object per
# line on the root handler, with the event name and its
# fields as keys — failover, OTPM 429, auth failure, budget
# events — so a log line is greppable without parsing prose.
# This is plain stdlib logging only: it does NOT reintroduce
# the OpenTelemetry telemetry that took the site down on
# 2026-12-04 (decision 61 — FastAPI telemetry stays
# disabled below). Configured here, BEFORE the problem
# imports: logging_config.basicConfig() is a no-op once the
# root already has a handler, so this wins.
class _JsonFormatter(logging.Formatter):
    """One JSON object per record: ts / level / logger /
    message, plus every non-standard attribute (the `extra`
    fields event sites attach, e.g. event=llm_failover)."""

    _STANDARD = frozenset({
        "name", "msg", "args", "levelname", "levelno",
        "pathname", "filename", "module", "exc_info",
        "exc_text", "stack_info", "lineno", "funcName",
        "created", "msecs", "relativeCreated", "thread",
        "threadName", "processName", "process", "message",
        "asctime", "taskName",
    })

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in self._STANDARD:
                try:
                    json.dumps(value)
                except (TypeError, ValueError):
                    value = str(value)
                entry[key] = value
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


def _configure_json_logging() -> None:
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    handler = logging.StreamHandler()
    handler.setFormatter(_JsonFormatter())
    root.addHandler(handler)
    root.setLevel(logging.INFO)


_configure_json_logging()


# --- Security headers (§98, N-18) ----------------------------------
# Content-Security-Policy + a couple of cheap headers, on every
# response. The policy is written for what the app actually
# serves (web/index.html): one inline <script> (the whole app)
# and one inline <style>, KaTeX from cdn.jsdelivr.net, Inter
# from Google Fonts, blob:/data: audio + the data-URI favicon,
# and browser->Supabase calls direct to *.supabase.co. So
# script/style need 'unsafe-inline' — the policy still buys
# object-src 'none', base-uri/form-action/frame-ancestors
# confinement and a closed script/style source list, while the
# esc() allowlist stays the XSS defence for rendered content.
# CORS: there is deliberately NO CORS middleware — the UI is
# served same-origin and the API takes no cross-origin calls,
# so the browser default (deny) applies. That is the explicit
# config: default deny, no allowed origin.
CSP_VALUE = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net "
    "https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob: data:; "
    "connect-src 'self' https://*.supabase.co; "
    "object-src 'none'; base-uri 'self'; "
    "frame-ancestors 'self'; form-action 'self'"
)


from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request as StarletteRequest
from starlette.responses import Response as StarletteResponse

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


class _SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """CSP + nosniff + referrer policy on every response
    (§98, N-18). No CORS headers are ever emitted — see the
    CORS note above: default deny."""

    async def dispatch(self, request: StarletteRequest,
                       call_next):
        response: StarletteResponse = await call_next(request)
        response.headers["Content-Security-Policy"] = CSP_VALUE
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = (
            "strict-origin-when-cross-origin")
        return response


app.add_middleware(_SecurityHeadersMiddleware)


@app.get("/health")
def health():
    from problem1_rag import llm
    # Fail-open counts only (§98, C5 / N-34): how many times
    # each fail-open site fired — no content, no user data.
    # The failopen module lands with the RAG worker's §98
    # work; until then the field is an honest empty object.
    # importlib (not `from ... import`) so a sys.modules stub
    # wins over the package attribute in tests.
    try:
        import importlib
        failopen = importlib.import_module("problem1_rag.failopen")
        failopen_counts = failopen.get_counts()
    except Exception:  # noqa: BLE001 - failopen is optional
        failopen_counts = {}
    return {"status": "ok", "llm_available": llm.available(),
            "llm_model": llm.model_name(),
            "failopen": failopen_counts}


@app.get("/quota")
def quota():
    """Quota state (§98, C2 / N-01/N-02): Groq daily tokens
    used + Orpheus requests remaining, as server-side
    estimates. Reads the RAG worker's problem1_rag.quota_state
    module (record_groq_tokens_estimate /
    get_groq_tpd_used / get_orpheus_remaining); when that
    module is not installed yet the route answers 503 with
    an honest message instead of crashing.

    Shape note: get_orpheus_remaining() returns a per-model
    dict {"ar": n, "en": n} (the limit is per model), while
    this route's contract is a single int — the tighter of
    the two (the binding constraint for voice in either
    language). An int return is accepted as-is, so the route
    stays compatible if the module's shape changes."""
    try:
        import importlib
        quota_state = importlib.import_module(
            "problem1_rag.quota_state")
        groq_used = int(quota_state.get_groq_tpd_used())
        orpheus_raw = quota_state.get_orpheus_remaining()
        if isinstance(orpheus_raw, dict):
            orpheus_left = int(min(orpheus_raw.values())) \
                if orpheus_raw else 0
        else:
            orpheus_left = int(orpheus_raw)
    except Exception as exc:  # noqa: BLE001 - honest 503
        raise HTTPException(
            status_code=503,
            detail="Quota state is not available yet: "
                   "problem1_rag.quota_state is not installed "
                   f"({type(exc).__name__}).") from exc
    return {"groq_tpd_used": groq_used,
            "groq_tpd_limit": 200000,
            "groq_reset": "02:00 EET",
            "orpheus_remaining": orpheus_left,
            "orpheus_limit": 100,
            "note": "server-side estimate only"}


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
