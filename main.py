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

import importlib
import json
import logging
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path

# src/ layout (restructure 2026-12-09): the five problem packages,
# shared_llm and tools live under src/. Import names are unchanged
# (``import problem1_rag``), so src/ must be on sys.path before
# the problem imports below. Vercel runs main.py from the repo
# root, where src/ is NOT on sys.path by default.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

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
# §106 (tiny-voca): connect-src also allows the three asset hosts the
# in-browser Egyptian voice fetches from (jsDelivr tables/espeak/ORT
# wasm, Hugging Face Hub model + its *.hf.co CDN redirect target,
# raw.githubusercontent arz_dict), and script-src carries
# 'wasm-unsafe-eval' so the ORT + espeak wasm modules may compile
# without re-enabling JS eval. Deliberately NO COOP/COEP: ORT 1.18.0
# runs single-threaded (no SharedArrayBuffer, no proxy worker), and
# COEP: require-corp would block the HF model fetch (its CDN response
# carries no cross-origin-resource-policy header).
# CORS: there is deliberately NO CORS middleware — the UI is
# served same-origin and the API takes no cross-origin calls,
# so the browser default (deny) applies. That is the explicit
# config: default deny, no allowed origin.
# F16: blob: in connect-src — the tiny-voca asset cache hands
# ORT its wasm binary as a blob: URL from Cache Storage bytes
# and ORT fetches it; without blob: the CSP would block the
# cached path and force re-downloads.
CSP_VALUE = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net "
    "https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob: data:; "
    "connect-src 'self' blob: https://*.supabase.co https://cdn.jsdelivr.net https://huggingface.co https://*.hf.co https://raw.githubusercontent.com; "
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
from problem1_rag.diacritize import router as diacritize_router
from problem1_rag.libraries.router import router as libraries_router
from problem1_rag.tts import router as tts_router
from problem2_audio.app import router as audio_router
# NOTE (perf plan §3.6 / §6.3, 2026-12-08): problem3_agent is
# NOT imported here. It pulls langgraph + langchain + langsmith
# (~0.8 s of the ~1.7 s `import main` on this VM — the only
# heavy marginal import; every other router costs <=0.05 s
# once the problem1_rag base is loaded), and its routes are
# only needed for /agent/* calls. The router is loaded lazily
# by _LazyAgentRouterMiddleware below, on the first request
# whose path actually needs it. Light endpoints (/health,
# /config, /quota, /qa/*, /notebooks/*, static) never pay it.
# The diacritize router above is problem1_rag, stays eager,
# and owns /agent/diacritize — so that one /agent/* path does
# NOT trigger the lazy load.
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
app.include_router(diacritize_router)
app.include_router(libraries_router)
app.include_router(tts_router)
app.include_router(audio_router)
# No agent_router include here — see the lazy-load note above.
app.include_router(learn_router)


# --- Lazy /agent router (perf plan §6.3) ---------------------------
# problem3_agent.app imports langgraph/langchain/langsmith
# (~0.8 s). Loading it on the first /agent/* request instead
# of at import keeps `import main` (and every light endpoint
# on a fresh serverless invocation) fast, while every /agent
# route keeps working — the first /agent call pays the import
# once per process, then the routes are registered for good.
# A pure ASGI middleware (not BaseHTTPMiddleware): it only
# inspects the scope and passes messages through untouched,
# so it cannot disturb streaming responses. Lock-guarded +
# double-checked: two concurrent first requests load the
# router exactly once. If the import itself raises, the
# exception propagates as a 500 — a failed agent import is
# a real outage for /agent routes, not a 404 to hide.
# Known limit: /openapi.json requested before any /agent
# call lists no /agent routes (the app's own client never
# reads it; the routes appear after the first /agent call).
_agent_router_lock = threading.Lock()
_agent_router_loaded = False


def _ensure_agent_router() -> None:
    global _agent_router_loaded
    if _agent_router_loaded:
        return
    with _agent_router_lock:
        if _agent_router_loaded:
            return
        module = importlib.import_module("problem3_agent.app")
        app.include_router(module.router)
        # include_router appends AFTER the static mount ("/",
        # added last in main.py), and the mount matches every
        # path — so the agent routes would 404 behind it.
        # Move the new entry in front of the mount instead.
        # The route list is replaced atomically (one
        # assignment) so a concurrent request sees either the
        # old list or the new one, never a torn middle state.
        routes = list(app.router.routes)
        entry = routes.pop()
        for i, route in enumerate(routes):
            if getattr(route, "name", None) == "web-ui":
                routes.insert(i, entry)
                break
        else:
            routes.append(entry)
        app.router.routes = routes
        _agent_router_loaded = True


class _LazyAgentRouterMiddleware:
    """Load the /agent router on the first request that needs
    it. /agent/diacritize is eager (problem1_rag router) and
    must NOT trigger the load."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            path = scope.get("path", "")
            if (path == "/agent" or path.startswith("/agent/")) \
                    and path != "/agent/diacritize" \
                    and not path.startswith("/agent/diacritize/"):
                _ensure_agent_router()
        await self.app(scope, receive, send)


app.add_middleware(_LazyAgentRouterMiddleware)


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
