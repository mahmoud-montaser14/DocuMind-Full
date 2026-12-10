"""§98 platform tests — N-10 / N-19 / N-23 / N-18 / N-35 / C2 / C5.

- N-10: the durable Orpheus counter is wired — try_consume()
  calls the orpheus_consume RPC when Supabase is configured,
  falling back to the in-memory counter on any RPC failure
  (fail-open, never silence voice).
- N-23: per-user Orpheus budgeting keyed by user id, in
  memory (best effort); no user id falls back to the global
  budget only.
- N-19: notebook share links expire — new links default to
  30 days, existing (expiry-less) links are unaffected, and
  GET /share rejects expired links with an honest 410.
- N-18: main.py serves a CSP header (and no CORS headers)
  on every response.
- N-35: main.py's logging setup emits one JSON object per
  line, carrying the event fields.
- C2: GET /quota reads problem1_rag.quota_state defensively
  (503 with an honest message when it is not installed) and
  returns the exact specified shape.
- C5: /health exposes fail-open counts (counts only).

No network, no real Supabase: the RPC is faked with
httpx.MockTransport, the share store is a stub, and the
quota/failopen modules are stubbed through sys.modules.
"""
import json
import logging
import subprocess
import sys
import time
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

import main as main_app
from problem1_rag import export_share as ex
from problem1_rag import orpheus_budget as ob
from problem1_rag.auth import Principal
from problem1_rag.export_share import _share_link_expired

MODEL = "canopylabs/orpheus-v1-english"
_OTHER = "canopylabs/orpheus-arabic-saudi"


# --- fixtures ------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_budget(monkeypatch):
    """Fresh counters, no Supabase, default limits — unless a
    test sets them explicitly."""
    ob.reset_for_tests()
    monkeypatch.setattr(ob, "_client", None)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    monkeypatch.delenv("DOCUMIND_ORPHEUS_DAILY_LIMIT", raising=False)
    monkeypatch.delenv("DOCUMIND_ORPHEUS_PER_USER_DAILY_LIMIT",
                       raising=False)
    yield
    ob.reset_for_tests()
    ob._client = None


def _rpc_client(monkeypatch, calls, allowed=True, fail=False,
                status=200):
    """An httpx client whose orpheus_consume RPC answers from
    `allowed`, or fails (transport error / HTTP 500). Every
    call is recorded in `calls`."""

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        assert request.url.path == "/rest/v1/rpc/orpheus_consume"
        if fail == "transport":
            raise httpx.ConnectError("boom", request=request)
        if fail == "http":
            return httpx.Response(status, json={"message": "nope"})
        return httpx.Response(
            200, json=[{"allowed": allowed, "used": 5}])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(ob, "_client", client)
    monkeypatch.setenv("SUPABASE_URL", "https://fake.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-service-key")
    return client


# --- N-10: durable counter via RPC ---------------------------------------


def test_rpc_consume_allows_and_mirrors_locally(monkeypatch):
    calls = []
    _rpc_client(monkeypatch, calls, allowed=True)
    assert ob.rpc_configured() is True
    assert ob.try_consume(MODEL) is True
    assert calls == ["/rest/v1/rpc/orpheus_consume"]
    # The spend is mirrored locally, so remaining() tracks it.
    assert ob.remaining(MODEL) == 79


def test_rpc_consume_refusal_blocks_and_counts_nothing(monkeypatch):
    calls = []
    _rpc_client(monkeypatch, calls, allowed=False)
    assert ob.try_consume(MODEL) is False
    assert ob.try_consume(MODEL) is False
    assert len(calls) == 2
    assert ob.remaining(MODEL) == 80


def test_rpc_transport_failure_falls_back_to_memory(monkeypatch):
    calls = []
    _rpc_client(monkeypatch, calls, fail="transport")
    monkeypatch.setenv("DOCUMIND_ORPHEUS_DAILY_LIMIT", "1")
    assert ob.try_consume(MODEL) is True
    # Fail-open, but the fallback still counts: the 2nd
    # consume hits the in-memory cap, not the network again
    # (the RPC is still attempted first — fail-open does not
    # mean fail-silent).
    assert ob.try_consume(MODEL) is False
    assert len(calls) == 2
    assert ob.remaining(MODEL) == 0


def test_rpc_http_failure_falls_back_to_memory(monkeypatch):
    calls = []
    _rpc_client(monkeypatch, calls, fail="http", status=500)
    assert ob.try_consume(MODEL) is True
    assert ob.remaining(MODEL) == 79


def test_rpc_failure_with_user_id_falls_back_per_user(monkeypatch):
    calls = []
    _rpc_client(monkeypatch, calls, fail="transport")
    monkeypatch.setenv("DOCUMIND_ORPHEUS_PER_USER_DAILY_LIMIT", "1")
    assert ob.try_consume(MODEL, user_id="user-a") is True
    assert ob.try_consume(MODEL, user_id="user-a") is False
    # The other user is unaffected by user-a's spend.
    assert ob.try_consume(MODEL, user_id="user-b") is True


def test_no_supabase_uses_memory_only(monkeypatch):
    monkeypatch.setenv("DOCUMIND_ORPHEUS_DAILY_LIMIT", "3")
    assert ob.rpc_configured() is False
    assert ob.try_consume(MODEL) is True
    assert ob.try_consume(MODEL) is True
    assert ob.try_consume(MODEL) is True
    assert ob.try_consume(MODEL) is False
    assert ob.remaining(MODEL) == 0
    assert ob.try_consume(_OTHER) is True


# --- N-23: per-user budgeting --------------------------------------------


def test_per_user_cap_binds_one_user_only(monkeypatch):
    monkeypatch.setenv("DOCUMIND_ORPHEUS_PER_USER_DAILY_LIMIT", "2")
    assert ob.try_consume(MODEL, user_id="user-a") is True
    assert ob.try_consume(MODEL, user_id="user-a") is True
    assert ob.try_consume(MODEL, user_id="user-a") is False
    assert ob.try_consume(MODEL, user_id="user-b") is True
    assert ob.remaining(MODEL, user_id="user-a") == 0
    assert ob.remaining(MODEL, user_id="user-b") == 1
    assert ob.remaining(MODEL) == 77


def test_per_user_cap_never_blocks_anonymous(monkeypatch):
    monkeypatch.setenv("DOCUMIND_ORPHEUS_PER_USER_DAILY_LIMIT", "1")
    monkeypatch.setenv("DOCUMIND_ORPHEUS_DAILY_LIMIT", "3")
    assert ob.try_consume(MODEL) is True
    assert ob.try_consume(MODEL) is True
    assert ob.try_consume(MODEL) is True
    assert ob.try_consume(MODEL) is False


def test_per_user_cap_zero_disables_it(monkeypatch):
    monkeypatch.setenv("DOCUMIND_ORPHEUS_PER_USER_DAILY_LIMIT", "0")
    monkeypatch.setenv("DOCUMIND_ORPHEUS_DAILY_LIMIT", "3")
    for _ in range(3):
        assert ob.try_consume(MODEL, user_id="user-a") is True
    assert ob.try_consume(MODEL, user_id="user-a") is False


def test_per_user_cap_checked_before_rpc_call(monkeypatch):
    """A user already at their cap is refused without spending
    an RPC call at all."""
    calls = []
    _rpc_client(monkeypatch, calls, allowed=True)
    monkeypatch.setenv("DOCUMIND_ORPHEUS_PER_USER_DAILY_LIMIT", "1")
    assert ob.try_consume(MODEL, user_id="user-a") is True
    assert len(calls) == 1
    assert ob.try_consume(MODEL, user_id="user-a") is False
    assert len(calls) == 1


def test_per_user_bulk_consume_counts_n(monkeypatch):
    monkeypatch.setenv("DOCUMIND_ORPHEUS_PER_USER_DAILY_LIMIT", "5")
    assert ob.try_consume(MODEL, n=4, user_id="user-a") is True
    assert ob.try_consume(MODEL, n=2, user_id="user-a") is False
    assert ob.remaining(MODEL, user_id="user-a") == 1


# --- N-19: share-link expiry ---------------------------------------------


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


class _StubShareStore:
    """Minimal store for the share routes: one notebook, one
    document, and share rows the test controls."""

    def __init__(self, link_row=None, existing_row=None):
        self.link_row = link_row
        self.existing_row = existing_row
        self.created = []

    def list_notebooks(self, user_id, token):
        return [{"id": "nb-1", "title": "Physics"}]

    def get_share_link_by_notebook(self, notebook_id, user_id=None,
                                   token=None):
        return self.existing_row

    def create_share_link(self, share_token, notebook_id,
                          user_id=None, token=None):
        row = {"token": share_token, "notebook_id": notebook_id,
               "user_id": user_id,
               "created_at": _iso(datetime.now(timezone.utc)),
               "expires_at": _iso(datetime.now(timezone.utc)
                                  + timedelta(days=30))}
        self.created.append(row)
        return row

    def get_share_link(self, share_token):
        return self.link_row

    def get_notebook(self, notebook_id, user_id, token):
        return {"id": notebook_id, "title": "Physics"}

    def notebook_document_ids(self, notebook_id, user_id, token):
        return ["doc-1"]

    def chunks_for(self, doc_ids, user_id, token):
        return [{"doc_id": "doc-1", "text": "Annual leave is 21 days."}]

    def get_document(self, doc_id, user_id, token):
        return {"original_name": "notes.txt"}


@pytest.fixture
def share_client(monkeypatch):
    app = FastAPI()
    app.include_router(ex.router)
    app.include_router(ex.public_router)
    app.dependency_overrides[ex.require_account_user] = (
        lambda: Principal(user_id="user-a", email="a@x",
                          token="tok-a"))
    client = TestClient(app, raise_server_exceptions=False)
    return client


def _set_share_store(monkeypatch, store):
    monkeypatch.setattr(ex, "_sb", store)


def test_share_expired_link_410(monkeypatch, share_client):
    past = _iso(datetime.now(timezone.utc) - timedelta(days=1))
    _set_share_store(monkeypatch, _StubShareStore(
        link_row={"token": "tok-old", "user_id": "user-a",
                  "notebook_id": "nb-1", "expires_at": past}))
    r = share_client.get("/share/tok-old")
    assert r.status_code == 410, r.text
    assert "expired" in r.json()["detail"].lower()


def test_share_unexpired_link_200(monkeypatch, share_client):
    future = _iso(datetime.now(timezone.utc) + timedelta(days=29))
    _set_share_store(monkeypatch, _StubShareStore(
        link_row={"token": "tok-ok", "user_id": "user-a",
                  "notebook_id": "nb-1", "expires_at": future}))
    r = share_client.get("/share/tok-ok")
    assert r.status_code == 200, r.text
    assert r.json()["notebook"]["title"] == "Physics"


def test_share_link_without_expiry_unaffected(monkeypatch, share_client):
    """A row with no expires_at (pre-§98 link) keeps working."""
    _set_share_store(monkeypatch, _StubShareStore(
        link_row={"token": "tok-legacy", "user_id": "user-a",
                  "notebook_id": "nb-1"}))
    r = share_client.get("/share/tok-legacy")
    assert r.status_code == 200, r.text


def test_share_link_unparsable_expiry_is_not_expired(monkeypatch,
                                                     share_client):
    _set_share_store(monkeypatch, _StubShareStore(
        link_row={"token": "tok-weird", "user_id": "user-a",
                  "notebook_id": "nb-1",
                  "expires_at": "not-a-date"}))
    r = share_client.get("/share/tok-weird")
    assert r.status_code == 200, r.text


def test_share_create_reports_expiry(monkeypatch, share_client):
    _set_share_store(monkeypatch, _StubShareStore(existing_row=None))
    r = share_client.post("/notebooks/nb-1/share")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["share_url"].startswith("/share/")
    assert "expires_at" in body
    expires = datetime.fromisoformat(
        body["expires_at"].replace("Z", "+00:00"))
    assert expires > datetime.now(timezone.utc) + timedelta(days=29)


def test_share_create_existing_returns_its_expiry(monkeypatch,
                                                 share_client):
    future = _iso(datetime.now(timezone.utc) + timedelta(days=5))
    _set_share_store(monkeypatch, _StubShareStore(
        existing_row={"token": "tok-old", "user_id": "user-a",
                      "notebook_id": "nb-1", "expires_at": future}))
    r = share_client.post("/notebooks/nb-1/share")
    assert r.status_code == 200, r.text
    assert r.json()["token"] == "tok-old"
    assert r.json()["expires_at"] == future


def test_share_link_expired_unit_cases():
    now = datetime.now(timezone.utc)
    assert _share_link_expired({}) is False
    assert _share_link_expired({"expires_at": None}) is False
    assert _share_link_expired(
        {"expires_at": _iso(now - timedelta(seconds=1))}) is True
    assert _share_link_expired(
        {"expires_at": _iso(now + timedelta(days=1))}) is False
    # Naive timestamps read as UTC.
    assert _share_link_expired(
        {"expires_at": "2000-01-01T00:00:00"}) is True
    assert _share_link_expired({"expires_at": "garbage"}) is False
    assert _share_link_expired(
        {"expires_at": now - timedelta(days=1)}) is True


def test_share_expiry_migration_shape():
    """The §98 migration: column added with no backfill (existing
    rows stay NULL = never expire), 30-day default for new rows,
    RPCs redefined (DROP first) to return expires_at."""
    sql = (Path(__file__).resolve().parents[2] / "migrations"
           / "supabase_schema_98_share_expiry.sql").read_text()
    assert "add column if not exists expires_at timestamptz" in sql
    assert "set default now() + interval '30 days'" in sql
    assert "drop function if exists public.create_share_link(" in sql
    assert "drop function if exists public.get_share_link(text)" in sql
    assert "p_expires_at timestamptz default null" in sql
    assert "expires_at timestamptz" in sql
    # No backfill: existing links must keep expires_at NULL.
    assert "update public.share_links" not in sql.lower()
    assert "WRITTEN, NOT RUN" in sql
    assert ex.SHARE_LINK_TTL_DAYS == 30


# --- N-18: CSP + CORS default-deny ---------------------------------------


def test_csp_header_on_health():
    client = TestClient(main_app.app, raise_server_exceptions=False)
    r = client.get("/health")
    assert r.status_code == 200, r.text
    csp = r.headers.get("content-security-policy", "")
    assert "default-src 'self'" in csp
    assert "object-src 'none'" in csp
    assert "frame-ancestors 'self'" in csp
    assert "https://cdn.jsdelivr.net" in csp
    assert "https://*.supabase.co" in csp
    assert r.headers.get("x-content-type-options") == "nosniff"
    # CORS default-deny: no allow-origin header is ever emitted.
    assert "access-control-allow-origin" not in r.headers


def test_csp_header_on_static_index():
    client = TestClient(main_app.app, raise_server_exceptions=False)
    r = client.get("/")
    assert r.status_code == 200, r.text
    assert "content-security-policy" in r.headers


# --- N-35: structured JSON logging ---------------------------------------


def test_json_formatter_emits_one_json_object_with_event():
    formatter = main_app._JsonFormatter()
    record = logging.LogRecord(
        name="problem1_rag.llm", level=logging.INFO,
        pathname="llm.py", lineno=1, msg="LLM provider %s failed",
        args=("nvidia",), exc_info=None)
    record.event = "llm_failover"
    record.provider = "nvidia"
    line = formatter.format(record)
    parsed = json.loads(line)
    assert parsed["level"] == "INFO"
    assert parsed["logger"] == "problem1_rag.llm"
    assert parsed["message"] == "LLM provider nvidia failed"
    assert parsed["event"] == "llm_failover"
    assert parsed["provider"] == "nvidia"


# --- C2: GET /quota --------------------------------------------------------


def _quota_client(monkeypatch, stub):
    """Stub problem1_rag.quota_state through sys.modules (the
    route imports it lazily, so this works whether or not the
    RAG worker has created the real module yet)."""
    if stub is None:
        monkeypatch.setitem(sys.modules,
                            "problem1_rag.quota_state", None)
    else:
        monkeypatch.setitem(sys.modules,
                            "problem1_rag.quota_state", stub)
    return TestClient(main_app.app, raise_server_exceptions=False)


def test_quota_503_when_module_missing(monkeypatch):
    client = _quota_client(monkeypatch, None)
    r = client.get("/quota")
    assert r.status_code == 503, r.text
    assert "quota_state" in r.json()["detail"]


def test_quota_exact_shape(monkeypatch):
    stub = types.ModuleType("problem1_rag.quota_state")
    stub.get_groq_tpd_used = lambda: 199769
    stub.get_orpheus_remaining = lambda: 42
    stub.record_groq_tokens_estimate = lambda *a, **k: None
    client = _quota_client(monkeypatch, stub)
    r = client.get("/quota")
    assert r.status_code == 200, r.text
    assert r.json() == {
        "groq_tpd_used": 199769,
        "groq_tpd_limit": 200000,
        "groq_reset": "02:00 EET",
        "orpheus_remaining": 42,
        "orpheus_limit": 100,
        "note": "server-side estimate only",
    }


def test_quota_orpheus_dict_takes_min(monkeypatch):
    """The real get_orpheus_remaining() returns a per-model
    dict {"ar": n, "en": n} (the limit is per model); the
    route's single int is the tighter of the two."""
    stub = types.ModuleType("problem1_rag.quota_state")
    stub.get_groq_tpd_used = lambda: 10
    stub.get_orpheus_remaining = lambda: {"ar": 30, "en": 55}
    client = _quota_client(monkeypatch, stub)
    r = client.get("/quota")
    assert r.status_code == 200, r.text
    assert r.json()["orpheus_remaining"] == 30
    assert r.json()["groq_tpd_used"] == 10


def test_quota_with_real_modules(monkeypatch):
    """End-to-end with the RAG worker's real quota_state:
    a recorded estimate surfaces in /quota, and the Orpheus
    remainder is the min of the two models."""
    from problem1_rag import quota_state as qs
    qs.reset_for_tests()
    ob.reset_for_tests()
    try:
        qs.record_groq_tokens_estimate(100.0)
        client = TestClient(main_app.app, raise_server_exceptions=False)
        r = client.get("/quota")
        assert r.status_code == 200, r.text
        assert r.json()["groq_tpd_used"] == 100
        assert r.json()["orpheus_remaining"] == 80
    finally:
        qs.reset_for_tests()
        ob.reset_for_tests()


# --- C5: /health fail-open counts -----------------------------------------


def test_health_failopen_counts(monkeypatch):
    stub = types.ModuleType("problem1_rag.failopen")
    stub.note_failopen = lambda site: None
    stub.get_counts = lambda: {"orpheus_budget_rpc": 2,
                               "auth": 1}
    monkeypatch.setitem(sys.modules, "problem1_rag.failopen", stub)
    client = TestClient(main_app.app, raise_server_exceptions=False)
    r = client.get("/health")
    assert r.status_code == 200, r.text
    assert r.json()["failopen"] == {"orpheus_budget_rpc": 2,
                                    "auth": 1}


def test_health_failopen_empty_when_module_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "problem1_rag.failopen", None)
    client = TestClient(main_app.app, raise_server_exceptions=False)
    r = client.get("/health")
    assert r.status_code == 200, r.text
    assert r.json()["failopen"] == {}


def test_health_failopen_with_real_module(monkeypatch):
    """End-to-end with the RAG worker's real failopen module:
    a noted event surfaces in /health (counts only)."""
    from problem1_rag import failopen as fo
    fo.reset_for_tests()
    try:
        fo.note_failopen("orpheus_budget_rpc")
        client = TestClient(main_app.app, raise_server_exceptions=False)
        r = client.get("/health")
        assert r.status_code == 200, r.text
        assert r.json()["failopen"] == {"orpheus_budget_rpc": 1}
    finally:
        fo.reset_for_tests()


def test_rpc_failure_notes_failopen(monkeypatch):
    """C5 wiring: an Orpheus RPC failure that falls back to
    memory leaves a trace in the real failopen counters."""
    from problem1_rag import failopen as fo
    fo.reset_for_tests()
    try:
        calls = []
        _rpc_client(monkeypatch, calls, fail="transport")
        assert ob.try_consume(MODEL) is True
        assert fo.get_counts().get("orpheus_budget_rpc") == 1
    finally:
        fo.reset_for_tests()


# --- N-27: one shared llm core ---------------------------------------------


_LLM_VARS = ("LLM_API_KEY", "OPENAI_API_KEY", "LLM_BASE_URL", "LLM_MODEL",
             "NVIDIA_API_KEY", "NVIDIA_MODEL", "GEMINI_API_KEY",
             "GROQ_UTILITY_MODEL", "GROQ_FAILOVER_MODEL")


def _five_llm_modules():
    import shared_llm as shared
    from problem1_rag import llm as p1
    from problem2_audio import llm as p2
    from problem3_agent import llm as p3
    from problem4_inclusive import llm as p4
    from problem5_extraction import llm as p5
    return shared, (p1, p2, p3, p4, p5)


def test_shared_llm_core_used_by_all_five_copies():
    """N-27: every llm.py imports the same shared_llm module
    object, and the shared constants agree across all five."""
    shared, modules = _five_llm_modules()
    assert shared.PROMPT_CHAR_BUDGET == 90_000
    for mod in modules:
        assert mod.shared_llm is shared
        assert mod.PROMPT_CHAR_BUDGET == shared.PROMPT_CHAR_BUDGET
        assert mod.TIMEOUT_S == shared.TIMEOUT_S
        assert mod.MAX_RETRIES == shared.MAX_RETRIES
        assert mod.NVIDIA_DEFAULT_MODEL == shared.NVIDIA_DEFAULT_MODEL
        assert mod.GEMINI_CHAIN_MODEL == shared.GEMINI_CHAIN_MODEL


def test_groq_failover_entry_only_where_it_belongs(monkeypatch):
    """Unlisted Groq endpoint (api.groq.com — not the
    groq.example.com test fake): p1/p3 chains gain the
    groq-120b failover entry, p2/p4/p5 chains do not."""
    shared, (p1, p2, p3, p4, p5) = _five_llm_modules()
    for name in _LLM_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("LLM_API_KEY", "groq-test-key")
    monkeypatch.setenv("LLM_MODEL", "qwen/qwen3.8-27b")
    assert [e["name"] for e in p1.resolve_llm_chain()] == [
        "primary", "groq-120b"]
    assert [e["name"] for e in p3.resolve_llm_chain()] == [
        "primary", "groq-120b"]
    for mod in (p2, p4, p5):
        assert [e["name"] for e in mod.resolve_llm_chain()] == [
            "primary"]


def _otpm_post(monkeypatch, calls):
    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(url)
        raise Exception(
            "429 Too Many Requests: rate limit reached for model "
            "`qwen/qwen3.8-27b` on output tokens per minute "
            "(OTPM): Limit 1000, Used 992, Requested 75.")
    monkeypatch.setattr(httpx, "post", fake_post)


def test_otpm_429_fails_over_immediately_in_p1(monkeypatch):
    """P1 keeps the §88 behaviour through the shared engine:
    an OTPM 429 is tried ONCE and fails over at once — no
    60 s wait, no retry on the same provider."""
    shared, (p1, p2, p3, p4, p5) = _five_llm_modules()
    for name in _LLM_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_BASE_URL", "https://fake.example/v1")
    monkeypatch.setenv("LLM_API_KEY", "fake-key")
    sleeps = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(p1, "_throttle", lambda *a, **k: None)
    calls = []
    _otpm_post(monkeypatch, calls)
    with pytest.raises(RuntimeError):
        p1.chat([{"role": "user", "content": "hi"}])
    assert len(calls) == 1
    assert [s for s in sleeps if s >= 60] == []


def test_otpm_429_keeps_legacy_backoff_in_p2(monkeypatch):
    """P2 keeps its legacy behaviour through the shared engine:
    no OTPM detection — a 429 (OTPM wording included) is
    retried with the 10 s / 20 s backoff, 3 attempts total."""
    shared, (p1, p2, p3, p4, p5) = _five_llm_modules()
    for name in _LLM_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_BASE_URL", "https://fake.example/v1")
    monkeypatch.setenv("LLM_API_KEY", "fake-key")
    sleeps = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(p2, "_throttle", lambda *a, **k: None)
    calls = []
    _otpm_post(monkeypatch, calls)
    with pytest.raises(RuntimeError):
        p2.chat([{"role": "user", "content": "hi"}])
    assert len(calls) == 3
    assert sleeps == [10.0, 20.0]


def test_llm_imports_standalone_from_problem_folder():
    """The sys.path bootstrap in each llm.py: `import llm`
    works when run from inside a problem folder (the flow
    run.py documents)."""
    root = Path(__file__).resolve().parents[2]
    for problem in ("problem2_audio", "problem5_extraction"):
        proc = subprocess.run(
            [sys.executable, "-c",
             "import llm; print(llm.chat.__name__)"],
            cwd=str(root / "src" / problem), capture_output=True, text=True,
            timeout=60)
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == "chat"
