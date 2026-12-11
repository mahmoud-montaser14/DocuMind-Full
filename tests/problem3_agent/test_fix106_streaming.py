"""§106 — streaming visibility contract tests (worker D).

§105 shipped SSE (POST /agent/chat/stream, POST /qa/ask/stream) but the
?v=105 live-verify showed replies do NOT render token-by-token in the
browser: only "يكتب…" is shown, then the full answer appears at once.
Live curl probes (2026-12-08 ~04:42 EET, see
hidden_files/section106/worker-d-streaming-spec.md) prove the SERVER
does stream incrementally on Vercel — tokens arrived spread over ~1 s,
first token 2.3-9.1 s after request start (pre-generation work dominates)
— so these tests pin the server side of the contract that must NEVER
regress into a buffer-then-dump:

  1. token events arrive INCREMENTALLY (spread over time, first token
     well before `done`), through the bare router AND through the real
     main.app middleware stack (BaseHTTPMiddleware security headers +
     lazy agent router).
  2. `done` carries the FULL final JSON, deep-equal to what the turn
     returned (the client renders badges/sources/thinking from it).
  3. a provider that already emitted deltas is never retried (three-
     provider walk: pre-delta failures retry, mid-stream failure does
     not, the next provider wins).
  4. an error mid-stream is an `error` event after the tokens already
     sent — never a silent close, never a `done`.

Plus one TDD-red pin (test_chat_stream_progress_events_reach_client):
it FAILS until fix F-106-1 (progress events) lands, because tutor
turns emit zero token events today — see the spec file. It is kept in
this file so the fix has its regression test from the start; do not
delete it to make the suite green — land the fix instead.

No live LLM calls: every test fakes handle_message / stream_provider.
Run ONLY this file as the smoke check (Mahmoud's 01:30 EET testing
rule — no full suite, no harness).
"""
import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import shared_llm
from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem3_agent.app import router as agent_router

app = FastAPI()
app.include_router(agent_router)
client = TestClient(app)

PROVIDER_A = {"name": "primary", "base_url": "https://a.example.com/v1",
              "model": "qwen", "api_key": "k1"}
PROVIDER_B = {"name": "second", "base_url": "https://b.example.com/v1",
              "model": "nemotron", "api_key": "k2"}
PROVIDER_C = {"name": "third", "base_url": "https://c.example.com/v1",
              "model": "llama", "api_key": "k3"}
MESSAGES = [{"role": "user", "content": "hi"}]


def _read_frames(resp):
    """Read an SSE stream incrementally, returning
    [(event, data-dict, arrival-monotonic), ...] in arrival order.
    A chunk may split a frame, so frames are reassembled from the
    buffer and timestamped only when complete — the timestamp is
    what proves incremental delivery (a buffering server would
    deliver every frame at the same instant, at the end)."""
    frames = []
    buf = ""
    for chunk in resp.iter_text():
        buf += chunk
        while "\n\n" in buf:
            raw, buf = buf.split("\n\n", 1)
            name = None
            data_lines = []
            for line in raw.split("\n"):
                if line.startswith("event:"):
                    name = line[len("event:"):].strip()
                elif line.startswith("data:"):
                    data_lines.append(
                        line[len("data:"):].lstrip(" "))
            if name is not None and data_lines:
                frames.append((name, json.loads("".join(data_lines)),
                               time.monotonic()))
    return frames


def _fake_handle_delayed(session_id, message, free=False,
                           on_token=None, **kwargs):
    """Emits 3 tokens 0.2 s apart, then returns the full payload.
    Any endpoint/middleware that buffers the response would deliver
    all 3 tokens and `done` in one instant at the end.
    NOTE: on_token must be a NAMED parameter — the endpoint
    feature-detects it via inspect.signature (a **kwargs-only fake
    is never passed the callback)."""
    if on_token is not None:
        for piece in ("The ", "answer ", "is 4."):
            on_token(piece)
            time.sleep(0.2)
    return {"reply": "The answer is 4.", "chat_mode": "free",
            "mode": "llm", "thinking": None,
            "data": {"free_chat": {"grounded": False}}}


# --- 1. tokens arrive incrementally ---------------------------------------


def test_chat_stream_tokens_arrive_incrementally(monkeypatch):
    """First token lands well before `done`; the three tokens are
    spread over >= 0.3 s (the 0.2 s sleeps). A buffering layer
    anywhere between the generator and the socket would collapse
    all arrivals into one instant and fail this test."""
    monkeypatch.setattr("problem3_agent.app.handle_message",
                        _fake_handle_delayed)
    t0 = time.monotonic()
    with client.stream("POST", "/agent/chat/stream",
                       json={"session_id": "s1", "message": "hi",
                             "free": True}) as resp:
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"].startswith(
            "text/event-stream")
        frames = _read_frames(resp)
    assert [f[0] for f in frames] == ["token", "token", "token",
                                      "done"]
    assert [f[1] for f in frames[:3]] == [
        {"text": "The "}, {"text": "answer "}, {"text": "is 4."}]
    first_token_at, done_at = frames[0][2], frames[-1][2]
    assert first_token_at - t0 < done_at - first_token_at, \
        "first token must arrive well before done"
    assert done_at - first_token_at >= 0.3, \
        f"tokens spread only {done_at - first_token_at:.2f}s — " \
        "the stream was buffered and dumped at the end"
    assert frames[-1][1]["reply"] == "The answer is 4."


def test_chat_stream_tokens_arrive_incrementally_through_main_app(
        monkeypatch):
    """Same contract through the REAL app: _SecurityHeadersMiddleware
    (BaseHTTPMiddleware) + the lazy /agent router. If any middleware
    in main.py ever buffers the body, this test — not the bare-router
    one above — is the one that catches it."""
    import main as main_app

    monkeypatch.setattr("problem3_agent.app.handle_message",
                        _fake_handle_delayed)
    real_client = TestClient(main_app.app)
    t0 = time.monotonic()
    with real_client.stream(
            "POST", "/agent/chat/stream",
            json={"session_id": "s1", "message": "hi",
                  "free": True}) as resp:
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"].startswith(
            "text/event-stream")
        frames = _read_frames(resp)
    assert [f[0] for f in frames] == ["token", "token", "token",
                                      "done"]
    first_token_at, done_at = frames[0][2], frames[-1][2]
    assert done_at - first_token_at >= 0.3, \
        f"tokens spread only {done_at - first_token_at:.2f}s " \
        "through main.app — a middleware buffered the stream"
    assert frames[-1][1]["reply"] == "The answer is 4."


# --- 2. done is the full final JSON ---------------------------------------


def test_chat_stream_done_is_the_full_final_json(monkeypatch):
    """`done` is deep-equal to the turn's return value — nested
    data included — never a summary of it. The client renders
    badges/sources/thinking from this payload alone."""
    full = {
        "reply": "The answer is 4.", "chat_mode": "tutor",
        "mode": "llm", "thinking": "step 1... step 2...",
        "thinking_note": None,
        "trace": [{"step": 1, "action": "free_chat",
                   "reason": "free chat"}],
        "grounding": {"grounded": True, "source": "web search",
                      "verified": True},
        "data": {"free_chat": {
            "grounded": True, "verified": True,
            "search": {"used": True, "query": "q",
                       "sources": [
                           {"title": "Example source",
                            "url": "https://example.com/a"},
                           {"title": "Second",
                            "url": "https://example.com/b"}]},
            "needs_documents": False}},
    }

    def fake_handle(session_id, message, free=False, on_token=None,
                    **kwargs):
        if on_token is not None:
            on_token("The answer is 4.")
        return dict(full)

    monkeypatch.setattr("problem3_agent.app.handle_message",
                        fake_handle)
    r = client.post("/agent/chat/stream",
                    json={"session_id": "s1", "message": "hi",
                          "free": True})
    assert r.status_code == 200, r.text
    frames = _read_frames(r)
    assert [f[0] for f in frames] == ["token", "done"]
    assert frames[-1][1] == full


# --- 3. no retry after the first delta ------------------------------------


def test_run_chain_never_retries_provider_after_first_delta(
        monkeypatch):
    """Three-provider walk: A fails BEFORE any delta on all 3
    attempts (retried, nothing was shown); B emits one delta then
    dies (NOT retried — a retry would re-emit the prefix); C
    streams its full reply and wins. Call counts pin the rule."""
    attempts: dict[str, int] = {}
    seen: list[str] = []

    def fake_stream(provider, messages, temperature, max_tokens,
                    *, timeout_s=None, on_token=None):
        name = provider["name"]
        attempts[name] = attempts.get(name, 0) + 1
        if name == "primary":
            raise RuntimeError("connect reset before first token")
        if name == "second":
            on_token("b-part ")
            raise RuntimeError("connection reset mid-stream")
        on_token("c-full")
        return "c-full"

    monkeypatch.setattr(shared_llm, "stream_provider", fake_stream)

    def _never_call_fn(*args, **kwargs):
        raise AssertionError("call_fn must not run on the stream path")

    content, name = shared_llm.run_chain(
        [PROVIDER_A, PROVIDER_B, PROVIDER_C], MESSAGES,
        call_fn=_never_call_fn, guard_fn=lambda m: m,
        max_attempts=3, on_token=seen.append)
    assert (content, name) == ("c-full", "third")
    assert attempts == {"primary": 3, "second": 1, "third": 1}, \
        "A retried pre-delta, B never retried after emitting, " \
        "C tried once"
    # Emitted deltas stay emitted; the winner's reply follows.
    assert seen == ["b-part ", "c-full"]


# --- 4. error mid-stream ---------------------------------------------------


def test_chat_stream_error_after_tokens(monkeypatch):
    """Tokens already sent stay sent; the failure is an `error`
    event and there is NO `done` — the client must fall back to
    the non-stream call instead of rendering a partial reply as
    final."""

    def fake_handle(session_id, message, free=False, on_token=None,
                    **kwargs):
        if on_token is not None:
            on_token("partial ")
            on_token("answer ")
        raise RuntimeError("provider chain down mid-stream")

    monkeypatch.setattr("problem3_agent.app.handle_message",
                        fake_handle)
    r = client.post("/agent/chat/stream",
                    json={"session_id": "s1", "message": "hi",
                          "free": True})
    assert r.status_code == 200, r.text
    frames = _read_frames(r)
    assert [f[0] for f in frames] == ["token", "token", "error"]
    assert frames[0][1] == {"text": "partial "}
    assert frames[1][1] == {"text": "answer "}
    assert frames[2][1] == {"message": "provider chain down mid-stream"}


# --- 5. progress events (TDD-RED until F-106-1 lands) ---------------------


def test_chat_stream_progress_events_reach_client(monkeypatch):
    """RED until fix F-106-1 lands (see the spec file): tutor turns
    emit ZERO token events today, so the client must get `progress`
    events (stage keys) to replace the dead 'يكتب…' wait with
    honest stage text. The endpoint feature-detects `on_progress`
    on handle_message exactly like it does `on_token` today; the
    fake below calls it twice, and the frames must arrive BEFORE
    `done`. If this test fails, the progress fix is not in — do
    not delete the test to make the suite green."""

    def fake_handle(session_id, message, free=False, on_token=None,
                    on_progress=None, **kwargs):
        if on_progress is not None:
            on_progress("search")
            on_progress("explain")
        if on_token is not None:
            on_token("The answer is 4.")
        return {"reply": "The answer is 4.", "chat_mode": "tutor",
                "mode": "llm", "thinking": None}

    monkeypatch.setattr("problem3_agent.app.handle_message",
                        fake_handle)
    r = client.post("/agent/chat/stream",
                    json={"session_id": "s1", "message": "hi",
                          "free": True})
    assert r.status_code == 200, r.text
    frames = _read_frames(r)
    assert [f[0] for f in frames] == ["progress", "progress",
                                      "token", "done"]
    assert frames[0][1] == {"stage": "search"}
    assert frames[1][1] == {"stage": "explain"}
    assert frames[-1][1]["reply"] == "The answer is 4."
