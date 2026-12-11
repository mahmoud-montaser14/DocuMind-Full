"""§perf (streaming round) — SSE streaming primitives + the
/agent/chat/stream endpoint.

No live LLM calls: the provider stream is a fake httpx.stream,
the chain walk uses a fake stream_provider, and the endpoint
uses a fake handle_message. Run ONLY this file as the smoke
check (Mahmoud's 01:30 EET testing rule — no full suite, no
harness).
"""
import json
import sys
import time
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import shared_llm
from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem3_agent.app import router as agent_router

app = FastAPI()
app.include_router(agent_router)
client = TestClient(app)

MESSAGES = [{"role": "user", "content": "hi"}]
PROVIDER_A = {"name": "primary", "base_url": "https://a.example.com/v1",
              "model": "qwen", "api_key": "k1"}
PROVIDER_B = {"name": "nvidia", "base_url": "https://b.example.com/v1",
              "model": "nemotron", "api_key": "k2"}


def _sse_events(text: str):
    """Parse an SSE body into [(event, json-data), ...]."""
    events = []
    cur_event = None
    cur_data: list[str] = []
    for line in text.splitlines():
        if line.startswith("event: "):
            cur_event = line[len("event: "):]
        elif line.startswith("data: "):
            cur_data.append(line[len("data: "):])
        elif line == "" and cur_event is not None:
            events.append((cur_event, json.loads("".join(cur_data))))
            cur_event, cur_data = None, []
    return events


# --- SSE parser ---------------------------------------------------------


def test_parse_sse_line_delta_done_and_noise():
    """Deltas in order, [DONE] terminator, and every line
    shape that must be skipped without raising."""
    assert shared_llm.parse_sse_line(
        'data: {"choices": [{"delta": {"content": "Hello "}}]}'
    ) == ("delta", "Hello ", None)
    assert shared_llm.parse_sse_line(
        'data: {"choices": [{"delta": {"content": "world"}}]}'
    ) == ("delta", "world", None)
    assert shared_llm.parse_sse_line("data: [DONE]") == (
        "done", None, None)
    # Noise: blank, non-data, empty data, malformed JSON,
    # usage-only final chunk, content None — all skipped.
    assert shared_llm.parse_sse_line("") == (None, None, None)
    assert shared_llm.parse_sse_line(": ping") == (None, None, None)
    assert shared_llm.parse_sse_line("data:") == (None, None, None)
    assert shared_llm.parse_sse_line("data: {not json") == (
        None, None, None)
    assert shared_llm.parse_sse_line(
        'data: {"choices": [], "usage": {}}') == (None, None, None)
    assert shared_llm.parse_sse_line(
        'data: {"choices": [{"delta": {"content": null}}]}'
    ) == (None, None, None)


def test_parse_sse_line_reasoning_capture():
    """reasoning_content / reasoning deltas are captured as
    reasoning — never mistaken for reply text."""
    assert shared_llm.parse_sse_line(
        'data: {"choices": [{"delta": '
        '{"reasoning_content": "let me think"}}]}'
    ) == ("reasoning", None, "let me think")
    assert shared_llm.parse_sse_line(
        'data: {"choices": [{"delta": {"reasoning": "plan"}}]}'
    ) == ("reasoning", None, "plan")
    # Stage B: a delta carrying BOTH keeps both — the old
    # shape returned ("delta", "hi") and silently dropped the
    # reasoning, so a turn whose reasoning model interleaved
    # thinking with its answer reported no_thinking with a
    # real answer. The reasoning now rides along with the
    # content instead of losing to it.
    assert shared_llm.parse_sse_line(
        'data: {"choices": [{"delta": {"content": "hi", '
        '"reasoning_content": "think"}}]}'
    ) == ("delta", "hi", "think")


# --- stream_provider (fake httpx.stream) --------------------------------


class _FakeStreamResponse:
    """Minimal httpx.stream response: iter_lines + raise_for_status."""

    def __init__(self, lines, status=200, body=""):
        self._lines = lines
        self.status_code = status
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            request = httpx.Request(
                "POST", "https://a.example.com/v1/chat/completions")
            response = httpx.Response(self.status_code,
                                      text=self._body,
                                      request=request)
            raise httpx.HTTPStatusError(
                f"{self.status_code} error", request=request,
                response=response)

    def iter_lines(self):
        yield from self._lines


def _fake_stream_factory(lines, status=200, body=""):
    seen = {}

    def fake_stream(method, url, *, headers=None, json=None,
                    timeout=None):
        seen["method"] = method
        seen["url"] = url
        seen["payload"] = json
        return _FakeStreamResponse(lines, status=status, body=body)

    fake_stream.seen = seen
    return fake_stream


def test_stream_provider_deltas_in_order_then_done(monkeypatch):
    """The full text arrives in order, on_token sees every
    delta in order, and lines after [DONE] are ignored."""
    lines = [
        'data: {"choices": [{"delta": {"content": "Hello "}}]}',
        'data: {"choices": [{"delta": {"content": "world"}}]}',
        'data: {"choices": [{"delta": {"content": "!"}}]}',
        "data: [DONE]",
        'data: {"choices": [{"delta": {"content": " LATE"}}]}',
    ]
    fake = _fake_stream_factory(lines)
    monkeypatch.setattr(httpx, "stream", fake)
    got = []
    content = shared_llm.stream_provider(
        PROVIDER_A, MESSAGES, 0.0, None, on_token=got.append)
    assert content == "Hello world!"
    assert got == ["Hello ", "world", "!"]
    assert fake.seen["payload"]["stream"] is True
    assert fake.seen["payload"]["model"] == "qwen"
    # No max_tokens cap is sent for a free-text reply.
    assert "max_tokens" not in fake.seen["payload"]


def test_stream_provider_reasoning_captured_not_emitted(monkeypatch):
    """capture_reasoning=True returns (content, reasoning);
    reasoning deltas never reach on_token."""
    lines = [
        'data: {"choices": [{"delta": '
        '{"reasoning_content": "thinking hard"}}]}',
        'data: {"choices": [{"delta": {"content": "answer"}}]}',
        "data: [DONE]",
    ]
    monkeypatch.setattr(httpx, "stream",
                        _fake_stream_factory(lines))
    got = []
    content, reasoning = shared_llm.stream_provider(
        PROVIDER_A, MESSAGES, 0.0, None, on_token=got.append,
        capture_reasoning=True)
    assert content == "answer"
    assert reasoning == "thinking hard"
    assert got == ["answer"]


def test_stream_provider_combined_deltas_keep_reasoning(monkeypatch):
    """Stage B: a reasoning model interleaving thinking with
    its answer puts BOTH in one delta — the reasoning must
    survive alongside the content, not lose to it. Before the
    fix the combined deltas returned their content only and
    the turn reported no_thinking with a real answer."""
    lines = [
        'data: {"choices": [{"delta": {"content": "Here is ", '
        '"reasoning_content": "first, explain the code"}}]}',
        'data: {"choices": [{"delta": {"content": "the answer", '
        '"reasoning_content": "then, name the function"}}]}',
        "data: [DONE]",
    ]
    monkeypatch.setattr(httpx, "stream",
                        _fake_stream_factory(lines))
    got = []
    content, reasoning = shared_llm.stream_provider(
        PROVIDER_A, MESSAGES, 0.0, None, on_token=got.append,
        capture_reasoning=True)
    assert content == "Here is the answer"
    assert reasoning == ("first, explain the code"
                         "then, name the function")
    # Only the content reaches on_token, in order.
    assert got == ["Here is ", "the answer"]


def test_stream_provider_otpm_raises_for_failover(monkeypatch):
    """An OTPM 429 mid-stream raises OTPMExhausted (the chain
    fails over at once, §88) instead of a plain error."""
    fake = _fake_stream_factory(
        [], status=429,
        body="Rate limit reached: output tokens per minute (OTPM)")
    monkeypatch.setattr(httpx, "stream", fake)
    with pytest.raises(shared_llm.OTPMExhausted):
        shared_llm.stream_provider(PROVIDER_A, MESSAGES, 0.0, None)


def test_stream_provider_empty_reply_raises(monkeypatch):
    """A stream that ends with no content is a failure (the
    chain moves on), not an empty answer."""
    monkeypatch.setattr(httpx, "stream",
                        _fake_stream_factory(["data: [DONE]"]))
    with pytest.raises(RuntimeError, match="empty reply"):
        shared_llm.stream_provider(PROVIDER_A, MESSAGES, 0.0, None)


# --- run_chain with on_token ---------------------------------------------


def _never_call_fn(*args, **kwargs):
    raise AssertionError("call_fn must not run on the stream path")


def test_run_chain_streams_and_fails_over_mid_stream(monkeypatch):
    """A provider that dies mid-stream is never retried (its
    deltas stay emitted); the next provider streams its own
    full reply and wins."""
    seen = []
    tried = []

    def fake_stream(provider, messages, temperature, max_tokens,
                    *, timeout_s=None, on_token=None):
        tried.append(provider["name"])
        if provider["name"] == "primary":
            on_token("partial ")
            raise RuntimeError("connection reset mid-stream")
        on_token("full ")
        on_token("answer")
        return "full answer"

    monkeypatch.setattr(shared_llm, "stream_provider", fake_stream)
    content, name = shared_llm.run_chain(
        [PROVIDER_A, PROVIDER_B], MESSAGES,
        call_fn=_never_call_fn, guard_fn=lambda m: m,
        on_token=seen.append)
    assert content == "full answer"
    assert name == "nvidia"
    # Emitted deltas stay emitted; the failover's full reply
    # follows them (the `done` payload is authoritative).
    assert seen == ["partial ", "full ", "answer"]
    assert tried == ["primary", "nvidia"]


def test_run_chain_stream_retries_before_any_delta(monkeypatch):
    """A provider that fails BEFORE emitting anything is
    retried like the non-stream path (nothing was shown)."""
    seen = []
    attempts = {"n": 0}

    def fake_stream(provider, messages, temperature, max_tokens,
                    *, timeout_s=None, on_token=None):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("connect reset before first token")
        on_token("ok")
        return "ok"

    monkeypatch.setattr(shared_llm, "stream_provider", fake_stream)
    content, name = shared_llm.run_chain(
        [PROVIDER_A], MESSAGES, call_fn=_never_call_fn,
        guard_fn=lambda m: m, max_attempts=2, on_token=seen.append)
    assert content == "ok"
    assert name == "primary"
    assert attempts["n"] == 2
    assert seen == ["ok"]


def test_run_chain_without_on_token_uses_call_fn():
    """on_token=None keeps the exact non-stream path (call_fn
    runs, nothing streams)."""
    def fake_call(provider, messages, temperature, max_tokens,
                  timeout_s=None, max_attempts=None, min_interval=None,
                  **extra):
        return "plain answer"

    content, name = shared_llm.run_chain(
        [PROVIDER_A, PROVIDER_B], MESSAGES, call_fn=fake_call,
        guard_fn=lambda m: m)
    assert (content, name) == ("plain answer", "primary")


# --- per-model throttle ----------------------------------------------------


@pytest.fixture(autouse=True)
def _clear_per_model_clocks():
    shared_llm._per_model_last_call_at.clear()
    yield
    shared_llm._per_model_last_call_at.clear()


def test_per_model_throttle_waits_only_same_model(monkeypatch):
    """A same-(provider, model) repeat waits out the spacing;
    a different model or a different provider does not wait
    at all (fake clock + fake sleep)."""
    now = [1000.0]
    sleeps: list[float] = []
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))
    shared_llm._per_model_last_call_at[("primary", "qwen")] = 999.0
    shared_llm.throttle_per_model("primary", "qwen")
    assert sleeps == [pytest.approx(6.0)]
    shared_llm.throttle_per_model("primary", "other-model")
    shared_llm.throttle_per_model("nvidia", "qwen")
    assert len(sleeps) == 1  # no wait for either other pair


def test_call_provider_per_model_throttle_skips_global(monkeypatch):
    """per_model_throttle=True never calls throttle_fn (the
    process-global clock is untouched); False calls it
    exactly as before."""
    resp = {"choices": [{"message": {"content": "hi"}}]}

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return resp

    monkeypatch.setattr(httpx, "post",
                        lambda *a, **k: _Resp())
    calls: list = []

    def fake_throttle(min_interval=None):
        calls.append(min_interval)

    content = shared_llm.call_provider(
        PROVIDER_A, MESSAGES, 0.0, None, throttle_fn=fake_throttle,
        throttle_mode="first", per_model_throttle=True,
        sleep=lambda s: None)
    assert content == "hi"
    assert calls == []
    assert ("primary", "qwen") in shared_llm._per_model_last_call_at
    content = shared_llm.call_provider(
        PROVIDER_A, MESSAGES, 0.0, None, throttle_fn=fake_throttle,
        throttle_mode="first", per_model_throttle=False,
        sleep=lambda s: None)
    assert content == "hi"
    assert calls == [None]  # default behaviour intact


def test_run_chain_per_model_throttle_skips_global_in_call_fn(monkeypatch):
    """run_chain(per_model_throttle=True) waits on the
    per-model clock and passes min_interval 0.0 into
    call_fn (no double wait); False passes the hook's value
    through untouched."""
    now = [1000.0]
    sleeps: list[float] = []
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))
    shared_llm._per_model_last_call_at[("primary", "qwen")] = 999.0
    seen_mi: list = []

    def fake_call(provider, messages, temperature, max_tokens,
                  timeout_s=None, max_attempts=None, min_interval=None,
                  **extra):
        seen_mi.append(min_interval)
        return "done"

    content, _ = shared_llm.run_chain(
        [PROVIDER_A], MESSAGES, call_fn=fake_call,
        guard_fn=lambda m: m, per_model_throttle=True)
    assert content == "done"
    assert sleeps == [pytest.approx(6.0)]
    assert seen_mi == [0.0]
    sleeps.clear()
    seen_mi.clear()
    content, _ = shared_llm.run_chain(
        [PROVIDER_A], MESSAGES, call_fn=fake_call,
        guard_fn=lambda m: m, min_interval=2.0,
        per_model_throttle=False)
    assert content == "done"
    assert sleeps == []
    assert seen_mi == [2.0]


# --- POST /agent/chat/stream ------------------------------------------------


def _fake_handle_streaming(session_id, message, free=False,
                           on_token=None, **kwargs):
    if on_token is not None:
        on_token("Hello ")
        on_token("world")
    return {"reply": "Hello world", "chat_mode": "free",
            "mode": "llm", "thinking": None}


def test_chat_stream_token_then_done(monkeypatch):
    """token events in order, then `done` with the FULL
    /chat payload (the client renders from done)."""
    monkeypatch.setattr("problem3_agent.app.handle_message",
                        _fake_handle_streaming)
    r = client.post("/agent/chat/stream",
                    json={"session_id": "s1", "message": "hi",
                          "free": True})
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/event-stream")
    events = _sse_events(r.text)
    assert events[0] == ("token", {"text": "Hello "})
    assert events[1] == ("token", {"text": "world"})
    assert events[2][0] == "done"
    assert events[2][1]["reply"] == "Hello world"
    assert events[2][1]["chat_mode"] == "free"
    assert len(events) == 3


def test_chat_stream_without_on_token_returns_done_only(monkeypatch):
    """When handle_message has no on_token parameter yet (the
    tutor worker's change not landed), the endpoint still
    returns the done payload — no tokens, no 500."""

    def fake_handle(session_id, message, **kwargs):
        return {"reply": "Hello world", "chat_mode": "free",
                "mode": "llm"}

    monkeypatch.setattr("problem3_agent.app.handle_message",
                        fake_handle)
    r = client.post("/agent/chat/stream",
                    json={"session_id": "s1", "message": "hi",
                          "free": True})
    assert r.status_code == 200, r.text
    events = _sse_events(r.text)
    assert events == [("done", {"reply": "Hello world",
                                "chat_mode": "free", "mode": "llm"})]


def test_chat_stream_error_event(monkeypatch):
    """A turn failure is an `error` event, not a bare 500."""

    def fake_handle(session_id, message, **kwargs):
        raise RuntimeError("provider chain down")

    monkeypatch.setattr("problem3_agent.app.handle_message",
                        fake_handle)
    r = client.post("/agent/chat/stream",
                    json={"session_id": "s1", "message": "hi",
                          "free": True})
    assert r.status_code == 200, r.text
    assert _sse_events(r.text) == [
        ("error", {"message": "provider chain down"})]


def test_chat_stream_validates_like_chat(monkeypatch):
    """Empty message / unknown mode are real 400s before the
    stream starts, exactly like /chat."""
    monkeypatch.setattr("problem3_agent.app.handle_message",
                        _fake_handle_streaming)
    r = client.post("/agent/chat/stream",
                    json={"session_id": "s1", "message": "  ",
                          "free": True})
    assert r.status_code == 400
    r = client.post("/agent/chat/stream",
                    json={"session_id": "s1", "message": "hi",
                          "chat_mode": "nope"})
    assert r.status_code == 400
