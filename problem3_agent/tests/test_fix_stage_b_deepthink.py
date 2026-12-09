"""Stage B (DeepThink fix round) — agent-side tests.

Mechanisms covered here (see docs/libraries-final-report.md §23):

1. The streaming parser drops reasoning carried in the SAME delta
   as content (shared_llm.parse_sse_line / stream_provider):
   a coding DeepThink turn over /agent/chat/stream whose
   reasoning arrives ONLY in combined deltas must yield
   deepthink_status == "ok" with non-empty thinking. FAILS
   pre-fix (no_thinking: the combined reasoning never survived
   the parser).
2. The reasoning attempt gets ONE bounded retry for transient
   failures (429 / 5xx / timeout) and the fallback walk never
   re-tries the just-failed reasoning provider; the failure cause
   is recorded for the trace.
3. Every early return in _node_free (and the sibling helpers
   that answer a turn) carries the deepthink trio with accurate
   values — "not_attempted" on a reroute, never a fake "ok" and
   never a missing key (the missing key was the live generic-note
   bug: the client falls back to its generic note exactly when
   no deepthink_status arrives).
5. The free-path echo reference is the DeepThink instruction
   only — thinking that reasons about the task ("explain the
   code") is not eaten as an echo of the mode instruction /
   code rules.

No live LLM calls: the provider stream is a fake httpx.stream,
the reasoning attempt is a fake provider call, and the fallback
chain is a fake chat. Topics/code are unlisted (a sum_list
function no bank ever saw).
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

from problem3_agent import free_router as free_router_module
from problem3_agent import llm as agent_llm
from problem3_agent.agent import (
    _ANSWER_DIRECTLY_INSTRUCTION,
    _EXPLAIN_CACHE,
    _TURN_DEADLINE,
    _sanitize_thinking,
    clear_sessions,
)
from problem3_agent.app import router as agent_router

app = FastAPI()
app.include_router(agent_router)
client = TestClient(app)

NVIDIA = {"name": "nvidia",
          "base_url": "https://nvidia.example.com/v1",
          "model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
          "api_key": "fake-key"}
PRIMARY = {"name": "primary",
           "base_url": "https://groq.example.com/v1",
           "model": "qwen/qwen3.8-27b", "api_key": "fake-key"}
CHAIN = [PRIMARY, NVIDIA]

CODE_QUESTION = (
    "Explain this Python function:\n\n"
    "```python\ndef sum_list(xs):\n    return sum(xs)\n```")
CODE_SYSTEM = (
    "You are a friendly, helpful general assistant chatting with "
    "the user. Explain code clearly and completely. Use fenced "
    "code blocks with the language tag. Refer to the real "
    "function and file names. Explain the code step by step.")
CODE_MESSAGES = [
    {"role": "system", "content": CODE_SYSTEM},
    {"role": "user", "content": CODE_QUESTION},
]
TASK_THINKING = (
    "First I need to explain the code: sum_list adds the numbers "
    "in a list. The function uses the built-in sum over the list. "
    "Nothing else is needed.")
TASK_ANSWER = (
    "Here is the explanation:\n\n"
    "```python\ndef sum_list(xs):\n    return sum(xs)\n```\n"
    "It returns the total.")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    clear_sessions()
    free_router_module._LLM_CACHE.clear()
    free_router_module._DOC_CACHE.clear()
    _EXPLAIN_CACHE.clear()
    _TURN_DEADLINE.set(None)
    agent_llm.last_reasoning_failure = None
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    yield
    clear_sessions()
    free_router_module._LLM_CACHE.clear()
    free_router_module._DOC_CACHE.clear()
    _EXPLAIN_CACHE.clear()
    _TURN_DEADLINE.set(None)
    agent_llm.last_reasoning_failure = None


def _read_frames(resp):
    """Read an SSE stream incrementally, returning
    [(event, data-dict), ...] in arrival order. A chunk may
    split a frame, so frames are reassembled from the buffer
    (the test_fix106_streaming.py pattern)."""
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
                    data_lines.append(line[len("data:"):].lstrip(" "))
            if name is not None and data_lines:
                frames.append((name, json.loads("".join(data_lines))))
    return frames


def _sse_events(text: str):
    """Parse a complete SSE body into [(event, json-data), ...]."""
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
                "POST", "https://nvidia.example.com/v1/chat/completions")
            response = httpx.Response(self.status_code,
                                      text=self._body,
                                      request=request)
            raise httpx.HTTPStatusError(
                f"{self.status_code} error", request=request,
                response=response)

    def iter_lines(self):
        yield from self._lines


def _fake_stream_factory(lines, status=200, body=""):
    def fake_stream(method, url, *, headers=None, json=None,
                    timeout=None):
        return _FakeStreamResponse(lines, status=status, body=body)

    return fake_stream


def _http_503():
    request = httpx.Request("POST", "https://nvidia.example.com/v1")
    response = httpx.Response(503, text="Service Unavailable",
                              request=request)
    return httpx.HTTPStatusError("503 Service Unavailable",
                                 request=request, response=response)


# --- 1. combined deltas over /agent/chat/stream -------------------------


def test_coding_deepthink_stream_combined_deltas_yields_ok(monkeypatch):
    """The live failure, end to end: a coding DeepThink turn
    whose reasoning model interleaves thinking with its answer,
    so EVERY reasoning fragment rides in a delta that also
    carries content. Pre-fix the parser dropped all of it and
    the turn reported no_thinking with a real answer; post-fix
    the done payload carries deepthink_status ok and the full
    thinking — including the task reasoning ("explain the
    code"), which the narrowed echo reference must not eat."""
    lines = [
        'data: {"choices": [{"delta": {"content": '
        '"Here is the explanation:\\n\\n", "reasoning_content": '
        '"First I need to explain the code: sum_list adds the '
        'numbers in a list."}}]}',
        'data: {"choices": [{"delta": {"content": '
        '"```python\\ndef sum_list(xs):\\n    return sum(xs)\\n'
        '```\\n", "reasoning_content": "The function uses the '
        'built-in sum over the list."}}]}',
        'data: {"choices": [{"delta": {"content": "It returns '
        'the total.", "reasoning_content": "Nothing else is '
        'needed."}}]}',
        "data: [DONE]",
    ]
    monkeypatch.setattr(httpx, "stream", _fake_stream_factory(lines))
    monkeypatch.setattr("problem3_agent.llm.resolve_llm_chain",
                        lambda: [NVIDIA])
    monkeypatch.setattr("problem3_agent.agent._rewrite_deepthink_answer",
                        lambda *a, **k: None)
    with client.stream("POST", "/agent/chat/stream",
                       json={"session_id": "sb-stream-1",
                             "message": CODE_QUESTION,
                             "mode": "coding",
                             "deepthink": True}) as resp:
        assert resp.status_code == 200, resp.text
        events = _read_frames(resp)
    kinds = [e for e, _ in events]
    assert "token" in kinds, events
    done = [d for e, d in events if e == "done"]
    assert len(done) == 1, events
    body = done[0]
    assert body["deepthink_status"] == "ok", body
    assert body["thinking"], body
    assert "explain the code" in body["thinking"], body
    assert "sum_list" in body["thinking"], body
    assert "It returns the total." in body["reply"], body


# --- 2. one bounded retry + no re-try of the failed provider ----------


def _fake_provider_fn(calls, behaviours):
    """behaviours: a list of ("raise", exc) / ("ok", result)
    consumed in order; every call is recorded."""
    def _fake(provider, messages, temperature, max_tokens,
              min_interval, **kwargs):
        calls.append(provider["name"])
        kind, value = behaviours.pop(0)
        if kind == "raise":
            raise value
        return value

    return _fake


def _fake_stream_fn(calls, behaviours):
    """behaviours: ("raise", exc) / ("emit_then_raise", exc, text)
    / ("ok", (content, reasoning)); the on_token callback is
    honoured so emission is observable."""
    def _fake(provider, messages, temperature, max_tokens,
              timeout_s=None, on_token=None, capture_reasoning=False):
        calls.append(provider["name"])
        kind, value = behaviours.pop(0)
        if kind == "raise":
            raise value
        if kind == "emit_then_raise":
            exc, text = value
            if on_token is not None:
                on_token(text)
            raise exc
        return value

    return _fake


def test_reasoning_transient_failure_retried_once_then_succeeds(
        monkeypatch):
    """A 503 on the reasoning attempt is retried once on the
    same provider; the retry succeeds, so the fallback chain
    never runs and the turn reports used=True."""
    calls: list[str] = []
    monkeypatch.setattr("problem3_agent.llm.resolve_llm_chain",
                        lambda: list(CHAIN))
    monkeypatch.setattr(
        "problem3_agent.llm._call_provider_full",
        _fake_provider_fn(
            calls, [("raise", RuntimeError(
                "LLM call failed after 1 attempts: "
                "503 Service Unavailable")),
                    ("ok", (TASK_ANSWER, TASK_THINKING))]))
    fallback = []
    monkeypatch.setattr("problem3_agent.llm.chat",
                        lambda *a, **k: fallback.append(k) or "fallback")
    content, reasoning, used = agent_llm.chat_with_reasoning(
        CODE_MESSAGES, timeout_s=20.0, max_attempts=1)
    assert (content, reasoning, used) == (
        TASK_ANSWER, TASK_THINKING, True)
    assert calls == ["nvidia", "nvidia"], calls
    assert fallback == []


def test_reasoning_transient_failure_twice_falls_back_without_nvidia(
        monkeypatch):
    """Two 503s in a row: the retry is spent, the fallback runs,
    and the fallback walk EXCLUDES the just-failed NVIDIA
    provider — the old walk re-tried it, calling NVIDIA twice
    for one failed turn."""
    calls: list[str] = []
    monkeypatch.setattr("problem3_agent.llm.resolve_llm_chain",
                        lambda: list(CHAIN))
    monkeypatch.setattr(
        "problem3_agent.llm._call_provider_full",
        _fake_provider_fn(
            calls, [("raise", RuntimeError(
                "LLM call failed after 1 attempts: "
                "503 Service Unavailable"))] * 2))
    seen: dict = {}

    def _fake_chat(messages, **kwargs):
        seen.update(kwargs)
        return "fallback answer"

    monkeypatch.setattr("problem3_agent.llm.chat", _fake_chat)
    content, reasoning, used = agent_llm.chat_with_reasoning(
        CODE_MESSAGES, timeout_s=20.0, max_attempts=1)
    assert (content, reasoning, used) == (
        "fallback answer", None, False)
    assert calls == ["nvidia", "nvidia"], calls
    assert "nvidia" in seen.get("exclude", set()), seen
    assert agent_llm.last_reasoning_failure is not None
    assert "503" in agent_llm.last_reasoning_failure


def test_reasoning_deterministic_failure_not_retried(monkeypatch):
    """A deterministic failure (no such model) is NOT retried —
    retrying it can only fail the same way. The fallback still
    excludes NVIDIA, and the cause is recorded."""
    calls: list[str] = []
    monkeypatch.setattr("problem3_agent.llm.resolve_llm_chain",
                        lambda: list(CHAIN))
    monkeypatch.setattr(
        "problem3_agent.llm._call_provider_full",
        _fake_provider_fn(
            calls, [("raise", RuntimeError("model not found"))]))
    seen: dict = {}

    def _fake_chat(messages, **kwargs):
        seen.update(kwargs)
        return "fallback answer"

    monkeypatch.setattr("problem3_agent.llm.chat", _fake_chat)
    _, _, used = agent_llm.chat_with_reasoning(
        CODE_MESSAGES, timeout_s=20.0, max_attempts=1)
    assert used is False
    assert calls == ["nvidia"], calls
    assert "nvidia" in seen.get("exclude", set()), seen
    assert "model not found" in (agent_llm.last_reasoning_failure or "")


def test_reasoning_otpm_not_retried(monkeypatch):
    """An OTPM 429 is NOT retried: the 60 s per-minute window
    cannot clear inside this request (§88 fails it over at
    once instead). One attempt, then the fallback."""
    calls: list[str] = []
    monkeypatch.setattr("problem3_agent.llm.resolve_llm_chain",
                        lambda: list(CHAIN))
    monkeypatch.setattr(
        "problem3_agent.llm._call_provider_full",
        _fake_provider_fn(
            calls, [("raise", shared_llm.OTPMExhausted(
                "provider nvidia hit its output-tokens-per-minute "
                "cap"))]))
    monkeypatch.setattr("problem3_agent.llm.chat",
                        lambda *a, **k: "fallback answer")
    _, _, used = agent_llm.chat_with_reasoning(
        CODE_MESSAGES, timeout_s=20.0, max_attempts=1)
    assert used is False
    assert calls == ["nvidia"], calls


def test_reasoning_stream_transient_before_emit_retried(monkeypatch):
    """Streaming path: a 503 before ANY delta is emitted is
    retried once, like the non-streaming path — nothing was
    shown yet, so no prefix can be re-emitted."""
    calls: list[str] = []
    monkeypatch.setattr("problem3_agent.llm.resolve_llm_chain",
                        lambda: list(CHAIN))
    monkeypatch.setattr(
        "shared_llm.stream_provider",
        _fake_stream_fn(
            calls, [("raise", _http_503()),
                    ("ok", (TASK_ANSWER, TASK_THINKING))]))
    monkeypatch.setattr("problem3_agent.llm.chat",
                        lambda *a, **k: "fallback answer")
    emitted: list[str] = []
    content, reasoning, used = agent_llm.chat_with_reasoning(
        CODE_MESSAGES, timeout_s=20.0, max_attempts=1,
        on_token=emitted.append)
    assert (content, reasoning, used) == (
        TASK_ANSWER, TASK_THINKING, True)
    assert calls == ["nvidia", "nvidia"], calls


def test_reasoning_stream_failure_after_emit_not_retried(monkeypatch):
    """Streaming path: a failure AFTER a delta was emitted is
    NEVER retried — a retry would re-emit the prefix the user
    already saw (the run_chain stream rule). The fallback runs
    with NVIDIA excluded."""
    calls: list[str] = []
    monkeypatch.setattr("problem3_agent.llm.resolve_llm_chain",
                        lambda: list(CHAIN))
    monkeypatch.setattr(
        "shared_llm.stream_provider",
        _fake_stream_fn(
            calls, [("emit_then_raise", (_http_503(), "partial "))]))
    seen: dict = {}

    def _fake_chat(messages, **kwargs):
        seen.update(kwargs)
        return "fallback answer"

    monkeypatch.setattr("problem3_agent.llm.chat", _fake_chat)
    emitted: list[str] = []
    _, _, used = agent_llm.chat_with_reasoning(
        CODE_MESSAGES, timeout_s=20.0, max_attempts=1,
        on_token=emitted.append)
    assert used is False
    assert calls == ["nvidia"], calls
    assert emitted == ["partial "], emitted
    assert "nvidia" in seen.get("exclude", set()), seen


def test_is_transient_llm_error_classification():
    """The retry gate: 429 / 5xx / timeout retry; deterministic
    errors and OTPM do not."""
    assert shared_llm.is_transient_llm_error(_http_503()) is True
    request = httpx.Request("POST", "https://nvidia.example.com/v1")
    response = httpx.Response(429, text="rate limited",
                              request=request)
    assert shared_llm.is_transient_llm_error(
        httpx.HTTPStatusError("429", request=request,
                              response=response)) is True
    assert shared_llm.is_transient_llm_error(
        httpx.ReadTimeout("timed out")) is True
    assert shared_llm.is_transient_llm_error(
        RuntimeError("LLM call failed after 1 attempts: "
                     "503 Service Unavailable")) is True
    assert shared_llm.is_transient_llm_error(
        shared_llm.OTPMExhausted("output tokens per minute")) is False
    assert shared_llm.is_transient_llm_error(
        RuntimeError("model not found")) is False
    assert shared_llm.is_transient_llm_error(
        RuntimeError("LLM returned an empty reply")) is False
    assert shared_llm.is_transient_llm_error(
        httpx.HTTPStatusError(
            "401", request=request,
            response=httpx.Response(401, request=request))) is False


# --- 3. early returns carry the deepthink trio --------------------------


def _router_fake(messages, temperature=0.0, max_tokens=1024,
                 min_interval=None, **kwargs):
    """Answers the free router's JSON classifier prompts only;
    any real answer generation is a test failure."""
    system = messages[0]["content"] if messages else ""
    if system.startswith("Answer with valid JSON only"):
        user = messages[-1]["content"] if messages else ""
        if "OWN uploaded documents" in user:
            return json.dumps({"needs_documents": True,
                               "confidence": 0.9,
                               "reason": "stubbed"})
        return json.dumps({"intent": "general_question",
                           "memory_keys": [],
                           "need_conversation_history": False,
                           "need_web_search": False,
                           "confidence": 0.85})
    raise AssertionError("no free answer may be generated here")


@pytest.fixture
def _no_answer(monkeypatch):
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _router_fake)
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kwargs: {"provider": None, "results": [],
                                   "failed": []})
    return None


def _chat(session_id, message, **extra):
    body = {"session_id": session_id, "message": message, "free": True}
    body.update(extra)
    r = client.post("/agent/chat", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_documents_pill_reroute_carries_not_attempted(_no_answer):
    """The live coding-mode case: DeepThink ON + Documents pill
    ON. The old return carried no deepthink_status at all, so
    the client fell back to its generic "DeepThink did not run"
    note. Now the reroute says reasoning was not attempted —
    and the effort rides along — so no note is shown."""
    body = _chat("sb-doc-pill", CODE_QUESTION, mode="coding",
                 deepthink=True, deepthink_effort="high",
                 use_documents=True)
    assert body["data"]["free_chat"]["needs_documents"] is True, body
    assert body["reply"] == "", body
    assert body["thinking"] is None, body
    assert body["deepthink_status"] == "not_attempted", body
    assert body["deepthink_effort"] == "high", body
    assert body["deepthink_verified"] is False, body


def test_documents_mode_reroute_carries_not_attempted(_no_answer):
    """Documents mode with DeepThink ON: same trio, same
    "not_attempted" — the caller runs the library search
    instead of a free answer."""
    body = _chat("sb-doc-mode", CODE_QUESTION, mode="documents",
                 deepthink=True, deepthink_effort="medium")
    assert body["data"]["free_chat"]["needs_documents"] is True, body
    assert body["deepthink_status"] == "not_attempted", body
    assert body["deepthink_effort"] == "medium", body
    assert body["deepthink_verified"] is False, body


def test_check_documents_reroute_carries_not_attempted(_no_answer):
    """Free mode + check_documents with a document question:
    the router says needs_documents, the node reroutes, and
    the trio says reasoning was not attempted."""
    body = _chat("sb-check-docs", "لخص لي الورق اللي رفعته امبارح",
                 mode="free", deepthink=True, check_documents=True)
    assert body["data"]["free_chat"]["needs_documents"] is True, body
    assert body["deepthink_status"] == "not_attempted", body
    assert body["deepthink_effort"] == "high", body
    assert body["deepthink_verified"] is False, body


def test_reroute_without_deepthink_carries_none_status(_no_answer):
    """No DeepThink requested: the trio still rides along, but
    the status stays None (the established "not requested"
    value) and the effort stays None."""
    body = _chat("sb-no-dt", CODE_QUESTION, mode="coding",
                 use_documents=True)
    assert body["data"]["free_chat"]["needs_documents"] is True, body
    assert body["deepthink_status"] is None, body
    assert body["deepthink_effort"] is None, body
    assert body["deepthink_verified"] is False, body


# --- 5. the narrowed echo reference -------------------------------------


def test_sanitize_thinking_keeps_task_reasoning():
    """Thinking that reasons about the TASK ("explain the
    code") survives: the echo reference is the DeepThink
    instruction only, so the mode instruction / code rules in
    the system message no longer eat it as an echo."""
    kept = _sanitize_thinking(
        TASK_THINKING, CODE_MESSAGES,
        echo_ref=_ANSWER_DIRECTLY_INSTRUCTION)
    assert kept is not None, kept
    assert "explain the code" in kept, kept
    assert "sum_list" in kept, kept


def test_sanitize_thinking_still_drops_instruction_echo():
    """The narrowing does not open the door to instruction
    echoes: thinking that only restates the DeepThink
    instruction itself is still dropped to None."""
    echo = ("Begin your response directly with the final answer "
            "in the requested language.")
    kept = _sanitize_thinking(
        echo, CODE_MESSAGES, echo_ref=_ANSWER_DIRECTLY_INSTRUCTION)
    assert kept is None, kept


def test_sanitize_thinking_without_echo_ref_keeps_old_reference():
    """No echo_ref: the old behaviour stands — all messages are
    the reference, so a verbatim echo of the system message is
    still dropped."""
    kept = _sanitize_thinking(CODE_SYSTEM, CODE_MESSAGES)
    assert kept is None, kept
