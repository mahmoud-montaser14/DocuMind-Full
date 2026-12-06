"""Prompt-size guard, provider error bodies and free reply length
(Problem 3 — decision 66-fix). No real API calls: httpx.post is
faked and time.sleep is a no-op, so the throttle/retries cost
nothing.
"""
import sys
import time
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem3_agent import llm

_VARS = ("LLM_API_KEY", "OPENAI_API_KEY", "LLM_BASE_URL", "LLM_MODEL",
         "NVIDIA_API_KEY", "NVIDIA_MODEL", "GEMINI_API_KEY")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in _VARS:
        monkeypatch.delenv(name, raising=False)
    # One fake provider only, so the chain never leaves it.
    monkeypatch.setenv("LLM_BASE_URL", "https://fake.example/v1")
    monkeypatch.setenv("LLM_API_KEY", "fake-key")
    monkeypatch.setenv("LLM_MODEL", "fake-model")
    monkeypatch.setattr(time, "sleep", lambda *a, **k: None)
    yield


class _FakeResp:
    """200 returns content; >=400 raises a genuine httpx error
    whose .response carries the body, like the real provider."""

    def __init__(self, status=200, content="ok"):
        self.status_code = status
        self._content = content

    def raise_for_status(self):
        if self.status_code >= 400:
            req = httpx.Request(
                "POST", "https://fake.example/v1/chat/completions")
            resp = httpx.Response(self.status_code, text=self._content,
                                  request=req)
            resp.raise_for_status()

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


def _capture(monkeypatch, status=200, content="ok"):
    seen = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        seen["url"] = url
        seen["json"] = json
        return _FakeResp(status, content)

    monkeypatch.setattr(httpx, "post", fake_post)
    return seen


def _total(msgs):
    return sum(len(str(m.get("content") or "")) for m in msgs)


def test_guard_passes_small_prompt_unchanged():
    msgs = [{"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hello"}]
    out = llm._guard_prompt_size(msgs)
    assert out == msgs
    assert _total(out) == len("Be brief.") + len("Hello")


def test_guard_drops_oldest_history_first():
    msgs = ([{"role": "system", "content": "sys"}]
            + [{"role": "user", "content": "turn-%d-" % i + "x" * 30000}
               for i in range(4)]
            + [{"role": "user", "content": "final question"}])
    assert _total(msgs) > llm.PROMPT_CHAR_BUDGET
    out = llm._guard_prompt_size(msgs)
    assert _total(out) <= llm.PROMPT_CHAR_BUDGET
    assert out[0] == {"role": "system", "content": "sys"}
    assert out[-1]["content"] == "final question"
    # The oldest turns are gone; the newest ones survive.
    assert not any("turn-0-" in str(m.get("content") or "") for m in out)
    assert any("turn-3-" in str(m.get("content") or "") for m in out)


def test_guard_truncates_single_huge_message_keeping_tail():
    big = "A" * 100_000 + "THE-QUESTION?"
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": big}]
    out = llm._guard_prompt_size(msgs)
    assert _total(out) <= llm.PROMPT_CHAR_BUDGET
    assert out[-1]["content"].endswith("THE-QUESTION?")
    assert out[-1]["content"].startswith("[...truncated...]")
    assert out[0] == {"role": "system", "content": "sys"}


def test_guard_does_not_mutate_input():
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": "y" * 100_000}]
    before = [dict(m) for m in msgs]
    llm._guard_prompt_size(msgs)
    assert msgs == before


def test_chat_truncates_oversized_prompt_and_still_calls(monkeypatch, caplog):
    msgs = ([{"role": "system", "content": "sys"}]
            + [{"role": "user", "content": "turn-%d-" % i + "x" * 30000}
               for i in range(4)]
            + [{"role": "user", "content": "final question"}])
    seen = _capture(monkeypatch)
    with caplog.at_level("WARNING"):
        reply = llm.chat(msgs)
    assert reply == "ok"
    sent = seen["json"]["messages"]
    assert _total(sent) <= llm.PROMPT_CHAR_BUDGET
    assert sent[0]["role"] == "system"
    assert sent[-1]["content"] == "final question"
    assert "dropped" in caplog.text


def test_chat_surfaces_provider_error_body(monkeypatch):
    body = "A" * 500 + "TAIL-MARKER-12345"
    seen = _capture(monkeypatch, status=413, content=body)
    with pytest.raises(RuntimeError) as excinfo:
        llm.chat([{"role": "user", "content": "hi"}])
    msg = str(excinfo.value)
    assert "413" in msg
    assert "A" * 500 in msg
    assert "TAIL-MARKER-12345" not in msg
    assert seen["json"]["model"] == "fake-model"


def test_chat_default_omits_max_tokens(monkeypatch):
    # Free reply length: no cap unless the caller passed one.
    seen = _capture(monkeypatch)
    llm.chat([{"role": "user", "content": "hi"}])
    assert "max_tokens" not in seen["json"]


def test_chat_explicit_max_tokens_is_sent(monkeypatch):
    seen = _capture(monkeypatch)
    llm.chat([{"role": "user", "content": "hi"}], max_tokens=128)
    assert seen["json"]["max_tokens"] == 128


def test_chat_exclude_skips_named_provider(monkeypatch):
    """Fix round 11: chat(exclude={...}) never calls the
    excluded provider. The DeepThink rewrite must never be
    done by the reasoning model (nvidia) — on round-10 code
    there was no exclude, so a primary 429 failed over to it
    silently and its garbled Arabic came back as the rewrite."""
    monkeypatch.setenv("NVIDIA_API_KEY", "fake-nvidia-key")
    monkeypatch.setenv("NVIDIA_MODEL", "fake-nvidia-model")
    seen = {"urls": []}

    def fake_post(url, headers=None, json=None, timeout=None):
        seen["urls"].append(url)
        if "nvidia" in url:
            return _FakeResp(200, "from-nvidia")
        return _FakeResp(200, "from-primary")

    monkeypatch.setattr(httpx, "post", fake_post)
    msgs = [{"role": "user", "content": "hi"}]
    # No exclusion: the primary answers.
    assert llm.chat(msgs) == "from-primary"
    assert "fake.example" in seen["urls"][-1]
    # Primary excluded: the call goes to NVIDIA, never the
    # primary — and the answer is NVIDIA's.
    before = len(seen["urls"])
    assert llm.chat(msgs, exclude={"primary"}) == "from-nvidia"
    assert "nvidia" in seen["urls"][-1]
    assert not any("fake.example" in u
                   for u in seen["urls"][before:])
    # Everything excluded: an honest error, not a silent
    # fallthrough to an excluded provider.
    with pytest.raises(RuntimeError):
        llm.chat(msgs, exclude={"primary", "nvidia"})
