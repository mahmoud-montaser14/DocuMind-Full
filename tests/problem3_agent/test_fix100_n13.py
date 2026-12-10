"""§100, N-13 — deadline-aware chat() / chat_with_reasoning().

- shared_llm.run_chain(deadline=...) divides the time left on the
  caller's overall deadline by the providers still to try (floor
  2 s per attempt — the same formula as
  agent._chain_walk_timeout), so a hung chain cannot exceed the
  deadline the way reusing `timeout_s` per provider could (N x
  timeout_s). A provider is never started past the deadline.
- chat_with_reasoning() takes `exclude` and honours it in its
  internal fallback walk (Groq stickiness), and bounds that walk
  by the reasoning timeout when no explicit deadline is given.

No network, no real keys: providers are fakes that honour the
timeout_s they are given (as httpx does) and then fail.
"""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import shared_llm
from problem3_agent import llm as llm_module


def _provider(name: str) -> dict:
    return {"name": name, "base_url": f"https://{name}.example/v1",
            "model": f"model-{name}", "api_key": f"key-{name}"}


# --- shared_llm.chain_walk_timeout --------------------------------------


def test_chain_walk_timeout_formula():
    """No deadline keeps the plain cap; otherwise the time left
    is divided by the providers still to try (and the attempts
    each gets), capped, floored at 2 s — the _chain_walk_timeout
    formula, with attempts=1 reducing to it exactly."""
    assert shared_llm.chain_walk_timeout(15.0, None, 4) == 15.0
    assert shared_llm.chain_walk_timeout(
        15.0, time.monotonic() + 40.0, 4) == pytest.approx(10.0, abs=0.05)
    assert shared_llm.chain_walk_timeout(
        15.0, time.monotonic() - 5.0, 4) == 2.0
    # The cap binds when the share exceeds it.
    assert shared_llm.chain_walk_timeout(
        5.0, time.monotonic() + 40.0, 4) == 5.0
    # Attempts divide the share too: 40 s left, 4 providers,
    # 2 attempts each -> 5 s per attempt.
    assert shared_llm.chain_walk_timeout(
        30.0, time.monotonic() + 40.0, 4,
        attempts=2) == pytest.approx(5.0, abs=0.05)


# --- shared_llm.run_chain(deadline=...) ---------------------------------


def test_run_chain_deadline_bounds_hung_providers():
    """(a) A hung 4-provider chain with an 8 s overall deadline
    returns within it: each provider gets 8/4 = 2 s (not the
    30 s cap), so the whole walk takes ~8 s instead of 120 s."""
    chain = [_provider(f"p{i}") for i in range(4)]
    seen: list[tuple[str, float | None]] = []

    def _hanging(provider, messages, temperature, max_tokens,
                 timeout_s=None, max_attempts=None, min_interval=None,
                 **extra):
        seen.append((provider["name"], timeout_s))
        time.sleep(timeout_s)
        raise TimeoutError(f"{provider['name']} hung")

    start = time.monotonic()
    with pytest.raises(RuntimeError, match="all configured providers"):
        shared_llm.run_chain(
            chain, [{"role": "user", "content": "hi"}],
            call_fn=_hanging, guard_fn=lambda msgs: msgs,
            timeout_s=30.0, max_attempts=1,
            deadline=time.monotonic() + 8.0)
    elapsed = time.monotonic() - start
    assert [t for _, t in seen] == pytest.approx([2.0] * 4, abs=0.05)
    assert 7.0 <= elapsed < 12.0


def test_run_chain_no_deadline_keeps_per_provider_timeout():
    """Without a deadline the walk is unchanged: every provider
    gets the plain `timeout_s` cap."""
    chain = [_provider("p0"), _provider("p1")]
    seen: list[float | None] = []

    def _failing(provider, messages, temperature, max_tokens,
                 timeout_s=None, max_attempts=None, min_interval=None,
                 **extra):
        seen.append(timeout_s)
        raise RuntimeError(f"{provider['name']} down")

    with pytest.raises(RuntimeError, match="all configured providers"):
        shared_llm.run_chain(
            chain, [{"role": "user", "content": "hi"}],
            call_fn=_failing, guard_fn=lambda msgs: msgs,
            timeout_s=30.0, max_attempts=1)
    assert seen == [30.0, 30.0]


def test_run_chain_deadline_spent_starts_no_provider():
    """A walk past its deadline never starts a provider."""
    chain = [_provider("p0")]

    def _must_not_run(*args, **kwargs):
        raise AssertionError("no provider may be tried past the deadline")

    with pytest.raises(RuntimeError, match="deadline spent"):
        shared_llm.run_chain(
            chain, [{"role": "user", "content": "hi"}],
            call_fn=_must_not_run, guard_fn=lambda msgs: msgs,
            deadline=time.monotonic() - 1.0)


# --- llm.chat(deadline=...) ---------------------------------------------


def test_chat_forwards_deadline_to_chain_walk(monkeypatch):
    """The p3 chat() wrapper forwards `deadline` to run_chain:
    a hung 3-provider chain with a 6 s deadline takes ~6 s
    (2 s per provider), not 3 x 30 s."""
    chain = [_provider(f"p{i}") for i in range(3)]
    monkeypatch.setattr("problem3_agent.llm.resolve_llm_chain",
                        lambda: chain)
    seen: list[tuple[str, float | None]] = []

    def _hanging(provider, messages, temperature, max_tokens,
                 min_interval=None, timeout_s=None, max_attempts=None):
        seen.append((provider["name"], timeout_s))
        time.sleep(timeout_s)
        raise TimeoutError(f"{provider['name']} hung")

    monkeypatch.setattr("problem3_agent.llm._call_provider", _hanging)
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="all configured providers"):
        llm_module.chat([{"role": "user", "content": "hi"}],
                        timeout_s=30.0, max_attempts=1,
                        deadline=time.monotonic() + 6.0)
    elapsed = time.monotonic() - start
    assert [t for _, t in seen] == pytest.approx([2.0] * 3, abs=0.05)
    assert 5.0 <= elapsed < 10.0


# --- llm.chat_with_reasoning(exclude=..., deadline=...) -----------------


def _reasoning_chain() -> list[dict]:
    return [
        {"name": "primary",
         "base_url": "https://primary.example/v1",
         "model": "qwen/qwen3.8-27b", "api_key": "key-1"},
        {"name": "nvidia",
         "base_url": "https://integrate.api.nvidia.com/v1",
         "model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
         "api_key": "key-2"},
        {"name": "gemini",
         "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
         "model": "gemini-3.5-flash-lite", "api_key": "key-3"},
    ]


def test_chat_with_reasoning_fallback_honours_exclude(monkeypatch):
    """(b) `exclude` is honoured inside chat_with_reasoning's
    fallback walk: with primary excluded, the walk tries
    gemini (answers) — primary is never tried, even though it
    is first in the chain. Stage B: the walk ALSO skips the
    just-failed reasoning provider (nvidia failed the reasoning
    attempt, so it is excluded from the fallback too) — the old
    assertion (tried == ["nvidia", "gemini"]) was the exact
    double-call the fix removes."""
    monkeypatch.setattr("problem3_agent.llm.resolve_llm_chain",
                        lambda: _reasoning_chain())
    reasoning_tried: list[str] = []

    def _failing_reasoning(provider, messages, temperature, max_tokens,
                           min_interval, **kwargs):
        reasoning_tried.append(provider["name"])
        raise RuntimeError("nvidia down")

    monkeypatch.setattr("problem3_agent.llm._call_provider_full",
                        _failing_reasoning)
    tried: list[str] = []

    def _fallback(provider, messages, temperature, max_tokens,
                  min_interval=None, timeout_s=None, max_attempts=None):
        tried.append(provider["name"])
        if provider["name"] == "nvidia":
            raise RuntimeError("nvidia down")
        return "gemini answer"

    monkeypatch.setattr("problem3_agent.llm._call_provider", _fallback)
    content, reasoning, used = llm_module.chat_with_reasoning(
        [{"role": "user", "content": "hi"}], exclude={"primary"})
    assert (content, reasoning, used) == ("gemini answer", None, False)
    assert reasoning_tried == ["nvidia"]
    assert tried == ["gemini"]
    assert "primary" not in tried
    assert "nvidia" not in tried


def test_chat_with_reasoning_exclude_skips_reasoning_provider(monkeypatch):
    """`exclude` also covers the reasoning attempt itself: with
    nvidia excluded, the reasoning model is never called and the
    fallback answers via the primary."""
    monkeypatch.setattr("problem3_agent.llm.resolve_llm_chain",
                        lambda: _reasoning_chain())
    monkeypatch.setattr(
        "problem3_agent.llm._call_provider_full",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("reasoning model must not be tried")))
    monkeypatch.setattr(
        "problem3_agent.llm._call_provider",
        lambda provider, messages, temperature, max_tokens,
        min_interval=None, timeout_s=None,
        max_attempts=None: "primary answer")
    content, reasoning, used = llm_module.chat_with_reasoning(
        [{"role": "user", "content": "hi"}], exclude={"nvidia"})
    assert (content, reasoning, used) == ("primary answer", None, False)


def test_chat_with_reasoning_fallback_walk_bounded_by_reasoning_timeout(
        monkeypatch):
    """(a, reasoning level) The internal fallback walk reuses the
    reasoning timeout as its OVERALL budget, not per provider:
    timeout_s=8 over the walk takes ~8 s total, not 8 s per
    provider. Stage B: the just-failed reasoning provider
    (nvidia) is excluded from the walk, so the walk covers 3
    providers (primary, gemini, openai) at ~8/3 s each instead
    of 4 at 2 s each — the total stays ~8 s."""
    chain = _reasoning_chain() + [
        {"name": "openai", "base_url": "https://api.openai.com/v1",
         "model": "gpt-4o-mini", "api_key": "key-4"},
    ]
    monkeypatch.setattr("problem3_agent.llm.resolve_llm_chain",
                        lambda: chain)
    monkeypatch.setattr(
        "problem3_agent.llm._call_provider_full",
        lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("nvidia down")))
    seen: list[tuple[str, float | None]] = []

    def _hanging(provider, messages, temperature, max_tokens,
                 min_interval=None, timeout_s=None, max_attempts=None):
        seen.append((provider["name"], timeout_s))
        time.sleep(timeout_s)
        raise TimeoutError(f"{provider['name']} hung")

    monkeypatch.setattr("problem3_agent.llm._call_provider", _hanging)
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="all configured providers"):
        llm_module.chat_with_reasoning(
            [{"role": "user", "content": "hi"}],
            timeout_s=8.0, max_attempts=1)
    elapsed = time.monotonic() - start
    assert [name for name, _ in seen] == ["primary", "gemini", "openai"]
    assert [t for _, t in seen] == pytest.approx([8.0 / 3] * 3,
                                                 abs=0.05)
    assert 7.0 <= elapsed < 12.0
