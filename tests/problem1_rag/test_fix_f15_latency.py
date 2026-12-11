"""F15 latency round — server levers.

The Egyptian (tiny-voca) voice arrived very late on the
phone (2026-12-11). Server side of the fix, proven here
with fakes only (NO live LLM calls):

1. Diacritize fail-fast: a plain 429 never eats the §88
   10 s wait when max_429_wait_s=0 — the provider is
   abandoned at once so the chain fails over. Default
   (None) keeps the §88 wait exactly, so every other
   caller is unchanged.
2. Gemini-first routing: llm.chat(prefer_provider="gemini")
   tries the Gemini chain entry first, the rest in normal
   order; a missing name leaves the order untouched.
3. Diacritize completeness validation: a clearly
   incomplete reply (near-zero tashkeel density, or
   truncated) is retried ONCE on the next provider inside
   the same deadline; the better reply is served; a good
   reply never triggers the retry.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import shared_llm  # noqa: E402
from problem1_rag import diacritize, llm  # noqa: E402

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

app = FastAPI()
app.include_router(diacritize.router)
client = TestClient(app)

GOOD = "إِزَّيَّكْ يَا مَحْمُودْ، عَامِلْ إِيه النَّهَارْدَة؟"
SOURCE = "ازيك يا محمود، عامل ايه النهاردة؟"


@pytest.fixture(autouse=True)
def _clear_cache():
    diacritize._cache.clear()
    yield
    diacritize._cache.clear()


# --- 1. fail-fast on plain 429 ----------------------------------------------


class _Resp:
    status_code = 429
    headers: dict = {}
    text = "rate limited"


class _RateLimited(Exception):
    response = _Resp()

    def __str__(self):
        return "429 Too Many Requests"


def _provider():
    return {"name": "primary", "base_url": "https://x.example/v1",
            "model": "m", "api_key": "k"}


def _fake_post(monkeypatch, outcomes):
    """httpx.post fake: each outcome is an exception to raise
    or a content string to return."""
    calls = []

    def _post(url, headers=None, json=None, timeout=None):
        calls.append(url)
        outcome = outcomes[len(calls) - 1]
        if isinstance(outcome, Exception):
            raise outcome

        class _Ok:
            status_code = 200

            def raise_for_status(self):
                pass

            def json(self):
                return {"choices": [{"message":
                                     {"content": outcome}}]}

        return _Ok()

    monkeypatch.setattr(shared_llm.httpx, "post", _post)
    return calls


def test_fail_fast_429_never_waits_never_retries(monkeypatch):
    calls = _fake_post(monkeypatch, [_RateLimited(), "never"])
    sleeps = []
    with pytest.raises(RuntimeError):
        shared_llm.call_provider(
            _provider(), [{"role": "user", "content": "x"}],
            0.0, None, max_attempts=3, throttle=False,
            max_429_wait_s=0.0, sleep=sleeps.append)
    assert sleeps == []          # no 10 s wait
    assert len(calls) == 1       # no same-provider retry


def test_default_429_wait_unchanged_for_other_callers(monkeypatch):
    calls = _fake_post(monkeypatch, [_RateLimited(), "ok"])
    sleeps = []
    out = shared_llm.call_provider(
        _provider(), [{"role": "user", "content": "x"}],
        0.0, None, max_attempts=3, throttle=False,
        sleep=sleeps.append)
    assert out == "ok"
    assert sleeps == [10.0]      # §88 wait, exactly as before
    assert len(calls) == 2


def test_positive_429_cap_bounds_the_wait(monkeypatch):
    _fake_post(monkeypatch, [_RateLimited(), "ok"])
    sleeps = []
    out = shared_llm.call_provider(
        _provider(), [{"role": "user", "content": "x"}],
        0.0, None, max_attempts=3, throttle=False,
        max_429_wait_s=2.0, sleep=sleeps.append)
    assert out == "ok"
    assert sleeps == [2.0]


# --- 2. Gemini-first routing -------------------------------------------------

_CHAIN = [
    {"name": "primary", "base_url": "https://groq.example/v1",
     "model": "qwen", "api_key": "k1"},
    {"name": "groq-120b", "base_url": "https://groq.example/v1",
     "model": "gpt-oss", "api_key": "k1"},
    {"name": "nvidia", "base_url": "https://nv.example/v1",
     "model": "nv", "api_key": "k2"},
    {"name": "gemini", "base_url": "https://gem.example/v1",
     "model": "flash-lite", "api_key": "k3"},
    {"name": "openai", "base_url": "https://oa.example/v1",
     "model": "mini", "api_key": "k4"},
]


def _record_chain(monkeypatch, fail_names=()):
    tried = []

    def _call(provider, messages, temperature, max_tokens,
              timeout_s=None, max_attempts=None, min_interval=None,
              **extra):
        tried.append((provider["name"], extra))
        if provider["name"] in fail_names:
            raise RuntimeError("boom")
        return "reply-" + provider["name"]

    monkeypatch.setattr(llm, "resolve_llm_chain",
                        lambda: [dict(p) for p in _CHAIN])
    monkeypatch.setattr(llm, "_call_provider", _call)
    return tried


def test_prefer_gemini_tries_gemini_first(monkeypatch):
    tried = _record_chain(monkeypatch)
    out = llm.chat([{"role": "user", "content": "x"}],
                   prefer_provider="gemini", max_429_wait_s=0.0)
    assert out == "reply-gemini"
    assert [n for n, _ in tried] == ["gemini"]
    assert llm.last_provider_name() == "gemini"
    # fail-fast forwarded to the provider call
    assert tried[0][1].get("max_429_wait_s") == 0.0


def test_prefer_gemini_falls_back_in_normal_order(monkeypatch):
    tried = _record_chain(monkeypatch, fail_names={"gemini"})
    out = llm.chat([{"role": "user", "content": "x"}],
                   prefer_provider="gemini")
    assert out == "reply-primary"
    assert [n for n, _ in tried] == ["gemini", "primary"]
    # no max_429_wait_s kwarg when the caller did not set it
    assert all("max_429_wait_s" not in extra for _, extra in tried)


def test_no_preference_keeps_normal_order(monkeypatch):
    tried = _record_chain(monkeypatch)
    out = llm.chat([{"role": "user", "content": "x"}])
    assert out == "reply-primary"
    assert [n for n, _ in tried] == ["primary"]


def test_prefer_missing_provider_keeps_normal_order(monkeypatch):
    # Gemini not configured (no entry) -> chain unchanged,
    # no error: the primary simply leads as today.
    tried = _record_chain(monkeypatch)
    monkeypatch.setattr(
        llm, "resolve_llm_chain",
        lambda: [dict(p) for p in _CHAIN if p["name"] != "gemini"])
    out = llm.chat([{"role": "user", "content": "x"}],
                   prefer_provider="gemini")
    assert out == "reply-primary"
    assert [n for n, _ in tried] == ["primary"]


# --- 3. completeness validation ----------------------------------------------


def test_density_of_real_good_outputs():
    # F14 live outputs measured 0.72-0.92; the 0.30 floor
    # must sit far below every one of them.
    for good in (
        GOOD,
        "هَبْعَتْلَكْ اِلْمُلَخَّصْ دِلْوَقْتِي وَبَعْدَيْنْ نِرَاجِعْ "
        "اِلْنُقَاطْ اِلْمُهِمَّة وَاحْدَة وَاحْدَة.",
        "طَبْعًا أَنَا مُوافِقْ، اِلْمَوْضُوعْ دَهْ مُهِمّ فِعْلًا "
        "وَلازِمْ نَخَلِّصُوهْ بِسُرْعَةْ.",
        "اِلِاجْتِمَاعْ اَلسَّاعَةْ 3 اَلْعَصْرْ وَهَنْتَكَلِّمْ عَنْ "
        "مَشْرُوعْ DocuMind اَلْجِدِيدْ.",
    ):
        assert diacritize._diacritic_density(good) > 0.6
        assert diacritize._looks_complete(SOURCE, good)


def test_undiacritized_and_truncated_look_incomplete():
    assert not diacritize._looks_complete(SOURCE, SOURCE)  # echo
    assert not diacritize._looks_complete(
        SOURCE, "ازيك يا محمود، عامل ايه النهاردة؟")
    # Dense but truncated to a third of the letters.
    assert not diacritize._looks_complete(SOURCE, "إِزَّيَّكْ يَا")
    # Short input: density not judged, no false retry.
    assert diacritize._looks_complete("تمام", "تمام")
    assert diacritize._looks_complete("DocuMind", "DocuMind")


def _fake_diacritize_llm(monkeypatch, replies, providers):
    """llm.chat fake returning replies[i] and reporting
    providers[i] via last_provider_name."""
    calls = []
    state = {"provider": None}

    def _chat(messages, **kwargs):
        i = len(calls)
        calls.append(kwargs)
        state["provider"] = providers[min(i, len(providers) - 1)]
        reply = replies[min(i, len(replies) - 1)]
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(diacritize.llm, "chat", _chat)
    monkeypatch.setattr(diacritize.llm, "available", lambda: True)
    monkeypatch.setattr(diacritize.llm, "last_provider_name",
                        lambda: state["provider"])
    return calls


def test_endpoint_gemini_first_fail_fast_one_call(monkeypatch):
    calls = _fake_diacritize_llm(monkeypatch, [GOOD], ["gemini"])
    r = client.post("/agent/diacritize", json={"text": SOURCE})
    assert r.status_code == 200
    body = r.json()
    assert body["diacritized"] == GOOD
    assert body["provider"] == "gemini"
    assert len(calls) == 1               # good reply: no retry
    assert calls[0]["prefer_provider"] == "gemini"
    assert calls[0]["max_429_wait_s"] == 0.0


def test_incomplete_reply_retries_next_provider(monkeypatch):
    calls = _fake_diacritize_llm(
        monkeypatch, [SOURCE, GOOD], ["gemini", "primary"])
    r = client.post("/agent/diacritize", json={"text": SOURCE})
    assert r.status_code == 200
    body = r.json()
    assert body["diacritized"] == GOOD
    assert body["provider"] == "primary"  # who actually answered
    assert len(calls) == 2
    # Retry excludes the provider that answered badly and
    # uses normal order (no Gemini preference).
    assert calls[1]["exclude"] == {"gemini"}
    assert calls[1]["prefer_provider"] is None
    assert calls[1]["max_429_wait_s"] == 0.0


def test_retry_failure_keeps_first_reply(monkeypatch):
    calls = _fake_diacritize_llm(
        monkeypatch,
        [SOURCE, RuntimeError("all providers failed")],
        ["gemini", "primary"])
    r = client.post("/agent/diacritize", json={"text": SOURCE})
    assert r.status_code == 200           # never error on retry
    assert r.json()["diacritized"] == SOURCE
    assert r.json()["provider"] == "gemini"
    assert len(calls) == 2


def test_better_of_two_incomplete_wins(monkeypatch):
    partial = "إِزَّيَّك يا محمود، عامل ايه النهاردة؟"  # sparse
    denser = "إِزَّيَّكْ يَا مَحْمُود، عامل ايه النهاردة؟"
    assert (diacritize._diacritic_density(denser)
            > diacritize._diacritic_density(partial))
    _fake_diacritize_llm(monkeypatch, [partial, denser],
                         ["gemini", "primary"])
    r = client.post("/agent/diacritize", json={"text": SOURCE})
    assert r.status_code == 200
    assert r.json()["diacritized"] == denser
    assert r.json()["provider"] == "primary"
