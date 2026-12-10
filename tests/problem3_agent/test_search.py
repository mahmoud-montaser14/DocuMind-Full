"""Decision 58 tests — Gemini grounding for the free chat.

The LLM is stubbed (no key needed); the Gemini call is stubbed
with canned generateContent responses. The wiring is exercised
end to end through POST /agent/chat with free=true.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem3_agent import agent
from problem3_agent.agent import clear_sessions
from problem3_agent.app import router as agent_router
from problem3_agent.search import (exa_config, exa_search,
                                   fallback_search, fetch_page_text,
                                   firecrawl_config, firecrawl_search,
                                   format_results, gemini_config,
                                   gemini_grounded_answer,
                                   reset_search_cache_for_tests,
                                   rule_says_no_search, searxng_config,
                                   searxng_search, serper_config,
                                   serper_search, tavily_config,
                                   tavily_search)

app = FastAPI()
app.include_router(agent_router)
client = TestClient(app)


@pytest.fixture(autouse=True)
def _clean_sessions():
    clear_sessions()
    # §98 (N-38): the search cache is module-global, so a
    # result cached by one test ("dollar price" via Tavily)
    # would answer another test's identical query. Clear it
    # per test, like the session state above.
    reset_search_cache_for_tests()
    yield
    clear_sessions()
    reset_search_cache_for_tests()


def _chat(session_id, message):
    r = client.post("/agent/chat",
                    json={"session_id": session_id, "message": message,
                          "free": True})
    assert r.status_code == 200, r.text
    return r.json()


# --- rule gate -------------------------------------------------

@pytest.mark.parametrize("message", [
    "hello", "hi", "السلام عليكم", "اهلا", "صباح الخير",
    "thanks", "شكرا", "تمام",
    "write a story about a cat", "اكتبلي قصة عن القمر",
    "what do you think of this idea", "رأيك ايه في الكلام ده",
    "write code to sort a list", "اكتب كود يطبع الارقام",
    "احسب 12 في 7", "calculate the area of a circle",
])
def test_rule_gate_blocks_no_search_messages(message):
    assert rule_says_no_search(message) is True, message


@pytest.mark.parametrize("message", [
    "What is the price of the dollar today?",
    "Who won the match yesterday?",
    "آخر أخبار الذكاء الاصطناعي",
    "سعر الذهب النهاردة كام؟",
    "Explain photosynthesis",
    "اشرح لي التمثيل الضوئي",
])
def test_rule_gate_passes_searchable_messages(message):
    assert rule_says_no_search(message) is False, message


# --- config ----------------------------------------------------

def test_gemini_config_missing_or_placeholder(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert gemini_config() is None
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    assert gemini_config() is None
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaRealKey123")
    assert gemini_config() == "AIzaRealKey123"


# --- Gemini parsing --------------------------------------------

_GROUNDED_RESPONSE = {
    "candidates": [{
        "content": {"parts": [
            {"text": "The dollar is 48.5 EGP today."}]},
        "groundingMetadata": {
            "webSearchQueries": ["dollar price Egypt today"],
            "groundingChunks": [
                {"web": {"uri": "https://example.com/dollar",
                         "title": "Dollar price today"}},
                {"web": {"uri": "https://example.org/rates",
                         "title": "Exchange rates"}},
            ],
        },
    }],
}

_UNGROUNDED_RESPONSE = {
    "candidates": [{
        "content": {"parts": [
            {"text": "Photosynthesis is how plants make food."}]},
    }],
}


class _FakeResp:
    def __init__(self, status=200, payload=None):
        self.status_code = status
        self._payload = payload or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def test_grounded_answer_parses_sources():
    seen = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        seen["url"] = url
        seen["key"] = headers["x-goog-api-key"]
        seen["tools"] = json["tools"]
        return _FakeResp(200, _GROUNDED_RESPONSE)

    result = gemini_grounded_answer(
        "What is the price of the dollar today?", [], "You are helpful.",
        "fake-key", http_post=fake_post)
    assert "generateContent" in seen["url"]
    assert "gemini-3.5-flash-lite" in seen["url"]
    assert seen["key"] == "fake-key"
    assert seen["tools"] == [{"googleSearch": {}}]
    assert result["text"] == "The dollar is 48.5 EGP today."
    assert result["searched"] is True
    assert [s["title"] for s in result["sources"]] == [
        "Dollar price today", "Exchange rates"]
    assert result["sources"][0]["link"] == "https://example.com/dollar"
    assert result["queries"] == ["dollar price Egypt today"]


def test_grounded_answer_without_metadata_is_not_searched():
    def fake_post(url, json=None, headers=None, timeout=None):
        return _FakeResp(200, _UNGROUNDED_RESPONSE)

    result = gemini_grounded_answer(
        "Explain photosynthesis", [], "You are helpful.", "fake-key",
        http_post=fake_post)
    assert result["text"].startswith("Photosynthesis")
    assert result["searched"] is False
    assert result["sources"] == [] and result["queries"] == []


def test_grounded_answer_raises_on_api_error():
    def fake_post(url, json=None, headers=None, timeout=None):
        return _FakeResp(401, {"error": "invalid key"})

    with pytest.raises(RuntimeError):
        gemini_grounded_answer("anything", [], "You are helpful.",
                               "bad-key", http_post=fake_post)


def test_grounded_answer_raises_without_candidates():
    def fake_post(url, json=None, headers=None, timeout=None):
        return _FakeResp(200, {"candidates": []})

    with pytest.raises(ValueError):
        gemini_grounded_answer("anything", [], "You are helpful.",
                               "fake-key", http_post=fake_post)


def test_today_str_is_cairo_today():
    from datetime import datetime, timezone

    from problem3_agent.search import today_str

    try:
        from zoneinfo import ZoneInfo
        now = datetime.now(ZoneInfo("Africa/Cairo"))
    except Exception:  # noqa: BLE001 - mirror the fallback
        now = datetime.now(timezone.utc)
    expected = f"{now.strftime('%A')}, {now.day} {now.strftime('%B %Y')}"
    assert today_str() == expected


# --- fallback providers (decision 59) --------------------------

_SERPER_RESPONSE = {
    "organic": [
        {"title": "Dollar price today",
         "snippet": "The dollar is trading at 48.5 EGP today.",
         "link": "https://example.com/dollar"},
        {"title": "Second result",
         "snippet": "x" * 500,
         "link": "https://example.org/second"},
        {"title": "", "snippet": "no title", "link": "https://bad.example/"},
        {"title": "No link", "snippet": "no link", "link": ""},
    ],
}

def test_serper_config_missing_or_placeholder(monkeypatch):
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    assert serper_config() is None
    monkeypatch.setenv("SERPER_API_KEY", "your_serper_api_key_here")
    assert serper_config() is None
    monkeypatch.setenv("SERPER_API_KEY", "abc123realkey")
    assert serper_config() == "abc123realkey"


def test_serper_search_parses_results():
    seen = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        seen["url"] = url
        seen["query"] = json["q"]
        seen["key"] = headers["X-API-KEY"]
        return _FakeResp(200, _SERPER_RESPONSE)

    results = serper_search("dollar price today", "fake-key",
                            http_post=fake_post)
    assert seen["url"].endswith("/search")
    assert seen["query"] == "dollar price today"
    assert seen["key"] == "fake-key"
    # Only the two well-formed results survive; long snippets are cut.
    assert [r["title"] for r in results] == ["Dollar price today",
                                             "Second result"]
    assert results[0]["link"] == "https://example.com/dollar"
    assert len(results[1]["snippet"]) <= 300


def test_serper_search_raises_on_api_error():
    def fake_post(url, json=None, headers=None, timeout=None):
        return _FakeResp(401, {"error": "invalid key"})

    with pytest.raises(RuntimeError):
        serper_search("anything", "bad-key", http_post=fake_post)


def test_format_results_is_dated_and_capped():
    text = format_results([{"title": "T", "snippet": "S",
                            "link": "https://example.com"}])
    assert "Web search results (retrieved " in text
    assert "1. T" in text and "https://example.com" in text


def test_fallback_search_prefers_serper(monkeypatch):
    monkeypatch.setenv("SERPER_API_KEY", "fake-key")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("EXA_API_KEY", raising=False)
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("SEARXNG_URL", raising=False)

    def fake_post(url, json=None, headers=None, timeout=None):
        return _FakeResp(200, _SERPER_RESPONSE)

    out = fallback_search("dollar price today", http_post=fake_post)
    assert out["provider"] == "serper"
    assert out["failed"] == []
    assert out["results"][0]["title"] == "Dollar price today"


def test_fallback_search_empty_when_serper_fails(monkeypatch):
    monkeypatch.setenv("SERPER_API_KEY", "fake-key")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("EXA_API_KEY", raising=False)
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("SEARXNG_URL", raising=False)

    def fake_post(url, json=None, headers=None, timeout=None):
        return _FakeResp(401, {"error": "invalid key"})

    out = fallback_search("dollar price", http_post=fake_post)
    assert out == {"provider": None, "results": [], "failed": ["serper"]}


def test_fallback_search_empty_when_no_key(monkeypatch):
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("EXA_API_KEY", raising=False)
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("SEARXNG_URL", raising=False)

    out = fallback_search("zzzzqqqq")
    assert out == {"provider": None, "results": [], "failed": []}


# --- fallback providers, decision 60 -------------------------

_TAVILY_RESPONSE = {
    "results": [
        {"title": "Dollar price today",
         "url": "https://example.com/dollar",
         "content": "The dollar is trading at 48.5 EGP today, "
                    "up from yesterday.",
         "score": 0.9, "published_date": "2026-12-04"},
        {"title": "Second result",
         "url": "https://example.org/second",
         "content": "x" * 800, "score": 0.5},
        {"title": "", "url": "https://bad.example/",
         "content": "no title"},
        {"title": "No link", "url": "", "content": "no link"},
    ],
}

_EXA_RESPONSE = {
    "results": [
        {"title": "Dollar price today",
         "url": "https://example.com/dollar",
         "publishedDate": "2026-12-04",
         "highlights": ["The dollar is trading at 48.5 EGP today.",
                        "The central bank held rates steady."],
         "text": "The dollar is trading at 48.5 EGP today. The "
                 "central bank held rates steady. More text."},
        {"title": "Text only",
         "url": "https://example.org/text",
         "text": "Plain page text without highlights."},
        {"title": "", "url": "https://bad.example/"},
    ],
}

_FIRECRAWL_RESPONSE = {
    "success": True,
    "data": {"web": [
        {"title": "Dollar price today",
         "description": "The dollar is trading at 48.5 EGP today.",
         "url": "https://example.com/dollar"},
        {"title": "Second result",
         "description": "y" * 500,
         "url": "https://example.org/second"},
        {"title": "", "description": "no title",
         "url": "https://bad.example/"},
    ]},
}

_SEARXNG_RESPONSE = {
    "results": [
        {"title": "Dollar price today",
         "url": "https://example.com/dollar",
         "content": "The dollar is trading at 48.5 EGP today."},
        {"title": "No link", "url": "", "content": "no link"},
    ],
}


class _FakeTextResp:
    def __init__(self, status=200, text=""):
        self.status_code = status
        self.text = text

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_new_provider_configs_missing_or_placeholder(monkeypatch):
    cases = [("TAVILY_API_KEY", tavily_config),
             ("EXA_API_KEY", exa_config),
             ("FIRECRAWL_API_KEY", firecrawl_config)]
    for env_var, config_fn in cases:
        monkeypatch.delenv(env_var, raising=False)
        assert config_fn() is None
        monkeypatch.setenv(env_var, f"your_{env_var.lower()}_here")
        assert config_fn() is None
        monkeypatch.setenv(env_var, "abc123realkey")
        assert config_fn() == "abc123realkey"
        monkeypatch.delenv(env_var, raising=False)


def test_searxng_config_missing_or_placeholder(monkeypatch):
    monkeypatch.delenv("SEARXNG_URL", raising=False)
    assert searxng_config() is None
    monkeypatch.setenv("SEARXNG_URL", "your_searxng_url_here")
    assert searxng_config() is None
    monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080/")
    assert searxng_config() == "http://localhost:8080"
    monkeypatch.setenv("SEARXNG_URL", "https://search.example.com")
    assert searxng_config() == "https://search.example.com"


def test_tavily_search_parses_results():
    seen = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        seen["url"] = url
        seen["auth"] = headers["Authorization"]
        seen["depth"] = json["search_depth"]
        seen["max"] = json["max_results"]
        seen["answer"] = json["include_answer"]
        return _FakeResp(200, _TAVILY_RESPONSE)

    results = tavily_search("dollar price today", "fake-key",
                            http_post=fake_post)
    assert "api.tavily.com/search" in seen["url"]
    assert seen["auth"] == "Bearer fake-key"
    assert seen["depth"] == "basic" and seen["max"] == 5
    assert seen["answer"] is False
    assert [r["title"] for r in results] == ["Dollar price today",
                                             "Second result"]
    assert results[0]["link"] == "https://example.com/dollar"
    assert results[0]["content"].startswith("The dollar is trading")
    assert len(results[0]["snippet"]) <= 300
    assert len(results[1]["snippet"]) <= 300


def test_tavily_search_raises_on_api_error():
    def fake_post(url, json=None, headers=None, timeout=None):
        return _FakeResp(401, {"error": "invalid key"})

    with pytest.raises(RuntimeError):
        tavily_search("anything", "bad-key", http_post=fake_post)


def test_exa_search_parses_highlights():
    seen = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        seen["url"] = url
        seen["key"] = headers["x-api-key"]
        seen["type"] = json["type"]
        seen["highlights"] = json["contents"]["highlights"]
        return _FakeResp(200, _EXA_RESPONSE)

    results = exa_search("dollar price today", "fake-key",
                         http_post=fake_post)
    assert "api.exa.ai/search" in seen["url"]
    assert seen["key"] == "fake-key"
    assert seen["type"] == "auto" and seen["highlights"] is True
    assert [r["title"] for r in results] == ["Dollar price today",
                                             "Text only"]
    # Snippet is the first highlight; content joins all highlights.
    assert results[0]["snippet"] == \
        "The dollar is trading at 48.5 EGP today."
    assert "held rates steady" in results[0]["content"]
    # No highlights: snippet and content fall back to the text.
    assert results[1]["snippet"] == "Plain page text without highlights."
    assert results[1]["content"] == "Plain page text without highlights."


def test_exa_search_raises_on_api_error():
    def fake_post(url, json=None, headers=None, timeout=None):
        return _FakeResp(401, {"error": "invalid key"})

    with pytest.raises(RuntimeError):
        exa_search("anything", "bad-key", http_post=fake_post)


def test_firecrawl_search_parses_nested_web_results():
    seen = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        seen["url"] = url
        seen["auth"] = headers["Authorization"]
        seen["limit"] = json["limit"]
        seen["sources"] = json["sources"]
        return _FakeResp(200, _FIRECRAWL_RESPONSE)

    results = firecrawl_search("dollar price today", "fake-key",
                               http_post=fake_post)
    assert "api.firecrawl.dev/v2/search" in seen["url"]
    assert seen["auth"] == "Bearer fake-key"
    assert seen["limit"] == 5 and seen["sources"] == [{"type": "web"}]
    assert [r["title"] for r in results] == ["Dollar price today",
                                             "Second result"]
    assert results[0]["snippet"] == \
        "The dollar is trading at 48.5 EGP today."
    assert len(results[1]["snippet"]) <= 300
    assert "content" not in results[0]  # snippets only


def test_firecrawl_search_raises_when_unsuccessful():
    def fake_post(url, json=None, headers=None, timeout=None):
        return _FakeResp(200, {"success": False, "error": "bad key"})

    with pytest.raises(ValueError):
        firecrawl_search("anything", "bad-key", http_post=fake_post)


def test_firecrawl_search_raises_on_api_error():
    def fake_post(url, json=None, headers=None, timeout=None):
        return _FakeResp(401, {"error": "invalid key"})

    with pytest.raises(RuntimeError):
        firecrawl_search("anything", "bad-key", http_post=fake_post)


def test_searxng_search_parses_results():
    seen = {}

    def fake_get(url, params=None, timeout=None):
        seen["url"] = url
        seen["params"] = params
        return _FakeResp(200, _SEARXNG_RESPONSE)

    results = searxng_search("dollar price today",
                             "http://localhost:8080",
                             http_get=fake_get)
    assert seen["url"] == "http://localhost:8080/search"
    assert seen["params"] == {"q": "dollar price today",
                              "format": "json"}
    assert [r["title"] for r in results] == ["Dollar price today"]
    assert results[0]["content"] == \
        "The dollar is trading at 48.5 EGP today."


def test_searxng_search_raises_on_api_error():
    def fake_get(url, params=None, timeout=None):
        return _FakeResp(401, {"error": "invalid key"})

    with pytest.raises(RuntimeError):
        searxng_search("anything", "http://localhost:8080",
                       http_get=fake_get)


def _routing_post(failures):
    """Fake http_post routing by provider URL; the providers in
    `failures` answer 401, the rest return their canned
    response."""
    def fake_post(url, json=None, headers=None, timeout=None):
        if "serper.dev" in url:
            name, payload = "serper", _SERPER_RESPONSE
        elif "tavily.com" in url:
            name, payload = "tavily", _TAVILY_RESPONSE
        elif "exa.ai" in url:
            name, payload = "exa", _EXA_RESPONSE
        elif "firecrawl.dev" in url:
            name, payload = "firecrawl", _FIRECRAWL_RESPONSE
        else:
            raise AssertionError(f"unexpected URL {url}")
        if name in failures:
            return _FakeResp(401, {"error": "invalid key"})
        return _FakeResp(200, payload)
    return fake_post


def _all_provider_keys(monkeypatch):
    monkeypatch.setenv("SERPER_API_KEY", "fake-key")
    monkeypatch.setenv("TAVILY_API_KEY", "fake-key")
    monkeypatch.setenv("EXA_API_KEY", "fake-key")
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fake-key")
    monkeypatch.delenv("SEARXNG_URL", raising=False)


def test_fallback_search_serper_fail_tavily_wins(monkeypatch):
    _all_provider_keys(monkeypatch)
    out = fallback_search("dollar price",
                          http_post=_routing_post({"serper"}))
    assert out["provider"] == "tavily"
    assert out["failed"] == ["serper"]
    assert out["results"][0]["content"].startswith("The dollar")


def test_fallback_search_falls_through_to_firecrawl(monkeypatch):
    _all_provider_keys(monkeypatch)
    out = fallback_search(
        "dollar price",
        http_post=_routing_post({"serper", "tavily", "exa"}))
    assert out["provider"] == "firecrawl"
    assert out["failed"] == ["serper", "tavily", "exa"]


def test_fallback_search_all_providers_fail(monkeypatch):
    _all_provider_keys(monkeypatch)
    out = fallback_search(
        "dollar price",
        http_post=_routing_post({"serper", "tavily", "exa",
                                 "firecrawl"}))
    assert out == {"provider": None, "results": [],
                   "failed": ["serper", "tavily", "exa", "firecrawl"]}


def test_fallback_search_searxng_last_when_configured(monkeypatch):
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("EXA_API_KEY", raising=False)
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")

    def fake_get(url, params=None, timeout=None):
        return _FakeResp(200, _SEARXNG_RESPONSE)

    out = fallback_search("dollar price", http_get=fake_get)
    assert out["provider"] == "searxng"
    assert out["failed"] == []
    assert out["results"][0]["title"] == "Dollar price today"


def test_fallback_search_empty_results_try_next_provider(monkeypatch):
    """§98 (N-38): the old contract (an empty Serper answer
    escalates to Tavily) is REPLACED — an ordinary query costs
    ONE provider attempt, so an empty answer is a miss, not a
    failure, and Tavily is never called for the same question.
    Escalation on empty survives only behind
    allow_empty_escalation=True, which the second call below
    proves still works."""
    monkeypatch.setenv("SERPER_API_KEY", "fake-key")
    monkeypatch.setenv("TAVILY_API_KEY", "fake-key")
    monkeypatch.delenv("EXA_API_KEY", raising=False)
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("SEARXNG_URL", raising=False)

    def fake_post(url, json=None, headers=None, timeout=None):
        if "serper.dev" in url:
            return _FakeResp(200, {"organic": []})
        return _FakeResp(200, _TAVILY_RESPONSE)

    out = fallback_search("dollar price", http_post=fake_post)
    assert out == {"provider": None, "results": [],
                   "failed": ["serper"]}
    out = fallback_search("dollar price",
                          http_post=fake_post,
                          allow_empty_escalation=True)
    assert out["provider"] == "tavily"
    assert out["failed"] == ["serper"]


def test_fetch_page_text_returns_capped_text():
    seen = {}

    def fake_get(url, timeout=None):
        seen["url"] = url
        return _FakeTextResp(200, "word " * 2000)  # 10,000 chars

    text = fetch_page_text("https://example.com/dollar",
                           http_get=fake_get)
    assert seen["url"] == \
        "https://r.jina.ai/https://example.com/dollar"
    assert len(text) == 4000


def test_fetch_page_text_raises_on_error():
    def fake_get(url, timeout=None):
        return _FakeTextResp(404, "not found")

    with pytest.raises(RuntimeError):
        fetch_page_text("https://example.com/missing",
                        http_get=fake_get)


def test_fetch_page_text_raises_when_empty():
    def fake_get(url, timeout=None):
        return _FakeTextResp(200, "   \n")

    with pytest.raises(ValueError):
        fetch_page_text("https://example.com/empty",
                        http_get=fake_get)


def test_format_results_shows_content_when_longer():
    text = format_results([{"title": "T", "snippet": "short",
                            "content": "a much longer page text here",
                            "link": "https://example.com"}])
    assert "a much longer page text here" in text
    assert "short" not in text  # content replaces the snippet


def test_format_results_appends_fetched_text():
    text = format_results(
        [{"title": "T", "snippet": "S",
          "link": "https://example.com"}],
        fetched="The full article text.")
    assert "Full text of the top result" in text
    assert "The full article text." in text


# --- free-chat wiring ------------------------------------------

def _stubbed_chat(calls, answer="The answer."):
    """Fake llm.chat: records every call's system prompt and
    returns `answer`."""
    def fake(messages, temperature=0.0, max_tokens=1024,
             min_interval=None, **kwargs):
        system = messages[0]["content"]
        calls.append(system)
        assert "friendly, helpful general assistant" in system
        return answer
    return fake


def _stubbed_grounding(result):
    """Fake gemini_grounded_answer returning the canned result."""
    def fake(message, history, system, api_key, **kwargs):
        return result
    return fake


def test_free_chat_prompt_has_today_and_no_guess_rule(monkeypatch):
    """The main-model answer call's system prompt carries today's
    date, the training cutoff, and — with no Gemini key — the
    rule not to estimate live facts."""
    from problem3_agent.search import today_str

    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _stubbed_chat(calls, answer="اليوم هو الجمعة."))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    body = _chat("s-today", "النهارده اي")
    assert len(calls) == 1
    system = calls[0]
    assert f"Today is {today_str()}." in system, system
    assert "31 March 2025" in system, system
    assert "no live data" in system and "do not estimate" in system
    # Decision 68: the stubbed answer is in the question's
    # language (Arabic), so no language retry fires.
    assert body["reply"] == "اليوم هو الجمعة."


def test_free_chat_grounded_search_used(monkeypatch):
    """A current question with the Gemini key set is answered by
    one grounded call — the main model is never called."""
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _stubbed_chat(calls))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: "fake-key")
    monkeypatch.setattr(
        "problem3_agent.agent.gemini_grounded_answer",
        _stubbed_grounding({
            "text": "The dollar is 48.5 EGP today.",
            "searched": True,
            "sources": [{"title": "Dollar price today",
                         "link": "https://example.com/dollar"}],
            "queries": ["dollar price Egypt today"]}))
    body = _chat("s-ground", "What is the price of the dollar today?")
    free = body["data"]["free_chat"]
    assert free["search"]["used"] is True
    assert free["search"]["provider"] == "gemini"
    assert free["search"]["query"] == "dollar price Egypt today"
    assert free["search"]["sources"][0]["link"] == \
        "https://example.com/dollar"
    assert body["grounding"]["grounded"] is True
    assert body["grounding"]["source"] == "web search"
    actions = [t["action"] for t in body["trace"]]
    assert "grounding_used" in actions
    assert body["reply"] == "The dollar is 48.5 EGP today."
    # The main model was never called — Gemini answered alone.
    assert calls == []


def test_free_chat_grounded_no_search(monkeypatch):
    """Gemini may answer from memory when no search is needed —
    the reply is used, labelled ungrounded, main model unused.
    Decision 74-fix: an explain-question ("Explain
    photosynthesis") is now a general_question that skips
    grounding, so this case uses a lookup question (the
    capital) that still routes to grounding."""
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _stubbed_chat(calls))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: "fake-key")
    monkeypatch.setattr(
        "problem3_agent.agent.gemini_grounded_answer",
        _stubbed_grounding({
            "text": "The capital of Japan is Tokyo.",
            "searched": False, "sources": [], "queries": []}))
    body = _chat("s-noground", "Tell me about the capital of Japan")
    assert "search" not in body["data"]["free_chat"]
    assert body["grounding"]["grounded"] is False
    assert body["reply"].startswith("The capital of Japan")
    actions = [t["action"] for t in body["trace"]]
    assert "grounding_no_search" in actions
    assert calls == []


def test_free_chat_no_search_without_key(monkeypatch):
    """No Gemini key: one main-model call, no grounding steps."""
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat(calls, answer="I do not know the current price."))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    body = _chat("s-nokey", "What is the price of the dollar today?")
    assert len(calls) == 1
    assert "search" not in body["data"]["free_chat"]
    assert body["grounding"]["grounded"] is False
    actions = [t["action"] for t in body["trace"]]
    assert not any(a.startswith("grounding") for a in actions)


def test_free_chat_no_search_for_greeting(monkeypatch):
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat(calls, answer="Hello! How can I help?"))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: "fake-key")
    monkeypatch.setattr(
        "problem3_agent.agent.gemini_grounded_answer",
        lambda *a, **k: pytest.fail("grounding must not run"))
    body = _chat("s-greet", "hello")
    assert len(calls) == 1, calls
    assert "search" not in body["data"]["free_chat"]
    assert body["reply"].startswith("Hello!")


def test_free_chat_grounding_failure_falls_back(monkeypatch):
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat(calls,
                      answer="I do not know the current price."))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: "fake-key")

    def failing_grounding(message, history, system, api_key,
                            **kwargs):
        raise RuntimeError("HTTP 401")

    monkeypatch.setattr("problem3_agent.agent.gemini_grounded_answer",
                        failing_grounding)
    body = _chat("s-fail", "What is the price of the dollar today?")
    assert "search" not in body["data"]["free_chat"]
    actions = [t["action"] for t in body["trace"]]
    assert "grounding_failed" in actions
    assert body["reply"] == "I do not know the current price."
    # The answer call still happened (no crash, no invented search).
    assert len(calls) == 1


def test_free_chat_fallback_uses_serper_when_gemini_fails(monkeypatch):
    """Gemini down + Serper up: the answer is grounded in Serper
    results, the main model answers from them."""
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat(calls, answer="The dollar is 48.5 EGP [1]."))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: "fake-key")

    def failing_grounding(message, history, system, api_key,
                            **kwargs):
        raise RuntimeError("HTTP 401")

    monkeypatch.setattr("problem3_agent.agent.gemini_grounded_answer",
                        failing_grounding)
    monkeypatch.setattr(
        "problem3_agent.agent.fallback_search",
        lambda message, **kwargs: {
            "provider": "serper",
            "results": [{"title": "Dollar price today",
                         "snippet": "The dollar is trading at 48.5 EGP.",
                         "link": "https://example.com/dollar"}],
            "failed": []})
    body = _chat("s-fb1", "What is the price of the dollar today?")
    free = body["data"]["free_chat"]
    assert free["search"]["used"] is True
    assert free["search"]["query"] == "What is the price of the dollar today?"
    assert free["search"]["sources"][0]["link"] == \
        "https://example.com/dollar"
    assert body["grounding"]["grounded"] is True
    assert body["grounding"]["source"] == "web search"
    actions = [t["action"] for t in body["trace"]]
    assert "grounding_failed" in actions
    assert "search_used" in actions
    assert any("Web search results" in c for c in calls), calls
    # Decision 65: any [n] marker the model slipped in is stripped.
    assert body["reply"] == "The dollar is 48.5 EGP."


def test_free_chat_no_fallback_when_serper_fails(monkeypatch):
    """Gemini down + Serper down: the main model answers with the
    no-live-data rule, the Serper failure is in the trace."""
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat(calls, answer="I do not know the current price."))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: "fake-key")

    def failing_grounding(message, history, system, api_key,
                            **kwargs):
        raise RuntimeError("HTTP 429")

    monkeypatch.setattr("problem3_agent.agent.gemini_grounded_answer",
                        failing_grounding)
    monkeypatch.setattr(
        "problem3_agent.agent.fallback_search",
        lambda message, **kwargs: {"provider": None, "results": [],
                         "failed": ["serper"]})
    body = _chat("s-fb2", "What is the price of the dollar today?")
    assert "search" not in body["data"]["free_chat"]
    assert body["grounding"]["grounded"] is False
    actions = [t["action"] for t in body["trace"]]
    assert "grounding_failed" in actions
    assert "search_failed" in actions
    assert "no live data" in calls[0], calls[0]
    assert body["reply"] == "I do not know the current price."
    assert len(calls) == 1


def test_free_chat_no_fallback_when_all_providers_fail(monkeypatch):
    """Every provider down: the main model answers with the
    no-live-data rule, no crash, no invented search."""
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat(calls, answer="I do not know the current price."))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: "fake-key")

    def failing_grounding(message, history, system, api_key,
                            **kwargs):
        raise RuntimeError("HTTP 401")

    monkeypatch.setattr("problem3_agent.agent.gemini_grounded_answer",
                        failing_grounding)
    monkeypatch.setattr(
        "problem3_agent.agent.fallback_search",
        lambda message, **kwargs: {"provider": None, "results": [],
                         "failed": ["serper"]})
    body = _chat("s-fb3", "What is the price of the dollar today?")
    assert "search" not in body["data"]["free_chat"]
    assert body["grounding"]["grounded"] is False
    actions = [t["action"] for t in body["trace"]]
    assert "grounding_failed" in actions
    assert "search_failed" in actions
    assert "no live data" in calls[0], calls[0]
    assert body["reply"] == "I do not know the current price."
    assert len(calls) == 1


def test_free_chat_grounds_with_doc_context(monkeypatch):
    """Decision 62: a supplied document no longer blocks grounding
    — Gemini runs WITH the document in its prompt, uses it when it
    covers the question, and searches the web when it does not. The
    old decision-58 rule ('the document wins, Gemini never runs')
    is what let a stale transcript hijack every answer."""
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat(calls, answer="SHOULD NOT RUN"))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: "fake-key")

    def _grounded_with_doc(message, history, system, api_key, **kwargs):
        assert "The dollar is 48.5 EGP today." in system
        assert "ignore it and answer from the web" in system
        return {"text": "GROUNDED: the dollar is 48.5 EGP.",
                "searched": True,
                "sources": [{"title": "Dollar",
                             "link": "https://example.com/dollar"}],
                "queries": ["dollar price today"]}

    monkeypatch.setattr(
        "problem3_agent.agent.gemini_grounded_answer",
        _grounded_with_doc)
    r = client.post("/agent/chat",
                    json={"session_id": "s-doc",
                          "message": "What is the price?",
                          "free": True,
                          "context": "The dollar is 48.5 EGP today.",
                          "context_source": "rates.txt"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["reply"] == "GROUNDED: the dollar is 48.5 EGP."
    assert body["grounding"]["grounded"] is True
    assert body["grounding"]["source"] == "web search"
    assert len(calls) == 0  # the main model never ran: Gemini answered


# --- free-chat wiring, decision 60 -----------------------------

def test_free_chat_fallback_records_tavily_and_skips_fetch(monkeypatch):
    """Tavily wins the fallback: the provider is recorded in
    free_data, and no Jina fetch runs — Tavily results already
    carry page text."""
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat(calls, answer="The dollar is 48.5 EGP [1]."))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    monkeypatch.setattr(
        "problem3_agent.agent.fallback_search",
        lambda message, **kwargs: {
            "provider": "tavily",
            "results": [{"title": "Dollar price today",
                         "snippet": "The dollar is trading at "
                                    "48.5 EGP.",
                         "content": "The dollar is trading at 48.5 "
                                    "EGP today, up from yesterday.",
                         "link": "https://example.com/dollar"}],
            "failed": ["serper"]})
    monkeypatch.setattr(
        "problem3_agent.agent.fetch_page_text",
        lambda *a, **k: pytest.fail("fetch must not run for Tavily"))
    body = _chat("s-fb-tav", "What is the price of the dollar today?")
    free = body["data"]["free_chat"]
    assert free["search"]["provider"] == "tavily"
    assert free["search"]["used"] is True
    assert body["grounding"]["grounded"] is True
    actions = [t["action"] for t in body["trace"]]
    assert "search_failed" in actions  # serper failed first
    assert "search_used" in actions
    assert "fetch_used" not in actions
    assert "fetch_failed" not in actions
    # The content (not just the snippet) reached the model.
    assert "up from yesterday" in calls[0]


def test_free_chat_fallback_fetches_full_text_for_serper(monkeypatch):
    """Serper wins the fallback: the top result's full text is
    fetched with Jina Reader and appended to the prompt."""
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat(calls, answer="The dollar is 48.5 EGP [1]."))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    monkeypatch.setattr(
        "problem3_agent.agent.fallback_search",
        lambda message, **kwargs: {
            "provider": "serper",
            "results": [{"title": "Dollar price today",
                         "snippet": "The dollar is trading at "
                                    "48.5 EGP.",
                         "link": "https://example.com/dollar"}],
            "failed": []})
    monkeypatch.setattr(
        "problem3_agent.agent.fetch_page_text",
        lambda url: "FULL ARTICLE: the dollar is 48.5 EGP today.")
    body = _chat("s-fb-fetch", "What is the price of the dollar today?")
    free = body["data"]["free_chat"]
    assert free["search"]["provider"] == "serper"
    actions = [t["action"] for t in body["trace"]]
    assert "fetch_used" in actions
    assert "FULL ARTICLE: the dollar is 48.5 EGP today." in calls[0]
    assert body["reply"] == "The dollar is 48.5 EGP."


def test_free_chat_fallback_fetch_failure_uses_snippets(monkeypatch):
    """The Jina fetch fails: the answer still happens, from the
    snippets, and the failure is in the trace."""
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat(calls, answer="The dollar is 48.5 EGP [1]."))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    monkeypatch.setattr(
        "problem3_agent.agent.fallback_search",
        lambda message, **kwargs: {
            "provider": "serper",
            "results": [{"title": "Dollar price today",
                         "snippet": "The dollar is trading at "
                                    "48.5 EGP.",
                         "link": "https://example.com/dollar"}],
            "failed": []})

    def failing_fetch(url):
        raise RuntimeError("HTTP 429")

    monkeypatch.setattr("problem3_agent.agent.fetch_page_text",
                        failing_fetch)
    body = _chat("s-fb-fetchfail",
                 "What is the price of the dollar today?")
    actions = [t["action"] for t in body["trace"]]
    assert "fetch_failed" in actions
    assert "fetch_used" not in actions
    assert "Full text of the top result" not in calls[0]
    assert "The dollar is trading at 48.5 EGP." in calls[0]
    assert body["reply"] == "The dollar is 48.5 EGP."


# --- grounded answer shape, decision 63 -----------------------

def test_free_chat_grounded_prompt_has_chatgpt_format(monkeypatch):
    """Decision 63: the Gemini grounded call's system prompt tells
    the model to shape a web-grounded answer like ChatGPT — one
    direct lead sentence, a bullet list of the key facts, one
    closing line — in the user's language."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat([], answer="SHOULD NOT RUN"))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: "fake-key")
    seen = {}

    def capturing_grounding(message, history, system, api_key, **kwargs):
        seen["system"] = system
        return {"text": "Zamalek play MC Alger on Friday.",
                "searched": True,
                "sources": [{"title": "Zamalek vs MC Alger",
                             "link": "https://example.com/match"}],
                "queries": ["Zamalek match"]}

    monkeypatch.setattr("problem3_agent.agent.gemini_grounded_answer",
                        capturing_grounding)
    body = _chat("s-fmt-gem", "الزمالك امتى؟")
    assert body["reply"].startswith("Zamalek play")
    system = seen["system"]
    assert "one short sentence" in system
    assert "bullet list" in system
    assert "key facts" in system
    assert "closing line" in system
    assert "🏆" in system and "📅" in system
    # Decision 65: the prompt forbids [n] markers in the text.
    assert "Do not put [n]" in system
    # Decision 67: the language rule is a standalone, explicit
    # instruction — answer in the SAME language as the message,
    # never switching.
    assert "Language rule" in system
    assert "SAME language" in system
    assert "Do not switch languages" in system
    # Decision 68: no source-analysis in the answer, and "today"
    # is the date given in the prompt, never an article's date.
    assert "Do not discuss, compare, or quote the sources" in system
    assert "never treat a date from an article title" in system


def test_free_chat_fallback_prompt_has_chatgpt_format(monkeypatch):
    """Decision 63: the fallback-search Qwen prompt carries the
    same answer shape — lead sentence, key-facts bullets, closing
    line — alongside the search results, with no [n] markers
    (decision 65)."""
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat(calls, answer="الزمالك يلعب مع مولودية الجزائر [1]."))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: "fake-key")

    def failing_grounding(message, history, system, api_key,
                            **kwargs):
        raise RuntimeError("HTTP 401")

    monkeypatch.setattr("problem3_agent.agent.gemini_grounded_answer",
                        failing_grounding)
    monkeypatch.setattr(
        "problem3_agent.agent.fallback_search",
        lambda message, **kwargs: {
            "provider": "serper",
            "results": [{"title": "Zamalek vs MC Alger",
                         "snippet": "Zamalek play MC Alger on "
                                    "Friday 4 December at 9 PM.",
                         "link": "https://example.com/match"}],
            "failed": []})
    monkeypatch.setattr(
        "problem3_agent.agent.fetch_page_text",
        lambda url: "FULL ARTICLE: Zamalek play MC Alger Friday.")
    body = _chat("s-fmt-fb", "الزمالك امتى؟")
    assert len(calls) == 1
    assert "Web search results" in calls[0]
    assert "one short sentence" in calls[0]
    assert "bullet list" in calls[0]
    assert "key facts" in calls[0]
    assert "closing line" in calls[0]
    assert "🏆" in calls[0] and "📅" in calls[0]
    # The no-guess rule survives alongside the shape, and the
    # prompt now forbids [n] markers (decision 65) — the old
    # "cite as [n]" instruction is gone.
    assert "do not have live data" in calls[0]
    assert "Do not put [n]" in calls[0]
    assert "citing the source after each fact as [n]" not in calls[0]
    # Decision 67: the same standalone language rule reaches the
    # fallback prompt — an Arabic question must be answered in
    # Arabic, never switching languages.
    assert "Language rule" in calls[0]
    assert "SAME language" in calls[0]
    assert "Do not switch languages" in calls[0]
    # Decision 68: the same hardening reaches the fallback prompt
    # — no source-analysis, and "today" is the prompt's date.
    assert "Do not discuss, compare, or quote the sources" in calls[0]
    assert "never treat a date from an article title" in calls[0]
    # The marker the model slipped in anyway is stripped (65).
    # Decision 68: the stubbed answer is in the question's
    # language (Arabic), so no language retry fires.
    assert body["reply"] == "الزمالك يلعب مع مولودية الجزائر."


# --- answer in the question's language, decision 67 -----------

def test_free_chat_general_prompt_has_language_rule(monkeypatch):
    """Decision 67: the general (ungrounded) free-chat system
    prompt carries the same standalone language rule — an Arabic
    message gets an Arabic answer, an English one English, with
    no switching mid-answer."""
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat(calls, answer="باريس."))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    body = _chat("s-lang-general", "ما هي عاصمة فرنسا؟")
    assert len(calls) == 1
    system = calls[0]
    assert "Language rule" in system
    assert "SAME language" in system
    assert "If the message is Arabic, answer fully in Arabic" in system
    assert "Do not switch languages" in system
    assert body["reply"] == "باريس."


# --- no [n] markers in free-chat replies, decision 65 ---------

def test_free_chat_strips_citation_markers_from_gemini_reply(monkeypatch):
    """Decision 65: a Gemini grounded reply that slips [n] markers
    in anyway reaches the user clean — markers gone, no double
    space, no space left before the period."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat([], answer="SHOULD NOT RUN"))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: "fake-key")

    def marker_grounding(message, history, system, api_key, **kwargs):
        return {"text": "Zamalek play MC Alger [1] on Friday [4].",
                "searched": True,
                "sources": [{"title": "Zamalek vs MC Alger",
                             "link": "https://example.com/match"},
                            {"title": "Match date",
                             "link": "https://example.com/date"}],
                "queries": ["Zamalek match"]}

    monkeypatch.setattr("problem3_agent.agent.gemini_grounded_answer",
                        marker_grounding)
    body = _chat("s-strip-gem", "الزمالك امتى؟")
    assert body["reply"] == "Zamalek play MC Alger on Friday."
    assert "[1]" not in body["reply"]
    assert "[4]" not in body["reply"]


def test_free_chat_strips_citation_markers_from_fallback_reply(monkeypatch):
    """Decision 65: same strip on the fallback-search branch —
    markers mid-sentence and at the end are removed and the
    residue tidied."""
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat(
            calls,
            answer="The dollar is 48.5 EGP [1] today, and 49 EGP [4] "
                   "at some banks."))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: "fake-key")

    def failing_grounding(message, history, system, api_key,
                            **kwargs):
        raise RuntimeError("HTTP 401")

    monkeypatch.setattr("problem3_agent.agent.gemini_grounded_answer",
                        failing_grounding)
    monkeypatch.setattr(
        "problem3_agent.agent.fallback_search",
        lambda message, **kwargs: {
            "provider": "serper",
            "results": [{"title": "Dollar price today",
                         "snippet": "The dollar is trading at 48.5 EGP.",
                         "link": "https://example.com/dollar"}],
            "failed": []})
    monkeypatch.setattr(
        "problem3_agent.agent.fetch_page_text",
        lambda url: "FULL ARTICLE: the dollar is 48.5 EGP today.")
    body = _chat("s-strip-fb", "What is the price of the dollar today?")
    assert body["reply"] == ("The dollar is 48.5 EGP today, and 49 EGP "
                             "at some banks.")
    assert "[1]" not in body["reply"]
    assert "[4]" not in body["reply"]
    assert "  " not in body["reply"]


# --- one retry on language mismatch, decision 68 ------------

@pytest.mark.parametrize("question,reply,mismatch", [
    # The live failure: Arabic question, ~2/3 English analysis.
    ("الزمالك امتى؟",
     "Based on the provided search results, the most recent match "
     "for Zamalek is against Al Ahly.", True),
    ("الزمالك امتى؟",
     "مباراة الزمالك القادمة أمام مولودية الجزائر يوم الجمعة.",
     False),
    ("When is Zamalek playing?",
     "Zamalek play MC Alger on Friday at 9 PM.", False),
    ("When is Zamalek playing?",
     "مباراة الزمالك يوم الجمعة أمام مولودية الجزائر.", True),
    # Mixed text is fine while the question's script dominates:
    # Latin words such as "beIN Sports" inside an Arabic answer.
    ("الزمالك امتى؟",
     "مباراة الزمالك أمام مولودية الجزائر على قناة beIN Sports.",
     False),
    ("النهارده اي", "اليوم هو الجمعة 4 ديسمبر 2026.", False),
    # Change 5: the question's language is any-Arabic-script
    # presence (the same rule as problem1_rag's
    # _question_language) — even a lone Arabic letter or
    # question mark makes the question Arabic, so a fully
    # English reply mismatches. A script-free reply never does.
    ("؟", "Hello!", True),
    ("hello", "؟؟؟", False),
    ("a ب", "hello", True),
])
def test_language_mismatch_detector(question, reply, mismatch):
    """Decision 68 / change 5: the detector flags a reply
    dominated by the other script than the question. The
    question's language is any-Arabic-script presence — a
    mixed question such as 'اريد machine learning' is Arabic,
    even when Latin letters outnumber Arabic ones — while the
    reply side stays dominant-script, so mixed answers and
    script-free replies never retry."""
    assert agent._language_mismatch(question, reply) is mismatch


def _grounding_sequence(results):
    """Fake gemini_grounded_answer returning the next canned
    result on each call, recording every system prompt."""
    calls = []
    answers = iter(results)

    def fake(message, history, system, api_key, **kwargs):
        calls.append(system)
        return next(answers)

    return calls, fake


def _gemini_result(text):
    return {"text": text, "searched": True,
            "sources": [{"title": "Zamalek vs MC Alger",
                         "link": "https://example.com/match"}],
            "queries": ["Zamalek match"]}


def test_free_chat_gemini_language_retry_uses_retry_reply(monkeypatch):
    """Decision 68: a Gemini grounded reply in the wrong language
    triggers exactly one retry; the retry's matching reply is
    used, and the retry's system prompt repeats the language
    rule explicitly."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat([], answer="SHOULD NOT RUN"))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: "fake-key")
    calls, fake = _grounding_sequence([
        _gemini_result("Based on the search results, Zamalek play "
                       "Al Ahly on Friday."),
        _gemini_result("مباراة الزمالك أمام مولودية الجزائر يوم "
                       "الجمعة.")])
    monkeypatch.setattr("problem3_agent.agent.gemini_grounded_answer",
                        fake)
    body = _chat("s-lang-retry-gem", "الزمالك امتى؟")
    assert len(calls) == 2
    assert "IMPORTANT" not in calls[0]
    assert "IMPORTANT" in calls[1]
    assert "in Arabic" in calls[1]
    assert body["reply"] == ("مباراة الزمالك أمام مولودية الجزائر يوم "
                             "الجمعة.")
    actions = [t["action"] for t in body["trace"]]
    assert "language_retry_used" in actions
    assert "language_retry_kept" not in actions


def test_free_chat_gemini_language_retry_keeps_first_when_still_mismatched(
        monkeypatch):
    """Decision 68: when the retry still comes back in the wrong
    language, the first reply is returned — no third call, no
    loop."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat([], answer="SHOULD NOT RUN"))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: "fake-key")
    calls, fake = _grounding_sequence([
        _gemini_result("Based on the search results, Zamalek play "
                       "Al Ahly on Friday."),
        _gemini_result("Source 1 says Zamalek play Al Ahly; "
                       "Source 2 says Espérance de Tunis.")])
    monkeypatch.setattr("problem3_agent.agent.gemini_grounded_answer",
                        fake)
    body = _chat("s-lang-retry-gem2", "الزمالك امتى؟")
    assert len(calls) == 2
    assert body["reply"] == ("Based on the search results, Zamalek "
                             "play Al Ahly on Friday.")
    actions = [t["action"] for t in body["trace"]]
    assert "language_retry_kept" in actions
    assert "language_retry_used" not in actions


def test_free_chat_gemini_no_retry_when_language_matches(monkeypatch):
    """Decision 68: a matching first reply costs nothing extra —
    exactly one grounded call, no retry."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat([], answer="SHOULD NOT RUN"))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: "fake-key")
    calls, fake = _grounding_sequence([
        _gemini_result("مباراة الزمالك أمام مولودية الجزائر يوم "
                       "الجمعة.")])
    monkeypatch.setattr("problem3_agent.agent.gemini_grounded_answer",
                        fake)
    body = _chat("s-lang-ok-gem", "الزمالك امتى؟")
    assert len(calls) == 1
    assert body["reply"] == ("مباراة الزمالك أمام مولودية الجزائر يوم "
                             "الجمعة.")
    actions = [t["action"] for t in body["trace"]]


def _sequential_chat(answers):
    """Fake llm.chat returning the next canned answer on each
    call, recording every system prompt."""
    calls = []
    replies = iter(answers)

    def fake(messages, temperature=0.0, max_tokens=1024,
             min_interval=None, **kwargs):
        calls.append(messages[0]["content"])
        return next(replies)

    return calls, fake


def _fallback_serper(monkeypatch):
    """Gemini fails, Serper answers — the main-model branch with
    search results, shared by the fallback retry tests."""
    def failing_grounding(message, history, system, api_key,
                            **kwargs):
        raise RuntimeError("HTTP 401")

    monkeypatch.setattr("problem3_agent.agent.gemini_grounded_answer",
                        failing_grounding)
    monkeypatch.setattr(
        "problem3_agent.agent.fallback_search",
        lambda message, **kwargs: {
            "provider": "serper",
            "results": [{"title": "Zamalek vs MC Alger",
                         "snippet": "Zamalek play MC Alger on "
                                    "Friday 4 December at 9 PM.",
                         "link": "https://example.com/match"}],
            "failed": []})
    monkeypatch.setattr(
        "problem3_agent.agent.fetch_page_text",
        lambda url: "FULL ARTICLE: Zamalek play MC Alger Friday.")


def test_free_chat_main_model_language_retry_uses_retry_reply(monkeypatch):
    """Decision 68: the same one-retry rule on the fallback-search
    branch — the retry reuses the same search results and only
    the system prompt is strengthened with the language rule."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    calls, fake = _sequential_chat([
        "Based on the search results, Zamalek play Al Ahly.",
        "مباراة الزمالك أمام مولودية الجزائر يوم الجمعة."])
    monkeypatch.setattr("problem3_agent.agent.llm.chat", fake)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: "fake-key")
    _fallback_serper(monkeypatch)
    body = _chat("s-lang-retry-fb", "الزمالك امتى؟")
    assert len(calls) == 2
    assert "IMPORTANT" not in calls[0]
    assert "IMPORTANT" in calls[1]
    assert "in Arabic" in calls[1]
    # The retry reuses the same search results.
    assert "Web search results" in calls[1]
    assert body["reply"] == ("مباراة الزمالك أمام مولودية الجزائر يوم "
                             "الجمعة.")
    actions = [t["action"] for t in body["trace"]]
    assert "language_retry_used" in actions
    assert "language_retry_kept" not in actions


def test_free_chat_main_model_language_retry_keeps_first_when_still_mismatched(
        monkeypatch):
    """Decision 68: a still-mismatched retry on the fallback
    branch returns the first reply — exactly two calls."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    calls, fake = _sequential_chat([
        "Based on the search results, Zamalek play Al Ahly.",
        "Source 1 says Zamalek play Al Ahly; Source 2 says "
        "Espérance de Tunis."])
    monkeypatch.setattr("problem3_agent.agent.llm.chat", fake)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: "fake-key")
    _fallback_serper(monkeypatch)
    body = _chat("s-lang-retry-fb2", "الزمالك امتى؟")
    assert len(calls) == 2
    assert body["reply"] == ("Based on the search results, Zamalek "
                             "play Al Ahly.")
    actions = [t["action"] for t in body["trace"]]
    assert "language_retry_kept" in actions
    assert "language_retry_used" not in actions


def test_free_chat_main_model_no_retry_when_language_matches(monkeypatch):
    """Decision 68: a matching first reply on the fallback branch
    costs nothing extra — exactly one main-model call."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    calls, fake = _sequential_chat([
        "مباراة الزمالك أمام مولودية الجزائر يوم الجمعة.",
        "مباراة الزمالك أمام مولودية الجزائر يوم الجمعة."])
    monkeypatch.setattr("problem3_agent.agent.llm.chat", fake)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: "fake-key")
    _fallback_serper(monkeypatch)
    body = _chat("s-lang-ok-fb", "الزمالك امتى؟")
    assert len(calls) == 1
    assert body["reply"] == ("مباراة الزمالك أمام مولودية الجزائر يوم "
                             "الجمعة.")
    actions = [t["action"] for t in body["trace"]]
