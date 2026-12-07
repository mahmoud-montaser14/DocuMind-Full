"""Web search for the free chat (decision 58, replaces decision
55's Serper path).

The free chat is a general assistant, but it only knows what the
model was trained on — it cannot answer questions about current
events, prices, or anything that changed since training. This
module grounds the free chat in Google Search, through the
Gemini API's googleSearch tool — the model itself decides,
inside one call, whether the question needs a search:

  1. a narrow rule gate skips messages that clearly never need a
     search (greetings, thanks, small talk, creative writing,
     opinions, code, maths) — those are answered by the main
     model, no Gemini call at all;
  2. otherwise one Gemini call (gemini-3.5-flash-lite, native
     generateContent API) with the googleSearch tool: Gemini
     searches when the question needs it and answers from memory
     when it does not. The response carries groundingMetadata —
     the search queries it ran and the sources it used — so the
     chat can label the answer grounded and show the sources.

The decide call and the keyword fast path of decisions 55/57
are gone: no separate decide LLM call, no marker lists, no
third-party search provider. The key is the Gemini key the user
already has (GEMINI_API_KEY — a separate env var from the
production LLM key, which is Groq's now). Without it the free
chat answers with the main model as before — search is simply
off. Grounding on the free tier is free of charge up to 500
grounded requests a day (Google's pricing page, checked
2026-12-04), no billing account, no card.

Decision 59 adds the fallback, for when Gemini grounding is
unavailable (no key, bad key, quota): `fallback_search` tries
Serper (Google results, needs SERPER_API_KEY) and returns the
first provider that yields results. The message itself is the
query — no decide step. When every provider fails, the free chat
answers with the main model and the no-live-data rule
(decision 56). Wikipedia was in the chain at first and the user
rejected it (2026-12-04 ~20:03 EET): an encyclopedia is not
real-time grounding. Strong grounding here means the
Claude/ChatGPT class — the model searching the web itself —
which is what Gemini grounding already is; literal Claude /
ChatGPT / Perplexity APIs all need a paid key and a card
(verified: Perplexity's docs require a card for payment setup),
so they are out for a no-card user.

Decision 60 extends the fallback to every verified no-card
search provider the user pointed at (his OpenWebUI provider
screenshots, 2026-12-04): Serper → Tavily → Exa → Firecrawl →
SearXNG, tried in that order by a provider registry in
`fallback_search` — the first provider that returns results
wins, each failure is recorded. Tavily, Exa and SearXNG return
page content inside the search call itself, so their results
carry a "content" field and need no fetch; Serper and
Firecrawl return snippets only, so the top result is fetched
in full with Jina Reader (`fetch_page_text`, keyless) and its
text is appended to the prompt — a fetch failure never breaks
the answer, the snippets are used instead. Google Programmable
Search (Custom Search JSON API) was considered and EXCLUDED:
verified closed to new customers since 2026-01-20 and
discontinued 2027-01-01. Each provider needs its own free
no-card key in Vercel before it activates; without keys the
chain behaves exactly as decision 59.
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timezone

import httpx

GROUNDING_MODEL = "gemini-3.5-flash-lite"
_GENERATE_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GROUNDING_MODEL}:generateContent")

# Fallback search providers (decisions 59-60), tried in order.
SERPER_URL = "https://google.serper.dev/search"
TAVILY_URL = "https://api.tavily.com/search"
EXA_URL = "https://api.exa.ai/search"
FIRECRAWL_URL = "https://api.firecrawl.dev/v2/search"
JINA_READER_URL = "https://r.jina.ai/"
MAX_RESULTS = 5
# Keep the injected context small: the model only needs the gist
# of each result, not the whole page.
MAX_SNIPPET_CHARS = 300
# Page text a content-rich provider returns with the search call
# (Tavily, Exa, SearXNG) — shown in the prompt instead of the
# snippet when it is longer than the snippet.
MAX_CONTENT_CHARS = 500
MAX_CONTEXT_CHARS = 2000
# Jina Reader fetch: the full text of the top result, capped here
# at fetch time and again when it is appended to the prompt.
MAX_FETCH_CHARS = 4000
MAX_FETCH_CONTEXT_CHARS = 2000
# Providers whose search results are snippets only — the free
# chat fetches the top result's full text with Jina Reader when
# one of these wins. Tavily, Exa and SearXNG already return page
# text with the search call, so they are not in this set.
SNIPPET_ONLY_PROVIDERS = frozenset({"serper", "firecrawl"})

_PLACEHOLDERS = {"", "<redacted>", "xxx"}


def _api_key(env_var: str) -> str | None:
    """A configured API key for `env_var`, or None when it is
    missing or a placeholder — the provider is then skipped."""
    key = (os.environ.get(env_var) or "").strip()
    if not key or "your_" in key.lower() or \
            key.lower() in _PLACEHOLDERS:
        return None
    return key


def gemini_config() -> str | None:
    """The Gemini API key for grounding, or None when it is
    missing/placeholder — search is then off and the free chat
    answers with the main model as before."""
    return _api_key("GEMINI_API_KEY")


# Messages that clearly never need a search. The gate is
# deliberately narrow: a false "no search" would block a needed
# search, while a false "maybe" only costs one grounded call.
# Short greetings/thanks are matched on the whole message (so
# "hi" never matches inside "this"); the rest are prefixes or
# distinctive phrases, in English and Arabic.
_WHOLE_NO_SEARCH = {
    "hi", "hello", "hey", "salam", "ok", "okay", "thanks",
    "thank you", "تمام", "شكرا", "شكراً", "مرحبا", "أهلا", "اهلا",
    "السلام عليكم", "ازيك", "إزيك", "عامل ايه", "صباح الخير",
    "مساء الخير",
}
_PREFIX_NO_SEARCH = (
    "hello", "hi ", "hey ", "good morning", "good evening",
    "صباح الخير", "مساء الخير", "السلام عليكم", "مرحبا", "اهلا",
    "أهلا", "ازيك", "إزيك", "عامل ايه", "شكرا", "شكراً",
    "thank you", "thanks",
)
_ANYWHERE_NO_SEARCH = (
    "write a story", "write a poem", "write a post",
    "اكتبلي قصة", "اكتب قصة", "اكتبلي شعر", "اكتب شعر",
    "اكتبلي بوست", "اكتب بوست",
    "what do you think", "رأيك ايه", "رأيك في",
    "اقترح اسم", "suggest a name",
    "write code", "اكتب كود", "debug", "fix this code",
    "احسب", "calculate", "حل المعادلة", "solve the equation",
)


def rule_says_no_search(message: str) -> bool:
    """True when the message clearly never needs a web search."""
    m = (message or "").strip().lower()
    if not m:
        return True
    if m in _WHOLE_NO_SEARCH:
        return True
    if m.startswith(_PREFIX_NO_SEARCH):
        return True
    return any(p in m for p in _ANYWHERE_NO_SEARCH)


def today_str() -> str:
    """Today's date as the user experiences it — e.g. 'Friday,
    4 December 2026'. Africa/Cairo when the tz database is
    available, UTC otherwise (the server runs on UTC; the two
    differ only between midnight and 02:00 Cairo time). The free
    chat puts this in its system prompt so the model never has to
    guess what day it is."""
    try:
        from zoneinfo import ZoneInfo
        now = datetime.now(ZoneInfo("Africa/Cairo"))
    except Exception:  # noqa: BLE001 - no tz database, use UTC
        now = datetime.now(timezone.utc)
    return f"{now.strftime('%A')}, {now.day} {now.strftime('%B %Y')}"


# §98 (N-37): Gemini grounding's 500 req/day cap died
# mid-day with no warning — the count was invisible. The
# count is kept in memory per UTC day (the server is one
# process; a restart resets it, which only UNDER-counts,
# never over-counts — the safe direction). Once the count
# passes GEMINI_PREFER_FALLBACK_AT, the agent prefers the
# Serper/Tavily chain first instead of spending the last of
# the quota. Caveat: the OCR vision path
# (problem1_rag/ocr.py) uses the same gemini-3.5-flash-lite
# model and the same 500/day pool but is NOT counted here —
# this is a grounding counter, and the true remaining pool
# is (500 - this count - OCR calls). The 400 threshold
# leaves headroom for that uncounted OCR use.
GEMINI_DAILY_LIMIT = 500
GEMINI_PREFER_FALLBACK_AT = 400
_gemini_grounding_day: str | None = None
_gemini_grounding_count = 0


def _gemini_today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def gemini_grounding_count_today() -> int:
    """Grounding calls completed so far today (UTC)."""
    if _gemini_grounding_day != _gemini_today():
        return 0
    return _gemini_grounding_count


def gemini_grounding_should_prefer_fallback() -> bool:
    """True once today's grounding count has passed the
    prefer-fallback threshold — spend Serper/Tavily first
    and keep the last of the Gemini pool in reserve."""
    return (gemini_grounding_count_today()
            >= GEMINI_PREFER_FALLBACK_AT)


def _note_gemini_grounding_call() -> None:
    """Count one completed grounding call. Never raises."""
    global _gemini_grounding_day, _gemini_grounding_count
    try:
        today = _gemini_today()
        if _gemini_grounding_day != today:
            _gemini_grounding_day = today
            _gemini_grounding_count = 0
        _gemini_grounding_count += 1
    except Exception:  # noqa: BLE001 - counting must never break a call
        pass


def reset_gemini_grounding_counter_for_tests() -> None:
    global _gemini_grounding_day, _gemini_grounding_count
    _gemini_grounding_day = None
    _gemini_grounding_count = 0


def gemini_grounded_answer(message: str, history: list,
                           system: str, api_key: str,
                           http_post=None,
                           timeout: float | None = None) -> dict:
    """One grounded Gemini call. `history` is the chat history
    (list of {"role", "content"} as the app keeps it); the last
    six turns plus the message become the contents, `system` is
    the system instruction, and the googleSearch tool lets Gemini
    search the web when the question needs it. Returns {"text",
    "searched", "sources": [{title, link}], "queries": [str]} —
    `searched` is True only when the response actually cites web
    sources. Raises on any API or network failure (or no
    candidates) — the caller answers with the main model instead.
    `http_post` is injectable for tests (defaults to httpx.post).
    §98 (N-37): every completed call is counted in the daily
    grounding counter (see _note_gemini_grounding_call) — the
    cap died mid-day once already, invisibly."""
    post = http_post or httpx.post
    contents = []
    for h in (history or [])[-6:]:
        role = "model" if h.get("role") == "assistant" else "user"
        text = (h.get("content") or "").strip()
        if text:
            contents.append({"role": role,
                             "parts": [{"text": text}]})
    contents.append({"role": "user", "parts": [{"text": message}]})
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": contents,
        "tools": [{"googleSearch": {}}],
        "generationConfig": {"temperature": 0.0,
                             "maxOutputTokens": 1024},
    }
    resp = post(_GENERATE_URL, json=body,
                headers={"x-goog-api-key": api_key,
                         "Content-Type": "application/json"},
                timeout=30.0 if timeout is None else timeout)
    resp.raise_for_status()
    # §98 (N-37): the call completed — count it against the
    # daily grounding pool before parsing (a call with no
    # candidates still spent quota).
    _note_gemini_grounding_call()
    data = resp.json()
    candidates = data.get("candidates") or []
    if not candidates:
        raise ValueError("Gemini returned no candidates")
    cand = candidates[0]
    text = "".join(p.get("text", "") for p in
                   (cand.get("content") or {}).get("parts") or []).strip()
    meta = cand.get("groundingMetadata") or {}
    sources = []
    for chunk in meta.get("groundingChunks") or []:
        web = chunk.get("web") or {}
        title = (web.get("title") or "").strip()
        uri = (web.get("uri") or "").strip()
        if title and uri:
            sources.append({"title": title, "link": uri})
    queries = [q for q in (meta.get("webSearchQueries") or [])
               if isinstance(q, str)]
    return {"text": text, "searched": bool(sources),
            "sources": sources, "queries": queries}


def serper_config() -> str | None:
    """The Serper API key, or None when it is missing/placeholder
    — the fallback chain then skips Serper and tries the next
    provider."""
    return _api_key("SERPER_API_KEY")


def tavily_config() -> str | None:
    """The Tavily API key, or None when missing/placeholder."""
    return _api_key("TAVILY_API_KEY")


def exa_config() -> str | None:
    """The Exa API key, or None when missing/placeholder."""
    return _api_key("EXA_API_KEY")


def firecrawl_config() -> str | None:
    """The Firecrawl API key, or None when missing/placeholder."""
    return _api_key("FIRECRAWL_API_KEY")


def searxng_config() -> str | None:
    """The base URL of a SearXNG instance, or None when unset —
    SearXNG needs no key at all, but it is DISABLED unless the
    user points it at an instance. No public instance is ever
    hardcoded here."""
    url = (os.environ.get("SEARXNG_URL") or "").strip().rstrip("/")
    if not url or "your_" in url.lower() or \
            url.lower() in _PLACEHOLDERS:
        return None
    return url


def serper_search(query: str, api_key: str, http_post=None,
                  http_get=None, timeout: float = 10.0) -> list[dict]:
    """Search the web via Serper. Returns up to MAX_RESULTS
    results as {title, snippet, link} — snippets only, no page
    text. Raises on any API or network failure — the caller
    tries the next provider instead. `http_post` is injectable
    for tests (defaults to httpx.post); `http_get` is unused
    here, kept so every provider takes the same call shape."""
    post = http_post or httpx.post
    resp = post(SERPER_URL,
                json={"q": query, "num": MAX_RESULTS},
                headers={"X-API-KEY": api_key,
                         "Content-Type": "application/json"},
                timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    results = []
    for item in (data.get("organic") or [])[:MAX_RESULTS]:
        title = (item.get("title") or "").strip()
        snippet = (item.get("snippet") or "").strip()
        link = (item.get("link") or "").strip()
        if not title or not link:
            continue
        results.append({"title": title,
                        "snippet": snippet[:MAX_SNIPPET_CHARS],
                        "link": link})
    return results


def tavily_search(query: str, api_key: str, http_post=None,
                  http_get=None, timeout: float = 10.0) -> list[dict]:
    """Search the web via Tavily. Returns up to MAX_RESULTS
    results as {title, snippet, link, content} — Tavily returns
    a content summary per result, so `content` carries page
    text and no fetch is needed. Basic depth costs 1 credit a
    search; include_answer stays off (the main model writes the
    answer, Tavily only supplies the facts). Raises on any API
    or network failure."""
    post = http_post or httpx.post
    resp = post(TAVILY_URL,
                json={"query": query, "search_depth": "basic",
                      "max_results": MAX_RESULTS,
                      "include_answer": False,
                      "include_raw_content": False},
                headers={"Authorization": f"Bearer {api_key}",
                         "Content-Type": "application/json"},
                timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    results = []
    for item in (data.get("results") or [])[:MAX_RESULTS]:
        title = (item.get("title") or "").strip()
        content = (item.get("content") or "").strip()
        link = (item.get("url") or "").strip()
        if not title or not link:
            continue
        results.append({"title": title,
                        "snippet": content[:MAX_SNIPPET_CHARS],
                        "link": link, "content": content})
    return results


def exa_search(query: str, api_key: str, http_post=None,
               http_get=None, timeout: float = 10.0) -> list[dict]:
    """Search the web via Exa. Returns up to MAX_RESULTS results
    as {title, snippet, link, content} — the highlights Exa
    picks per result are the page text, so `content` is the
    joined highlights (falling back to the full text) and no
    fetch is needed. Raises on any API or network failure."""
    post = http_post or httpx.post
    resp = post(EXA_URL,
                json={"query": query, "type": "auto",
                      "numResults": MAX_RESULTS,
                      "contents": {"highlights": True}},
                headers={"x-api-key": api_key,
                         "Content-Type": "application/json"},
                timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    results = []
    for item in (data.get("results") or [])[:MAX_RESULTS]:
        title = (item.get("title") or "").strip()
        link = (item.get("url") or "").strip()
        if not title or not link:
            continue
        highlights = [h.strip() for h in
                      (item.get("highlights") or [])
                      if isinstance(h, str) and h.strip()]
        text = (item.get("text") or "").strip()
        content = " ".join(highlights) or text
        snippet = (highlights[0] if highlights else text)
        results.append({"title": title,
                        "snippet": snippet[:MAX_SNIPPET_CHARS],
                        "link": link, "content": content})
    return results


def firecrawl_search(query: str, api_key: str, http_post=None,
                     http_get=None, timeout: float = 10.0) -> list[dict]:
    """Search the web via Firecrawl. Returns up to MAX_RESULTS
    results as {title, snippet, link} — snippets only (the
    description of each web result), no page text. A response
    with success=false raises, so the caller tries the next
    provider. Raises on any API or network failure."""
    post = http_post or httpx.post
    resp = post(FIRECRAWL_URL,
                json={"query": query, "limit": MAX_RESULTS,
                      "sources": [{"type": "web"}]},
                headers={"Authorization": f"Bearer {api_key}",
                         "Content-Type": "application/json"},
                timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    if not data.get("success", True):
        raise ValueError("Firecrawl search was not successful")
    results = []
    web = (data.get("data") or {}).get("web") or []
    for item in web[:MAX_RESULTS]:
        title = (item.get("title") or "").strip()
        snippet = (item.get("description") or "").strip()
        link = (item.get("url") or "").strip()
        if not title or not link:
            continue
        results.append({"title": title,
                        "snippet": snippet[:MAX_SNIPPET_CHARS],
                        "link": link})
    return results


def searxng_search(query: str, base_url: str, http_post=None,
                   http_get=None, timeout: float = 10.0) -> list[dict]:
    """Search the web via a SearXNG instance at `base_url`
    (GET {base_url}/search?q=...&format=json). Returns up to
    MAX_RESULTS results as {title, snippet, link, content} —
    SearXNG returns the result text, so `content` carries it
    and no fetch is needed. Raises on any API or network
    failure."""
    get = http_get or httpx.get
    resp = get(f"{base_url}/search",
               params={"q": query, "format": "json"},
               timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    results = []
    for item in (data.get("results") or [])[:MAX_RESULTS]:
        title = (item.get("title") or "").strip()
        content = (item.get("content") or "").strip()
        link = (item.get("url") or "").strip()
        if not title or not link:
            continue
        results.append({"title": title,
                        "snippet": content[:MAX_SNIPPET_CHARS],
                        "link": link, "content": content})
    return results


def fetch_page_text(url: str, http_get=None) -> str:
    """Fetch a page's full text via Jina Reader — keyless, no
    account: GET https://r.jina.ai/<url> returns the page as
    Markdown. Returns the text capped at MAX_FETCH_CHARS.
    Raises on any failure or an empty page — the caller falls
    back to the search snippets instead."""
    get = http_get or httpx.get
    resp = get(f"{JINA_READER_URL}{url}", timeout=15.0)
    resp.raise_for_status()
    text = (resp.text or "").strip()
    if not text:
        raise ValueError("Jina Reader returned an empty page")
    return text[:MAX_FETCH_CHARS]


def format_results(results: list[dict], fetched: str | None = None) -> str:
    """Numbered result list for the answer prompt, dated so the
    model can say 'as of' — capped so the context stays small.
    When a result carries 'content' (Tavily, Exa, SearXNG
    return page text with the search call), the content is
    shown instead of the snippet when it is longer; otherwise
    the snippet is shown. `fetched` is the full text of the
    top result (Jina Reader, snippet-only providers only),
    appended after the list and labelled as the page's full
    text, capped separately."""
    today = today_str()
    lines = [f"Web search results (retrieved {today}):"]
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. {r['title']}")
        snippet = (r.get("snippet") or "").strip()
        content = (r.get("content") or "").strip()
        body = content if len(content) > len(snippet) else snippet
        if body:
            lines.append(f"   {body[:MAX_CONTENT_CHARS]}")
        lines.append(f"   {r['link']}")
    text = "\n".join(lines)[:MAX_CONTEXT_CHARS]
    if fetched:
        text += ("\n\nFull text of the top result (fetched from the "
                 "page):\n" + fetched[:MAX_FETCH_CONTEXT_CHARS])
    return text


# The fallback chain (decision 60), in order: the first
# configured provider that returns results wins. Each entry is
# (name, config function, search function). A provider with no
# key (or, for SearXNG, no instance URL) is skipped silently;
# a provider that raises or returns nothing is recorded in
# "failed" and the next one is tried.
_PROVIDERS = (
    ("serper", serper_config, serper_search),
    ("tavily", tavily_config, tavily_search),
    ("exa", exa_config, exa_search),
    ("firecrawl", firecrawl_config, firecrawl_search),
    ("searxng", searxng_config, searxng_search),
)


# §91: the fallback chain's own budget. Five providers at 10 s
# each is 50 s of search alone — plus Gemini (30 s) and the main
# model call, the Search-forced turn blew past the ~60 s function
# timeout and died with no answer at all (live 2026-12-07). The
# chain now has one deadline from its start: each provider gets
# at most the remaining time (never more than its 10 s), and the
# chain stops when the budget is spent. The return shape is
# unchanged — {"provider", "results", "failed"} — so callers
# that never pass a budget see the same contract.
_FALLBACK_BUDGET_S = 20.0


# §98 (N-38): a short in-memory cache for identical
# search queries — one provider call per distinct query
# per 10 minutes, not one per turn. Only successful
# non-empty results are cached (an empty or failed result
# is not worth remembering). Keyed on the normalised query
# (lowercased, whitespace collapsed).
_SEARCH_CACHE_TTL_S = 600.0
_search_cache: dict[str, tuple[float, dict]] = {}


def _search_cache_key(message: str) -> str:
    return " ".join((message or "").lower().split())


def reset_search_cache_for_tests() -> None:
    _search_cache.clear()


def fallback_search(message: str, http_post=None,
                    http_get=None, budget_s: float | None = None,
                    allow_empty_escalation: bool = False) -> dict:
    """The fallback, used when Gemini grounding is out (no key,
    bad key, quota, empty answer). Tries the configured
    providers in order — Serper, Tavily, Exa, Firecrawl,
    SearXNG — and returns {"provider": <name>|None, "results":
    [...], "failed": [...]}. The message itself is the query —
    no decide step. `http_get` is used by SearXNG (and kept in
    the signature for the tests' call shape). §91: the chain is
    bounded by _FALLBACK_BUDGET_S from its start — a provider
    that would run past the budget is skipped, so a turn that
    searches can never eat the whole function timeout before
    the answer call starts. §96: `budget_s` overrides that
    budget with the caller's remaining time (deep research
    passes its shrinking overall budget here).
    §98 (N-38): two cost controls. (1) Cache: an identical
    query inside 10 minutes reuses the cached result. (2)
    One provider attempt for an ordinary query: the first
    provider that answers without error ends the chain, even
    when it answers empty — an empty answer is a miss, not a
    failure, and a second billable call for the same question
    is not worth it. Escalation on empty is kept behind
    `allow_empty_escalation` for the caller that genuinely
    needs it (an error still escalates — a crashed provider
    is not a miss)."""
    key = _search_cache_key(message)
    hit = _search_cache.get(key)
    if hit is not None and (time.monotonic() - hit[0]
                            < _SEARCH_CACHE_TTL_S):
        cached = hit[1]
        return {"provider": cached["provider"],
                "results": list(cached["results"]),
                "failed": list(cached["failed"])}
    failed = []
    deadline = time.monotonic() + (
        _FALLBACK_BUDGET_S if budget_s is None else max(0.0, budget_s))
    for name, config_fn, search_fn in _PROVIDERS:
        credential = config_fn()
        if credential is None:
            continue
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            results = search_fn(
                message, credential,
                http_post=http_post, http_get=http_get,
                timeout=min(10.0, remaining))
            if results:
                out = {"provider": name, "results": results,
                       "failed": failed}
                _search_cache[key] = (time.monotonic(), out)
                return out
        except Exception:  # noqa: BLE001 - try the next provider
            failed.append(name)
            continue
        # No results without an error: a miss, not a crash —
        # the next provider is NOT tried by default (§98,
        # N-38: one provider attempt per ordinary query).
        failed.append(name)
        if not allow_empty_escalation:
            return {"provider": None, "results": [],
                    "failed": failed}
    return {"provider": None, "results": [], "failed": failed}
