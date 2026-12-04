"""Web search for the free chat (decision 55).

The free chat is a general assistant, but it only knows what the
model was trained on — it cannot answer questions about current
events, prices, or anything that changed since training. This
module adds a web search (Serper — the Google Search API) behind
a smart gate, so the chat searches only when it should:

  1. a narrow rule gate skips messages that clearly never need a
     search (greetings, thanks, small talk, creative writing,
     opinions, code, maths);
  2. otherwise one small constrained LLM call decides whether the
     message needs up-to-date or external facts, and writes a
     concise search query (agent.py's `_decide_search`);
  3. only then is the search API called, and its results are
     handed to the answer call as grounding — the model answers
     from the results and says so when they don't cover it.

The key is optional: without SERPER_API_KEY the free chat works
exactly as before — search is simply off. No key is ever
hard-coded here. Serper's free tier is 2,500 searches a month
and needs no payment card; the key belongs in the SERPER_API_KEY
environment variable (Vercel: Production + Preview, same as the
LLM key).
"""
from __future__ import annotations

import os
from datetime import datetime, timezone

import httpx

SERPER_URL = "https://google.serper.dev/search"
MAX_RESULTS = 5
# Keep the injected context small: the model only needs the gist
# of each result, not the whole page.
MAX_SNIPPET_CHARS = 300
MAX_CONTEXT_CHARS = 2000

_PLACEHOLDERS = {"", "<redacted>", "your-serper-api-key", "xxx"}


def search_config() -> str | None:
    """The Serper API key, or None when it is missing/placeholder —
    search is then off and the free chat behaves as before."""
    key = (os.environ.get("SERPER_API_KEY") or "").strip()
    if not key or "your_" in key.lower() or \
            key.lower() in _PLACEHOLDERS:
        return None
    return key


# Messages that clearly never need a search. The gate is
# deliberately narrow: a false "no search" would block a needed
# search, while a false "maybe" only costs one small decide call.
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


def web_search(query: str, api_key: str, http_post=None) -> list[dict]:
    """Search the web via Serper. Returns up to MAX_RESULTS
    results as {title, snippet, link}. Raises on any API or
    network failure — the caller answers without search instead.
    `http_post` is injectable for tests (defaults to httpx.post)."""
    post = http_post or httpx.post
    resp = post(SERPER_URL,
                json={"q": query, "num": MAX_RESULTS},
                headers={"X-API-KEY": api_key,
                         "Content-Type": "application/json"},
                timeout=10.0)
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


def format_results(results: list[dict]) -> str:
    """Numbered result list for the answer prompt, dated so the
    model can say 'as of' — capped so the context stays small."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    lines = [f"Web search results (retrieved {today}):"]
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. {r['title']}")
        if r["snippet"]:
            lines.append(f"   {r['snippet']}")
        lines.append(f"   {r['link']}")
    text = "\n".join(lines)
    return text[:MAX_CONTEXT_CHARS]
