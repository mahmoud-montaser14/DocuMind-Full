"""Search race + wide search cache for the agent package.

Split out of agent.py in Phase 6 (2026-12-10) -- pure move,
no behavior change. See docs/refactor-20261209.md.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import re
import time
import unicodedata
from ..search import (SNIPPET_ONLY_PROVIDERS, fallback_search,
                     fetch_page_text, format_results, gemini_config,
                     gemini_grounded_answer,
                     gemini_grounding_should_prefer_fallback, today_str)



# --- Search: parallel race + wider cache (§perf, plan §3.3b/c) -------


def _gemini_result_usable(result) -> bool:
    """Whether a Gemini grounding result is an answer worth
    using: a dict with non-empty text. An empty answer is a
    miss, not a usable result — the race keeps waiting for
    the fallback leg instead."""
    return (isinstance(result, dict)
            and bool((result.get("text") or "").strip()))



def _fallback_result_usable(result) -> bool:
    """Whether a fallback-search result is evidence worth
    using: a provider answered with at least one result."""
    return (isinstance(result, dict)
            and result.get("provider") is not None
            and bool(result.get("results")))



def _race_search(gemini_fn, fallback_fn):
    """§perf (plan §3.3b): run the Gemini-grounding leg and the
    fallback-chain leg CONCURRENTLY (ThreadPoolExecutor — both
    legs are blocking httpx calls) and take the first usable
    answer. Returns (gemini_result, fallback_result):
    gemini_result is the grounded answer when Gemini produced
    a usable one first, else None; fallback_result is the
    fallback chain's dict when it produced usable evidence
    first — or when NEITHER leg was usable, so the caller can
    still report WHICH providers failed (the §91
    search_forced_failed reason). A leg that raises is
    unusable, never fatal. The losing leg is abandoned — its
    result discarded — and the pool is shut down WITHOUT
    waiting, so the winner's latency is the turn's latency:
    a slow loser must not hold the answer hostage. Cost (the
    plan's acknowledged one): duplicate provider spend on
    turns where both legs run.
    Follow-up (not done here): when the fallback wins first,
    a short grace window for a nearly-done Gemini answer
    could beat the fallback+main-call total — measure live
    before adding it."""
    pool = ThreadPoolExecutor(max_workers=2)
    try:
        futures = {pool.submit(gemini_fn): "gemini",
                   pool.submit(fallback_fn): "fallback"}
        fallback_result = None
        for done in as_completed(list(futures)):
            leg = futures[done]
            try:
                result = done.result()
            except Exception:  # noqa: BLE001 - a dead leg is unusable
                result = None
            if leg == "gemini":
                if _gemini_result_usable(result):
                    return result, None
            else:
                fallback_result = result
                if _fallback_result_usable(result):
                    return None, result
        return None, fallback_result
    finally:
        # Do not wait: the loser may still be mid-request, and
        # its result is discarded either way. shutdown(wait=False)
        # lets the running leg finish its HTTP call, then the
        # worker exits — no thread leak, no wait.
        pool.shutdown(wait=False, cancel_futures=True)



# The real fallback chain, saved at import time: _cached_fallback_search
# below must only cache results from the REAL chain. Test stubs
# monkeypatch agent.fallback_search — caching a stub's results
# would leak one test's canned results into the next test asking
# the same question, so a stubbed chain is never cached.
_REAL_FALLBACK_SEARCH = fallback_search



def _normalize_search_key(message: str) -> str:
    """§perf (plan §3.3c): the wider cache key — lowercase,
    diacritics stripped (Arabic tashkeel and Latin accents are
    combining marks under NFKD), punctuation dropped, whitespace
    collapsed. Near-repeat questions ("ما هي عاصمة فرنسا؟" vs
    "ما هي عاصمة فرنسا") share one key; the key is never shown
    to the user, only used to look the cached result up."""
    text = (message or "").lower()
    text = "".join(ch for ch in unicodedata.normalize("NFKD", text)
                   if not unicodedata.combining(ch))
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()



# §perf (plan §3.3c): the wider in-process search cache — the
# normalised key above, 60-minute TTL (search.py's own cache
# is exact-query only, 10 minutes). Only non-empty results are
# cached, like search.py's cache; a hit returns copies, so a
# caller can never mutate the cached entry. Capped at 200
# entries (FIFO evict) so a long-lived process cannot grow it
# without bound. Follow-up (recorded, no migration written):
# a SHARED cache across instances (a Supabase table, as the
# plan proposes) — the final phase already has enough live
# SQL to run, so the table is a follow-up, not this round.
_SEARCH_CACHE_WIDE_TTL_S = 3600.0

_SEARCH_CACHE_WIDE_MAX = 200

_search_cache_wide: dict[str, tuple[float, dict]] = {}



def _cached_fallback_search(message: str, budget_s=None,
                            **kwargs) -> dict:
    """fallback_search behind the wider cache above. A hit
    skips the providers entirely; a miss runs the chain and
    stores a non-empty result under the normalised key. See
    _REAL_FALLBACK_SEARCH: stubbed chains are never cached."""
    from . import _REAL_FALLBACK_SEARCH, fallback_search
    key = _normalize_search_key(message)
    hit = _search_cache_wide.get(key)
    if hit is not None and (time.monotonic() - hit[0]
                            < _SEARCH_CACHE_WIDE_TTL_S):
        cached = hit[1]
        return {"provider": cached["provider"],
                "results": list(cached["results"]),
                "failed": list(cached["failed"])}
    out = fallback_search(message, budget_s=budget_s, **kwargs)
    if (out.get("provider") is not None and out.get("results")
            and fallback_search is _REAL_FALLBACK_SEARCH):
        if len(_search_cache_wide) >= _SEARCH_CACHE_WIDE_MAX:
            _search_cache_wide.pop(next(iter(_search_cache_wide)))
        _search_cache_wide[key] = (time.monotonic(), out)
    return out



def reset_search_cache_wide_for_tests() -> None:
    """Clear the wider search cache (tests only)."""
    _search_cache_wide.clear()
