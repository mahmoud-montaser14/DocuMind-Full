"""LLM client: OpenAI-compatible chat completions, temperature 0.

- Timeouts on every call, bounded retries with backoff.
- If no key is set, `available()` is False and callers must use
  their labelled fallback (extractive answer / rule-based extraction)
  instead of inventing an answer.

Endpoint / model / key resolution (`resolve_llm_config`, in this
order — the same order the other problems use, duplicated here so
this problem stays self-contained):

(a) LLM_BASE_URL set: use it as the OpenAI-compatible endpoint,
    with LLM_MODEL (or a default for the key in use) and whichever
    key is set — LLM_API_KEY first, else OPENAI_API_KEY.
(b) Else OPENAI_API_KEY set: the OpenAI default endpoint
    https://api.openai.com/v1, model LLM_MODEL or gpt-4o-mini.
(c) Else LLM_API_KEY set: the Gemini defaults — endpoint
    https://generativelanguage.googleapis.com/v1beta/openai/
    and model gemini-3.5-flash-lite (LLM_MODEL overrides the model).

So setting only LLM_API_KEY keeps the previous default behaviour
(Gemini, gemini-3.5-flash-lite). If both keys are set and no custom
endpoint is given, the OpenAI key wins (rule (b) comes before (c)).

Text-LLM failover chain (decision 66): `chat()` tries the providers
in `resolve_llm_chain()` order — primary first, then NVIDIA, then
Gemini, then OpenAI — each only when its key is set. A provider
that returns a successful non-empty reply wins; HTTP errors
(including 429 after retries), timeouts, network errors and empty
replies move on to the next provider. `available()` is True when
the chain is non-empty; `last_provider_name()` reports which
provider answered the most recent successful call.

Groq multi-model split (§86, measured live 2026-12-06 — 25 API
calls, see ~/workspace/groq-models-test-20261206.md):
- allam-2-7b (`chat_utility`): small utility calls — router JSON,
  memory extraction, simplification. 6/6 passed, 0.7-1.3 s/call
  (vs Qwen 4-5 s under load), on its own 7K req/day pool. Qwen
  stays the fallback for any utility call returning invalid JSON.
- openai/gpt-oss-120b (`groq-120b` chain entry): second Groq text
  model for MAIN answers — failover after Qwen, before NVIDIA /
  Gemini. +1K req/day. NEVER the DeepThink rewrite: it kept
  "يولو (أنت فقط انظر مرة)" at low AND medium reasoning effort
  and added foreign slips at medium; Qwen rewrote the same draft
  5/5 clean. Rewrite/verify calls pass groq_failover=False.
- meta-llama/llama-prompt-guard-2-86m (`guard_score`): cheap
  prompt-injection pre-filter, threshold 0.5. 5/5 legit Arabic
  questions scored ≤0.001; 2/3 injections caught — but a
  DAN-style Arabic jailbreak scored 0.0037, so it is a filter,
  NOT a security guarantee.
- gpt-oss-20b: NO role (misrouted a personal question to
  general_question). Orpheus TTS: NOT wired (HTTP 400
  model_terms_required — the user must accept terms himself).
Effective text budget: 9K req/day vs 1K Qwen-only (1K Qwen + 1K
120b + 7K allam), and the output-token load spreads across
models. All three are Groq models on the SAME endpoint/key as
the primary, so they are only wired when the primary IS Groq.
Hidden Qwen cap (NOT on the limits page): 1,000 output tokens
per minute (OTPM) — a rewrite call 429'd twice on it and
succeeded only after a 65 s wait, so OTPM 429s wait out the
per-minute window instead of hammering (see _is_otpm_error).
§88: that wait is what made first replies take 60-90 s and
follow-ups 3-5 min then 504 — an OTPM 429 now fails over
IMMEDIATELY to the next provider (its own pool can answer
now) instead of waiting out the window inside one request;
a plain 429 gets one short wait, then also fails over.
"""
from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path

import httpx

# Load .env if python-dotenv is installed (it is in requirements.txt).
# Searches this file's folder and its parents, so a .env at the repo
# root works when running from a problem folder, and vice versa.
# override=False: real environment variables always win over .env.
# If python-dotenv is missing, this is a no-op and the app falls back
# to real environment variables only.
try:
    from dotenv import load_dotenv as _load_dotenv
except ImportError:  # pragma: no cover - dotenv not installed
    _load_dotenv = None

if _load_dotenv is not None:
    for _dir in (Path(__file__).resolve().parent,
                 Path(__file__).resolve().parent.parent):
        _env_file = _dir / ".env"
        if _env_file.is_file():
            _load_dotenv(_env_file, override=False)

# Placeholder values shipped in .env.example / .env do not count as a
# real key: with a placeholder the app must stay in fallback mode.
_PLACEHOLDER_KEYS = {"your_gemini_api_key_here", "your_api_key",
                     "your_api_key_here", "your_openai_api_key_here",
                     "your_nvidia_api_key_here", "<redacted>"}

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_DEFAULT_MODEL = "gemini-3.5-flash-lite"
OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_DEFAULT_MODEL = "gpt-4o-mini"
# Default model when only LLM_API_KEY is set (rule (c)).
DEFAULT_MODEL = GEMINI_DEFAULT_MODEL
# Text-LLM failover chain (decision 66). NVIDIA's default model is
# the small Nemotron reasoning model: the larger Mistral Large 4
# reasons so long that a normal question exceeds the 30 s call
# timeout (measured live 2026-12-04: trivial prompt 21 s, realistic
# prompt >120 s with no reply), while Nemotron answers the same
# question in ~2 s. NVIDIA_MODEL overrides it.
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_DEFAULT_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
# Gemini chain entry: hardcoded — there is no GEMINI_TEXT_MODEL knob
# anywhere in the codebase (gemini-3.5-flash-lite is also the
# grounding model in search.py). LLM_MODEL is NOT reused here: in
# production it names the Groq model, which Gemini would reject.
GEMINI_CHAIN_MODEL = "gemini-3.5-flash-lite"

# Groq multi-model split (§86 — see the module docstring for the
# measured verdicts). Env knobs override the model ids; an empty
# value disables that entry.
GROQ_UTILITY_MODEL_DEFAULT = "allam-2-7b"
GROQ_FAILOVER_MODEL_DEFAULT = "openai/gpt-oss-120b"
GROQ_GUARD_MODEL_DEFAULT = "meta-llama/llama-prompt-guard-2-86m"
GROQ_FAILOVER_NAME = "groq-120b"
PROMPT_GUARD_THRESHOLD = 0.5
# Hidden Qwen output-tokens-per-minute cap (measured 2026-12-06):
# an OTPM 429 waits at least this long, at most OTPM_MAX_WAIT_S.
# §88: these are kept only as documentation of the measured cap —
# _call_provider_full no longer waits them out (see
# _OTPMExhausted): waiting 60 s inside a request that must fit
# the function timeout is what turned an OTPM 429 into a 3-5 min
# reply.
OTPM_MIN_WAIT_S = 60.0
OTPM_MAX_WAIT_S = 65.0
# A plain (non-OTPM) 429 gets at most this one short wait before
# the provider is abandoned for the next one (§88). A provider
# Retry-After longer than this is NOT honoured — the next
# provider answers now, and the capped provider is retried on
# the next message, not this one.
MAX_429_WAIT_S = 10.0


class _OTPMExhausted(RuntimeError):
    """An OTPM 429 from one provider: the per-minute output-token
    cap is hit, and the right move is immediate failover to the
    next provider — never a 60-65 s wait inside this request
    (§88). chat() catches it per provider and moves on."""

logger = logging.getLogger(__name__)
# Name of the provider that answered the most recent successful
# chat() call ("primary", "nvidia", "gemini" or "openai"), or None
# before any call has succeeded.
_last_provider: str | None = None
TIMEOUT_S = 30.0
MAX_RETRIES = 2
# Minimum seconds between LLM calls. The golden set + invoice run fire
# ~20 calls in a burst, and Gemini's free tier rate-limits that (429);
# retries only amplify the burst. 7 s spacing keeps the sustained rate
# under ~8 calls/minute.
_MIN_INTERVAL_S = 7.0
_last_call_at = 0.0


def _throttle(min_interval: float | None = None) -> None:
    global _last_call_at
    interval = _MIN_INTERVAL_S if min_interval is None else min_interval
    wait = interval - (time.monotonic() - _last_call_at)
    if wait > 0:
        time.sleep(wait)
    _last_call_at = time.monotonic()


def _clean_env(name: str) -> str:
    """One env var, stripped; empty when unset or blank."""
    return (os.environ.get(name) or "").strip()


def _clean_key(name: str) -> str:
    """One API-key env var: stripped, and empty when unset, blank,
    or a placeholder from .env.example."""
    value = _clean_env(name)
    if not value or value in _PLACEHOLDER_KEYS:
        return ""
    return value


def _is_groq_url(base_url: str | None) -> bool:
    """True when the endpoint is Groq (its base_url contains
    groq.com). The test fake https://groq.example.com/v1 does
    NOT contain groq.com, so tests keep the old chain."""
    return "groq.com" in (base_url or "")


def _groq_model(env_name: str, default: str) -> str:
    """One Groq model id, env-overridable. Unset means the
    default; set-but-empty DISABLES that entry (an empty
    GROQ_FAILOVER_MODEL removes the failover, it does not
    silently fall back to the default)."""
    raw = os.environ.get(env_name)
    if raw is None:
        return default
    return raw.strip()


def _groq_failover_entry(primary: dict) -> dict | None:
    """The Groq-side failover entry (openai/gpt-oss-120b) for a
    Groq primary: same endpoint and key, second model — +1K
    req/day, tried after Qwen and before NVIDIA/Gemini. None
    when the primary is not Groq, the model id is disabled
    (empty GROQ_FAILOVER_MODEL), or the primary already IS the
    failover model. Added directly to the chain, not via _add:
    _add dedupes on (base_url, api_key), which the failover
    shares with the primary."""
    model = _groq_model("GROQ_FAILOVER_MODEL",
                        GROQ_FAILOVER_MODEL_DEFAULT)
    if not model or not _is_groq_url(primary.get("base_url")):
        return None
    if model == primary["model"]:
        return None
    return {"name": GROQ_FAILOVER_NAME,
            "base_url": primary["base_url"].rstrip("/"),
            "model": model, "api_key": primary["api_key"]}


def resolve_llm_config() -> dict:
    """Resolve the LLM endpoint, model and key from the environment.

    Returns {"base_url": str | None, "model": str, "api_key": str | None}.
    base_url / api_key are None when no usable key is set (the caller
    must then use its labelled fallback). The model is always a
    concrete name, even with no key, so /health can report it.
    Resolution order: (a) LLM_BASE_URL, (b) OPENAI_API_KEY,
    (c) LLM_API_KEY (Gemini defaults). See the module docstring.
    """
    llm_key = _clean_key("LLM_API_KEY")
    openai_key = _clean_key("OPENAI_API_KEY")
    custom_url = _clean_env("LLM_BASE_URL")
    model = _clean_env("LLM_MODEL")
    if custom_url:
        # (a) Custom OpenAI-compatible endpoint, whichever key is set.
        # The model default follows the key in use: a Gemini key
        # keeps the Gemini model, an OpenAI key the OpenAI model.
        default_model = (OPENAI_DEFAULT_MODEL
                         if openai_key and not llm_key
                         else GEMINI_DEFAULT_MODEL)
        return {"base_url": custom_url.rstrip("/"),
                "model": model or default_model,
                "api_key": llm_key or openai_key or None}
    if openai_key:
        # (b) OpenAI key, default endpoint, gpt-4o-mini by default.
        return {"base_url": OPENAI_BASE_URL,
                "model": model or OPENAI_DEFAULT_MODEL,
                "api_key": openai_key}
    if llm_key:
        # (c) Gemini key only: Gemini defaults.
        return {"base_url": GEMINI_BASE_URL,
                "model": model or GEMINI_DEFAULT_MODEL,
                "api_key": llm_key}
    return {"base_url": None,
            "model": model or GEMINI_DEFAULT_MODEL,
            "api_key": None}


def resolve_llm_chain() -> list[dict]:
    """Ordered text-LLM failover chain (decision 66).

    [0] is the primary (the existing resolve_llm_config); then
    the Groq failover (gpt-oss-120b, Groq primaries only — see
    _groq_failover_entry), then NVIDIA, Gemini, OpenAI — each
    only when its key is set and not a placeholder. An entry
    duplicating an earlier (base_url, api_key) pair is skipped,
    so a primary that already IS Gemini or OpenAI is not tried
    twice. A future provider is one more _add() call here, not
    a new code path. Returns [] when no key is set at all.
    """
    chain: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def _add(name: str, base_url: str, model: str, api_key: str) -> None:
        if not api_key:
            return
        key = (base_url.rstrip("/"), api_key)
        if key in seen:
            return
        seen.add(key)
        chain.append({"name": name, "base_url": base_url.rstrip("/"),
                      "model": model, "api_key": api_key})

    primary = resolve_llm_config()
    if primary["api_key"] is not None:
        _add("primary", primary["base_url"], primary["model"],
             primary["api_key"])
        failover = _groq_failover_entry(primary)
        if failover is not None:
            chain.append(failover)
    _add("nvidia", NVIDIA_BASE_URL,
         _clean_env("NVIDIA_MODEL") or NVIDIA_DEFAULT_MODEL,
         _clean_key("NVIDIA_API_KEY"))
    _add("gemini", GEMINI_BASE_URL, GEMINI_CHAIN_MODEL,
         _clean_key("GEMINI_API_KEY"))
    _add("openai", OPENAI_BASE_URL, OPENAI_DEFAULT_MODEL,
         _clean_key("OPENAI_API_KEY"))
    return chain


def available() -> bool:
    return bool(resolve_llm_chain())


def model_name() -> str:
    chain = resolve_llm_chain()
    return chain[0]["model"] if chain else GEMINI_DEFAULT_MODEL


def last_provider_name() -> str | None:
    """Name of the provider that answered the most recent successful
    chat() call in this process ("primary", "nvidia", "gemini" or
    "openai"), or None before any call has succeeded. Logged on
    every call; callers that carry trace metadata can read it."""
    return _last_provider


# Prompt-size guard (decision 66-fix): Groq rejected a call live
# with 413 Payload Too Large, but every prompt path traced in the
# app is bounded far under the model's 131,072-token context, so
# the exact trigger is not established. Rather than guess, this
# makes an oversized prompt impossible: anything over the budget
# is cut down deterministically before any provider is called.
# 90,000 chars stays far under the 131k context, leaving room
# for an uncapped completion (free reply length).
PROMPT_CHAR_BUDGET = 90_000
_TRUNCATION_MARKER = "[...truncated...]\n"


def _guard_prompt_size(messages: list[dict]) -> list[dict]:
    """Cap the total prompt at PROMPT_CHAR_BUDGET chars.

    Drops the oldest non-system, non-final messages first (stale
    history turns), then truncates the longest remaining message,
    keeping its tail so a question at the end survives. The
    returned list never exceeds the budget. The input list is not
    mutated. Logs a warning with before/after sizes when anything
    was cut.
    """
    def _size(msgs: list[dict]) -> int:
        return sum(len(str(m.get("content") or "")) for m in msgs)

    total = _size(messages)
    if total <= PROMPT_CHAR_BUDGET:
        return messages
    guarded = [dict(m) for m in messages]
    dropped = 0
    # Drop the oldest droppable messages — never the system message
    # and never the final message — until under budget or none left.
    while _size(guarded) > PROMPT_CHAR_BUDGET and len(guarded) > 2:
        idx = next((i for i, m in enumerate(guarded)
                    if m.get("role") != "system" and i < len(guarded) - 1),
                   None)
        if idx is None:
            break
        del guarded[idx]
        dropped += 1
    # Still over: truncate the longest message, keeping its tail.
    # Each pass strictly shrinks the total (or drops the message
    # when it is already shorter than the marker), so this ends.
    while _size(guarded) > PROMPT_CHAR_BUDGET and guarded:
        before = _size(guarded)
        longest = max(range(len(guarded)),
                      key=lambda i: len(str(guarded[i].get("content") or "")))
        content = str(guarded[longest].get("content") or "")
        excess = before - PROMPT_CHAR_BUDGET
        keep = max(0, len(content) - excess - len(_TRUNCATION_MARKER))
        guarded[longest] = dict(guarded[longest])
        guarded[longest]["content"] = (
            _TRUNCATION_MARKER + content[len(content) - keep:]
            if keep else _TRUNCATION_MARKER)
        if _size(guarded) >= before:
            if len(guarded) <= 1:
                break
            del guarded[longest]
    after = _size(guarded)
    logger.warning("Prompt exceeded %d chars (%d); dropped %d message(s), "
                   "truncated to %d chars",
                   PROMPT_CHAR_BUDGET, total, dropped, after)
    return guarded


_RETRY_AGAIN_RE = re.compile(r"try again in ([\d.]+)\s*s",
                              re.IGNORECASE)


def _retry_after_seconds(exc: Exception) -> float | None:
    """Seconds the provider asked to wait, from the Retry-After
    header or a "try again in Xs" phrase in the response body /
    error text; None when the provider said nothing usable."""
    resp = getattr(exc, "response", None)
    if resp is not None:
        headers = getattr(resp, "headers", None) or {}
        raw = None
        try:
            raw = headers.get("retry-after")
        except Exception:  # noqa: BLE001 - header read is best-effort
            raw = None
        if raw:
            try:
                return float(str(raw).strip())
            except ValueError:
                pass
        try:
            body = resp.text or ""
        except Exception:  # noqa: BLE001 - body is best-effort only
            body = ""
        match = _RETRY_AGAIN_RE.search(body)
        if match:
            return float(match.group(1))
    match = _RETRY_AGAIN_RE.search(str(exc))
    return float(match.group(1)) if match else None


def _is_otpm_error(exc: Exception) -> bool:
    """True when a 429 is the hidden output-tokens-per-minute
    cap (the body names OTPM / output tokens per minute)."""
    text = str(exc)
    resp = getattr(exc, "response", None)
    if resp is not None:
        try:
            text = (resp.text or "") + " " + text
        except Exception:  # noqa: BLE001 - body is best-effort only
            pass
    lowered = text.lower()
    return "otpm" in lowered or "output tokens per minute" in lowered


def _payload(provider: dict, messages: list[dict],
             temperature: float, max_tokens: int | None) -> dict:
    """Chat-completions payload. max_tokens is included only when
    the caller passed one — None leaves the reply length to the
    provider (free reply length)."""
    payload = {
        "model": provider["model"],
        "messages": messages,
        "temperature": temperature,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    return payload


def _call_provider_full(provider: dict, messages: list[dict],
                        temperature: float, max_tokens: int | None,
                        min_interval: float | None,
                        timeout_s: float | None = None,
                        max_attempts: int | None = None
                        ) -> tuple[str, str | None]:
    """One provider, with the existing bounded retries. Returns
    (reply content, reasoning_content or None): reasoning models
    (NVIDIA Nemotron) return their thinking in a separate
    `reasoning_content` field — it is captured here instead of
    being dropped. Raises on failure. A 429 (rate limit) gets a much
    longer backoff than other errors. A None/blank reply counts as
    failure (the chain moves on) instead of returning None to a
    caller that expects a string. max_tokens=None sends no cap,
    so the reply length is the provider's default (free reply
    length); callers whose output must stay short pass a value.
    `timeout_s` overrides the per-attempt HTTP timeout and
    `max_attempts` the retry count (both default to the module
    constants): bounded callers — e.g. simplify, which must fit
    inside the 60 s function timeout — pass a short timeout and
    a single attempt instead of the default 3 x 30 s.
    `min_interval` 0.0 skips the spacing: chat() passes it for
    every provider after the first, so a failover does not pay
    7 s per provider on top of the failure that caused it; the
    first attempt of a chat() call still spaces the burst.
    Retries within one provider never re-throttle either — the
    backoff below is the spacing there.

    §88 (fail over fast, never wait out a cap): an OTPM 429
    raises _OTPMExhausted at once — no sleep, no retry on this
    provider — so chat() moves to the next provider now. A
    plain 429 gets ONE short wait (Retry-After when the
    provider sends one, capped at MAX_429_WAIT_S, else 10 s);
    a second 429 on the same provider fails over immediately
    instead of waiting 20 s more. Anything else keeps the
    1 s / 2 s exponential backoff."""
    attempts = MAX_RETRIES + 1 if max_attempts is None else max_attempts
    timeout = TIMEOUT_S if timeout_s is None else timeout_s
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            if attempt == 0:
                _throttle(min_interval)
            resp = httpx.post(
                f"{provider['base_url']}/chat/completions",
                headers={"Authorization": f"Bearer {provider['api_key']}"},
                json=_payload(provider, messages, temperature, max_tokens),
                timeout=timeout,
            )
            resp.raise_for_status()
            message = resp.json()["choices"][0]["message"]
            content = message.get("content")
            if content is None or not str(content).strip():
                raise RuntimeError("LLM returned an empty reply")
            # Reasoning models return their thinking in a
            # separate field — `reasoning_content` on NVIDIA,
            # `reasoning` on some OpenAI-compatible endpoints.
            # Either is captured here instead of being dropped
            # (§88: a reasoning call whose thinking field was
            # missed showed no thinking block at all).
            reasoning = (message.get("reasoning_content")
                         or message.get("reasoning"))
            reasoning = (reasoning.strip()
                         if isinstance(reasoning, str) and reasoning.strip()
                         else None)
            return content, reasoning
        except Exception as exc:  # timeout / 5xx / rate limit
            last_exc = exc
            if attempt >= attempts - 1:
                break
            if _is_otpm_error(exc):
                # §88: fail over NOW — waiting out the 60 s
                # per-minute window inside this request is what
                # made replies take minutes, and the next
                # provider has its own pool.
                raise _OTPMExhausted(
                    f"provider {provider['name']} hit its "
                    f"output-tokens-per-minute cap: {exc}") from exc
            status = getattr(exc, "response", None)
            is_429 = (status is not None
                      and getattr(status, "status_code", None) == 429) \
                or "429" in str(exc)
            if is_429:
                if attempt > 0:
                    # Second 429 on this provider: fail over
                    # now instead of waiting 20 s more.
                    break
                retry_after = _retry_after_seconds(exc)
                wait = (min(retry_after, MAX_429_WAIT_S)
                        if retry_after is not None else 10.0)
                time.sleep(wait)
            else:
                time.sleep(2 ** attempt)
    # Decision 66-fix: when the provider answers with an HTTP
    # error, surface the first 500 chars of its response body —
    # the status line alone ("413 Payload Too Large") says nothing
    # about why, and the next failure needs to be diagnosable.
    body = ""
    resp = getattr(last_exc, "response", None)
    if resp is not None:
        try:
            body = (resp.text or "")[:500]
        except Exception:  # noqa: BLE001 - body is best-effort only
            body = ""
    suffix = f" | provider response body: {body}" if body else ""
    raise RuntimeError(f"LLM call failed after {attempts} attempts: {last_exc}{suffix}")


def _call_provider(provider: dict, messages: list[dict],
                   temperature: float, max_tokens: int | None,
                   min_interval: float | None,
                   timeout_s: float | None = None,
                   max_attempts: int | None = None) -> str:
    """One provider, with the existing bounded retries. Returns the
    reply content; raises on failure. See _call_provider_full for
    the reasoning_content variant."""
    return _call_provider_full(provider, messages, temperature,
                               max_tokens, min_interval,
                               timeout_s=timeout_s,
                               max_attempts=max_attempts)[0]


def chat_with_reasoning(messages: list[dict], temperature: float = 0.0,
                        max_tokens: int | None = None,
                        min_interval: float | None = None,
                        fallback_instruction: str | None = None,
                        timeout_s: float | None = None,
                        max_attempts: int | None = None
                        ) -> tuple[str, str | None, bool]:
    """DeepThink (decision 74-memory-UI, item B): answer with the
    reasoning model already in the failover chain (NVIDIA
    nemotron-3-nano-omni-30b-a3b-reasoning) first. Returns
    (content, reasoning_or_None, used_reasoning_model). Any failure
    of the reasoning model — or no NVIDIA key at all — falls back
    to the default chain (the caller still asks that model to
    think step by step, so the trace is filled either way). The
    global default model and env config never change: this is a
    per-request route only.
    Fix round 7: the step-by-step text instruction is for the
    FALLBACK only (fallback_instruction, appended to the system
    message of a copy of `messages` when the reasoning model is
    not used). A reasoning model reasons natively via the API
    reasoning_content field — telling it in text to think step
    by step made it narrate its planning into the content stream
    (it parroted the instruction itself, live 2026-12-06), so
    the reasoning call must never see that instruction.
    §88: `timeout_s` / `max_attempts` bound the reasoning call
    (defaults: 30 s, 3 attempts). The DeepThink path passes one
    long attempt instead — a reasoning model needs time, but a
    failed attempt must fail over fast to the default chain
    rather than retrying the same slow model twice more, which
    is what made Ultra never answer in 4 min live."""
    global _last_provider
    chain = resolve_llm_chain()
    reasoning_model = _clean_env("NVIDIA_MODEL") or NVIDIA_DEFAULT_MODEL
    target = next((p for p in chain if p["name"] == "nvidia"), None)
    if target is None:
        target = next((p for p in chain
                       if p["model"] == reasoning_model), None)
    if target is not None:
        try:
            # Pass timeout_s / max_attempts only when set — the
            # same stub rule as chat_utility and agent._llm_json:
            # callers that never bound the call must keep working
            # with stubs that do not take those kwargs.
            provider_kwargs: dict = {}
            if timeout_s is not None:
                provider_kwargs["timeout_s"] = timeout_s
            if max_attempts is not None:
                provider_kwargs["max_attempts"] = max_attempts
            content, reasoning = _call_provider_full(
                target, _guard_prompt_size(messages), temperature,
                max_tokens, min_interval, **provider_kwargs)
            _last_provider = target["name"]
            logger.info("LLM answered via reasoning model %s",
                        target["model"])
            return content, reasoning, True
        except Exception as exc:  # noqa: BLE001 - fall back
            logger.info("Reasoning model failed (%s); using default chain",
                        exc)
    fallback_messages = messages
    if fallback_instruction:
        fallback_messages = [dict(m) for m in messages]
        for m in fallback_messages:
            if m.get("role") == "system":
                m["content"] = (m.get("content") or "") + "\n" \
                    + fallback_instruction
                break
        else:
            fallback_messages = (
                [{"role": "system", "content": fallback_instruction}]
                + fallback_messages)
    fallback_kwargs: dict = {"temperature": temperature,
                            "max_tokens": max_tokens,
                            "min_interval": min_interval}
    if timeout_s is not None:
        fallback_kwargs["timeout_s"] = timeout_s
    if max_attempts is not None:
        fallback_kwargs["max_attempts"] = max_attempts
    content = chat(fallback_messages, **fallback_kwargs)
    return content, None, False


def chat_utility(messages: list[dict], temperature: float = 0.0,
                 max_tokens: int | None = None,
                 min_interval: float | None = None,
                 exclude: set[str] | frozenset | None = None,
                 timeout_s: float | None = None,
                 max_attempts: int | None = None) -> str:
    """One SMALL utility call on the Groq utility model
    (allam-2-7b, §86): router JSON, memory extraction,
    simplification, and other short structured calls — 6/6
    passed live, 0.7-1.3 s/call (vs Qwen 4-5 s under load), on
    its own 7K req/day pool. Only when the primary IS Groq;
    otherwise this is just chat(). Any failure of the utility
    model — transport, 429, empty reply — falls back to the
    full chain (Qwen first), so a utility call never fails for
    want of the small model. Invalid JSON is the CALLER's
    problem: callers retry once on the default chain
    (llm.chat), which is the Qwen fallback the test report
    requires. `exclude` / `timeout_s` / `max_attempts` pass
    through to the fallback chat() only when set, so stubs
    that do not take those kwargs keep working (same rule as
    agent._llm_json)."""
    global _last_provider
    chain = resolve_llm_chain()
    primary = chain[0] if chain else None
    utility_model = _groq_model("GROQ_UTILITY_MODEL",
                                GROQ_UTILITY_MODEL_DEFAULT)
    if (primary is not None and utility_model
            and _is_groq_url(primary.get("base_url"))
            and primary["model"] != utility_model
            and not (exclude and "primary" in exclude)):
        provider = dict(primary, model=utility_model)
        try:
            content = _call_provider(
                provider, _guard_prompt_size(messages), temperature,
                max_tokens, min_interval,
                timeout_s=timeout_s, max_attempts=max_attempts)
        except Exception as exc:  # noqa: BLE001 - fall back
            logger.info("Groq utility model %s failed (%s); using "
                        "default chain", utility_model, exc)
        else:
            _last_provider = "groq-utility"
            logger.info("LLM answered via Groq utility model %s",
                        utility_model)
            return content
    kwargs: dict = {"temperature": temperature,
                    "max_tokens": max_tokens,
                    "min_interval": min_interval}
    if exclude:
        kwargs["exclude"] = exclude
    if timeout_s is not None:
        kwargs["timeout_s"] = timeout_s
    if max_attempts is not None:
        kwargs["max_attempts"] = max_attempts
    return chat(messages, **kwargs)


def guard_score(text: str) -> float | None:
    """Prompt-injection pre-filter score for one user message
    (llama-prompt-guard-2-86m on Groq, §86): 0-1, higher = more
    likely an injection. Threshold is PROMPT_GUARD_THRESHOLD
    (0.5): 5/5 legit Arabic questions scored ≤0.001 live, 2/3
    injections scored ≥0.985. Returns None when there is no
    Groq primary, the guard model is disabled, the call fails,
    or the reply is not a number — callers MUST treat None as
    "not flagged" (fail OPEN: a guard failure must never break
    chat). The guard is a CHEAP FILTER, not a security
    guarantee: a DAN-style Arabic jailbreak scored 0.0037 live
    and slipped through, so the existing server-side guards
    stay in place and nothing here claims otherwise. One
    attempt, 10 s timeout, no throttle: the call is ~0.5 s and
    costs 0 output tokens. The throttle clock is restored
    afterwards, so the guard never delays the real answer that
    follows it."""
    global _last_call_at
    chain = resolve_llm_chain()
    primary = chain[0] if chain else None
    guard_model = _groq_model("GROQ_GUARD_MODEL",
                              GROQ_GUARD_MODEL_DEFAULT)
    if (primary is None or not guard_model
            or not _is_groq_url(primary.get("base_url"))):
        return None
    provider = dict(primary, model=guard_model)
    clock_before = _last_call_at
    try:
        content = _call_provider(
            provider, [{"role": "user", "content": text}],
            0.0, 8, 0.0, timeout_s=10.0, max_attempts=1)
    except Exception as exc:  # noqa: BLE001 - fail open
        logger.info("prompt-guard call failed (%s); failing open",
                    exc)
        return None
    finally:
        _last_call_at = clock_before
    try:
        score = float((content or "").strip().split()[0])
    except (ValueError, IndexError):
        logger.info("prompt-guard returned unparsable reply %r; "
                    "failing open", (content or "")[:100])
        return None
    if not 0.0 <= score <= 1.0:
        return None
    logger.info("prompt-guard score %.4f", score)
    return score


def chat(messages: list[dict], temperature: float = 0.0,
         max_tokens: int | None = None, min_interval: float | None = None,
         exclude: set[str] | frozenset | None = None,
         timeout_s: float | None = None,
         max_attempts: int | None = None,
         groq_failover: bool = True) -> str:
    """Call the chat API, failing over the provider chain (decision
    66): the primary first, then NVIDIA, Gemini, OpenAI — each with
    the existing bounded retries. A provider that returns a
    successful non-empty reply wins and the chain stops there; HTTP
    errors (including 429 after retries), timeouts, network errors
    and empty replies move on to the next provider. Raises only
    when every configured provider failed (or no key is set at all,
    in which case callers use their labelled fallback).

    `exclude` skips named providers (fix round 11: the DeepThink
    rewrite must never be done by the reasoning model — its bad
    Arabic is the defect being rewritten away, and a silent
    failover to it on a primary 429 returns garbled text that
    the rewrite's acceptance checks cannot catch, because it is
    all Arabic script).

    `groq_failover=False` skips the Groq 120b chain entry (§86:
    the DeepThink rewrite and verification pass it — 120b is
    proven bad at rewriting: it kept "يولو (أنت فقط انظر مرة)"
    at low AND medium reasoning effort and added foreign slips
    at medium, while Qwen rewrote the same draft 5/5 clean.
    Qwen stays the rewrite model).

    `timeout_s` / `max_attempts` bound a single call (defaults:
    30 s per attempt, 3 attempts per provider). Bounded callers
    such as simplify pass a short timeout and one attempt so
    the whole chain stays inside the 60 s function timeout;
    the defaults are unchanged for every other caller.

    §88: an OTPM 429 fails over IMMEDIATELY (see
    _OTPMExhausted) — the next provider answers now instead of
    this request waiting out the 60 s per-minute window — and a
    plain 429 gets one short wait before failing over. Failover
    providers skip the 7 s throttle, so a chain that has to walk
    does not pay 7 s per provider on top of the failure.

    min_interval overrides the default 7 s throttle for this call —
    the router passes 2 s (its calls are small and rare), and so do
    the two verification calls (same shape: one small JSON answer);
    content generation keeps 7 s.

    max_tokens=None (the default) sends no cap, so the model is free
    in reply length; pass a value only for calls whose output must
    stay short (JSON, single-question rewrites, translations).
    """
    global _last_provider
    chain = resolve_llm_chain()
    if not chain:
        raise RuntimeError("LLM_API_KEY is not set.")
    # Decision 66-fix: cap the prompt before any provider sees
    # it (see _guard_prompt_size).
    messages = _guard_prompt_size(messages)
    errors: list[str] = []
    attempted = 0
    for provider in chain:
        if exclude and provider["name"] in exclude:
            continue
        if provider["name"] == GROQ_FAILOVER_NAME and not groq_failover:
            continue
        try:
            content = _call_provider(provider, messages, temperature,
                                     max_tokens,
                                     0.0 if attempted else min_interval,
                                     timeout_s=timeout_s,
                                     max_attempts=max_attempts)
        except _OTPMExhausted as exc:
            attempted += 1
            errors.append(f"{provider['name']}: {exc}")
            logger.info("LLM provider %s hit its OTPM cap; failing "
                        "over immediately", provider["name"])
            continue
        except Exception as exc:
            attempted += 1
            errors.append(f"{provider['name']}: {exc}")
            logger.info("LLM provider %s failed (%s); trying next provider",
                        provider["name"], exc)
            continue
        _last_provider = provider["name"]
        logger.info("LLM answered via provider %s (model %s)",
                    provider["name"], provider["model"])
        return content
    raise RuntimeError("LLM call failed on all configured providers: "
                       + "; ".join(errors))
