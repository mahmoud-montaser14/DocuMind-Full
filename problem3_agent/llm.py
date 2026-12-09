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
  prompt-injection pre-filter, threshold 0.97 (§100: raised
  from 0.5 — the benign live question "اي ال forward Deploying
  engineering" scored 0.948 locally, while measured injections
  scored ≥0.9994 and every other benign variant ≤0.001).
  5/5 legit Arabic questions scored ≤0.001; 2/3 injections
  caught — but a DAN-style Arabic jailbreak scored 0.0037, so
  it is a filter, NOT a security guarantee.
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

§98 (N-27): the shared core (provider failover, OTPM
handling, retries, prompt-size guard, throttle) lives in
shared_llm.py at the repo root; this module keeps only its
own config resolution, its per-copy constants, and the
p3-only extras (chat_with_reasoning, guard_score). Same
providers, same order, same fallbacks — the engine is
shared, the behaviour is not changed.
"""
from __future__ import annotations

import logging
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

import httpx

# Shared core (§98, N-27). The repo root is on sys.path in
# every real flow (run.py inserts it); bootstrap it here too
# so the module also resolves from inside this folder.
try:
    import shared_llm
except ImportError:  # pragma: no cover - bootstrap only
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import shared_llm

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
# Shared provider constants (single source of truth: shared_llm).
NVIDIA_BASE_URL = shared_llm.NVIDIA_BASE_URL
NVIDIA_DEFAULT_MODEL = shared_llm.NVIDIA_DEFAULT_MODEL
GEMINI_CHAIN_MODEL = shared_llm.GEMINI_CHAIN_MODEL

# Groq multi-model split (§86 — see the module docstring for the
# measured verdicts). Env knobs override the model ids; an empty
# value disables that entry.
GROQ_UTILITY_MODEL_DEFAULT = shared_llm.GROQ_UTILITY_MODEL_DEFAULT
GROQ_FAILOVER_MODEL_DEFAULT = shared_llm.GROQ_FAILOVER_MODEL_DEFAULT
GROQ_GUARD_MODEL_DEFAULT = shared_llm.GROQ_GUARD_MODEL_DEFAULT
GROQ_FAILOVER_NAME = shared_llm.GROQ_FAILOVER_NAME
PROMPT_GUARD_THRESHOLD = 0.97
# Hidden Qwen output-tokens-per-minute cap (measured 2026-12-06):
# an OTPM 429 waits at least this long, at most OTPM_MAX_WAIT_S.
# §88: these are kept only as documentation of the measured cap —
# _call_provider_full no longer waits them out (see
# _OTPMExhausted): waiting 60 s inside a request that must fit
# the function timeout is what turned an OTPM 429 into a 3-5 min
# reply.
OTPM_MIN_WAIT_S = shared_llm.OTPM_MIN_WAIT_S
OTPM_MAX_WAIT_S = shared_llm.OTPM_MAX_WAIT_S
# A plain (non-OTPM) 429 gets at most this one short wait before
# the provider is abandoned for the next one (§88). A provider
# Retry-After longer than this is NOT honoured — the next
# provider answers now, and the capped provider is retried on
# the next message, not this one.
MAX_429_WAIT_S = shared_llm.MAX_429_WAIT_S

# Shared constants (single source of truth: shared_llm).
TIMEOUT_S = shared_llm.TIMEOUT_S
MAX_RETRIES = shared_llm.MAX_RETRIES
_MIN_INTERVAL_S = shared_llm.MIN_INTERVAL_S
PROMPT_CHAR_BUDGET = shared_llm.PROMPT_CHAR_BUDGET


class _OTPMExhausted(shared_llm.OTPMExhausted):
    """An OTPM 429 from one provider: the per-minute output-token
    cap is hit, and the right move is immediate failover to the
    next provider — never a 60-65 s wait inside this request
    (§88). chat() catches it per provider and moves on."""


logger = logging.getLogger(__name__)
# Name of the provider that answered the most recent successful
# chat() call ("primary", "nvidia", "gemini" or "openai"), or None
# before any call has succeeded.
_last_provider: str | None = None
# Stage B: the cause of the most recent failed reasoning-model
# attempt ("503 ..." / "timed out ..." / ...), or None when the
# last attempt succeeded or none ran. The agent reads it into
# the turn trace, so a DeepThink failure leaves attributable
# evidence instead of only the user-facing note. Same
# module-global pattern as _last_provider (one process-wide
# last value, overwritten by the next reasoning attempt).
last_reasoning_failure: str | None = None
_last_call_at = 0.0


def _throttle(min_interval: float | None = None) -> None:
    """Space LLM calls by `min_interval` (default 7 s). The clock
    is this module's own global (tests set llm._last_call_at
    directly and patch llm._throttle; guard_score saves and
    restores it)."""
    global _last_call_at
    _last_call_at = shared_llm.throttle(_last_call_at, min_interval)


def _clean_env(name: str) -> str:
    """One env var, stripped; empty when unset or blank."""
    return shared_llm.clean_env(name)


def _clean_key(name: str) -> str:
    """One API-key env var: stripped, and empty when unset, blank,
    or a placeholder from .env.example."""
    return shared_llm.clean_key(name, _PLACEHOLDER_KEYS)


def _is_groq_url(base_url: str | None) -> bool:
    """True when the endpoint is Groq (its base_url contains
    groq.com). The test fake https://groq.example.com/v1 does
    NOT contain groq.com, so tests keep the old chain."""
    return shared_llm.is_groq_url(base_url)


def _groq_model(env_name: str, default: str) -> str:
    """One Groq model id, env-overridable. Unset means the
    default; set-but-empty DISABLES that entry (an empty
    GROQ_FAILOVER_MODEL removes the failover, it does not
    silently fall back to the default)."""
    return shared_llm.groq_model(env_name, default)


def _groq_failover_entry(primary: dict) -> dict | None:
    """The Groq-side failover entry (openai/gpt-oss-120b) for a
    Groq primary: same endpoint and key, second model — +1K
    req/day, tried after Qwen and before NVIDIA/Gemini. None
    when the primary is not Groq, the model id is disabled
    (empty GROQ_FAILOVER_MODEL), or the primary already IS the
    failover model. Added directly to the chain, not via _add:
    _add dedupes on (base_url, api_key), which the failover
    shares with the primary."""
    return shared_llm.groq_failover_entry(primary)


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
    return shared_llm.build_chain(
        resolve_llm_config(), include_groq_failover=True,
        placeholders=_PLACEHOLDER_KEYS)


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


def _guard_prompt_size(messages: list[dict]) -> list[dict]:
    """Cap the total prompt at PROMPT_CHAR_BUDGET chars (see
    shared_llm.guard_prompt_size)."""
    return shared_llm.guard_prompt_size(messages, logger)


def _retry_after_seconds(exc: Exception) -> float | None:
    """Seconds the provider asked to wait, from the Retry-After
    header or a "try again in Xs" phrase in the response body /
    error text; None when the provider said nothing usable."""
    return shared_llm.retry_after_seconds(exc)


def _is_otpm_error(exc: Exception) -> bool:
    """True when a 429 is the hidden output-tokens-per-minute
    cap (the body names OTPM / output tokens per minute)."""
    return shared_llm.is_otpm_error(exc)


def _payload(provider: dict, messages: list[dict],
             temperature: float, max_tokens: int | None) -> dict:
    """Chat-completions payload. max_tokens is included only when
    the caller passed one — None leaves the reply length to the
    provider (free reply length)."""
    return shared_llm.payload(provider, messages, temperature,
                              max_tokens)


def _call_provider_full(provider: dict, messages: list[dict],
                        temperature: float, max_tokens: int | None,
                        min_interval: float | None,
                        timeout_s: float | None = None,
                        max_attempts: int | None = None,
                        per_model_throttle: bool = False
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
    return shared_llm.call_provider(
        provider, messages, temperature, max_tokens,
        timeout_s=timeout_s, max_attempts=max_attempts,
        throttle_fn=_throttle, min_interval=min_interval,
        throttle_mode="first", otp_mode="failover",
        capture_reasoning=True, logger=logger,
        per_model_throttle=per_model_throttle)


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
                        max_attempts: int | None = None,
                        exclude: set[str] | frozenset | None = None,
                        deadline: float | None = None,
                        on_token: Callable[[str], None] | None = None,
                        per_model_throttle: bool = False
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
    is what made Ultra never answer in 4 min live.
    §100 (N-13): `exclude` skips named providers in BOTH the
    reasoning attempt and the internal fallback walk, so Groq
    stickiness applies here too (a stuck Groq primary is never
    retried by the fallback). `deadline` is an absolute
    time.monotonic() timestamp for the fallback walk; without
    one, the fallback walk as a whole gets at most `timeout_s`
    (the reasoning timeout) — chat() divides it by the chain
    length (see shared_llm.chain_walk_timeout) instead of
    reusing `timeout_s` per provider, so a hung fallback chain
    cannot run past the caller's overall budget."""
    global _last_provider, last_reasoning_failure
    chain = resolve_llm_chain()
    reasoning_model = _clean_env("NVIDIA_MODEL") or NVIDIA_DEFAULT_MODEL
    target = next((p for p in chain if p["name"] == "nvidia"), None)
    if target is None:
        target = next((p for p in chain
                       if p["model"] == reasoning_model), None)
    if target is not None and exclude and target["name"] in exclude:
        # An excluded provider is never tried — not even as the
        # reasoning model.
        target = None
    # Stage B: the just-failed reasoning provider is excluded
    # from the fallback walk below — the old walk re-tried it
    # (proven: NVIDIA called twice for one failed turn). Set
    # here when the attempt fails; the caller's own `exclude`
    # still applies on top.
    fallback_exclude: set[str] = set(exclude or set())
    if target is not None:
        # One attempt, plus ONE bounded retry for transient
        # failures only (429 / 5xx / timeout — see
        # shared_llm.is_transient_llm_error). A deterministic
        # failure (400 / auth / empty reply) and an OTPM 429
        # (the 60 s window cannot clear inside this request)
        # fall back at once, never retry. On the streaming
        # path a retry is allowed only while nothing was
        # emitted yet — a retry after emitted deltas would
        # re-emit the prefix the user already saw (the same
        # rule as run_chain's stream path). The retry's
        # timeout is bounded by the deadline when one is set,
        # so it can never eat the fallback walk's slice.
        emitted: list[bool] = [False]

        def _attempt(attempt_timeout_s: float | None,
                     is_retry: bool) -> tuple[str, str | None]:
            # Pass timeout_s / max_attempts only when set — the
            # same stub rule as chat_utility and agent._llm_json:
            # callers that never bound the call must keep working
            # with stubs that do not take those kwargs.
            provider_kwargs: dict = {}
            if attempt_timeout_s is not None:
                provider_kwargs["timeout_s"] = attempt_timeout_s
            if max_attempts is not None:
                provider_kwargs["max_attempts"] = max_attempts
            if per_model_throttle:
                provider_kwargs["per_model_throttle"] = True
            if on_token is not None:
                # §106 (F-106-2): stream the reasoning-model call
                # too — a DeepThink turn whose reasoning model
                # succeeds used to arrive as one burst + done.
                # Single attempt (the DeepThink contract already
                # passes max_attempts=1); the throttle wait is the
                # per-model one, like run_chain's stream path.
                # A retry never re-pays the throttle wait: the
                # first attempt already waited, and the failure
                # already cost time.
                if per_model_throttle and not is_retry:
                    shared_llm.throttle_per_model(
                        target["name"], target["model"], min_interval)

                def _emit(text: str) -> None:
                    emitted[0] = True
                    on_token(text)

                return shared_llm.stream_provider(
                    target, _guard_prompt_size(messages),
                    temperature, max_tokens,
                    timeout_s=attempt_timeout_s, on_token=_emit,
                    capture_reasoning=True)
            # A retry never re-pays the throttle wait either
            # (min_interval 0.0 — the §96 intra-request rule).
            return _call_provider_full(
                target, _guard_prompt_size(messages), temperature,
                max_tokens, 0.0 if is_retry else min_interval,
                **provider_kwargs)

        def _retry_timeout_s() -> float | None:
            if deadline is None:
                return timeout_s
            remaining = deadline - time.monotonic()
            if remaining <= shared_llm.CHAIN_WALK_MIN_TIMEOUT_S:
                return None
            cap = (timeout_s if timeout_s is not None else remaining)
            return min(cap, max(
                shared_llm.CHAIN_WALK_MIN_TIMEOUT_S, remaining))

        last_reasoning_failure = None
        attempt_exc: Exception | None = None
        for _attempt_no in (0, 1):
            emitted[0] = False
            try:
                _timeout = (timeout_s if _attempt_no == 0
                            else _retry_timeout_s())
                if _attempt_no == 1 and _timeout is None:
                    break
                content, reasoning = _attempt(_timeout,
                                              _attempt_no == 1)
                _last_provider = target["name"]
                logger.info("LLM answered via reasoning model %s",
                            target["model"])
                return content, reasoning, True
            except Exception as exc:  # noqa: BLE001 - retry / fall back
                attempt_exc = exc
                if (_attempt_no == 0
                        and not emitted[0]
                        and shared_llm.is_transient_llm_error(exc)):
                    logger.info(
                        "Reasoning model failed transiently (%s); "
                        "one bounded retry", exc)
                    continue
                break
        last_reasoning_failure = str(attempt_exc)
        fallback_exclude.add(target["name"])
        logger.info("Reasoning model failed (%s); using default chain",
                    attempt_exc)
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
    if fallback_exclude:
        # Stage B: the caller's exclusion plus the just-failed
        # reasoning provider (when the attempt ran and failed)
        # — the fallback walk never re-tries it.
        fallback_kwargs["exclude"] = fallback_exclude
    if deadline is not None:
        fallback_kwargs["deadline"] = deadline
    elif timeout_s is not None:
        # No explicit deadline: the fallback walk as a whole
        # gets at most the reasoning timeout. chat() divides it
        # by the chain length, so the walk fits inside it
        # instead of multiplying timeout_s per provider.
        fallback_kwargs["deadline"] = time.monotonic() + timeout_s
    if on_token is not None:
        # §106 (F-106-2): the reasoning-model attempt above now
        # streams too; the fallback chain streams as before.
        fallback_kwargs["on_token"] = on_token
    if per_model_throttle:
        fallback_kwargs["per_model_throttle"] = True
    content = chat(fallback_messages, **fallback_kwargs)
    return content, None, False


def chat_utility(messages: list[dict], temperature: float = 0.0,
                 max_tokens: int | None = None,
                 min_interval: float | None = None,
                 exclude: set[str] | frozenset | None = None,
                 timeout_s: float | None = None,
                 max_attempts: int | None = None,
                 per_model_throttle: bool = False) -> str:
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
    content = shared_llm.try_utility_model(
        chain, messages, call_fn=_call_provider,
        guard_fn=_guard_prompt_size, temperature=temperature,
        max_tokens=max_tokens, timeout_s=timeout_s,
        max_attempts=max_attempts, min_interval=min_interval,
        exclude=exclude, logger=logger)
    if content is not None:
        _last_provider = "groq-utility"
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
    if per_model_throttle:
        kwargs["per_model_throttle"] = True
    return chat(messages, **kwargs)


def guard_score(text: str) -> float | None:
    """Prompt-injection pre-filter score for one user message
    (llama-prompt-guard-2-86m on Groq, §86): 0-1, higher = more
    likely an injection. Threshold is PROMPT_GUARD_THRESHOLD
    (0.97, §100 — raised from 0.5: the benign live question
    "اي ال forward Deploying engineering" scored 0.948 on the
    local mirror classifier, while measured injections scored
    ≥0.9994 and the weakest documented live injection 0.985 —
    so 0.97 is the midpoint of the thin (0.948, 0.985) window,
    not a wide margin). 5/5 legit Arabic questions scored
    ≤0.001 live, 2/3 injections scored ≥0.985. Returns None when there is no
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
         groq_failover: bool = True,
         deadline: float | None = None,
         on_token: Callable[[str], None] | None = None,
         per_model_throttle: bool = False) -> str:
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

    `deadline` (§100, N-13) is an absolute time.monotonic()
    timestamp for the whole walk — see shared_llm.run_chain:
    the time left is divided by the providers still to try
    (floor 2 s per attempt), so a hung chain fits inside the
    caller's budget instead of multiplying `timeout_s` per
    provider. None (the default) keeps the old behaviour.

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

    `on_token` (§perf, streaming): when set, the final reply is
    streamed token-by-token to the callback (see
    shared_llm.run_chain); None (the default) keeps the old
    non-streaming behaviour. `per_model_throttle` (§perf): when
    True, the throttle wait is keyed per (provider, model)
    instead of the process-global last call.
    """
    global _last_provider
    chain = resolve_llm_chain()
    content, name = shared_llm.run_chain(
        chain, messages, call_fn=_call_provider,
        guard_fn=_guard_prompt_size, temperature=temperature,
        max_tokens=max_tokens, timeout_s=timeout_s,
        deadline=deadline, on_token=on_token,
        per_model_throttle=per_model_throttle,
        max_attempts=max_attempts, min_interval=min_interval,
        min_interval_for=lambda i, attempted: (
            min_interval if attempted == 0 else 0.0),
        exclude=exclude, groq_failover=groq_failover,
        no_key_message="LLM_API_KEY is not set.",
        logger=logger)
    _last_provider = name
    return content
