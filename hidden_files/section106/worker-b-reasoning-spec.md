# §106 worker B — tutor DeepThink reasoning: diagnosis + fix specs

Status: diagnosis done, repro verified on the real code with a faked
LLM layer (zero live calls). **No tree file edited** — this file and
`problem3_agent/tests/test_fix106_reasoning.py` are the only writes.

## 0. Root cause in one line

The tutor's reasoning call is the ONLY DeepThink path that caps the
reasoning model at **1024 output tokens** (`problem3_agent/agent.py:1583`)
— and reasoning tokens share that budget, so for any question that
makes the model reason at length the JSON answer is truncated before
it is written; the truncated attempt is discarded, the plain chain
answers instead, and the turn reports `reasoning_failed` with no
thinking block. A second, independent defect makes it worse: attempt
1's internal fallback walk may consume the whole remaining turn
budget, so the plain-chain retry (attempt 2) never runs at all. Both
mechanisms produce exactly the observed symptom, and a third defect
(the swallowed exception) makes them indistinguishable live.

## 1. The live symptom

Tutor mode, DeepThink high effort: the reply carried
"ملاحظة: التفكير العميق لم يعمل هذه المرة — نموذج الاستدلال لم يرد"
and NO thinking block, twice in a row, two different questions in the
same chat (§102 live-verify on ?v=105). Free-chat DeepThink worked in
the same session; writing + DeepThink high worked in §101
live-verify. So the failure is specific to the tutor reasoning path,
not to the reasoning model, the key, or the account.

## 2. The two reasoning paths (what differs in tutor mode)

| | Free + writing (`_node_free` / `_generate`) | Tutor (`_node_explain` / `_llm_explain`) |
|---|---|---|
| Entry | `agent.py:6555` `_node_free`; writing is a prompt mode on the same node (`agent.py:6555-6571` docstring) | `agent.py:8423` `_node_explain` → `_llm_explain(reasoning=True)` (`agent.py:1783`) |
| Reasoning call | `llm.chat_with_reasoning(msgs, ...)` (`agent.py:7451-7458`) — **no `max_tokens` argument** → `None` → uncapped (`problem3_agent/llm.py:388-389`, default `max_tokens=None`) | `_llm_json_reasoning` (`agent.py:1518`) — `kwargs` includes **`"max_tokens": 1024`** (`agent.py:1583`), passed to BOTH attempt 1 (`chat_with_reasoning`, `agent.py:1590-1594`) and attempt 2 (plain `llm.chat`, `agent.py:1605`) |
| Deadline | FRESH 50 s window from node entry: `turn_deadline = time.monotonic() + _FREE_TURN_BUDGET_S` (`agent.py:6604`, `_FREE_TURN_BUDGET_S = 50.0` at `agent.py:1331`); the reasoning call is the first LLM call in the node for a no-search turn | SHARED 55 s window from `handle_message` entry: `turn_deadline = time.monotonic() + 55.0` (`agent.py:9494`), already spent by guard + Supabase restore + forced search before `_node_explain` runs |
| Pre-spend before the reasoning call | ~0 for the live "Paris" check (no search; router is an LLM call only for the free router, and the guard is reused) | Guard (~0.5-1 s) + Supabase restore (~0.5-2 s) + forced web search when بحث is on: `_cached_fallback_search(clean)` with NO budget (`agent.py:8459`) → up to `_FALLBACK_BUDGET_S = 20.0` s (`problem3_agent/search.py:555`). The Gemini ∥ fallback race (`_race_search`, `agent.py:6442`) is a `_node_free`-only path — the tutor takes the fallback chain alone, up to 20 s. |
| Reasoning timeout | 45 s, shrunk to what the turn has left (`agent.py:7454-7457`) | 45 s, shrunk to what the turn has left (`agent.py:1551-1560`, `_DEEPTHINK_REASONING_TIMEOUT_S = 45.0` at `agent.py:4736`) |
| On reasoning failure | Last-resort plain `llm.chat` with its own chain-walk timeout (`agent.py:7485-7487`); the answer is a default-model answer with the note | `_llm_json_reasoning` attempt 2, then the template (`agent.py:8598-8612`) |

The reasoning MODEL is the same in both paths — NVIDIA
`nemotron-3-nano-omni-30b-a3b-reasoning` (`problem3_agent/llm.py:434`,
`shared_llm.py` `NVIDIA_DEFAULT_MODEL`). "Wrong model in tutor" is
ruled out by inspection. The prompt is not too large either: the
tutor JSON prompt is a short explain prompt, far under the 90,000-char
guard (`shared_llm.guard_prompt_size`), and smaller than free chat's
history-carrying prompt.

## 3. Mechanism 1 (primary): the 1024-token cap truncates the reasoning model's JSON

### Evidence in code

- `agent.py:1583`: `_llm_json_reasoning` builds ONE kwargs dict with
  `"max_tokens": 1024` and passes it to the reasoning attempt.
- `problem3_agent/llm.py:388-520` (`chat_with_reasoning`): the
  reasoning attempt is a single `_call_provider_full` call to the
  NVIDIA entry with that cap; a non-empty reply is returned as
  success — **nothing checks `finish_reason`**, so a length-truncated
  reply looks successful to the transport layer (`shared_llm.py`
  `call_provider` raises only on HTTP error / empty reply).
- `agent.py:1595-1600`: the returned text is split for `<think>` tags
  and `_parse`d as JSON. Truncated JSON raises `json.JSONDecodeError`
  → caught by the generic `except Exception` (`agent.py:1613-1617`)
  → attempt 2 (plain chain, 1024 tokens, no reasoning to pay for)
  answers the JSON fine → `_llm_explain` (`agent.py:1808-1813`)
  computes `deepthink_status = "reasoning_failed"` (because
  `deepthink_used` is False) with `thinking = None`.
- `agent.py:8757-8780` (`_node_explain`): the `reasoning_failed` note
  is appended and `"thinking"` is forced to `None` unless the status
  is `"ok"` — the exact live symptom.

### Vendor evidence (why 1024 is too small for a reasoning model)

NVIDIA's own NIM docs for Nemotron (reasoning on by default):
"Reasoning is on by default, and **reasoning tokens count toward
`max_tokens`**… a small `max_tokens` can end inside the reasoning and
leave `content` empty… set `max_tokens` high enough for both" and
"the model can spend more than 2,048 tokens reasoning about a video
before it writes the answer; the response then ends with
`finish_reason: "length"` and empty `content`. Set `max_tokens` to
8192 or higher" / "set `max_tokens` to 4096 or higher".
(Vercel AI Gateway model card: "Reasoning tokens count toward this
limit.") A tutor explain JSON is ~350-600 content tokens (definition
+ key points + example + common mistake + check question); reasoning
for a comparison / why question is hundreds to 2,000+ tokens. A 1024
cap is spent on reasoning alone for exactly the questions that need
DeepThink — which is why the failure is intermittent (short-reasoning
questions fit; long-reasoning ones truncate) and why it struck twice
in a row on two different questions in one chat.

### Repro (real code, faked LLM layer — `/tmp/repro106.py`, §A and §E)

Reasoning stub returns cut-off JSON + real reasoning text; plain stub
returns valid JSON. Result: reasoning call received `max_tokens=1024`;
`deepthink_status == "reasoning_failed"`; `thinking is None`;
definition present (good answer). End-to-end via `/agent/chat`
(tutor + DeepThink high, topic التمثيل الضوئي): status 200,
`deepthink_status: reasoning_failed`, `thinking: None`, note present,
trace `deepthink_fallback` + `deepthink_failed`. The live symptom,
reproduced exactly — including the fact that the answer itself is
fine, which is why the failure looks like "the reasoning model did
not answer" when in fact it answered and its answer was thrown away
for being truncated.

## 4. Mechanism 2 (independent): attempt 1 eats the budget, attempt 2 never runs

### Evidence in code

- `agent.py:1562-1566` (`_deadline_for`): attempt 1's deadline is
  `min(turn deadline, now + _DEEPTHINK_BUDGET_S)` — the WHOLE
  remaining budget, with **no reserve for attempt 2**.
- `problem3_agent/llm.py:480-497` (`chat_with_reasoning`): when the
  reasoning attempt fails, the INTERNAL fallback walk runs against
  that same deadline, dividing the remainder across the chain
  (`shared_llm.chain_walk_timeout`: remainder / providers left,
  floor 2 s). A slow reasoning failure (45 s timeout) followed by a
  5-provider walk burns the remainder to ~0.
- `agent.py:1551-1560` (`_timeout_for`): attempt 2 raises
  `_TurnTimeoutError` at once when `remaining <= 2 s` — it never
  starts, even though the plain chain would answer in ~3-5 s.
  `_TurnTimeoutError` propagates out of `_llm_json_reasoning`
  unwrapped (`agent.py:1611-1612`) → `_llm_explain` raises →
  `_node_explain` falls back to the template with
  `deepthink_status = "reasoning_failed"` (`agent.py:8598-8612`).
- The free path does not have this shape for its last resort: its
  reasoning call is the first LLM call on a fresh 50 s node deadline,
  and the last-resort walk gets `_chain_walk_timeout(
  _DEEPTHINK_PASS_TIMEOUT_S, deadline)` (`agent.py:7485-7487`).

### Repro (`/tmp/repro106.py`, §B vs §C)

Deadline set to `now + 1.0` s (a turn whose budget is nearly spent);
reasoning stub raises; plain stub would answer instantly.
Result: `_TurnTimeoutError: turn deadline spent before the LLM JSON
call`, plain `llm.chat` called **0 times**. Same stubs with a fresh
budget (§C): attempt 2 runs, plain answer returned. The difference is
purely the budget — the plain chain was healthy in both cases.

### Live plausibility

Tutor turns measured "~60 s+" live (parent live-verify, ?v=105) —
i.e. tutor turns run up against the 55 s turn deadline / 60 s Vercel
function cap. Pre-spend (guard + restore + up-to-20 s forced search)
plus a 45 s reasoning attempt cannot fit in 55 s when the reasoning
model is slow, so mechanism 2 fires exactly on the turns where the
model is slowest — the same turns mechanism 1 also hits.

## 5. Mechanism 3 (diagnosability gap): the cause is swallowed

`agent.py:8598-8607` (`_node_explain`): `except Exception:` — no
`as exc`. The trace step is the generic
"LLM call failed or returned invalid JSON after one retry; using the
deterministic explanation template instead" with NO cause. Compare
the sibling branch `agent.py:8706-8711` (`rule_verify_failed`),
which records `({exc})`. The `RuntimeError` from
`_llm_json_reasoning` DOES carry the cause (`agent.py:1620-1621`:
`"LLM JSON (reasoning) failed after 1 retry: {last_exc}"`) — but
`_node_explain` drops it, and `_TurnTimeoutError` propagates with no
wrapper at all. Live, the ONLY signal is the user-facing note, which
cannot distinguish truncation / timeout / 429 / no-key. That is why
two live failures produced zero attributable evidence.

## 6. Ranked hypotheses for the two live failures

1. **Truncation (mechanism 1) — most likely.** Fits "good answer +
   note + no thinking" (the §101 medium case: answer on-topic about
   reinforcement learning, note shown, thinking block held
   instruction text only). Intermittent per question (reasoning
   length), tutor-only (only the tutor caps the reasoning call),
   explains "twice in a row" if both questions elicited long
   reasoning.
2. **Budget starvation (mechanism 2) — likely contributor.** Fits
   "~60 s+ tutor turns" and the forced-search pre-spend. Produces
   the template answer + note instead of a good answer; the live
   record does not say whether the two failing turns' answers were
   good explanations or templates, so this cannot be excluded.
3. **Groq OTPM 429 (hidden 1,000 output-tokens/min cap) — unlikely
   as the sole cause.** §88 failover is immediate
   (`shared_llm.py`, `OTPMExhausted` → next provider at once), so an
   OTPM 429 alone cannot produce `reasoning_failed`: the walk would
   reach Gemini/OpenAI and answer. It can only produce the symptom
   together with mechanism 2 (walk slices too small because the
   deadline is spent). No 429s were observed in the §101 live-verify
   (footer "Groq اليوم: 0 / 200000"); no rate-limit evidence was
   recorded for the §102 verify. The fix below does not depend on
   this hypothesis; fix 3 (trace the cause) will attribute the next
   failure if it is a quota.
4. **Ruled out:** wrong model (same NVIDIA model in both paths,
   `llm.py:434`); payload too large (short prompt, 90k guard);
   missing NVIDIA key (reasoning answered at high in §101, and free
   DeepThink worked in the same session); client gate (the note only
   renders when `deepthink` was requested and the server ran the
   path — `agent.py:8757`).

## 7. Fix specs (exact edits — coordinator applies; worker B edited nothing)

### Fix 1 — give the reasoning attempt room for reasoning + JSON

File: `problem3_agent/agent.py`, in `_llm_json_reasoning`
(`agent.py:1518-1621`).

(a) New constant, next to `_DEEPTHINK_REASONING_TIMEOUT_S`
(`agent.py:4736-4737`):

Old text:
```python
_DEEPTHINK_REASONING_TIMEOUT_S = 45.0
_DEEPTHINK_BUDGET_S = 50.0
```

New text:
```python
_DEEPTHINK_REASONING_TIMEOUT_S = 45.0
_DEEPTHINK_BUDGET_S = 50.0
# §106: the reasoning attempt's output cap. Reasoning tokens share
# max_tokens with the answer (NVIDIA docs: set it to 4096 or higher
# for a reasoning model, or the reply is cut off inside the
# reasoning with finish_reason "length"). The tutor JSON needs
# ~350-600 content tokens on top of the reasoning; 1024 was spent
# on reasoning alone, so the JSON came back truncated and the turn
# reported reasoning_failed. The plain-chain retry keeps 1024 —
# it pays for no reasoning.
_DEEPTHINK_REASONING_MAX_TOKENS = 4096
# §106: budget reserved for the plain-chain retry (attempt 2) —
# one JSON walk: Groq Qwen ~5 s + one failover. Attempt 1 (reasoning
# + its internal fallback walk) may never consume this slice.
_LLM_JSON_REASONING_RETRY_RESERVE_S = 15.0
```

(b) Per-attempt kwargs instead of one shared dict
(`agent.py:1582-1594`). The shared `kwargs` currently carries
`"max_tokens": 1024` into BOTH attempts.

Old text:
```python
    merged_exclude = (set(exclude) | _sticky_exclude()) \
        if exclude else _sticky_exclude()
    last_exc: Exception | None = None
    for attempt in (1, 2):
        try:
            kwargs: dict = {"temperature": 0.0, "max_tokens": 1024,
                            "min_interval": min_interval,
                            "timeout_s": _timeout_for(),
                            "max_attempts": 1}
            if merged_exclude:
                kwargs["exclude"] = merged_exclude
            if attempt == 1:
                raw, reasoning, used = llm.chat_with_reasoning(
                    messages, fallback_instruction=_THINK_INSTRUCTION,
                    deadline=_deadline_for(), **kwargs,
```

New text:
```python
    merged_exclude = (set(exclude) | _sticky_exclude()) \
        if exclude else _sticky_exclude()
    last_exc: Exception | None = None
    for attempt in (1, 2):
        try:
            # §106: the reasoning attempt gets the reasoning cap
            # (reasoning + JSON share it); the plain retry keeps
            # 1024 — it pays for no reasoning. Attempt 1's timeout
            # is also capped by the reserve (see _timeout_for).
            kwargs: dict = {
                "temperature": 0.0,
                "max_tokens": _DEEPTHINK_REASONING_MAX_TOKENS
                if attempt == 1 else 1024,
                "min_interval": min_interval,
                "timeout_s": _timeout_for(attempt),
                "max_attempts": 1}
            if merged_exclude:
                kwargs["exclude"] = merged_exclude
            if attempt == 1:
                raw, reasoning, used = llm.chat_with_reasoning(
                    messages, fallback_instruction=_THINK_INSTRUCTION,
                    deadline=_deadline_for(), **kwargs,
```

Why 4096 and not `None` (the free path's uncapped call): `None`
leaves the cap to the provider default, which is not code-controlled
and is undocumented for this model on this endpoint; 4096 is
NVIDIA's own documented floor for a reasoning model, and inside the
45 s timeout the model generates at most ~1,500-2,500 tokens, so
4096 is effectively "the timeout, not the cap, ends the generation".

### Fix 2 — reserve budget for the plain-chain retry; skip reasoning when there is no time for it

File: `problem3_agent/agent.py`, `_llm_json_reasoning` helpers
(`agent.py:1551-1566`).

Old text:
```python
    def _timeout_for() -> float:
        cap = _DEEPTHINK_REASONING_TIMEOUT_S
        deadline = _TURN_DEADLINE.get()
        if deadline is None:
            return cap
        remaining = deadline - time.monotonic()
        if remaining <= _FREE_TURN_MIN_TIMEOUT_S:
            raise _TurnTimeoutError(
                "turn deadline spent before the LLM JSON call")
        return min(cap, remaining)

    def _deadline_for() -> float:
        budget_end = time.monotonic() + _DEEPTHINK_BUDGET_S
        deadline = _TURN_DEADLINE.get()
        return min(deadline, budget_end) if deadline is not None \
            else budget_end
```

New text:
```python
    def _timeout_for(attempt: int) -> float:
        # §106: attempt 1 (reasoning + its internal fallback walk)
        # may not consume the retry reserve — the plain-chain retry
        # must still have its slice when attempt 1 fails. Attempt 2
        # draws on what is left, capped like a plain JSON call.
        cap = _DEEPTHINK_REASONING_TIMEOUT_S
        deadline = _TURN_DEADLINE.get()
        if deadline is None:
            budget_end = time.monotonic() + _DEEPTHINK_BUDGET_S
            if attempt == 1:
                return min(cap, max(
                    _FREE_TURN_MIN_TIMEOUT_S,
                    budget_end - time.monotonic()
                    - _LLM_JSON_REASONING_RETRY_RESERVE_S))
            return min(25.0, max(
                _FREE_TURN_MIN_TIMEOUT_S,
                budget_end - time.monotonic()))
        remaining = deadline - time.monotonic()
        if attempt == 1:
            # No time for reasoning once the reserve + the floor
            # are gone — the caller must go straight to the plain
            # retry instead of starting a reasoning call that
            # cannot finish (signalled by returning 0.0; see the
            # skip below).
            if remaining <= _LLM_JSON_REASONING_RETRY_RESERVE_S \
                    + _FREE_TURN_MIN_TIMEOUT_S:
                return 0.0
            return min(cap, remaining
                       - _LLM_JSON_REASONING_RETRY_RESERVE_S)
        if remaining <= _FREE_TURN_MIN_TIMEOUT_S:
            raise _TurnTimeoutError(
                "turn deadline spent before the LLM JSON call")
        return min(25.0, remaining)

    def _deadline_for() -> float:
        # §106: attempt 1's deadline stops at the reserve — its
        # internal fallback walk is bounded by the same deadline,
        # so it cannot eat the retry's slice either.
        budget_end = time.monotonic() + _DEEPTHINK_BUDGET_S
        deadline = _TURN_DEADLINE.get()
        end = min(deadline, budget_end) if deadline is not None \
            else budget_end
        return end - _LLM_JSON_REASONING_RETRY_RESERVE_S
```

And in the attempt loop, skip attempt 1 when `_timeout_for(1)`
returns 0.0. Old text (`agent.py:1589-1594`, as amended by fix 1 —
the `if attempt == 1:` branch):

Old text:
```python
            if attempt == 1:
                raw, reasoning, used = llm.chat_with_reasoning(
                    messages, fallback_instruction=_THINK_INSTRUCTION,
                    deadline=_deadline_for(), **kwargs,
```

New text:
```python
            if attempt == 1 and kwargs["timeout_s"] <= 0.0:
                # §106: no time for a reasoning attempt once the
                # reserve is all that is left — go straight to the
                # plain retry. deepthink_used stays False, so the
                # caller reports reasoning_failed honestly: the
                # turn answers plainly instead of timing out.
                last_exc = RuntimeError(
                    "no time left for the reasoning attempt; "
                    "using the plain chain")
                continue
            if attempt == 1:
                raw, reasoning, used = llm.chat_with_reasoning(
                    messages, fallback_instruction=_THINK_INSTRUCTION,
                    deadline=_deadline_for(), **kwargs,
```

Notes for the coordinator:
- The `continue` in the skip branch sets `last_exc` so that, if
  attempt 2 then also fails, the `RuntimeError` at `agent.py:1620`
  names the skip rather than `None`. If attempt 2 succeeds, the
  turn is a normal plain answer with `reasoning_failed` status —
  exactly the honest outcome for "no time to reason".
- `kwargs["timeout_s"]` is 0.0 only from the skip branch (the
  `max(..., _FREE_TURN_MIN_TIMEOUT_S)` floors keep every other
  value ≥ 2.0), so the check cannot misfire.
- The no-deadline branch (`_TURN_DEADLINE` None: direct node calls,
  tests) applies the same reserve against the 50 s DeepThink budget,
  so attempt 1 gets at most 35 s there and attempt 2 keeps 15 s.
  Behaviour is uniform with and without a turn deadline.
- Do NOT "fix" this by lengthening the 45 s reasoning timeout or
  the 55 s turn deadline: the Vercel function cap is ~60 s and the
  turn already measures ~60 s+ live; a longer reasoning window
  would push the turn over the platform cap instead of answering.

### Fix 3 — record the cause in the trace (diagnosability)

File: `problem3_agent/agent.py`, `_node_explain` (`agent.py:8598-8607`).

Old text:
```python
                except Exception:  # noqa: BLE001 - retry inside, then fallback
                    trace.add("llm_fallback",
                              "LLM call failed or returned invalid JSON "
                              "after one retry; using the deterministic "
                              "explanation template instead")
```

New text:
```python
                except Exception as exc:  # noqa: BLE001 - retry inside, then fallback
                    # §106: the cause used to be swallowed here, so a
                    # live reasoning failure left no attributable
                    # evidence — only the user-facing note. The
                    # RuntimeError already names it (truncation is a
                    # JSON error, starvation is _TurnTimeoutError).
                    trace.add("llm_fallback",
                              f"LLM call failed ({exc}) after one "
                              "retry; using the deterministic "
                              "explanation template instead")
```

(The same one-line `as exc` + `({exc})` pattern as the sibling
`rule_verify_failed` branch at `agent.py:8706-8711`. No user-facing
text changes: the exception text goes to the trace only, never to
the reply — the honest note is unchanged.)

## 8. What the new tests prove

`problem3_agent/tests/test_fix106_reasoning.py` (12 tests, all
unlisted topics — التمثيل الضوئي، الاحتباس الحراري، نظرية النسبية،
الخلايا الجذعية، الدوال الأسية، الاقتصاد الكلي، plate tectonics,
supply and demand; never التعلم العميق / الحوسبة الكمومية). Fake LLM
layer only, zero live calls.

| # | Test | Pre-fix | Post-fix |
|---|---|---|---|
| 1 | reasoning attempt's `max_tokens` is None or ≥ 4096 | FAIL (1024) | PASS |
| 2 | truncated reasoning JSON → plain answer, `reasoning_failed`, no thinking | PASS (pin) | PASS |
| 3 | nearly-spent deadline (3 s sleep in a 4 s budget) → plain retry still runs, reasoning skipped | FAIL (`_TurnTimeoutError`, 0 plain calls) | PASS |
| 4 | 3 s left → reasoning attempt never started | FAIL (attempt 1 called) | PASS |
| 5 | both attempts raise → `RuntimeError` names the cause | PASS (pin) | PASS |
| 6 | reasoning success → status `ok`, thinking returned | PASS (pin) | PASS |
| 7 | empty reasoning content → falls through to plain chain | PASS (pin) | PASS |
| 8 | E2E tutor + DeepThink high → thinking block, status `ok` | PASS (pin) | PASS |
| 9 | E2E truncation → good answer + honest note, no thinking | PASS (pin) | PASS |
| 10 | E2E both models down → template + note, no thinking | PASS (pin) | PASS |
| 11 | E2E trace names the failure cause ("timed out") | FAIL (generic trace) | PASS |
| 12 | two consecutive tutor DeepThink turns: fail then succeed, no stuck state | PASS (pin) | PASS |

Run pre-fix (verified 2026-12-08, `HF_HUB_OFFLINE=1
~/aspirant-venv/bin/python -m pytest
problem3_agent/tests/test_fix106_reasoning.py -q -p no:cacheprovider`):
**4 failed, 8 passed in ~13 s** — the failures are exactly the
specified mechanisms, not incidental errors:
- test 1: `{'max_tokens': 1024}` (mechanism 1);
- test 3: `_TurnTimeoutError: turn deadline spent before the LLM JSON
  call` (mechanism 2);
- test 4: `{'cwr_calls': 1}` — the reasoning attempt ran with 3 s
  left (mechanism 2 skip rule);
- test 11: `llm_fallback` reason contains no "timed out" (mechanism
  3). Test 3 takes ~3 s (one real sleep — the only way to show
  budget consumption without faking the clock).

## 9. What remains live-verification-only (parent / browser)

Code + fakes cannot confirm the live cause, because the live failure
leaves no server-side trace today (fix 3 exists precisely for that).
After the fix is pushed, verify on ?v=106, signed in, tutor mode,
DeepThink high:

1. **Comparison / why question** (the shape that reasons longest):
   "ما الفرق بين التمثيل الضوئي والتنفس الخلوي؟ ولماذا يحتاج النبات
   للضوء؟" → thinking block present, `deepthink_status ok`, answer
   on-topic. This is the question shape mechanism 1 killed.
2. **Two consecutive tutor DeepThink turns in one chat** (the live
   shape): both show thinking blocks. If the second fails, read the
   trace — fix 3 now names the cause (`_TurnTimeoutError` vs JSON
   error vs provider error).
3. **Tutor + بحث + DeepThink high** on an unlisted topic → thinking
   block + web-search badge + sources (the forced-search pre-spend
   is the mechanism-2 trigger; the turn should complete well under
   60 s).
4. **Timing**: tutor DeepThink turns should complete noticeably
   under the previous ~60 s+; a turn still near 60 s means the
   reasoning model itself is slow and the reserve is doing the
   work (plain answer + note) rather than the fix failing.
5. **Regression**: tutor DeepThink low stays the plain path (no
   thinking, no note); free/writing DeepThink unchanged.

Evidence that would CONFIRM mechanism 1 was the live cause: the
thinking block appears on the comparison/why questions that
previously failed, with no other change. Evidence for mechanism 2:
turns that previously timed out now return a plain answer + note
quickly instead of a ~60 s template turn. If a turn still fails
after the fix, the trace (fix 3) is the evidence — report its
`llm_fallback` reason verbatim rather than re-diagnosing from the
note.

## 10. Follow-ups (NOT in this fix)

- `finish_reason` surfacing: `shared_llm.call_provider` never
  returns `finish_reason`, so a length-truncated reply is only
  detectable at JSON-parse time. Plumbing it through
  (`call_provider` → `chat_with_reasoning` → `_llm_json_reasoning`)
  would let the code distinguish "truncated" from "bad JSON" and
  retry the reasoning call with a larger cap instead of discarding
  it. Bigger change; do it only if truncation recurs after fix 1.
- The free path's reasoning call is uncapped (`max_tokens=None`,
  `agent.py:7451`): it relies on the provider default, which is not
  code-controlled. If a long free DeepThink answer ever truncates
  live, give it the same explicit 4096 cap.
- `_retrieve_grounding` is fuzzy (noted in §105.3: unrelated notes
  can "ground" unlisted topics) — out of scope here; it does not
  affect the reasoning path.
- No live SQL, no client change, no new hosting, no key handling.
