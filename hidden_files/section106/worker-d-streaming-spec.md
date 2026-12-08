# §106 worker D — streaming visibility: diagnosis + fix specs

Base: `c1734b2` (?v=105 live). Work area: main branch only.
Deliverables: this spec + `problem3_agent/tests/test_fix106_streaming.py`
(6 tests: 5 green, 1 TDD-red pin for F-106-1 — see §6).
Read-only in the working tree; no tree file was edited by worker D.

## 0. Verdict in one paragraph

**The server streams correctly — Vercel does not buffer it — and the
client is wired stream-first. The live symptom has three real causes,
none of them in the SSE plumbing: (1) tutor turns emit ZERO token
events** (`_ON_TOKEN` is read only in `_node_free`, never in the tutor
nodes), so a 60 s+ tutor turn shows nothing but "يكتب…" until `done`;
**(2) DeepThink reasoning-model calls never stream** (explicitly
unstreamed in `chat_with_reasoning`); **(3) the client's only render
path for tokens is `requestAnimationFrame`**, which never fires in a
backgrounded/occluded/headless tab — the bubble then paints nothing
until `done` replaces it. On top of that, **time-to-first-token is
dominated by pre-generation work (2.3–9.1 s measured for free chat)**,
so even a perfectly working token phase (~1 s at Groq speed) is a
small fraction of the turn and looks like "يكتب… then full answer".
Fixes F-106-1…F-106-4 below address (1), (2), (3) and the silent
stream→non-stream fallback that hides all of this. No Vercel-side
change is needed; there is no platform buffering to work around.

## 1. Diagnosis (file:line evidence)

### 1.1 The server DOES stream live on Vercel — proven by curl

Two timestamped probes against the live deployment
`https://docu-mind-full.vercel.app/agent/chat/stream`, 2026-12-08
~04:42 EET, anonymous free chat, no auth header, no card, no quota
concern (two short replies, ~150 tokens total):

Probe 1 — `{"session_id":"stream-probe-d1","message":"Say hi in one
short sentence.","mode":"free","chat_mode":"free","free":true}`:
first `token` at 04:42:03.608, tokens `"Hi"` / `" there"` / `"!"` ~11 ms
apart, `done` at 04:42:03.696. Total request ~2.3 s.

Probe 2 — six-sentence Nile answer (same shape, `stream-probe-d2`),
request started 04:42:10.153: **first token 04:42:19.253 — 9.1 s after
request start** — then ~70 tokens spread over **04:42:19.253 →
04:42:20.247 (~1.0 s, one token every ~3–10 ms, in order)**, `done`
04:42:20.254. Token text concatenated == `done.reply` exactly.

Probe 3 — identical body with `--compressed` + browser-like headers
(`Accept-Encoding: gzip, deflate, br`, `Accept: text/event-stream`):
tokens still spread over ~0.66 s, first token 2.26 s after start.
**gzip is not the buffer either.**

Conclusions from the probes:

- The full chain emits incrementally through Vercel: `stream_provider`
  (`shared_llm.py:431`, `httpx.stream` + `iter_lines()` + `on_token`
  per delta) → `run_chain` `on_token` path (`shared_llm.py:792-813`)
  → worker thread + queue → `_generate()` yields SSE frames
  (`problem3_agent/app.py:372-390`) → `StreamingResponse`
  (`problem3_agent/app.py:391-394`, `text/event-stream`,
  `Cache-Control: no-cache`, `X-Accel-Buffering: no`).
- **Time-to-first-token is the visible problem, not the token phase:**
  2.3 s (probe 1) and 9.1 s (probe 2) of silence, then ~1 s of tokens.
  The `done` trace explains it: the free turn runs `free_router` (an
  LLM classify call) + the Gemini/fallback search race + a full-text
  fetch of the top result (`search_raced`, `search_used`,
  `fetch_used`) BEFORE the final generation call starts. Nothing
  renders during that window — the client has no progress signal.
- `/agent/chat/stream` route is live and validated: empty message →
  HTTP 400 (probe, 2026-12-08 ~04:45 EET); `/qa/ask/stream`
  anonymous → HTTP 401 (auth gate works, route live).

### 1.2 The client IS wired stream-first — all user-visible chat paths

- `streamJsonEvents` (`web/index.html:2997-3055`): reads the body with
  `res.body.getReader()` incrementally, splits frames on `\n\n`,
  accepts `event:` names or a `type` field in the JSON, throws on
  non-200 / no body / `error` event / stream ending without `done`.
  `fetchWithAuth` (`web/index.html:2896-2910`) returns the raw
  `fetch()` Response — it never consumes the body. `fetchStream`
  (`web/index.html:2974-2996`) sends the Bearer token for `/agent/*`
  (F-01 fix intact). Frame parsing is correct for the server's frames
  (`event: token\ndata: {...}\n\n`, single-line JSON, no literal
  newlines inside `data:`).
- Call sites of `streamJsonEvents` (`/agent/chat/stream` or
  `/qa/ask/stream`): `askAgentChat` (`web/index.html:9812`), which is
  the single funnel for free / tutor / writing / simplify / voice
  sends via `routeText` (`web/index.html:10001-10160`, `sendChat` at
  `10298` → `routeText`); `routeDocuments` (`web/index.html:10223`)
  for documents-mode and notebook RAG; the doc-upload branch
  (`web/index.html:10376`). The only remaining non-stream
  `api("/agent/chat", …)` calls are the stream-failure fallback
  (`web/index.html:9815`, `10226`, `10379`) and the notebook sheet
  search (`web/index.html:6765`), which discards the answer text by
  design. **No user-visible chat path bypasses the stream endpoint.**
- Incremental render exists and is wired: `sseChatToken`
  (`web/index.html:3068-3077`) accumulates into `acc.text` and calls
  `showStreamBubble` + `updateStreamBubble`; `updateStreamBubble`
  (`web/index.html:3100-3118`) re-renders the accumulated text with
  `md()`.

### 1.3 Defect A (PROVEN, code): tutor turns emit zero token events

`_ON_TOKEN` is defined at `problem3_agent/agent.py:1270` and read in
exactly ONE place: `_node_free` (`problem3_agent/agent.py:7412`,
`on_token = _ON_TOKEN.get()`), forwarded only to the plain-path and
last-resort `llm.chat` calls (`agent.py:7478-7488`, `7616`) and to
`chat_with_reasoning` (`agent.py:7451-7460`). The tutor generation
path never touches it:

- `_llm_json` (`problem3_agent/agent.py:1418-1510`) takes no
  `on_token` parameter and passes none to `llm.chat` /
  `llm.chat_utility` (`agent.py:1491-1492`, `1608`).
- `_node_explain` (`agent.py:8423`), `_node_quiz` (`agent.py:8973`),
  `_node_study_plan` (`agent.py:7972`), `_node_learn_path`
  (`agent.py:8377`), `_node_grade` (`agent.py:9118`) all generate
  through `_llm_json` / `_llm_explain` / `_llm_quiz`.
- `handle_message` sets the contextvar for the graph invoke only
  (`agent.py:9497-9508`) — the plumbing is there, the tutor nodes
  simply never read it.

Result: a tutor turn — explain + quiz + rule checks, several
sequential LLM calls, 60 s+ live — produces no `token` event at all.
The client sits on the typing indicator until `done`. This is the
exact live-verify symptom for tutor turns, and it is a code gap, not
a platform limit. (Streaming the tutor JSON tokens raw is NOT the
fix: the bubble would show raw `{"explanation": ...}` JSON. The fix
is progress events — F-106-1.)

### 1.4 Defect B (PROVEN, code): DeepThink reasoning calls never stream

`problem3_agent/llm.py:495-499` (`chat_with_reasoning`): the comment
says it outright — "the reasoning-model attempt above is not streamed
(single provider call) — only the fallback chain streams". The
primary reasoning call goes through `_call_provider_full`
(`llm.py:456-460` → `llm.py:328-360` → non-streaming
`shared_llm.call_provider` with `capture_reasoning=True`). A
DeepThink turn whose reasoning model succeeds therefore arrives as
one burst + `done`, however long the reasoning took. Fix: F-106-2.

### 1.5 Defect C (PROVEN, code): token rendering depends solely on rAF

`updateStreamBubble` (`web/index.html:3100-3118`) schedules its ONLY
render via `requestAnimationFrame` (falling back to `setTimeout`
only when rAF is *undefined*). In a backgrounded, occluded, or
headless tab rAF does not fire — the function is defined, it just
never runs — so tokens accumulate silently and the bubble paints
nothing until `done` swaps in the final message. That is exactly
"يكتب… then full answer at once" in the cloud browser used for the
live-verify. Why the harness never caught it: jsdom implements rAF
with a timer, so harness check 469 (which polls the bubble for up to
300 ms) passes; the harness has no `requestAnimationFrame` stub at
all (`grep` over `~/workspace/test-notebooks-ui.js` finds none). Fix:
F-106-3.

### 1.6 Factor D (MEASURED, not a bug): TTFT dominates the turn

Probes: TTFT 2.3 s / 9.1 s vs token phase ~1.0 s. The free path pays
router classify + search race + fetch before the first token; tutor
pays the same plus its own sequential calls. Even with defects A–C
fixed, a tutor turn will still show stage text (not tokens) for most
of its duration — set expectations accordingly (see §7). Shortening
TTFT (e.g. skipping the search race when the question needs no
grounding) is a product/perf decision for a later round, NOT part of
§106 — no fix spec here.

### 1.7 Ruled out (with evidence)

- **Vercel buffering:** disproven by probes 1–3 (incremental frames
  through the live edge, with and without gzip).
- **`BaseHTTPMiddleware` buffering:** `_SecurityHeadersMiddleware`
  (`main.py:272-287`) wraps every response, but the installed
  Starlette 1.10.0 streams body chunks progressively through its
  memory object stream (verified by reading
  `starlette/middleware/base.py:140-230` in the venv), AND the live
  probes run through the deployed stack including this middleware.
  Belt-and-braces proof: new test
  `test_chat_stream_tokens_arrive_incrementally_through_main_app`
  passes through the real `main.app`.
- **GZipMiddleware:** not installed anywhere in the app (no
  `GZipMiddleware` in `main.py` or any router).
- **`md()` throwing on partial text:** `md()` (`web/index.html:1484`)
  is pure regex + a throw-safe `renderMath`
  (`web/index.html:1421-1429`, `try/catch`, `throwOnError: false`,
  plain-text fallback). Partial markdown cannot break the bubble.
- **`streamJsonEvents` / `fetchWithAuth`:** read line by line (§1.2)
  — no body consumption, no buffering, correct frame splitting.
- **`/qa/ask/stream` server side:** `_ask_impl`
  (`problem1_rag/app.py:1403-1425`) passes `_stream_kwargs` into the
  3 final-generation `llm.chat` calls (`app.py:1803, 1839, 1881`);
  contract tests exist in
  `problem1_rag/tests/test_perf_streaming.py` (token→done, error,
  validation). Live behaviour is UNVERIFIED (needs a signed-in
  session — see §7); no new server test is needed for it.

## 2. Fix F-106-1 — progress events for silent phases (tutor + search + reasoning)

### 2.1 Why progress, not tutor tokens

Tutor generation is JSON (`_llm_json`). Streaming its tokens would
show raw JSON in the bubble. The honest signal is a stage: the server
tells the client which phase the turn is in, the client renders a
localised stage label in the stream bubble in place of "يكتب…". Stage
keys are structural (emitted by the node that runs the phase), never
matched against user text — no pattern lists anywhere.

### 2.2 Server — `problem3_agent/agent.py`

New contextvar + helper, next to `_ON_TOKEN` (`agent.py:1270`) and
`_on_token_kwargs` (`agent.py:1304-1309`):

Old text (anchor `agent.py:1270-1271`):
```python
_ON_TOKEN: contextvars.ContextVar[Callable[[str], None] | None] = \
    contextvars.ContextVar("documind_on_token", default=None)
```
New text:
```python
_ON_TOKEN: contextvars.ContextVar[Callable[[str], None] | None] = \
    contextvars.ContextVar("documind_on_token", default=None)
# §106 (F-106-1): the progress callback rides the same way as
# _ON_TOKEN — a contextvar set for the _GRAPH.invoke call only,
# never the graph state (a callable in state breaks the msgpack
# checkpointer). Nodes call _emit_progress("<stage>") at the start
# of a long silent phase (search / explain / quiz / plan / reason /
# grade); the SSE endpoint forwards each call as a `progress`
# event so the client can replace the dead "يكتب…" wait with an
# honest stage label. A stage is a fixed key, never user text.
_ON_PROGRESS: contextvars.ContextVar[Callable[[str], None] | None] = \
    contextvars.ContextVar("documind_on_progress", default=None)


def _emit_progress(stage: str) -> None:
    """Fire the turn's progress callback for `stage`, if one was
    set by handle_message. Never raises (a progress failure must
    not fail the turn) and never fires after the final answer's
    first token — the caller sites are all phase starts."""
    cb = _ON_PROGRESS.get()
    if cb is None:
        return
    try:
        cb(stage)
    except Exception:  # noqa: BLE001 - progress is display-only
        pass
```

`handle_message` — parameter + set/reset, anchors `agent.py:9294`
(signature ends `on_token: Callable[[str], None] | None = None) ->
dict:`) and `agent.py:9497-9508`:

Old text (signature):
```python
                   on_token: Callable[[str], None] | None = None) -> dict:
```
New text:
```python
                   on_token: Callable[[str], None] | None = None,
                   on_progress: Callable[[str], None] | None = None) -> dict:
```
Old text (contextvar block):
```python
        _on_token_token = _ON_TOKEN.set(on_token)
        try:
            final = _GRAPH.invoke(invoke_input, config)
        finally:
            _TURN_DEADLINE.reset(_deadline_token)
            _ON_TOKEN.reset(_on_token_token)
```
New text:
```python
        _on_token_token = _ON_TOKEN.set(on_token)
        _on_progress_token = _ON_PROGRESS.set(on_progress)
        try:
            final = _GRAPH.invoke(invoke_input, config)
        finally:
            _TURN_DEADLINE.reset(_deadline_token)
            _ON_TOKEN.reset(_on_token_token)
            _ON_PROGRESS.reset(_on_progress_token)
```
(Also update the `handle_message` docstring paragraph about
`on_token` at `agent.py:9303-9310` to mention `on_progress` the same
way — one sentence.)

Emission points — one line each, at the phase start:

1. Free-path search race — anchor `agent.py:~7100`, old text:
```python
    gemini_result = None
    fallback = None
    if gemini_eligible and fallback_eligible:
        gemini_result, fallback = _race_search(_gemini_leg,
                                               _fallback_leg)
```
new text: insert `_emit_progress("search")` as the first line inside
the `if gemini_eligible and fallback_eligible:` branch (before the
`_race_search` call), and the same one-liner as the first line of
each single-leg branch below it (`elif gemini_eligible:` /
`elif fallback_eligible:`) so a search that actually runs always
announces itself and a search that never runs never does.
2. DeepThink reasoning — anchor `agent.py:~7451`, old text:
```python
                content, reasoning, used = llm.chat_with_reasoning(
```
new text: insert `_emit_progress("reason")` on the line immediately
above it (inside the `if deepthink and allow_reasoning:` block).
3. Tutor explain — anchor `agent.py:~8427`, old text:
```python
        trace.add("explain_topic",
                  f"router selected explain_topic for topic '{topic}'")
```
new text: same lines followed by `_emit_progress("explain")`.
4. Tutor quiz — anchor `agent.py:~8983`, old text:
```python
        trace.add("generate_quiz",
                  f"router selected generate_quiz for topic '{topic}'")
```
new text: same lines followed by `_emit_progress("quiz")`.
5. Study plan — anchor `agent.py:~7980`, old text:
```python
        trace.add("study_plan",
                  f"router selected study_plan for topic '{topic}' "
                  f"({days} days, {level} level)")
```
new text: same lines followed by `_emit_progress("plan")`.
6. Learn path — anchor `agent.py:8377-8390` (`def _node_learn_path`,
   `trace = _new_trace(state)`): insert `_emit_progress("plan")`
   immediately after the `trace = _new_trace(state)` line.
7. Grading — anchor `agent.py:9118` (`def _node_grade`): same
   one-liner `_emit_progress("grade")` after the first `trace.add`
   in that function.

### 2.3 Server — `problem3_agent/app.py` (`chat_stream`)

Feature-detect `on_progress` exactly like `on_token` today (anchor
`app.py:354-360`):

Old text:
```python
    if "on_token" in inspect.signature(handle_message).parameters:
        kwargs["on_token"] = (
            lambda text: events.put(("token", text)))
    else:
```
New text:
```python
    if "on_token" in inspect.signature(handle_message).parameters:
        kwargs["on_token"] = (
            lambda text: events.put(("token", text)))
    if "on_progress" in inspect.signature(handle_message).parameters:
        kwargs["on_progress"] = (
            lambda stage: events.put(("progress", {"stage": stage})))
    else:
```
(Keep the existing `else:` + log line attached to the `on_token`
check unchanged.)

Generator — anchor `app.py:~375-390`, old text:
```python
            while True:
                kind, payload = events.get()
                if kind == "token":
                    yield _sse_event(
                        "token",
                        json.dumps({"text": payload},
                                   ensure_ascii=False))
                elif kind == "done":
```
New text: insert before the `elif kind == "done":` branch:
```python
            while True:
                kind, payload = events.get()
                if kind == "token":
                    yield _sse_event(
                        "token",
                        json.dumps({"text": payload},
                                   ensure_ascii=False))
                elif kind == "progress":
                    yield _sse_event(
                        "progress",
                        json.dumps(payload, ensure_ascii=False))
                elif kind == "done":
```
Event contract addition (append to the endpoint docstring at
`app.py:236-260`): `` `progress` — data {"stage": "<key>"}: the turn
entered a long silent phase; stage keys are `search` | `explain` |
`quiz` | `plan` | `reason` | `grade`. Display only; a `progress`
event never carries answer text and is superseded by the first
`token` event. ``

### 2.4 Client — `web/index.html`

(a) Stage labels — add next to `tut_typing` in BOTH i18n dicts.
English anchor `web/index.html:2071` (`tut_typing: "Typing…",`), add
after it:
```js
    stream_stage_search: "Searching…",
    stream_stage_explain: "Preparing the explanation…",
    stream_stage_quiz: "Preparing questions…",
    stream_stage_plan: "Building the plan…",
    stream_stage_reason: "Thinking deeply…",
    stream_stage_grade: "Grading…",
```
Arabic anchor `web/index.html:2557` (`tut_typing: "يكتب…",`), add
after it:
```js
    stream_stage_search: "أبحث…",
    stream_stage_explain: "أجهّز الشرح…",
    stream_stage_quiz: "أجهّز الأسئلة…",
    stream_stage_plan: "أبني الخطة…",
    stream_stage_reason: "أفكّر بعمق…",
    stream_stage_grade: "أصحّح…",
```

(b) Progress handler — new function immediately after `sseChatToken`
(`web/index.html:3068-3077`). Old text (end of `sseChatToken`):
```js
  acc.text += delta;
  if (!_streamBubble) showStreamBubble(threadId);
  updateStreamBubble(acc.text);
}
```
New text: keep those lines, then append:
```js
// Perf §106 (F-106-1): a `progress` event — the turn entered a
// long silent phase (tutor search/explain/quiz, DeepThink
// reasoning). Shows the localised stage label in the pending
// bubble so the wait is honest instead of a dead "يكتب…". Ignored
// once real tokens have arrived (tokens supersede the stage), and
// never persisted: the bubble is DOM-only until `done`.
function sseChatProgress(acc, threadId, type, data) {
  if (type !== "progress" || !data || typeof data.stage !== "string") return;
  if (acc.text) return;
  if (!_streamBubble) showStreamBubble(threadId, t("stream_stage_" + data.stage));
  else updateStreamBubbleText(t("stream_stage_" + data.stage));
}
```
(`updateStreamBubbleText` is defined in (c) below; if the bubble
exists but shows an older stage, it re-labels it. If the stage key
has no i18n entry, `t()` falls back to the key itself — never blank.)

(c) rAF-independent rendering — see F-106-3 below; it defines
`updateStreamBubbleText` and changes `showStreamBubble` to accept an
initial label.

(d) Dispatch progress at the three stream call sites. The
`streamJsonEvents` frame parser already forwards EVERY non-done /
non-error event to `onEvent` (`web/index.html:3046-3047`), so no
change is needed there — only the callbacks:

- `askAgentChat`, old text (`web/index.html:9812`):
```js
    d = await streamJsonEvents("/agent/chat/stream", body, (type, data) => sseChatToken(acc, opts.threadId || null, type, data));
```
new text:
```js
    d = await streamJsonEvents("/agent/chat/stream", body, (type, data) => { if (type === "progress") sseChatProgress(acc, opts.threadId || null, type, data); else sseChatToken(acc, opts.threadId || null, type, data); });
```
- `routeDocuments`, old text (`web/index.html:10223`):
```js
        d = await streamJsonEvents("/qa/ask/stream", body, (type, data) => sseChatToken(acc, tid, type, data));
```
new text:
```js
        d = await streamJsonEvents("/qa/ask/stream", body, (type, data) => { if (type === "progress") sseChatProgress(acc, tid, type, data); else sseChatToken(acc, tid, type, data); });
```
- Doc-upload branch, old text (`web/index.html:10376`):
```js
          d = await streamJsonEvents("/qa/ask/stream", { question: text }, (type, data) => sseChatToken(acc, threadId, type, data));
```
new text:
```js
          d = await streamJsonEvents("/qa/ask/stream", { question: text }, (type, data) => { if (type === "progress") sseChatProgress(acc, threadId, type, data); else sseChatToken(acc, threadId, type, data); });
```

## 3. Fix F-106-2 — stream the DeepThink reasoning call

File: `problem3_agent/llm.py`, `chat_with_reasoning` (`llm.py:451-460`
and `llm.py:495-499`). `shared_llm.stream_provider` with
`capture_reasoning=True` returns the same `(content, reasoning)`
tuple as `_call_provider_full`, so the swap is behaviour-identical
except that content deltas now flow to `on_token`.

Old text (`llm.py:451-460`):
```python
            content, reasoning = _call_provider_full(
                target, _guard_prompt_size(messages), temperature,
                max_tokens, min_interval, **provider_kwargs)
            _last_provider = target["name"]
```
New text:
```python
            if on_token is not None:
                # §106 (F-106-2): stream the reasoning-model call
                # too — a DeepThink turn whose reasoning model
                # succeeds used to arrive as one burst + done.
                # Single attempt (the DeepThink contract already
                # passes max_attempts=1); the throttle wait is the
                # per-model one, like run_chain's stream path.
                if per_model_throttle:
                    shared_llm.throttle_per_model(
                        target["name"], target["model"], min_interval)
                content, reasoning = shared_llm.stream_provider(
                    target, _guard_prompt_size(messages),
                    temperature, max_tokens,
                    timeout_s=timeout_s, on_token=on_token,
                    capture_reasoning=True)
            else:
                content, reasoning = _call_provider_full(
                    target, _guard_prompt_size(messages), temperature,
                    max_tokens, min_interval, **provider_kwargs)
            _last_provider = target["name"]
```
Old comment (`llm.py:495-499`):
```python
    if on_token is not None:
        # §perf: the reasoning-model attempt above is not
        # streamed (single provider call) — only the fallback
        # chain streams, token by token.
        fallback_kwargs["on_token"] = on_token
```
New comment:
```python
    if on_token is not None:
        # §106 (F-106-2): the reasoning-model attempt above now
        # streams too; the fallback chain streams as before.
        fallback_kwargs["on_token"] = on_token
```
Caveat (keep in the code comment at the `except` of the reasoning
branch): if the reasoning stream fails AFTER emitting deltas, the
fallback chain streams its full reply from scratch and the emitted
deltas stay emitted — the documented failover seam; `done` is
authoritative. No code change needed for that — the existing
`except Exception` fallback already does it.

## 4. Fix F-106-3 — token rendering must not depend on rAF alone

File: `web/index.html`, `showStreamBubble` / `updateStreamBubble`
(`web/index.html:3079-3118`).

Design: render synchronously on the FIRST token (so something is on
screen even if no frame is ever scheduled), then throttle full `md()`
re-renders to at most one per 80 ms driven by a timestamp +
`setTimeout` chain; `requestAnimationFrame` stays as the preferred
scheduler when it fires, but a 250 ms watchdog `setTimeout` guarantees
a paint even when rAF never fires (backgrounded/headless tab). The
watchdog is what the cloud-browser live-verify was missing.

Old text (`web/index.html:3079-3118`, whole block):
```js
let _streamBubble = null; // {nodes: [...], text: "", raf: false}
function showStreamBubble(threadId) {
  // The send's thread is not on screen — tokens only
  // accumulate; the final delivery routes to the stored
  // record through the normal path.
  if (threadId && threadId !== chatId) return;
  hideStreamBubble();
  const nodes = [];
  const mk = (log) => {
    if (!log) return;
    log.querySelectorAll(".typing").forEach((n) => n.remove());
    const div = document.createElement("div");
    div.className = "msg bot streaming";
    log.appendChild(div);
    nodes.push(div);
    if (logNearBottom(log)) scrollLogToBottom(log);
  };
  mk($("chat-log"));
  if (currentNotebook) mk($("notebook-log"));
  pauseLogAudio();
  _streamBubble = { nodes, text: "", raf: false };
}
function updateStreamBubble(text) {
  if (!_streamBubble) return;
  _streamBubble.text = text;
  if (_streamBubble.raf) return;
  _streamBubble.raf = true;
  const render = () => {
    if (!_streamBubble) return;
    _streamBubble.raf = false;
    const html = md(_streamBubble.text);
    for (const n of _streamBubble.nodes) {
      if (!n.isConnected) continue;
      n.innerHTML = html;
      const log = n.parentElement;
      if (log && logNearBottom(log)) scrollLogToBottom(log);
    }
  };
  if (typeof requestAnimationFrame === "function") requestAnimationFrame(render);
  else setTimeout(render, 0);
}
```
New text:
```js
let _streamBubble = null; // {nodes: [...], text: "", raf: false, timer: null, lastPaint: 0}
// Perf §106 (F-106-3): the bubble accepts an initial plain-text
// label (a progress stage) as well as token text; either way the
// nodes start with visible content — never an empty bubble.
function showStreamBubble(threadId, initialText) {
  // The send's thread is not on screen — tokens only
  // accumulate; the final delivery routes to the stored
  // record through the normal path.
  if (threadId && threadId !== chatId) return;
  hideStreamBubble();
  const nodes = [];
  const mk = (log) => {
    if (!log) return;
    log.querySelectorAll(".typing").forEach((n) => n.remove());
    const div = document.createElement("div");
    div.className = "msg bot streaming";
    if (initialText) div.textContent = initialText;
    log.appendChild(div);
    nodes.push(div);
    if (logNearBottom(log)) scrollLogToBottom(log);
  };
  mk($("chat-log"));
  if (currentNotebook) mk($("notebook-log"));
  pauseLogAudio();
  _streamBubble = { nodes, text: "", raf: false, timer: null, lastPaint: 0 };
}
// Perf §106 (F-106-1): re-label the bubble with plain stage text
// (no md() — a stage label is not markdown). Used by
// sseChatProgress when the bubble already exists.
function updateStreamBubbleText(text) {
  if (!_streamBubble) return;
  for (const n of _streamBubble.nodes) {
    if (!n.isConnected) continue;
    n.textContent = text;
  }
}
function updateStreamBubble(text) {
  if (!_streamBubble) return;
  _streamBubble.text = text;
  // First token paints SYNCHRONOUSLY — the bubble must show
  // something even if no frame or timer ever fires.
  if (!_streamBubble.lastPaint) {
    _paintStreamBubble();
    return;
  }
  if (_streamBubble.raf || _streamBubble.timer) return;
  _streamBubble.raf = true;
  const render = () => {
    if (!_streamBubble) return;
    _streamBubble.raf = false;
    _streamBubble.timer = null;
    _paintStreamBubble();
  };
  // Throttle full md() re-renders to ~80 ms apart: tokens arrive
  // every few ms at Groq speed and a full re-parse per token is
  // wasted work. rAF is the preferred scheduler, but a 250 ms
  // setTimeout watchdog guarantees a paint even in a tab where
  // rAF never fires (backgrounded/headless — the cloud-browser
  // live-verify showed the bubble painting nothing until `done`).
  const sincePaint = Date.now() - _streamBubble.lastPaint;
  if (sincePaint >= 80) {
    if (typeof requestAnimationFrame === "function") requestAnimationFrame(render);
    else setTimeout(render, 0);
    _streamBubble.timer = setTimeout(render, 250);
  } else {
    _streamBubble.timer = setTimeout(render, 80 - sincePaint);
  }
}
function _paintStreamBubble() {
  if (!_streamBubble) return;
  _streamBubble.lastPaint = Date.now();
  const html = md(_streamBubble.text);
  for (const n of _streamBubble.nodes) {
    if (!n.isConnected) continue;
    n.innerHTML = html;
    const log = n.parentElement;
    if (log && logNearBottom(log)) scrollLogToBottom(log);
  }
}
```
And `hideStreamBubble` (`web/index.html:3119-3123`) must clear the
watchdog timer — old text:
```js
function hideStreamBubble() {
  if (!_streamBubble) return;
  for (const n of _streamBubble.nodes) { try { n.remove(); } catch (e) {} }
  _streamBubble = null;
}
```
new text:
```js
function hideStreamBubble() {
  if (!_streamBubble) return;
  if (_streamBubble.timer) { try { clearTimeout(_streamBubble.timer); } catch (e) {} }
  for (const n of _streamBubble.nodes) { try { n.remove(); } catch (e) {} }
  _streamBubble = null;
}
```
Note: `_paintStreamBubble` is also called by the watchdog `setTimeout`
path — `render` clears both flags first, so a late rAF callback and
the watchdog cannot double-paint (the second call is a no-op render
of the same text, harmless either way).

## 5. Fix F-106-4 — the silent stream→non-stream fallback must leave a trace

Today `askAgentChat` (`web/index.html:9812-9821`) and the two
`routeDocuments` fallbacks swallow ANY stream failure and silently
run the non-stream call — which is exactly the reported symptom, with
no way to tell it apart from working streaming in a live-verify. Add
one `console.warn` per fallback (harness-safe; jsdom has console).

Old text (`askAgentChat`, `web/index.html:9813-9821`):
```js
  } catch (e) {
    try {
      d = await api("/agent/chat", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body) });
    } finally {
      hideStreamBubble();
    }
  }
```
New text:
```js
  } catch (e) {
    // Perf §106 (F-106-4): the fallback must leave a trace — a
    // silently failing stream looks exactly like "no streaming"
    // in a live-verify. The warn carries the reason; the user
    // still gets exactly one reply.
    try { console.warn("[stream] /agent/chat/stream failed, falling back to /agent/chat:", e && e.message ? e.message : e); } catch (warnErr) {}
    try {
      d = await api("/agent/chat", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body) });
    } finally {
      hideStreamBubble();
    }
  }
```
Same one-liner in the two `routeDocuments` fallbacks
(`web/index.html:10227-10233` and `10380-10386`), with the path
`/qa/ask/stream` → `/qa/ask` in the message.

## 6. Tests — `problem3_agent/tests/test_fix106_streaming.py` (NEW FILE)

6 tests, 0 live calls. Run:
`HF_HUB_OFFLINE=1 ~/aspirant-venv/bin/python -m pytest
problem3_agent/tests/test_fix106_streaming.py -q -p no:cacheprovider`
— result at delivery: **5 passed, 1 failed in 4.63 s** (the failure
is the TDD-red pin, by design).

| # | Test | Status |
|---|------|--------|
| 1 | `test_chat_stream_tokens_arrive_incrementally` — fake emits 3 tokens 0.2 s apart via `client.stream`; asserts first token well before `done` and token spread ≥ 0.3 s | PASS |
| 2 | `test_chat_stream_tokens_arrive_incrementally_through_main_app` — same contract through the REAL `main.app` (security-headers middleware + lazy agent router) | PASS |
| 3 | `test_chat_stream_done_is_the_full_final_json` — `done` deep-equals the turn's return incl. nested `data.free_chat.search.sources`, thinking, trace | PASS |
| 4 | `test_run_chain_never_retries_provider_after_first_delta` — 3-provider walk: A fails pre-delta ×3 (retried), B emits 1 delta then dies (NOT retried), C wins; asserts call counts `{primary: 3, second: 1, third: 1}` and seen deltas | PASS |
| 5 | `test_chat_stream_error_after_tokens` — 2 tokens then raise → frames `[token, token, error]`, no `done` | PASS |
| 6 | `test_chat_stream_progress_events_reach_client` — **TDD-RED until F-106-1 lands**: fake `handle_message` accepts `on_progress` and calls it with `"search"` / `"explain"`; asserts frames `[progress, progress, token, done]`. Pre-fix the endpoint never passes `on_progress`, so only `[done]` arrives and the test fails. **Do not delete it to make the suite green — land F-106-1.** | FAIL (expected) |

Notes from writing the tests (for the implementer):

- The endpoint feature-detects callbacks with
  `inspect.signature(handle_message)` — a fake whose `on_token` /
  `on_progress` live only in `**kwargs` is NEVER passed the callback
  (this bit the first run of the new file: 5 failures, log line
  "without on_token"). Test fakes must declare the parameters by
  name (`on_token=None`, `on_progress=None`). The real
  `handle_message` already declares `on_token` by name; F-106-1 must
  declare `on_progress` by name too, or the feature-detection will
  silently skip it.
- No new `/qa/ask/stream` test file: `problem1_rag/tests/
  test_perf_streaming.py` already covers its token→done / error /
  validation contract; only live behaviour there is unverified (§7).
- `test_fix106_streaming.py` deliberately does NOT test the client
  (jsdom) — that is the harness edit spec in §8 below.

## 7. What the parent must verify live (do NOT claim from code alone)

Code reading + curl prove the server streams; only a real browser
proves the user SEES it. After the fixes land and push:

1. **Free chat, real browser, long reply** (e.g. the 6-sentence Nile
   prompt): the bubble text must GROW visibly before `done` — record
   TTFT (expect ~2–9 s: router + search race, unchanged by §106)
   and first-token→done duration (expect ~1 s at Groq speed).
   Pass = text appears progressively, not all at once.
2. **Tutor explain** (e.g. "اشرح التمثيل الضوئي"): a stage label
   ("أبحث…" → "أجهّز الشرح…") must appear within ~1 s of send and
   change as the turn progresses; the turn will still take tens of
   seconds total (progress does not speed it up — say so to him).
3. **DeepThink ON, free chat**: tokens must stream progressively,
   not arrive as one burst.
4. **Tutor turn with the tab backgrounded** (the cloud-browser case):
   switch away mid-turn and back — the bubble must still have grown
   (F-106-3 watchdog). If it did not, F-106-3 is insufficient and the
   render path needs rework, not more server changes.
5. **`/qa/ask/stream` signed-in**: RAG answer streams token-by-token
   (server code is correct; live behaviour was never observed).
6. **His phone (foreground tab)**: repeat 1–2; phone is the
   acceptance surface.
7. **Console**: with the stream healthy there must be NO `[stream]
   … falling back` warnings; if a warning appears, streaming failed
   in that browser and the fallback masked it — capture the message.

## 8. Harness edit spec — `~/workspace/test-notebooks-ui.js` (DO NOT EDIT HERE)

Worker D may not edit the harness; the coordinator applies these.
Next check numbers after 480: **481–483**. Anchor for the fake:
the `/agent/chat/stream` branch at `~/workspace/test-notebooks-ui.js:879-905`.

(a) New fake mode — add a `streamChatMode === "progress"` branch
   next to the `"error-event"` / `"no-done"` branches (after line
   888), old text:
```js
        if (streamChatMode === "no-done") {
```
   new text (insert BEFORE that `if`):
```js
        if (streamChatMode === "progress") {
          // §106 (F-106-1): progress frames arrive before any
          // token, with the same delays as the ok path.
          return mkSseResponse([
            { text: sseEvent("progress", { stage: "search" }) },
            { text: sseEvent("progress", { stage: "explain" }), delay: 60 },
            { text: sseEvent("token", { text: "The answer " }), delay: 60 },
            { text: sseEvent("token", { text: "is 4." }), delay: 60 },
            { text: sseEvent("done", { reply: "The answer is 4.", grounding: {}, mode: "llm", chat_mode: "free", data: { free_chat: { grounded: false, verified: false } } }), delay: 60 },
          ]);
        }
        if (streamChatMode === "no-done") {
```
   (The `done` payload shape mirrors the ok path's re-dispatch; keep
   it minimal — the check asserts the bubble + final render only.)

(b) Check 481 — rAF never fires, bubble still paints. Insert after
   check 480's block (end of the perf section, before the next
   section header). New check:
```js
  // 481: §106 (F-106-3) — the stream bubble paints even when
  // requestAnimationFrame never fires (backgrounded/headless tab):
  // the first token renders synchronously and the watchdog timer
  // paints the rest. If this fails, token rendering still depends
  // on rAF alone.
  streamChatMode = "ok";
  modePill("free").click();
  clickSource("model");
  const _raf481 = window.requestAnimationFrame;
  window.requestAnimationFrame = function () { return 0; };
  $("chat-input").value = "How many days of annual leave?";
  const p481 = window.sendChat();
  let bubbleText481 = "";
  for (let i = 0; i < 12 && !bubbleText481.includes("The answer"); i++) {
    await sleep(25);
    const b481 = document.querySelector("#chat-log .msg.bot.streaming");
    if (b481) bubbleText481 = b481.textContent || "";
  }
  await p481;
  await sleep(50);
  window.requestAnimationFrame = _raf481;
  const last481 = [...document.querySelectorAll("#chat-log .msg.bot")].pop();
  check("481 perf SSE §106: bubble paints token-by-token with requestAnimationFrame stubbed to never fire",
    bubbleText481.includes("The answer") &&
    !!last481 && last481.textContent.includes("The answer is 4."),
    "bubble=" + JSON.stringify(bubbleText481) + " last=" + JSON.stringify(last481 && last481.textContent.slice(0, 60)));
```

(c) Check 482 — progress events render stage text, typing gone.
   New check (same insertion point, after 481):
```js
  // 482: §106 (F-106-1) — `progress` events render the localised
  // stage label in the pending bubble (typing indicator gone) and
  // the first token replaces it; the final reply renders from
  // `done` as usual.
  streamChatMode = "progress";
  modePill("free").click();
  clickSource("model");
  $("chat-input").value = "How many days of annual leave?";
  const p482 = window.sendChat();
  let stageText482 = "";
  for (let i = 0; i < 12 && !stageText482; i++) {
    await sleep(25);
    const b482 = document.querySelector("#chat-log .msg.bot.streaming");
    if (b482) stageText482 = b482.textContent || "";
  }
  await p482;
  await sleep(50);
  streamChatMode = "ok";
  const last482 = [...document.querySelectorAll("#chat-log .msg.bot")].pop();
  check("482 perf SSE §106: progress events render the stage label in the bubble, first token replaces it, done renders the reply",
    !!stageText482 && !document.querySelector("#chat-log .typing") &&
    !!last482 && last482.textContent.includes("The answer is 4."),
    "stage=" + JSON.stringify(stageText482) + " last=" + JSON.stringify(last482 && last482.textContent.slice(0, 60)));
```
   (The stage label asserted is presence of bubble text mid-stream;
   the exact Arabic/English wording depends on the harness locale —
   assert non-empty rather than a literal string, so the check does
   not depend on which language the harness runs in.)

(d) Check 483 — stream fallback warns. New check (same insertion
   point, after 482):
```js
  // 483: §106 (F-106-4) — a failing stream logs a console warning
  // before falling back, so a live-verify can tell a broken
  // stream apart from working streaming. Exactly one reply
  // renders, as in check 471.
  streamChatMode = "fail";
  const _warn483 = console.warn;
  const warns483 = [];
  console.warn = function () { warns483.push(Array.prototype.join.call(arguments, " ")); };
  const botsBefore483 = document.querySelectorAll("#chat-log .msg.bot").length;
  $("chat-input").value = "How many days of annual leave?";
  await window.sendChat();
  await sleep(50);
  console.warn = _warn483;
  streamChatMode = "ok";
  const bots483 = [...document.querySelectorAll("#chat-log .msg.bot")];
  const last483 = bots483[bots483.length - 1];
  check("483 perf SSE §106: stream 500 warns on console before falling back, exactly one reply renders",
    warns483.some((w) => w.indexOf("[stream]") !== -1) &&
    bots483.length === botsBefore483 + 1 &&
    !!last483 && last483.textContent.includes("The answer is 4."),
    "warns=" + JSON.stringify(warns483.slice(0, 2)) + " bots=" + bots483.length + " before=" + botsBefore483);
```

## 9. Explicitly NOT in §106 (follow-ups, do not silent-scope)

- Shortening TTFT (router classify + search race + fetch before the
  first token). Product/perf decision; the search race is §105.3's
  grounding design. Measure first, decide with him.
- `/qa/ask/stream` progress events (retrieval phase). The RAG turn's
  silent phase is short and its generation already streams; symmetry
  with F-106-1 is optional.
- The `_generate` double-fire seam (§105.3a: on a language /
  access-refusal retry `on_token` fires for both calls): display-only,
  `done` authoritative, already documented — no change.
- The audio-overview stream (`/notebooks/audio-overview/stream`) has
  the same middleware/stack and the same rAF-free chunk rendering
  question on its own path; out of worker D's scope (worker E owns
  audio history — flag to them, do not touch).

## 10. Sources consulted

- `docs/decisions.md` §105.1–§105.7, §105.3a, §105 final-phase
  residuals (streaming risk flagged, never closed).
- `shared_llm.py:387-520` (`parse_sse_line`, `stream_provider`),
  `shared_llm.py:678-850` (`run_chain` `on_token` path).
- `problem3_agent/app.py:227-394` (`_sse_event`, `chat_stream`);
  `problem1_rag/app.py:1396-1430`, `1803`, `1839`, `1881`,
  `1993-2077` (`_ask_impl`, `ask_stream`).
- `problem3_agent/agent.py:1270-1310`, `1418`, `6555`, `7403-7416`,
  `7451-7488`, `7616`, `7972`, `8055`, `8377`, `8423`, `8973`,
  `9118`, `9280-9310`, `9497-9508`.
- `problem3_agent/llm.py:328-360`, `388-505` (`chat_with_reasoning`,
  `_call_provider_full`).
- `main.py:120-290` (lazy agent router, `_SecurityHeadersMiddleware`);
  `vercel.json` (60 s maxDuration, no SSE-relevant headers).
- `web/index.html:1484` (`md`), `2071`, `2557` (i18n), `2896-2960`
  (`fetchWithAuth`, `fetchStream`), `2997-3123` (`streamJsonEvents`,
  `sseChatToken`, `show/update/hideStreamBubble`), `6463-6464`
  (typing indicator), `6765` (sheet search), `9722` / `9812`
  (`askAgentChat`), `10001-10160` (`routeText`), `10177-10296`
  (`routeDocuments`), `10298` (`sendChat`), `10376` (doc-upload
  stream).
- `problem3_agent/tests/test_perf_streaming.py`,
  `problem1_rag/tests/test_perf_streaming.py` (existing §105
  contract tests — not duplicated here).
- `~/workspace/test-notebooks-ui.js:106`, `879-905`, `8149-8260`
  (stream fake, checks 469-473, 477).
- Live curl probes (§1.1) + route probes (`/qa/ask/stream` → 401
  anonymous, `/agent/chat/stream` empty message → 400).
