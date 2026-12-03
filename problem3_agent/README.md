# Problem 3 — Agentic Study Assistant

I built this problem to be self-contained: everything it needs lives in
this folder. It does not import Problem 1 or Problem 5 or any shared
package. There are no uploads in this problem — no files are saved
anywhere, and the shared `uploads/` folder is not used here.

## What it does

A small study assistant over `POST /agent/chat`. A student sends a
message with a `session_id`, and the agent routes it, runs a tool, and
replies — keeping session state (plan, quiz, score, pending
clarification) in a LangGraph graph, persisted by a SQLite
checkpointer between turns (so a session survives a server restart;
sessions expire after 24 h with no turns). The checkpointer file
lives in `sessions/` (gitignored).

## Design decision: keyword routing first, LLM router as fallback

Routing decisions are made by deterministic rules (intent keywords and
regex in `agent.py: classify_message`) **first**. The LLM only routes
when the rules cannot decide the intent — `unknown`, or `clarify`
where the rules found a topic but no intent. One constrained call
(temperature 0, JSON `{"intent", "topic"}`), one retry, keyword result
kept on any failure; it never runs when the rules already decided, and
never when a clarification is only missing a topic ("make a quiz").
The LLM also enriches the *content* of an explanation or a quiz, when
a key is present. Every response says who routed it (`"router":
"keyword"` or `"llm"`) and the trace carries an `llm_router` step.
LLM content is **grounded**: before generating an explanation or a
quiz, the agent retrieves a source note for the topic
(`retrieval.py` over `source_notes/`, one hand-written factual note
per bank topic) and the prompt tells the model to use only the
note's facts. A generated quiz is then verified by a second LLM
call that re-answers its own questions from the same note, and a
generated explanation is verified by a second LLM call that checks
each of its sentences against the note and drops anything the note
does not support. A verified explanation is cached per topic, so a
repeat costs no LLM call. The
response labels the content honestly — `"grounded": true` with
the note's key, or `false` for a topic with no note — and the
trace carries an `llm_grounded` or `llm_ungrounded` step. This is
the same grounding idea as Problem 1's RAG (answer from a source,
not from memory), implemented independently in this folder: ten
short notes and a topic-keyed lookup plus token matching, no
embeddings, no shared code.
The workflow is a real LangGraph graph (see "How a turn works"):
a `route` node, conditional edges on the intent to one node per
action, and a `finalize` node — with the session state persisted by
a SQLite checkpointer. I first built it as a plain-Python state
machine with the same shape; the LangGraph version keeps the exact
same routing rules, tools and response shape, and adds real
persistence (a session survives a restart) and a graph definition
that is easier to extend (branching, human-in-the-loop). The LLM
router was measured, not assumed: paraphrase probes went from 3/10
(keyword only) to 10/10 with it, plus 10/10 on a second probe set
(see `evaluation.md`).

## Run it alone

```bash
cd problem3_agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Optional: a real LLM for explanation/quiz content enrichment
# (OpenAI-compatible). Without a key it still runs end-to-end in
# labelled rule-based-fallback mode (templates + question bank).
# Easiest way: copy .env.example to .env in this folder (or the repo
# root) and put your real key in it — the app loads .env on startup.
# Or set the variables directly. Three ways to configure it, in
# priority order (see `llm.py: resolve_llm_config`):
#   1. Gemini (default): LLM_API_KEY only — endpoint and model
#      default to Gemini (gemini-3.5-flash-lite).
#   2. OpenAI: OPENAI_API_KEY (endpoint defaults to
#      https://api.openai.com/v1, model to gpt-4o-mini).
#   3. Custom OpenAI-compatible endpoint: LLM_BASE_URL + whichever
#      key it needs (LLM_API_KEY or OPENAI_API_KEY) + LLM_MODEL.
export LLM_API_KEY=<your key>

python run.py
# Docs: http://127.0.0.1:8000/docs
```

On Windows (PowerShell), the same steps are:

```powershell
cd problem3_agent
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # then put your real key in .env
python run.py
```

## Endpoints

| Endpoint | What it does |
|---|---|
| `POST /agent/chat` | Send `{"session_id": "...", "message": "..."}`; get the reply, the intent, the tool used, the `mode`, and the `trace` of steps with reasons |
| `GET /health` | Health check (`llm_available`, `llm_model`) |

Example:

```bash
curl -X POST http://127.0.0.1:8000/agent/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "s1", "message": "Make a study plan for photosynthesis over 3 days"}'
```

## How a turn works

The turn is a LangGraph graph (`agent.py: _build_graph`): `route`
→ one action node → `finalize`. The graph's state is the session
(checkpointer-saved after every turn, keyed by `session_id`).

1. **Router** (`route` node: pending-clarification completion,
   `classify_message` + `_llm_classify`): keyword/regex rules
   pick one intent — `study_plan`, `explain_topic`, `generate_quiz`,
   `evaluate_answer`, `clarify` (ambiguous/incomplete), `greeting`, or
   `unknown`. If the rules cannot decide the intent (and only then),
   one constrained LLM call routes the message instead; the response
   says which router decided (`"router": "keyword"` or `"llm"`).
   A repeated message in the same session context reuses a cached
   LLM decision instead of calling again. If the message asks for
   something but names no topic and the session has no topic either,
   the intent is `clarify`.
2. **Tool** (one node per intent, `tools.py`): `study_plan` (day-by-day
   plan with topics, activities and review slots), `explain_topic`
   (definition, key points, example, common mistake), `generate_quiz`
   (3 multiple-choice questions from a built-in bank keyed by topic —
   10 topics now have full banks — with a generic fallback bank for
   unknown topics), `evaluate_answer` (grades the answer to the
   current quiz question, gives feedback, and shows the next question
   or a score summary). Letter/number answers are graded
   deterministically; a free-text answer is graded by one LLM call
   when a key is present, and without a key the question is not
   consumed — the student is asked for a letter instead.
3. **Session state** (graph state, SQLite checkpointer keyed by
   `session_id`): last ~10 history turns, current plan, current quiz
   (questions, current index, score), last tool used, last topic,
   pending clarification. A quiz request with no topic reuses the
   plan's topic from the session. Sessions expire after 24 h with
   no turns.
4. **Trace**: every response includes a `trace` list — one entry per
   step, `{"step": n, "action": ..., "reason": ...}` — so you can see
   why each action was chosen. `MAX_STEPS = 6` caps the work per
   request; if the workflow would exceed it, steps are dropped and the
   agent stops instead of looping.
5. **LLM enrichment and grounding**: only for `explain_topic` and
   `generate_quiz` content, only when a key is present. Before the
   LLM call, `retrieve_note` looks for a source note for the topic
   (topic-keyed lookup first, then content-token matching — so
   "the Calvin cycle" finds the photosynthesis note). With a note,
   the prompt includes it and forbids facts beyond it; without
   one, the content comes from the model's memory and the response
   says so (`"grounded": false`, `"source": null`). I try one LLM
   call; on any failure or invalid JSON I retry once, then fall back
   to the deterministic template/bank. The response labels the mode
   honestly — `"llm"` or `"rule-based-fallback"` — and never claims
   LLM when the fallback was used. A generated quiz is verified by
   a second LLM call that re-answers its own questions from the
   same note; questions that fail are dropped (and if all fail, the
   bank is used). A generated explanation is verified by a second
   LLM call that checks each of its sentences against the same
   note and drops anything the note does not support (if a core
   part is dropped, the template is used instead; if the check
   itself fails, the explanation is kept unverified). A verified
   explanation is cached per topic, so a repeat costs no LLM call.
   Verification calls use a 2 s throttle (same as the router);
   generation calls keep the 7 s throttle. The same
   one-call-then-fallback shape is used for the LLM router, which
   only runs when the keyword rules cannot decide the intent.
6. **Ambiguous/incomplete**: "help me study" or "make a quiz" with no
   topic gets a clarifying question listing what is needed, and the
   pending clarification is stored in the session, so the next message
   ("photosynthesis") completes it.
7. **Tool errors**: a tool that fails is retried once, then the agent
   returns a graceful error message (what failed, what the student can
   do next) instead of crashing or looping. For tests, a message can
   contain the literal token `[force-tool-error]` (documented test
   hook, stripped from the user-visible message) to force the selected
   tool to fail on both attempts.

## Files in this folder

| File | What it is |
|---|---|
| `app.py` | `/agent` router (`POST /agent/chat`) |
| `agent.py` | LangGraph graph (route node, one node per action, finalize), keyword router first, LLM router as fallback with cache, session state in the checkpointer, trace, max-steps guard, LLM enrichment with retry-then-fallback, quiz verification, free-text grading, grounding via source notes, explanation verification and explanation cache |
| `retrieval.py` | Grounding retrieval: topic-keyed lookup plus token matching over the source notes |
| `source_notes/` | One hand-written factual note per bank topic (10 files) — the grounding source for LLM content |
| `sessions/` | SQLite checkpointer file (gitignored) — created on first run |
| `tools.py` | The four tools + question/explanation banks + topic/day/level extraction |
| `llm.py` | OpenAI-compatible LLM client (temp 0, timeouts, retries, 7 s throttle; router calls may pass a 2 s throttle). Endpoint / model / key resolve in `resolve_llm_config`: custom `LLM_BASE_URL`, else `OPENAI_API_KEY` (OpenAI defaults), else `LLM_API_KEY` (Gemini defaults) — no key means labelled fallback mode |
| `logging_config.py` | Trace id, per-stage latency logging — identical copy of Problem 5's |
| `run.py` | Standalone server (this problem only) |
| `evaluation.md` | Live evaluation results (LLM re-run, 2026-12-02) |
| `tests/test_problem3.py` | Tests — run: `pytest -q` from this folder, or from the repo root: `pytest problem3_agent/tests/test_problem3.py -q` |

## Results (verified 2026-12-02, `evaluation.md`)

- **Routing: 16/16** on the intent test set (all six intents + greeting/unknown), re-verified live with a key.
- **Paraphrase probes: 10/10 with the LLM router** (keyword baseline 6/10), **plus 10/10 on a second probe set** (keyword baseline 5/10). The previous round's one miss — "I'm stuck on my homework about the water cycle" — is fixed (keyword "stuck on" now routes it). Gibberish ("asdfqwer") and off-topic ("tell me a joke") both stay `unknown` through the LLM router.
- **LLM content (live):** explanations and quizzes generated for any topic; quiz evaluation right/wrong graded correctly. Generated quizzes are verified by a second LLM call: 9/9 questions verified live, 0 dropped. **Grounding (live):** "Explain mitosis" → `grounded=true, source=mitosis`, definition straight from the note; a water-cycle quiz → `grounded=true, source=water cycle`, `verified=3, dropped=0`, all three questions about the cycle's stages; "Explain quantum physics" → `grounded=false, source=null` (no note covers it).
- **Free-text grading (live):** "in the chloroplast" graded correct, "oxygen" graded incorrect; without a key the question is not consumed and the student is asked for a letter.
- **LangGraph + persistence (live):** the graph runs the same routing/tools; a session created in one process was read back by a fresh process, and sessions expire after 24 h with no turns.
- **Scenario 1** (plan → quiz): plan produced, quiz topic matches the plan topic, state carried across turns. Correct.
- **Scenario 2** (ambiguous → clarification → completion): clarifying question, then "photosynthesis" produced the plan. Correct.
- **Scenario 3** (forced tool error): retry, then a graceful error in 5 steps (≤ 6), no crash, session still works afterwards. Correct.
- **Quiz evaluation**: a right answer ("b") graded correct with score 1; a wrong answer ("a") graded incorrect with the correct answer shown, score unchanged. Correct.
- **Tests: 72 passed, 6 skipped** without a key; the live suite
  with a key was **not re-run this round** — the shared key's
  500/day free-tier quota was exhausted before it could start
  (see `evaluation.md`). See `evaluation.md`.
- **Explanation verification (round 4):** a generated explanation
  is now checked sentence by sentence against its source note and
  unsupported sentences are dropped (stubbed tests pin the drop,
  the core-drop fallback and the keep-on-verification-failure;
  the live false-positive rate is still unmeasured — one live
  `llm_verify_dropped_core` during the quota storm, cause
  unresolved). A verified explanation is cached per topic, so a
  repeat costs no LLM call (wiring pinned by stubbed test; live
  proof still owed).
- **Speed (round 4):** parallel quiz verification was measured
  and rejected (the check is already one call; splitting it
  saves ~0 s at 3× quota); a 2 s generation throttle was tried
  and rejected as unproven (no clean run — quota storm). Quiz
  turns stay ~13–15 s, explain turns ~7–9 s; the cache is the
  one shipped gain.

## Limitations

- The LLM router is a fallback, not a guarantee: paraphrase probes
  are 10/10 and 10/10 on two small sets, but routing quality still
  depends on the model, and 20/20 is a measurement on these sets,
  not a general guarantee. Without a key the keyword-only limits
  apply — the mitosis example routes to `unknown` without one
  (mitosis is now a known topic, so a bare "mitosis" is `clarify`).
- Grounding covers only the 10 bank topics: a topic with no
  source note is still ungrounded — labelled (`grounded=false`),
  not hidden — and the notes are hand-written, not copied from a
  textbook, so a wrong note would ground wrong content.
  Explanations are now verified against the note after
  generation, but the checker is the same model, so a fact it
  consistently believes is still not caught — and its
  false-positive rate is unmeasured live (see `evaluation.md`).
- The quiz bank is small and topic-limited in fallback mode: full
  question banks for 10 topics now (photosynthesis, gravity,
  algebra, fractions, evolution, cells, mitosis, water cycle,
  periodic table, chemistry); any other topic gets the generic
  study-method bank. With a key the LLM generates a real quiz for
  any topic.
- Content turns are still slow: router-only turns are 1–2 s, but an
  explain turn costs ~7–9 s and an LLM quiz turn ~13–15 s
  (generation + verification, each throttled 7 s).
  That is the throttle, not the model (raw model time is ~1–2 s
  per call) — and verification adds one LLM call per explain
  turn, a quota cost as well as a latency cost. The explanation
  cache makes repeats cost no call at all.

*AI assistance disclosure: I used AI assistance tools as a helper for scaffolding code and drafting documentation; I reviewed and edited everything myself, ran the code and evaluations myself, and rewrote the docs in my own words.*
