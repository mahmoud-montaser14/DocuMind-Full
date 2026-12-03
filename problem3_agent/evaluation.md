# Problem 3 — Evaluation report

**Mode: LLM — re-run 2026-12-02 with a real key
(gemini-3.5-flash-lite), third round.** The remaining open flaw
from the previous round — LLM content not fact-checked — was
fixed by grounding: explanations and quizzes are now generated
FROM a retrieved source note instead of from the model's memory
(see `docs/decisions.md`, decision 23). The fallback results from
2026-11-30 are kept in the scenario sections below where the
behaviour is identical — routing, tools, session state and traces
are the same either way; only the content of explanations/quizzes
and the paraphrase routing changed.

- **Run:** 2026-12-02, live FastAPI app (TestClient) via
  `~/p2-tools/measure_p3_live.py` (+ `p3-live-extra-checks.py` for
  the 2 answer routing cases and a mitosis quiz), results in
  `~/p2-tools/p3-live-results.json` and `p3-live-extra.json`.
  **Probes 10/10, extra probes 10/10, routing 16/16, scenarios
  3/3, quiz evaluation 2/2 (letters) + 2/2 (free text), grounding
  verified live (mitosis explanation and water-cycle quiz
  grounded, quantum-physics explanation ungrounded).**
- **Tests:** `pytest problem3_agent/tests/test_problem3.py -q` →
  **68 passed, 5 skipped** without a key (the 5 skipped tests need
  a real key); **73 passed** with a key (220.49 s).

## Round 4 — post-generation verification for explanations, and speed (2026-12-02)

Two fixes, measured live where the quota allowed — and the live
run was cut short by the shared key's daily quota (see below), so
the live suite was **not** re-run this round and the numbers that
need a key are partial.

### Explanation verification (new)

Explanations now get the same treatment quizzes already had: a
post-generation check against the retrieved source note.
`_verify_explanation` (`agent.py`) splits the generated
explanation into sentences (definition, each key point, example,
common mistake) and asks the LLM once — one call for all
sentences, no hint of which are suspect — whether each is
supported by the note. A rewording of a note fact counts as
supported; a sentence that adds a fact not in the note, or
contradicts it, is unsupported and is dropped (a key point that
loses all its sentences is dropped too). If the definition, the
key points, the example or the common mistake ends up empty, the
generation is not trusted and the deterministic template is used
instead (same shape as the quiz rule: all questions dropped →
bank). If the verification call itself fails, the generated
explanation is kept unverified — a verification outage must not
take the explanation away. The explanation reports `verified`
(bool) and `dropped` (count); the trace carries
`llm_verify_explain`, `llm_verify_dropped_core` or
`llm_verify_failed`. Topics with no note are not verified
(`verified=false`, `dropped=0`) — there is nothing to check
against, and the honest ungrounded label stays.

- **Stubbed tests pin the behaviour:**
  `test_llm_explain_verification_drops_unsupported` (a planted
  "Mitosis produces four daughter cells" key point is dropped,
  `verified=true, dropped=1`, the rest kept),
  `test_llm_explain_verification_definition_dropped_falls_back`
  (definition flagged → template, `mode=rule-based-fallback`,
  `llm_verify_dropped_core`),
  `test_llm_explain_verification_failure_keeps_explanation`
  (garbage verification twice → kept unverified,
  `verified=false`, `llm_verify_failed`),
  `test_llm_explain_ungrounded_no_note` (no note → no
  verification call at all). The grounded stubbed test now also
  asserts `verified=true, dropped=0` and the `llm_verify_explain`
  trace step.
- **Live (partial, quota storm — see below):** the first cold
  mitosis explanation verified-failed (the verification call
  hit 429s, explanation kept unverified); a repeat mitosis turn
  hit `llm_verify_dropped_core` and fell back to the template.
  That second case is **unresolved**: it may be a genuine
  false positive (the checker flagging a real sentence) or a
  degraded verification response during the quota storm — the
  generated explanation is lost to the fallback, so the flagged
  sentence is unknown. The planted-sentence live test that
  would settle it (`~/p2-tools/measure_p3_verify_live.py`: a
  planted contradiction, a planted off-note fact, and two
  genuine explanations, all checked live) could **not** run —
  the quota was already gone. It is ready to run once the quota
  resets; until then the false-positive rate of the checker is
  unmeasured live. The design degrades gracefully either way: a
  false positive costs the richer LLM explanation (the template
  is used, correctly and honestly labelled), never a wrong
  answer.
- **Honest limit (unchanged in kind):** the same model checks
  itself, so a fact it consistently believes is still not
  caught — the check catches slips and off-note additions, not
  every factual error. Grounding is the real fix for that.

### Speed (measured, mostly rejected)

Baseline, live, fresh process (`~/p2-tools/measure_p3_r4.py`,
2026-12-02 12:27, before the changes): explain mitosis 2.9 s
(first call, no throttle wait) / 6.4 s repeat, explain
photosynthesis 6.8 s, quiz water cycle 14.0 s, quiz
photosynthesis 13.5 s, explain quantum physics 7.5 s. Raw model
time, throttle off (`~/p2-tools/measure_p3_raw_llm.py`): a
router-style call 0.8–1.4 s, an explain generation 1.6–1.7 s, a
3-question verification 0.9–1.6 s — the 7 s throttle, not the
model, is the latency.

- **Parallel quiz verification — REJECTED.**
  `_verify_quiz` is already *one* call answering all 3 questions
  (~1 s of model time), not 3 sequential calls, so there was
  nothing sequential to parallelise. Measured anyway
  (`~/p2-tools/measure_p3_parallel_verify.py`, 2 trials): single
  call 11.89 s / 5.82 s vs 3 parallel per-question calls 13.48 s
  / 2.57 s. Trial 1 parallel was *slower*; trial 2 parallel was
  faster only because it bypassed the throttle
  (`min_interval=0.01`) while the single call paid it. Splitting
  one ~1 s call into three ~1 s calls saves ~0 s at 3× the quota
  and needs the throttle bypassed — not shipped.
- **Explanation cache — shipped.** A verified LLM explanation
  is cached per (canonical topic, note key), capped at 50
  entries, cleared with the sessions; a repeat costs no LLM
  call (trace `llm_explain_cached`). Only grounded explanations
  that passed verification are cached — unverified or
  ungrounded ones are generated fresh. Wiring pinned by
  `test_explain_cache_reuses_verified_explanation` (the
  generation prompt is seen exactly once across two identical
  turns) and a live test `test_explain_cache_live`. **Live
  proof is still owed:** the cache-hit turn needs a successful
  first turn, and the quota died before one completed — the
  after-run's repeat mitosis turn was *not* a cache hit (turn 1
  was unverified, so nothing was cached). Expected repeat
  latency is ~0.1 s (no LLM call), unmeasured live.
- **Throttle — generation reduction REJECTED as unproven.**
  The after-run (`~/p2-tools/p3-r4-after.json`, 12:33–12:40)
  ran with generation and verification at a 2 s throttle: turns
  took 33–99 s with two `llm_fallback`s and an
  `llm_verify_failed`, all 429s. The 429s were **not** the
  throttle: a lone probe call fails the same way, and the API
  answer is a daily-quota exhaustion — `generate_content
  requests per day limit exceeded on Free Tier`, limit 500 for
  `gemini-3.5-flash-lite`, retry in ~19 h (checked 12:52). The
  shared key's 500/day budget was burned through by the
  multi-problem round's live runs; the baseline at 12:27 worked
  and the quota died between ~12:31 and ~12:33. Because no
  clean run with a 2 s generation throttle exists, generation
  stays at the known-good 7 s default. Verification calls
  (quiz + explanation) keep the 2 s throttle: they are the same
  shape as the router's calls (one small JSON answer, ~1 s of
  model time), and the router has run at 2 s through every live
  suite without rate limiting — but that, too, has no clean
  live measurement this round, and is flagged as such.
- **After-run latencies are not before/after numbers.** With
  the quota gone, no honest before/after latency comparison
  exists for this round: quiz turns were 13.5–14.0 s before;
  the after-run's 35 s quiz turn is a 429-backoff artefact, not
  a measurement. Expected (from throttle arithmetic + ~1.5 s
  model time per call, **not** measured live): quiz ≈ 9–10 s
  (7 s generation window + 2 s verification window), explain
  cold ≈ 9 s (was ~7 s — the verification call is the honest
  cost), explain repeat ≈ 0.1 s (cache). Re-measure once the
  quota resets (~08:05 EET 2026-12-03). Update 2026-12-03 08:21
  EET: the re-run was blocked — the Problem 1 probe 429'd on its
  first call, so the quota had not reset and the Problem 3 live
  suite + verification measurement were not attempted (same
  shared quota); still owed, see decision 34.

### Tests (this round)

- **No key:** `pytest problem3_agent/tests/test_problem3.py -q` →
  **72 passed, 6 skipped** (was 68 + 5: 4 new stubbed tests for
  verification + cache, 1 new live test for the cache).
- **With a key: not run** — the live suite needs ~40 LLM calls
  and the daily quota (500/day, shared key) was exhausted
  before it could start. Re-run with
  `~/p2-tools/run_p3_pytest_live.py` after the reset.

## LLM router (fixed, 2026-12-02)

The deterministic router was the known weakness: paraphrases
outside its patterns misrouted. The fix is an LLM router used
**only** when the keyword rules cannot decide the intent —
`unknown`, or `clarify` where the rules found a topic but no
intent. One constrained call (temperature 0, JSON
`{"intent", "topic"}`), one retry on failure or invalid JSON, and
the keyword result is kept on any failure. It never runs when the
rules already decided, and never when a clarification is only
missing a topic ("make a quiz") — the LLM must not invent a topic.
The response carries a `router` field (`keyword` or `llm`) and
the trace carries an `llm_router` step, so every routed turn shows
who decided. Cost: one LLM call per undecidable message only —
the 16 routing cases cost 2 calls (the two `unknown` cases).

Two improvements landed in this round:

- **Keyword patterns for the discovered paraphrases** ("go over",
  "stuck on", "practice on", "test my", "get ready for") — these
  fix the fallback too, with no LLM needed. Only patterns with a
  clean, extractable topic were added: "mixing up", "confused
  about" and "difference between" were deliberately NOT added,
  because they match intent without a topic the keyword extractor
  can find — adding them would have turned the mitosis probes
  from LLM-routed into `clarify` (a regression). The keyword
  baseline rose from 3/10 to **6/10** (main probes) and **5/10**
  (extra probes).
- **Few-shot examples in the router prompt** (3 examples, all
  different messages from the probes — a "stuck on homework"
  pattern example, a nucleus/nucleolus comparison, a history exam
  plan, and gibberish → unknown). The prompt also states the
  general rule that a student stuck on homework about a topic
  usually wants an explanation of it.

**Paraphrase probes — keyword baseline 6/10, LLM router 10/10
(live, 2026-12-02):**

| Message | Expected | Keyword | LLM router |
|---|---|---|---|
| I keep mixing up mitosis and meiosis, can you sort me out? | explain_topic | unknown | ✅ explain_topic (topic "mitosis and meiosis") |
| I'm confused about the difference between mitosis and meiosis | explain_topic | unknown | ✅ explain_topic |
| Could you go over gravity for me? I don't get it | explain_topic | ✅ explain_topic | keyword (no LLM call) |
| I have a biology test on Friday and I haven't started | study_plan | unknown | ✅ study_plan (topic "biology") |
| Quiz me on something about cells | generate_quiz | ✅ generate_quiz | keyword (no LLM call) |
| Give me some practice on fractions | generate_quiz | ✅ generate_quiz | keyword (no LLM call) |
| I want to test myself on evolution | generate_quiz | ✅ generate_quiz | keyword (no LLM call) |
| mitosis | clarify | unknown | ✅ clarify (topic "mitosis") |
| Can you help me prepare for my algebra exam? | study_plan | ✅ study_plan | keyword (no LLM call) |
| I'm stuck on my homework about the water cycle | explain_topic | ✅ explain_topic | keyword (no LLM call) |

The previous round's one miss is fixed: "I'm stuck on my
homework about the water cycle" now routes by keyword ("stuck
on" + topic "water cycle"), and the LLM explanation for it is
real content, not a clarification question.

**Extra probes — keyword baseline 5/10, LLM router 10/10
(live, 2026-12-02):** a second set of 10 paraphrases, none used
as few-shot examples, measured by the live script but not in the
suite's live test (to keep the suite's live run bounded).

| Message | Expected | Keyword | LLM router |
|---|---|---|---|
| Can you sort out the difference between a plant cell and an animal cell? | explain_topic | unknown | ✅ explain_topic |
| I don't understand how fractions work | explain_topic | clarify | ✅ explain_topic |
| Help me get ready for the chemistry exam | study_plan | ✅ study_plan | keyword |
| Test my knowledge of gravity | generate_quiz | ✅ generate_quiz | keyword |
| What's the plan for revising evolution this week? | study_plan | ✅ study_plan | keyword |
| Explain the water cycle to me like I'm five | explain_topic | ✅ explain_topic | keyword |
| I need help with my algebra homework | explain_topic | clarify | ✅ explain_topic |
| Give me a 5-day plan for cells | study_plan | ✅ study_plan | keyword |
| What happens during the Calvin cycle? | explain_topic | unknown | ✅ explain_topic |
| Make me some questions about the water cycle | generate_quiz | clarify | ✅ generate_quiz |

The two gibberish/off-topic controls ("asdfqwer", "tell me a
joke") both stayed `unknown` through the LLM router — it does
not invent an intent for a message with none (pinned by
`test_llm_router_keeps_unknown`; invalid router JSON twice keeps
the keyword result, pinned by
`test_llm_router_invalid_json_keeps_unknown`). An LLM router
answer naming an intent that needs a topic but no topic (and no
session topic) downgrades to `clarify` instead of running a tool
on an empty topic (pinned by
`test_llm_router_no_topic_downgrades_to_clarify`); and a message
the keyword rules decide never touches the LLM router (pinned by
`test_keyword_router_never_calls_llm`). A repeated message in the
same session context reuses the cached LLM decision instead of
calling again (pinned by
`test_llm_router_cache_reuses_decision`; the cache is keyed by
message + last topic + quiz state, capped at 200 entries).

## LangGraph graph and session persistence (new, 2026-12-02)

The workflow is now a real LangGraph graph (`agent.py`):
a `route` node (pending-clarification completion, keyword rules,
LLM router with cache), conditional edges on the intent to one
node per action (`greet`, `unknown_reply`, `clarify_reply`,
`do_study_plan`, `do_explain`, `do_quiz`, `do_grade`), and a
`finalize` node that appends the turn to history and stamps the
session. The graph's state IS the session, persisted by a SQLite
checkpointer (`SqliteSaver`, `problem3_agent/sessions/`, gitignored)
after every turn, keyed by session id as the thread id.

- **Persistence verified across processes:** a plan created in
  one process was read back by a fresh process
  (`current_plan.topic == "photosynthesis"`, history intact).
  The live run also reads the session back from the checkpointer
  after scenario 1 (plan + quiz topics, 2 history turns).
- **Expiry:** a session with no turn for 24 h is treated as
  expired — `get_session` returns a fresh session, and the next
  message deletes the old checkpoint and starts fresh (pinned by
  `test_session_survives_restart_and_expires`, which moves the
  clock 25 h forward).
- **Tests:** `clear_sessions()` (the autouse fixture) wipes the
  checkpoint file and recompiles the graph, so every test still
  starts from a clean store; the full suite passes unchanged
  (68 passed, 5 skipped without a key).
- **Honest cost:** the graph adds the `langgraph` +
  `langgraph-checkpoint-sqlite` dependencies, and the no-key suite
  now takes ~36 s (was < 1 s) because the fixture rebuilds the
  checkpointer per test. The SQLite connection is opened with
  `check_same_thread=False`; turns are sequential per session in
  practice, but concurrent writes from two threads are not
  protected.

## Grounding: LLM content generated from a source note (new, 2026-12-02)

The open flaw from the last round was that LLM content was not
fact-checked: the quiz verification catches slips, but the same
model checking itself cannot catch a fact it consistently
believes, and explanations had no check at all. The fix is
grounding — the same idea as Problem 1's RAG (answer from a
source, not from memory), implemented independently in this
folder: `source_notes/` holds one hand-written factual note per
bank topic (10 files, each consistent with that topic's quiz
bank and explanation template), and `retrieval.py` finds the
note for a topic by topic-keyed lookup first ("mitosis and
meiosis" → mitosis), then by content-token matching ("the Calvin
cycle" → photosynthesis, which covers it). The explain and quiz
nodes retrieve the note before the LLM call; when one exists the
prompt includes it and forbids facts beyond it, and the response
reports `"grounded": true` with the note's key; when none exists
the content comes from the model's memory and the response says
so (`"grounded": false`, `"source": null`). The trace carries an
`llm_grounded` or `llm_ungrounded` step. The quiz verification
call re-answers from the same note, so a question whose key
contradicts the note is dropped too. The fallback template/bank
has its own (consistent) facts and is never claimed to come from
a note — the grounding trace step is only added on the LLM path.

- **Live:** "Explain mitosis to me" → `mode=llm`,
  `grounded=true, source=mitosis`, definition "Mitosis is the
  division of one body cell into two genetically identical
  daughter cells with the same number of chromosomes as the
  parent cell" — the note's wording, not the model's. "Give me a
  quiz on the water cycle" → `mode=llm`, `grounded=true,
  source=water cycle`, `verified=3, dropped=0`, all three
  questions about the cycle's own stages (evaporation, plants
  giving off water vapour, precipitation). "Explain photosynthesis"
  → `grounded=true, source=photosynthesis`, definition matching
  the note. "Explain quantum physics to me" → `mode=llm`,
  `grounded=false, source=null` — honestly ungrounded, because
  no note covers it.
- **Stubbed tests pin the behaviour:**
  `test_retrieval_finds_notes` (keyed lookup, token match, no
  match), `test_llm_explain_grounded_stubbed` (note in the prompt,
  `grounded=true, source=mitosis`, `llm_grounded` trace),
  `test_llm_explain_ungrounded_no_note` (`grounded=false`,
  `llm_ungrounded`), `test_llm_quiz_grounded_stubbed` (note in
  both the generation and the verification prompts,
  `grounded=true`, `verified=3`), `test_llm_quiz_ungrounded_no_note`.
- **Live tests pin it too:** `test_grounded_explain_live`
  (mitosis definition contains "identical") and
  `test_grounded_quiz_live` (water-cycle quiz grounded, 3/3
  verified, a question about evaporation/condensation/
  precipitation).
- **Honest limit:** the notes cover only the 10 bank topics —
  any other topic is still ungrounded (labelled, not hidden).
  The notes are hand-written by me, not copied from a textbook,
  so a wrong note would ground wrong content; the notes and the
  banks were written to agree, and the live runs above check
  the wording matches. Explanations are grounded at generation
  time only — there is no post-generation check on free text
  (a claim-extraction check would be the next step, not built).

## Quiz verification (new, 2026-12-02)

An LLM-generated quiz is now verified before it reaches the
student: one extra LLM call asks the model to answer its own
three questions independently (no hint of the stored answers),
and any question whose stored correct answer disagrees with the
fresh answer is dropped. The quiz reports `verified` (kept) and
`dropped` counts, and the trace carries an `llm_verify` step.

- **Live:** 3 LLM quizzes (photosynthesis ×2, mitosis ×1) →
  **9/9 questions verified, 0 dropped.** No false drops on
  topics the model knows well.
- **Stubbed tests pin the behaviour:**
  `test_llm_quiz_verification_drops_wrong_answer` (a question
  whose key disagrees is dropped, `verified=2, dropped=1`),
  `test_llm_quiz_verification_all_dropped_falls_back` (every
  question fails → the deterministic bank is used instead),
  `test_llm_quiz_verification_failure_keeps_quiz` (the
  verification call itself fails → the generated quiz is kept
  unverified; a verification outage must not take the quiz away).
- **Honest limit:** the same model checks itself, so it cannot
  catch a fact it consistently believes — the verification
  catches slips and mismatched keys, not all factual errors.
  Grounding (above) is the real fix for that: the quiz is now
  generated from a note and re-answered from the same note, so
  a key that contradicts the note is dropped. What grounding
  does not cover is a topic with no note, or a wrong note.

## Free-text answer grading (new, 2026-12-02)

While a quiz is active, a message with no other intent is now
graded as a free-text answer instead of being marked wrong for
wording: one LLM call (`_llm_grade`, temperature 0, JSON
`{"correct", "feedback"}`) grades it against the correct option,
and the result updates score/index/summary exactly like the
letter grader (shared `_finish_grading` helper). The letter path
is unchanged — fast, free, deterministic.

- **Live:** bank quiz, "in the chloroplast" → correct, score 1;
  "oxygen" → incorrect, score stays 1 (pinned live by
  `test_free_text_grade_live`). The live script's free-text
  check on an LLM quiz: correct option text → correct, wrong
  option text → incorrect, both scores right.
- **No key:** a free-text answer does NOT consume the question —
  the student is asked for a letter and the quiz state is
  untouched (pinned by
  `test_free_text_grade_without_key_asks_for_letter`).
- **Stubbed:** `test_free_text_grade_stubbed` (right scores,
  wrong does not, correct answer shown) and
  `test_free_text_answer_routed_to_evaluate` (strong intents
  still win over grading during a quiz).

## Router latency (fixed, 2026-12-02)

The ~7 s per turn was mostly the LLM client's shared 7 s
throttle, not the model. Router calls now pass a 2 s throttle
(`min_interval=2.0` in `llm.chat`, threaded through `_llm_json`),
and the exact-match cache removes repeat calls entirely.
Content calls keep the 7 s throttle.

- **Live, router-only turns:** "I have a biology test on Friday"
  **1.1 s**, bare "mitosis" **1.7 s** (was ~7 s).
- **Content turns are still ~7–9 s** (explain 7.0–9.0 s; quiz
  turns 13–15 s because generation + verification are two 7 s
  calls). That is the throttle, not the model, and it is
  unchanged by design — the free-tier quota is the binding
  constraint.

## Scenario 1 — study plan, then quiz (multi-step, state carried)

Turn 1 — student: "Make a study plan for photosynthesis over 3 days"

| Step | Action | Reason |
|---|---|---|
| 1 | `router` | intent=study_plan: message contains a study-plan keyword and a topic (from the message or the session) (deterministic rule, not the LLM) |
| 2 | `study_plan` | router selected study_plan for topic 'photosynthesis' (3 days, beginner level) |

Outcome: ✅ correct. A 3-day plan for photosynthesis was returned
(Day 1: what photosynthesis is; Day 2: light-dependent reactions and
chlorophyll; Day 3: the Calvin cycle, with a mixed practice set and a
from-memory summary), `mode=rule-based-fallback`, 2 steps.

Turn 2 — student: "Now give me a quiz on photosynthesis"

| Step | Action | Reason |
|---|---|---|
| 1 | `router` | intent=generate_quiz: message contains a quiz keyword and a topic (from the message or the session) (deterministic rule, not the LLM) |
| 2 | `generate_quiz` | router selected generate_quiz for topic 'photosynthesis' |

Outcome: ✅ correct. A 3-question quiz on photosynthesis was returned
(Q1: where photosynthesis takes place — chloroplast), and the quiz
topic matches the plan topic (`photosynthesis` == `photosynthesis`).
The session still holds both the plan and the quiz, `last_topic` is
`photosynthesis`, and the history has 4 entries (2 user + 2 assistant).
A quiz request with no topic also works: after a photosynthesis plan,
"Give me a quiz" produced a photosynthesis quiz from session state
(pinned by `test_scenario1_quiz_without_topic_uses_plan_topic`).
One real bug was found after the first evaluation, in a live
standalone check: "Now give me a quiz on it" extracted "on it" as
the topic instead of reusing the session topic. The extractor now
strips a leading preposition and rejects bare pronouns, pinned by
`test_scenario1_quiz_on_it_uses_plan_topic`, and the same live check
now returns a photosynthesis quiz.
**Live re-run 2026-12-02 (with a key):** turn 1 unchanged
(`study_plan`, `rule-based-fallback`, 2 steps); turn 2 now
`generate_quiz`, `mode=llm`, `bank=llm`, `verified=3, dropped=0`,
3 steps — the quiz is generated for the topic instead of taken
from the bank, and verified before delivery.

## Scenario 2 — ambiguous, then clarification, then completion

Turn 1 — student: "help me study"

| Step | Action | Reason |
|---|---|---|
| 1 | `router` | intent=clarify: message asks for a study plan but names no topic (deterministic rule, not the LLM) |
| 2 | `clarify` | intent or topic is missing, so I ask what is needed instead of guessing |

Outcome: ✅ correct. Reply: "Sure — a study plan for what topic, and
over how many days? For example: 'photosynthesis, 3 days'." The
pending clarification (`intent=study_plan`, `missing=["topic"]`) was
stored in the session.

Turn 2 — student: "photosynthesis"

| Step | Action | Reason |
|---|---|---|
| 1 | `router` | pending clarification completed: the student supplied the missing topic 'photosynthesis' for the pending study_plan (deterministic rule, not the LLM) |
| 2 | `study_plan` | router selected study_plan for topic 'photosynthesis' (3 days, beginner level) |

Outcome: ✅ correct. The 3-day photosynthesis plan was produced and
the pending clarification was cleared. The same flow works for quizzes:
"make a quiz" → clarifying question → "algebra" → an algebra quiz
(pinned by `test_scenario2_quiz_clarification`).

## Scenario 3 — forced tool error, retry, graceful error

Turn 1 — student: "Make a study plan for photosynthesis over 3 days [force-tool-error]"

| Step | Action | Reason |
|---|---|---|
| 1 | `router` | intent=study_plan: message contains a study-plan keyword and a topic (from the message or the session) (deterministic rule, not the LLM) |
| 2 | `study_plan` | router selected study_plan for topic 'photosynthesis' (3 days, beginner level) |
| 3 | `study_plan_failed` | attempt 1 of study_plan raised RuntimeError; retrying once |
| 4 | `study_plan_failed` | attempt 2 of study_plan raised RuntimeError; no retries left |
| 5 | `graceful_error` | the tool failed even after one retry, so I stop instead of looping and tell the student what to do |

Outcome: ✅ correct. HTTP 200 with a graceful error ("Sorry — something
went wrong while I was working on that (study_plan failed after 1 retry:
forced test error in study_plan). Nothing was lost: your session is still
here. Please try again, or rephrase your request…"), **5 steps ≤
MAX_STEPS (6)**, no exception, no infinite loop. The `[force-tool-error]`
token was stripped from the user-visible message. A follow-up turn
without the token produced the plan normally, so the session was not
poisoned by the failure.

## Routing accuracy — 16/16 (re-verified live, 2026-12-02)

| Message | Expected | Got |
|---|---|---|
| Make a study plan for photosynthesis over 3 days | study_plan | ✅ study_plan |
| I need a schedule to revise algebra in 5 days | study_plan | ✅ study_plan |
| Explain photosynthesis to me | explain_topic | ✅ explain_topic |
| What is gravity? | explain_topic | ✅ explain_topic |
| Give me a quiz on photosynthesis | generate_quiz | ✅ generate_quiz |
| Test me on algebra | generate_quiz | ✅ generate_quiz |
| help me study | clarify | ✅ clarify |
| make a quiz | clarify | ✅ clarify |
| hello | greeting | ✅ greeting |
| hi there | greeting | ✅ greeting |
| asdfqwer | unknown | ✅ unknown (via the LLM router — it confirmed unknown) |
| tell me a joke | unknown | ✅ unknown (via the LLM router — it confirmed unknown) |
| photosynthesis | clarify | ✅ clarify |
| explain | clarify | ✅ clarify |
| B (quiz active) | evaluate_answer | ✅ evaluate_answer |
| My answer is C (quiz active) | evaluate_answer | ✅ evaluate_answer |

**16/16 correct, live with a key.** The two `unknown` cases are
the only ones that reach the LLM router, and it confirms `unknown`
instead of inventing an intent. "Give me a quiz" with no topic but
a photosynthesis plan in the session also routes to `generate_quiz`
with the session topic (not counted in the 16 — it is a session
test, not a routing test).

## Quiz evaluation correctness — 2/2 (letters) + 2/2 (free text)

Quiz on photosynthesis (Q1 correct answer B — chloroplast; Q2 correct
answer C — carbon dioxide):

| Student answer | Expected | Got |
|---|---|---|
| "b" to Q1 | correct, score 1, next question shown | ✅ correct=True, score=1, "Correct! Chloroplasts contain chlorophyll, the pigment that captures sunlight.", Q2 shown |
| "a" to Q2 | incorrect, score stays 1, correct answer shown | ✅ correct=False, score=1, "Not quite — you picked Oxygen. The correct answer is C) Carbon dioxide. Plants take in CO2 and use it in the Calvin cycle to build glucose." |

Free-text answers (live, bank quiz): "in the chloroplast" →
correct, score 1; "oxygen" → incorrect, score stays 1. On an LLM
quiz: the correct option's text → correct, a wrong option's text
→ incorrect. A full fractions quiz answered B, C, B finished with
the summary "Quiz finished: 3/3 correct on fractions" (pinned by
`test_evaluate_answer_finishes_quiz_with_summary`).

## LLM paths (exercised live, 2026-12-02, gemini-3.5-flash-lite)

- **Explanation content (live):** "Explain photosynthesis" →
  `mode=llm`, `grounded=true, source=photosynthesis`, a real
  explanation ("Photosynthesis is the process by which green
  plants, algae, and some bacteria use sunlight, water, and
  carbon dioxide to make glucose and release oxygen") — the
  note's wording. "Explain mitosis to me" → `grounded=true,
  source=mitosis`. "Explain quantum physics to me" →
  `grounded=false, source=null` (no note covers it).
- **Quiz content (live):** scenario 1 turn 2 → `mode=llm`,
  `bank=llm`, `grounded=true, source=photosynthesis`,
  `verified=3, dropped=0`, Q1 "Which of the following
  is the primary pigment used by plants to absorb light energy
  during photosynthesis?" (a real, topic-specific question, not
  the bank's chloroplast question). A water-cycle quiz live:
  `grounded=true, source=water cycle`, `verified=3, dropped=0`,
  all three questions about the cycle's stages. Quiz evaluation
  live: right answer graded correct (score 1), wrong answer
  graded incorrect (score stays 1). A mitosis quiz live:
  `mode=llm`, `bank=llm`, `verified=3, dropped=0`.
- **Router (live):** see "LLM router" above — 10/10 probes, 10/10
  extra probes, both unknown controls confirmed.
- Invalid LLM JSON is exercised with a monkeypatched client instead
  of a real key: the LLM returning garbage, and the LLM returning
  `{"questions": []}`, both fall back after one retry to the
  deterministic template/bank with `mode=rule-based-fallback` and a
  `llm_fallback` trace step (pinned by
  `test_invalid_llm_json_falls_back` and
  `test_invalid_llm_quiz_json_falls_back` — both pass). The mode is
  never claimed as `llm` when the fallback was used.
- To re-run with a real key: copy `.env.example` to `.env`, set
  `LLM_API_KEY`, and re-run the scenarios; only explanation/quiz
  *content* should change, not routing or traces.

## Banks (expanded, 2026-12-02)

Full banks now exist for **photosynthesis, gravity, algebra,
fractions, evolution, cells (cell biology), mitosis, water cycle,
periodic table and chemistry** — 10 topics, each with a 3-question
quiz bank, an explanation template, and plan sub-topics (the
plan sub-topics already covered water cycle, periodic table and
chemistry; the quiz banks and explanation templates were added
for them, plus everything for mitosis). Bank lookup is now
substring-based (`_bank_lookup`), so a freely-phrased topic like
"mitosis and meiosis" still finds the "mitosis" bank (pinned by
`test_banks_cover_new_topics`). Any topic outside the 10 still
gets the generic bank, which tests study method for the topic
rather than facts about it — honest, but much less useful than a
real question bank for that topic. With a key, the LLM generates
a real quiz for any topic instead (measured live: photosynthesis
and mitosis quizzes from the LLM, bank=llm).

## Standalone-server check (2026-11-30)

`python run.py` from inside `problem3_agent/`, then `curl`:

- `GET /health` → `{"status": "ok", "llm_available": false, "llm_model": "gemini-3.5-flash-lite"}`.
- `POST /agent/chat` (plan) → 200, `study_plan`, `rule-based-fallback`, 2 steps.
- `POST /agent/chat` (quiz, same session) → 200, `generate_quiz`, quiz topic `photosynthesis`.

## Failure / edge cases

- [x] Ambiguous message → clarifying question, pending clarification
  stored, next message completes it (Scenario 2).
- [x] Tool failure → one retry, then a graceful error, no crash, no
  loop, session intact (Scenario 3).
- [x] Invalid LLM JSON → one retry, then deterministic fallback,
  honestly labelled (monkeypatched tests above).
- [x] Repeated clarification ("help me study" three times in a row)
  → every response stays within `MAX_STEPS = 6` (pinned by
  `test_max_steps_guard_repeated_clarification`).
- [x] Two `session_id`s do not share state (pinned by
  `test_session_isolation`).
- [x] Answer with no active quiz → no crash; "b" alone is `unknown`,
  "my answer is b" is handled without grading a quiz that does not exist.
- [x] Unknown topic quiz → generic bank (3 study-method questions for
  the topic, labelled `bank=generic`), never invented facts about the
  topic (pinned by `test_quiz_unknown_topic_uses_generic_bank`).
- [x] Session survives a server restart (checkpointer) and expires
  after 24 h of no turns (pinned by
  `test_session_survives_restart_and_expires`).
- [x] LLM quiz verification drops a question whose key disagrees
  with the re-answer, falls back to the bank when all fail, and
  keeps the quiz unverified when verification itself fails
  (stubbed tests above).
- [x] LLM content is grounded in a source note when one exists
  for the topic (mitosis explanation, water-cycle quiz), and
  honestly labelled ungrounded when none exists (quantum physics)
  (stubbed + live tests above).

## Limitations (honest)

- **The LLM router is a fallback, not a guarantee.** It now
  scores 10/10 on the main probes and 10/10 on the extra set
  (keyword baselines 6/10 and 5/10), but routing quality still
  depends on the model, and a different model or a reworded
  prompt could move individual probes either way; the probe sets
  are small (10 + 10 messages), so 20/20 is a measurement on
  these sets, not a general guarantee.
- **Grounding covers only the 10 bank topics.** A topic with no
  source note is still ungrounded — labelled (`grounded=false`),
  not hidden — and the notes are hand-written by me, not copied
  from a textbook, so a wrong note would ground wrong content.
  Explanations are now verified post-generation against the note
  (round 4), but the checker is the same model, so a fact it
  consistently believes is still not caught — and its
  false-positive rate is unmeasured live (one live
  `llm_verify_dropped_core` on a genuine mitosis explanation
  during the quota storm, cause unresolved; the planted-sentence
  test is ready at `~/p2-tools/measure_p3_verify_live.py`).
  A false positive costs the richer explanation (the template is
  used instead), never a wrong answer.
- **Free-text grading depends on the LLM.** Without a key it
  cannot run at all (the question is not consumed and the
  student is asked for a letter instead); with a key the grader
  itself can be wrong, and its feedback is one short sentence.
- **Quiz bank is still topic-limited — in fallback only.** Ten
  topics now have full banks; any other topic gets the generic
  bank. With a key, the LLM generates a real quiz for any topic
  instead (measured live).
- **Content turns are still slow, and the round-4 speed work
  mostly did not ship.** Router-only turns are 1–2 s, but an
  explain turn costs ~7–9 s and an LLM quiz turn ~13–15 s
  (generation + verification, each throttled 7 s). That is the
  free-tier throttle, not the model (raw model time is ~1–2 s
  per call). Parallel quiz verification was measured and
  rejected (the verification is already one call; splitting it
  saves ~0 s at 3× quota); a 2 s generation throttle was tried
  and rejected as unproven (the live run coincided with the
  shared key's 500/day quota being exhausted); the explanation
  cache is the one shipped gain (repeats cost no call), still
  awaiting live proof. Expected, unmeasured: quiz ≈ 9–10 s,
  explain cold ≈ 9 s, explain repeat ≈ 0.1 s. Verification adds
  one LLM call per explain turn — a quota cost, not just a
  latency cost.
- **The checkpointer adds weight.** The no-key suite now takes
  ~36 s (was < 1 s) because the fixture rebuilds the checkpointer
  per test, and the SQLite connection is opened with
  `check_same_thread=False` — concurrent writes from two threads
  are not protected.
