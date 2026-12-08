# §106 worker C — tutor learn-path teaches generic content + invented-concept gate

Scope: **tutor mode only**, main branch, base commit `c1734b2` (?v=105 live).
Two live-verify failures from ?v=105, both tutor mode:

1. **Learn-path teaches generic content.** Tutor gave a staged-looking
   linear-algebra plan (6 stages) whose content was generic school
   algebra + programming variables (المتغيرات والثوابت، المعادلات
   الخطية) — no vectors, matrices, or eigenvalues; "المتجهات الذاتية"
   absent from the page. The FREE-chat path got the same request right
   (7 lessons, correct terms, correct glossary).
2. **Invented-concept gate missing.** "الفلورنتيك الزمكاني" was defined
   as if real (4D spacetime) with 5 sources + the web-search badge and
   NO no-results admission. The §102 `_tutor_search_no_results_reply`
   branch only fires on ZERO results; search returns *something* for
   almost anything.

His preference (standing): smart intent-based fixes, NOT hardcoded
pattern lists — prove generalisation with UNLISTED cases in tests.
Nothing in this spec is a list of topics or invented words. The one
word-set the fix adds is a *stop set* (function words only: prepositions,
pronouns, intent verbs, journey markers) — the same kind of set the
codebase already uses (`_STOPWORDS`, `_intent_words` in `tools.py`),
never a topic list.

Files this spec touches (implementer-owned): `problem3_agent/tools.py`,
`problem3_agent/agent.py`. **No** `web/index.html` change (badge/sources
already ride on `web_search` being present — the gate removes it).
**No** live SQL. **No** change to the free-chat learn path (regression
test included). Do NOT touch the libraries branch, notebooks "LLM"/"00".

Test file (written by this worker, alongside this spec):
`problem3_agent/tests/test_fix106_learnpath.py` — 16 tests, all topics
UNLISTED (no linear algebra, no deep learning, no quantum computing).
Zero live calls (LLM + search stubbed, same pattern as
`test_fix102_tutor_deepthink.py` / `test_fix103_teaching.py`).

---

## 1. Diagnosis — problem (1): the topic is lost in three places

The tutor learn-path pipeline loses the real topic **before any LLM
runs**, then loses the parent topic again at every stage. The free path
does not, which is exactly why free got it right and tutor did not.

### 1a. `extract_topic` truncates the topic to a known substring — ROOT CAUSE

`problem3_agent/tools.py:112-130` (`extract_topic`):

```python
    text = strip_stray_tokens(message)
    lower = text.lower()
    lower = re.sub(r"\bلل", "ال", lower)
    for topic in KNOWN_TOPICS:
        if topic in lower:
            return topic
```

`KNOWN_TOPICS` (`tools.py:19-38`) contains `"الجبر"` (algebra). For
"عايزك تاخدني من زيرو تو هيرو في الجبر الخطي", `"الجبر" in lower` is
true, so the function returns `"الجبر"` and **never reaches** the
regex branches below it that would have returned the full phrase
"الجبر الخطي" (the Arabic preposition branch, `tools.py:175-186`,
`(?:عن|حول|في|على|من)\s+(...)...$`, matches "في الجبر الخطي" in full).
The routed topic is generic algebra from this line on. The same
truncation hits every qualified topic whose head is a known topic:
"الكيمياء العضوية" → "الكيمياء", "الخلية العصبية" → "الخلية",
"organic chemistry" → "chemistry".

`canonical_topic` (`tools.py:104-110`) does the identical collapse,
and it is what the path persists as the session topic:

```python
def canonical_topic(raw: str) -> str:
    text = re.sub(r"\bلل", "ال", (raw or "").strip().lower())
    for topic in KNOWN_TOPICS:
        if topic in text:
            return topic
    return (raw or "").strip()
```

`canonical_topic("الجبر الخطي")` → `"الجبر"`. Consumers:
`_node_learn_path` stores `last_topic = canonical_topic(lp["topic"])`
(`agent.py:8300`); `_node_explain` sets `last_topic` the same way;
cache keys and `_is_leftover_check_quiz` compare canonical topics.

**Proof the bug is pinned in the current tests** (both assertions
encode the truncation — see §4, they are documented reversals, not
test bugs to work around):
- `test_fix103_teaching.py::test_learn_path_routing` asserts
  `classify_message("عايزك تاخدني من زيرو تو هيرو في الجبر الخطي")`
  gives `topic == "الجبر"`.
- `test_fix103_teaching.py::test_tutor_learn_path_fresh_stage1` asserts
  `get_session(sid)["learn_path"]["topic"] == "الجبر"`.

Note the asymmetry that explains the live result: `classify_message`'s
learn-path branch (`agent.py:1056-1080`) strips the journey markers and
re-extracts, but the extraction itself is what truncates — the topic
was already "الجبر" before the roadmap call.

Why the longer phrase is safe to return: every downstream consumer
matches by substring or token overlap, so a longer phrase still finds
the same bank/note — `_bank_lookup` (`tools.py:88-94`, `key in text`),
`retrieve_note` (`retrieval.py:122`, longest-key substring first, then
token overlap). Returning "الجبر الخطي" does not lose the "الجبر" bank
or note; it only stops the *router* from forgetting the qualifier.

### 1b. The roadmap prompt carries only `Topic: {topic}` — the request itself is dropped

`_llm_learn_path_roadmap` (`agent.py:860-889`):

```python
def _llm_learn_path_roadmap(topic: str, message: str) -> dict:
    lang = "Arabic" if is_arabic(message or topic) else "English"
    glossary = _glossary_note(f"{topic} {message}")
    ...
    data = _llm_json(
        "Plan a zero-to-hero learning path for a student on the "
        "topic below: 4 to 7 stages, ... "
        f"{_lang_instruction(lang, 'stages')}{glossary_block}\n"
        f"Topic: {topic}")
```

The user's full message is used **only** for the reply language and the
glossary. The prompt never shows the model the request itself, so with
`topic == "الجبر"` the model plans a generic school-algebra curriculum
(المتغيرات والثوابت، المعادلات الخطية) — a correct plan for the topic
it was given, and the wrong plan for the topic that was asked. There is
no validation that the stages belong to the requested topic.

Contrast the free path, `_free_learn_path_reply` (`agent.py:6283-6441`):
one LLM call whose system prompt says "taking the student from zero to
hero on {topic}" **and** whose messages include the full user message
and history (`messages = [system] + history + [user: clean]`). The model
sees "Foundational Essentials: Linear Algebra" in the user's own words
and recovers the real topic from it — that is why free produced 7
correct lessons while tutor produced generic algebra. The fix is to give
the tutor roadmap the same information, not to change the free path.

Deliberately NOT specified: a deterministic token-overlap check on stage
names (e.g. "each stage must share a token with the topic"). That check
is wrong by construction — correct linear-algebra stages (المتجهات،
المصفوفات، القيم الذاتية) share **no** token with "الجبر الخطي", and
correct differential-geometry stages share none with "الهندسة
التفاضلية". A stage-name overlap rule would reject right roadmaps.
The checkable guarantees are: (i) the full topic phrase reaches the
roadmap prompt (§2 fix 1a+1b, asserted by capturing the prompt), and
(ii) the stage *teaching* carries the parent topic (§2 fix 1c, asserted
end-to-end in the reply).

### 1c. Stage teaching drops the parent topic — every stage is taught standalone

`_learn_path_teach_stage` (`agent.py:8258-8305`):

```python
    stages = lp["stages"]
    current = lp["current"]
    stage = stages[current]["name"]
    stage_message = (f"اشرح لي {stage} باختصار" if ar else
                     f"Explain {stage} briefly")
    stage_state = dict(state)
    stage_state["topic"] = stage
    stage_state["message"] = stage_message
    exp_updates = _node_explain(stage_state)
```

`stage_state` carries the stage name and nothing else. Consequences in
`_node_explain` (all downstream of this one construction):

- **Search** (`agent.py:8459`): `fb = _cached_fallback_search(clean)`
  with `clean == stage_message`, so a tutor+بحث stage searches for
  "اشرح لي المتغيرات والثوابت باختصار" — generic school-algebra web
  results, which then *ground* the generic answer. The generic content
  is not just invented, it is grounded-looking.
- **Grounding** (`agent.py:8494`): `_retrieve_grounding(state, topic)`
  looks the stage up alone (`retrieve_note(stage)`).
- **The explain prompt** (`_llm_explain`, `agent.py:1660-1860`): the
  prompt's `Topic:` line is the stage alone, and the raw message is
  never included in the prompt (it only decides language, and feeds the
  glossary via `_glossary_note(f"{topic} {message}")`). So even a
  correct roadmap (vectors/matrices/eigenvalues) would be taught as
  standalone school topics, with no parent vocabulary or ideas.
- **Check question**: `_tutor_check_question` is called with
  `topic=stage` and `focus=(definition)[:300]` (`agent.py:8870-8880`) —
  it follows the explanation, so it inherits the drift rather than
  correcting it.

So the live symptom has two cooperating causes: a generic roadmap (1a+1b)
**and** parent-less stage teaching (1c). Fixing only the roadmap would
still leave stages taught out of context; fixing only stage teaching
would still leave generic stage names. Both fixes are required.

---

## 2. Fix specs — problem (1)

### Fix 1a. Keep the qualifier: extend a known-topic match with adjacent topic words

**File:** `problem3_agent/tools.py` — `extract_topic` (lines ~112-130)
and `canonical_topic` (lines ~104-110).

**Rule (structural, no topic list):** when a known topic matches, extend
its word-span with the adjacent words that are part of the topic phrase
— up to 2 words before and up to 2 words after — stopping at the first
function word. Function words are the stop set below (prepositions,
pronouns, intent verbs, journey markers, politeness, articles). A
qualifier is a content word: an adjective or noun attached to the known
topic ("الخطي" after "الجبر", "العضوية" after "الكيمياء", "organic"
before "chemistry"). The extension never crosses a stop word, so
"الجبر الخطي من الصفر" extends to "الجبر الخطي" (stops at "من"), never
to "الجبر الخطي من الصفر"; "اشرح لي الجبر" stays "الجبر" (stops at
"لي"); "علمني عن الجبر" stays "الجبر" (stops at "عن").

**Old text** (`extract_topic`, `tools.py:125-130`):

```python
    for topic in KNOWN_TOPICS:
        if topic in lower:
            return topic
```

**New text** (same location; `lower` is already the stripped,
lower-cased message; operate on its word list):

```python
    for topic in KNOWN_TOPICS:
        if topic in lower:
            # §106: a known topic is the HEAD of a longer phrase,
            # not the whole topic ("الجبر الخطي" is not "الجبر").
            # Extend the match with the adjacent content words
            # (up to 2 each side), stopping at the first function
            # word — see _TOPIC_PHRASE_STOPS. The regex branches
            # below still run when no known topic matched.
            return _extend_known_topic(lower, topic)
```

with the module-level helper + stop set added near `KNOWN_TOPICS`:

```python
# §106: function words that can never be part of a topic phrase —
# prepositions, pronouns, intent verbs, journey markers,
# politeness, articles. The extension in _extend_known_topic stops
# at the first of these, so "الجبر الخطي من الصفر" extends to
# "الجبر الخطي" and "اشرح لي الجبر" stays "الجبر".
_TOPIC_PHRASE_STOPS = frozenset({
    # Arabic prepositions / pronouns.
    "في", "من", "على", "عن", "إلى", "الي", "ل", "ب", "ك", "لي",
    "هو", "هي", "هذا", "هذه", "ذلك", "تلك",
    # Arabic intent verbs.
    "اشرح", "اشرحي", "علمني", "فهمني", "عرف", "عرّف", "شرح",
    "اختبرني", "امتحنني", "اسألني", "اسئلني", "ادرس", "أذاكر",
    "اذاكر", "أتعلم", "اتعلم", "أراجع", "اراجع", "ساعدني",
    "اعطني", "أعطني", "اعمل", "ممكن", "عايز", "عايزك",
    # Journey markers ("from zero to hero", "from scratch").
    "صفر", "الصفر", "زيرو", "هيرو", "البداية", "البدايه",
    "بداية", "بدايه",
    # Politeness.
    "فضلك", "سمحت",
    # English prepositions / articles / intent verbs / markers.
    "in", "on", "about", "of", "for", "to", "from", "the", "a",
    "an", "explain", "teach", "learn", "study", "what", "is",
    "how", "why", "take", "me", "zero", "hero", "scratch",
    "please",
})


def _extend_known_topic(lower: str, known: str) -> str:
    """§106: the known topic plus its adjacent content words.

    Finds the known topic's word-span in the message and takes up
    to 2 content words before it and up to 2 after it, stopping
    at the first _TOPIC_PHRASE_STOPS word or the message edge.
    "الجبر الخطي" → "الجبر الخطي"; "organic chemistry" →
    "organic chemistry"; "الجبر" on its own stays "الجبر".
    """
    words = lower.split()
    known_words = known.split()
    n = len(known_words)
    for i in range(len(words) - n + 1):
        if words[i:i + n] != known_words:
            continue
        start, end = i, i + n
        while start > 0 and start > i - 2 \
                and words[start - 1] not in _TOPIC_PHRASE_STOPS:
            start -= 1
        while end < len(words) and end < i + n + 2 \
                and words[end] not in _TOPIC_PHRASE_STOPS:
            end += 1
        return " ".join(words[start:end])
    return known
```

Note the `lower` the helper receives is the message *after*
`strip_stray_tokens` and the `لل`→`ال` merge, so the known-topic words
match the word list exactly. The existing regex branches below are
unchanged and still run when no known topic matched (e.g. "الهندسة
التفاضلية", "نظرية الأعداد" — no known head, full phrase already
returned by the preposition branch).

**Old text** (`canonical_topic`, `tools.py:104-110`):

```python
def canonical_topic(raw: str) -> str:
    text = re.sub(r"\bلل", "ال", (raw or "").strip().lower())
    for topic in KNOWN_TOPICS:
        if topic in text:
            return topic
    return (raw or "").strip()
```

**New text:**

```python
def canonical_topic(raw: str) -> str:
    text = re.sub(r"\bلل", "ال", (raw or "").strip().lower())
    for topic in KNOWN_TOPICS:
        if topic in text:
            # §106: as in extract_topic — collapse to the known
            # topic only when nothing else in the string is a
            # content word ("الجبر" → "الجبر"); a qualifier
            # survives ("الجبر الخطي" stays "الجبر الخطي").
            rest = text.replace(topic, " ", 1).split()
            if not any(w not in _TOPIC_PHRASE_STOPS for w in rest):
                return topic
            return (raw or "").strip()
    return (raw or "").strip()
```

**Check before landing:** `classify_message`'s learn-path branch
(`agent.py:1056-1080`) strips journey markers and re-extracts — with
fix 1a it now yields the full phrase, which is what `lp["topic"]`
becomes. `last_topic`, cache keys and `_is_leftover_check_quiz` all
compare canonical topics, so the full phrase flows through them too.

### Fix 1b. Give the roadmap call the student's own request

**File:** `problem3_agent/agent.py` — `_llm_learn_path_roadmap`
(lines ~860-889).

**Old text:**

```python
    data = _llm_json(
        "Plan a zero-to-hero learning path for a student on the "
        "topic below: 4 to 7 stages, from the very basics to a "
        "working command of the topic. Each stage has a short "
        "name (the concrete concept it teaches) and a one-line "
        "goal (what the student can do after it). Return JSON "
        "only: {\"stages\": [{\"name\": ..., \"goal\": ...}, ...]}. "
        f"{_lang_instruction(lang, 'stages')}{glossary_block}\n"
        f"Topic: {topic}")
```

**New text** (only the prompt changes; validation and return shape
unchanged):

```python
    data = _llm_json(
        "Plan a zero-to-hero learning path for a student on the "
        "topic below: 4 to 7 stages, from the very basics to a "
        "working command of the topic. Each stage has a short "
        "name (the concrete concept it teaches) and a one-line "
        "goal (what the student can do after it). Every stage "
        "must be a concept OF this topic — a stage that belongs "
        "to a neighbouring or broader subject is wrong. Return "
        "JSON only: {\"stages\": [{\"name\": ..., \"goal\": ...}, "
        "...]}. "
        f"{_lang_instruction(lang, 'stages')}{glossary_block}\n"
        f"The student asked: {message}\n"
        f"Topic: {topic}")
```

The `message` is the student's own words (already a parameter, already
used for language/glossary). This mirrors the free path, which recovers
the topic from the full message. One call, no new call.

### Fix 1c. Teach each stage as part of its parent topic

**File:** `problem3_agent/agent.py` — `_learn_path_teach_stage`
(lines ~8258-8277) and `_llm_explain` (lines ~1660-1680, signature and
prompt), with the threading through `_node_explain`.

**Old text** (`_learn_path_teach_stage`):

```python
    stages = lp["stages"]
    current = lp["current"]
    stage = stages[current]["name"]
    stage_message = (f"اشرح لي {stage} باختصار" if ar else
                     f"Explain {stage} briefly")
    stage_state = dict(state)
    stage_state["topic"] = stage
    stage_state["message"] = stage_message
    exp_updates = _node_explain(stage_state)
```

**New text:**

```python
    stages = lp["stages"]
    current = lp["current"]
    stage = stages[current]["name"]
    # §106: the stage is taught as part of its parent topic, not
    # standalone — the parent rides in the message (so the stage
    # search is about the stage IN this topic), in the state
    # (so the explain prompt names it), and the explain node
    # keeps the stage as the topic it grades and quizzes on.
    parent = lp["topic"]
    stage_message = (f"اشرح لي {stage} في {parent} باختصار" if ar else
                     f"Explain {stage} in {parent} briefly")
    stage_state = dict(state)
    stage_state["topic"] = stage
    stage_state["message"] = stage_message
    stage_state["learn_path_topic"] = parent
    exp_updates = _node_explain(stage_state)
```

**Threading in `_node_explain`:** at the `_llm_explain(...)` call site
(inside the `llm.available() and not no_results` branch, ~line 8590),
pass the parent through:

```python
                    exp = _llm_explain(topic, note, message=clean,
                                       reasoning=deepthink,
                                       with_check=True,
                                       context_topic=state.get(
                                           "learn_path_topic"))
```

**Old text** (`_llm_explain` signature, `agent.py:1660-1662`):

```python
def _llm_explain(topic: str, note: dict | None = None,
                 message: str = "", reasoning: bool = False,
                 with_check: bool = False) -> dict:
```

**New text:**

```python
def _llm_explain(topic: str, note: dict | None = None,
                 message: str = "", reasoning: bool = False,
                 with_check: bool = False,
                 context_topic: str | None = None) -> dict:
```

and in the prompt construction, right after the `check_line` block and
before the `if note is not None:` branch, add:

```python
    # §106: a learn-path stage is taught as a concept OF its
    # parent topic — the model is told so in the prompt, so a
    # stage name that also exists as a school topic (variables,
    # equations) is still taught with this topic's vocabulary
    # and ideas. Plain explanations pass nothing here.
    context_line = ""
    if context_topic:
        context_line = (
            f" This is one stage of a zero-to-hero learning path "
            f"on '{context_topic}': teach it as a concept of "
            f"{context_topic}, using that topic's vocabulary and "
            f"ideas — not as a standalone school topic.")
```

and append `{context_line}` to both prompt branches — i.e. in the
`note is not None` prompt after `f"{check_line} "` and in the
no-note prompt after `f"{check_line} "`. (Exact insertion: the
no-note prompt currently reads `... f"{check_keys}. Do not " "invent
facts ... {check_line} " f"{_lang_instruction(...)}..."`; insert
`{context_line}` immediately after `{check_line} ` in both.)

**What stays the same:** `stage_state["topic"]` is still the stage
(cache key, grounding lookup, check-question topic, `last_topic` is
overwritten by `_learn_path_teach_stage` itself to the parent at
`agent.py:8300` — unchanged). The roadmap header/footer/progress lines
are unchanged. The check question still tests the explanation's
definition (`focus`), which is now on-topic, so it follows automatically.

**Scope note:** the same parent-context problem exists in principle
for `_llm_quiz`'s template-fallback path, but the check question is
derived from the (now on-topic) explanation's definition, and the
deterministic bank is source-free study-method questions — no change
needed there.

---

## 3. Diagnosis — problem (2): any non-empty search result counts as grounding

### 3a. The forced-search branch accepts any results

`_node_explain` (`agent.py:8457-8490`):

```python
        if state.get("force_search") and state.get("chat_mode") == "tutor":
            try:
                fb = _cached_fallback_search(clean)
                if fb.get("provider") is not None and fb.get("results"):
                    web_note = {"key": "web search",
                                "text": format_results(fb["results"]),
                                "doc_id": ""}
                    web_search = {
                        "used": True, "query": clean,
                        "provider": fb["provider"],
                        "sources": [{"title": r["title"],
                                     "link": r["link"]}
                                    for r in fb["results"]]}
```

The only test on the evidence is *existence* (`provider is not None
and results`). Search providers return best-effort loosely-related
results for almost any query — for "الفلورنتيك الزمكاني" they return
results about الزمكان / spacetime (one word in common, the wrong
concept). Those results become `web_note`, the note-branch prompt of
`_llm_explain` ("using ONLY the information in the source notes")
synthesises a definition out of loosely-related passages plus model
knowledge, and the reply is attached the badge + sources at
`agent.py:8903-8917`:

```python
        if web_search is not None and exp.get("grounded"):
            updates["data"]["free_chat"] = {"search": web_search}
```

So the invented concept wears exactly the grounded shape (badge +
5 sources) that the live-verify read as "defined as if real".

### 3b. The only honesty branch fires on zero results

`agent.py:8493-8512`:

```python
        note = web_note if web_note is not None \
            else _retrieve_grounding(state, topic)
        no_results = search_failed and note is None
        if no_results:
            ... _tutor_search_no_results_reply(topic, clean) ...
            mode = "search-no-results"
```

`search_failed` is set only when the search returns nothing or raises
(`agent.py:8482-8490`). `_tutor_search_no_results_reply` (`agent.py:8234-8256`)
is therefore unreachable whenever the providers return anything — which
is nearly always. §102 fixed the empty-search case; the live ?v=105
failure is the non-empty-but-irrelevant case §102 never covered.

### 3c. Nothing downstream can catch it

- `_rule_check_explanation` (`agent.py:2186-2219`) checks shape only
  (fields present/non-empty, no generic-template phrases). Its own
  docstring states the honest limit: "a fluent but off-note sentence
  now passes — the rules cannot check grounding." The §105 perf merge
  removed the LLM verification pass, so there is no grounding check left
  in the tutor explain turn at all.
- `_llm_explain`'s note branch cannot distinguish a relevant note from
  an irrelevant one — it trusts the note it is given.
- The check question is generated from the (invented) definition, so it
  presupposes the concept exists too — except on the no-results path,
  where `bank_only=True` already forces the source-free bank question
  (`agent.py:8870-8880`).

Conclusion: the fix belongs **between the search and the note** — an
evidence check on the retrieved passages, before they become grounding.
It must be evidence-based (term vs. passages), not a list of invented
words, and it must reuse the §102 no-results machinery (admission +
bank-only question + 0 LLM calls) rather than invent a second path.

---

## 4. Fix specs — problem (2)

### Fix 2a. Evidence gate: `_search_evidence_supports`

**File:** `problem3_agent/agent.py` — new functions placed directly
above `_tutor_search_no_results_reply` (`agent.py:8234`), reusing the
existing token machinery `_norm_tokens` (`agent.py:2862`) and
`_norm_text` (`agent.py:2856`).

**Rule.** Let T be the topic's content tokens and E the evidence's
content tokens (titles + snippets + `content` of every result, plus the
fetched top-result text when present). The evidence supports the topic
iff **both** hold:

1. **Coverage:** at least half of T (rounded up: `2 * matched >= len(T)`)
   appears in E.
2. **Distinctive token:** the *longest* topic token (ties broken by
   lexicographic order, so the choice is deterministic) appears in E.

If T is empty (topic is only stopwords / empty), return `True` — there
is nothing to check, and the gate must never block a turn on that.
Request modifiers and intent scaffolding are dropped from T first
(`_SUBJECT_SCAFFOLD`, `agent.py:3016` — it already holds "باختصار",
"briefly", "short", …): the routed topic can carry a trailing
"باختصار" ("اشرح لي X باختصار" routes with the modifier in the topic),
and a modifier must never be a token the evidence has to contain.

Why this shape, and why not simpler ones:

- *Coverage alone* is not enough: for "الفلورنتيك الزمكاني" vs.
  spacetime results, a lenient match could count "زمكاني"~"زمكان" and
  pass. The longest-token requirement is what blocks it: "فلورنتيك"
  (9 chars) never appears in spacetime passages.
- *Longest-token alone* is not enough: a one-word overlap with a long
  generic word ("النظرية" in a quantum-theory result for an invented
  "النظرية الكمومية للفلورنت") should not ground a 3-word concept;
  coverage forces at least half the concept to be evidenced.
- *Substring matching* is forbidden in the gate: "فلور" matching
  "فلورنتيك" or "زمكان" matching "زمكاني" as substrings is exactly how
  the live failure happened. Token equality only, after the
  canonicalisation below.
- *A stage-name/token-overlap check on the roadmap* was considered and
  rejected (§1b): correct stages share no tokens with their parent
  topic. The gate checks the *queried concept* against *its own
  evidence*, which is the only place token overlap is meaningful.

**Token canonicalisation (gate-local, `_gate_tokens` — do NOT change
`_norm_tokens`, which the §102 thinking sanitizer depends on):**

```python
def _gate_tokens(text: str) -> set[str]:
    """§106: content tokens for the evidence gate — _norm_tokens
    (diacritics/tatweel stripped, alef/teh/yeh unified, attached
    prefixes stripped, function words dropped) plus two Arabic
    morphology folds, applied to BOTH sides so they cancel out:
    a trailing "ات" plural ("متجهات" → "متجه", "احتمالات" →
    "احتمال") and a trailing "ه"/"ي" ending ("ذاتيه" → "ذاتي",
    "تفاضليه" → "تفاضلي"). Without the folds, a singular/plural
    or ة/ي spelling split would falsely refuse real evidence;
    with them, "زمكاني" also folds to "زمكان" — which is why the
    longest-token requirement in _search_evidence_supports is
    load-bearing, not decorative: the invented term still fails
    on "فلورنتيك"."""
    out = set()
    for tok in _norm_tokens(text or ""):
        if tok.endswith("ات") and len(tok) - 2 >= 3:
            tok = tok[:-2]
        if len(tok) >= 4 and tok[-1] in ("ه", "ي"):
            tok = tok[:-1]
        if len(tok) >= 2:
            out.add(tok)
    return out
```

Careful: the trailing-"ه"/"ي" fold must NOT eat a real word down to
nothing — the `len(tok) >= 4` guard and the `len(tok) >= 2` re-check
cover that ("عميق" → "عميق", untouched — it ends in ق; "هندسه" →
"هندس", matched on both sides).

```python
def _search_evidence_supports(topic: str, results: list,
                              fetched: str | None = None) -> bool:
    """§106: does the retrieved evidence actually evidence the
    queried concept? Evidence-based, never a word list: the
    topic's content tokens (see _gate_tokens) are checked
    against the tokens of the results' titles, snippets and
    page content (+ the fetched top-result text). Supported iff
    at least half the topic tokens appear AND the longest topic
    token appears (ties: lexicographically first of the longest
    — deterministic). An exact-phrase hit is a fast path. An
    empty topic has nothing to check and passes. Used ONLY by
    the forced-search tutor branch in _node_explain, before
    the results become a grounding note. Request modifiers and
    intent scaffolding (_SUBJECT_SCAFFOLD — "باختصار" and friends)
    are dropped from the topic tokens first: the routed topic can
    carry a trailing modifier, and the evidence must never have to
    contain it."""
    tokens = sorted(
        t for t in _gate_tokens(topic or "")
        if t not in _SUBJECT_SCAFFOLD)
    if not tokens:
        return True
    if _norm_text(topic or "") and _norm_text(topic or "") in \
            _norm_text(" ".join(
                f"{r.get('title', '')} {r.get('snippet', '')} "
                f"{r.get('content', '')}" for r in (results or []))):
        return True
    evidence = set()
    for r in (results or []):
        evidence |= _gate_tokens(
            f"{r.get('title', '')} {r.get('snippet', '')} "
            f"{r.get('content', '')}")
    if fetched:
        evidence |= _gate_tokens(fetched)
    longest = max(tokens, key=lambda t: (len(t), t))
    matched = sum(1 for t in tokens if t in evidence)
    return 2 * matched >= len(tokens) and longest in evidence
```

Worked examples (all asserted in the new test file):
- "الفلورنتيك الزمكاني" vs. spacetime results → tokens
  {فلورنتيك, زمكان} (after folding), evidence has {زمكان, ...} →
  coverage 1/2 but longest "فلورنتيك" absent → **False**.
- "الفلزانت الكمومية" vs. quantum-theory results → {فلزانت, كمومي},
  evidence has {كمومي, ...} → longest "فلزانت" absent → **False**.
- "الهندسة الفلورنتيكية" vs. Florence results → {هندس, فلورنتيكي},
  evidence has {فلورنسا, ...} → coverage 0 → **False**.
- "الهندسة التفاضلية" vs. differential-geometry results → {هندس,
  تفاضلي}, both present → **True**. "نظرية الأعداد التحليلية" vs.
  analytic-number-theory results → all three present → **True**.
- "المتجهات الذاتية" vs. evidence using the singular "المتجه
  الذاتي" → folds to {متجه, ذاتي} on both sides → **True** (the
  plural/ending folds doing their job).

**Known limitation (state it in the reply, do not hide it):**
cross-language evidence. An Arabic topic whose results come back
entirely in English ("التحليل العددي" → English "Numerical analysis"
pages) has zero token overlap, so the gate fires and the turn admits
no usable results. The admission wording already hedges this ("may not
exist under that name, or the spelling may differ"), and the user can
re-ask in English. The alternative — presenting a definition grounded
in unrelated passages with a web badge — is the live bug. The
limitation is pinned by a test (`test_cross_language_evidence_admits`,
documented in its docstring) so a future cross-language improvement
knows exactly which test it must update. The gate's blast radius is
bounded in three more ways: it runs only in the forced-search tutor
branch; when a document/curated note grounds the turn, the note wins
and the gate never fires (`no_results` is False whenever `note is not
None`, §102 behaviour, unchanged); and it never touches free chat,
deep research, or the quiz path.

### Fix 2b. Wire the gate into `_node_explain`; add the irrelevant-results admission wording

**File:** `problem3_agent/agent.py` — the forced-search branch in
`_node_explain` (`agent.py:8457-8490`).

**Old text:**

```python
                fb = _cached_fallback_search(clean)
                if fb.get("provider") is not None and fb.get("results"):
                    web_note = {"key": "web search",
                                "text": format_results(fb["results"]),
                                "doc_id": ""}
                    web_search = {
                        "used": True, "query": clean,
                        "provider": fb["provider"],
                        "sources": [{"title": r["title"],
                                     "link": r["link"]}
                                    for r in fb["results"]]}
                    trace.add("tutor_search_used",
                              f"{len(fb['results'])} web results from "
                              f"{fb['provider']} ground this explanation")
                else:
                    search_failed = True
                    trace.add("tutor_search_empty",
                              "forced web search returned no results; "
                              "falling back to the normal grounding")
```

**New text:**

```python
                fb = _cached_fallback_search(clean)
                if fb.get("provider") is not None and fb.get("results"):
                    # §106: non-empty is not the same as relevant
                    # — the providers return loosely-related
                    # results for almost anything, and an invented
                    # concept must not be grounded in passages
                    # about a different thing. The gate checks the
                    # queried concept against the passages; a
                    # failure is treated exactly like an empty
                    # search (the §102 admission below), never
                    # like grounding.
                    if _search_evidence_supports(
                            topic, fb["results"]):
                        web_note = {"key": "web search",
                                    "text": format_results(
                                        fb["results"]),
                                    "doc_id": ""}
                        web_search = {
                            "used": True, "query": clean,
                            "provider": fb["provider"],
                            "sources": [{"title": r["title"],
                                         "link": r["link"]}
                                        for r in fb["results"]]}
                        trace.add("tutor_search_used",
                                  f"{len(fb['results'])} web results "
                                  f"from {fb['provider']} ground this "
                                  "explanation")
                    else:
                        search_failed = True
                        search_irrelevant = True
                        trace.add("tutor_search_irrelevant",
                                  f"forced web search returned "
                                  f"{len(fb['results'])} results, but "
                                  "none of them evidences "
                                  f"'{topic}'; treating the search "
                                  "as failed")
                else:
                    search_failed = True
                    trace.add("tutor_search_empty",
                              "forced web search returned no results; "
                              "falling back to the normal grounding")
```

with `search_irrelevant = False` initialised next to `search_failed =
False` (`agent.py:8455`), and the `no_results` construction passing
it through:

**Old text** (the no-results admission construction, ~`agent.py:8495-8512`):

```python
        no_results = search_failed and note is None
        if no_results:
            trace.add("tutor_search_no_results",
                      "forced web search found nothing and no source "
                      "note grounds this topic, so the reply admits "
                      "that instead of explaining from memory")
            exp = {"topic": topic,
                   "definition": _tutor_search_no_results_reply(
                       topic, clean),
                   "key_points": [], "example": "",
                   "common_mistake": "", "grounded": False,
                   "source": None, "verified": False}
            mode = "search-no-results"
```

**New text:**

```python
        no_results = search_failed and note is None
        if no_results:
            trace.add("tutor_search_no_results",
                      "forced web search found nothing relevant and "
                      "no source note grounds this topic, so the "
                      "reply admits that instead of explaining from "
                      "memory")
            exp = {"topic": topic,
                   "definition": _tutor_search_no_results_reply(
                       topic, clean,
                       irrelevant=search_irrelevant),
                   "key_points": [], "example": "",
                   "common_mistake": "", "grounded": False,
                   "source": None, "verified": False}
            mode = "search-no-results"
```

Everything else on the no-results path is unchanged and already
correct: no LLM call is made (`if llm.available() and not no_results`),
the reply is the admission verbatim (never `_format_explanation`), the
check question is bank-only (`bank_only=no_results`), and no badge or
sources are attached (`web_search` is `None`, and the attach at
`agent.py:8903` additionally requires `exp.get("grounded")`).

**`_tutor_search_no_results_reply` variant** (`agent.py:8234-8256`) —
add the `irrelevant` parameter. The empty-search wording ("لم أجد أي
نتائج") would be false when results existed but were irrelevant, so the
variant says what actually happened:

**Old text:**

```python
def _tutor_search_no_results_reply(topic: str, message: str) -> str:
```

**New text:**

```python
def _tutor_search_no_results_reply(topic: str, message: str,
                                   irrelevant: bool = False) -> str:
```

and inside, after the `subject = ...` computation, branch the return:

```python
    if ar:
        if irrelevant:
            return (f"بحثت على الويب عن «{subject}» ووجدت نتائج، "
                    f"لكنها لا تتحدث عن «{subject}» تحديدًا — يبدو "
                    "أن هذا المفهوم غير موجود بهذا الاسم، أو أن "
                    "الاسم مكتوب بشكل مختلف. جرّب إعادة كتابة "
                    "الاسم، أو اسأل عن موضوع قريب منه.")
        return (f"بحثت على الويب عن «{subject}» ولم أجد أي نتائج — "
                ...)
    if irrelevant:
        return (f"I searched the web for “{subject}” and found "
                f"results, but none of them is about “{subject}” "
                "specifically — this concept may not exist under "
                "that name, or the spelling may differ. Try "
                "another spelling, or ask about a related topic.")
    return (f"I searched the web for “{subject}” and found no "
            ...)
```

(the `...` arms are the existing §102 wording, unchanged). Default
`irrelevant=False` keeps every existing caller and the §102 tests
byte-identical.

### What is intentionally NOT changed

- **Free chat** (`_node_free`, `_free_learn_path_reply`): no gate, no
  topic threading — free chat is a general assistant, not a grounded
  tutor, and its learn path already works (live + regression test).
- **Deep research** (`problem1_rag/deep_research.py`): out of scope;
  its semantic gate (§105) is a different mechanism.
- **The roadmap shape validation** in `_llm_learn_path_roadmap`
  (2–8 stages, each with a name): unchanged.
- **`_rule_check_explanation`**: unchanged — shape checks only, by
  design; the gate replaces the missing grounding check upstream.
- **Search providers / caching** (`search.py`, `_cached_fallback_search`):
  unchanged. The gate reads the results; it does not re-query, so the
  admission turn still costs 0 LLM calls and 1 search call, exactly
  like the §102 empty-search turn. Irrelevant results are not cached
  any differently (the wide cache stores the provider result; the gate
  re-evaluates it per turn — cheap, deterministic, no stale verdict).

---

## 5. Documented reversals in existing tests (coordinator-owned)

Two §103 assertions pin the bug this spec fixes. They must be updated
as reversals (same convention as the §102 `test_deepthink_search.py`
reversal), **not** worked around:

1. `problem3_agent/tests/test_fix103_teaching.py::test_learn_path_routing`:
   `assert topic == "الجبر"` for
   `"عايزك تاخدني من زيرو تو هيرو في الجبر الخطي"` → becomes
   `"الجبر الخطي"`.
2. `problem3_agent/tests/test_fix103_teaching.py::test_tutor_learn_path_fresh_stage1`:
   `assert lp["topic"] == "الجبر"` → becomes `"الجبر الخطي"`.
   (That test's fake roadmap returns linear-algebra stages for any
   topic, so the rest of it still passes.)

No other existing test should change: `extract_topic`'s other branches,
`canonical_topic` on bare known topics, and the §102 admission tests
(`irrelevant=False` default) are all preserved by construction. If the
full suite surfaces further failures after these fixes, they are
regressions in the new code, not in the tests — fix the code.

---

## 6. What the new test file proves (and how)

`problem3_agent/tests/test_fix106_learnpath.py` — 16 tests, LLM and
search stubbed (zero live calls), topics UNLISTED:

| # | Test | Proves |
|---|------|--------|
| 1 | `test_extract_topic_keeps_qualifier` | "الكيمياء العضوية", "الخلية العصبية", "organic chemistry" survive extraction whole; bare "الجبر" unchanged |
| 2 | `test_canonical_topic_keeps_qualifier` | `canonical_topic` keeps qualifiers, collapses bare topics |
| 3 | `test_learn_path_routing_keeps_full_topic` | `classify_message` routes learn-path with the full phrase (differential geometry, organic chemistry) |
| 4 | `test_learn_path_roadmap_prompt_carries_full_topic_and_request` | roadmap prompt contains the full topic + the user's own message; reply lists real stages (hydrocarbons, functional groups…) with stage-1 content naming the parent topic; no generic-template phrase |
| 5 | `test_learn_path_stage_teaches_parent_topic` | tutor+بحث, differential geometry: stage-1 reply names the parent topic + the stage's real concept; the captured search query contains the parent topic; check question present |
| 6 | `test_learn_path_continuation_advances_on_topic` | answer check → "كمل" → stage 2, still parent-topic content, "الدرس 2 من N" |
| 7 | `test_free_learn_path_still_works` | free-chat path untouched: numerical-analysis path, real concepts, progress line |
| 8 | `test_gate_supports_real_evidence` | unit: differential geometry, analytic number theory, numerical analysis evidence → True |
| 9 | `test_gate_rejects_irrelevant_evidence` | unit: الفلورنتيك الزمكاني/spacetime, الفلزانت الكمومية/quantum theory, الهندسة الفلورنتيكية/Florence → False |
| 10 | `test_gate_tolerates_arabic_plural_and_endings` | unit: "المتجهات الذاتية" supported by singular "المتجه الذاتي" evidence (the morphology folds) |
| 11 | `test_invented_concept_gets_honest_admission` | tutor+بحث "الفلورنتيك الزمكاني" with spacetime results → irrelevant admission, no badge/sources, no definition-as-real, bank check question, **0 LLM calls**, trace `tutor_search_irrelevant` |
| 12 | `test_second_invented_term_admits` | same for "الفلزانت الكمومية" (quantum-theory results) |
| 13 | `test_third_invented_term_admits` | same for "الهندسة الفلورنتيكية" (Florence results) |
| 14 | `test_real_obscure_topic_still_grounded` | "نظرية الأعداد التحليلية" with genuinely-about-it results → grounded answer WITH badge+sources, no admission, LLM called |
| 15 | `test_cross_language_evidence_admits` | "التحليل العددي" with English-only results → admission (documents the §4 known limitation; the test to update if cross-language support lands) |
| 16 | `test_empty_search_still_admits` | §102 path under the new code: empty search → the original "لم أجد أي نتائج" admission, 0 LLM calls |

The gate unit tests import `_search_evidence_supports` lazily inside
the test function, so the file *collects* before the fix lands (those
tests fail with ImportError pre-fix; the HTTP tests fail with assertion
errors pre-fix — the right failure profile, see §7).

**Pre-fix run (this worker, new file only — `HF_HUB_OFFLINE=1
~/aspirant-venv/bin/python -m pytest
problem3_agent/tests/test_fix106_learnpath.py -q -p no:cacheprovider`):
13 failed, 3 passed in ~16 s.** The 3 passes are the tests that must
already pass pre-fix: `test_free_learn_path_still_works`,
`test_real_obscure_topic_still_grounded`, `test_empty_search_still_admits`
(controls/regressions). The 13 failures are all fix-dependent and fail
for the right reasons, verified individually: extraction/routing tests
fail on the truncation (`'الكيمياء' == 'الكيمياء العضوية'`); gate unit
tests fail with `ImportError: cannot import name
'_search_evidence_supports'` (function does not exist yet — lazy
import keeps the file collectable); admission tests fail with mode
`'llm'` and `source: 'web search'` (the live bug: grounded-looking
answer instead of the admission). Zero collection errors, zero stub
bugs. After the fix lands, the whole file must go green; if any of the
3 pre-fix passes flips to failing, that is a regression in the new
code.

---

## 7. What still needs the parent's live browser check

Code + unit tests cannot confirm either fix live. After the §106
implementer lands the code and the coordinator pushes + live-verifies,
these are the live checks (all need the parent's browser; a subagent
cannot do them):

1. **Tutor learn-path, linear algebra, Arabic, ?v=NNN, signed in:**
   ask "عايزك تاخدني من زيرو تو هيرو — Foundational Essentials: Linear
   Algebra" in tutor mode. **Confirm:** the roadmap lists vectors,
   matrices, linear transformations, eigenvalues/eigenvectors (not
   المتغيرات والثوابت / المعادلات الخطية); stage 1 teaches vectors with
   linear-algebra vocabulary; "المتجهات الذاتية" appears on the page;
   answering the check question then "كمل" teaches stage 2 (matrices)
   still in linear-algebra terms. **Fails if:** any stage teaches
   generic school algebra, or the roadmap has no eigenvalues.
2. **Tutor learn-path, an unlisted topic (e.g. differential geometry),
   tutor mode:** same shape — roadmap stages must be that topic's
   concepts, not generic maths. This is the generalisation check: the
   live linear-algebra pass alone does not prove the fix generalises.
3. **Invented concept, tutor + بحث:** "اشرح لي الفلورنتيك الزمكاني
   باختصار". **Confirm:** the reply says the found results are not
   about it (or no results), with **no** web-search badge, **no**
   sources list, and **no** definition of it as a real concept; a
   source-free check question follows. **Fails if:** any badge/sources
   appear, or the reply defines it as 4D spacetime (or anything else).
4. **Real obscure topic, tutor + بحث (control for false admissions):**
   "اشرح لي نظرية الأعداد التحليلية باختصار". **Confirm:** a grounded
   answer WITH badge + real sources about analytic number theory, no
   admission. **Fails if:** it gets the no-results admission — that
   would mean the gate is over-firing live.
5. **Regression — free-chat learn path:** "Take me from zero to hero in
   numerical analysis" in free chat still produces a staged path with
   real concepts and a progress line.
6. **Regression — §102 empty-search admission:** tutor + بحث on a
   gibberish term with genuinely no results still gives the original
   "لم أجد أي نتائج" admission (not the irrelevant-results wording).

Evidence to record per check: build (`?v=`), account, the exact reply
text (roadmap stage names / admission wording), whether badge+sources
were present, and the trace actions (`learn_path_roadmap`,
`tutor_search_irrelevant` vs `tutor_search_used`) if visible.
