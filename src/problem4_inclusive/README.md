# Problem 4 — AI-Powered Inclusive Learning for Children

I built this problem to be self-contained: everything it needs lives in
this folder. It does not import Problem 1, Problem 5, or any shared
package, and it uses no uploads folder.

## The challenge I picked

Reading support for children with dyslexia and reading difficulties.
I picked this because reading is the gate to every other subject: a
child who cannot get through a passage cannot show what they know in
science, history, or anything else, and the usual fix — "just read it
again" — does not help when the barrier is the text itself. So I built
a small tool that rewrites a passage into short sentences with simple
words, pulls out the key words with plain definitions, and produces a
read-aloud script with pause markers, so a child, a teacher, or a
parent can work through a passage together.

**What this tool is not:** it does not diagnose dyslexia or any reading
difficulty, it does not claim to diagnose or treat anything, and it
does not assume all children with reading difficulties have identical
needs. It only rewrites text. If a child needs a diagnosis or
specialist help, that is a job for a professional, not for this tool.

## What it does

Send a passage to `POST /learn/simplify` and get back the original
text next to a simplified version: short sentences, one idea per
sentence, hard words replaced with simpler ones, key words with
one-line simple definitions, a read-aloud script broken into short
phrases with `[pause]` markers, dyslexia-friendly formatting hints
(as data — font size, line spacing, short lines, contrast), simple
computed reading metrics before/after, and a `mode` field that says
honestly whether the output came from the LLM (`llm`) or from the
deterministic fallback (`rule-based-fallback`).

## Run it alone

```bash
cd src/problem4_inclusive
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate
pip install -r requirements.txt

# Optional: a real LLM for simplification (OpenAI-compatible).
# Without a key it still runs end-to-end in labelled fallback mode.
# Copy .env.example to .env in this folder (or the repo root) and put
# your real key in it — the app loads .env on startup. Three ways:
#   1. Gemini (default): set LLM_API_KEY only — the endpoint and
#      model default to Gemini (gemini-3.5-flash-lite).
#   2. OpenAI: set OPENAI_API_KEY instead — the endpoint defaults to
#      https://api.openai.com/v1 and the model to gpt-4o-mini.
#   3. Custom endpoint: set LLM_BASE_URL plus LLM_MODEL and
#      whichever key that endpoint expects (LLM_API_KEY or
#      OPENAI_API_KEY).
# Or set the variables directly:
#   Windows (PowerShell): $env:LLM_API_KEY="<your key>"
#   Linux / macOS:        export LLM_API_KEY=<your key>

python run.py
# Docs: http://127.0.0.1:8000/docs
```

## Endpoints

| Endpoint | What it does |
|---|---|
| `POST /learn/simplify` | Simplify a passage (JSON: `text`, `age_group` `"7-9"` / `"10-12"` / `null`, `highlight_keywords`) — see below |
| `GET /learn/sample` | One sample passage (the water cycle) and its expected simplified output, for the demo |
| `GET /health` | Health check (`llm_available`, `llm_model`) |

Request limits: text is required (empty text: HTTP `400`), max 2000
characters (above that: HTTP `400`), `age_group` must be `"7-9"` or
`"10-12"` (anything else: HTTP `400`). Text containing a blocklisted
scary/violent word is rejected with HTTP `400` — this is a tool for
young readers, so I would rather refuse a passage than hand a child
upsetting content. The response always includes `original_text`
alongside `simplified_text`, so a bad simplification is visible next
to the source, never a silent replacement.

## Files in this folder

| File | What it is |
|---|---|
| `app.py` | `/learn` router (`/simplify`, `/sample`) |
| `simplify.py` | Rule-based simplifier, key-word extraction, read-aloud script, LLM validation |
| `llm.py` | OpenAI-compatible LLM client (temp 0, timeouts, retries, 7 s throttle) — same as Problem 5's copy |
| `logging_config.py` | Trace id, per-stage latency logging |
| `run.py` | Standalone server (this problem only) |
| `sample_passages/` | 4 sample passages: water cycle (science), lost cat (story), Egypt pyramids (history), Moon landing (numbers/names) |
| `evaluation.md` | Evaluation results over all 4 passages (fallback mode, real numbers) |
| `tests/problem4_inclusive/test_problem4.py` | Tests — run from the repo root: `pytest tests/problem4_inclusive/ -q` |

## Design

### Who it is for, and what stands in their way

- **Children aged about 7–12 with reading difficulties.** Long
  sentences, unfamiliar words, and dense lines of text are the
  barriers — not intelligence, and not effort. A passage that takes
  five lines to make one point asks a child to hold too much in their
  head at once.
- **Teachers.** They need a simplified version of a passage they can
  print or project in a minute, not a lesson plan that takes an
  evening to prepare.
- **Parents.** They need something they can read aloud with their
  child at home, with the key words explained in plain language so
  they can check understanding without being a teacher themselves.

### User journey

- **Child:** opens a passage, sees the simplified view next to the
  original, reads it sentence by sentence, then follows the
  read-aloud script with its pause markers — reading aloud, or
  listening while a parent reads. The key words are there to check
  before starting: "do I know what *cycle* means?"
- **Teacher:** pastes a passage from the lesson, gets a simplified
  version to print, and uses the key words as a quick vocabulary
  check at the start of class. The formatting hints tell them how to
  lay the printed page out (large sans-serif type, wide line
  spacing, short lines).

### Accessibility is built in from the start, not added at the end

The output is designed to be read, not just to be correct: short
sentences, one idea per sentence, simple words, key words defined in
plain language, a read-aloud script with pauses, and formatting
hints (large font, generous line spacing, short lines, high
contrast, sans-serif) returned as data with every response. The
original text is always shown next to the simplified version, so a
child is never locked into one rendering of a passage.

### What happens when the AI output is wrong or inappropriate

Three layers, in order. First, the LLM is prompted at temperature 0
with strict rules: keep every fact, number and name exactly, add no
new facts, short sentences, simple words, nothing scary or violent.
Second, its output is validated in code, not trusted on its word:
every number and name from the original must still be present (a
derived form counts — "Egyptians" keeps "Egypt"), the output must
not be much longer than the original (more than 20% AND more than
5 words longer is padding), it must contain no blocklisted word,
it must contain no fragmented sentence, and every sentence must
share at least one content word with the original — an invented
sentence is rejected even if it is short. Third, on a validation
failure the retry is told the exact reason, so the model can fix
that mistake; on a second failure, or any LLM error, I fall back
to the deterministic rule-based simplifier and label the response
`rule-based-fallback` — the mode field always says which path
actually produced the output. And because the original text is
always returned alongside, a bad simplification is visible and
harmless rather than silently replacing the passage. One honest
gap: the validator catches invented content by word overlap, not
a changed tense — see `evaluation.md`.

### Privacy and safety

No child data is stored. The endpoint is stateless per request: no
accounts, no PII collected, no uploads stored (there are no uploads
in this problem at all), and nothing is logged except a trace id and
a per-stage latency. No data leaves the machine except the LLM call
itself, and only when a key is set — without a key, everything runs
locally. A teacher pasting a passage should know that, so I state it
here plainly.

### Personalisation without assumptions

The only personalisation input is `age_group`, and it only changes
sentence-length targets (10 words for 7–9, 12 words for 10–12). It
never assumes anything about a child's ability: two children of the
same age can need very different support, and a child who finds the
7–9 version too easy should simply use the other setting. Nothing
about the child is inferred, stored, or used to label them.

### How I would validate this with real users

I have not tested this with real children, teachers, or parents —
that is stated as a limitation, not hidden. The protocol below is
ready to run, not a wish: it says who, how many, what to ask, and
what counts as a pass.

**Who:** 2–3 teachers and the parents of 4–6 children aged 7–9
who struggle with reading. Parental permission first, in writing;
no child is named or recorded anywhere.

**What each child does (one session, ~20 minutes):**
1. Read one original passage aloud (their teacher picks it from a
   real lesson, not from my samples). Note the time and every
   word they stumble on or ask about.
2. Read the simplified version of the same passage aloud. Note
   the time and the stumbles again.
3. Retell the passage in their own words, without looking at it.
   The teacher notes which facts they got (numbers, names, what
   happened) and which they missed or got wrong.

**What counts as a pass:** the simplified version is read faster
than the original, with fewer stumbles, AND the retelling keeps
every number and name. "The child liked it" is a weaker signal
than "the child got through the passage and could retell it" —
liking it is noted, but it does not pass the pilot on its own.

**What the teacher is asked, separately:** do the 5 key words
match the words the class actually struggled with? Which word
would you have picked instead? Is there a sentence the tool
split that you would rather have kept whole?

**What would change the code:** if children stumble on a word
the glossary does not define, that word goes in the glossary. If
a split sentence confuses the retelling, that split rule gets a
tighter guard. If the retelling loses a fact the validator said
was kept, the validator has a hole and the case goes in the test
file first, then the fix.

## Architecture

```mermaid
flowchart LR
    A[Text in<br/>POST /learn/simplify] --> B[Validation<br/>empty / too long /<br/>bad age_group /<br/>blocklisted word]
    B --> C[Simplify]
    C -->|LLM key set| D[LLM, temp 0<br/>keep every fact]
    C -->|no key| E[Rule-based fallback<br/>split + synonyms]
    D --> F[Output validation<br/>numbers + names kept,<br/>not much longer, no<br/>blocklisted word,<br/>no fragments]
    F -->|fail, retry twice| D
    F -->|fail twice / LLM error| E
    E --> G[Key words +<br/>read-aloud script +<br/>formatting hints +<br/>reading metrics]
    F -->|pass| G
    G --> H[Response<br/>original + simplified<br/>+ mode label]
    B -.-> I[Observability<br/>trace id +<br/>per-stage latency]
    C -.-> I
```

## Results (verified 2026-12-02, `evaluation.md`)

All 4 sample passages, age group 7–9. Two modes, both measured
live — the LLM path was run for the first time in this round
(gemini-3.5-flash-lite):

- **Fallback mode (no key): average words per sentence 26.5 →
  8.10, with 0 fragments and 0 long sentences in 49 sentences.**
  The third round added seven guarded rewrites (a leading time
  phrase moves to the end of its clause, a trailing phrase of
  place splits off with its head noun, an appositive splits into
  "It was ...", a compound subject distributes its verb phrase, a
  trailing "after" becomes "It was after ...", a purpose infinitive
  becomes "wanted to ...", and "with <group> on board" splits
  off), so every long sentence is now shortened. The fifth round
  added a controlled ellipsis to the compound-subject split
  ("Buzz Aldrin did too, on 20 July 1969." — the date stays, the
  antecedent is the immediately preceding sentence), so the
  repeated verb phrase count fell from 3 to 2; the two repeats
  that remain are in the story, where the antecedent is not the
  immediately preceding sentence, so the rule deliberately does
  not fire. The old fallback's 6.31 was achieved by breaking
  sentences into fragments, so it is not comparable.
- **LLM mode (with key):** see `evaluation.md` for the latest
  live numbers — the fourth round made the validator check
  sentence length and hard words, report all failures at once,
  and retry twice, and three repeated live runs gave 9/12 LLM
  with 0 long sentences in all 166 sentences in both modes. The
  fifth round added a sentence-level retry (only the failing
  sentences are retried, not the whole passage) and grew the
  hard-word list from words the model actually kept; a clean
  three-run live re-measurement was blocked on 2026-12-02 by the
  shared key hitting its daily rate limit (429 on every call —
  see `evaluation.md`), so the fifth round's live LLM rate is
  reported honestly as unmeasured, not as a number.
- **Facts preserved in both modes: numbers 12/12, names 23/23.**
- Key words extracted: 5 per passage; **20/20 have a definition**
  from the built-in glossary (70 entries).
- Failure cases all behave: empty text 400, over-limit text 400,
  disallowed word 400; the LLM validation-failure path is covered
  by a unit test (bad LLM output three times → honest fallback),
  and a second test pins that the retry is told the exact reason.

## Limitations (honest)

- The rule-based synonym list is small and fixed (42 entries); most
  hard words a child meets are not in it, and only the LLM path can
  simplify those. The validator's hard-word list is 38 words, grown
  in the fifth round from words the model actually kept in live runs
  and probes.
- The readability metrics are simple counts (words per sentence,
  word length), not a validated reading test — a short sentence can
  still be hard, and a long one can still be easy.
- The rule-based splitter is extractive: it only cuts and rewrites
  with guarded rules, so it cannot truly rephrase the way the LLM
  does. It now shortens every long sentence (0/49 over 12 words),
  but two of its new splits lose a nuance: "Sara and her mother"
  becomes two separate sentences, and a purpose infinitive becomes
  "wanted to ...". The splitter no longer makes fragments, which
  was the old version's worst fault.
- The validator catches an invented sentence by word overlap, a
  changed perfect tense — including the past perfect progressive
  ("had been running" must stay "had run", not "ran") — a sentence
  over 12 words, and a kept hard word — but it cannot catch a
  plain progressive turned into a simple past ("was running" ->
  "ran"), which was investigated and deliberately left alone:
  "ran" is a valid simplification of "was running" for a child,
  and there is no progressive verb in the passages. It did not
  invent a fact on any of the 4 full passages.
- No real user testing was done (see "How I would validate this with
  real users" above).
- The prototype does no speech (no text-to-speech, no speech
  recognition) and no OCR — the read-aloud script is text with pause
  markers, meant to be read by a person or fed to a TTS tool.

## Re-running the evaluation

From the repo root: `pytest tests/problem4_inclusive/test_problem4.py -q`
(62 passed, 1 skipped — the LLM test needs a key; live count with a
key in `evaluation.md`). The evaluation numbers in `evaluation.md` come from running
the simplifier over all 4 passages in `sample_passages/` via the
test client, age group 7–9, in both modes (fallback, and LLM live
with a key).

*AI assistance disclosure: I used AI assistance tools as a helper for scaffolding code and drafting documentation; I reviewed and edited everything myself, ran the code and evaluations myself, and rewrote the docs in my own words.*
