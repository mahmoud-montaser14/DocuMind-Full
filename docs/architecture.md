# Architecture

Five standalone problems, one thin launcher. Each problem is a
self-contained package that opens and runs alone — no problem imports
the other, and there is no shared top-level package. The root `main.py`
only mounts all five routers together for a single demo server.

```mermaid
flowchart LR
    Q[User query / document] --> V[Validation & limits]
    V --> RW[Follow-up rewriting: resolve references from history, before retrieval]
    RW --> RET[Hybrid retrieval: embeddings + keyword + rerank + threshold]
    RET -->|no chunk above threshold| ABSTAIN[Abstain: "I don't know from these documents"]
    RET -->|chunks pass| GEN[Grounded generation: temp 0, citations required, structured output]
    GEN --> VAL[Schema + citation validation & repair]
    VAL -->|invalid| REPAIR[One repair retry, then abstain / partial]
    VAL -->|valid| OUT[Answer + sources + confidence + trace id]
    GEN -.-> OBS[Observability: latency, cost, scores, full trace per request]
    RET -.-> OBS
```

> The diagram above is the pipeline as built. Follow-up rewriting
> (added 2026-11-30, see Problem 1) is implemented; the Think Like a
> GenAI Engineer document (`think-like-a-genai-engineer/think-like-a-genai-engineer.md`) still
> proposes a circuit breaker as a next step, not as an implemented
> component. The diagram is the shared validate → retrieve/generate →
> validate → abstain-or-answer shape; Problems 2, 3 and 4 follow the
> same shape with their own steps, detailed in their sections below.

## Problem 1 — RAG / Document QA

Upload PDF/TXT → type check (`.pdf`/`.txt` only) → size check (10 MB
per file, HTTP 413) → save to the shared `uploads/` folder at the
repo root as `<8-digit-random>_<original-name>` (collision-checked,
never overwrites; see decisions 8–9) → chunk (~2,000 chars, 200
overlap; sentences also split on the Arabic ؟) → hashed embeddings
(local baseline; swap via `EMBEDDING_PROVIDER`) — the tokenizer
covers Arabic letters/digits (U+0600–U+06FF, minus Arabic
punctuation), removes English + Arabic stopwords and normalises
Arabic spelling (alef variants, ة/ى, diacritics, Arabic-Indic
digits), so Arabic questions and documents retrieve instead of
scoring ~0 (decision 10) → follow-up rewriting (short questions with no
topic tokens of their own are rewritten from the previous Q/A
*before* retrieval — LLM rewrite when a key is available,
deterministic prepend otherwise; Arabic reference words الثاني /
الأول / الجزء / الآخر and an attached leading و are recognised; the rewritten question is used for
retrieval and generation and reported as `rewritten_question`) →
hybrid retrieval (dense + keyword, rerank, threshold 0.12) → grounded
generation (temperature 0, citations required, paraphrases count as
the same topic) or abstention → answer + citations + trace id.
Conversation history keeps the last Q/A pair for follow-ups. The
upload response reports the saved filenames (`saved_files`, and
`saved_as` per document). On startup the server re-indexes the shared
`uploads/` folder automatically (`load_saved_uploads`, lifespan only —
never on import), so saved files never have to be re-uploaded; `GET
/qa/documents` lists what is indexed. `uploads/` is local-only
(gitignored); the search index itself is still in-memory per run, so
after a restart it is rebuilt from the folder.

## Problem 2 — Audio Intelligence

Upload WAV/MP3 → type check (`.wav`/`.mp3` only) → size check (25 MB
per file, HTTP 413) → content validation (stdlib `wave` header parse:
empty / truncated / corrupted → HTTP 400) → save to the shared
`uploads/` folder at the repo root as `<8-digit-random>_<original-name>`
(collision-checked, never overwrites; see decisions 8–9) → duration
from the WAV header (MP3 duration honestly `null`, never guessed);
over 10 minutes → HTTP 400 → real transcription with faster-whisper
(open-source Whisper, `base` model, CPU, int8, greedy decoding, word
timestamps — decision 11) → notes/summary. A file that passes
validation but cannot be decoded is removed from `uploads/` again.
Low-confidence segments are flagged `unclear` (average
log-probability below −0.5); sentences are rebuilt from the word
timestamps, and a sentence is unclear when its mean word probability
is below 0.75 — both thresholds set from the measured data, not
guessed. Unclear sentences are replaced by `[unclear]` in the notes
input and never become key points or action items; when every
segment is unclear the notes are withheld with a reason. Summarisation
is an LLM call (temperature 0, one repair retry) when a key is present,
or a labelled rule-based fallback otherwise (key points, action items
with owner/due, decisions, follow-up questions). Transcription time,
notes time and total time are measured separately and reported in the
response. The 2-minute sample (118.9 s) processes in 15.4 s locally
— well under the 60 s aim — with WER 0.050 on the clean meeting,
0.073 noisy, 0.413 muffled (notes withheld there).

## Problem 3 — Agentic Study Assistant

`POST /agent/chat` with `session_id` + `message` → a LangGraph
graph: a `route` node (deterministic router — keyword/regex intent
classification, not the LLM — plus a constrained LLM router as
fallback when the rules cannot decide the intent) → conditional
edges on the intent to one node per action (one of four tools:
`study_plan`, `explain_topic`, `generate_quiz`, `evaluate_answer`,
plus greeting / unknown / clarify nodes) → a `finalize` node →
structured response + a trace step with a reason for every action
chosen. The LLM is used only to enrich explanation/quiz content
when a key is present (one call, one retry, then the template
fallback, mode labelled honestly); before generating, the agent
retrieves a source note for the topic (`source_notes/`, one
hand-written factual note per bank topic) and the prompt tells
the model to use only the note's facts — the response reports
`"grounded": true` with the note's key, or `false` when no note
covers the topic. A generated quiz is verified by a second LLM
call that re-answers its own questions from the same note.
Session state is the graph's state, persisted by a SQLite checkpointer per
`session_id` (plan, quiz, score, history, pending clarification;
sessions expire after 24 h with no turns), so a session survives a
server restart; an ambiguous message returns a clarifying question
and stores what is missing, so the next message completes it; a
forced tool error retries once and then returns a graceful error;
`MAX_STEPS = 6` per request stops any loop. No uploads in this
problem. The graph was first built as the same state machine in
plain Python (decision 12); the LangGraph version (decision 22)
keeps the same routing rules, tools and response shape.

## Problem 4 — Inclusive Learning (reading support)

`POST /learn/simplify` with short text (+ optional `age_group`) →
validation (empty / over 2000 chars / disallowed word → HTTP 400) →
simplify (LLM when a key is present, deterministic rule-based fallback
otherwise: sentence splitting at safe breaks only, a 37-word synonym
dictionary) → output validation (every number/name from the original
must survive — a derived form counts, e.g. "Egyptians" for "Egypt";
output must not be much longer than the input; blocklist; no
fragmented sentences) → one retry, then the fallback → response
with simplified text, sentences, key words with simple definitions,
a read-aloud script with pause markers, dyslexia-friendly formatting
hints, and before/after readability counts. `GET /learn/sample`
returns a sample passage. Stateless per request, no accounts, no
PII, no uploads stored. No medical claims: this is not a diagnosis
or a treatment, and children with reading difficulties do not all
have identical needs (decision 13). The fallback keeps a long
sentence whole when it has no safe break, rather than making a
fragment (decision 24).

## Problem 5 — Document Extraction

Upload PDF → type check (`.pdf`/`.txt` only) → size check (10 MB per
file, HTTP 413) → save to the shared `uploads/` folder at the repo
root as `<8-digit-random>_<original-name>` (collision-checked, never
overwrites; see decisions 8–9) → text extraction (pypdf) → LLM
extraction as JSON → Pydantic validation → one repair retry → partial
result with `null` + reason for missing fields. Without an LLM key, a
labelled rule-based fallback extracts the standard invoice fields.
The LLM extraction prompt is language-agnostic, so it also reads an
Arabic invoice (`sample_docs/invoice-arabic-001.txt`, verified
2026-11-30); the rule-based fallback is English-only and returns
all-`null` for Arabic (decision 10).
The upload response reports the saved filename (`saved_as`). The
shared `uploads/` folder is local-only (gitignored). Problem 5 is
stateless per upload (no index to rebuild), but its files land in the
same shared folder, and Problem 1 auto-loads everything in it on
startup — see decision 9.

## Utilities, duplicated per problem

There is no shared `common/` package. Each problem carries its own
copy of the utilities it needs, duplicated deliberately so the folder
runs alone (see decision 7 in `decisions.md`):

- Problem 1: `chunking`, `embeddings` (content-hash cache), `llm`
  (timeouts, bounded retries, pinned model), `pdf_loader` (validation,
  size limits), `logging_config` (trace id, per-stage latency).
- Problem 2: `audio` (WAV validation, duration, silence), `notes`
  (transcript segmentation, rule-based notes), `llm`,
  `logging_config` (same copies).
- Problem 3: `agent` (deterministic router, session state, trace),
  `tools` (four study tools + question/explanation banks), `llm`,
  `logging_config` (same copies).
- Problem 4: `simplify` (rule-based simplifier, key words,
  read-aloud script, LLM output validation), `llm`,
  `logging_config` (same copies).
- Problem 5: `llm`, `pdf_loader`, `logging_config` (same copies).

## Repo layout

```
problem1_rag/            # standalone: app, retrieval, prompts, own utils,
                         # sample_docs (5: 4 English + 1 Arabic), evaluation.md, tests, README
problem2_audio/          # standalone: app, audio, notes, own utils,
                         # sample_audio (clear/noisy/unclear/silence + corrupted),
                         # evaluation.md, tests, README
problem3_agent/          # standalone: app, agent, tools, own utils,
                         # evaluation.md, tests, README
problem4_inclusive/      # standalone: app, simplify, own utils,
                         # sample_passages (4), evaluation.md, tests, README
problem5_extraction/     # standalone: app, extraction, schemas, own utils,
                         # sample_docs (11 invoices: 10 English + 1 Arabic), evaluation.md, tests, README
uploads/                 # ONE shared uploads folder for Problems 1, 2 and 5
                         # (created on first upload; local-only, gitignored;
                         # Problem 1 auto-loads it on startup; Problems 3
                         # and 4 take no uploads)
think-like-a-genai-engineer/   # mandatory challenge document + README
docs/                    # architecture.md, decisions.md, demo-script.md
tools/                   # run_evaluations.py, run_llm_evaluations.py
main.py                  # thin launcher mounting all five routers (demo only)
requirements.txt         # also copied into each problem folder
```
