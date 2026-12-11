# Problem 1 — Intelligent Document Retrieval and Question Answering (RAG)

I built this problem to be self-contained: everything it needs lives in this
folder. It does not import Problem 5 or any shared package.

## What it does

Upload PDF/TXT documents, then ask questions. I made the answers grounded in
the retrieved chunks, with citations — or the system abstains when the
documents do not contain the answer. I rewrite follow-up questions from the
previous Q/A *before* retrieval, so "And what about the second one?" works.
Questions and documents can be in English or Arabic: my tokenizer covers
Arabic letters/digits (U+0600–U+06FF), removes Arabic stopwords, normalises
alef/teh-marbuta/diacritics, and light-stems Arabic morphology (ال and
attached prefixes stripped, ون/ين/ان/ات plurals, أيام → يوم), so
"كم يوم إجازة سنوية يستحق الموظف؟" retrieves
`sample_docs/arabic-leave-policy.txt` (25 days) instead of abstaining
— see "Arabic support" below.

## Run it alone

```bash
cd src/problem1_rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Optional: a real LLM for grounded generation (OpenAI-compatible).
# Without a key it still runs end-to-end in labelled fallback mode
# (extractive answer = top retrieved chunk + citation).
# Three ways to configure it (checked in this order — see .env.example):
# 1. Gemini (default): only LLM_API_KEY — endpoint and model default
#    to Gemini's OpenAI-compatible endpoint + gemini-3.5-flash-lite.
# 2. OpenAI: OPENAI_API_KEY — endpoint https://api.openai.com/v1,
#    model gpt-4o-mini (or set LLM_MODEL).
# 3. Custom endpoint: LLM_BASE_URL + LLM_API_KEY (or OPENAI_API_KEY)
#    + LLM_MODEL.
# Verified working model with Gemini (2026-11-30): gemini-3.5-flash-lite
# Easiest way: copy .env.example to .env in this folder (or the repo
# root) and put your real key in it — the app loads .env on startup.
# Or set the variables directly:
export LLM_API_KEY=<your key>
export LLM_MODEL=gemini-3.5-flash-lite
export LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/

python run.py
# Docs: http://127.0.0.1:8000/docs
```

## Endpoints

| Endpoint | What it does |
|---|---|
| `POST /qa/upload` | Upload PDF/TXT documents, build the index — each file is saved to the shared `uploads/` folder at the repo root as `<8-digit-random>_<original-name>` (response: `saved_files`, `saved_as` per document) |
| `POST /qa/ask` | Ask a question; grounded answer + citations, or abstention |
| `GET /qa/documents` | List what is currently indexed (doc_id + chunk count) |
| `GET /health` | Health check |

Upload limits: only `.pdf` and `.txt` files, max 10 MB per file
(anything else: HTTP `400`; oversized: HTTP `413`). I run the checks in
order — type, then size, then content — so a rejected file is never
saved or indexed, and one rejected file in a multi-file request
rejects the whole request. If the generated name already exists in
the shared `uploads/` folder, I draw a new random number (up to 10
attempts); an existing file is never overwritten. The shared
`uploads/` folder is local-only and gitignored — delete a file from
that folder (and restart) to remove it. On startup the server
re-indexes everything in `uploads/` automatically, so saved files
never have to be re-uploaded after a restart. Note: the folder is
shared with Problem 5, so invoices uploaded there are indexed here
too — see decision 9 in `docs/decisions.md`.

## Files in this folder

| File | What it is |
|---|---|
| `app.py` | `/qa` router, follow-up rewriting, history |
| `retrieval.py` | Hybrid retrieval (embeddings + keyword, rerank, threshold 0.12) |
| `prompts.py` | Grounding prompt, citations, abstention |
| `chunking.py` | Recursive chunking (~2,000 chars, 200 overlap) |
| `embeddings.py` | Hashed bag-of-words embeddings + vector store |
| `llm.py` | OpenAI-compatible LLM client (temp 0, timeouts, retries, 7 s throttle) |
| `llm_config.py` | LLM endpoint/model/key resolver: custom LLM_BASE_URL, else OpenAI key, else Gemini defaults; no key → fallback |
| `pdf_loader.py` | PDF/TXT extraction, validation, size limits |
| `logging_config.py` | Trace id, per-stage latency logging |
| `run.py` | Standalone server (this problem only) |
| `sample_docs/` | 5 sample documents: 4 English for the golden set + `arabic-leave-policy.txt` (Arabic leave policy, 25 days annual leave, 5 days max carry-over) |
| `../uploads/` | Shared uploads folder at the repo root, `<8-digit-random>_<name>` — local-only, gitignored; auto-loaded on startup |
| `evaluation.md` | 20-query golden-set results (expanded 2026-12-02) + Arabic morphology before/after |
| `run_expanded_eval.py` | The 20-query eval runner (Problem-1-only app; raw JSON: `expanded-eval-20q-*.json` in this folder) |
| `tests/problem1_rag/test_problem1.py` | Tests — run from the repo root: `pytest tests/problem1_rag/ -q` |

## Arabic support (2026-11-30, decision 10 in `docs/decisions.md`)

- **Retrieval:** `embeddings.py` tokenises Arabic letters/digits
  (U+0600–U+06FF block, minus Arabic punctuation such as ؟ ، ؛ so
  they cannot glue to a word), removes a set of Arabic stopwords
  (ما، من، في، إلى، على، عن، أن، إن، هل، كيف، متى، أين، لماذا، هو،
  هي، كان، يكون، هذا، هذه، ذلك، التي، الذي، مع، بعد، قبل، عند، بين،
  دون، لكن، ثم، أو، و، …) and normalises alef variants → ا, ة → ه,
  ى → ي, diacritics/tatweel removed, Arabic-Indic digits ٢٥ → 25.
  Since 2026-12-02 it also light-stems (`_stem_arabic`, at index
  and query time): ال and attached prefixes stripped (والاجازه /
  بالحد / للإجازة → اجازه / حد), ون/ين/ان/ات plurals stripped
  (موظفون / موظفين → موظف, اجازات → اجازه), يوما → يوم,
  أيام → يوم — measured before/after in `evaluation.md`
  (mean combined score on 12 Arabic probes 0.394 → 0.660).
  I made `retrieval.py` and the follow-up detection in `app.py` share the
  same `tokenize()` helper, so a query is tokenised exactly the way
  indexed chunks were. English tokenisation is unchanged (verified
  by test + identical English golden-set scores).
- **Follow-ups in Arabic:** reference words include الثاني / الأول /
  الجزء / الآخر, and a leading attached و ("وماذا عن الجزء الثاني؟")
  is recognised, so Arabic follow-ups are rewritten from history
  before retrieval like the English Q4.
- **Chunking:** sentence splitting also breaks on the Arabic
  question mark ؟. `pdf_loader.py` needed no change (UTF-8 TXT;
  pypdf returns text as-is). A real Arabic PDF made with LibreOffice
  + Noto Sans Arabic extracts cleanly with pypdf (correct word
  order, no ligature corruption) — but that depends on the PDF
  having a proper text layer/ToUnicode map; a PDF without one can
  still come out reversed or garbled, and no reshaping is done here.
- **Try it:** upload `sample_docs/arabic-leave-policy.txt`, then ask
  `كم عدد أيام الإجازة السنوية التي يحصل عليها الموظفون؟` — expect a
  grounded answer with 25 days (fallback: the chunk verbatim; LLM:
  a concise Arabic sentence with citation). Ask
  `ما حالة الطقس في القاهرة غدا؟` — expect abstention. Ask the
  carry-over question, then `وماذا عن الجزء الثاني؟` — expect the
  follow-up rewritten and answered (the rest is forfeited / تفقد).
- **Limits (updated 2026-12-02):** retrieval is exact-token
  bag-of-words *with light stemming* — ال and attached prefixes
  (بـ/لـ/كـ/و/ف, double لل), plural/dual suffixes (ون/ين/ان/ات)
  and أيام → يوم now match across forms (see `embeddings.py`
  `_stem_arabic` and `evaluation.md` for before/after numbers).
  Still not handled: broken plurals outside a small map (كتب vs
  كتاب) and possessive suffixes other than ها/ه (إجازتي). A real
  embedding model would help more here than in English.

## Results (verified 2026-11-30, `evaluation.md`)

- **LLM, Gemini gemini-3.5-flash-lite, expanded 20-query set
  (2026-12-03, `evaluation.md`): 20/20 correct — the four
  previously unmeasured queries (Q12, Q17, Q18, Q19) are now
  measured and correct, and Q4 (ambiguous follow-up) now answers
  with both policies, labelled (7 days English + 5 days Arabic);
  citation precision 12/12 in the Dec 3 full run, functional
  abstention 4/4, recall@5 16/16.** The old 10-query headline was
  10/10 on 2026-11-30; on the original 10 queries the LLM scores
  10/10 again after the fix.
- Fallback (no key), expanded 20-query set: 15/20 correct, 1
  partial, 4 wrong — recall@5 16/16, abstention gate 1/4.
- **Arabic morphology (2026-12-02):** light stemming at index
  and query time (ال/prefixes stripped, ون/ين/ان/ات plurals,
  أيام → يوم, …) — mean combined score on 12 Arabic probes
  0.394 → 0.660, mean keyword score 0.630 → 0.914; the two
  probes that used to abstain (0.106, 0.000) now score 0.764 and
  0.496. English scores byte-identical.

## Re-running the evaluation

From the repo root: `python src/tools/run_evaluations.py` (fallback) or
`python src/tools/run_llm_evaluations.py` (real Gemini LLM) — the
original 10-query set. Raw JSON goes
to `eval-results/` at the repo root (gitignored). The expanded
20-query set lives in this folder instead:
`HF_HUB_OFFLINE=1 python src/problem1_rag/run_expanded_eval.py`
(fallback) or `src/problem1_rag/run_expanded_eval_llm.py` (real Gemini
LLM); raw JSON is `src/problem1_rag/expanded-eval-20q-*.json`.

*AI assistance disclosure: I used AI assistance tools as a helper for scaffolding code and drafting documentation; I reviewed and edited everything myself, ran the code and evaluations myself, and rewrote the docs in my own words.*
