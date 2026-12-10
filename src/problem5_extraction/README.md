# Problem 5 — Intelligent Document Understanding and Structured Data Extraction

I built this problem to be self-contained: everything it needs lives in this
folder. It does not import Problem 1 or any shared package.

## What it does

Upload a PDF invoice, get structured JSON validated against a Pydantic
schema. I made missing fields come back as `null` + reason — never invented.
Scanned/image PDFs and corrupted files are rejected with HTTP 400.
An Arabic invoice (`sample_docs/invoice-arabic-001.txt`) extracts
fully with the real LLM, and since 2026-12-02 also with the rule-based
fallback, which now has an Arabic regex path — see "Arabic support" below.
Every result also carries `consistency_warnings`: a total that does not
match the line items, or a date that is not a real ISO date, is flagged
instead of silently accepted.

## Run it alone

```bash
cd src/problem5_extraction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Optional: a real LLM for extraction (OpenAI-compatible).
# Without a key it still runs end-to-end in labelled fallback mode
# (rule-based extraction).
# Three ways to configure it (first match wins) — see .env.example:
#   1. Gemini (default): just LLM_API_KEY — endpoint and model
#      default to Gemini (gemini-3.5-flash-lite).
#   2. OpenAI: just OPENAI_API_KEY — endpoint defaults to
#      https://api.openai.com/v1, model to gpt-4o-mini.
#   3. Custom endpoint: LLM_BASE_URL + LLM_MODEL + a key
#      (LLM_API_KEY or OPENAI_API_KEY).
# Easiest way: copy .env.example to .env in this folder (or the repo
# root) and put your real key in it — the app loads .env on startup.
# Or set the variables directly:
export LLM_API_KEY=<your Gemini key>
# (LLM_MODEL and LLM_BASE_URL are optional — the Gemini defaults
# above apply when they are unset.)

python run.py
# Docs: http://127.0.0.1:8000/docs
```

## Endpoints

| Endpoint | What it does |
|---|---|
| `POST /extract/upload` | Upload a PDF/TXT invoice, get structured JSON — the file is saved to the shared `uploads/` folder at the repo root as `<8-digit-random>_<original-name>` (response: `saved_as`) |
| `GET /health` | Health check |

Upload limits: only `.pdf` and `.txt` files, max 10 MB per file
(anything else: HTTP `400`; oversized: HTTP `413`). I run the checks in
order — type, then size, then content — so a rejected file is never
saved. If the generated name already exists in the shared `uploads/`
folder, I draw a new random number (up to 10 attempts); an
existing file is never overwritten. The shared `uploads/` folder is
local-only and gitignored — delete a file from that folder to remove
it. Problem 5 itself is stateless per upload (no index to rebuild),
but its files land in the same shared folder, and Problem 1
auto-loads everything in that folder on startup — see decision 9 in
`docs/decisions.md`.

## Files in this folder

| File | What it is |
|---|---|
| `app.py` | `/extract` router |
| `extraction.py` | LLM extraction + validation + one repair retry; rule-based fallback (English + Arabic regex) |
| `schemas.py` | Pydantic invoice schema (`null` + reason for missing fields; `consistency_warnings` for total/date checks) |
| `llm.py` | OpenAI-compatible LLM client (temp 0, timeouts, retries, 7 s throttle); resolves endpoint/model/key from env — Gemini default, OpenAI key, or custom `LLM_BASE_URL` (see `.env.example`) |
| `pdf_loader.py` | PDF/TXT extraction, validation, size limits |
| `logging_config.py` | Trace id, per-stage latency logging |
| `run.py` | Standalone server (this problem only) |
| `sample_docs/` | 14 sample invoices (10 English: clean, missing-field, ambiguous, scanned, corrupted + 1 Arabic: `invoice-arabic-001.txt` + 3 consistency probes: `invoice-011-inconsistent-total.txt`, `invoice-012-invalid-date.txt`, `invoice-arabic-002-inconsistent.txt`) |
| `../uploads/` | Shared uploads folder at the repo root, `<8-digit-random>_<name>` — local-only, gitignored |
| `evaluation.md` | 12-document evaluation results (8 English + Arabic + 3 consistency probes), fallback and LLM, incl. consistency-check results |
| `tests/problem5_extraction/test_problem5.py` | Tests — run from the repo root: `pytest tests/problem5_extraction/ -q` |
| `tests/test_llm_config.py` | LLM config-resolution tests (no real API calls) |

## Arabic support (2026-11-30, decision 10 in `docs/decisions.md`; fallback added 2026-12-02)

- **LLM path:** the extraction prompt is language-agnostic, so the
  LLM reads the Arabic invoice and returns the same JSON schema —
  I verified this on 2026-11-30 with Gemini gemini-3.5-flash-lite (1 call):
  INV-2026-101, 2026-11-20, شركة النيل للتوريدات, شركة القاهرة
  للتقنية, total 1750.00 EGP, 2 line items, no missing fields.
- **Rule-based fallback (no key): Arabic regex path since 2026-12-02.**
  It matches the Arabic labels (فاتورة رقم / التاريخ / البائع /
  المشتري / العملة / الإجمالي) and item lines (`- <وصف>، الكمية <n>،
  سعر الوحدة <price>`), normalises Arabic-Indic digits (١٧٥٠٫٠٠ →
  1750.00) and DD/MM/YYYY dates to ISO. Verified 2026-12-02, no key:
  the Arabic invoice extracts **6/6 scalar fields + 2/2 line items**,
  no warnings — it used to return every field `null`. The mode is
  labelled `rule-based-fallback-arabic`, so the evaluator can tell
  which path produced the result. Pinned by
  `test_arabic_invoice_fallback_extracts` (the old
  `test_arabic_invoice_fallback_cannot_extract` was replaced when
  the limitation was fixed).
- No code change was needed in `extraction.py` for Arabic in the LLM
  path — only the sample invoice and the two tests above. The
  fallback Arabic path is new code in `extraction.py`
  (`_rule_based_arabic`).

## Consistency checks (2026-12-02)

Every result, from the LLM or the fallback, runs cheap consistency
checks and reports them in `consistency_warnings` — a warning never
changes a value:

- **Total vs line items:** the printed total must equal the sum of
  the items (tolerance 0.01). Skipped when the total or the items are
  missing, and skipped when the text mentions tax / subtotal /
  discount / shipping — invoice-005 legitimately prints Subtotal 900
  + Tax 90 = Total 990, so flagging its 900 vs 990 would be a false
  positive.
- **Date:** must be a real calendar date in ISO YYYY-MM-DD; a
  non-ISO string or an impossible date (2026-02-30) is flagged, and
  the printed value is kept.

Proved with three new sample docs: `invoice-011-inconsistent-total`
(total 2000, items sum 1750) and `invoice-012-invalid-date`
(2026-02-30) are both flagged with the LLM; the Arabic
`invoice-arabic-002-inconsistent` is flagged even without a key,
because the Arabic fallback extracts line items. The English
fallback still extracts no line items, so the total check cannot
run on an English invoice without a key — see `evaluation.md`.

## Results (verified 2026-11-30, updated 2026-12-02, `evaluation.md`)

- **LLM, Gemini gemini-3.5-flash-lite: 48/48 scalar fields = 100%,
  line_items 13/13 correct** (original 8 English docs, unchanged).
  On the full 12-doc set incl. the new probes: **72/72 scalar,
  21/21 line items**, with 3 consistency warnings fired (011,
  012, Arabic-002) and 0 false positives (005 correctly accepted).
- Fallback (no key): 41/48 = 85.4% of scalar fields on the original
  8 English docs (unchanged), `line_items` 0/8 — rule-based
  extraction cannot do English line items, documented in
  `evaluation.md`. On the full 12-doc set: 65/72 scalar, 4/21 line
  items (the Arabic ones).
- **Arabic invoice (2026-11-30, fallback fixed 2026-12-02):** LLM —
  6/6 scalar fields + 2/2 line items correct. Fallback — **6/6 +
  2/2** (was 0/6, all `null`, English-only regex).

## Re-running the evaluation

From the repo root: `python src/tools/run_evaluations.py` (fallback) or
`python src/tools/run_llm_evaluations.py` (real Gemini LLM). Raw JSON goes
to `eval-results/` at the repo root (gitignored).

*AI assistance disclosure: I used AI assistance tools as a helper for scaffolding code and drafting documentation; I reviewed and edited everything myself, ran the code and evaluations myself, and rewrote the docs in my own words.*
