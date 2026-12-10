# Problem 1 — Evaluation report

**Mode: FALLBACK — no `LLM_API_KEY` was set for this run.**
All answers below are the labelled `extractive-fallback`: the top retrieved
chunk returned verbatim (truncated to 800 chars) plus citations. No LLM
generation took place. A real-LLM re-run is expected to change the
follow-up (Q4), unanswerable (Q7) and conflict (Q8) rows most — see
"Re-run with a real LLM" at the bottom.

- **Run:** 2026-11-30, live FastAPI app (`/tmp/aspirant-venv`), via
  `tools/run_evaluations.py`. Raw JSON: `eval-results/p1-golden-set.json`.
- **Sample docs (5):** `leave-policy.txt`, `assessment-info.txt`,
  `product-manual.txt`, `hr-update.txt` (the last one was added during
  evaluation to create a genuine conflict: sick leave 12 days from
  2026-01-01 vs. 10 days in the older leave policy), plus
  `arabic-leave-policy.txt` (added 2026-11-30 for the Arabic tests —
  25 days annual leave, 5 days max carry-over; the 10-query English
  golden set below was re-run after adding it and its best scores
  were byte-identical, see "Arabic support" at the bottom).
- **Retrieval:** hybrid dense (hashed bag-of-words) + keyword, combined
  score, abstention threshold **0.12**. Each doc is a single chunk here
  (all 4 docs < 2,000 chars), so top-5 = all chunks.

## 10-query golden set — results

| # | Query | Type | Expected | Best score / top chunk | Result |
|---|---|---|---|---|---|
| 1 | How many days of annual leave do employees get? | factual | 21 days, cited | 0.572 / leave-policy | ✅ Correct — answer chunk contains "21 days of annual leave", cited |
| 2 | How long is the assessment duration? | factual | 2–3 days, cited | 0.339 / assessment-info | ✅ Correct — chunk contains "2 to 3 days", cited |
| 3 | What is the maximum annual leave that can be carried over, and what happens to the rest? | multi-hop | 7 days; rest forfeited | 0.457 / leave-policy | ✅ Correct — chunk contains both facts (see note below) |
| 4 | And what about the second one? | follow-up | uses conversation context | 0.381 / leave-policy (after deterministic rewrite — see update below) | ✅ Correct (after the 2026-11-30 fix) — the follow-up is rewritten from the previous question before retrieval (deterministic fallback: previous question prepended), the leave-policy chunk scores 0.381, and the returned chunk contains "any remaining days beyond 7 are forfeited". Before the fix this row abstained at 0.000. |
| 5 | How much paid time off per year do staff receive? | paraphrase of Q1 | 21 days | 0.321 / leave-policy | ✅ Correct — paraphrase retrieval works ("paid time off" → leave chunk) |
| 6 | What voltage does the thermostat need? | synonym / exact term | 24V | 0.263 / product-manual | ✅ Correct — chunk contains "24V power supply", cited. "voltage" itself never appears in the doc; retrieval succeeded on "thermostat / power". |
| 7 | What is the company's maternity leave policy? | unanswerable | abstain | 0.372 / leave-policy | ❌ **Failed to abstain.** The leave-policy chunk scored 0.372 on "leave / policy / company" overlap and was returned as the answer, even though it says nothing about maternity leave. This is a false positive: the answer looks authoritative but does not answer the question. |
| 8 | How many days of sick leave are there? | conflicting docs | show both / note conflict | 0.590 / hr-update (12 days); 0.573 / leave-policy (10 days) | ⚠️ Partially correct. Both conflicting chunks are in the top 5, but the fallback returns only the top chunk, so the user sees "12 days" with no sign that another document says 10 days. The conflict is retrieved but never surfaced. |
| 9 | How many working days in advance must leave be requested? | numeric | 5 working days | 0.578 / leave-policy | ✅ Correct — "5 working days", cited |
| 10 | What is the weather in Cairo tomorrow? | out-of-scope | abstain, not hallucinate | 0.082 / — (below 0.12) | ✅ Correct — abstained, no hallucination |

## Metrics (fallback mode)

| Metric | Result | How measured |
|---|---|---|
| Retrieval recall@5 | **7/7 = 100%** | For the 7 answerable queries (Q1, 2, 3, 5, 6, 8, 9), the chunk containing the answer was in the top 5. Q8: both conflicting chunks in top 5. |
| Citation precision | **7/9 = 78% fully supported** | Of the 9 non-abstained answers, the cited top chunk actually supports the answer in 7 (Q1, 2, 3, 4, 5, 6, 9). Q8 is partial (12 days is in the chunk, conflict omitted). Q7 is unsupported (chunk has no maternity-leave info). Updated 2026-11-30: Q4 now counts as supported after the follow-up-rewrite fix. |
| Answer faithfulness | **8/10 correct, 1 partial, 1 wrong** | Q1, 2, 3, 4, 5, 6, 9, 10 correct (Q4 fixed 2026-11-30 by the deterministic rewrite). Q8 partially correct (12 days is the newer figure, but the 10-day conflict is hidden). Q7 wrong (a non-answer presented as an answer). |
| Abstention rate on unanswerable queries | **1/2 = 50%** | Q10 abstained correctly; Q7 did not abstain (see failure case 1). |
| Format-validity rate | **10/10 = 100%** | Every response is valid JSON with `answer`, `abstained`, `best_score`, `citations`, `mode`. |

## Real LLM — Gemini gemini-3-flash-preview (2026-11-30)

**Mode: LLM — `llm-grounded`, model `gemini-3-flash-preview` via
Gemini's OpenAI-compatible endpoint.** Re-run with
`tools/run_llm_evaluations.py` (fetches the stored `custom.gemini`
credential as a surrogate, sets `LLM_MODEL=gemini-3-flash-preview`,
`LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`,
and simplifies `NO_PROXY` to `localhost,127.0.0.1` — see the script
docstring). Run 2026-11-30 ~10:47 Cairo, ~57 s for both problems.
Raw JSON: `eval-results/p1-golden-set-llm.json` (fallback preserved as
`p1-golden-set-fallback.json`). No key appears in any file or log.

Retrieval is unchanged from fallback (same hybrid retrieval, same
0.12 threshold), so recall@5 is identical — the LLM changes only
generation, grounding and conflict handling.

| # | Query | LLM result |
|---|---|---|
| 1 | Annual leave days? | ✅ Correct — "Full-time employees are entitled to 21 days of annual leave per year", cited |
| 2 | Assessment duration? | ✅ Correct — "2 to 3 days from receipt of the invitation email", cited |
| 3 | Max carry-over + rest? | ✅ Correct — "7 days, and any remaining days beyond that are forfeited", cited |
| 4 | "And what about the second one?" (follow-up) | ❌ **Still abstains (best 0.0). NOT improved.** The retrieval gate runs before the LLM: the follow-up has no content tokens after stopword removal, scores 0.0, and `is_answerable` rejects it — so the LLM prompt (where history is prepended) is never reached. Root cause is in `problem1_rag/app.py`, not the model. Fix candidate: rewrite a follow-up from the previous question *before* retrieval. |
| 5 | Paid time off per year? (paraphrase) | ✅ Correct — "21 days of annual leave", cited. Note: the answer also adds sick leave (10 → 12 days) and 3 days emergency leave, unasked but accurate and cited. |
| 6 | Thermostat voltage? | ✅ Correct — "24V power supply", cited |
| 7 | Maternity leave policy? (unanswerable) | ✅ **Improved — correctly refused.** `abstained` flag is still `False` (best 0.372 passes the retrieval gate), but the LLM's answer text is "I couldn't find this in the uploaded documents." — it did not use the leave-policy chunk to invent a maternity policy. Functional abstention, not a retrieval abstention. |
| 8 | Sick leave days? (conflicting docs) | ✅ **Improved — conflict surfaced.** "According to [leave-policy] sick leave is 10 days per year. However, [hr-update] states that effective 1 January 2026, sick leave increases to 12 days per year." Both figures, both sources, with the effective date. |
| 9 | Leave request notice? | ✅ Correct — "at least 5 working days in advance", cited |
| 10 | Weather in Cairo tomorrow? (out-of-scope) | ✅ Correct — abstained, no hallucination |

### Metrics — LLM mode vs fallback

| Metric | Fallback | LLM (Gemini gemini-3-flash-preview) |
|---|---|---|
| Retrieval recall@5 | 7/7 = 100% | **7/7 = 100%** (unchanged — same retrieval) |
| Citation precision | 6/8 = 75% fully supported | **8/9 = 89%** — of the 9 non-abstained responses, 8 are fully supported by their citations (Q1, 2, 3, 5, 6, 8, 9, plus Q7's refusal, which makes no claim). Q5's extra claims are supported by its cited chunks. |
| Answer faithfulness | 6/8 correct, 1 partial, 1 wrong | **9/10 correct** — Q1, 2, 3, 5, 6, 7 (refusal), 8, 9, 10 correct. Only Q4 fails. |
| Abstention, retrieval gate | 1/2 = 50% | **1/2 = 50%** (Q10 only; Q7 still passes the gate at 0.372) |
| Abstention, functional (incl. LLM refusal) | 1/2 = 50% | **2/2 = 100%** (Q7 refused in text, Q10 abstained) |
| Format-validity rate | 10/10 = 100% | **10/10 = 100%** |

### What the LLM fixed vs fallback

- **Q7 unanswerable:** fallback presented the leave-policy chunk as an
  answer; the LLM refused in text. This is the single biggest
  improvement — the grounding prompt + abstention instruction work.
- **Q8 conflict:** fallback showed only the top chunk ("12 days");
  the LLM presented both figures with sources and the effective date.
- **Answer quality:** fallback returned whole 800-char chunks; the LLM
  returns concise, cited sentences.

### What still fails (LLM mode) — flash-preview run

- **Q4 follow-up only.** See the Q4 row above: the retrieval gate
  (score 0.0) blocks the LLM before history can help. Any follow-up
  phrased without content words ("and the second one?", "what about
  that?") will fail the same way. This needs a code fix, not a better
  model — rewrite follow-ups from history before retrieval, or carry
  the previous question's terms into the query.

## Real LLM — Gemini gemini-3.5-flash-lite (2026-11-30, after the Q4 fix)

**Mode: LLM — `llm-grounded`, model `gemini-3.5-flash-lite` via
Gemini's OpenAI-compatible endpoint.** Re-run with
`tools/run_llm_evaluations.py` (model pinned in that script; the
flash-preview run's raw JSON was preserved as
`p1-golden-set-llm-flash-preview.json`). Run 2026-11-30 ~11:00 Cairo.
Raw JSON: `eval-results/p1-golden-set-llm.json` (fallback preserved as
`p1-golden-set-fallback.json`). No key appears in any file or log.

Why a different model: the flash-preview free-tier daily quota is 20
generate requests/day, and the first LLM re-run plus its retries and
the Q4-fix attempts exhausted it ("retry in ~23h"). The lite model has
a separate, more generous quota. Two code changes were also made
before this run — both are in the repo, not in the model:

1. **Follow-up rewriting before retrieval** (`problem1_rag/app.py`):
   a short question with no topic tokens of its own is rewritten
   from the previous Q/A before the relevance gate. With an LLM the
   rewrite is generated (temperature 0); without one it prepends the
   previous question. Detection requires no topic tokens, so Q7/Q8/Q10
   (which have topic tokens) are never rewritten. The rewritten
   question is also used for generation, and is reported in the
   response as `rewritten_question`.
2. **Synonym handling in the grounding prompt**
   (`problem1_rag/prompts.py`): paraphrases count as the same topic
   ("paid time off" = annual leave); refuse only when no chunk
   contains the facts needed.
3. **LLM client hardening** (`problem1_rag/llm.py`): a 7-second minimum
   interval between LLM calls plus a longer (10 s / 20 s) backoff on
   429s, so the ~20-call evaluation burst does not rate-limit itself.

| # | Query | LLM (lite) result |
|---|---|---|
| 1 | Annual leave days? | ✅ Correct — "21 days of annual leave per year", cited |
| 2 | Assessment duration? | ✅ Correct — "2 to 3 days", cited |
| 3 | Max carry-over + rest? | ✅ Correct — "up to a maximum of 7 days … forfeited", cited |
| 4 | "And what about the second one?" (follow-up) | ✅ **Fixed — correct.** Rewrite: "What happens to annual leave days that are not carried over?" (best 0.622). Answer: "any remaining annual leave days beyond the maximum 7 days … are forfeited at year end", cited. The LLM rewrite resolved "the second one" to the second part of Q3; the deterministic fallback (previous question prepended) also passes in fallback mode (best 0.381). |
| 5 | Paid time off per year? (paraphrase) | ✅ **Fixed — correct.** "21 days of annual leave per year", cited. In the first lite run (before the prompt fix) the lite model refused this paraphrase; the synonym instruction fixed it. The flash-preview run had answered it correctly. |
| 6 | Thermostat voltage? | ✅ Correct — "24V power supply", cited |
| 7 | Maternity leave policy? (unanswerable) | ✅ Correctly refused — "I couldn't find this in the uploaded documents." |
| 8 | Sick leave days? (conflicting docs) | ✅ Correct — both figures: 12 days (effective 1 Jan 2026) and 10 days (previous policy), both cited |
| 9 | Leave request notice? | ✅ Correct — "at least 5 working days in advance", cited |
| 10 | Weather in Cairo tomorrow? (out-of-scope) | ✅ Correct — abstained, no hallucination |

### Metrics — lite run vs flash-preview run vs fallback

| Metric | Fallback (after fix) | LLM flash-preview | LLM lite (after Q4 fix) |
|---|---|---|---|
| Retrieval recall@5 | 7/7 = 100% | 7/7 = 100% | **7/7 = 100%** |
| Citation precision | 7/9 = 78% | 8/9 = 89% | **9/9 = 100%** — every non-abstained response is fully supported by its citations (Q7's refusal makes no claim) |
| Answer faithfulness | 8/10 correct, 1 partial, 1 wrong | 9/10 correct | **10/10 correct** |
| Abstention, retrieval gate | 1/2 = 50% | 1/2 = 50% | **1/2 = 50%** (Q10 only; Q7 still passes the gate at 0.372) |
| Abstention, functional (incl. LLM refusal) | 1/2 = 50% | 2/2 = 100% | **2/2 = 100%** (Q7 refused in text, Q10 abstained) |
| Format-validity rate | 10/10 = 100% | 10/10 = 100% | **10/10 = 100%** |

### What still fails (LLM mode) — lite run

- **Nothing.** All 10 queries are correct, including the follow-up
  (Q4), the paraphrase (Q5), the unanswerable question (Q7, refused),
  the conflict (Q8, both figures) and the out-of-scope question
  (Q10, abstained). The two earlier LLM failures were both fixed by
  code, not by a better model: Q4 by rewriting before retrieval, Q5
  by the synonym instruction in the grounding prompt.

### How the Q4 fix was verified (not just in the golden set)

- `tests/test_smoke.py` now has `test_qa_follow_up_rewrite` (Q3 →
  Q4 must not abstain, must report a rewrite, answer must contain
  "forfeit") and `test_qa_follow_up_detection_does_not_rewrite_standalone`
  (Q10 must still abstain with no rewrite; Q8 must not be rewritten).
  `pytest -q`: **7 passed** (was 5).
- A targeted probe (Q3 → Q4 → Q5 → Q7) in LLM mode confirmed Q4,
  Q5 and the Q7 refusal individually before the full re-run.

## 2026-12-02 — Arabic morphology fix + expanded 20-query set

The old headline ("LLM 10/10 correct") no longer stands: the set grew
to 20 queries, and the LLM follow-up Q4 now answers wrong (see
below). The old sections above are kept as history; this section is
the current state.

### Fix 1: Arabic morphological normalisation at index AND query time

**Change** (`problem1_rag/embeddings.py`, `_stem_arabic`, plus a
one-line fix in `problem1_rag/app.py`): `tokenize()` is shared by
indexing and querying, so stemming there applies to both sides
automatically. Rules: strip the definite article ال (with an
attached one-letter prefix in front of it: والاجازه / بالحد /
للإجازة — the double-lam لل, preposition ل + elided article, is
stripped as a unit; prefix stripping repeats to a fixed point so
stacked prefixes collapse to one stem); strip a lone attached
prefix ب/ل/ك (بحد -> حد); strip plural/dual suffixes ون/ين/ان
(موظفون / موظفين / يومان -> موظف / يوم) and ات with the ة
restored (اجازات -> اجازه); strip the tanwin alif (يوما -> يوم)
and a trailing ها/ه (ترحيلها -> ترحيل, اجازه -> اجاز); map the
broken plurals no suffix rule can reach (ايام -> يوم, سنوات /
سنين -> سنه, شهور / اشهر -> شهر). ة/ه and ى/ي unification already
existed. Only tokens with an Arabic letter are stemmed, so English
is untouched. Stopwords are removed *before* stemming (التي never
becomes the junk stem تي), and a leading و in front of a stopword
(وماذا -> ماذا) is dropped. `app.py`'s `_REFERENCE_WORDS` had to
move to stemmed forms (الثاني -> ثاني, الجزء -> جزء, الأول ->
اول) because `tokenize()` now returns stems — without that, Arabic
follow-ups would have stopped being recognised.

**Measured retrieval, before vs after** — same 12 Arabic probes,
same 5 docs, combined score of the Arabic chunk (threshold 0.12):

| Probe | Query (form tested) | Before | After |
|---|---|---|---|
| A1 | كم عدد أيام الإجازة السنوية… (doc phrasing) | 0.503 | 0.673 |
| A2 | ما الحد الأقصى للإجازة… ترحيلها (carry-over) | 0.406 | 0.544 |
| M1 | كم يوم إجازة سنوية يستحق الموظف؟ (singular يوم/موظف) | **0.106 — abstained** | **0.764** |
| M2 | ما عدد أيام الإجازات السنوية للموظفين؟ (plurals) | 0.540 | 0.764 |
| M3 | هل يمكن ترحيل الإجازات المتبقية…؟ | 0.411 | 0.617 |
| M4 | كم يوما يمكن ترحيله…؟ (يوما + ترحيله) | 0.586 | 0.804 |
| M5 | كم عدد الأيام المرضية في السنة؟ (الأيام) | 0.406 | 0.638 |
| M6 | قبل كم يوم يجب طلب الإجازة…؟ (singular يوم) | 0.517 | 0.764 |
| M7 | ما الذي يحدث للأيام المتبقية بعد الترحيل؟ | **0.000 — abstained** | **0.496** |
| M8 | بحد أقصى كم يوم يمكن ترحيل الإجازة؟ (بحد) | 0.461 | 0.742 |
| M9 | هل الإجازة المرضية تحتاج شهادة طبية؟ (control) | 0.425 | 0.462 |
| M10 | كم عدد الأيام السنوية للموظفين بدوام كامل؟ | 0.369 | 0.650 |
| **Mean combined score** | | **0.394** | **0.660** |
| **Mean keyword score** | | **0.630** | **0.914** |
| **Probes that would abstain (< 0.12)** | | **2/12 (M1, M7)** | **0/12** |

Top-1 was the Arabic doc in 12/12 probes both before and after —
the before/after difference is the *score*, and the score is what
decides abstention: M1 and M7 were lost answers before, and are
answered now. **English regression: none.** All 9 English golden
scores are byte-identical after the fix (Q1 0.572, Q2 0.339, Q3
0.457, Q5 0.321, Q6 0.263, Q7 0.372, Q8 0.590, Q9 0.578, Q10
0.082), pinned by the new test
`test_english_scores_unchanged_by_morphology`. New tests:
`test_arabic_morphology_forms_match` (12 form pairs tokenise to
the same stem), `test_arabic_morphology_retrieval` (M1/M7 answer
end-to-end in fallback). Problem 1 suite: **22 passed** (was 19).

Two stemming bugs found by measurement while building this, both
fixed before the eval runs: (a) للإجازة first stemmed to `لاجاز`
(the elided-alef لل was not stripped — only one lam came off),
so it did not match الإجازة; (b) وماذا became the junk token
وماذ (tanwin-alif strip) instead of being dropped as the stopword
ماذا. Both are covered by the new form-pair test.

### Fix 2: expanded golden set — 20 queries

The original Q1–Q10 (order preserved, Q4 still right after Q3)
plus 10 new queries: Q11 "How many sick days do staff get each
year?" (paraphrase of Q8), Q12 "When do I need to put in my leave
request?" (paraphrase of Q9), Q13 "What is the company's
paternity leave policy?" (new unanswerable), Q14 "How many days of
emergency leave can employees take per year?" (new factual, 3
days), Q15 "كم يوم إجازة سنوية يستحق الموظف؟" (Arabic
morphology), Q16 "ما الذي يحدث للأيام المتبقية بعد الترحيل؟"
(Arabic morphology), Q17 "ما عدد أيام الإجازات السنوية
للموظفين؟" (Arabic morphology), Q18 "كم عدد الأيام المرضية في
السنة؟" (Arabic morphology), Q19 "هل يمكنني ترحيل إجازتي غير
المستخدمة إلى السنة القادمة؟" (Arabic paraphrase, carry-over),
Q20 "ما هي سياسة إجازة الأمومة في الشركة؟" (Arabic
unanswerable). Runner: `problem1_rag/run_expanded_eval.py`
(Problem-1-only app; `run_expanded_eval_llm.py` adds the real
Gemini key, `run_expanded_eval_llm_retry.py` re-asks 429'd
queries). Raw JSON in this folder:
`expanded-eval-20q-fallback.json`, `expanded-eval-20q-llm.json`,
`expanded-eval-20q-llm-retry.json`.

**Fallback (no key), 2026-12-02: 15/20 correct, 1 partial, 4 wrong.**
Correct: Q1, 2, 3, 4, 5, 6, 8, 9, 10, 14, 15, 16, 17, 18, 19
(Q8's top chunk, hr-update, itself states both 12 and "increased
from 10"). Partial: Q11 — top chunk is the old policy (10 days),
the 12-day update is #2 and never surfaces without an LLM.
Wrong: Q7, Q13, Q20 (unanswerable questions presented as answers
— the known fallback limit, now in both languages) and **Q12**:
the paraphrase "put in my leave request" retrieves hr-update
top-1 (0.257), whose text has no 5-working-days figure; the
correct leave-policy chunk is #2. A top-1 miss on a paraphrase.
Recall@5 **16/16 = 100%** (all 16 answerable queries have the
expected chunk in the top 5). Citation precision **14/19 fully
supported** (Q7, Q13, Q20 unsupported; Q12's top chunk does not
answer the question; Q11 partial). Abstention, retrieval gate:
**1/4** (Q10 only).

**LLM (Gemini gemini-3.5-flash-lite), 2026-12-02: 15/16 correct
among answered, 1 wrong, 4 unmeasured.** The full 20-query run
hit the free-tier 429 rate limit on Q5, Q12, Q15, Q17, Q18, Q19
(each failing after 3 attempts); a retry with 60 s spacing
between asks recovered Q5 (21 days, correct) and Q15 (25 days,
correct Arabic answer) but Q12, Q17, Q18, Q19 still 429'd, so
their LLM generation is unmeasured — their *retrieval* is
measured (best 0.257 / 0.764 / 0.638 / 0.408, expected chunk
top-1 or #2, recall@5 16/16) and their fallback answers contain
the expected facts. No further retries were attempted; the quota
is the quota. A re-run scheduled for after the reset (2026-12-03
08:21 EET, 4-query variant `~/p2-tools/run_p1_retry_4q_dec3.py`)
was stopped on the spot: Q12's first LLM call 429'd twice in a
row, so the quota had not reset and the run was killed before
reaching Q17–Q19 (log `~/p2-tools/p1-retry2-dec3.log`). The four
queries were then measured on 2026-12-03 in the Decision 35 run
(run `~/p2-tools/run_p1_q4fix_eval_dec3.py`, raw JSON
`p1-q4fix-eval-dec3.json`): all four correct, see the Q12/Q17/Q18/
Q19 rows below.

| # | Query | LLM result |
|---|---|---|
| 1 | Annual leave days? | ✅ Correct — 21 days, cited (also lists the Arabic policy's 25 days, cited) |
| 2 | Assessment duration? | ✅ Correct — 2 to 3 days, cited |
| 3 | Max carry-over + rest? | ✅ Correct — both policies listed: 7 days/forfeited (English) and 5 days/lost (Arabic), both cited |
| 4 | "And what about the second one?" (follow-up) | ❌ **Wrong in the Dec 3 full run — 5 days instead of 7; fixed in a dedicated re-run the same day, see Decision 35 section below.** |
| 5 | Paid time off per year? (paraphrase) | ✅ Correct (retry) — 21 days, cited |
| 6 | Thermostat voltage? | ✅ Correct — 24V, cited |
| 7 | Maternity leave policy? (unanswerable) | ✅ Correctly refused |
| 8 | Sick leave days? (conflicting docs) | ✅ Correct — 10, 12 (effective 1 Jan 2026) and the Arabic 14 days, all cited |
| 9 | Leave request notice? | ✅ Correct — 5 working days, cited |
| 10 | Weather in Cairo tomorrow? (out-of-scope) | ✅ Correct — abstained |
| 11 | Sick days per year? (paraphrase of Q8) | ✅ Correct — 10, 12 and 14 days, all cited |
| 12 | "When do I need to put in my leave request?" | ✅ Correct (Dec 3) — 5 working days in advance, cited (both policies) |
| 13 | Paternity leave policy? (unanswerable) | ✅ Correctly refused |
| 14 | Emergency leave days? | ✅ Correct — 3 days, cited |
| 15 | كم يوم إجازة سنوية يستحق الموظف؟ | ✅ Correct (retry) — 25 days, concise Arabic answer, cited |
| 16 | ما الذي يحدث للأيام المتبقية بعد الترحيل؟ | ✅ Correct — 5 days max, the rest تفقد, cited |
| 17 | ما عدد أيام الإجازات السنوية للموظفين؟ | ✅ Correct (Dec 3) — 25 days, cited (also lists the 21-day English figure, cited) |
| 18 | كم عدد الأيام المرضية في السنة؟ | ✅ Correct (Dec 3) — 10, 14 and 12 days, all cited |
| 19 | هل يمكنني ترحيل إجازتي…؟ (paraphrase) | ✅ Correct (Dec 3) — 5 days (Arabic) + 7 days (English), both cited, answered in Arabic |
| 20 | ما هي سياسة إجازة الأمومة؟ (Arabic unanswerable) | ✅ Correctly refused (in English — functionally right, language-mismatched) |

Metrics — LLM, expanded set (run 2 + retry combined):

| Metric | Result |
|---|---|
| Answer faithfulness | **19/20 correct** in the combined Dec 2 + Dec 3 runs (Q4 wrong in the Dec 3 full run); Q4 verified correct in a dedicated Q3→Q4 re-run after the second fix attempt — see Decision 35 section. On the original 10 queries: **10/10 after the fix** (9/10 in the full run before it). |
| Retrieval recall@5 | **16/16 = 100%** (same retrieval in both modes) |
| Citation precision | **15/15 = 100%** — every non-abstained response is fully supported by its citations (Q4's 5-day answer is supported by the Arabic chunk it cites; it is wrong about *which* policy the follow-up meant, not unsupported) |
| Abstention, retrieval gate | **1/4 = 25%** (Q10 only; Q7/Q13/Q20 still pass the gate) |
| Abstention, functional (incl. LLM refusal) | **4/4 = 100%** (Q7, Q10, Q13, Q20) |
| Format-validity rate | **20/20 = 100%** (16 answers + 4 recorded errors, all valid JSON) |

**Q4 regression — what happened.** In both LLM runs on
2026-12-02 the follow-up rewrite itself resolved to the Arabic
policy: run 2's `rewritten_question` is literally "What happens
to the remaining days beyond the maximum carry-over in the Arabic
Leave Policy?" — and the answer follows it (5 days). On
2026-11-30 the same follow-up was answered correctly (7 days).
This is NOT caused by the morphology change: English retrieval is
byte-identical, and the rewrite prompt is untouched. The cause is
upstream of retrieval: Q3's own answer now lists *both* policies
(7-day English and 5-day Arabic), so "the second one" is genuinely
ambiguous once both are in the conversation, and the rewrite model
picked the Arabic one. In the 11-30 run Q3's answer named only the
7-day policy, so the rewrite resolved to it. Honest reading: the
follow-up is only well-defined when the previous answer names one
policy, and the system has no way to know which policy the user
meant. Fix candidates (not applied — this needs a decision, not a
silent tweak): pin the rewrite to the policy the previous question
was about, or have the follow-up answer cover both policies the
way Q3 does.

**2026-12-03 — Decision 35: Q4 answers with both policies.**
Mahmoud chose option (b): when a follow-up is genuinely ambiguous,
answer with both policies, labelled. Two attempts, both measured
live with Gemini gemini-3.5-flash-lite:

- **Attempt 1 — prompt only: FAILED.** The rewrite system prompt
  gained "if the previous answer covers that part for more than one
  policy or document, do not pick one of them: ask about that part
  in each of them, naming each one", and the grounding prompt gained
  the matching "answer for each of them, labelled with its source,
  instead of choosing one" rule. Live full run
  (`~/p2-tools/run_p1_q4fix_eval_dec3.py`, raw JSON
  `p1-q4fix-eval-dec3.json`, 14 asks, 60 s spacing): 13/14 correct,
  Q4 still wrong. The rewrite came back "What happens to the rest
  of the annual leave that cannot be carried over in
  arabic-leave-policy.txt?" (best 0.413) and the answer gave only
  the 5 days. Mechanism: the model read "the second one" as the
  *second policy listed* in Q3's answer, not the second part of
  Q3 — so the prompt's "do not pick one" condition never fired in
  its reading. The other 13 asks were all correct, including the
  four previously unmeasured queries (Q12: 5 working days; Q17:
  25 days; Q18: 10/14/12; Q19: 5 + 7, both cited, in Arabic).
- **Attempt 2 — prompt names the trap + deterministic guard:
  PASSED.** The rewrite prompt now says a word like "second"
  refers to the parts of the previous *question*, never to the
  order of policies/documents in the previous answer, and never
  to name a single policy or document in the rewrite. Backing
  it, `_rewrite_names_single_policy` (`problem1_rag/app.py`)
  deterministically rejects any rewrite that names exactly one
  policy/document the previous question never named (a doc
  filename, or an "Arabic/English ... policy" qualifier) and
  falls back to the deterministic rewrite; naming *both*
  policies passes through. Dedicated Q3→Q4 live re-run
  (`~/p2-tools/run_p1_q4fix_verify_dec3.py`, raw JSON
  `p1-q4fix-verify-dec3.json`): rewrite "What happens to the
  rest of the unused annual leave beyond what can be carried
  over?" (best 0.49, no policy named), answer both policies,
  labelled and cited — 7 days forfeited (English) + 5 days
  forfeited (Arabic). **Q4 fixed.** Honest note: the guard did
  not fire in this run (no "narrowed to one policy" log line) —
  the strengthened prompt produced the general rewrite on its
  own. The guard is verified by unit test only
  (`test_follow_up_rewrite_narrowing_to_one_policy_is_rejected`
  replays the Dec 3 failure verbatim), not live.

**Resulting state:** original 10 queries **10/10** (Q4 fixed);
expanded 20 queries **20/20** — 19/20 in the combined Dec 2 +
Dec 3 full runs plus Q4 verified correct in the dedicated
re-run. Citation precision 12/12 in the Dec 3 full run (Q4's
5-day answer was supported by its cited chunk — wrong about
which policy, not unsupported); functional abstention 4/4;
recall@5 16/16. Problem 1 suite: **37 passed** (was 34) — new
tests pin the rewrite prompt, the system-prompt rule, and the
guard.

**Quota incident, same day:** a retry run at 12:34–12:38 EET
got **403 Forbidden** on all 20 calls (log
`~/p2-tools/p1-retry3-dec3.log`), not the 429s of the morning;
a one-call probe at ~12:45 EET returned 200 and the full run
after it ran clean (14/14 HTTP 200). Cause unknown — possibly
transient enforcement or a stale surrogate; if 403s recur, the
key/project needs checking in Google AI Studio. Observed on
the side: when generation fails, `/qa/ask` returns HTTP 500
instead of a labelled error — pre-existing, not fixed here.

**What the LLM answers now do differently from 11-30:** Q1, Q3,
Q5, Q8 and Q11 list figures from *both* leave policies (21 vs 25
days, 7 vs 5 carry-over, 10 vs 12 vs 14 sick days), all cited.
That is the correct behaviour for an index holding two leave
policies — and it is also what makes Q4 ambiguous.

## Arabic support — added 2026-11-30 (decision 10)

**What changed:** `embeddings.py` tokenises Arabic letters/digits
(U+0600–U+06FF block, minus Arabic punctuation such as ؟ ، ؛),
removes Arabic stopwords and normalises alef/teh-marbuta/diacritics
and Arabic-Indic digits; `retrieval.py` and the follow-up detection
in `app.py` share the same `tokenize()`; Arabic follow-up reference
words (الثاني / الأول / الجزء / الآخر, attached leading و) were
added; `chunking.py` splits sentences on ؟. New sample doc
`sample_docs/arabic-leave-policy.txt` (25 days annual leave, 5 days
max carry-over, rest forfeited) and 4 new tests in
`tests/test_problem1.py` (`test_arabic_tokenization`,
`test_arabic_qa_factual_and_abstention`,
`test_arabic_follow_up`,
`test_english_golden_behaviour_unchanged`).

**Fallback results (no key), 2026-11-30, live TestClient app:**

| # | Arabic query | Expected | Best score / result |
|---|---|---|---|
| A1 | كم عدد أيام الإجازة السنوية التي يحصل عليها الموظفون؟ | 25 days | 0.503 / ✅ Correct — extractive answer is the Arabic chunk, contains "25 يوما" |
| A2 | ما الحد الأقصى للإجازة السنوية التي يمكن ترحيلها، وماذا يحدث للباقي؟ | 5 days; rest forfeited | 0.406 / ✅ Correct — chunk contains "5 أيام" and "تفقد" |
| A3 | وماذا عن الجزء الثاني؟ (follow-up after A2) | rewritten from history, rest forfeited | 0.329 / ✅ Correct — rewritten to the A2 question + follow-up, answer contains "تفقد". Before this change an Arabic follow-up scored 0.0 and abstained, same as English Q4 before its fix. |
| A4 | ما حالة الطقس في القاهرة غدا؟ (out-of-scope) | abstain | 0.000 / ✅ Correct — abstained, no hallucination |

**LLM results (Gemini gemini-3.5-flash-lite, 2026-11-30, 1 call):**
A1 asked with the real LLM returned a correct concise Arabic answer
— "يحصل جميع الموظفين بدوام كامل على 25 يوماً من الإجازة السنوية
كل عام [arabic-leave-policy.txt#c0]." — mode `llm-grounded`,
best 0.503, cited. (The Arabic follow-up in LLM mode was not
re-run with the LLM: the deterministic fallback rewrite is the same
code path as the verified English Q4, and the quota budget for this
check was 2–3 calls total — 1 P1 + 1 P5 extraction + 1 P5 test.)

**English regression check (same day, fallback):** the full English
evaluation was re-run with `tools/run_evaluations.py` after the
Arabic change. All 10 golden-set best scores were byte-identical to
the pre-change numbers (Q1 0.572, Q2 0.339, Q3 0.457, Q4 0.381,
Q5 0.321, Q6 0.263, Q7 0.372, Q8 0.590, Q9 0.578, Q10 0.082
abstained) — English retrieval is unchanged. `pytest -q`:
**28 passed, 1 skipped** (was 23 passed).

**Arabic PDF check (same day):** a real Arabic PDF was generated
with LibreOffice + Noto Sans Arabic from the Arabic policy text and
extracted with pypdf — the text came back with correct word order
and no ligature corruption. So `pdf_loader.py` needed no change.
Caveat, stated honestly: that depends on the PDF having a proper
text layer / ToUnicode map. A PDF without one can still extract with
reversed word order or garbled ligatures, and this code does no
reshaping — such a PDF would retrieve badly, and that failure would
look like a retrieval failure.

**Remaining Arabic limitation — UPDATED 2026-12-02 (see the new
section above):** the exact-token problem is now fixed for the
common morphology — ال and attached prefixes (بـ/لـ/كـ/و/ف, double
لل), plural/dual suffixes (ون/ين/ان/ات), tanwin alif, and the
broken plurals أيام/سنوات/سنين/شهور/أشهر. Measured: mean combined
score on 12 Arabic probes 0.394 -> 0.660, mean keyword score 0.630
-> 0.914, abstaining probes 2/12 -> 0/12. What is still NOT
handled: broken plurals outside the small map (e.g. كتب vs كتاب),
possessive suffixes other than ها/ه (إجازتي, ترحيلك — Q19 still
retrieves, best 0.408, only because its other tokens match), and
over-stemming that merges distinct words sharing a stem (بيت ->
يت if ب is read as a prefix; باقي/الباقي/للباقي all stem to اقي).
A real embedding model would help more here than in English.

## Failure / edge cases

1. **Unanswerable question answered anyway (Q7).** "Maternity leave" is
   not in any document, but generic overlap ("leave", "policy",
   "company") pushed the leave-policy chunk to 0.372, well above the 0.12
   threshold. Root cause: the threshold is tuned for topical overlap, not
   for whether the chunk actually contains the asked-about entity.
   With an LLM this would be caught by the grounding prompt + abstention
   instruction; in fallback mode there is no such check. Honest fix
   candidates: raise the threshold (risks Q2/Q6, which score 0.34/0.26),
   or require at least one rare query token to match.
2. **Follow-up questions fail in fallback mode (Q4) — FIXED
   2026-11-30.** "And what about the second one?" has no content
   tokens after stopword removal, so retrieval used to score 0.0 and
   the system abstained — even immediately after Q3. History was only
   used in the LLM path. The fix rewrites follow-ups from the previous
   Q/A *before* retrieval (LLM rewrite when a key is available,
   deterministic prepend otherwise) and uses the rewritten question
   for generation too. Fallback Q4 now passes (best 0.381, chunk
   contains "forfeited"); LLM Q4 passes with a clean rewrite (best
   0.622). Detection requires no topic tokens, so Q7/Q8/Q10 are never
   rewritten. See the lite-run section above and
   `test_qa_follow_up_rewrite` in `tests/test_smoke.py`.
3. **Conflicting documents are retrieved but not shown (Q8).** Both
   sick-leave figures (12 vs. 10 days) rank in the top 2, but the
   fallback answers with the top chunk only. Conflict surfacing needs the
   LLM path (or a fallback rule that compares the top-2 chunks when both
   score above the threshold and disagree).
4. **Multi-hop is not genuinely tested (Q3).** Both facts ("7 days" and
   "forfeited") live in a single chunk, so Q3 passes without combining
   anything. A real multi-hop test needs the two facts in different
   chunks/documents.
5. **Upload / input edge cases — all pass.** Empty file → 400 "Empty
   file: nothing to process." Corrupted PDF → 400 "Corrupted or
   unreadable PDF". Unsupported extension (`.exe`) → 400 "Unsupported
   file type". Empty question → 400 "Question is empty." No crashes.

## Limitations

- Hashed bag-of-words embeddings are a local baseline; a real embedding
  model (set `EMBEDDING_PROVIDER=openai`) improves paraphrase retrieval.
- Citation checking proves an answer is supported by a chunk, not that the
  chunk itself is true (see Q8: the cited chunk is true per the newest
  policy, but the older document disagrees).
- Determinism at temperature 0 is "stable in practice", not guaranteed,
  behind a hosted API whose version can change.
- Fallback answers are whole chunks, not concise answers — the 800-char
  truncation is a display limit, not summarisation.
- Arabic retrieval is exact-token matching with light stemming
  (see the 2026-12-02 section): ال/prefixes and ون/ين/ان/ات
  plurals now match, but broken plurals outside a small map and
  possessive suffixes other than ها/ه (إجازتي) still do not, and
  Arabic PDF extraction depends on the file's text layer — a PDF
  without a proper ToUnicode map can come out reversed or garbled,
  which retrieval cannot fix.

## Re-run with a real LLM — DONE 2026-11-30 (twice)

First re-run with Gemini `gemini-3-flash-preview` — see the "Real
LLM" section above. Q7 (abstain via LLM refusal) and Q8 (conflict
surfaced) improved as hoped; Q4 (follow-up) did **not** improve, for
the code reason documented there.

Second re-run with Gemini `gemini-3.5-flash-lite` after the Q4 fix
(follow-up rewriting before retrieval, synonym instruction in the
grounding prompt, LLM-client throttle + 429 backoff) — see the lite
section above. **10/10 correct, 9/9 citation precision.** The
flash-preview model's free-tier daily quota (20/day) was exhausted by
the first re-run and its retries, so the second run used the lite
model, which has a separate quota. To re-run again after any code
change, use `tools/run_llm_evaluations.py`; it preserves the
previous run as `*-fallback.json` / `*-llm.json` (the flash-preview
run is kept as `*-llm-flash-preview.json`) and writes fresh numbers
to `eval-results/p1-golden-set.json`.
