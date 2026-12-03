# Think Like a GenAI Engineer

> Scope: the mandatory common challenge of the Aspirant League Generative AI Intern
> assessment. No prototype is required for this challenge — this document is the deliverable.
> I wrote it to fit the two problems I chose, **Problem 1 (RAG / Document QA)**
> and **Problem 5 (Document Extraction)**, which share one pipeline in my submission,
> so every proposal below maps to a concrete component in those two systems.

## 1. The scenario, restated

An LLM application answers from user input plus external information. In testing it:

1. sometimes generates incorrect answers, confidently;
2. sometimes retrieves irrelevant information;
3. sometimes returns an unexpected output format;
4. sometimes external APIs fail or are slow;
5. sometimes the same query produces different results.

These look like five separate bugs. In my view they are usually five symptoms of three missing
layers: **grounding** (is the answer tied to retrieved evidence?), **contracts**
(does every component agree on the shape of its input and output?), and
**observability** (can I tell which layer failed, and reproduce it?).

## 2. Root causes — symptom by symptom

| # | Symptom | Most likely root causes |
|---|---------|------------------------|
| 1 | Confidently wrong answers | Hallucination from parametric memory: the model answers from what it "knows" instead of the retrieved context. Causes: prompt does not force grounding ("answer only from the context"), no citation requirement, no abstention rule, retrieved context too thin or truncated, temperature too high for a factual task. |
| 2 | Irrelevant retrieval | Chunking splits meaning across boundaries; embedding model mismatched to the domain/language; no relevance threshold, so the top-k is returned even when nothing matches; no reranking; query and document written in different styles (e.g. a question vs. a table); duplicate or conflicting documents polluting the index. |
| 3 | Unexpected output format | Free-text generation with no schema enforcement; prompt asks for JSON but nothing validates it; model output truncated by max-tokens; no retry/repair path; downstream code parses with fragile string matching instead of a schema. |
| 4 | API failures / slowness | No timeouts, retries or circuit breaker; synchronous calls in the request path; no caching of embeddings or repeated queries; embedding and LLM calls made serially when they could overlap; no fallback model or degraded mode; rate limits hit by retries that amplify load. |
| 5 | Non-deterministic results | Sampling temperature/top-p > 0; retrieval ties broken arbitrarily; no fixed seed where the provider supports one; prompt includes unstable context (e.g. timestamps, unordered chunks); model version changes silently behind the same API name. |

A key point I kept coming back to: symptoms 1 and 2 are usually **one** failure seen from two sides.
If retrieval returns the wrong chunk, even a perfect generator will answer wrong —
and it will answer confidently, because the prompt told it to sound helpful.
Fixing the generator without fixing retrieval is polishing the wrong layer.

## 3. How I investigate and debug

I debug layer by layer, never end-to-end first. For each failing case, I record the
full trace: query → rewritten query → retrieved chunks (with scores) → prompt →
raw model output → parsed output → final answer.

1. **Reproduce on a golden set.** I build a small fixed set of queries with known
   answers (the 10 queries in Problem 1 and the 10 documents in Problem 5 serve
   exactly this purpose). I run it before and after every change, so a fix is
   measured, not felt.
2. **Isolate the layer.** For a wrong answer, I check the retrieved chunks first.
   If the right chunk is absent → retrieval bug. If it is present but the answer
   ignores it → generation/grounding bug. If the answer is right but malformed
   → contract bug. This one check splits the work in half.
3. **Score retrieval separately.** I report recall@k and the share of queries whose
   top chunk actually supports the answer, before looking at answer quality.
   A system with good generation and bad retrieval will keep failing "mysteriously".
4. **Inspect the prompt that was actually sent**, not the template. I log the
   assembled prompt (with chunk order and truncation) for failing cases.
   Truncation and chunk ordering are silent failure modes.
5. **Check determinism deliberately.** I run the same query 5 times at the
   production temperature and at temperature 0. If temperature 0 is stable and
   production is not, the variance is sampling, not retrieval. If temperature 0
   still varies, I suspect retrieval ordering or a changing model version.
6. **Reproduce API failures with fault injection.** I force a timeout and a 500
   from the embedding/LLM provider in a test, and watch what the user sees.
   If the user sees a stack trace or a half-answer, the error handling is the bug.

## 4. Proposed architecture

```mermaid
flowchart LR
    Q[User query / document] --> V[Validation & limits]
    V --> RQ[Query rewriting\n+ intent check]
    RQ --> RET[Hybrid retrieval\nembeddings + keyword\n+ rerank + threshold]
    RET -->|no chunk above threshold| ABSTAIN[Abstain:\n"I don't know from\nthese documents"]
    RET -->|chunks pass| GEN[Grounded generation\ntemp 0, citations required\nstructured output]
    GEN --> VAL[Schema + citation\nvalidation & repair]
    VAL -->|invalid| REPAIR[One repair retry,\nthen abstain / partial]
    VAL -->|valid| OUT[Answer + sources\n+ confidence + trace id]
    GEN -.-> OBS[Observability:\nlatency, cost, scores,\nfull trace per request]
    RET -.-> OBS
```

Components and why I put each one there:

- **Validation & limits.** File type/size checks, query length limits, Pydantic
  schemas on every boundary. I fail fast with a clear message instead of failing
  expensively inside the LLM call.
- **Hybrid retrieval.** Dense embeddings for meaning plus keyword (BM25-style)
  matching for exact terms, codes and names — embeddings alone miss exact
  identifiers, keyword alone misses paraphrase. A reranker re-scores the top
  candidates, and a **similarity threshold** decides whether anything was
  actually found. Retrieval without a threshold cannot say "I don't know".
- **Grounded generation.** Temperature 0 for factual tasks, system prompt that
  requires every factual claim to cite a chunk id, and an explicit instruction
  to say the information is unavailable when the context does not contain it.
  I also give the model the *absence* signal: "no relevant chunk found" is
  passed in, not hidden.
- **Structured output + validation.** Pydantic schemas for extraction (Problem 5)
  and a fixed answer format with citations for QA (Problem 1). The LLM returns
  JSON; my application validates it. One repair retry (re-prompt with the
  validation error) is allowed, then I return a partial result with
  missing fields marked `null` + reason, never an invented value.
- **Resilience.** Timeouts on every external call, bounded retries with
  backoff, a circuit breaker after repeated failures, and a degraded mode:
  if the LLM is down, I return the retrieved chunks with a clear notice rather
  than nothing; if embeddings are down, I fall back to keyword search.
  I cache embeddings by content hash so re-uploads cost nothing.
- **Observability.** Every request logs a trace id, retrieval scores, prompt
  token count, latency per stage, cost estimate, and the final validation
  result. Without per-stage latency I cannot know whether the bottleneck
  is retrieval, generation, or the network.

## 5. Which technique solves which problem

| Problem | Primary fix | Why |
|---|---|---|
| Confident wrong answers | Retrieval improvements + application logic (grounding prompt, citations, abstention) | The model cannot invent less by being told to "try harder"; it invents less when it must point at evidence and is allowed to abstain. |
| Irrelevant retrieval | Retrieval improvements (chunking, hybrid search, rerank, threshold) | This is a retrieval failure, not a generation failure. Prompt changes cannot fix chunks that were never retrieved. |
| Unexpected format | Application logic (Pydantic schema, validation, one repair retry) | Format is a contract, not a suggestion. I enforce it in code; the prompt is only the first attempt. |
| API failures / slowness | Application logic + architecture (timeouts, retries, circuit breaker, caching, async) | Prompt engineering cannot fix a network. This is engineering, and it belongs outside the model. |
| Non-determinism | Model selection + application logic (temperature 0, fixed model version, deterministic chunk ordering) | Some variance is inherent to sampling; I remove it where correctness matters, and keep sampling only where creativity is the point. |

Prompt engineering is the cheapest fix and the weakest guarantee — I use it for
tone and grounding instructions, never as the only control for format, factuality
or safety. Anything that must *always* hold belongs in code.

## 6. When the system cannot confidently answer

Abstention is a feature, not a failure. My policy:

- **No chunk above the relevance threshold** → "I couldn't find this in the
  uploaded documents." No generated answer at all.
- **Chunks retrieved but contradictory** → I present both, labelled with their
  sources, and say they conflict. I never silently pick one.
- **Extraction field not found** → `"field": null, "reason": "not_found"` —
  visibly missing, never guessed. A missing value a user can see is safe;
  an invented value a user trusts is dangerous.
- **Low confidence / validation failed after repair** → I return the partial
  result, mark every uncertain field, and state what is uncertain and why.
- **External service down** → I say so, return what is available (e.g. the
  retrieved passages), and give the user a retry path.

In every case my response says *what was checked* and *what is missing*,
so the user can judge it instead of trusting a confident tone.

## 7. Validation: how I prove it works

- **Golden sets, run on every change:** the 10 QA queries (Problem 1) and the
  10 documents (Problem 5). Metrics: retrieval recall@5, citation precision
  (share of claims with a supporting chunk), answer faithfulness (judged
  against sources, not against the model's confidence), format-validity rate,
  extraction field accuracy, and the abstention rate on unanswerable queries.
- **Failure/edge cases, tested explicitly:** unanswerable question, empty
  document, duplicate documents, conflicting documents, scanned/image PDF,
  corrupted file, oversized upload, API timeout. Each gets a recorded
  expected behaviour (see §6) and a pass/fail.
- **Determinism check:** same query 5×, temperature 0 vs. production setting;
  I report the variance instead of assuming it away.
- **Latency and cost budget:** p50/p95 per stage (retrieval vs. generation),
  tokens and estimated cost per query, measured on the golden set — not
  guessed from a single run.
- **Regression rule:** no change ships if it lowers faithfulness or raises the
  hallucination rate on the golden set, even if it improves fluency.

## 8. Trade-offs: accuracy, latency, cost, complexity

| Choice | Accuracy | Latency | Cost | Complexity |
|---|---|---|---|---|
| Larger / better embedding model | ↑ | ↑ slightly | ↑ | low |
| Hybrid search + reranker | ↑↑ | ↑ | ↑ | medium |
| Larger LLM | ↑ | ↑↑ | ↑↑ | low |
| Temperature 0 + strict grounding | ↑ (factuality) | — | — | low |
| One repair retry on invalid output | ↑ (validity) | ↑ on failures only | ↑ on failures only | low |
| Caching embeddings by content hash | — | ↓↓ on repeats | ↓↓ | low |
| Full observability / tracing | — (but finds the real bug) | negligible | negligible | medium |
| Agentic multi-step loop for simple QA | ~ | ↑↑ | ↑↑ | high — not worth it here |

My guiding rule: **spend complexity where the failure lives.** For this
assessment the failures live in retrieval and in the output contract, so I put
the budget into hybrid retrieval, reranking and schema validation — not into a
bigger model or an agentic loop. A smaller model with good retrieval and strict
validation beats a larger model with naive retrieval, at lower latency and cost.

## 9. Limitations (honest)

- A similarity threshold is a heuristic: set too high it abstains on good
  questions, too low it answers from weak evidence. I have to tune it on the
  golden set, and re-tune it if the document collection changes.
- Citation checking proves an answer is *supported by a chunk*, not that the
  chunk itself is true. Source quality is out of scope for this system.
- Determinism at temperature 0 is "stable in practice", not guaranteed, when
  the model runs behind a hosted API whose version can change.
- The degraded modes (keyword fallback, chunks-only answer) keep the system
  usable, but they are deliberately less capable than the full pipeline.

## AI assistance disclosure

I used AI assistance tools as a helper while working on this
document: it helped me scaffold the first draft, and I then reviewed it,
edited it, and rewrote it in my own words so that the reasoning, the
decisions, and the trade-offs above are mine. I ran the code and the
evaluations behind the claims in this document myself.
