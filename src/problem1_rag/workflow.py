"""Shared research-workflow core (Phase 5, refactor 2026-12-09).

``research.py`` (Compare + Research over the live Shamela/Turath
libraries) and ``deep_research.py`` (``_research_core`` over web
search + the user's own notebook/library documents) are parallel
implementations of the SAME pattern — plan -> parallel search ->
merge/rank -> group -> synthesize -> verify — over different
corpora. This module is the ONE home for the parts of that
pattern that are genuinely identical. Everything else stays
duplicated, deliberately; see "Deliberately NOT shared" below.

Shared primitives (corpus-agnostic by construction: they take
plain values — a reply string, a deadline, effort flags — never
evidence, ranking inputs, or evidence IDs, so no shared helper
here can mix the corpora):

* ``parse_json_list`` — the plan phase's JSON parsing: one
  bounded LLM call proposes a JSON list (``{"questions": [...]}``
  for deep research, ``{"queries": [...]}`` for library
  research); the reply is parsed, cleaned and capped here.
  The LLM CALL itself stays in each workflow (different call
  mechanisms: ``bounded_llm_call`` with a 15 s budget vs
  ``chat`` with ``timeout_s``/``max_attempts``) and each caller
  keeps its own fallback (topic-as-single-question vs
  topic-plus-normalised-form) and its own gates (the library
  expansion's token-overlap gate, the 500-char cap).
* ``deadline_spent`` — the one deadline predicate both
  workflows check before planning/searching/synthesising.
* ``reasoning_setup`` — the DeepThink generate-phase preamble
  shared by Compare and Research: normalise the effort, decide
  whether reasoning runs at all (``low`` effort means plain
  generation), and report the effort actually used. This mirrors
  the rule inside ``reasoning.generate_with_reasoning`` — if
  that rule changes, this must change with it.

Adapter boundary — the corpus-specific phases, one adapter per
corpus. These are the EXISTING phase functions, not new classes:
a shared orchestrator would only be a dispatcher over them
(the control flows differ — async facet batches vs a sync
thread pool, different early exits, different failure modes,
different payloads), so the adapters stay as functions and the
workflows keep calling them directly.

Library corpus (Shamela + Turath; evidence IDs ``L<n>``,
groups by book/author/edition):

* plan: ``libraries.research.expand_queries`` (+ the search
  topic from ``libraries.topic.extract_search_topic``)
* search/merge/rank: ``libraries.retrieval.collect_facet_evidence``
  (asyncio batches, hybrid fusion ranking)
* group: ``libraries.research.group_by_book_author``
* synthesize: ``libraries.reasoning.generate_with_reasoning``
  with the Compare/Research system prompts
* verify: ``libraries.research._verify_and_repair`` (citation
  verify -> one repair retry -> strip) + the section/theme
  parsers and disagreement guards

Document corpus (web search via ``problem3_agent.search`` +
the user's own notebook/library chunks; evidence numbered
``[n]`` for web sources, notebook/library documents cited by
file name):

* plan: ``deep_research._plan_questions``
* search/merge: ``deep_research._run_searches`` (ThreadPoolExecutor,
  URL dedup) + ``_notebook_context_best_effort`` /
  ``_library_context_best_effort`` (token/IDF/semantic gates)
* group: none — flat numbered evidence
  (``deep_research._format_evidence`` / ``_sources_from``)
* synthesize: ``deep_research._synthesize`` (one bounded call
  -> JSON report, deterministic ``_template_report`` fallback)
* verify: none — grounding comes from building ``sources``
  from real search results only, never from the LLM

CORPUS SEPARATION (hard constraint): library evidence is NEVER
mixed with document-library evidence. The two corpora live in
different modules with different evidence ID spaces (``L<n>``
vs ``[n]`` + file names), different ranking inputs (hybrid
fusion over provider results vs URL dedup over web results),
and different grouping keys. Nothing in this module takes an
evidence list, a ranking input, or an evidence ID, so the
shared core cannot merge them. The separation is asserted by
the workflow test suites (library tests pin ``L<n>`` citations
and shamela/turath groups; deep-research tests pin ``[n]``
web sources and kind notebook/library entries) and by the
Phase 5 cross-workflow separation check (see the refactor log).

Deliberately NOT shared (measured, not assumed):

* Parallel search: library retrieval is ``asyncio.gather``
  over facet batches; deep research is a sync ThreadPoolExecutor
  over sub-questions. Unifying the concurrency model would
  rewrite one side's search for zero dedup.
* Merge/rank: hybrid fusion ranking (libraries) vs URL dedup
  (web). Different algorithms, different inputs.
* Grouping: book/author/edition groups (libraries) vs flat
  numbered evidence (documents). Different structures.
* Synthesis: ``generate_with_reasoning`` free-text Arabic
  (libraries) vs ``bounded_llm_call`` JSON report with a
  deterministic template fallback (documents). Different call
  paths, different failure modes.
* Verification: citation verify/repair/strip over ``L<n>``
  IDs (libraries) vs sources-built-from-results-only
  (documents). The library verifier cannot apply to a corpus
  with no ``L<n>`` IDs, and the document corpus needs none.
* Measured literal duplication between the two workflow files
  before this phase: ZERO shared blocks of >= 4 normalised
  lines — the twin-ness is the shape, not the code. The
  extraction above is everything that is actually identical.
"""
from __future__ import annotations

import json
import time

__all__ = ["deadline_spent", "parse_json_list", "reasoning_setup",
           "request_deadline"]


def request_deadline(seconds: float = 45.0) -> float:
    """An absolute ``time.monotonic()`` deadline ``seconds``
    from now. Stage F12: every /libraries/* endpoint sets
    one (45 s — the /qa/ask precedent, 15 s of headroom
    under Vercel Hobby's 60 s function cap), so the
    deadline gates in retrieval / generation actually engage
    instead of running with ``deadline=None`` and never
    firing. A step that hits its deadline degrades to a
    partial / honest timeout note, never a bare 504."""
    return time.monotonic() + float(seconds)


def parse_json_list(reply: str | None, key: str,
                    *, max_items: int | None = None) -> list[str] | None:
    """Parse one plan-phase LLM reply into a cleaned string list.

    The reply must be JSON holding a dict whose ``key`` is a
    list of strings; each item is stripped and empty items are
    dropped. Returns ``None`` when the reply is unusable JSON,
    not a dict, or the key is missing/not a list — the caller
    then applies its own fallback (the topic as the single
    question, or the topic plus its normalised form). ``None``
    is NOT an empty list: an empty-but-well-formed list is
    returned as ``[]`` so the caller can tell "the model
    proposed nothing" from "the reply was unusable" (both
    callers degrade to the topic either way, but the
    distinction is theirs to make, not this helper's).

    The ``.strip()`` before parsing (not ``.format`` on the
    prompt — the prompts carry JSON braces) is the shared
    lesson of both callers' ``.replace, not .format`` comments.
    """
    try:
        parsed = json.loads((reply or "").strip())
    except (json.JSONDecodeError, ValueError):
        return None
    items = parsed.get(key) if isinstance(parsed, dict) else None
    if not isinstance(items, list):
        return None
    cleaned = [str(item).strip() for item in items
               if str(item or "").strip()]
    if max_items is not None:
        cleaned = cleaned[:max(0, int(max_items))]
    return cleaned


def deadline_spent(deadline: float | None) -> bool:
    """True when an absolute ``time.monotonic()`` deadline has
    passed. ``None`` means no deadline — never spent."""
    return deadline is not None and time.monotonic() >= deadline


def reasoning_setup(deepthink: bool,
                    deepthink_effort: str | None
                    ) -> tuple[bool, str | None]:
    """``(want_reasoning, effort_used)`` for a DeepThink
    generation call — the preamble Compare and Research share.

    The effort is normalised through
    ``reasoning.normalize_deepthink_effort`` (unknown/missing
    -> the default); reasoning runs only when DeepThink was
    asked for AND the effort is not ``"low"``; the reported
    effort is the normalised one when reasoning runs, else
    ``None``. This mirrors the rule inside
    ``reasoning.generate_with_reasoning`` (which recomputes it
    for the call itself); if that rule changes, this must
    change with it. The import is lazy, following this
    codebase's pattern for the libraries package (a top-level
    import here would pull ``libraries/__init__`` into every
    importer of this module)."""
    from .libraries.reasoning import normalize_deepthink_effort

    effort = (normalize_deepthink_effort(deepthink_effort)
              if deepthink else None)
    want_reasoning = bool(deepthink) and effort != "low"
    return want_reasoning, (effort if want_reasoning else None)
