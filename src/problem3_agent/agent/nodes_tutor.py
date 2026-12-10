"""Tutor nodes for the agent package.

Split out of agent.py in Phase 6 (2026-12-10) -- pure move,
no behavior change. See docs/refactor-20261209.md.
"""

from __future__ import annotations

import re
import time
from ..tools import (
    _finish_grading,
    canonical_topic,
    evaluate_answer,
    explain_topic,
    extract_days,
    extract_level,
    extract_topic,
    generate_quiz,
    is_arabic,
    strip_stray_tokens,
    study_plan,
)
from ..modes import (MODE_MARKERS, deepthink_allowed, normalize_mode,
                    search_allowed)
from ..search import (SNIPPET_ONLY_PROVIDERS, fallback_search,
                     fetch_page_text, format_results, gemini_config,
                     gemini_grounded_answer,
                     gemini_grounding_should_prefer_fallback, today_str)
from ..session_docs import (clear_all_session_docs, clear_session_doc,
                           get_session_doc, has_session_doc,
                           retrieve_session_note)
from .. import llm
from ..retrieval import retrieve_note
from .deepthink import _normalize_deepthink_effort
from .llm_calls import (
    ToolError,
    _CoreDroppedError,
    _call_tool_with_retry,
    _emit_progress,
    _format_explanation,
    _format_plan,
    _format_question,
    _graceful_error,
    _llm_explain,
    _llm_grade,
    _llm_plan,
    _llm_quiz,
    _new_trace,
    _question_cites_sources,
    _rule_check_check_question,
    _rule_check_explanation,
    _verify_quiz,
)
from .repair import (
    _DOC_WORDS,
    _SUBJECT_SCAFFOLD,
    _norm_text,
    _norm_tokens,
)
from .router import (
    _ANSWER_RE,
    _structural_intent,
    _format_learn_path_roadmap,
    _is_learn_path_continuation,
    _learn_path_footer,
    _learn_path_progress_line,
    _llm_learn_path_roadmap,
    _quiz_active,
    _requested_quiz_count,
    _resources_for_topic,
)
from .search_race import _cached_fallback_search
from .state import (
    MAX_HISTORY,
    _EXPLAIN_CACHE,
    _EXPLAIN_CACHE_MAX,
)



def _node_clarify(state: dict) -> dict:
    trace = _new_trace(state)
    clean = state["message"]
    topic = state.get("topic") or ""
    # Phase 7b: the pending intent comes from the structural
    # signals, not the phrase lists (a learn_path request leaves
    # it None, as before — the pending completion defaults it).
    pending_intent = _structural_intent(clean)
    if pending_intent not in ("generate_quiz", "study_plan",
                              "explain_topic"):
        pending_intent = None
    pending = {
        "intent": pending_intent,
        "missing": ["topic"] if not topic else ["intent"],
        "topic": topic or None,
    }
    trace.add("clarify",
              "intent or topic is missing, so I ask what is "
              "needed instead of guessing")
    # Stage F10: the clarify question follows the session
    # language too, like the explanation — a one-word topic
    # ("photosynthesis") in an Arabic session is asked about
    # in Arabic.
    from .language import reply_language
    ar = reply_language(clean, state.get("history") or []) == "Arabic"
    if topic:
        reply = (f"ذكرت {topic} — تحب أعمل معاه إيه؟ أقدر أعمل "
                 "خطة دراسة أو أشرحه أو أختبرك فيه.") if ar else \
            (f"You mentioned {topic} — what would you like "
             "me to do with it? I can make a study plan, "
             "explain it, or quiz you on it.")
    elif pending_intent == "generate_quiz":
        reply = ("تمام — اختبار في إيه؟ قولي الموضوع، مثلاً "
                 "'التمثيل الضوئي'، وأنا أعمل الاختبار.") if ar else \
            ("Sure — a quiz on what topic? Tell me the "
             "topic, for example 'photosynthesis', and I "
             "will make the quiz.")
    elif pending_intent == "study_plan":
        reply = ("تمام — خطة دراسة لإيه، ولمدة كام يوم؟ مثلاً: "
                 "'التمثيل الضوئي، 3 أيام'.") if ar else \
            ("Sure — a study plan for what topic, and over "
             "how many days? For example: 'photosynthesis, "
             "3 days'.")
    elif pending_intent == "explain_topic":
        reply = ("أشرح إيه؟ قولي الموضوع، مثلاً 'التمثيل "
                 "الضوئي'.") if ar else \
            ("What topic should I explain? Tell me the "
             "topic, for example 'photosynthesis'.")
    else:
        reply = ("أحب أساعدك في المذاكرة — بس محتاج أعرف أكتر. "
                 "بتذاكر إيه، وعايزني أعمل إيه: خطة ولا شرح ولا "
                 "اختبار؟ مثلاً: 'ساعدني أذاكر التمثيل الضوئي'.") \
            if ar else \
            ("I would love to help you study — but I need "
             "a bit more. What topic are you studying, and "
             "what should I do: make a plan, explain it, or "
             "quiz you? For example: 'Help me study "
             "photosynthesis'.")
    return {"pending_clarification": pending,
            "data": {"pending_clarification": pending},
            "reply": reply, "trace": trace.steps}



def _node_study_plan(state: dict) -> dict:
    from . import _llm_plan
    trace = _new_trace(state)
    clean = state["message"]
    topic = state.get("topic") or ""
    force_error = state.get("force_error", False)
    try:
        days = extract_days(clean)
        level = extract_level(clean)
        trace.add("study_plan",
                  f"router selected study_plan for topic '{topic}' "
                  f"({days} days, {level} level)")
        _emit_progress("plan")
        # A document uploaded in this session grounds the plan: the
        # LLM builds it from the document's own contents. Without a
        # document (or when the LLM call fails) the deterministic
        # template is used, as before — the template knows nothing
        # about the document, so it must never replace a plan the
        # document could have grounded.
        plan = None
        mode = "rule-based-fallback"
        doc = get_session_doc(state.get("session_id") or "")
        if doc is not None and llm.available() and not force_error:
            try:
                plan = _llm_plan(topic, doc, days, level, message=clean)
                mode = "llm"
                trace.add("llm_plan_grounded",
                          "study plan generated from the uploaded "
                          f"document '{doc['title']}'")
            except Exception as exc:  # noqa: BLE001 - fallback below
                trace.add("llm_plan_fallback",
                          f"LLM plan failed ({exc}); using the "
                          "deterministic template instead")
                plan = None
        if plan is None:
            plan = _call_tool_with_retry(
                trace, "study_plan",
                lambda: study_plan(
                    topic, days=days, level=level,
                    language="ar" if is_arabic(clean) else "en"),
                force_error)
        return {
            "tool": "study_plan",
            "current_plan": plan,
            "last_topic": canonical_topic(topic),
            "last_tool": "study_plan",
            "mode": mode,
            "data": {"plan": plan},
            "reply": _format_plan(plan, message=clean),
            "trace": trace.steps,
        }
    except ToolError as exc:
        return {"tool": "study_plan", **_graceful_error(trace, exc)}



def _is_doc_word(topic: str) -> bool:
    """Whether a topic names the uploaded document, not a subject:
    the topic is a document word itself ("الملف", "the file") or
    contains one as a whole word ("لخص الملف", "explain this file").
    Word-level matching, so "ملفات" (files, plural) or a topic that
    merely contains the letters does not match."""
    words = set(re.findall(r"[\w\u0600-\u06FF]+",
                           (topic or "").strip().lower()))
    return bool(words & _DOC_WORDS)



def _retrieve_grounding(state: dict, topic: str) -> dict | None:
    """Grounding source for explain/quiz: the session's uploaded
    document first (the student is studying it), then the curated
    source notes. A question about the document itself (no topic,
    or the topic is a document word) is grounded in its opening
    chunk; a real topic is grounded in the document only when a
    chunk actually matches it, otherwise the notes decide.
    Stage F10: an EXPLICIT document context on the turn (an
    attached file the client sent as working material) outranks
    even the session note — the user attached that file for
    THIS turn, so the explanation grounds in it directly."""
    context = (state.get("context") or "").strip() or None
    if context is not None:
        return {"key": (state.get("context_source") or "").strip()
                or "attached document",
                "text": context}
    from . import retrieve_note
    session_id = state.get("session_id") or ""
    doc_word = _is_doc_word(topic)
    query = "" if doc_word else topic
    note = retrieve_session_note(
        session_id, query or state.get("message") or "",
        allow_first_chunk=not query)
    if note is not None:
        return note
    return retrieve_note(topic)



def _tutor_check_question(topic: str, note: dict | None,
                          message: str, trace: "_Trace",
                          grounded: bool = False,
                          bank_only: bool = False,
                          focus: str | None = None,
                          candidate: dict | None = None) -> dict | None:
    """§91: the ONE check question a tutor explanation ends with.
    Teach a small piece, then ask exactly one question — the
    live failure was an explanation with zero questions, so the
    follow-up "a" met "no active quiz". The LLM is tried first
    (count=1, verified like a quiz question); any failure falls
    back to the deterministic bank, which always produces one.
    Returns the quiz dict, or None when even the bank fails —
    the explanation is then returned on its own (a lecture
    beats no answer), and the trace says so.
    §103: `focus` is the idea just taught (the explanation's
    definition) — the question must test understanding of it,
    not recall of a list; see _llm_quiz.
    §101: `grounded` names whether the explanation the question
    follows actually used sources. When it did not (template /
    model memory), the question is generated WITHOUT a source
    note — the LLM must not be handed sources the answer never
    used — and a generated question that still cites sources is
    dropped for the bank instead (the trace says why). A
    grounded explanation keeps the old behaviour: the question
    may reference the sources the answer used.
    §102: `bank_only` (the search-failed admission) skips the
    LLM question entirely — an LLM asked about an invented
    concept would write a factual question presupposing it
    exists, and the bank's study-method questions never claim
    a fact about the topic or cite a source.
    §perf: `candidate` is the check question the MERGED explain
    call already produced (_llm_explain with_check=True) — it
    is validated with RULES only (_rule_check_check_question),
    no second LLM call: the merged call WAS the LLM attempt,
    so a failed candidate falls straight through to the bank.
    `candidate` None means the explanation came from the
    template (the merged call failed) — then one _llm_quiz
    call is tried, rule-checked the same way (the old LLM
    verification pass is gone), and the bank is the fallback."""
    from . import _llm_quiz

    def _version_ok(q: dict) -> bool:
        # Stage F9: an invented model/product version in the
        # check question drops it for the bank, like the quiz
        # verification does — the merged explain call is not
        # verified, so this is the only guard here. No note
        # means no source to check against (§106 no-context
        # rule).
        if note is None:
            return True
        from problem1_rag.version_guard import (
            unsourced_version_pairs)
        q_text = "\n".join(
            [q.get("question") or ""]
            + list(q.get("options") or [])
            + [q.get("explanation") or ""])
        return not unsourced_version_pairs(
            q_text, note.get("text") or "")

    try:
        if llm.available() and not bank_only:
            if candidate is not None:
                # The merged call already produced this question:
                # rule checks only. A source-citing question on an
                # ungrounded turn is dropped for the bank (§101) —
                # the trace names that reason, not the shape.
                if (not grounded and _question_cites_sources(
                        candidate.get("question") or ""
                        if isinstance(candidate, dict) else "")):
                    trace.add("tutor_quiz_sources_dropped",
                              "the merged check question cited "
                              "sources the ungrounded explanation "
                              "never used; using the deterministic "
                              "bank instead")
                else:
                    question = _rule_check_check_question(
                        candidate, grounded)
                    if question is not None and _version_ok(question):
                        return {"topic": topic,
                                "questions": [question],
                                "bank": "llm", "grounded": grounded,
                                "source": note["key"]
                                if note is not None else None}
                    if question is not None:
                        trace.add("tutor_quiz_version_dropped",
                                  "the merged check question stated "
                                  "a model/product version the "
                                  "source note never states; using "
                                  "the deterministic bank instead")
                    else:
                        trace.add("tutor_quiz_candidate_dropped",
                                  "the merged check question failed "
                                  "the rule checks; using the "
                                  "deterministic bank instead")
            else:
                # No merged candidate (template explanation): one
                # quiz call, rule-checked, no LLM verification.
                try:
                    quiz = _llm_quiz(topic, note, message=message,
                                     count=1, focus=focus)
                    first = (quiz.get("questions") or [None])[0]
                    if (not grounded and first is not None
                            and _question_cites_sources(
                                first.get("question") or "")):
                        trace.add("tutor_quiz_sources_dropped",
                                  "the generated check question cited "
                                  "sources the ungrounded explanation "
                                  "never used; using the deterministic "
                                  "bank instead")
                    else:
                        question = _rule_check_check_question(
                            first, grounded)
                        if question is not None and _version_ok(question):
                            return {"topic": quiz["topic"],
                                    "questions": [question],
                                    "bank": "llm",
                                    "grounded": quiz.get(
                                        "grounded", grounded),
                                    "source": quiz.get("source")}
                        if question is not None:
                            trace.add("tutor_quiz_version_dropped",
                                      "the generated check question "
                                      "stated a model/product version "
                                      "the source note never states; "
                                      "using the deterministic bank "
                                      "instead")
                        else:
                            trace.add("tutor_quiz_candidate_dropped",
                                      "the quiz question failed the "
                                      "rule checks; using the "
                                      "deterministic bank instead")
                except Exception as exc:  # noqa: BLE001 - bank below
                    trace.add("tutor_quiz_llm_failed",
                              f"tutor check-question LLM call failed "
                              f"({exc}); using the deterministic bank "
                              "instead")
        quiz = generate_quiz(topic, 1)
        if not grounded and quiz.get("questions") and \
                _question_cites_sources(
                    quiz["questions"][0].get("question") or ""):
            # Defence in depth: the bank is source-free by
            # construction, so this should never fire — but a
            # bank question citing sources must never reach an
            # ungrounded answer either.
            trace.add("tutor_quiz_bank_sources_dropped",
                      "even the deterministic bank question cited "
                      "sources; the explanation stands alone")
            return None
        return quiz
    except Exception as exc:  # noqa: BLE001 - explanation alone
        trace.add("tutor_quiz_failed",
                  f"no check question could be made ({exc}); the "
                  "explanation is returned on its own")
        return None



def _is_leftover_check_quiz(quiz: object, topic: str) -> bool:
    """§102 (Item 3): whether the active quiz is a check quiz
    from an earlier explanation that the student never answered
    and has now moved on from. A check quiz is tagged at
    creation (origin "check" on the session state — a real
    student-requested quiz carries no such tag, and an untagged
    quiz is NEVER retired, so the §97 protection of a real quiz
    is untouched). "Moved on" is a different canonical topic:
    a follow-up on the same topic keeps its check question,
    because the student may still answer it."""
    if not isinstance(quiz, dict) or quiz.get("origin") != "check":
        return False
    if quiz.get("current_index", 0) != 0 \
            or quiz.get("total_answered", 0) != 0:
        return False
    return canonical_topic(quiz.get("topic") or "") \
        != canonical_topic(topic or "")



def _gate_tokens(text: str) -> set[str]:
    """§106: content tokens for the evidence gate — _norm_tokens
    (diacritics/tatweel stripped, alef/teh/yeh unified, attached
    prefixes stripped, function words dropped) plus Arabic
    morphology stemming, applied to BOTH sides so spelling
    variants converge: a trailing "ات" plural ("متجهات" →
    "متجه", "احتمالات" → "احتمال") and trailing "ه"/"ي"
    endings ("ذاتيه" → "ذاتي" → "ذات", "تفاضليه" →
    "تفاضلي" → "تفاضل"). The folds run to a fixed point —
    a single pass does NOT converge ("الذاتية" → "ذاتي"
    while "الذاتي" → "ذات"), so the gate would refuse real
    evidence. With the fixed point, "زمكاني" also folds to
    "زمكان" — which is why the longest-token requirement in
    _search_evidence_supports is load-bearing, not decorative:
    the invented term still fails on "فلورنتيك"."""
    out = set()
    for tok in _norm_tokens(text or ""):
        # Stem to a fixed point: strip a plural "ات", then a
        # trailing "ه"/"ي" ending, and repeat — each strip can
        # expose the next ("متجهات" → "متجه" → "متج"). Both
        # sides stem the same way, so singular/plural and ة/ي
        # spellings converge instead of splitting apart.
        while True:
            if tok.endswith("ات") and len(tok) - 2 >= 3:
                tok = tok[:-2]
            elif len(tok) >= 4 and tok[-1] in ("ه", "ي"):
                tok = tok[:-1]
            else:
                break
        if len(tok) >= 2:
            out.add(tok)
    return out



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
    # §106 (coordinator): cross-language evidence cannot be
    # judged by token overlap, so the gate fails OPEN on it.
    # An Arabic topic whose results come back entirely in
    # English (the normal search case — the §101 fixtures'
    # DL_RESULTS are English, and live search returns English
    # sources for Arabic questions all the time) shares no
    # script with the evidence, so the gate cannot tell
    # relevance from irrelevance and must pass, as before the
    # gate existed. The gate fires only when topic and evidence
    # share a script and the tokens don't support the topic
    # (the invented-term cases). A cross-language invented
    # term is therefore NOT caught by this gate — that needs
    # translation-aware matching, not token overlap.
    _ev_text = " ".join(
        f"{r.get('title', '')} {r.get('snippet', '')} "
        f"{r.get('content', '')}" for r in (results or []))
    if fetched:
        _ev_text += " " + fetched
    _topic_ar = bool(re.search(r"[\u0621-\u064A]", topic or ""))
    _topic_lat = bool(re.search(r"[A-Za-z]", topic or ""))
    if _topic_ar and not re.search(r"[\u0621-\u064A]", _ev_text):
        return True
    if _topic_lat and not _topic_ar \
            and not re.search(r"[A-Za-z]", _ev_text):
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



def _tutor_search_no_results_reply(topic: str, message: str,
                                   irrelevant: bool = False,
                                   reply_lang: str | None = None) -> str:
    """§102 (Item 4): the honest answer when a forced tutor
    search found nothing and no note grounds the turn — an
    explicit admission in the message's language, never the
    generic template (which pretends the concept was explained)
    and never a model-memory explanation of a concept the
    search could not find. The subject is the topic as asked;
    a trailing "باختصار" is a request modifier, not part of
    the subject, so it is trimmed from the display name.
    Stage F10: `reply_lang` (the session language, when the
    caller resolved it) wins over the message's script — an
    English topic name in an Arabic session admits in Arabic.
    Without it the message's language decides, as before."""
    ar = (reply_lang == "Arabic" if reply_lang is not None
          else is_arabic(message or topic))
    subject = re.sub(r"\s+باختصار\s*$", "",
                     (topic or "").strip()) \
        or ("هذا الموضوع" if ar else "this topic")
    if ar:
        if irrelevant:
            return (f"بحثت على الويب عن «{subject}» ووجدت نتائج، "
                    f"لكنها لا تتحدث عن «{subject}» تحديدًا — يبدو "
                    "أن هذا المفهوم غير موجود بهذا الاسم، أو أن "
                    "الاسم مكتوب بشكل مختلف. جرّب إعادة كتابة "
                    "الاسم، أو اسأل عن موضوع قريب منه.")
        return (f"بحثت على الويب عن «{subject}» ولم أجد أي نتائج — "
                "يبدو أن هذا المفهوم غير موجود بهذا الاسم، أو أن "
                "الاسم مكتوب بشكل مختلف. جرّب إعادة كتابة الاسم، "
                "أو اسأل عن موضوع قريب منه.")
    if irrelevant:
        return (f"I searched the web for “{subject}” and found "
                f"results, but none of them is about “{subject}” "
                "specifically — this concept may not exist under "
                "that name, or the spelling may differ. Try "
                "another spelling, or ask about a related topic.")
    return (f"I searched the web for “{subject}” and found no "
            "results — this concept may not exist under that "
            "name, or the spelling may differ. Try another "
            "spelling, or ask about a related topic.")



def _learn_path_teach_stage(state: dict, trace: "_Trace",
                            lp: dict, clean: str, ar: bool,
                            roadmap_header: bool = False) -> dict:
    """§103: teach lp["current"] through _node_explain — the
    stage gets the same grounding, DeepThink, check question
    and grading as any explanation — and wrap the reply with
    the roadmap header (fresh paths) or the progress line
    (continuations) plus the footer. The stage is taught by a
    synthesized message ("اشرح لي {stage} باختصار"), so the
    explain node's language and search use the stage; the
    graph state keeps the user's real message."""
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
    # The explain trace rides on the reply; the path steps go
    # first, then the explain steps, renumbered.
    steps = list(trace.steps) + list(exp_updates.get("trace") or [])
    renumbered = [{"step": i + 1, "action": s.get("action"),
                   "reason": s.get("reason")}
                  for i, s in enumerate(steps)]
    resources = _resources_for_topic(lp["topic"])
    if roadmap_header:
        head = _format_learn_path_roadmap(
            lp["topic"], stages, ar, resources)
        head += ("\n\n—\n"
                 + _learn_path_progress_line(current, len(stages), ar))
    else:
        head = _learn_path_progress_line(current, len(stages), ar)
    reply = (head + "\n\n" + (exp_updates.get("reply") or "")
             + "\n\n—\n" + _learn_path_footer(stages, current, ar))
    updates = dict(exp_updates)
    updates["tool"] = "learn_path"
    updates["mode"] = exp_updates.get("mode", "llm")
    updates["reply"] = reply
    updates["trace"] = renumbered
    updates["learn_path"] = lp
    updates["last_topic"] = canonical_topic(lp["topic"])
    updates.setdefault("data", {})
    updates["data"]["learn_path"] = {
        "topic": lp["topic"],
        "stages": [s["name"] for s in stages],
        "current": current, "total": len(stages)}
    return updates



def _learn_path_continue(state: dict, trace: "_Trace", lp: dict,
                         clean: str, ar: bool) -> dict:
    """§103: "كمل" on an active path. The stage's check
    question gates the next stage — while it is unanswered the
    student gets a nudge to answer it first, and the path does
    not advance. Answering, then "كمل", teaches the next
    stage; after the last stage it wraps up with concrete
    capabilities, never a mastery claim. The gate is
    answering, not correctness: the grader's feedback carries
    the correction, and the student is not blocked on one
    wrong answer."""
    stages = lp["stages"]
    current = lp["current"]
    if _quiz_active(state):
        quiz = state.get("current_quiz") or {}
        questions = quiz.get("questions") or []
        if questions:
            trace.add("learn_path_check_pending",
                      "a check question is still unanswered, so "
                      "the next stage waits for its answer")
            if ar:
                reply = ("قبل ما نكمل: جاوب على سؤال الدرس ده "
                         "الأول — هو اللي بيفتح الدرس الجاي.\n\n"
                         + _format_question(questions[0], 1))
            else:
                reply = ("Before we continue: answer this "
                         "lesson's check question first — it "
                         "unlocks the next lesson.\n\n"
                         + _format_question(questions[0], 1))
            return {"tool": "learn_path",
                    "mode": "rule-based-fallback",
                    "data": {"learn_path": {
                        "topic": lp["topic"],
                        "stages": [s["name"] for s in stages],
                        "current": current, "total": len(stages)}},
                    "reply": reply, "trace": trace.steps,
                    "learn_path": lp,
                    "last_topic": canonical_topic(lp["topic"])}
    nxt = current + 1
    if nxt >= len(stages):
        goals = [s.get("goal") for s in stages if s.get("goal")]
        trace.add("learn_path_done",
                  f"path on '{lp['topic']}' finished after "
                  f"{len(stages)} stages")
        if ar:
            lines = [f"خلصت مسار {lp['topic']} — دلوقتي تقدر:"]
            lines += [f"- {g}" for g in goals]
            lines.append("لو عايز تراجع أي مرحلة، قولي اسمها، أو "
                         "اطلب مسار جديد.")
        else:
            lines = [f"Finished the {lp['topic']} path — you can "
                     "now:"]
            lines += [f"- {g}" for g in goals]
            lines.append("To review a stage, name it, or ask for "
                         "a new path.")
        return {"tool": "learn_path",
                "mode": "rule-based-fallback",
                "data": {"learn_path": {
                    "topic": lp["topic"],
                    "stages": [s["name"] for s in stages],
                    "current": current, "total": len(stages)}},
                "reply": "\n".join(lines), "trace": trace.steps,
                "learn_path": None,
                "last_topic": canonical_topic(lp["topic"])}
    return _learn_path_teach_stage(state, trace,
                                   dict(lp, current=nxt), clean, ar)



def _node_learn_path(state: dict) -> dict:
    """§103: the zero-to-hero tutor — a staged path, not one
    flat explanation. A fresh request builds the roadmap (one
    LLM call) and teaches stage 1 through _node_explain, so a
    stage gets the same grounding, DeepThink, check question
    and grading as any explanation. A continuation ("كمل")
    teaches the next stage the same way. The path state
    (topic, stages, current) persists in the session, so the
    path survives a cold start; the check question gates the
    next stage — a continuation while it is unanswered gets a
    nudge to answer it first. When the last stage is done, a
    final "كمل" wraps up with what the student can now do —
    concrete capabilities, never a mastery claim."""
    trace = _new_trace(state)
    _emit_progress("plan")
    topic = state.get("topic") or ""
    clean = state["message"]
    ar = is_arabic(clean or topic)
    lp = dict(state.get("learn_path") or {})
    stages = lp.get("stages") or []
    # A continuation of an active path on the same topic.
    if stages and _is_learn_path_continuation(
            clean, bool(stages)):
        return _learn_path_continue(state, trace, lp, clean, ar)
    # A fresh path (or a restart on a new topic): the roadmap.
    if llm.available():
        try:
            roadmap = _llm_learn_path_roadmap(topic, clean)
            stages = roadmap["stages"]
            trace.add("learn_path_roadmap",
                      f"roadmap built: {len(stages)} stages for "
                      f"'{topic}'")
        except Exception as exc:  # noqa: BLE001 - single stage
            stages = [{"name": topic, "goal": ""}]
            trace.add("learn_path_roadmap_failed",
                      f"roadmap call failed ({exc}); teaching the "
                      "topic as one stage instead")
    else:
        stages = [{"name": topic, "goal": ""}]
        trace.add("learn_path_roadmap_skipped",
                  "no LLM key, so the path is the topic itself "
                  "as one stage")
    lp = {"topic": topic, "stages": stages, "current": 0}
    return _learn_path_teach_stage(state, trace, lp, clean, ar,
                                   roadmap_header=True)



def _node_explain(state: dict) -> dict:
    from . import (
        _llm_explain,
        _retrieve_grounding,
        _rule_check_explanation,
        _verify_explanation,
    )
    trace = _new_trace(state)
    topic = state.get("topic") or ""
    clean = state["message"]
    # Stage F9 (live failure 2026-12-10): the tutor answered
    # an Arabic question in English — the reply language came
    # from the message alone, and an English topic name
    # ("Foundational Essentials: Linear Algebra") flipped it.
    # The user's rule: the WHOLE SESSION decides, unless the
    # current message explicitly names a language — an
    # explicit instruction always wins. Stage F10: the same
    # rule lives in language.reply_language now, shared by
    # every mode.
    from .language import reply_language
    reply_lang = reply_language(clean, state.get("history") or [])
    force_error = state.get("force_error", False)
    try:
        trace.add("explain_topic",
                  f"router selected explain_topic for topic '{topic}'")
        _emit_progress("explain")
        mode = "rule-based-fallback"
        # Grounding: the session's uploaded document first, then
        # the source note (see _retrieve_grounding). The LLM
        # explanation is generated FROM the note when one
        # exists; otherwise it is ungrounded (labelled honestly).
        # The note is only used on the LLM path — the fallback
        # template has its own (consistent) facts, so the trace
        # must not claim the template came from the note.
        # §100 (Item 4, user request 2026-12-07): Search forced
        # in tutor mode grounds the explanation in WEB results
        # instead of the document/note. The web note reuses the
        # _llm_explain note contract (prompt + verification both
        # run against it), so the answer is grounded in the
        # search results with their sources, not in model memory.
        # A failed or empty search falls back to the normal note
        # path — an ungrounded explanation beats no answer.
        web_note = None
        web_search = None
        # §102 (Item 4): whether the forced search failed — an
        # empty or failed search with no grounding note is an
        # honest "no results" admission below, not the generic
        # template and not a model-memory guess about a concept
        # the search could not find. A note-grounded turn is
        # different: the search failing there still leaves a
        # real note to explain from.
        search_failed = False
        search_irrelevant = False
        if state.get("force_search") and state.get("chat_mode") == "tutor":
            try:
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
            except Exception as exc:  # noqa: BLE001 - fall back to the note
                search_failed = True
                trace.add("tutor_search_failed",
                          f"forced web search failed ({exc}); falling "
                          "back to the normal grounding")
        note = web_note if web_note is not None \
            else _retrieve_grounding(state, topic)
        # §102 (Item 4): a forced search that found nothing,
        # with no document or curated note to fall back on —
        # there is nothing honest to explain from, so the turn
        # answers with the admission, not with the LLM and not
        # with the template (the generation block below is
        # skipped for it).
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
                       irrelevant=search_irrelevant,
                       reply_lang=reply_lang),
                   "key_points": [], "example": "",
                   "common_mistake": "", "grounded": False,
                   "source": None, "verified": False}
            mode = "search-no-results"
        # Cache key: the canonical topic plus the note it was
        # grounded in (the note is derived from the topic, but the
        # key makes the grounding explicit) plus the document id,
        # so a re-uploaded file with the same name never serves a
        # stale explanation from another document — plus the
        # REPLY language (§96 P1-7): the same topic asked in
        # Arabic and in English gets two different explanations,
        # and the cache must never serve the Arabic one to an
        # English question (or the reverse). The language is the
        # session-context reply language (Stage F9), never the
        # message/topic alone.
        cache_lang = "ar" if reply_lang == "Arabic" else "en"
        cache_key = (canonical_topic(topic),
                     note["key"] if note is not None else "",
                     note.get("doc_id", "") if note is not None else "",
                     cache_lang)
        # §101: DeepThink in the tutor (user request 2026-12-07 —
        # DeepThink works in tutor and writing normally, reversing
        # §100). Same gate as _node_free: the mode must allow it
        # (modes.deepthink_allowed) and the effort must not be
        # "low" — low is the plain path, no reasoning model ever
        # runs for it. thinking / deepthink_status are surfaced
        # on the reply like _node_free does, so the client can
        # show real DeepThink behaviour, not just the button.
        deepthink_requested = bool(state.get("deepthink")) and \
            deepthink_allowed(state.get("chat_mode"))
        effort = _normalize_deepthink_effort(
            state.get("deepthink_effort"))
        deepthink = deepthink_requested and effort != "low"
        thinking: str | None = None
        deepthink_status: str | None = None
        # §102 (Item 4): the no-results turn never generates —
        # its admission is already in `exp` above.
        if llm.available() and not no_results:
            trace.add("llm_enrich",
                      "LLM key is present, so I try one LLM call "
                      "for the explanation content")
            if note is not None:
                trace.add("llm_grounded",
                          f"a source note exists for '{note['key']}', "
                          "so the explanation is generated from it, "
                          "not from the model's memory")
            else:
                trace.add("llm_ungrounded",
                          "no source note exists for this topic, so "
                          "the explanation comes from the model's "
                          "memory and is not verified")
            # A verified explanation for this topic is cached: a
            # repeat costs no LLM call at all. Web-grounded
            # explanations are never cached: the search results
            # are live, and a cached answer would serve stale
            # web facts. A DeepThink explanation is never cached
            # either: the thinking is per-turn, and a cached
            # answer would surface a DeepThink reply with no
            # thinking behind it.
            cached = _EXPLAIN_CACHE.get(cache_key) \
                if note is not None and web_note is None \
                and not deepthink else None
            if cached is not None:
                exp = dict(cached)
                exp["key_points"] = list(cached["key_points"])
                mode = "llm"
                trace.add("llm_explain_cached",
                          "this topic was explained and verified "
                          "before, so the cached explanation is "
                          "reused with no LLM call")
            else:
                try:
                    # §perf (plan §3.5a): ONE call for the
                    # explanation AND the check question
                    # (with_check) — the old turn spent 4
                    # sequential _llm_json calls (explain,
                    # verify, quiz, verify-quiz) plus up to ~7 s
                    # of throttle wait between each; this turn
                    # spends 1 (2 only when the merged call
                    # fails and the template needs a quiz call).
                    exp = _llm_explain(topic, note, message=clean,
                                       lang=reply_lang,
                                       reasoning=deepthink,
                                       with_check=True,
                                       context_topic=state.get(
                                           "learn_path_topic"))
                    mode = "llm"
                    thinking = exp.get("thinking")
                    deepthink_status = exp.get("deepthink_status")
                    if deepthink:
                        trace.add(
                            "deepthink_reasoning"
                            if deepthink_status == "ok"
                            else "deepthink_fallback",
                            "tutor explanation generated through the "
                            "reasoning model"
                            if deepthink_status == "ok" else
                            "reasoning model did not yield a DeepThink "
                            f"answer ({deepthink_status})")
                except Exception as exc:  # noqa: BLE001 - retry inside, then fallback
                    # §106: the cause used to be swallowed here, so a
                    # live reasoning failure left no attributable
                    # evidence — only the user-facing note. The
                    # RuntimeError already names it (truncation is a
                    # JSON error, starvation is _TurnTimeoutError).
                    trace.add("llm_fallback",
                              f"LLM call failed ({exc}) after one "
                              "retry; using the deterministic "
                              "explanation template instead")
                    exp = _call_tool_with_retry(
                        trace, "explain_topic",
                        lambda: explain_topic(topic), force_error)
                    exp = dict(exp, grounded=False, source=None,
                               verified=False, dropped=0)
                    if deepthink:
                        # The reasoning path produced nothing
                        # usable at all — the template is not a
                        # DeepThink answer, and the reply says so
                        # below (the _node_free honesty note).
                        deepthink_status = "reasoning_failed"
                else:
                    if note is not None:
                        # §perf (plan §3.5a): the LLM verification
                        # pass is gone — the merged call is already
                        # one call, and a second LLM call to check
                        # it would give back the ~7 s throttle wait
                        # the merge saves. Rule checks only
                        # (_rule_check_explanation): the core parts
                        # must be present and non-empty, and the
                        # text must not repeat the generic
                        # template. A rule failure raises the same
                        # _CoreDroppedError the LLM verdict used
                        # to raise, so the handling below is
                        # unchanged (§101: a web/doc-grounded
                        # explanation is kept grounded but
                        # unverified; a curated-note one falls
                        # back to the template). Honest limit: a
                        # fluent but off-note sentence now passes
                        # — the rules cannot check grounding.
                        try:
                            _rule_check_explanation(exp)
                            exp = dict(exp, verified=True, dropped=0)
                            trace.add(
                                "rule_verify_explain",
                                "rule check passed on the explanation: "
                                "definition, key points, example and "
                                "common mistake present, no template "
                                "phrases")
                            # Web-grounded explanations are never
                            # cached (live results go stale), and
                            # neither are DeepThink ones (the
                            # thinking is per-turn).
                            if web_note is None and not deepthink:
                                if len(_EXPLAIN_CACHE) >= _EXPLAIN_CACHE_MAX:
                                    _EXPLAIN_CACHE.pop(next(iter(_EXPLAIN_CACHE)))
                                _EXPLAIN_CACHE[cache_key] = dict(
                                    exp, key_points=list(exp["key_points"]))
                        except _CoreDroppedError as exc:
                            if note.get("doc_id"):
                                # The explanation was generated FROM
                                # the document, and the template
                                # knows nothing about it — keeping
                                # the generated explanation
                                # unverified (grounded, not
                                # verified) beats answering about a
                                # document with a generic template.
                                trace.add(
                                    "rule_verify_dropped_core_doc",
                                    "rule check dropped a core part "
                                    f"of the explanation ({exc}); the "
                                    "document-grounded explanation is "
                                    "kept unverified instead of the "
                                    "template, which says nothing "
                                    "about the document")
                                exp = dict(exp, verified=False, dropped=0)
                            elif web_note is not None:
                                # §101 (live 2026-12-07): the same
                                # rule as the document branch, for
                                # the web note — the explanation was
                                # generated FROM the search results,
                                # and the template knows nothing
                                # about them. Dropping to the
                                # template here was the live tutor+
                                # search failure: a generic
                                # ungrounded answer wearing no badge
                                # and no sources, although a search
                                # had run and grounded the draft.
                                # The kept explanation is grounded
                                # but NOT verified (verified=False),
                                # and the search evidence still
                                # rides on the reply below.
                                trace.add(
                                    "rule_verify_dropped_core_web",
                                    "rule check dropped a core part "
                                    f"of the explanation ({exc}); the "
                                    "web-grounded explanation is kept "
                                    "unverified instead of the "
                                    "template, which says nothing "
                                    "about the searched topic")
                                exp = dict(exp, verified=False, dropped=0)
                            else:
                                trace.add(
                                    "rule_verify_dropped_core",
                                    "rule check dropped a core part of "
                                    f"the explanation ({exc}); using the "
                                    "deterministic template instead")
                                exp = _call_tool_with_retry(
                                    trace, "explain_topic",
                                    lambda: explain_topic(topic), force_error)
                                exp = dict(exp, grounded=False, source=None,
                                           verified=False, dropped=0)
                                mode = "rule-based-fallback"
                        except Exception as exc:  # noqa: BLE001 - keep unverified
                            # Defensive only: the rule check raises
                            # nothing but _CoreDroppedError by
                            # design — an unexpected failure here
                            # must still not take the explanation
                            # away.
                            trace.add(
                                "rule_verify_failed",
                                f"explanation rule check failed ({exc}); "
                                "keeping the generated explanation "
                                "unverified")
                            exp = dict(exp, verified=False, dropped=0)
                    else:
                        exp = dict(exp, verified=False, dropped=0)
        elif not no_results:
            exp = _call_tool_with_retry(
                trace, "explain_topic",
                lambda: explain_topic(topic), force_error)
            exp = dict(exp, grounded=False, source=None,
                       verified=False, dropped=0)
            if deepthink:
                # No LLM key at all — the reasoning model could
                # not run either; the template is not a DeepThink
                # answer (honesty note below).
                deepthink_status = "reasoning_failed"
        # §91: a tutor must actually tutor — teach a small piece,
        # then ask exactly ONE question, and START a quiz in the
        # persisted state, so the follow-up answer is graded
        # instead of "no active quiz". The question rides in the
        # reply (one _format_question block) and in current_quiz
        # (the same shape _node_quiz stores), which
        # _persist_tutor_state saves to Supabase after the turn —
        # so the quiz survives a cold start exactly like a quiz
        # the student asked for. When no question could be made,
        # the explanation stands alone (trace says why).
        # §101: DeepThink honesty — the _node_free rule, for the
        # tutor: when DeepThink was requested but the reasoning
        # model never answered, or answered with no usable
        # thinking, the reply above is a default-model answer
        # after a long wait (or the template). Say so in the
        # reply itself, not silently.
        # §102 (Item 4): the no-results admission is the reply
        # itself — it must never pass through _format_explanation,
        # whose empty key-points/example sections would dress it
        # up as an explanation.
        reply = exp["definition"] if no_results \
            else _format_explanation(exp)
        if deepthink and deepthink_status in ("reasoning_failed",
                                              "no_thinking"):
            ar = is_arabic(clean)
            if deepthink_status == "reasoning_failed":
                dt_note = ("ملاحظة: التفكير العميق لم يعمل هذه المرة — "
                           "نموذج الاستدلال لم يرد، فهذه إجابة عادية "
                           "وليست إجابة تفكير عميق." if ar else
                           "Note: DeepThink did not run this time — the "
                           "reasoning model did not answer, so this is a "
                           "standard answer, not a DeepThink answer.")
            else:
                dt_note = ("ملاحظة: التفكير العميق لم يعمل هذه المرة — "
                           "نموذج الاستدلال رد دون أي تفكير، فهذه إجابة "
                           "عادية وليست إجابة تفكير عميق." if ar else
                           "Note: DeepThink did not run this time — the "
                           "reasoning model answered without any thinking, "
                           "so this is a standard answer, not a DeepThink "
                           "answer.")
            reply = reply.rstrip() + "\n\n— " + dt_note
            trace.add("deepthink_failed",
                      f"DeepThink requested but {deepthink_status}; "
                      "the reply says so honestly")
        updates: dict = {
            "tool": "explain_topic",
            "mode": mode,
            "last_topic": canonical_topic(topic),
            "last_tool": "explain_topic",
            "data": {"explanation": exp},
            "reply": reply,
            # Thinking trace: only DeepThink surfaces it (the
            # _node_free shape, so the client badges it the
            # same way); effort is the level actually used for
            # this message, None when DeepThink was not
            # requested for it. §102: only when DeepThink
            # actually ran OK — a failed attempt shows the
            # honesty note and NO thinking block.
            "thinking": thinking if deepthink
                and deepthink_status == "ok" else None,
            "deepthink_effort":
                effort if deepthink_requested else None,
            "deepthink_status": deepthink_status,
            "deepthink_verified": False,
            "trace": trace.steps,
        }
        # §97 (3d, live): a free question mid-quiz ("what is the
        # capital of France?" at fractions Q2, score 1/10) used
        # to append a fresh 1-question check quiz on the free
        # topic and OVERWRITE current_quiz — the fractions quiz
        # was lost, never resumed, and the next answer graded
        # the Paris quiz instead. A check question is only added
        # when NO quiz is active: while one runs, the
        # explanation stands alone and the active quiz survives
        # the turn untouched (the next answer still grades it,
        # at its own index and score).
        # §102 (Item 3): a leftover check quiz blocks every
        # later check question — after check 1 the 1-question
        # quiz sits active in the persisted state, so turns 2
        # and 3 hit "tutor_check_question_skipped" forever. A
        # NEW explain turn on a DIFFERENT topic means the
        # student moved on without answering the old check
        # question: retire it (traced) and ask a fresh one for
        # the new explanation. A real student-requested quiz is
        # never retired — only an origin-"check" quiz is — and
        # a same-topic follow-up keeps its check question, so
        # the student can still answer it.
        retired_check = False
        if state.get("chat_mode") == "tutor" \
                and _quiz_active(state) \
                and _is_leftover_check_quiz(
                    state.get("current_quiz"), topic):
            retired_check = True
            updates["current_quiz"] = None
            trace.add("tutor_check_question_retired",
                      "the active quiz is a leftover check quiz "
                      "from an earlier explanation on a different "
                      "topic, never answered, so it is retired "
                      "and a fresh check question is asked")
        if state.get("chat_mode") == "tutor" \
                and (not _quiz_active(state) or retired_check):
            # §101: the check question may only reference sources
            # the answer actually used — an ungrounded explanation
            # (template / model memory) used none, so it gets no
            # source note at all, and _tutor_check_question drops
            # any question that still cites sources.
            # §102 (Item 4): the no-results admission gets a
            # bank-only question — the LLM would write a factual
            # question presupposing the invented concept exists.
            # §103: the check question tests the idea just
            # taught — the explanation's definition is the
            # focus, so the question is about the concept,
            # not about a list the explanation happened to
            # mention.
            # §perf: the question the merged call already
            # produced rides along as the candidate — rule
            # checks only, no second LLM call. (focus still
            # rides for the template fallback inside, where
            # no candidate exists.)
            quiz = _tutor_check_question(
                topic, note if exp.get("grounded") else None,
                clean, trace, grounded=bool(exp.get("grounded")),
                bank_only=no_results,
                focus=(exp.get("definition") or "")[:300],
                candidate=exp.get("check_question"))
            if quiz is not None and quiz.get("questions"):
                quiz_state = {"topic": quiz["topic"],
                              "questions": quiz["questions"],
                              "current_index": 0, "score": 0,
                              "total_answered": 0,
                              # §102 (Item 3): the origin tag
                              # that lets a later explain turn
                              # tell this check quiz apart from a
                              # real student-requested quiz.
                              "origin": "check"}
                quiz_for_client = dict(quiz)
                quiz_for_client["questions"] = quiz["questions"][:1]
                quiz_for_client["total_questions"] = 1
                updates["current_quiz"] = quiz_state
                updates["data"] = {"explanation": exp,
                                   "quiz": quiz_for_client}
                updates["reply"] = (
                    reply + "\n\n"
                    + _format_question(quiz["questions"][0], 1))
                trace.add("tutor_check_question",
                          "the explanation ends with one check "
                          "question, and a 1-question quiz is now "
                          "active in the session state")
        elif state.get("chat_mode") == "tutor":
            trace.add("tutor_check_question_skipped",
                      "a quiz is already active, so no check "
                      "question is added — the active quiz "
                      "survives this free answer")
        if web_search is not None and exp.get("grounded"):
            # The client renders web sources from
            # data.free_chat.search (the free node's shape) and
            # the grounded badge from the top-level grounding
            # (derived from data.explanation by the entry point)
            # — no client change needed for the tutor to show
            # them. Only attached when the explanation actually
            # stayed grounded: a verification failure that fell
            # back to the template must not wear the search
            # badge.
            updates["data"]["free_chat"] = {"search": web_search}
        return updates
    except ToolError as exc:
        return {"tool": "explain_topic", **_graceful_error(trace, exc)}



def _quiz_state_usable(quiz: object) -> bool:
    """Whether a persisted quiz state can be graded (§96 P2-3):
    a dict with a non-empty list of question dicts and a
    current_index inside it. A restored or resumed state that
    fails this — empty questions, a missing list, an index past
    the end (or negative) — is not a quiz at all: the grader
    must say "no active quiz" instead of indexing into it."""
    if not isinstance(quiz, dict):
        return False
    questions = quiz.get("questions")
    if not isinstance(questions, list) or not questions:
        return False
    if not all(isinstance(q, dict) for q in questions):
        return False
    idx = quiz.get("current_index", 0)
    return isinstance(idx, int) and not isinstance(idx, bool) \
        and 0 <= idx < len(questions)



def _no_active_quiz(trace: "_Trace", clean: str) -> dict:
    """The no-active-quiz reply (§94 wording, message language)
    — the safe answer whenever grading is asked for a quiz
    state that is not usable."""
    return {
        "tool": "evaluate_answer",
        # §94: the reply follows the message's language
        # (decision 85) — same wording as _node_unknown.
        "reply": ("مفيش اختبار شغال دلوقتي. اطلب اختبار "
                  "جديد — مثلاً: 'اختبرني في التمثيل الضوئي' "
                  "— وبعدها جاوب بحرف الإجابة.")
                 if is_arabic(clean) else
                 ("There is no active quiz right now. Ask me "
                  "for a quiz first, for example 'Quiz me on "
                  "photosynthesis', then answer its questions."),
        "data": {"evaluation": None},
        "trace": trace.steps,
    }



def _top_up_quiz(quiz: dict, topic: str, count: int,
                 trace: "_Trace") -> dict:
    """Top a verified quiz back up to the requested count (§96,
    F1, live): verification drops shrink a 10-question quiz to
    5 — the student asked for 10 and the header said 5. The
    top-up comes from the deterministic bank (the same padding
    the §91 bank uses), never from another LLM call, and never
    duplicates a question already in the quiz. A quiz already
    at the requested count is returned unchanged."""
    questions = list(quiz.get("questions") or [])
    if len(questions) >= count:
        return quiz
    seen = {q.get("question") for q in questions}
    bank = generate_quiz(topic, count)
    added = 0
    for q in bank.get("questions") or []:
        if len(questions) >= count:
            break
        if q.get("question") in seen:
            continue
        questions.append(dict(q))
        seen.add(q.get("question"))
        added += 1
    if added:
        trace.add("quiz_top_up",
                  "verification dropped questions below the "
                  f"requested {count}; topped up with {added} "
                  "deterministic bank question(s)")
    quiz = dict(quiz)
    quiz["questions"] = questions
    quiz["topped_up"] = added
    return quiz



def _node_quiz(state: dict) -> dict:
    from . import _llm_quiz, _retrieve_grounding, _verify_quiz
    trace = _new_trace(state)
    topic = state.get("topic") or ""
    clean = state["message"]
    force_error = state.get("force_error", False)
    # §88: how many questions the student asked for (default 10)
    # — "one question" used to generate 3 and the client showed
    # all 3. The generation (LLM or bank) makes exactly that
    # many, and the reply asks the first one.
    count = _requested_quiz_count(clean)
    try:
        trace.add("generate_quiz",
                  f"router selected generate_quiz for topic '{topic}'")
        _emit_progress("quiz")
        mode = "rule-based-fallback"
        # Grounding: the session's uploaded document first, then
        # the source note — see _retrieve_grounding.
        note = _retrieve_grounding(state, topic)
        if llm.available():
            trace.add("llm_enrich",
                      "LLM key is present, so I try one LLM call "
                      "for the quiz content")
            if note is not None:
                trace.add("llm_grounded",
                          f"a source note exists for '{note['key']}', "
                          "so the quiz is generated from it, not "
                          "from the model's memory")
            else:
                trace.add("llm_ungrounded",
                          "no source note exists for this topic, so "
                          "the quiz comes from the model's memory "
                          "and is not verified against a source")
            try:
                quiz = _llm_quiz(topic, note, message=clean, count=count)
                mode = "llm"
            except Exception:  # noqa: BLE001 - retry inside, then fallback
                trace.add("llm_fallback",
                          "LLM call failed or returned invalid JSON "
                          "after one retry; using the deterministic "
                          "question bank instead")
                quiz = _call_tool_with_retry(
                    trace, "generate_quiz",
                    lambda: generate_quiz(topic, count), force_error)
                quiz = dict(quiz, grounded=False, source=None)
            else:
                # Verify the generated quiz: one call in which the
                # LLM answers its own questions fresh (from the
                # same note when one exists). Dropped questions are
                # removed; if every question fails, the generation
                # is not trusted and the bank is used instead. If
                # the verification call itself fails, the generated
                # quiz is kept unverified (a verification outage
                # must not take the quiz away).
                try:
                    quiz = _verify_quiz(quiz, note)
                    trace.add(
                        "llm_verify",
                        f"LLM re-answered its {quiz['verified'] + quiz['dropped']} "
                        f"questions: {quiz['verified']} verified, "
                        f"{quiz['dropped']} dropped")
                    if not quiz["questions"]:
                        raise ValueError(
                            "all LLM quiz questions failed verification")
                except Exception as exc:  # noqa: BLE001 - verification failure
                    if quiz.get("questions"):
                        trace.add(
                            "llm_verify_failed",
                            f"quiz verification failed ({exc}); "
                            "keeping the generated quiz unverified")
                    else:
                        trace.add(
                            "llm_fallback",
                            "every generated question failed "
                            "verification; using the deterministic "
                            "question bank instead")
                        quiz = _call_tool_with_retry(
                            trace, "generate_quiz",
                            lambda: generate_quiz(topic, count), force_error)
                        quiz = dict(quiz, grounded=False, source=None)
                        mode = "rule-based-fallback"
        else:
            quiz = _call_tool_with_retry(
                trace, "generate_quiz",
                lambda: generate_quiz(topic, count), force_error)
            quiz = dict(quiz, grounded=False, source=None)
        # §96 (F1, live): verification drops shrink the quiz
        # below the requested count — top it back up from the
        # deterministic bank, so a 10-question request is a
        # 10-question quiz even when half the LLM questions
        # fail verification.
        quiz = _top_up_quiz(quiz, topic, count, trace)
        # §96 (P2-3): a generated quiz with no questions is not
        # a quiz — the reply below indexes questions[0], so an
        # empty list would crash the turn. Fail honestly instead.
        if not isinstance(quiz.get("questions"), list) \
                or not quiz["questions"]:
            raise ValueError("generated quiz has no questions")
        quiz_state = {"topic": quiz["topic"],
                      "questions": quiz["questions"],
                      "current_index": 0, "score": 0,
                      "total_answered": 0}
        # §88: the client renders data.quiz.questions, so it
        # carries ONLY the question being asked right now — the
        # full set used to ride along and the client showed all
        # 3 when the student asked for 1. total_questions says
        # how many the quiz holds; the state above keeps them
        # all for grading. §91: the header used to say just
        # "(3 أسئلة)" while only Question 1 was shown — the
        # student read it as "3 questions, 2 missing". The
        # header now names the question actually shown AND the
        # quiz's real size ("Question 1 of 3"), where the size
        # is the count AFTER verification drops and the §96
        # top-up (never the requested count), so the header
        # number always equals the number of questions the quiz
        # actually holds.
        total = len(quiz["questions"])
        quiz_for_client = dict(quiz)
        quiz_for_client["questions"] = quiz["questions"][:1]
        quiz_for_client["total_questions"] = total
        reply_count = (("سؤال واحد" if total == 1
                        else f"السؤال 1 من {total} أسئلة")
                       if is_arabic(quiz["questions"][0].get("question") or "")
                       else ("1 question" if total == 1
                             else f"Question 1 of {total} questions"))
        return {
            "tool": "generate_quiz",
            "mode": mode,
            "current_quiz": quiz_state,
            "last_topic": canonical_topic(topic),
            "last_tool": "generate_quiz",
            "data": {"quiz": quiz_for_client},
            "reply": ((f"إليك اختبارك في {quiz['topic']} "
                      f"({reply_count}):\n\n")
                      if is_arabic(quiz["questions"][0].get("question") or "")
                      else (f"Here is your quiz on {quiz['topic']} "
                            f"({reply_count}):\n\n"))
                      + _format_question(quiz["questions"][0], 1),
            "trace": trace.steps,
        }
    except Exception as exc:  # noqa: BLE001 - honest failure, no crash
        # §96 (P2-3): any failure in the quiz node — a bad tool
        # call, an empty generation, a corrupt state — is a
        # graceful error, never a 500.
        return {"tool": "generate_quiz", **_graceful_error(trace, exc)}



def _node_grade(state: dict) -> dict:
    from . import _llm_grade
    trace = _new_trace(state)
    clean = state["message"]
    force_error = state.get("force_error", False)
    quiz = state.get("current_quiz")
    try:
        trace.add("evaluate_answer",
                  "a quiz is active and the message looks like an "
                  "answer, so I grade it against the current question")
        _emit_progress("grade")
        # §96 (P2-3): validate the quiz state FIRST — a missing
        # or empty question list, a non-dict question, or an
        # index outside the questions is not a quiz at all, and
        # grading it would index past the end (or into the wrong
        # question). Route it to the no-active-quiz message.
        if not _quiz_state_usable(quiz):
            return _no_active_quiz(trace, clean)
        # Letter/number answers go through the deterministic
        # grader. Anything else is a free-text answer: the LLM
        # grades it when a key is present; without one (or if
        # grading fails) the question is NOT consumed — the student
        # is asked for a letter instead of being marked wrong for
        # wording. A finished quiz goes through the tool, which
        # answers "already finished" instead of indexing past the
        # last question.
        if quiz.get("current_index", 0) >= len(quiz.get("questions", [])):
            result = _call_tool_with_retry(
                trace, "evaluate_answer",
                lambda: evaluate_answer(quiz, clean), force_error)
        elif _ANSWER_RE.search(clean):
            result = _call_tool_with_retry(
                trace, "evaluate_answer",
                lambda: evaluate_answer(quiz, clean), force_error)
        else:
            question = quiz["questions"][quiz.get("current_index", 0)]
            # §94: the free-text grading wrapper follows the
            # QUESTION's language (decision 85) — _llm_grade
            # already writes its feedback in that language, but
            # the "Correct!" / "The correct answer is" wrapper
            # around it was always English.
            ar = is_arabic(question["question"])
            graded = False
            if llm.available():
                trace.add("llm_grade",
                          "free-text answer: one LLM call "
                          "grades it against the correct option")
                try:
                    grade = _llm_grade(question, clean)
                    correct_idx = question["correct"]
                    if grade["correct"]:
                        feedback = (f"صحيح! {grade['feedback']} "
                                    f"{question['explanation']}" if ar
                                    else f"Correct! {grade['feedback']} "
                                    f"{question['explanation']}")
                    else:
                        feedback = (
                            f"{grade['feedback']} الإجابة الصحيحة هي "
                            f"{chr(97 + correct_idx).upper()}) "
                            f"{question['options'][correct_idx]}. "
                            f"{question['explanation']}"
                        ) if ar else (
                            f"{grade['feedback']} The correct "
                            f"answer is "
                            f"{chr(97 + correct_idx).upper()}) "
                            f"{question['options'][correct_idx]}. "
                            f"{question['explanation']}")
                    result = _finish_grading(
                        quiz, grade["correct"], feedback)
                    graded = True
                except Exception as exc:  # noqa: BLE001 - ask for a letter
                    trace.add("llm_grade_failed",
                              f"LLM grading failed ({exc}); "
                              "asking for a letter instead")
            if not graded:
                idx = quiz.get("current_index", 0)
                result = {
                    "finished": False,
                    "correct": None,
                    "feedback": (
                        "مقدرتش أصحح دي كإجابة — رد بحرف الإجابة "
                        "(a أو b أو c أو d) أو بنص الاختيار بالظبط."
                    ) if ar else (
                        "I could not grade that as an answer — "
                        "reply with the letter of your answer "
                        "(a, b, c or d), or the exact option "
                        "text."),
                    "score": quiz.get("score", 0),
                    "total": len(quiz.get("questions", [])),
                    "question_index": idx,
                    "next_question": question,
                }
        reply = result["feedback"]
        if result.get("next_question") is not None:
            reply += ("\n\n" + _format_question(
                result["next_question"],
                quiz.get("current_index", 0) + 1))
        elif result.get("summary"):
            reply += "\n\n" + result["summary"]
        return {
            "tool": "evaluate_answer",
            "last_tool": "evaluate_answer",
            "current_quiz": quiz,
            "data": {"evaluation": result,
                     "quiz": {"topic": quiz.get("topic"),
                              "score": quiz.get("score", 0),
                              "current_index": quiz.get("current_index", 0),
                              "total": len(quiz.get("questions", []))}},
            "reply": reply,
            "trace": trace.steps,
        }
    except Exception as exc:  # noqa: BLE001 - honest failure, no crash
        # §96 (P2-3): any failure in the grade node is a graceful
        # error, never a 500.
        return {"tool": "evaluate_answer", **_graceful_error(trace, exc)}



def _node_finalize(state: dict) -> dict:
    """Every branch converges here: append the turn to history
    (capped) and stamp the session, so the checkpointer saves it."""
    history = list(state.get("history") or [])
    history.append({"role": "user", "content": state["message"]})
    history.append({"role": "assistant",
                    "content": state.get("reply", "")})
    return {"history": history[-MAX_HISTORY:],
            "updated_at": time.time()}
