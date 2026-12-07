"""Free-chat intent router (decision 74-fix).

The free chat must answer questions about the USER from the
user's saved memories and the conversation — never by searching
the web for the user's own information (a ChatGPT conversation
the user shared showed the opposite failure: the assistant
forgot the user's name, then web-searched a song called
"أنا اسمي إيه"). The old code gated search only with
`rule_says_no_search`, which covers greetings, creative
writing, opinions and code — not personal questions.

Contract (screenshot 4, "Intelligent Memory Router", as the
user asked on 2026-12-05): one JSON decision per message —

    {"intent": "profile_lookup", "memory_keys": ["name"],
     "need_conversation_history": false,
     "need_web_search": false, "confidence": 0.99}

with six base intents:

- profile_lookup — asks for a stored fact about the user
  (name, age, job, preferences …): answer from saved facts,
  never search; `memory_keys` names the facts to load.
- conversation_recall — asks what was said or discussed
  earlier: answer from the conversation history, never search.
- memory_update — tells the assistant something to remember:
  no search; the stored fact is extracted by the Memory
  Extraction Engine (phase 2, not this build).
- general_question — a general question needing no web search
  (stable knowledge, greetings, creative writing, code):
  no search.
- current_information — needs live/current information
  (prices, news, weather, results): search allowed.
- external_search — needs a web lookup of something in the
  world (a song, a film, a book, a capital): search allowed.

The router mirrors the Problem 3 router contract (decision
21): general signals first, a constrained LLM fallback only
when the signals cannot decide, one JSON call, the keyword
result kept if the LLM fails, and every result carries `by`
("keyword" or "llm").

Stage 1 is GENERAL semantic signals, not a list of questions:
- a memory-update statement ("remember …", "my name is …",
  "اسمي محمود") is an update, not a question;
- a live/current concept (news, price, weather, match) means
  current_information; a media/lookup concept (song, film,
  book, capital) means external_search — checked before the
  personal signals, so a message that names one of these is
  about the world even when it also carries first-person
  wording ("ما اسم الأغنية «أنا اسمي إيه»؟" is about the
  song, not about the user's name);
- a recall shape ("what did I tell you …", "قولتلك ايه")
  means conversation_recall;
- first-person reference (I / my / أنا / عندي / بتاعي …) or a
  personal attribute (my name / my job / اسمي / شغلي …) means
  profile_lookup — this is what makes unlisted personal
  questions ("أنا بشتغل فين؟", "عندي كام سنة؟", "ايه أكتر أكل
  بحبه؟") classify correctly without ever having been written
  down;
- a "when" question means current_information (checked after
  the personal signals, so "عيد ميلادي امتى" stays personal);
  an explanation or stable-fact question ("explain …",
  "what is …", "اشرح …") and a "what day/time is it" question
  mean general_question — the answer is stable knowledge, or
  the date is already in the prompt;
- greetings, creative writing, and code/calculation are not
  memory intents; they route as general_question with
  need_web_search=false, which preserves today's no-search
  behaviour for them.

`memory_keys` tells the response generator WHICH saved facts
to load instead of injecting all memories — for the memory
intents only. Anything else may need any stored fact as
context (e.g. the user's city for a weather question), so it
keeps all memories. `select_memories` implements the
selection; when the filter matches nothing it returns all
memories rather than starving the answer.

A wrong stage-1 call costs little either way: a false
"profile_lookup" only skips a search the main model can
answer from knowledge, and a false "external_search" only
costs one grounded call — and the grounded prompt still
carries the personal-memory rules, so saved facts win there
too.
"""
from __future__ import annotations

import json
import re

from . import llm
from .search import _WHOLE_NO_SEARCH, rule_says_no_search

FREE_INTENTS = frozenset({"profile_lookup", "conversation_recall",
                          "memory_update", "general_question",
                          "current_information", "external_search",
                          "unknown"})

# The memory-key vocabulary the router may return. Kept small
# and generic: the keys name kinds of facts, never a specific
# value or question.
MEMORY_KEYS = ("name", "age", "job", "city", "preferences",
               "family", "phone", "birthday")

# --- stage 1 signals ------------------------------------------------

# Live/current concepts (normalised form, matched as
# substrings): the answer changes day to day.
_EXTERNAL_LIVE_MARKERS = (
    "اخبار", "news", "سعر", "اسعار", "price", "طقس", "weather",
    "مباراه", "match",
)

# Media/lookup concepts: things in the world to look up.
_EXTERNAL_LOOKUP_MARKERS = (
    "اغنيه", "song", "فيلم", "movie", "film", "مسلسل", "series",
    "كتاب", "book", "عاصمه", "capital",
)

# Words that mark a memory-update statement. Only counted when
# the message is NOT a question (see _QUESTION_MARKERS).
_MEMORY_UPDATE_WORDS = (
    "remember", "افتكر", "احفظ", "don't forget", "متنساش",
)

# Question markers: if any is present the message asks
# something instead of stating it.
_QUESTION_MARKERS = (
    "؟", "?", "ايه", "مين", "فين", "امتى", "ازاي", "ليه", "هل",
    "what", "who", "when", "where", "how", "why", "is my",
    "are you",
)

# Recall shapes: the message asks about the conversation
# itself (normalised form for Arabic, lowercased for English).
_RECALL_SIGNALS = (
    "what did i", "what did we", "what did you say",
    "what was i", "do you remember", "هل تتذكر",
    "قولتلك", "قولت لك", "قلت لك", "ايه اللي قولته",
    "ماذا قلت", "اتكلمنا عن ايه", "كنا بنتكلم عن ايه",
    "فاكر ايه", "فاكر لما",
)

# A "when" question asks for a time — for an event or a match
# that is current information. Checked AFTER the personal
# signals: "عيد ميلادي امتى" is about the user's birthday, not
# about a date on the web.
_WHEN_SIGNALS = ("امتى", "متى")
_WHEN_TOKENS = frozenset({"when"})

# General-knowledge question concepts: the answer is stable
# knowledge, so no search is needed. Checked after the
# external and personal signals: "what is the price" and
# "what is my name" already routed above.
_EXPLAIN_SIGNALS = (
    "explain", "اشرح", "what is", "what are", "ما هو", "ما هي",
    "define", "how does", "how do", "ازاي", "كيف", "يعني ايه",
    "عرفني",
)

# "What day/time is it" — the date is already in the system
# prompt, so no search is needed.
_DATE_PHRASES = (
    "النهارده اي", "النهارده ايه", "what day is it",
    "what is today", "what time is it", "الساعه كام",
    "التاريخ ايه", "التاريخ النهارده",
)

# First-person reference, matched as whole tokens. Bare "لي" is
# NOT here on purpose: "اشرح لي" (explain to me) and "قول لي"
# (tell me) use it as the preposition "to me", so it would
# misroute ordinary requests as personal — "ليا" and "بتاعي"
# carry the first-person meaning instead.
_FIRST_PERSON_TOKENS = frozenset({
    "انا", "عندي", "لدي", "ليا", "بتاعي", "بتاعتي",
    "i", "my", "me", "mine", "myself",
})

# Conservative personal-attribute signals for DETECTION
# (substrings on the normalised text / phrases on the
# lowercased text). Possessive forms on purpose: bare "مدينه"
# would match the place name "مدينه نصر", bare "عمر" the actor
# "عمر الشريف" — "مدينتي" and "عمري" can only be about the
# user. Bare "سنه" is NOT here either (see _KEY_SIGNALS: it
# only names a key once the message is already personal).
_PERSONAL_AR = (
    "اسمي", "عمري", "شغلي", "وظيفتي", "مهنتي", "مدينتي",
    "بلدي", "اهلي", "عيلتي", "تليفوني", "رقمي",
    "بحب", "بشتغل", "ساكن", "بكره", "عايز", "عايزه",
    "مفضل", "اكل", "عيد ميلاد",
)
_PERSONAL_EN = (
    "my name", "my age", "my job", "my work", "my favorite",
    "my favourite", "my birthday", "my phone", "my family",
    "my city", "my country", "i like", "i love", "i hate",
    "i work", "i live", "how old am i", "who am i",
)

# Per-key signal words for KEY DERIVATION and for matching
# saved-fact lines in select_memories. Generous on purpose —
# these are only consulted once the message is already
# personal (or when filtering memory lines), so a bare word
# like "سنه" or "اسم" cannot misroute a world question: the
# external-marker check runs first.
# (key, arabic substrings, english phrases, english tokens)
_KEY_SIGNALS = (
    ("name", ("اسم",), ("my name",), ("name",)),
    ("age", ("عمر", "سنه"), ("my age", "how old am i"),
     ("age", "old")),
    ("job", ("شغل", "وظيفه", "مهنه", "بشتغل"),
     ("my job", "my work", "i work"), ("job", "work")),
    ("city", ("مدينه", "بلد", "ساكن"),
     ("my city", "my country", "i live"), ("city", "country")),
    ("preferences", ("بحب", "بكره", "مفضل", "اكل"),
     ("my favorite", "my favourite", "i like", "i love",
      "i hate"), ("favorite", "favourite", "food", "like",
                   "love")),
    ("family", ("اهل", "عيله"), ("my family",), ("family",)),
    ("phone", ("تليفون", "رقم"), ("my phone",),
     ("phone", "number")),
    ("birthday", ("عيد ميلاد",), ("my birthday",),
     ("birthday",)),
)

# The LLM fallback's decisions, keyed on the normalised
# message — same shape as the tutor router's cache (decision
# 21): a repeated ambiguous message reuses the decision
# instead of calling again.
_LLM_CACHE: dict = {}
_LLM_CACHE_MAX = 200

# Decision 81: the document-question decisions, keyed on the
# normalised message like _LLM_CACHE — a repeated message
# reuses the decision instead of calling again. Kept separate
# from _LLM_CACHE because the cached shape differs (a single
# boolean, not an intent tuple).
_DOC_CACHE: dict = {}


def _norm(text: str) -> str:
    """Normalise Arabic spelling for signal matching (same five
    replacements as the tutor router's _norm_ar): Egyptian
    Arabic writes ة as ه and ى as ي, and أ/إ/آ as ا. Applied
    to the message AND the signal lists, so both sides match;
    the original text is never rewritten."""
    return (text.replace("ة", "ه").replace("ى", "ي")
                .replace("أ", "ا").replace("إ", "ا").replace("آ", "ا"))


def _tokens(norm: str) -> set:
    return set(re.split(r"[^\w]+", norm, flags=re.UNICODE)) - {""}


def _keys_for(lower: str, norm: str) -> list:
    """The memory keys a message is about, in canonical order.
    Only called for the memory intents — never for world
    questions, where the keys do not apply."""
    toks = _tokens(norm)
    keys = []
    for key, ar_words, en_phrases, en_tokens in _KEY_SIGNALS:
        if (any(_norm(w) in norm for w in ar_words)
                or any(p in lower for p in en_phrases)
                or (toks & set(en_tokens))):
            keys.append(key)
    return keys


def _is_memory_update(lower: str, norm: str) -> bool:
    """True when the message STATES a fact to remember rather
    than asking something: a remember/save word with no
    question marker, "my name is …", or "اسمي <name>"."""
    if any(m in lower or m in norm for m in _QUESTION_MARKERS):
        return False
    if any(_norm(w) in norm or w in lower
           for w in _MEMORY_UPDATE_WORDS):
        return True
    if "my name is" in lower:
        return True
    toks = _tokens(norm)
    return "اسمي" in toks and len(toks) > 1


def _keyword_classify(message: str) -> tuple:
    """Stage 1: general signals only. Returns (intent,
    memory_keys, need_conversation_history, need_web_search,
    reason)."""
    text = (message or "").strip()
    lower = text.lower()
    norm = _norm(lower)
    if not norm:
        return ("unknown", [], False, True,
                "empty message, nothing to decide from")
    # 1. A memory-update statement: the user gives a fact, so
    # nothing is looked up at all.
    if _is_memory_update(lower, norm):
        return ("memory_update", _keys_for(lower, norm), False,
                False,
                "message states a fact to remember, so nothing "
                "is searched")
    # 2. A live/current concept means the answer changes day to
    # day; a media/lookup concept means the message is about a
    # thing in the world. Both win over personal wording: the
    # question is about that thing, not about the user.
    if any(_norm(w) in norm for w in _EXTERNAL_LIVE_MARKERS):
        return ("current_information", [], False, True,
                "message names a live topic (news, price, "
                "weather, match), so it needs current "
                "information from the web")
    if any(_norm(w) in norm for w in _EXTERNAL_LOOKUP_MARKERS):
        return ("external_search", [], False, True,
                "message names an external topic (song, film, "
                "book, capital), so it is about the world, not "
                "the user")
    # 3. A recall shape: the question is about the conversation
    # itself, answered from history.
    if any(_norm(w) in norm for w in _RECALL_SIGNALS):
        return ("conversation_recall", _keys_for(lower, norm),
                True, False,
                "message asks about the conversation itself, so "
                "it is answered from history, not the web")
    # 4. First-person reference or a personal attribute: the
    # message is about the user and their stored facts.
    if (_tokens(norm) & _FIRST_PERSON_TOKENS
            or any(_norm(w) in norm for w in _PERSONAL_AR)
            or any(p in lower for p in _PERSONAL_EN)):
        return ("profile_lookup", _keys_for(lower, norm), False,
                False,
                "message refers to the user or their personal "
                "attributes, so it is answered from saved facts, "
                "not the web")
    # 5. A "when" question asks for a time — for an event that
    # is current information.
    if (any(_norm(w) in norm for w in _WHEN_SIGNALS)
            or _tokens(norm) & _WHEN_TOKENS):
        return ("current_information", [], False, True,
                "message asks when something happens, so it "
                "needs current information from the web")
    # 6. A general-knowledge question: the answer is stable
    # knowledge, so no search is needed.
    if any(_norm(w) in norm for w in _EXPLAIN_SIGNALS):
        return ("general_question", [], False, False,
                "message asks for an explanation or a stable "
                "fact, so no web search is needed")
    # 7. "What day/time is it": the date is already in the
    # system prompt, so no search is needed.
    if any(_norm(w) in norm for w in _DATE_PHRASES):
        return ("general_question", [], False, False,
                "message asks for the current date or time, "
                "which is already in the prompt")
    # 8. Greetings, creative writing, and code/calculation are
    # not memory intents; they route as general_question with
    # no search, which preserves today's no-search behaviour
    # for them.
    if rule_says_no_search(text):
        return ("general_question", [], False, False,
                "message is a greeting, a creative request, or "
                "code/calculation, which never needs a web search")
    # 9. No signal matched — the LLM fallback decides.
    return ("unknown", [], False, True,
            "no keyword signal matched, so the LLM fallback "
            "decides (search allowed until then)")


def _llm_json(prompt: str) -> dict:
    """One LLM call returning parsed JSON; retry once on any
    failure or invalid JSON, then raise (the caller keeps the
    keyword result). Mirrors agent._llm_json — a separate copy
    because agent.py imports this module, so importing the
    helper back would be circular. §86: the first attempt runs
    on the Groq utility model (allam-2-7b — router JSON passed
    6/6 live, 0.7-1.3 s/call); the retry runs on the default
    chain (Qwen first), which is the Qwen fallback for any
    utility call that returns invalid JSON."""
    messages = [
        {"role": "system",
         "content": "Answer with valid JSON only. No markdown fences, "
                    "no extra text. Temperature 0."},
        {"role": "user", "content": prompt},
    ]
    last_exc: Exception | None = None
    for attempt in (1, 2):
        try:
            if attempt == 1:
                raw = llm.chat_utility(messages, temperature=0.0,
                                       max_tokens=2048, min_interval=2.0)
            else:
                raw = llm.chat(messages, temperature=0.0, max_tokens=2048,
                               min_interval=2.0)
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
                cleaned = re.sub(r"\s*```$", "", cleaned)
            data = json.loads(cleaned)
            if not isinstance(data, dict):
                raise ValueError("LLM returned JSON that is not an object")
            return data
        except Exception as exc:  # noqa: BLE001 - retry once, then fallback
            last_exc = exc
            if attempt == 1:
                continue
    raise RuntimeError(f"LLM JSON failed after 1 retry: {last_exc}")


def _llm_classify_free(message: str) -> tuple:
    """Stage 2: one constrained LLM call (temperature 0, JSON
    only), used ONLY when the keyword signals cannot decide.
    Returns (intent, memory_keys, need_conversation_history,
    need_web_search). Raises on an invalid intent or an LLM
    failure — the caller keeps the keyword result `unknown`."""
    keys = ", ".join(f'"{k}"' for k in MEMORY_KEYS)
    prompt = (
        "You route one free-chat message for a memory-aware "
        "assistant. Return JSON only: {\"intent\": ..., "
        "\"memory_keys\": ..., \"need_conversation_history\": ..., "
        "\"need_web_search\": ..., \"confidence\": ...}. "
        "intent is exactly one of: profile_lookup (the user asks "
        "about themselves — their name, age, job, home, "
        "preferences, or anything they told the assistant "
        "before), conversation_recall (the user asks what was "
        "said or discussed earlier in this conversation), "
        "memory_update (the user tells the assistant something "
        "to remember), general_question (a general question "
        "needing no web search — stable knowledge, a greeting, "
        "creative writing, code), current_information (the "
        "answer needs live/current information — prices, news, "
        "weather, results), external_search (the answer needs a "
        "web lookup of something in the world — a song, a film, "
        "a book, a place), unknown (no intent at all, e.g. "
        "gibberish). "
        "memory_keys is the list of stored-fact kinds the "
        "answer needs, each one of: " + keys + " — e.g. "
        "[\"name\"] for a name question, [] when none apply. "
        "need_conversation_history is true only for "
        "conversation_recall. need_web_search is true only for "
        "current_information and external_search. confidence is "
        "0-1. "
        "A message that names a song, film, or book is "
        "external_search even when it quotes first-person words "
        "— the question is about that work, not about the user. "
        "Examples (different messages, same patterns):\n"
        "- \"My name is Sara, remember it\" -> {\"intent\": "
        "\"memory_update\", \"memory_keys\": [\"name\"], "
        "\"need_conversation_history\": false, "
        "\"need_web_search\": false, \"confidence\": 0.95}\n"
        "- \"What did I tell you about my job?\" -> {\"intent\": "
        "\"conversation_recall\", \"memory_keys\": [\"job\"], "
        "\"need_conversation_history\": true, "
        "\"need_web_search\": false, \"confidence\": 0.9}\n"
        "- \"What is my name?\" -> {\"intent\": "
        "\"profile_lookup\", \"memory_keys\": [\"name\"], "
        "\"need_conversation_history\": false, "
        "\"need_web_search\": false, \"confidence\": 0.99}\n"
        "- \"What is the song playing in this video called?\" -> "
        "{\"intent\": \"external_search\", \"memory_keys\": [], "
        "\"need_conversation_history\": false, "
        "\"need_web_search\": true, \"confidence\": 0.9}\n"
        "- \"What is the price of gold today?\" -> {\"intent\": "
        "\"current_information\", \"memory_keys\": [], "
        "\"need_conversation_history\": false, "
        "\"need_web_search\": true, \"confidence\": 0.95}\n"
        "- \"Explain how rain forms\" -> {\"intent\": "
        "\"general_question\", \"memory_keys\": [], "
        "\"need_conversation_history\": false, "
        "\"need_web_search\": false, \"confidence\": 0.85}\n"
        "- \"blorp\" -> {\"intent\": \"unknown\", "
        "\"memory_keys\": [], \"need_conversation_history\": "
        "false, \"need_web_search\": false, "
        "\"confidence\": 0.5}\n"
        f"\nMessage: {message}")
    data = _llm_json(prompt)
    intent = data.get("intent")
    if intent not in FREE_INTENTS:
        raise ValueError(f"LLM router returned unknown intent {intent!r}")
    keys_out = data.get("memory_keys")
    if not isinstance(keys_out, list):
        keys_out = []
    # Unknown keys are dropped, not fatal: one bad key must not
    # discard an otherwise good classification.
    keys_out = [k for k in keys_out
                if isinstance(k, str) and k in MEMORY_KEYS]
    need_history = data.get("need_conversation_history")
    if not isinstance(need_history, bool):
        need_history = intent == "conversation_recall"
    need_web = data.get("need_web_search")
    if not isinstance(need_web, bool):
        need_web = intent in ("current_information",
                              "external_search")
    return intent, keys_out, need_history, need_web


def route_free_chat(message: str, check_documents: bool = False) -> dict:
    """Route one free-chat message. Returns {"intent",
    "memory_keys", "need_conversation_history",
    "need_web_search", "needs_documents", "by", "reason"}: `by`
    is "keyword" when the stage-1 signals decided, "llm" when
    the fallback did. The LLM runs only when the signals cannot
    decide, and any failure keeps the keyword result — it never
    overrides a signal that already decided.

    Decision 81: with check_documents=True the result also
    carries needs_documents — whether the message asks about
    the user's own uploaded documents. The constrained LLM
    classifier judges every message that could be one (§96
    P2-11: only an empty message, a whole-message greeting /
    thanks, or a single word with no document noun is
    short-circuited to False first — a possessive document
    question such as 'ايه اللي مكتوب في الـ PDF بتاعي؟' reads
    as a personal question to the keyword signals, yet it IS
    about a file, so no intent is short-circuited); the
    classifier's prompt says questions about the user are
    NOT document questions, so personal questions still come
    back False. Any failure — or no LLM at all — fails closed
    to False: the main chat's default is the free answer, and
    the library is searched only when the user asks. With
    check_documents=False (the default) the field is False and
    no extra call is made, so existing callers are untouched."""
    (intent, keys, need_history, need_web,
     reason) = _keyword_classify(message)
    needs_documents = (_needs_documents(message, intent)
                       if check_documents else False)
    if intent != "unknown" or not llm.available():
        return {"intent": intent, "memory_keys": keys,
                "need_conversation_history": need_history,
                "need_web_search": need_web,
                "needs_documents": needs_documents, "by": "keyword",
                "reason": reason}
    # §96 (P2-11): the LLM-decision cache is keyed by (message,
    # router intent) — the decision depends on the intent the
    # keyword stage reached, so two turns with the same text
    # but a different intent never share one.
    cache_key = (_norm((message or "").strip().lower()), intent)
    cached = _LLM_CACHE.get(cache_key)
    if cached is not None:
        c_intent, c_keys, c_history, c_web = cached
        return {"intent": c_intent, "memory_keys": c_keys,
                "need_conversation_history": c_history,
                "need_web_search": c_web,
                "needs_documents": needs_documents, "by": "llm",
                "reason": "same message as before, so the cached "
                          "LLM decision is reused (no LLM call)"}
    try:
        (llm_intent, llm_keys, llm_history,
         llm_web) = _llm_classify_free(message)
    except Exception:  # noqa: BLE001 - keep the keyword result
        return {"intent": intent, "memory_keys": keys,
                "need_conversation_history": need_history,
                "need_web_search": need_web,
                "needs_documents": needs_documents, "by": "keyword",
                "reason": reason + "; the LLM fallback failed, so "
                          "the keyword result stands"}
    if len(_LLM_CACHE) >= _LLM_CACHE_MAX:
        _LLM_CACHE.pop(next(iter(_LLM_CACHE)))
    _LLM_CACHE[cache_key] = (llm_intent, llm_keys, llm_history,
                             llm_web)
    return {"intent": llm_intent, "memory_keys": llm_keys,
            "need_conversation_history": llm_history,
            "need_web_search": llm_web,
            "needs_documents": needs_documents, "by": "llm",
            "reason": "keyword signals could not decide, so the "
                      "LLM classified it"}


def _llm_needs_documents(message: str) -> bool:
    """One constrained LLM call (temperature 0, JSON only)
    deciding the document question (decision 81): does the
    message ask about the user's OWN uploaded documents or
    files? No phrase list is consulted anywhere — the model
    judges the reference semantically, so unlisted phrasings
    classify by meaning, not by matching a written-down list.
    Raises on an invalid reply or an LLM failure; the caller
    fails closed to False."""
    prompt = (
        "You decide one thing about a chat message: does the "
        "user ask about their OWN uploaded documents or files? "
        "Return JSON only: {\"needs_documents\": ..., "
        "\"confidence\": ..., \"reason\": ...}. "
        "needs_documents is true only when the message asks to "
        "use, summarize, explain, quote, or find something IN a "
        "document or file the user uploaded — or asks what their "
        "files say. It is FALSE for a general knowledge question, "
        "even when its topic overlaps with their files: the user "
        "did not ask about their files, so the answer comes from "
        "general knowledge. It is FALSE for questions about the "
        "user themselves (their name, job, preferences) and for "
        "questions about the conversation itself. confidence is "
        "0-1; reason is one short sentence. "
        "Examples (different messages, same patterns):\n"
        "- \"Summarize the report I uploaded\" -> "
        "{\"needs_documents\": true, \"confidence\": 0.95, "
        "\"reason\": \"asks to summarize a file the user uploaded\"}\n"
        "- \"What does the file say about the budget?\" -> "
        "{\"needs_documents\": true, \"confidence\": 0.9, "
        "\"reason\": \"asks what an uploaded file says\"}\n"
        "- \"Explain how rain forms\" -> "
        "{\"needs_documents\": false, \"confidence\": 0.9, "
        "\"reason\": \"a general knowledge question, not about "
        "their files\"}\n"
        "- \"What is my name?\" -> {\"needs_documents\": false, "
        "\"confidence\": 0.95, \"reason\": \"asks about the user, "
        "not about their files\"}\n"
        f"\nMessage: {message}")
    data = _llm_json(prompt)
    needs = data.get("needs_documents")
    if not isinstance(needs, bool):
        raise ValueError(
            "LLM router returned no needs_documents boolean")
    return needs


# Document nouns (both languages) — the only words that can make
# a one-word message a document question ("الملف", "my file").
# Mirrors agent._DOC_WORDS, kept separate because agent imports
# this module and cannot be imported back.
_DOC_REF_TOKENS = {"ملف", "الملف", "مستند", "المستند", "مستندات",
                   "ملفات", "مرفق", "المرفق", "كتاب", "الكتاب",
                   "file", "files", "document", "documents", "pdf",
                   "doc", "docs"}


def _needs_documents_short_circuit(message: str) -> bool | None:
    """False when the message CANNOT be a document question, so
    no LLM call is spent — None when the classifier must judge
    (§96 P2-11). Empty, a whole-message greeting/thanks ("hi",
    "تمام"), or a single word with no document noun ("2+2",
    "ok") can never ask about the user's files. A one-word
    document reference ("الملف", "PDF") still reaches the
    classifier, and so does any two-word message ("لخص لي" may
    mean the uploaded file in context) — the short-circuit is
    deliberately narrow, and the fail-closed default (False)
    covers the rest."""
    text = (message or "").strip()
    if not text:
        return False
    norm = _norm(text.lower())
    stripped = re.sub(r"[^\w\s\u0600-\u06FF]", "", norm).strip()
    if stripped in _WHOLE_NO_SEARCH:
        return False
    words = _tokens(norm)
    if len(words) <= 1 and not (words & _DOC_REF_TOKENS):
        return False
    return None


def _needs_documents(message: str, intent: str | None = None) -> bool:
    """The document question (decision 81): True only when the
    message asks about the user's uploaded documents. The LLM
    classifier is the only judge — no intent is short-circuited
    to False first. (The first version skipped memory intents
    outright, which broke a natural phrasing class: 'ايه اللي
    مكتوب في الـ PDF بتاعي؟' reads as profile_lookup to the
    keyword signals — the possessive 'بتاعي' — yet it IS a
    document question, and it never reached the classifier.
    Personal questions are still safe: the classifier's prompt
    says explicitly that questions about the user are NOT
    document questions, so they come back False and are answered
    from memory as before, decision 74-fix intact.) Any failure
    — or no LLM at all — fails closed to False, the main chat's
    default. Cached per (message, router intent) (§96 P2-11):
    the decision depends on the intent the keyword stage
    reached, so the same text under a different intent never
    shares one."""
    short = _needs_documents_short_circuit(message)
    if short is not None:
        return short
    if not llm.available():
        return False
    cache_key = (_norm((message or "").strip().lower()), intent)
    cached = _DOC_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        needs = _llm_needs_documents(message)
    except Exception:  # noqa: BLE001 - fail closed to free chat
        return False
    if len(_DOC_CACHE) >= _LLM_CACHE_MAX:
        _DOC_CACHE.pop(next(iter(_DOC_CACHE)))
    _DOC_CACHE[cache_key] = needs
    return needs


def select_memories(memories: str | None, keys: list) -> str | None:
    """Keep only the saved-fact lines relevant to `keys`
    (screenshot-4 contract: the router says WHICH memories to
    load, instead of injecting all of them). `memories` is the
    pre-formatted "- fact" string from decision 74. Empty keys,
    unknown keys, or a filter that matches nothing all return
    the memories unchanged — a missed match must never starve
    the answer of facts it may need."""
    if not memories or not keys:
        return memories
    wanted = [k for k in keys if k in MEMORY_KEYS]
    if not wanted:
        return memories
    lines = [ln.strip() for ln in memories.splitlines() if ln.strip()]
    kept = [ln for ln in lines
            if _line_matches_keys(ln, wanted)]
    return "\n".join(kept) if kept else memories


def _line_matches_keys(line: str, keys: list) -> bool:
    """True when a saved-fact line is about one of `keys`:
    the key's signal words (Arabic substrings, English phrases
    or whole tokens) appear in the line, or the key word
    itself does."""
    lower = line.lower()
    norm = _norm(lower)
    toks = _tokens(norm)
    for key, ar_words, en_phrases, en_tokens in _KEY_SIGNALS:
        if key not in keys:
            continue
        if (key in toks
                or any(_norm(w) in norm for w in ar_words)
                or any(p in lower for p in en_phrases)
                or (toks & set(en_tokens))):
            return True
    return False
