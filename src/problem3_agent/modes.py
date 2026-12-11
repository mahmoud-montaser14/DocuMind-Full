"""Unified-modes registry (server P3 build).

The 6 listed modes of the unified chat (§92 + libraries mode,
2026-12-08: Libraries is a sixth mode in the slider, not a
composer toggle — the client routes a libraries turn to the
live Shamela / Turath endpoints instead of /agent/chat), shared
contract with the client: GET /agent/modes returns this
registry, and POST /agent/chat accepts `mode` (plus an optional
`scope`) and answers in that mode. The client renders the mode
picker from the registry — the server never hardcodes the UI.

§92: 9 more modes live in LEGACY_MODES — removed from the
slider and never listed, but still ACCEPTED by POST /agent/chat
with their existing behaviour (composer tools send
mode=translate / mode=summarize, the Studio calls the
flashcards / audio paths, old clients may send any of them).
get_mode() / normalize_mode() resolve both lists; list_modes()
returns the 6 listed modes only.

Groups: learn (تعلّم), search (بحث), create (إنشاء), chat
(محادثة). Pills (Search + DeepThink) are allowed in free,
documents, deep_research, tutor, writing and libraries (§101,
user request 2026-12-07: DeepThink works in tutor and writing
normally — this reverses the §100 "search only, DeepThink
stays off there" reading; libraries mode, 2026-12-08: the
DeepThink pill shows there too, like tutor and free chat).
The Documents pill (§86, documents-first with a free
fallback) is allowed in EVERY mode: it rides on the message,
never on the mode.
"""
from __future__ import annotations

import re

MODE_GROUPS = {
    "learn": {"label_ar": "تعلّم", "label_en": "Learn"},
    "search": {"label_ar": "بحث", "label_en": "Research"},
    "create": {"label_ar": "إنشاء", "label_en": "Create"},
    "chat": {"label_ar": "محادثة", "label_en": "Chat"},
}

# Pills allowed per mode: Search + DeepThink in free,
# documents, deep_research, tutor, writing and libraries
# (§101: tutor and writing allow both since 2026-12-07, user
# request — DeepThink works there normally, reversing §100
# Items 4/5; libraries mode, 2026-12-08: the DeepThink pill
# shows there too, like tutor and free chat).
# Every other mode: no Search / DeepThink. The Documents pill
# (§86) is in EVERY mode — on in documents mode by default,
# off everywhere else (the client owns the per-mode default;
# the server only honours the flag the message carries).
_PILLS_FULL = {"search": True, "deepthink": True, "documents": True}
_PILLS_CHAT = {"search": False, "deepthink": False, "documents": True}


def _s(ar: str, en: str) -> dict:
    return {"ar": ar, "en": en}


MODES = [
    {
        "id": "free",
        "label_ar": "محادثة حرة",
        "label_en": "Free chat",
        "group": "chat",
        "icon": "chat",
        "placeholder_ar": "اسأل أي سؤال…",
        "placeholder_en": "Ask anything…",
        "suggestions": [
            _s("اشرح لي التعلم العميق", "Explain deep learning to me"),
            _s("ما هي عاصمة فرنسا؟", "What is the capital of France?"),
            _s("اكتب لي قصة قصيرة", "Write me a short story"),
        ],
        "pills": dict(_PILLS_FULL),
    },
    {
        "id": "documents",
        "label_ar": "المستندات",
        "label_en": "Documents",
        "group": "search",
        "icon": "folder",
        "placeholder_ar": "اسأل عن مستنداتك…",
        "placeholder_en": "Ask about your documents…",
        "suggestions": [
            _s("لخّص لي الملف المرفوع", "Summarise the uploaded file"),
            _s("ما أهم النقاط في مستنداتي؟",
               "What are the key points in my documents?"),
            _s("ابحث في مكتبتي عن الذكاء الاصطناعي",
               "Search my library for artificial intelligence"),
        ],
        "pills": dict(_PILLS_FULL),
    },
    {
        "id": "tutor",
        "label_ar": "المدرّس",
        "label_en": "Tutor",
        "group": "learn",
        "icon": "teacher",
        "placeholder_ar": "اطلب شرحاً أو خطة أو اختباراً…",
        "placeholder_en": "Ask for an explanation, plan or quiz…",
        "suggestions": [
            _s("اشرح التمثيل الضوئي", "Explain photosynthesis"),
            _s("اعمل خطة دراسة للجبر 3 أيام",
               "Make a study plan for algebra over 3 days"),
            _s("اختبرني في الكسور", "Quiz me on fractions"),
        ],
        "pills": dict(_PILLS_FULL),
    },
    {
        "id": "deep_research",
        "label_ar": "بحث معمّق",
        "label_en": "Deep Research",
        "group": "search",
        "icon": "search",
        "placeholder_ar": "موضوع البحث المعمّق…",
        "placeholder_en": "Deep research topic…",
        "suggestions": [
            _s("بحث معمّق عن الذكاء الاصطناعي في التعليم",
               "Deep research on AI in education"),
            _s("بحث معمّق عن الطاقة المتجددة",
               "Deep research on renewable energy"),
            _s("بحث معمّق عن تاريخ الحوسبة",
               "Deep research on the history of computing"),
        ],
        "pills": dict(_PILLS_FULL),
    },
    {
        "id": "writing",
        "label_ar": "كتابة",
        "label_en": "Writing",
        "group": "create",
        "icon": "pen",
        "placeholder_ar": "اكتب أو حسّن نصاً…",
        "placeholder_en": "Write or improve a text…",
        "suggestions": [
            _s("اكتب مقدمة عن الذكاء الاصطناعي",
               "Write an introduction about AI"),
            _s("حسّن هذا النص", "Improve this text"),
            _s("اكتب إيميل رسمي", "Write a formal email"),
        ],
        "pills": dict(_PILLS_FULL),
    },
    {
        # Libraries mode (2026-12-08, his request: "عايز
        # المكتبات يكون وضع منفصل زي المدرس والمحادثة الحرة"):
        # a sixth slider mode, not a composer toggle. The
        # client routes a libraries turn to the live Shamela /
        # Turath endpoints (/libraries/*, /qa/ask with a
        # libraries scope) instead of /agent/chat — this
        # registry entry exists so the slider renders the mode
        # and get_mode() accepts the id; /agent/chat never
        # answers a libraries turn itself. The three-way
        # source selector stays hidden in this mode (the
        # libraries bar carries the scope instead — same
        # precedent as Documents mode), and DeepThink shows
        # like in tutor and free chat.
        "id": "libraries",
        "label_ar": "المكتبات",
        "label_en": "Libraries",
        "group": "search",
        "icon": "book",
        "placeholder_ar": "اسأل في المكتبات…",
        "placeholder_en": "Ask the libraries…",
        "suggestions": [
            _s("ما هي أركان الصلاة حسب كل مذهب؟",
               "What are the pillars of prayer in each school?"),
            _s("قارن بين أقوال العلماء في شروط صحة البيع",
               "Compare scholars' views on the conditions of a "
               "valid sale"),
            _s("ابحث في نواقض الإسلام",
               "Research the nullifiers of Islam"),
        ],
        "pills": dict(_PILLS_FULL),
    },
    {
        # Coding mode (2026-12-08, his request: "عايزين نضيف
        # وضع لأكواد البرمجة عايزة يكون في قوة antigravity و
        # Claude Code ويتعامل مع السياقات الطويلة بدون مشاكل",
        # picked option 1 — in-app chat mode; the local agent
        # that edits files on his PC is a later round, not
        # this one): a seventh slider mode. It is a prompt
        # mode — the turn runs through _node_free with the
        # coding system prompt, code files from the library
        # retrieved as context, and Groq's verified code
        # models first (see _code_context_for /
        # _coding_prefers_gemini in agent.py). Chat-based
        # ONLY: it never edits files, never runs a shell, and
        # never claims to run the code. DeepThink shows like
        # in tutor and free chat.
        "id": "coding",
        "label_ar": "البرمجة",
        "label_en": "Coding",
        "group": "create",
        "icon": "code",
        "placeholder_ar": "اسأل عن الكود…",
        "placeholder_en": "Ask about code…",
        "suggestions": [
            _s("اشرح لي هذه الدالة",
               "Explain this function"),
            _s("ساعدني أصلح هذا الخطأ",
               "Help me fix this error"),
            _s("راجع لي هذا الكود",
               "Review this code"),
        ],
        "pills": dict(_PILLS_FULL),
    },
]

# §92: the 9 modes removed from the slider. They stay
# ACCEPTED by POST /agent/chat (get_mode / normalize_mode
# resolve them) and keep their existing behaviour — the
# composer tools still send mode=translate / mode=summarize,
# the Studio still calls the flashcards / audio paths, and
# old clients may still send any of these ids. They are
# never listed: list_modes() returns MODES only, and GET
# /agent/modes never shows them.
LEGACY_MODES = [
    {
        "id": "quiz",
        "label_ar": "اختبار",
        "label_en": "Quiz",
        "group": "learn",
        "icon": "quiz",
        "placeholder_ar": "اختبرني في…",
        "placeholder_en": "Quiz me on…",
        "suggestions": [
            _s("اختبرني في الجبر", "Quiz me on algebra"),
            _s("أسئلة عن التمثيل الضوئي",
               "Questions about photosynthesis"),
            _s("امتحنني في التاريخ", "Test me on history"),
        ],
        "pills": dict(_PILLS_CHAT),
    },
    {
        "id": "flashcards",
        "label_ar": "بطاقات تعليمية",
        "label_en": "Flashcards",
        "group": "learn",
        "icon": "cards",
        "placeholder_ar": "اعمل بطاقات عن…",
        "placeholder_en": "Make flashcards about…",
        "suggestions": [
            _s("بطاقات عن الجهاز الدوري",
               "Flashcards about the circulatory system"),
            _s("بطاقات مراجعة للكيمياء",
               "Revision flashcards for chemistry"),
            _s("بطاقات عن قواعد اللغة",
               "Flashcards about grammar rules"),
        ],
        "pills": dict(_PILLS_CHAT),
    },
    {
        "id": "audio_overview",
        "label_ar": "نظرة صوتية",
        "label_en": "Audio Overview",
        "group": "create",
        "icon": "audio",
        "placeholder_ar": "موضوع النظرة الصوتية…",
        "placeholder_en": "Audio overview topic…",
        "suggestions": [
            _s("نظرة صوتية عن التمثيل الضوئي",
               "Audio overview of photosynthesis"),
            _s("نظرة صوتية عن ملخص الكتاب",
               "Audio overview of the book summary"),
            _s("نظرة صوتية عن الثورة الصناعية",
               "Audio overview of the Industrial Revolution"),
        ],
        "pills": dict(_PILLS_CHAT),
    },
    {
        "id": "socratic",
        "label_ar": "سقراطي",
        "label_en": "Socratic",
        "group": "learn",
        "icon": "question",
        "placeholder_ar": "ناقشني في…",
        "placeholder_en": "Discuss with me…",
        "suggestions": [
            _s("لماذا السماء زرقاء؟", "Why is the sky blue?"),
            _s("ساعدني أفهم الجاذبية بالأسئلة",
               "Help me understand gravity through questions"),
            _s("ناقشني في الاحتباس الحراري",
               "Discuss global warming with me"),
        ],
        "pills": dict(_PILLS_CHAT),
    },
    {
        "id": "voice",
        "label_ar": "محادثة صوتية",
        "label_en": "Voice",
        "group": "chat",
        "icon": "mic",
        "placeholder_ar": "تحدث بصوتك…",
        "placeholder_en": "Speak…",
        "suggestions": [
            _s("احكِ لي عن الفضاء", "Tell me about space"),
            _s("اشرح لي باختصار التعلم الآلي",
               "Briefly explain machine learning"),
            _s("ما أخبار اليوم؟", "What is the news today?"),
        ],
        "pills": dict(_PILLS_CHAT),
    },
    {
        "id": "study_plan",
        "label_ar": "خطة دراسة",
        "label_en": "Study Plan",
        "group": "learn",
        "icon": "calendar",
        "placeholder_ar": "خطة دراسة لـ…",
        "placeholder_en": "Study plan for…",
        "suggestions": [
            _s("خطة دراسة للفيزياء 5 أيام",
               "Study plan for physics over 5 days"),
            _s("خطة مراجعة قبل الامتحان",
               "Revision plan before the exam"),
            _s("خطة مذاكرة للكيمياء",
               "Study plan for chemistry"),
        ],
        "pills": dict(_PILLS_CHAT),
    },
    {
        "id": "summarize",
        "label_ar": "تلخيص",
        "label_en": "Summarize",
        "group": "create",
        "icon": "summary",
        "placeholder_ar": "لخّص هذا النص أو الموضوع…",
        "placeholder_en": "Summarize this text or topic…",
        "suggestions": [
            _s("لخّص هذا المقال", "Summarise this article"),
            _s("ملخص سريع للتمثيل الضوئي",
               "A quick summary of photosynthesis"),
            _s("لخّص في 5 نقاط", "Summarise in 5 points"),
        ],
        "pills": dict(_PILLS_CHAT),
    },
    {
        "id": "translate",
        "label_ar": "ترجمة",
        "label_en": "Translate",
        "group": "create",
        "icon": "translate",
        "placeholder_ar": "اكتب النص للترجمة…",
        "placeholder_en": "Write text to translate…",
        "suggestions": [
            _s("ترجم إلى الإنجليزية", "Translate into English"),
            _s("ترجم إلى العربية", "Translate into Arabic"),
            _s("ترجم هذا المقطع", "Translate this passage"),
        ],
        "pills": dict(_PILLS_CHAT),
    },
    {
        # Change 7: Problem 4's simplify engine as a mode — the
        # message IS the passage, and `simplify_level`
        # (very_simple / simple / medium) rides per-message on
        # /agent/chat. No document_questions entry: the
        # standalone "أسئلة المستندات" tool is the same feature
        # as Documents mode (both POST /qa/ask over the whole
        # library, cited answers, abstention when not found —
        # and neither scopes to ONE document, so a second mode
        # would duplicate Documents), and Documents is strictly
        # more capable (library + notebook scope).
        "id": "simplify",
        "label_ar": "مبسّط النصوص",
        "label_en": "Simplify Text",
        "group": "learn",
        "icon": "sparkle",
        "placeholder_ar": "الصق النص لتبسيطه…",
        "placeholder_en": "Paste text to simplify…",
        "suggestions": [
            _s("بسّط هذا النص لطفل",
               "Simplify this text for a child"),
            _s("بسّط شرح التمثيل الضوئي",
               "Simplify the photosynthesis explanation"),
            _s("اجعل هذا المقطع أسهل",
               "Make this passage easier"),
        ],
        "pills": dict(_PILLS_CHAT),
    },
]

MODE_IDS = frozenset(m["id"] for m in MODES)
LEGACY_MODE_IDS = frozenset(m["id"] for m in LEGACY_MODES)

# §98 (N-29): the legacy-id contract, made explicit instead
# of accidental. The 9 ids above stay ACCEPTED by POST
# /agent/chat with the behaviour named here — this dict is
# the contract, and test_fix98_rag.py asserts every legacy
# id is in it and resolves through get_mode(). No behaviour
# changes: a legacy id is returned as-is by normalize_mode
# and runs its existing behaviour, never collapsed to free.
# "lives_under" names which of the 6 listed modes the
# feature now belongs to in the UI; "behaviour" names the
# server path that answers it.
LEGACY_MODE_CONTRACT = {
    # Tutor's "اختبرني" action: the router sends quiz to the
    # quiz node (agent.py, chat_mode == "quiz"), never to
    # _node_free.
    "quiz": {"lives_under": "tutor",
             "behaviour": "quiz node (tutor quiz turn)"},
    # Studio flashcards path + the free-chain flashcards
    # system prompt (agent.py _MODE_SYSTEM_PROMPTS).
    "flashcards": {"lives_under": "tutor",
                   "behaviour": "free-chain flashcards prompt; "
                                "Studio flashcards path"},
    # Routing marker, not an answer: /agent/chat returns a
    # short redirect-style reply pointing at the Studio tab
    # (MODE_MARKERS). It belongs to no chat mode — it is a
    # notebook Studio action, so "lives_under" names the
    # Studio, not one of the 5 modes.
    "audio_overview": {"lives_under": "notebooks (Studio)",
                       "behaviour": "marker -> Studio tab"},
    # Tutor's Socratic behaviour, as a free-chain prompt
    # (asks one guiding question at a time, never answers
    # directly).
    "socratic": {"lives_under": "tutor",
                 "behaviour": "free-chain Socratic prompt"},
    # The live voice view's speakable style: at most 3 short
    # sentences, ~200 chars, no markdown.
    "voice": {"lives_under": "free",
              "behaviour": "free-chain voice prompt"},
    # Tutor/Studio study plan, as a free-chain prompt
    # (day-by-day plan; 3 days, beginner when unspecified).
    "study_plan": {"lives_under": "tutor",
                   "behaviour": "free-chain study-plan prompt"},
    # Composer Summarize tool: summary at most 40% of the
    # input, enforced deterministically on the reply (§91);
    # a tool-kind message, so no RAG badge (F-12).
    "summarize": {"lives_under": "free",
                  "behaviour": "free-chain summarize prompt; "
                               "tool-kind (no RAG badge)"},
    # Composer Translate tool: translation only, no
    # explanation; a tool-kind message, so no RAG badge.
    "translate": {"lives_under": "free",
                  "behaviour": "free-chain translate prompt; "
                               "tool-kind (no RAG badge)"},
    # Problem 4's simplify engine as a mode: the message IS
    # the passage, `simplify_level` (very_simple / simple /
    # medium) rides per-message; under the 5 modes it is the
    # level inside the Summarize tool.
    "simplify": {"lives_under": "free",
                 "behaviour": "simplify engine (tool simplify)"},
}
# Lookups cover both lists: a legacy id is a known mode (accepted
# by POST /agent/chat), it is only never LISTED.
_BY_ID = {m["id"]: m for m in MODES + LEGACY_MODES}

# Modes whose /agent/chat turn is a routing marker, not an answer:
# the client calls another endpoint for the real work (deep
# research: /notebooks/research; audio overview: the Studio tab).
# If a message in one of these modes reaches /agent/chat, the
# server returns a short redirect-style reply and never
# hallucinates the report/audio. The value is the client
# destination the marker reply points at.
MODE_MARKERS = {
    "deep_research": "/notebooks/research",
    "audio_overview": "studio",
}

# Modes that may use the Search / DeepThink pills TOGETHER
# (the pair). Search and DeepThink are still gated separately
# below — the pair set is the modes where BOTH apply, which
# since §101 is every listed mode.
PILL_MODES = frozenset(
    m["id"] for m in MODES
    if m["pills"]["search"] and m["pills"]["deepthink"])


def search_allowed(mode_id: str | None) -> bool:
    """Whether the Search pill applies in this mode — the
    registry's own pills.search (tutor and writing allow it
    since §100 Items 4/5)."""
    entry = get_mode(mode_id)
    return bool(entry is not None
                and entry["pills"].get("search") is True)


def deepthink_allowed(mode_id: str | None) -> bool:
    """Whether the DeepThink pill applies in this mode — the
    registry's own pills.deepthink (on in tutor and writing
    too since §101, user request 2026-12-07, reversing the
    §100 "search only" reading)."""
    entry = get_mode(mode_id)
    return bool(entry is not None
                and entry["pills"].get("deepthink") is True)


def get_mode(mode_id: str | None) -> dict | None:
    """The registry entry for a mode id — listed or legacy —
    or None when unknown."""
    if not mode_id:
        return None
    return _BY_ID.get(str(mode_id).strip().lower())


def list_modes() -> list[dict]:
    """The LISTED registry — the 6 slider modes only (copies —
    callers must not mutate it). Legacy modes are never listed."""
    return [dict(m, pills=dict(m["pills"]),
                 suggestions=[dict(s) for s in m["suggestions"]])
            for m in MODES]


def pills_allowed(mode_id: str | None) -> bool:
    """Whether the Search / DeepThink pills apply in this mode."""
    return (str(mode_id or "").strip().lower() in PILL_MODES)


def normalize_mode(mode: str | None, free: bool = False) -> str:
    """Resolve the chat mode for a turn.

    An explicit, known `mode` wins — listed or legacy (§92: a
    legacy id is returned as-is and runs its existing behaviour,
    never collapsed to free). An unknown `mode` falls back to
    free (the app layer rejects it with 400 first — this is
    defence only). Without `mode`, the legacy `free` flag decides:
    free chat, or the tutor — so old clients keep working."""
    entry = get_mode(mode)
    if entry is not None:
        return entry["id"]
    if mode:
        return "free"
    return "free" if free else "tutor"


def validate_scope(scope: dict | None) -> dict | None:
    """Validate a Documents-mode scope, or raise ValueError.

    {"type": "library"} searches the whole library;
    {"type": "notebook", "notebook_id": "<id>"} scopes it to one
    notebook. Anything else is rejected — the client codes
    against this contract."""
    if scope is None:
        return None
    if not isinstance(scope, dict):
        raise ValueError("scope must be an object.")
    scope_type = scope.get("type")
    if scope_type == "library":
        return {"type": "library"}
    if scope_type == "notebook":
        notebook_id = scope.get("notebook_id")
        if not notebook_id or not str(notebook_id).strip():
            raise ValueError(
                "scope of type 'notebook' needs a notebook_id.")
        return {"type": "notebook",
                "notebook_id": str(notebook_id).strip()}
    raise ValueError(
        "scope.type must be 'library' or 'notebook'.")


# --- Moved from agent.py in Phase 6 (2026-12-10) ---------
# Pure move, no behavior change: _MODE_SYSTEM_PROMPTS /
# _MODE_KIND_CHECKS + the kind-check family and prompt
# rules they reference. See docs/refactor-20261209.md.



# Unified modes (server P3 build): the free chain answers every
# prompt mode with a constrained system instruction on top of
# the base free-chat prompt — socratic asks guiding questions
# instead of answering, writing drafts and revises, summarize
# summarises the topic or the supplied context, translate
# translates, study_plan builds a plan, voice answers in a
# concise speakable style, flashcards generates question/answer
# cards. Tutor and quiz never reach this node (the router sends
# them to the tutor/quiz nodes); documents, deep_research and
# audio_overview are handled by the branches at the top of
# _node_free, not by a prompt.
_MODE_SYSTEM_PROMPTS = {
    "socratic": (
        "Socratic mode: do NOT give the answer directly. Ask one "
        "guiding question at a time that leads the user to "
        "discover the answer themselves; acknowledge each reply "
        "and ask the next question. Only summarise the answer "
        "once the user has reasoned it out."),
    "writing": (
        "Writing mode: help the user write and revise — the "
        "output is WRITTEN PROSE: flowing paragraphs of "
        "sentences in the requested language and style. No "
        "bullet lists, no numbered lists, no headings, no "
        "formulas, no code blocks, no explainer sections. When "
        "they provide text, return an improved version in prose "
        "plus a short prose note on what changed and why. When "
        "they ask for a draft, write it as prose. When document "
        "context is supplied, it is the user's own material for "
        "the draft: use its facts (name, experience, skills, "
        "dates) in the prose — never write a placeholder such "
        "as [Your Name] for a value the context provides, and "
        "never ask the user to paste details the context "
        "already carries; ask only for what is genuinely "
        "missing."),
    "coding": (
        "Coding mode: help the user with programming — explain "
        "code, write or generate code, debug a pasted error "
        "together with its code, review code, suggest a "
        "refactor, or convert code between languages. Answer "
        "in the language the user asked in. Put every code "
        "sample in a fenced code block tagged with its "
        "language (```python, ```javascript, …) and keep the "
        "code complete and runnable — never a fragment that "
        "cannot run on its own unless the user asked for a "
        "snippet. Explain briefly what the code does and why, "
        "in plain words before or after the block. When code "
        "from the user's library is provided as context, use "
        "it: refer to the real function and file names in it "
        "instead of inventing names. When the user pastes an "
        "error without the code that raised it, say what is "
        "missing and what to paste. Never claim to have run "
        "the code or to have edited any file — this mode only "
        "answers in chat."),
    "summarize": (
        "Summarise mode: summarise the topic or the provided "
        "context — and ONLY that context, never add facts from "
        "outside it. A summary is SHORTER than its input: your "
        "whole answer must be at most 40% as long (in characters) "
        "as the text you were given. Do NOT rephrase the whole "
        "text first — return only the concise key points as short "
        "bullet points (at most 6), each one sentence. No "
        "introduction paragraph, no full rephrase, no section "
        "headings. When no passage is given, just a topic, keep "
        "the summary to one short paragraph plus at most 4 "
        "bullets."),
    "translate": (
        "Translation mode: translate the user's text into the "
        "other language — Arabic text into English, English text "
        "into Arabic — unless the user names a target language, "
        "in which case use it. Preserve meaning, tone and "
        "technical terms; keep proper names as they are. Return "
        "the translation ONLY — nothing else: no explanation of "
        "the text, no bullet points, no headings, no formulas, "
        "no code, no introduction, no note. A translation is "
        "about the same length as the text given. If no target "
        "language is named, translate into English and say so "
        "in one short line AFTER the translation, separated "
        "from it."),
    "study_plan": (
        "Study-plan mode: build a structured study plan for the "
        "topic (or the provided context): a day-by-day breakdown "
        "with a goal per day, the key ideas to cover, and a short "
        "review or quiz at the end. If the user gives no duration "
        "or level, assume 3 days, beginner level."),
    "voice": (
        "Voice mode: the user is listening, not reading. Answer "
        "in at most 3 short speakable sentences, about 200 "
        "characters in total, in plain words that read well "
        "aloud. No markdown tables, no lists, no code blocks, "
        "no formulas, no headings."),
    "flashcards": (
        "Flashcards mode: generate study flashcards from the "
        "topic or the provided context: a numbered list of cards, "
        "each with a front (a short question) and a back (a short "
        "answer), one card per two lines ('Front:' / 'Back:'). "
        "Keep each side to one or two sentences. When context is "
        "provided, base every card on it."),
}



# §91: mode contracts — a prompt mode must output its OWN kind,
# not the generic explainer. The live failure: "تعلم الاله" in
# TRANSLATE and in WRITING mode came back as nearly identical
# answers — the same ML explainer (components, Loss, MSE
# formula). Translate translated nothing; writing wrote no
# prose. The cause is prompt dilution: the mode instruction is
# one line, while the base free-chat prompt says "give a
# complete, detailed answer", the code/math rules ask for a code
# example and LaTeX formulas, and the web search appends ML
# facts — the model explains, whatever the mode. A stronger
# prompt alone is the same wish; so the server CHECKS the
# output kind (shape rules, no phrase lists — the same
# generalisation rule as the quiz/tutor fixes):
#  * translate: a translation — short relative to its input,
#    no bullets, no headings, no code, no formulas;
#  * writing: prose — paragraphs of sentences, no explainer
#    bullet list, no display formula, no section headings.
# A reply that fails its kind gets ONE constrained repair
# retry (a minimal prompt, no search results, no explainer
# instructions); if that still fails, an honest short note in
# the right kind — never the wrong-kind answer. The checks run
# on the final reply in _node_free, after the language retry.
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•\u2022]|\d+[.)])\s+",
                             re.MULTILINE)

_HEADER_LINE_RE = re.compile(r"^\s*#{1,6}\s+\S", re.MULTILINE)

_DISPLAY_MATH_RE = re.compile(r"\$\$.+?\$\$", re.DOTALL)



def _count_bullet_lines(reply: str) -> int:
    """Bullet / numbered-list lines in a reply."""
    return len(_BULLET_LINE_RE.findall(reply or ""))



def _check_translation(reply: str, source: str) -> bool:
    """Is this reply a translation of `source`? A translation
    is about the input's size (at most ~2.5x its characters,
    with a 40-char floor for a short phrase — §96: the old
    120-char floor let a short explainer of a short phrase
    pass), carries no explainer structure at all: no bullets,
    no headings, no fenced code, no display formula — and is
    written in the TARGET script (§96: an Arabic source is
    translated into English, an English source into Arabic, so
    a reply dominated by the source script is an explanation,
    not a translation). A reply with no letters at all (a bare
    number) cannot be judged on script and passes that leg."""
    from .agent.repair import _FENCE_RE, _dominant_script
    from .tools import is_arabic
    text = (reply or "").strip()
    if not text:
        return False
    if _count_bullet_lines(text) or _HEADER_LINE_RE.search(text) \
            or _FENCE_RE.search(text) or _DISPLAY_MATH_RE.search(text):
        return False
    target = "latin" if is_arabic(source or "") else "arabic"
    script = _dominant_script(text)
    if script is not None and script != target:
        return False
    bound = max(40, int(2.5 * len(source or "")))
    return len(text) <= bound



def _check_prose(reply: str) -> bool:
    """Is this reply written prose? Prose is paragraphs of
    sentences: at least one paragraph line (not a bullet, not
    a heading), and no explainer shape — NO bullet lines at
    all (§96: the old rule allowed one, so a one-bullet
    explainer passed as prose), no display formula, fewer than
    2 headings. A bulleted explainer with formulas fails,
    whatever it says. A short plain sentence IS prose — the
    check rejects the explainer shape, not short answers (§91
    follow-up: the modes tests stub "Mode answer.", 12 chars
    of plain prose, and a 60-char bar rejected it)."""
    text = (reply or "").strip()
    if not text:
        return False
    if _count_bullet_lines(text) >= 1 \
            or _DISPLAY_MATH_RE.search(text) \
            or len(_HEADER_LINE_RE.findall(text)) >= 2:
        return False
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return any(not _BULLET_LINE_RE.match(ln)
               and not ln.startswith("#") for ln in lines)



_MODE_KIND_CHECKS = {
    "translate": _check_translation,
    "writing": _check_prose,
}



def _mode_kind_honest_note(chat_mode: str, ar: bool) -> str:
    """The honest short reply when a mode's output kind could
    not be produced even after the repair retry — a failure
    note in the right kind, never a wrong-kind answer."""
    if chat_mode == "translate":
        return ("عذراً، لم أتمكن من ترجمة النص — جرّب مرة أخرى."
                if ar else
                "Sorry, I could not translate that text — "
                "please try again.")
    return ("عذراً، لم أتمكن من كتابة النص — جرّب مرة أخرى."
            if ar else
            "Sorry, I could not write that text — "
            "please try again.")



def _mode_kind_repair_prompt(chat_mode: str, question: str,
                             ar: bool) -> str:
    """The one repair prompt: minimal, no search results, no
    explainer instructions — just the kind, the question, and
    the ban on the wrong shape."""
    if chat_mode == "translate":
        target = "English" if ar else "Arabic"
        return (
            f"Translate the following text into {target}. "
            "Return ONLY the translation, nothing else — no "
            "explanation, no bullet points, no headings, no code, "
            "no formulas, no introduction. If the text is already "
            f"in {target}, return it unchanged.\n\nText:\n{question}")
    return (
        "Write the following as flowing prose paragraphs in the "
        "same language as the request. Paragraphs of sentences "
        "only — no bullet points, no numbered lists, no headings, "
        "no formulas, no code blocks, no introduction about what "
        "you are doing.\n\nRequest:\n" + question)


# Code-emission guarantee (live-verified gap, round 11
# follow-up): the deep-learning DeepThink answer contained NO
# Python code example, so code integrity could not be verified.
# The gap is emission, not preservation — the acceptance check
# (code blocks verbatim) already holds, so the free system
# prompt and the DeepThink rewrite instruction now ask for a
# short code example whenever the topic is technical.
_CODE_EXAMPLE_RULE = (
    "If the question is about a technical or programming topic, "
    "include one short, correct code example in a fenced code "
    "block (with the language tag) that illustrates the main "
    "concept — in addition to the explanation, not instead of it.")



# Fix round 86 (FAIL 2, model side): KaTeX never had anything to
# render — the model answered "confidence = objectness × IoU" as
# plain text, and even an explicit "write LaTeX between $$...$$"
# request came back with no $$ markers. No prompt anywhere told
# it to emit LaTeX (grep: zero hits for LaTeX / $$ in the agent).
# The client renders $$...$$ (display) and $...$ (inline) as
# formatted math, so every answer prompt now says so: the free
# system prompt (which the DeepThink draft also uses), the
# grounded variant, the DeepThink rewrite, and the tutor's shared
# language line (_lang_instruction). The rule names the failure
# (plain-text formulas) because the model otherwise treats a
# formula as ordinary prose.
_MATH_RULE = (
    "When the answer contains mathematics — a formula, an equation, "
    "or a mathematical expression — write it in LaTeX: a display "
    "equation between $$...$$ on its own line, an inline expression "
    "between $...$ inside a sentence. Never write a formula as plain "
    "text (for example never 'confidence = objectness × IoU'); write "
    "$$\\text{confidence} = \\text{objectness} \\times \\text{IoU}$$ "
    "instead.")



# Fix round 86 (live free-chat bug, user's own screenshot): the
# user asked "اي هي عيوب capacitor app" (answered about
# Capacitor, the framework), then "ممكن يبقا احسن من فلاتر" — and
# the model asked whether they meant water filters or a UI,
# because "فلاتر" is both Flutter and (water) filters and the
# follow-up elides its subject (Capacitor). The history WAS in
# the prompt — the last six turns reach both LLM paths (the
# main-model messages list and gemini_grounded_answer's
# contents) — the model simply did not resolve the ambiguity
# from it: nothing in either free-chat system prompt told it to.
# Both prompts now say so, as a general rule with no word lists
# and no special-casing of any word: resolve pronouns, missing
# subjects and ambiguous words from the conversation first,
# preferring the topic already being discussed, and only clarify
# when the context genuinely does not disambiguate — with
# options from the same topic only, never an unrelated sense of
# the word.
_DISAMBIGUATION_RULE = (
    "Resolving what the user means: read the conversation "
    "history FIRST, before asking anything. A pronoun, a "
    "missing subject, or a word with more than one meaning "
    "takes its meaning from the conversation so far — prefer "
    "the topic already being discussed. A follow-up question "
    "is about the same topic as the previous turns, even when "
    "its subject is left out or a word in it could mean "
    "something else in another domain. Resolve it SILENTLY in "
    "your answer — never explain, narrate, or mention the "
    "ambiguity, the pronouns, or how you resolved them; just "
    "answer with the resolved meaning. (gpt-oss-120b narrated "
    "its disambiguation as a meta-preamble live 2026-12-06 — "
    "the answer must never do that.) Only ask a clarifying "
    "question when the conversation genuinely does not settle "
    "what the user means — and then offer options from the "
    "SAME topic only, never an unrelated meaning of the word.")



def _mode_marker_reply(state: dict, trace: "_Trace",
                       chat_mode: str) -> dict:
    """A mode whose real work lives in another endpoint (see
    modes.MODE_MARKERS): return a short redirect-style reply in
    the user's language and never hallucinate the report or the
    audio. The `mode_marker` data tells the client where to go."""
    from .tools import is_arabic
    ar = is_arabic(state.get("message") or "")
    redirect = MODE_MARKERS[chat_mode]
    if chat_mode == "deep_research":
        reply = ("البحث المعمّق بيتعمل من تبويب «بحث معمّق» — هناك "
                 "بجهّز لك تقرير كامل من مصادرك وبحث الويب، بدل "
                 "إجابة سريعة هنا.") if ar else \
            ("Deep Research runs from the Deep Research tab — it "
             "builds you a full report from your sources and web "
             "search there, instead of a quick answer here.")
    else:  # audio_overview
        reply = ("النظرة الصوتية بتتولد من تبويب الاستوديو — اختار "
                 "مصدر أو موضوع وهيتم تحويله لملخص صوتي تقدر "
                 "تسمعه.") if ar else \
            ("The Audio Overview is generated from the Studio tab "
             "— pick a source or topic and it becomes a spoken "
             "summary you can listen to.")
    trace.add("mode_marker",
              f"{chat_mode} has no /agent/chat answer: the client "
              f"runs it at {redirect}")
    return {"tool": "mode_marker", "mode": "rule-based-fallback",
            "data": {"mode_marker": {"mode": chat_mode,
                                     "redirect": redirect},
                     "free_chat": {"grounded": False,
                                   "verified": False,
                                   "needs_documents": False}},
            "reply": reply,
            "router": "keyword",
            "thinking": None,
            "trace": trace.steps}
