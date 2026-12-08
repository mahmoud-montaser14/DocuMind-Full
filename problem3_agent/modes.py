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
