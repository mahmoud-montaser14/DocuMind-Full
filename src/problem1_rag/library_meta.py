"""Library-meta questions (§96 F7, §97 3a): questions about the
user's own library itself ("what's in my documents?"), answered
from the real inventory — titles + opening chunks, cited —
never from general knowledge and never by asking the user to
send documents the library already holds.

Moved here (§97) from problem1_rag/app.py so the detector and
the answer are shared by every path that can meet a meta
question: /qa/ask, the audio-overview coverage pre-check
(notebooks.py), and the agent's free node (problem3_agent) —
which answers a meta question directly even when the message
arrived with force_search (Documents mode + source بحث used to
run the web-search branch and the model asked the user to send
the documents).

Detection is intent-based, not a phrase list. A question is
about the library itself when three things hold:

1. ANCHOR — it names the collection (library/documents/files,
   in either language, possessive or not).
2. AGGREGATE — it asks about the collection as a whole: a
   summary, a list, its contents, its key points, its titles,
   how many documents it holds.
3. NO TOPIC — after removing the anchor tokens, the
   aggregate tokens and the FUNCTION words (see below),
   nothing is left. A leftover token is a topic of its own
   ("what does my document say about photosynthesis?" keeps
   "photosynthesis" and is NOT meta; "summarize fractions
   from my documents" keeps "fractions" and is NOT meta).

FUNCTION words are a closed grammatical class, not question
phrases: interrogatives (ايه/وش/شو/…), dative pronouns
(لي/لنا/لك), request imperatives (اعطني/اخبرني/show/give/…),
manner adverbs (باختصار/بإيجاز/briefly), quantifiers and
auxiliaries (many/have/all/please) and contraction fragments
("s"/"t"/"re" from "what's"/"don't"). They wrap the request;
they are never its topic. Every set is built through the
shared tokenizer, so stemming and stopwords match on both
sides of the comparison.

§97 fix over the §96 rule: the old rule demanded ZERO
leftover tokens after removing only the anchor and aggregate
sets, so any politeness or manner word broke it — "لخّص لي
باختصار ما الموجود في مستنداتي" failed on "لي" and "باختصار",
and the verb itself never matched because the shadda in
"لخّص" splits the token before stemming ("لخ"/"ص" instead of
"خص"). The detector now strips Arabic diacritics before
tokenizing (diacritic-free text only — retrieval and
embeddings are untouched) and excuses the FUNCTION class,
so the same intent is recognised across verbs, objects and
dialect wordings.
"""
from __future__ import annotations

import re

from .auth import Principal
from .embeddings import tokenize
from .supabase_store import SupabaseError, supabase as _sb

# Arabic diacritics + tatweel (U+064B–U+0652, U+0670, U+0640):
# stripped from the QUESTION ONLY, before tokenizing, so a
# vocalised verb ("لخّص") reaches the stemmer whole ("لخص" ->
# "خص") instead of splitting into fragments ("لخ" / "ص").
# The shared tokenizer keeps its own behaviour — retrieval
# scores do not change.
_DIACRITICS = re.compile(r"[\u064b-\u0652\u0670\u0640]")

_ARABIC_LETTER = re.compile(
    r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff"
    r"\ufb50-\ufdff\ufe70-\ufeff]")


def question_language(question: str) -> str:
    """'ar' when the question contains Arabic letters, else 'en'.

    Script detection, not a word list: any Arabic letter makes
    the question Arabic (a mixed question such as "ما هي roadmap؟"
    is Arabic — its topic tokens are Arabic)."""
    return "ar" if _ARABIC_LETTER.search(question or "") else "en"


def resolve_session_language(question: str,
                             session_messages=None,
                             default: str | None = None) -> str:
    """Stage F10: the reply language ("ar" / "en") for a
    STATELESS endpoint from the whole session context. The
    endpoint keeps no server-side history, so the client
    sends the thread's recent user messages as
    `session_messages`; the language rule is the user's
    (explicit instruction wins, else the session vote, else
    the current question's script) — reusing
    problem3_agent's language.py, never a second detector.
    The import is lazy (this module must not import the
    agent at module level, and the agent imports this
    module's normalize at ITS module level) and fail-open:
    any import failure returns the question's language (or
    `default` when given), never a crash."""
    try:
        from problem3_agent.agent.language import reply_language
        name = reply_language(
            question or "", list(session_messages or []))
        return "ar" if name == "Arabic" else "en"
    except Exception:  # noqa: BLE001 - fail-open to the question
        return default or question_language(question)


def doc_names(user: Principal) -> dict[str, str]:
    """doc_id -> original_name from Supabase (§95 inventory
    naming). Fail-open like list_documents: a Supabase failure
    returns {}, never an error."""
    if _sb.enabled() and user.user_id:
        try:
            return {r["doc_id"]: r.get("original_name") or r["doc_id"]
                    for r in _sb.live_documents(user.user_id,
                                                user.token)}
        except SupabaseError:
            return {}
    return {}


def library_inventory(user: Principal, user_store,
                      doc_ids: set | None = None) -> str:
    """The scoped document inventory as one text block (§95):
    the titles of the documents in scope (the notebook's, when
    scoped, else the whole library), one per line. Names come
    from Supabase (original_name) when signed in, else the
    doc_id itself — which is the filename for uploads. Fail-open
    like list_documents: a Supabase failure returns the plain
    doc_ids, never an error. "" when the scope holds no
    documents. Capped at 50 titles: the inventory is context
    for a meta question, not a dump of the library."""
    docs = user_store.documents()
    if doc_ids is not None:
        docs = [d for d in docs if d["doc_id"] in doc_ids]
    if not docs:
        return ""
    names = doc_names(user)
    shown = docs[:50]
    lines = [f"- {names.get(d['doc_id']) or d['doc_id']}"
             for d in shown]
    if len(docs) > len(shown):
        lines.append(f"- ... and {len(docs) - len(shown)} more "
                     "documents")
    return "\n".join(lines)


# The tokens that name the user's own library, and the tokens
# that ask about its contents in aggregate — both computed
# through the shared tokenizer, so stemming and stopwords match
# on both sides ("مستنداتي" does not stem to "مستند", so the
# possessives ride along explicitly; "لخص" stems to "خص" on
# both sides).
# §98 (F-02): "notebook" / "دفتر" and "source" / "مصدر" name
# the collection too — "summarise this notebook's source in
# 5 points" is a question about the notebook itself, not about
# a topic in it. A question that merely mentions a notebook
# AND a topic ("what does my notebook say about
# photosynthesis?") still keeps its topic token and is NOT
# meta — the anchor alone never makes a question meta.
_LIBRARY_TOKENS = set(tokenize(
    "مستندات مستنداتي مستند مكتبة مكتبتي ملفات ملفاتي ملف "
    "documents document library libraries files file "
    "notebook notebooks دفتر دفاتر مصدر مصادر source sources"))
_META_QUESTION_TOKENS = set(tokenize(
    "key points point main important summary summarize "
    "summarise list overview contents cover titles names count "
    "number bullet bullets "
    "أهم نقاط نقطة ملخص لخص لخصي تلخيص تلخص تلخصي يلخص اختصر "
    "قائمة محتوى موجود فيها عندي عدد"))
# FUNCTION words (closed grammatical class — see the module
# docstring): they wrap the request and are never its topic.
_FUNCTION_TOKENS = set(tokenize(
    # Interrogatives (MSA + dialectal): ايه/ايش/وش/شو/شنو.
    "ايه ايش وش شو شنو "
    # Dative / benefactive pronouns: for me / for us / for you.
    "لي لنا لك لكي لدي "
    # Request imperatives: give/show/tell me, in both languages.
    "اعطني اعطيني اخبرني خبرني قل قولي اعرض اعرضي اظهر اذكر "
    "هات وريني توريني ارني give show tell "
    # Manner adverbs: briefly / in short.
    "اختصار ايجاز مختصر briefly shortly "
    # Politeness + quantifiers + auxiliaries.
    "ممكن لو سمحت please all many much have has got me "
    # Demonstratives: "this notebook" names the collection,
    # it is never the topic ("summarise THIS notebook's
    # source" — §98, F-02).
    "this that these those هذا هذه ذلك تلك "
    # Contraction fragments the tokenizer leaves behind
    # ("what's" -> "s", "don't" -> "t").
    "s t re ve ll d m"))

_META_MAX_DOCS = 5
_META_EXCERPT_CHARS = 300


# Attached pronoun clitics (§97, 3a): Egyptian/MSA verbs carry
# the beneficiary on the verb itself ("تلخصلي" = "تلخص" + "لي",
# "اختصريلي" = "اختصر" + "ي" + "لي"), so the token never
# matches the bare META verb and the question reads as having
# a topic it does not have. Longest first, one strip only.
_CLITIC_SUFFIXES = ("يلي", "لي", "لكي", "لك", "لنا", "ني",
                    "كم", "كن", "هم", "هن", "ها", "ك", "ه", "نا")


def _excused(token: str) -> bool:
    """True when a leftover token is still not a topic: it is a
    known LIBRARY / META / FUNCTION token with one attached
    pronoun clitic. The STEM decides, never the clitic — the
    stem must itself be a known token (raw, or as the
    tokenizer stems it): "مالي" strips to "ما", which is in
    no set, so it stays a leftover, and a topic token
    ("الكسور" -> "سور") never strips to one either.
    §98 (F-02): a bare number is a quantifier, not a topic —
    "in 5 points" asks for five points of the collection, not
    about the number 5."""
    if token.isdigit():
        return True
    known = (_LIBRARY_TOKENS | _META_QUESTION_TOKENS
             | _FUNCTION_TOKENS)
    if token in known:
        return True
    for suffix in _CLITIC_SUFFIXES:
        if token.endswith(suffix) and len(token) > len(suffix):
            stem = token[:-len(suffix)]
            if stem in known or set(tokenize(stem)) & known:
                return True
    return False


def _strip_diacritics(text: str) -> str:
    """The question with Arabic diacritics/tatweel removed, so
    a vocalised word tokenizes whole (see the module docstring).
    No-op for text without them."""
    return _DIACRITICS.sub("", text or "")


def is_library_meta_question(question: str) -> bool:
    """True when the question is about the library itself, not
    about a topic in it (§96 F7, §97 3a): it names the user's
    own library/documents, and nothing is left after removing
    the library tokens, the aggregate-asking tokens and the
    FUNCTION words — the question has no topic of its own
    ("ما أهم النقاط في مستنداتي؟", "summarize my documents",
    "لخّص لي باختصار ما الموجود في مستنداتي"). A topic
    question that merely mentions a document ("what does my
    document say about photosynthesis?", "لخص لي الكسور من
    مستنداتي") keeps its topic tokens and is NOT meta — it
    falls through to retrieval / the free fallback as before."""
    tokens = set(tokenize(_strip_diacritics(question or "")))
    if not tokens or not (tokens & _LIBRARY_TOKENS):
        return False
    leftovers = (tokens - _LIBRARY_TOKENS - _META_QUESTION_TOKENS
                 - _FUNCTION_TOKENS)
    # A leftover that is only a known token + an attached
    # pronoun clitic ("تلخصلي") is not a topic either.
    return all(_excused(token) for token in leftovers)


def supabase_backed_store(user: Principal, doc_ids=None):
    """A VectorStore-shaped read adapter over Supabase itself
    (§98, F-01): documents() + chunks_for_doc() read live
    from the server instead of the in-memory store. Used ONLY
    as the meta-answer fallback when the in-memory store is
    empty because the watermark sync failed (fail-open) — the
    live Group B failure was exactly that: the sync had not
    pulled the library into this instance's memory, so the
    meta answer fell through to None and the model asked the
    user to send documents the library already holds. Raises
    SupabaseError when the server cannot be read (the caller
    logs it and falls through as before — never a 500).
    `doc_ids` scopes the adapter to one notebook when given."""
    if _sb is None or not user.user_id:
        raise SupabaseError("Supabase is not configured.")
    try:
        enabled = _sb.enabled()
    except Exception as exc:
        raise SupabaseError(f"Supabase is not readable: {exc}") from exc
    if not enabled:
        raise SupabaseError("Supabase is not configured.")
    rows = _sb.live_documents(user.user_id, user.token)
    docs = [{"doc_id": r["doc_id"]} for r in rows]
    if doc_ids is not None:
        docs = [d for d in docs if d["doc_id"] in doc_ids]
    wanted = [d["doc_id"] for d in docs]
    chunks = _sb.chunks_for(wanted, user.user_id, user.token) \
        if wanted else []
    by_doc: dict[str, list[dict]] = {}
    for row in chunks:
        by_doc.setdefault(row["doc_id"], []).append({
            "chunk_id": row.get("chunk_id")
                        or f"{row['doc_id']}#c0",
            "text": row.get("text") or ""})

    class _SupabaseStore:
        def documents(self):
            return list(docs)

        def chunks_for_doc(self, doc_id, limit=1):
            return list(by_doc.get(doc_id, []))[:limit]

    return _SupabaseStore()


def library_meta_answer(user: Principal, user_store,
                        question: str, doc_ids: set | None = None):
    """The library-meta answer (§96, F7, live): the question is
    about the library itself ("what are the key points in my
    documents?"), so the answer lists the ACTUAL documents in
    scope — each with its title and its opening chunk — grounded
    and cited, never the generic free fallback and never the
    abstention. Returns (answer, citations, retrieved), or None
    when the scope holds no documents (the caller then falls
    through to the free fallback / abstention as before).
    Deterministic: no LLM call — the inventory and the opening
    chunks ARE the answer. Citations carry score 1.0: the cited
    chunk is the document's opening, quoted directly — a direct
    citation, not a similarity score."""
    docs = user_store.documents()
    if doc_ids is not None:
        docs = [d for d in docs if d["doc_id"] in doc_ids]
    if not docs:
        return None
    names = doc_names(user)
    lang = question_language(question)
    shown = docs[:_META_MAX_DOCS]
    lines = []
    citations = []
    retrieved = []
    for d in shown:
        chunks = user_store.chunks_for_doc(d["doc_id"], limit=1)
        if not chunks:
            continue
        ch = chunks[0]
        title = names.get(d["doc_id"]) or d["doc_id"]
        excerpt = (ch["text"] or "").strip()
        if len(excerpt) > _META_EXCERPT_CHARS:
            excerpt = excerpt[:_META_EXCERPT_CHARS].rstrip() + "…"
        lines.append(f"• {title}: {excerpt}" if excerpt
                     else f"• {title}")
        citations.append({"chunk_id": ch["chunk_id"],
                          "doc_id": d["doc_id"], "score": 1.0})
        retrieved.append({"doc_id": d["doc_id"],
                          "chunk_id": ch["chunk_id"], "score": 1.0,
                          "text": ch["text"]})
    if not lines:
        return None
    if lang == "ar":
        intro = "إليك ما في مستنداتك:"
        more = f"…و {len(docs) - len(shown)} مستندات أخرى."
    else:
        intro = "Here is what is in your documents:"
        more = f"…and {len(docs) - len(shown)} more documents."
    answer = intro + "\n\n" + "\n\n".join(lines)
    if len(docs) > len(shown):
        answer += "\n\n" + more
    return answer, citations, retrieved
