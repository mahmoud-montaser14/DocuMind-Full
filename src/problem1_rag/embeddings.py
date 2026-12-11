"""Embeddings + in-memory vector store.

Baseline implementation: deterministic hashed bag-of-words embeddings
(512-dim, L2-normalised) with cosine similarity. No model download, no
API key, fully reproducible — good enough for the demo and the golden set.

Swap in a real embedding model by setting EMBEDDING_PROVIDER:
  - "hash" (default): this baseline
  - "openai": OpenAI-compatible embeddings endpoint (needs LLM_API_KEY)

Embeddings are cached by content hash, so re-uploads cost nothing.
"""
from __future__ import annotations

import hashlib
import os
import re

import numpy as np

DIM = 512
# English [a-z0-9] plus Arabic letters and digits from the Arabic
# block U+0600–U+06FF: main letters U+0621–U+064A, additional
# letters U+0671–U+06D3, Arabic-Indic digits U+0660–U+0669 and
# extended Arabic-Indic digits U+06F0–U+06F9. Arabic punctuation
# that lives in the same block (؟ U+061F, ، U+060C, ؛ U+061B),
# diacritics and tatweel are deliberately NOT in the class, or they
# would glue themselves to the neighbouring word ("الموظفون؟" would
# become one token). Before this change the regex was [a-z0-9] only,
# so Arabic words were dropped, an Arabic question scored ~0 and
# always abstained.
_TOKEN = re.compile(r"[a-z0-9\u0621-\u064a\u0660-\u0669\u0671-\u06d3\u06f0-\u06f9]+")
# Stopwords carry no topic signal; keeping them inflates similarity for
# unrelated queries and breaks abstention.
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "what", "how", "when", "where", "which", "who", "whom", "why",
    "and", "or", "but", "if", "then", "than", "so", "such",
    "in", "on", "at", "to", "of", "for", "with", "by", "from", "as",
    "it", "its", "this", "that", "these", "those", "there", "here",
    "i", "you", "he", "she", "we", "they", "my", "your", "his", "her",
    "our", "their", "do", "does", "did", "can", "could", "will", "would",
    "should", "may", "might", "must", "not", "no", "yes", "about",
}
# Common Arabic stopwords, in the same normalised form _tokens()
# produces (alef variants -> ا, ة -> ه, ى -> ي, diacritics stripped),
# so they are removed the way the English stopwords are.
ARABIC_STOPWORDS = {
    "ما", "ماذا", "من", "في", "الي", "علي", "عن", "ان", "هل", "كيف",
    "متي", "اين", "لماذا", "هو", "هي", "هم", "نحن", "انا", "انت",
    "كان", "كانت", "يكون", "تكون", "هذا", "هذه", "ذلك", "تلك",
    "التي", "الذي", "الذين", "مع", "بعد", "قبل", "عند", "بين",
    "دون", "لكن", "ثم", "او", "و", "كم", "كما", "قد", "لقد",
    "اذا", "كل", "بعض", "اي", "غير", "سوي", "نحو", "حول",
    "خلال", "منذ", "حتي", "ايضا", "انما",
}
_ALL_STOPWORDS = STOPWORDS | ARABIC_STOPWORDS

# Arabic orthographic normalisation, applied to every token (query
# and document alike) so spelling variants match: alef variants
# (أ إ آ ٱ) -> ا, ة -> ه, ى -> ي, ؤ -> و, ئ -> ي, tatweel (ـ) and
# diacritics (U+064B–U+0652, U+0670) removed, Arabic-Indic digits
# (٠–٩, ۰–۹) -> Western digits (0–9) so "٢٥" matches "25".
_DIACRITICS = re.compile(r"[\u064b-\u0652\u0670\u0640]")
_ALEF_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
                           "ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي"})
_ARABIC_INDIC_DIGITS = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def _normalize_token(token: str) -> str:
    token = token.translate(_ALEF_MAP)
    token = _DIACRITICS.sub("", token)
    token = token.translate(_ARABIC_INDIC_DIGITS)
    return token


# Arabic morphological normalisation ("light stemming"), applied to
# every token — query and document alike, because tokenize() is
# shared — so different word forms of the same word match:
#  - definite article ال stripped, with an attached one-letter
#    prefix in front of it (والاجازه / بالحد / للموظفين -> اجازه /
#    حد / موظفين); the double-lam لل (preposition ل + elided
#    article, للإجازة / للباقي) is stripped as a unit; a lone
#    attached prefix ب/ل/ك is also stripped (بحد -> حد). Prefix
#    stripping repeats to a fixed point so stacked prefixes
#    collapse to one stem;
#  - ة -> ه and ى -> ي unification already happens in
#    _normalize_token, so اجازه and الإجازة are the same token;
#  - plural/dual suffixes stripped: ون/ين/ان (موظفون / موظفين /
#    يومان -> موظف / يوم) and ات with the ة restored (اجازات ->
#    اجازه, شهادات -> شهاده), plus the tanwin alif (يوما -> يوم);
#  - a trailing ه is dropped (اجازه -> اجاز, متبقيه -> متبقي) so the
#    ات-plural and the singular meet on the same stem, and a
#    trailing ها (ترحيلها -> ترحيل);
#  - a few broken plurals no suffix rule can reach are mapped
#    directly (ايام -> يوم, سنوات / سنين -> سنه, شهور / اشهر ->
#    شهر).
# Only tokens containing an Arabic letter are stemmed: English
# tokens and digits pass through untouched, so English retrieval
# scores are byte-identical. Stopwords are removed BEFORE stemming
# (see _tokens), so التي / الذي never become the junk stems تي / ذي.
# Honest limits: broken plurals outside the small map (e.g. كتب ->
# كتاب) still do not match, possessive suffixes other than ها/ه
# (اجازتي, ترحيلك) are not stripped, and over-stemming can merge
# distinct words that share a stem (e.g. بيت -> يت if ب is read as
# a prefix) — in this corpus that never changes the top chunk, and
# the English regression test pins the English scores.
_IRREGULAR_PLURALS = {
    "ايام": "يوم",
    "سنوات": "سنه",
    "سنين": "سنه",
    "شهور": "شهر",
    "اشهر": "شهر",
}

_ATTACHED_PREFIXES = "وفبكل"


def _stem_arabic(token: str) -> str:
    """Light-stem one normalised Arabic token. No-op for tokens
    without an Arabic letter (English words, digits)."""
    if not any("\u0621" <= ch <= "\u06d3" for ch in token):
        return token
    # Leading و in front of a question/stop word (وماذا -> ماذا):
    # the remainder is a stopword, so _tokens() drops it.
    if token.startswith("و") and token[1:] in _ALL_STOPWORDS:
        return token[1:]
    if token in _IRREGULAR_PLURALS:
        token = _IRREGULAR_PLURALS[token]
    # Prefix stripping, repeated to a fixed point (max 3 rounds) so
    # stacked prefixes collapse to ONE stem whatever form the word
    # arrived in: للاجازه -> اجازه, والاجازه -> اجازه, باقي /
    # الباقي / للباقي -> اقي, بباقي -> اقي. A single pass would leave
    # للباقي on a different stem from الباقي.
    for _ in range(3):
        before = token
        if token.startswith("لل") and len(token) > 4:
            token = token[2:]
        elif (len(token) > 4 and token[0] in _ATTACHED_PREFIXES
                and token[1:3] == "ال"):
            token = token[1:]
        if token.startswith("ال") and len(token) >= 4:
            token = token[2:]
        elif (len(token) >= 3 and token[0] in "بلك"
                and not token.startswith("ال")):
            token = token[1:]
        if token == before:
            break
    if token in _IRREGULAR_PLURALS:
        token = _IRREGULAR_PLURALS[token]
    # Plural / dual suffixes.
    if token.endswith("ات") and len(token) - 2 >= 3:
        token = token[:-2] + "ه"  # اجازات -> اجازه
    elif token.endswith(("ون", "ين", "ان")) and len(token) - 2 >= 3:
        token = token[:-2]  # موظفون / موظفين / يومان -> موظف / يوم
    elif token.endswith("ا") and len(token) - 1 >= 3:
        token = token[:-1]  # يوما -> يوم (tanwin alif)
    if token in _IRREGULAR_PLURALS:
        token = _IRREGULAR_PLURALS[token]
    # Possessive ها, then a trailing ه: ترحيلها -> ترحيل, اجازه ->
    # اجاز (so the ات-plural above and the singular meet), متبقيه ->
    # متبقي, سنه -> سن.
    if token.endswith("ها") and len(token) - 2 >= 3:
        token = token[:-2]
    elif token.endswith("ه") and len(token) - 1 >= 3:
        token = token[:-1]
    return token


# Stopwords in stemmed form (e.g. التي -> تي): checked after
# stemming so an attached-prefix stopword never leaks as a topic
# token.
_STEMMED_STOPWORDS = {_stem_arabic(w) for w in _ALL_STOPWORDS}


def _tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in _TOKEN.findall(text.lower()):
        token = _normalize_token(raw)
        if not token or token in _ALL_STOPWORDS:
            continue
        token = _stem_arabic(token)
        # A stemmed stopword (e.g. والتي -> تي) is still a stopword.
        if not token or token in _ALL_STOPWORDS or token in _STEMMED_STOPWORDS:
            continue
        tokens.append(token)
    return tokens


def tokenize(text: str) -> list[str]:
    """Public tokeniser shared by retrieval and the app: same regex,
    normalisation and stopword removal as the embeddings, so a query
    is tokenised exactly the way indexed chunks were."""
    return _tokens(text)


def _hash_embed(text: str, dim: int = DIM) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float64)
    for token in _tokens(text):
        idx = int(hashlib.md5(token.encode()).hexdigest(), 16) % dim
        vec[idx] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


_cache: dict[str, np.ndarray] = {}


def embed(text: str) -> np.ndarray:
    """Embed one text, cached by content hash."""
    key = hashlib.md5(text.encode()).hexdigest()
    if key not in _cache:
        provider = os.environ.get("EMBEDDING_PROVIDER", "hash").lower()
        if provider == "openai":
            _cache[key] = _openai_embed(text)
        else:
            _cache[key] = _hash_embed(text)
    return _cache[key]


def _openai_embed(text: str) -> np.ndarray:  # pragma: no cover - needs a key
    import httpx

    from .llm_config import resolve_llm_config

    config = resolve_llm_config()
    if config is None:  # pragma: no cover - guarded by embed() callers
        raise RuntimeError("No LLM API key is set (LLM_API_KEY or OPENAI_API_KEY).")
    api_key = config.api_key
    base_url = config.base_url
    model = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")
    resp = httpx.post(
        f"{base_url}/embeddings",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": model, "input": text},
        timeout=30,
    )
    resp.raise_for_status()
    vec = np.array(resp.json()["data"][0]["embedding"], dtype=np.float64)
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom else 0.0


class VectorStore:
    """Tiny in-memory store: chunk id -> (chunk, embedding)."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[str, str, np.ndarray]] = {}

    def add(self, chunk_id: str, doc_id: str, text: str) -> None:
        self._items[chunk_id] = (doc_id, text, embed(text))

    def clear(self) -> None:
        """Empty the store (used by load_saved_uploads so a reload
        never double-indexes the same files)."""
        self._items.clear()

    def remove_document(self, doc_id: str) -> int:
        """Remove every chunk of one document (decision 62: the
        DELETE /qa/documents/{doc_id} endpoint); returns how many
        chunks were removed (0 when the document is not indexed)."""
        doomed = [cid for cid, (d, _t, _v) in self._items.items()
                  if d == doc_id]
        for cid in doomed:
            del self._items[cid]
        return len(doomed)

    def documents(self) -> list[dict]:
        """One row per indexed document: its doc_id and chunk count."""
        counts: dict[str, int] = {}
        for doc_id, _text, _vec in self._items.values():
            counts[doc_id] = counts.get(doc_id, 0) + 1
        return [{"doc_id": doc_id, "chunks": n}
                for doc_id, n in sorted(counts.items())]

    def chunks_for_doc(self, doc_id: str, limit: int = 1) -> list[dict]:
        """The first `limit` chunks of one document, in insertion
        order (the first chunk is the document's opening text).
        Used for library-meta answers, which quote each
        document's opening instead of retrieving by topic."""
        out = []
        for cid, (d, text, _vec) in self._items.items():
            if d == doc_id:
                out.append({"chunk_id": cid, "doc_id": d,
                            "text": text})
                if len(out) >= limit:
                    break
        return out

    def search(self, query: str, top_k: int = 5,
               doc_ids: set | None = None) -> list[dict]:
        """Top-k chunks by dense cosine score.

        Decision 66-fix-2a: when `doc_ids` is given, only chunks
        in the set are scored — the filter runs BEFORE the top-k
        cut, so a scoped ask never loses its own documents to
        higher-scoring chunks outside the scope. Before this,
        retrieval.py took the global top-10 dense hits and
        filtered afterwards, so a notebook question abstained
        whenever its chunks ranked below the library's global
        top-10 — exactly what killed the translated retry live
        (a 2-token translated question cannot outrank a
        same-topic library document)."""
        q = embed(query)
        scored = [
            {"chunk_id": cid, "doc_id": doc_id, "text": text,
             "score": cosine(q, vec)}
            for cid, (doc_id, text, vec) in self._items.items()
            if doc_ids is None or doc_id in doc_ids
        ]
        scored.sort(key=lambda r: r["score"], reverse=True)
        return scored[:top_k]

    def __len__(self) -> int:
        return len(self._items)
