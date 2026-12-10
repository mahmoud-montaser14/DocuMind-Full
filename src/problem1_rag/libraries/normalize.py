"""Live Multi-Library Arabic RAG — Arabic normalisation for ranking
(phases 4–5, spec §5A).

Two representations, always:

* **Original** — the provider's verbatim passage. Used for display
  and quotation. This module never mutates it; every function here
  returns a NEW string.
* **Normalised** — used ONLY for search and ranking (token overlap,
  exact-phrase matching). Never presented as an exact quotation.

The base rules REUSE ``problem1_rag.embeddings`` (``_normalize_token``
/ ``tokenize``): alef variants -> ا, ة -> ه, ى -> ي, ؤ -> و, ئ -> ي,
diacritics/tatweel stripped, Arabic-Indic digits -> Western. The
additions below exist ONLY because classical texts need them, and
each is documented where it is applied:

1. **NFKC compatibility folding** — classical/OCR text often carries
   Arabic presentation forms (U+FB50–U+FDFF, U+FE70–U+FEFF) and
   ligatures (e.g. ﷲ, ﷺ). ``unicodedata.normalize("NFKC")`` folds
   them to their plain letters before anything else. It does not
   touch Arabic-Indic digits (no compatibility decomposition).
2. **Farsi letters** — ي (U+06CC, Farsi yeh) -> ي and ک (U+06A9,
   Farsi kaf) -> ك. Typed/OCR classical text mixes these in freely.
3. **Qur'anic annotation marks** (U+06D6–U+06DE, U+06DF–U+06E8,
   U+06EA–U+06ED) — verse-end / recitation marks that carry no
   lexical content. Stripped alongside the diacritics.
4. **Ta marbuta is a configurable choice** (``ta_marbuta="ha"``
   default, matching embeddings.py; ``"preserve"`` keeps ة). The
   default is the search behaviour; the option exists because
   collapsing ة/ه can merge distinct classical words, and a caller
   that needs the distinction can ask for it.
5. **Punctuation is unified, not deleted blindly** — Arabic ؟ ، ؛
   map to their ASCII counterparts and «» “” to quotes, so phrase
   boundaries survive normalisation; the rest collapses to single
   spaces.

Deliberate NON-normalisations (meaning must survive):

* A standalone hamza ء is KEPT (embeddings.py keeps it too).
* NO stemming here — stemming (``embeddings.tokenize``) is for token
  overlap; the normalised STRING keeps word forms intact so an
  exact-phrase check (``phrase_in``) still means the phrase, in
  that order, in the passage.
* No broken-plural mapping, no prefix stripping on the string form.
"""
from __future__ import annotations

import re
import unicodedata

from ..embeddings import tokenize as _stemmed_tokenize

# Qur'anic annotation marks (verse markers, recitation signs):
# U+06D6–U+06DE (incl. ۞ U+06DE end-of-ayah), U+06DF–U+06E8,
# U+06EA–U+06ED.
_QURANIC_MARKS = re.compile(r"[\u06d6-\u06de\u06df-\u06e8\u06ea-\u06ed]")
# Diacritics + tatweel + superscript alef (same set as
# embeddings._DIACRITICS).
_DIACRITICS = re.compile(r"[\u064b-\u0652\u0670\u0640]")
_ALEF_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
                           "ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي"})
_ALEF_MAP_PRESERVE_TA = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا",
                                       "ٱ": "ا", "ى": "ي", "ؤ": "و",
                                       "ئ": "ي"})
# Farsi yeh/kaf -> Arabic yeh/kaf (common in typed/OCR text).
_FARSI_MAP = str.maketrans({"ی": "ي", "ک": "ك"})
_ARABIC_INDIC_DIGITS = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_PUNCT_MAP = str.maketrans({"؟": "?", "،": ",", "؛": ";",
                            "«": '"', "»": '"', "“": '"', "”": '"',
                            "…": " ", "ـ": " "})
_WS = re.compile(r"\s+")
# Word tokens (Unicode letters/digits): punctuation never joins
# a token, so a cue word carrying attached punctuation
# («مذهب؟», «كل،») still matches as a word. Used for word-set
# cue detection (asks_all_madhhabs), where `normalize_arabic`
# alone is NOT enough: it unifies ؟ -> ? but keeps it
# attached, so "مذهب?" never matched "مذهب" and the facet
# search never fired for a question ending in ؟.
_WORD_RE = re.compile(r"\w+", re.UNICODE)

# The five-replacement Arabic spelling unification (ة -> ه, ى -> ي,
# أ/إ/آ -> ا) — the exact step the tutor router (agent._norm_ar)
# and the free router (free_router._norm) apply for keyword /
# signal matching. It is a strict SUBSET of normalize_arabic: no
# NFKC folding, no diacritic / digit handling, no lower-casing —
# the routers match on the message's own case-folded form, so
# the full normaliser would change what matches (a diacritic
# stripped here, a digit converted there). Phase 1: one home
# for the step, used by both routers — the duplicated bodies
# are gone, the outputs are byte-identical (see the Phase 1
# equivalence check in docs/refactor-20261209.md).
_ARABIC_SPELLING_MAP = str.maketrans({"ة": "ه", "ى": "ي",
                                       "أ": "ا", "إ": "ا", "آ": "ا"})


def normalize_arabic_spelling(text: str) -> str:
    """Unify Arabic spelling for keyword matching only: ة -> ه,
    ى -> ي, أ/إ/آ -> ا. Nothing else is touched — no case
    folding, no diacritic stripping, no digit conversion —
    so this is NOT normalize_arabic; use that for search /
    ranking, this for router keyword matching."""
    return text.translate(_ARABIC_SPELLING_MAP)


def normalize_one_line(text: str) -> str:
    """One line, lower-cased, single spaces — for comparing a
    reply against its reasoning (decision 82). Shared by
    agent._norm_text and libraries.reasoning._norm_text
    (byte-identical copies, Phase 1)."""
    return re.sub(r"\s+", " ", text).lower().strip()


def normalize_words(text: str) -> list[str]:
    """Punctuation-free word tokens of the normalised form of
    `text` (new list; `text` is untouched). Same spelling
    normalisation as `normalize_arabic` (alef/ة variants,
    diacritics stripped), but every punctuation mark is a
    token boundary, never part of a token. Use this — never
    `normalize_arabic(...).split()` — wherever a cue word is
    matched against a word set."""
    return _WORD_RE.findall(normalize_arabic(text or ""))


def normalize_arabic(text: str, *, ta_marbuta: str = "ha") -> str:
    """Normalised search form of `text` (new string; `text` is
    untouched). Word order and word boundaries are preserved so
    exact-phrase matching still works. `ta_marbuta="ha"` (default)
    maps ة -> ه like embeddings.py; `"preserve"` keeps ة."""
    if not text:
        return ""
    # 1. Compatibility folding: presentation forms / ligatures.
    out = unicodedata.normalize("NFKC", text)
    # 2. Farsi letters, alef/hamza variants, ta marbuta choice.
    out = out.translate(_FARSI_MAP)
    if ta_marbuta == "preserve":
        out = out.translate(_ALEF_MAP_PRESERVE_TA)
    elif ta_marbuta == "ha":
        out = out.translate(_ALEF_MAP)
    else:
        raise ValueError(f"unknown ta_marbuta {ta_marbuta!r}")
    # 3. Diacritics, tatweel, Qur'anic marks.
    out = _DIACRITICS.sub("", out)
    out = _QURANIC_MARKS.sub("", out)
    # 4. Digits + punctuation, lowercased, single-spaced.
    out = out.translate(_ARABIC_INDIC_DIGITS)
    out = out.translate(_PUNCT_MAP)
    out = _WS.sub(" ", out.lower()).strip()
    return out


def normalize_tokens(text: str) -> list[str]:
    """Stemmed search tokens for `text` — REUSES
    ``embeddings.tokenize`` (same normalisation + light stemming +
    stopword removal as the document index), so a library query is
    tokenised exactly the way indexed text is. Use for token
    overlap; use ``normalize_arabic`` for phrase matching."""
    return _stemmed_tokenize(text)


_QUOTED_RE = re.compile(r'[«"“]([^«"”]+)[»"”]')


def extract_quoted_phrases(text: str) -> list[str]:
    """Phrases the user put in quotes («...», "...", “...”) — the
    classical expressions / exact terms spec §5B prioritises.
    Returned in the user's wording (callers normalise them)."""
    return [m.group(1).strip() for m in _QUOTED_RE.finditer(text or "")
            if m.group(1).strip()]


def phrase_in(phrase: str, normalized_text: str, *,
              ta_marbuta: str = "ha") -> bool:
    """True when the normalised `phrase` occurs verbatim (same
    words, same order) in the already-normalised `normalized_text`.
    Both sides go through ``normalize_arabic`` so spelling
    variants match; the check itself is a plain substring test."""
    needle = normalize_arabic(phrase, ta_marbuta=ta_marbuta)
    if not needle:
        return False
    return needle in normalized_text
