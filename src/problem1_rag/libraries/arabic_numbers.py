"""Shared Arabic number-word vocabulary (Phase 1).

One home for the number words the libraries detector
(``lists._NUMBER_WORDS``) and the tutor router
(``agent._QUIZ_COUNT_WORDS_AR`` / ``_QUIZ_COUNT_WORDS_EN``)
both maintained by hand. Keys are NORMALISED forms
(ة -> ه, alef variants -> ا), matched against normalised
text.

The quiz-count table is DERIVED from the detector table,
never hand-listed a second time: its 11 classical entries
are the 1..10 forms that agree with the feminine count
nouns ("أسئلة" / "سؤال") — the ة-forms plus واحد / اثنان /
اثنين — looked up in ``ARABIC_NUMBER_WORDS`` by key, so a
value change here reaches both call sites; the 3 Egyptian
colloquial forms (واحده، اتنين، تلاته) have no classical
counterpart and are the only literals in the derived table.
The masculine bare forms (ثلاث، اربع، ...) are deliberately
NOT in the quiz table: they never matched a quiz request
before, and deriving the table instead of copying it keeps
it that way. Phase 7 may replace this vocabulary with a
morphological parser; this phase only dedups — the derived
tables are byte-identical to the old ones (verified by the
Phase 1 equivalence check, see docs/refactor-20261209.md).
"""
from __future__ import annotations

# -- detector table (was lists._NUMBER_WORDS) ---------------------------
# Normalised forms: ة -> ه, alef variants -> ا.
ARABIC_NUMBER_WORDS: dict[str, int] = {
    "واحد": 1, "اثنان": 2, "اثنين": 2,
    "ثلاثه": 3, "ثلاث": 3, "اربعه": 4, "اربع": 4,
    "خمسه": 5, "خمس": 5, "سته": 6, "ست": 6, "سبعه": 7,
    "سبع": 7, "ثمانيه": 8, "ثماني": 8, "تسعه": 9, "تسع": 9,
    "عشره": 10, "عشر": 10,
    # Teens: BOTH genders. The masculine teen is "أربعة عشر"
    # -> "اربعه عشر"; the feminine teen is "أربع عشرة" ->
    # "اربع عشره" (عشرة normalises with ة -> ه). The old
    # table had only the "عشر" endings, so a feminine teen
    # never matched as one number: "أربع عشرة فريضة" fell
    # back to "عشره" = 10, and the p.813 Maliki 14 was
    # certified complete only by accident (declared 10,
    # 10 items inside the 400-char tail). The "X عشر" keys
    # are kept (harmless — longest-first matching tries the
    # "X عشره" form first on feminine text).
    "احد عشر": 11, "احدي عشره": 11,
    "اثنا عشر": 12, "اثني عشر": 12, "اثنتا عشره": 12,
    "ثلاثه عشر": 13, "ثلاث عشر": 13, "ثلاث عشره": 13,
    "اربعه عشر": 14, "اربع عشر": 14, "اربع عشره": 14,
    "خمسه عشر": 15, "خمس عشر": 15, "خمس عشره": 15,
    "سته عشر": 16, "ست عشر": 16, "ست عشره": 16,
    "سبعه عشر": 17, "سبع عشر": 17, "سبع عشره": 17,
    "ثمانيه عشر": 18, "ثماني عشر": 18, "ثماني عشره": 18,
    "تسعه عشر": 19, "تسع عشر": 19, "تسع عشره": 19, "عشرون": 20,
}

# -- quiz-count tables (were agent._QUIZ_COUNT_WORDS_*) -----------------
# Classical 1..10 entries, by key into the detector table above.
_QUIZ_BASE_AR = ("واحد", "اثنان", "اثنين", "ثلاثه", "اربعه",
                 "خمسه", "سته", "سبعه", "ثمانيه", "تسعه", "عشره")
ARABIC_QUIZ_COUNT_WORDS_AR: dict[str, int] = {
    **{word: ARABIC_NUMBER_WORDS[word] for word in _QUIZ_BASE_AR},
    # Egyptian colloquial forms with no classical counterpart.
    "واحده": 1, "اتنين": 2, "تلاته": 3,
}

ENGLISH_QUIZ_COUNT_WORDS: dict[str, int] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
