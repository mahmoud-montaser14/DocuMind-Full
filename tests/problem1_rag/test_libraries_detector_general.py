"""Phase 7a — detector on ONE principle: unlisted-case tests.

Every case here is a form the old guard library NEVER saw:
new enumeration shapes, new topics, new books, new
false-positive shapes. The old detector (accrued guards:
_PROSE_OPENERS / _REL_PRONOUNS / _REFINE_PREPS, the 8/15-word
caps, the "هامش" word check, the last-sentence re-check, the
>=3 completeness floor) is expected to FAIL the discriminating
cases (marked below); the new detector — "an enumeration is a
sequence of noun-phrase items introduced by a sentence naming
the topic chain" — must beat it on the whole file.

Discriminating cases (old FAILS, new PASSES):
* two/one-item genuine lists (the >=3 floor mislabels them)
* a genuine item longer than 8 words (the cap drops it)
* a genuine list whose passage mentions "الهامش" (the word
  check blocks it)
* a mid-fragment verb (the old splitter counts prose as an
  item and certifies it complete)

Regression guards (both PASS — the new principle must not
lose what the old guards bought):
* footnote-body / bibliography 1-item phantoms stay out
* differences lists, obligations-vs-pillars, ghusl-vs-wudu
  stay rejected; verb/pronoun-headed fragments stay out;
  a new enumeration opening still ends the list; a footnote
  marker between items still leaves 4 items.

Mocked, no network. Topics are normalised-form strings, as
the detector takes them.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.libraries.lists import detect_enumerations


def _one(text, topic):
    enums = detect_enumerations(text, topic=topic)
    assert len(enums) == 1, (text, enums)
    return enums[0]


# -- discriminating: the >=3 floor mislabels genuine short lists -----

def test_two_item_sale_pillars_are_complete():
    """The pillars of a sale are genuinely two (offer +
    acceptance) — a declared 2-item list IS complete."""
    enum = _one(
        "قال المؤلف: أركان البيع عند الجمهور اثنان: "
        "الإيجاب، والقبول.",
        "اركان البيع")
    assert enum.markers == "L3"
    assert enum.declared_count == 2
    assert enum.items == ["الايجاب", "القبول"]
    assert enum.completeness == "complete"


def test_one_item_greatest_hajj_pillar_is_complete():
    """The greatest pillar of hajj is genuinely one (standing
    at Arafah) — a declared 1-item list IS complete."""
    enum = _one(
        "ركن الحج الأعظم واحد: الوقوف بعرفة.",
        "اركان الحج")
    assert enum.markers == "L3"
    assert enum.declared_count == 1
    assert enum.items == ["الوقوف بعرفه"]
    assert enum.completeness == "complete"


def test_two_item_numbered_list_is_complete():
    """A genuine 2-item numbered run (Maliki wudu's two extra
    pillars) is complete — the floor is gone, the marker
    count is the anchor."""
    enum = _one(
        "أركان الوضوء عند المالكية: ١- الدلك، ٢- الفور.",
        "اركان الوضوء")
    assert enum.markers == "L2"
    assert enum.items == ["الدلك", "الفور"]
    assert enum.completeness == "complete"


# -- discriminating: the 8-word cap drops a genuine item --------------

def test_long_item_over_eight_words_is_an_item():
    """A genuine item with a long qualifier is still one noun
    phrase — the cap is gone, the NP test decides."""
    enum = _one(
        "أركان الصلاة خمسة: النية، والقيام، والركوع، والسجود، "
        "والجلوس بين السجدتين مع الطمأنينة فيهما عند جمهور "
        "الفقهاء من أهل العلم.",
        "اركان الصلاه")
    assert enum.markers == "L3"
    assert enum.declared_count == 5
    assert len(enum.items) == 5
    assert enum.items[-1].startswith("الجلوس بين السجدتين")
    assert enum.completeness == "complete"


# -- discriminating: the "هامش" word check blocks a genuine list -----

def test_hamish_word_in_prose_does_not_block_a_genuine_list():
    """A passage that MENTIONS the margin in prose still holds
    a genuine list — the word check is gone; the footnote
    layout layer (blanking citation spans) is what keeps
    footnote bodies out."""
    enum = _one(
        "قال المؤلف في الهامش: أركان الصلاة ثلاثة: النية، "
        "والقيام، والركوع.",
        "اركان الصلاه")
    assert enum.markers == "L3"
    assert enum.declared_count == 3
    assert len(enum.items) == 3
    assert enum.completeness == "complete"


# -- discriminating: a mid-fragment verb is prose, not an item --------

def test_mid_fragment_verb_is_not_an_item():
    """The middle "item" is a sentence ("والقيام قال الفقهاء
    إنه ركن") — the old splitter counted it and certified the
    list complete against the declared 3; the NP test rejects
    it, so the list reads partial (2 of 3)."""
    enum = _one(
        "أركان الصلاة ثلاثة: النية، والقيام قال الفقهاء إنه "
        "ركن، والركوع.",
        "اركان الصلاه")
    assert enum.markers == "L3"
    assert enum.declared_count == 3
    assert len(enum.items) == 2
    assert enum.completeness == "partial"


# -- regression guards: the new principle must not lose ground --------

def test_sale_conditions_with_kawn_items():
    """Fiqh conditions genuinely open with "كون" (a masdar,
    middle-weak like a hollow verb) — the verb test must not
    flag it, or the sale-conditions list loses three items."""
    enum = _one(
        "شروط صحة البيع سبعة: التراضي، والملكية، والقدرة على "
        "التسليم، ومعرفة الثمن، وكون المبيع مباحًا، وكونه "
        "معلومًا، وكونه مقدورًا على تسليمه.",
        "شروط صحه البيع")
    assert enum.markers == "L3"
    assert enum.declared_count == 7
    assert len(enum.items) == 7
    assert enum.completeness == "complete"


def test_fasting_nullifiers_ordinal_new_topic():
    """A new topic (fasting nullifiers) and a new enumeration
    noun (مبطلات, outside the old count-noun set) — the
    ordinal run still reads complete, via the topic's own
    specific token."""
    enum = _one(
        "مبطلات الصوم أربعة: الأول: الأكل، والثاني: الشرب، "
        "والثالث: الجماع، والرابع: القيء عمدًا.",
        "مبطلات الصوم")
    assert enum.markers == "L1"
    assert len(enum.items) == 4
    assert enum.completeness == "complete"


def test_footnote_body_one_item_is_not_complete():
    """The p.32 phantom shape (a footnote body read as a
    1-item list): parenthesised numbers are not markers and
    no count noun declares anything — no complete enum."""
    enums = detect_enumerations(
        "قال المؤلف: المسألة الأولى في الطهارة: (١) ينظر "
        "التعليق على المسألة (٤٥) في كتاب الطهارة.",
        topic="اركان الصلاه")
    assert all(e.completeness != "complete" for e in enums)


def test_bibliography_footnotes_are_not_a_list():
    """The p.402 bibliography shape: footnote numbers whose
    "items" are book citations — bare-digit heads are not
    noun phrases, so no list is detected at all."""
    enums = detect_enumerations(
        "الهامش: (١) الفقه الإسلامي وأدلته للزحيلي، (٢) المغني "
        "لابن قدامة، (٣) بدائع الصنائع للكاساني.",
        topic="اركان الصلاه")
    assert enums == []


def test_ghayr_with_suffixed_enum_noun_is_a_differences_list():
    # "في غير أركانها" — a list of non-pillar rulings, not a
    # pillars list: the construction check (غير + the enum
    # noun within a few words) rejects it. The suffixed form
    # matters: "أركانها" is not itself in the enum forms, so
    # the check reaches the stem comparison — which once
    # crashed on `list & frozenset` (normalize_tokens returns
    # a list) and killed a live E2E run.
    text = "في غير أركانها: النية، والطهارة، واستقبال القبلة."
    assert detect_enumerations(text, topic="اركان الصلاه") == []


def test_differences_list_is_rejected():
    """A list of DIFFERENCES (p.92 shape) is not a list of
    the topic — the comparison construction in the
    introducing sentence rejects it."""
    enums = detect_enumerations(
        "ويمكن تلخيص معظم الفروق بينهما في الأقوال والأفعال "
        "فيما يلي: ١- النية، ٢- القيام، ٣- الركوع.",
        topic="اركان الصلاه")
    assert enums == []


def test_new_enumeration_opening_ends_the_list():
    """A post-terminator subpart stating a count before its
    colon is a NEW enumeration, not a continuation — the
    prayer list ends at 3 items, and the wudu list that
    follows is gated out for the prayer topic. (The prayer
    list is an L3 — its own declaration precedes the colon —
    and the count-colon rule is what keeps the wudu opening
    out of its tail.)"""
    enums = detect_enumerations(
        "أركان الصلاة ثلاثة: النية، والقيام، والركوع. وأركان "
        "الوضوء أربعة: غسل الوجه، وغسل اليدين، ومسح الرأس، "
        "وغسل الرجلين.",
        topic="اركان الصلاه")
    assert len(enums) == 1
    assert enums[0].markers == "L3"
    assert enums[0].declared_count == 3
    assert enums[0].items == ["النيه", "القيام", "الركوع"]
    assert enums[0].completeness == "complete"


def test_verb_headed_fragments_are_not_items():
    """Fragments opening with a verb (قال / قيل / زاد) are
    sentences, never items — no list is detected."""
    enums = detect_enumerations(
        "قال المؤلف: المسألة: قال الفقهاء كذا، وقيل كذا، وزاد "
        "ابن رشد كذا.",
        topic="اركان الصلاه")
    assert enums == []


def test_pronoun_headed_fragment_is_not_an_item():
    """A fragment opening with a detached pronoun ("وهو ركن
    من أركان الصلاة") is the next sentence's subject, not a
    third item — the list reads partial (2 of 3)."""
    enum = _one(
        "أركان الصلاة ثلاثة: النية، والقيام، وهو ركن من أركان "
        "الصلاة.",
        "اركان الصلاه")
    assert enum.markers == "L3"
    assert len(enum.items) == 2
    assert enum.completeness == "partial"


def test_footnote_between_items_survives():
    """A footnote marker with a volume/page body between two
    items does not swallow the list — the marker ends the
    item's text, the list still reads 4 items, complete."""
    enum = _one(
        "أركان الصلاة أربعة: ١- النية، ٢- القيام (^١) تحفة "
        "الفقهاء ١/ ٩٦، ٣- الركوع، ٤- السجود.",
        "اركان الصلاه")
    assert enum.markers == "L2"
    assert len(enum.items) == 4
    assert enum.items[1] == "القيام"
    assert enum.completeness == "complete"


def test_ghusl_list_rejected_for_wudu_topic():
    """A genuine ghusl list is not a wudu list — the
    count-noun run governs a different concrete subject."""
    enums = detect_enumerations(
        "قال المؤلف: أركان الغسل سبعة: غسل اليدين، والمضمضة، "
        "والاستنشاق، وغسل الوجه، وغسل اليدين إلى المرفقين، "
        "ومسح الرأس، وغسل الرجلين.",
        topic="اركان الوضوء")
    assert enums == []


def test_prayer_obligations_rejected_for_pillars_topic():
    """A genuine obligations list is not a pillars list — the
    introducing sentence names a different enumeration noun."""
    enums = detect_enumerations(
        "وأعمال العمرة كلها أركان عندهم. وواجبات الصلاة ثمانية: "
        "التكبير، والتسميع، والتحميد، وقول سبحان ربي العظيم، "
        "وقول سبحان ربي الأعلى، والتشهد الأول، والجلوس له، "
        "والصلاة على النبي.",
        topic="اركان الصلاه")
    assert enums == []
