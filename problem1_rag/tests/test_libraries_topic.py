"""Libraries retrieval fix (2026-12-08) — search-topic
extraction tests (no network).

The extraction strips instruction scaffolding (compare / ask /
explain imperatives and question frames) and searches the
remaining topic phrase. Expected values are in NORMALISED
spelling — the topic is what the providers see, never what
the user is shown. Unlisted topics throughout: the frames are
structural, not a memorised list.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.libraries.topic import extract_search_topic


@pytest.mark.parametrize("question,expected", [
    # 1. The reported case.
    ("قارن بين أقوال العلماء في شروط صحة البيع", "شروط صحه البيع"),
    # 2-10. Other imperative phrasings, unlisted topics.
    ("اشرح أحكام الزكاة", "احكام الزكاه"),
    ("ما حكم بيع الغرر؟", "بيع الغرر"),
    ("ما الفرق بين البيع والإجارة؟", "البيع والاجاره"),
    ("لخص آراء الفقهاء في زكاة الفطر", "زكاه الفطر"),
    ("اذكر شروط صحة الصلاة باختصار", "شروط صحه الصلاه"),
    ("ما قول العلماء في حكم التيمم؟", "حكم التيمم"),
    ("بيّن حكم الربا", "حكم الربا"),
    ("ابحث عن أحكام الصيام", "احكام الصيام"),
    ("علمني عن أحكام الزكاة", "احكام الزكاه"),
    # 11-13. English frames.
    ("Compare the opinions of scholars on the conditions of a "
     "valid sale", "the conditions of a valid sale"),
    ("What is the ruling on riba?", "riba"),
    ("What is zakat?", "zakat"),
    # 14. Bare topics are unchanged (normalised identity).
    ("شروط صحة البيع", "شروط صحه البيع"),
    ("زكاة الفطر", "زكاه الفطر"),
    ("البيع", "البيع"),
    # 15. Degenerate questions fall back to the full question.
    ("قارن بين أقوال العلماء", "قارن بين اقوال العلماء"),
    ("اشرح أكتر", "اشرح اكتر"),
    ("ما الفرق؟", "ما الفرق"),
    # 17. Risk pins: book titles, relative ما, two-topic
    # compares, negation.
    ("شرح البخاري", "شرح البخاري"),
    ("ما حكم بيع ما لا يملك؟", "بيع ما لا يملك"),
    ("قارن بين البيع والشراء", "البيع والشراء"),
    ("ما لا يجوز بيعه", "ما لا يجوز بيعه"),
    # 18. Known limitation, pinned: the madhhab clause is kept
    # (the topic tokens are still present, retrieval works).
    ("قارن بين مذهبي الشافعي والحنفي في زكاة الفطر",
     "مذهبي الشافعي والحنفي في زكاه الفطر"),
    # A bare topic starting with في keeps its preposition.
    ("في ظلال القرآن", "في ظلال القران"),
    # A medial العلماء in a real topic is untouched.
    ("مكانة العلماء في الإسلام", "مكانه العلماء في الاسلام"),
    ("ما هي أركان الصلاة؟", "اركان الصلاه"),
])
def test_extract_search_topic(question, expected):
    assert extract_search_topic(question) == expected


@pytest.mark.parametrize("question", ["", "   "])
def test_extract_search_topic_empty(question):
    assert extract_search_topic(question) == ""


def test_extract_search_topic_never_returns_empty_for_input():
    # The fallback is the full question, never "" — the service
    # raises on an empty query.
    assert extract_search_topic("قارن") == "قارن"
    assert extract_search_topic("اشرح") == "اشرح"
