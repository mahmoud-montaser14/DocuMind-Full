"""Problem 3 tools: study-plan generation.

Split out of ``tools.py`` (Phase 2 refactor, 2026-12-09). The
day-by-day plan tables and ``study_plan`` — moved whole, no behavior
change. Topic helpers live in ``topics``.
"""
from __future__ import annotations

from .topics import _bank_lookup, canonical_topic, is_arabic


# Sub-topics per known topic, used to fill the day-by-day plan.
PLAN_SUBTOPICS = {
    "photosynthesis": [
        "What photosynthesis is and why plants need it",
        "Light-dependent reactions and chlorophyll",
        "The Calvin cycle and glucose production",
        "Factors that affect the rate of photosynthesis",
    ],
    "cells": [
        "What a cell is and cell theory",
        "Cell organelles and what each one does",
        "Plant cells vs animal cells",
        "How cells get energy",
    ],
    "cell biology": [
        "What a cell is and cell theory",
        "Cell organelles and what each one does",
        "Plant cells vs animal cells",
        "How cells get energy",
    ],
    "algebra": [
        "Variables, expressions and equations",
        "Solving linear equations",
        "Factoring and quadratics",
        "Word problems and practice",
    ],
    "gravity": [
        "What gravity is and Newton's law",
        "Mass, weight and free fall",
        "Orbits and the Moon",
        "Gravity in everyday life",
    ],
    "evolution": [
        "What evolution is and natural selection",
        "Variation and adaptation",
        "Evidence for evolution: fossils and DNA",
        "Speciation and common misconceptions",
    ],
    "fractions": [
        "What a fraction means: numerator and denominator",
        "Equivalent fractions and simplifying",
        "Adding and subtracting fractions",
        "Multiplying and dividing fractions",
    ],
    "water cycle": [
        "Evaporation and transpiration",
        "Condensation and clouds",
        "Precipitation and collection",
        "The water cycle in nature",
    ],
    "periodic table": [
        "How the periodic table is organised",
        "Groups and periods",
        "Metals, non-metals and metalloids",
        "Trends: reactivity and atomic size",
    ],
    "chemistry": [
        "Atoms, elements and compounds",
        "Chemical bonds",
        "Chemical reactions and equations",
        "Acids, bases and pH",
    ],
    "mitosis": [
        "What mitosis is and why cells divide",
        "The stages of mitosis: prophase to telophase",
        "Mitosis vs meiosis",
        "Where mitosis happens: growth and repair",
    ],
}

GENERIC_SUBTOPICS = [
    "Introduction and key vocabulary",
    "Core concepts and how they fit together",
    "Worked examples and common mistakes",
    "Practice, self-testing and review",
]

# Arabic sub-topics, mirroring PLAN_SUBTOPICS key for key (§95):
# an Arabic request gets Arabic plan CONTENT, not an English
# template wearing Arabic headers — live, an Arabic plan's cells
# read "Introduction to Variables and Expressions". The bank is
# small (11 topics), so it is translated by hand and stays
# deterministic: no LLM call, no per-topic special case — the
# message's language decides, the same rule as everywhere else
# (decision 85), and the topic (either language) picks the row.
PLAN_SUBTOPICS_AR = {
    "photosynthesis": [
        "ما هو التمثيل الضوئي ولماذا تحتاجه النباتات",
        "التفاعلات المعتمدة على الضوء والكلوروفيل",
        "دورة كالفن وإنتاج الجلوكوز",
        "العوامل المؤثرة في معدل التمثيل الضوئي",
    ],
    "cells": [
        "ما هي الخلية ونظرية الخلية",
        "عضيات الخلية ووظيفة كل منها",
        "الخلايا النباتية مقابل الخلايا الحيوانية",
        "كيف تحصل الخلايا على الطاقة",
    ],
    "cell biology": [
        "ما هي الخلية ونظرية الخلية",
        "عضيات الخلية ووظيفة كل منها",
        "الخلايا النباتية مقابل الخلايا الحيوانية",
        "كيف تحصل الخلايا على الطاقة",
    ],
    "algebra": [
        "المتغيرات والتعابير والمعادلات",
        "حل المعادلات الخطية",
        "التحليل والمعادلات التربيعية",
        "المسائل اللفظية والتدريب",
    ],
    "gravity": [
        "ما هي الجاذبية وقانون نيوتن",
        "الكتلة والوزن والسقوط الحر",
        "المدارات والقمر",
        "الجاذبية في الحياة اليومية",
    ],
    "evolution": [
        "ما هو التطور والانتقاء الطبيعي",
        "التنوع والتكيف",
        "أدلة التطور: الحفريات والحمض النووي",
        "تكون الأنواع والمفاهيم الخاطئة الشائعة",
    ],
    "fractions": [
        "ما معنى الكسر: البسط والمقام",
        "الكسور المتكافئة والتبسيط",
        "جمع الكسور وطرحها",
        "ضرب الكسور وقسمتها",
    ],
    "water cycle": [
        "التبخر والنتح",
        "التكثف والسحب",
        "الهطول والتجميع",
        "دورة الماء في الطبيعة",
    ],
    "periodic table": [
        "كيف ينظم الجدول الدوري",
        "المجموعات والدورات",
        "الفلزات واللافلزات وأشباه الفلزات",
        "الاتجاهات: النشاط الكيميائي والحجم الذري",
    ],
    "chemistry": [
        "الذرات والعناصر والمركبات",
        "الروابط الكيميائية",
        "التفاعلات والمعادلات الكيميائية",
        "الأحماض والقواعد والرقم الهيدروجيني",
    ],
    "mitosis": [
        "ما هو الانقسام الخلوي ولماذا تنقسم الخلايا",
        "مراحل الانقسام الخلوي: من الطور التمهيدي إلى الطور النهائي",
        "الانقسام الخلوي مقابل الانقسام الاختزالي",
        "أين يحدث الانقسام الخلوي: النمو والإصلاح",
    ],
}

GENERIC_SUBTOPICS_AR = [
    "مقدمة والمفردات الأساسية",
    "المفاهيم الأساسية وكيف ترتبط ببعضها",
    "أمثلة محلولة وأخطاء شائعة",
    "تدريب واختبار ذاتي ومراجعة",
]

# The Arabic bank is keyed by the English topic names AND the
# Arabic ones, so a topic in either language finds its row:
# canonical_topic returns the name as it appeared in the
# message ("fractions" or "الكسور"), and the language — not the
# topic's spelling — decides which bank is read.
_TOPIC_AR = {
    "photosynthesis": "التمثيل الضوئي",
    "cells": "الخلية",
    "algebra": "الجبر",
    "gravity": "الجاذبية",
    "evolution": "التطور",
    "fractions": "الكسور",
    "water cycle": "دورة الماء",
    "periodic table": "الجدول الدوري",
    "chemistry": "الكيمياء",
    "mitosis": "الانقسام الخلوي",
}
PLAN_SUBTOPICS_AR.update(
    {_TOPIC_AR[k]: v for k, v in PLAN_SUBTOPICS_AR.items()
     if k in _TOPIC_AR})


def study_plan(topic: str, days: int = 3, level: str = "beginner",
               language: str | None = None) -> dict:
    """Return a day-by-day study plan for a topic.

    Deterministic: sub-topics come from PLAN_SUBTOPICS (or the generic
    list for an unknown topic), each day has activities and a review
    slot. No LLM call is made for plans. `language` ("ar" / "en")
    is the message's language — the caller passes it, so an Arabic
    request gets Arabic plan content (sub-topics, activities,
    review, tip) from the Arabic bank, not the English template
    with Arabic headers. When omitted, the topic's own language
    decides.
    """
    topic = canonical_topic(topic) or "general study"
    ar = (language or ("ar" if is_arabic(topic) else "en")) == "ar"
    if ar:
        subs = _bank_lookup(PLAN_SUBTOPICS_AR, topic) \
            or GENERIC_SUBTOPICS_AR
        acts_last = [
            "مراجعة: {sub}",
            "حل مجموعة تدريبات متنوعة على كل ما سبق",
            "اكتب ملخصاً من صفحة واحدة من ذاكرتك",
        ]
        acts_advanced = [
            "اقرأ: {sub}",
            "حل مثالين صعبين بدون الرجوع للملاحظات",
            "اشرح الفكرة بكلماتك الخاصة",
        ]
        acts_default = [
            "اقرأ: {sub}",
            "دوّن ملاحظات قصيرة بكلماتك الخاصة",
            "جرّب 5 أسئلة تدريبية على هذا الجزء",
        ]
        review_later = "خصص 10 دقائق لمراجعة ملاحظات الأمس"
        review_first = "لا مراجعة بعد — هذا هو اليوم الأول"
        tip = ("جلسات قصيرة يومياً أفضل من جلسة حفظ واحدة طويلة. "
               "إذا شعرت أن اليوم سهل جداً، انتقل لليوم التالي مبكراً.")
    else:
        subs = _bank_lookup(PLAN_SUBTOPICS, topic) or GENERIC_SUBTOPICS
        acts_last = [
            "Review: {sub}",
            "Do a mixed practice set on everything so far",
            "Write a one-page summary from memory",
        ]
        acts_advanced = [
            "Read: {sub}",
            "Work through two hard examples without notes",
            "Teach the idea back in your own words",
        ]
        acts_default = [
            "Read: {sub}",
            "Take short notes in your own words",
            "Try 5 practice questions on this part",
        ]
        review_later = "Spend 10 minutes reviewing yesterday's notes"
        review_first = "No review yet — this is day 1"
        tip = ("Short daily sessions beat one long cram session. "
               "If a day feels too easy, move to the next day early.")
    plan_days = []
    for day in range(1, days + 1):
        sub = subs[(day - 1) % len(subs)]
        if day == days:
            templates = acts_last
        elif level == "advanced":
            templates = acts_advanced
        else:
            templates = acts_default
        plan_days.append({
            "day": day,
            "topic": sub,
            "activities": [t.format(sub=sub) for t in templates],
            "review": review_later if day > 1 else review_first,
        })
    return {
        "topic": topic,
        "days": days,
        "level": level,
        "plan": plan_days,
        "tip": tip,
    }
