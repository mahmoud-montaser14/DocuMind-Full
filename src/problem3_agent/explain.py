"""Problem 3 tools: topic explanations.

Split out of ``tools.py`` (Phase 2 refactor, 2026-12-09). The
explanation bank and ``explain_topic`` — moved whole, no behavior
change. Topic helpers live in ``topics``.
"""
from __future__ import annotations

from .topics import _bank_lookup, canonical_topic, is_arabic


# --- Explanations ----------------------------------------------------

EXPLAIN_BANK = {
    "photosynthesis": {
        "definition": "Photosynthesis is the process by which green "
                      "plants, algae and some bacteria use sunlight, "
                      "water and carbon dioxide to make glucose and "
                      "release oxygen.",
        "key_points": [
            "It happens in chloroplasts, using the pigment chlorophyll.",
            "Light-dependent reactions capture sunlight energy.",
            "The Calvin cycle uses that energy to build glucose from CO2.",
            "Overall: 6CO2 + 6H2O + light -> C6H12O6 + 6O2.",
        ],
        "example": "A leaf in sunlight takes in CO2 through its "
                   "stomata and water from its roots, and produces "
                   "the glucose the plant uses for growth.",
        "common_mistake": "Saying plants get their food from the "
                          "soil. They get minerals from soil, but "
                          "their food (glucose) is made by "
                          "photosynthesis.",
    },
    "gravity": {
        "definition": "Gravity is the force that attracts any two "
                      "masses towards each other. On Earth it pulls "
                      "objects towards the planet's centre.",
        "key_points": [
            "Newton's law: the force grows with the masses and "
            "shrinks with distance squared.",
            "Mass is how much matter something has; weight is the "
            "force of gravity on that mass.",
            "In free fall, objects accelerate at about 9.8 m/s^2 "
            "near Earth's surface, whatever their mass.",
        ],
        "example": "Drop a feather and a hammer on the Moon (no air) "
                   "and they land at the same time — Apollo 15 "
                   "demonstrated this.",
        "common_mistake": "Confusing mass and weight: your mass is "
                          "the same on the Moon, your weight is about "
                          "one sixth of Earth's.",
    },
    "algebra": {
        "definition": "Algebra is the branch of maths that uses "
                      "letters (variables) to stand for unknown "
                      "numbers, so you can write general rules and "
                      "solve equations.",
        "key_points": [
            "A variable is a letter that stands for a number.",
            "An equation says two expressions are equal.",
            "Whatever you do to one side of an equation, do to the other.",
            "Solving means isolating the variable on one side.",
        ],
        "example": "If 2x + 3 = 11, subtract 3 from both sides "
                   "(2x = 8), then divide by 2: x = 4.",
        "common_mistake": "Forgetting to apply an operation to both "
                          "sides — e.g. subtracting 3 from the left "
                          "only and getting 2x = 11.",
    },
    "fractions": {
        "definition": "A fraction is a part of a whole, written as "
                      "one number over another: the numerator (top) "
                      "counts the parts, the denominator (bottom) "
                      "says how many parts make the whole.",
        "key_points": [
            "The denominator can never be zero.",
            "Equivalent fractions name the same value (1/2 = 2/4).",
            "To add fractions, first make the denominators equal.",
            "Multiplying fractions: multiply straight across.",
        ],
        "example": "1/2 of a pizza plus 1/4 of a pizza is 3/4: "
                   "convert to 2/4 + 1/4 = 3/4.",
        "common_mistake": "Adding the denominators as well as the "
                          "numerators: 1/2 + 1/4 is 3/4, not 2/6.",
    },
    "evolution": {
        "definition": "Evolution is change in the inherited traits "
                      "of a population over generations, driven "
                      "mainly by natural selection.",
        "key_points": [
            "Individuals vary; some variations help survival.",
            "Better-adapted individuals leave more offspring.",
            "Over many generations the population changes.",
            "Evidence comes from fossils, DNA and observed selection.",
        ],
        "example": "Peppered moths: dark moths became common in "
                   "polluted areas because birds could not see them "
                   "on sooty trees.",
        "common_mistake": "Saying individuals evolve. Populations "
                          "evolve over generations; an individual "
                          "does not change its genes during its life.",
    },
    "cells": {
        "definition": "A cell is the smallest unit of life. All "
                      "living things are made of one or more cells.",
        "key_points": [
            "The nucleus holds the DNA and controls the cell.",
            "Mitochondria release energy by respiration.",
            "The cell membrane controls what enters and leaves.",
            "Plant cells also have a cell wall and chloroplasts.",
        ],
        "example": "A muscle cell has many mitochondria because it "
                   "needs a lot of energy to contract.",
        "common_mistake": "Saying plant and animal cells are the "
                          "same — plant cells have a cell wall, "
                          "chloroplasts and a large vacuole.",
    },
    "mitosis": {
        "definition": "Mitosis is the division of one body cell into "
                      "two genetically identical daughter cells, used "
                      "for growth and repair.",
        "key_points": [
            "One cell divides into two identical daughter cells.",
            "The daughter cells have the same number of chromosomes "
            "as the parent cell.",
            "Mitosis is used for growth, repair and replacement — "
            "not for making sex cells (that is meiosis).",
        ],
        "example": "A cut in your skin heals because nearby cells "
                   "divide by mitosis to replace the damaged ones.",
        "common_mistake": "Mixing up mitosis and meiosis: mitosis "
                          "makes identical body cells, while meiosis "
                          "makes four different sex cells with half "
                          "the chromosomes.",
    },
    "water cycle": {
        "definition": "The water cycle is the continuous movement of "
                      "water between the Earth and the atmosphere, "
                      "through evaporation, condensation and "
                      "precipitation.",
        "key_points": [
            "The Sun's heat evaporates water from seas, lakes and land.",
            "Water vapour cools and condenses into clouds.",
            "Water falls back as precipitation and collects again.",
        ],
        "example": "A puddle dries up on a sunny day (evaporation), "
                   "clouds form, and later it rains (precipitation).",
        "common_mistake": "Thinking the water cycle uses water up — "
                          "the same water is recycled again and again.",
    },
    "periodic table": {
        "definition": "The periodic table organises all known chemical "
                      "elements by atomic number, in rows and columns "
                      "that group elements with similar properties.",
        "key_points": [
            "Elements are ordered by atomic number (number of protons).",
            "Columns (groups) share similar chemical properties.",
            "Rows (periods) show the number of electron shells.",
        ],
        "example": "Sodium and potassium are in the same group, so "
                   "both react violently with water.",
        "common_mistake": "Reading across a row as if elements in a "
                          "row are similar — similarity runs down a "
                          "group, not across a period.",
    },
    "chemistry": {
        "definition": "Chemistry is the study of matter: what "
                      "substances are made of, how they behave, and "
                      "how they change into other substances.",
        "key_points": [
            "All matter is made of atoms, which combine into molecules.",
            "A chemical change makes new substances; a physical change "
            "does not.",
            "Acids, bases and salts are three big families of compounds.",
        ],
        "example": "Burning wood is a chemical change: wood and "
                   "oxygen become ash, smoke and carbon dioxide.",
        "common_mistake": "Confusing melting (a physical change) with "
                          "a chemical reaction — melted ice is still "
                          "water.",
    },
    "cell biology": {
        "definition": "A cell is the smallest unit of life. All "
                      "living things are made of one or more cells.",
        "key_points": [
            "The nucleus holds the DNA and controls the cell.",
            "Mitochondria release energy by respiration.",
            "The cell membrane controls what enters and leaves.",
            "Plant cells also have a cell wall and chloroplasts.",
        ],
        "example": "A muscle cell has many mitochondria because it "
                   "needs a lot of energy to contract.",
        "common_mistake": "Saying plant and animal cells are the "
                          "same — plant cells have a cell wall, "
                          "chloroplasts and a large vacuole.",
    },
}


def explain_topic(topic: str) -> dict:
    """Return a short structured explanation for a topic.

    Deterministic template: definition, key points, example, common
    mistake. Unknown topics get the generic template filled with the
    topic name — never an invented fact about the topic.
    """
    topic = canonical_topic(topic) or "this topic"
    bank = _bank_lookup(EXPLAIN_BANK, topic)
    if bank is not None:
        return {"topic": topic, **bank}
    if is_arabic(topic):
        # Arabic generic template: same shape as the English one,
        # in Arabic — an Arabic topic with no bank still gets an
        # Arabic answer, not an English template around an Arabic name.
        return {
            "topic": topic,
            "definition": f"{topic} هو الموضوع الذي سألت عنه. ابدأ "
                          "بتعلم مفرداته الأساسية، ثم أفكاره الرئيسية، "
                          "ثم الأمثلة المحلولة.",
            "key_points": [
                f"تعلم المصطلحات الأساسية المستخدمة في {topic}.",
                f"افهم الأفكار الرئيسية في {topic} وكيف ترتبط ببعضها.",
                f"تدرّب على أمثلة عن {topic} وتحقق من إجاباتك.",
            ],
            "example": f"حل مثالاً محلولاً عن {topic} خطوة بخطوة، "
                       "ثم جرّب مثالاً مشابهاً بنفسك.",
            "common_mistake": f"المرور على {topic} بسرعة دون اختبار "
                              "نفسك — اختبر نفسك بعد كل جزء بدلاً من "
                              "إعادة القراءة فقط.",
        }
    return {
        "topic": topic,
        "definition": f"{topic.title()} is the topic you asked about. "
                      "Start by learning its key vocabulary, then its "
                      "core ideas, then worked examples.",
        "key_points": [
            f"Learn the key terms used in {topic}.",
            f"Understand the core ideas behind {topic} and how they connect.",
            f"Practise with examples of {topic} and check your answers.",
        ],
        "example": f"Work through one worked example of {topic} step "
                   "by step, then try a similar one on your own.",
        "common_mistake": f"Rushing through {topic} without testing "
                          "yourself — quiz yourself after each part "
                          "instead of only re-reading.",
    }
