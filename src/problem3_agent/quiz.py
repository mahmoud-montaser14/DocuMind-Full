"""Problem 3 tools: quiz generation and grading.

Split out of ``tools.py`` (Phase 2 refactor, 2026-12-09). The quiz
bank, ``generate_quiz`` (with the ``_generic_quiz`` fallback) and the
answer grading helpers — moved whole, no behavior change. Topic
helpers live in ``topics``.
"""
from __future__ import annotations

import re
from .topics import _bank_lookup, canonical_topic, is_arabic


# --- Quiz ------------------------------------------------------------

# Each question: question, options (4), correct (0-based index),
# explanation. Banks are small by design — see the limitations in
# evaluation.md.
QUIZ_BANK = {
    "photosynthesis": [
        {
            "question": "Where in a plant cell does photosynthesis mainly take place?",
            "options": ["Mitochondria", "Chloroplast", "Nucleus", "Vacuole"],
            "correct": 1,
            "explanation": "Chloroplasts contain chlorophyll, the pigment that captures sunlight.",
        },
        {
            "question": "Which gas do plants take in for photosynthesis?",
            "options": ["Oxygen", "Nitrogen", "Carbon dioxide", "Hydrogen"],
            "correct": 2,
            "explanation": "Plants take in CO2 and use it in the Calvin cycle to build glucose.",
        },
        {
            "question": "What is the main product of photosynthesis that the plant uses for energy and growth?",
            "options": ["Oxygen", "Glucose", "Water", "Chlorophyll"],
            "correct": 1,
            "explanation": "Glucose is the sugar the plant makes; oxygen is released as a by-product.",
        },
    ],
    "gravity": [
        {
            "question": "What happens to the gravitational force between two objects if the distance between them doubles?",
            "options": ["It doubles", "It halves", "It becomes one quarter", "It stays the same"],
            "correct": 2,
            "explanation": "Force falls with distance squared, so doubling distance gives 1/4 of the force.",
        },
        {
            "question": "What is the difference between mass and weight?",
            "options": ["They are the same thing", "Mass is how much matter there is; weight is the force of gravity on it", "Weight is measured in kilograms, mass in newtons", "Mass changes on the Moon, weight does not"],
            "correct": 1,
            "explanation": "Mass is constant; weight depends on the local gravity.",
        },
        {
            "question": "Near Earth's surface, objects in free fall accelerate at about:",
            "options": ["1.6 m/s^2", "9.8 m/s^2", "3.7 m/s^2", "0 m/s^2"],
            "correct": 1,
            "explanation": "g is about 9.8 m/s^2 near Earth, whatever the object's mass.",
        },
    ],
    "algebra": [
        {
            "question": "Solve for x: 2x + 3 = 11",
            "options": ["x = 3", "x = 4", "x = 5", "x = 7"],
            "correct": 1,
            "explanation": "Subtract 3 from both sides (2x = 8), then divide by 2: x = 4.",
        },
        {
            "question": "What is the value of 3x when x = 4?",
            "options": ["7", "12", "34", "1"],
            "correct": 1,
            "explanation": "3 times 4 is 12.",
        },
        {
            "question": "Which of these is an equation?",
            "options": ["3x + 2", "x = 5", "7 + y", "2a - b"],
            "correct": 1,
            "explanation": "An equation has an equals sign; the others are expressions.",
        },
    ],
    "fractions": [
        {
            "question": "What is 1/2 + 1/4?",
            "options": ["2/6", "3/4", "1/6", "2/4"],
            "correct": 1,
            "explanation": "Convert to 2/4 + 1/4 = 3/4. Never add the denominators.",
        },
        {
            "question": "Which fraction is equivalent to 1/2?",
            "options": ["2/3", "3/4", "2/4", "1/3"],
            "correct": 2,
            "explanation": "2/4 simplifies to 1/2.",
        },
        {
            "question": "What is 2/3 of 12?",
            "options": ["6", "8", "4", "18"],
            "correct": 1,
            "explanation": "12 divided by 3 is 4, times 2 is 8.",
        },
    ],
    "evolution": [
        {
            "question": "What is the main mechanism of evolution?",
            "options": ["Mutation only", "Natural selection", "Migration only", "Fossils"],
            "correct": 1,
            "explanation": "Natural selection: better-adapted individuals leave more offspring.",
        },
        {
            "question": "Who evolves — an individual or a population?",
            "options": ["An individual, during its life", "A population, over generations", "Only fossils evolve", "Neither — species never change"],
            "correct": 1,
            "explanation": "Populations evolve over generations; an individual does not change its genes.",
        },
        {
            "question": "Which of these is evidence for evolution?",
            "options": ["Fossils showing change over time", "That all animals look the same", "That species never go extinct", "That DNA is identical in all species"],
            "correct": 0,
            "explanation": "The fossil record shows species changing over time; DNA similarities also support common ancestry.",
        },
    ],
    "cells": [
        {
            "question": "Which organelle holds the cell's DNA?",
            "options": ["Mitochondrion", "Nucleus", "Ribosome", "Cell membrane"],
            "correct": 1,
            "explanation": "The nucleus holds the DNA and controls the cell.",
        },
        {
            "question": "Which organelle releases energy by respiration?",
            "options": ["Chloroplast", "Vacuole", "Mitochondrion", "Cell wall"],
            "correct": 2,
            "explanation": "Mitochondria release energy from glucose by respiration.",
        },
        {
            "question": "Which of these is found in plant cells but NOT in animal cells?",
            "options": ["Nucleus", "Mitochondrion", "Chloroplast", "Cell membrane"],
            "correct": 2,
            "explanation": "Chloroplasts (for photosynthesis) are in plant cells, not animal cells.",
        },
    ],
    "cell biology": [
        {
            "question": "Which organelle holds the cell's DNA?",
            "options": ["Mitochondrion", "Nucleus", "Ribosome", "Cell membrane"],
            "correct": 1,
            "explanation": "The nucleus holds the DNA and controls the cell.",
        },
        {
            "question": "Which organelle releases energy by respiration?",
            "options": ["Chloroplast", "Vacuole", "Mitochondrion", "Cell wall"],
            "correct": 2,
            "explanation": "Mitochondria release energy from glucose by respiration.",
        },
        {
            "question": "Which of these is found in plant cells but NOT in animal cells?",
            "options": ["Nucleus", "Mitochondrion", "Chloroplast", "Cell membrane"],
            "correct": 2,
            "explanation": "Chloroplasts (for photosynthesis) are in plant cells, not animal cells.",
        },
    ],
    "mitosis": [
        {
            "question": "What is the main purpose of mitosis?",
            "options": ["To make sex cells", "To make two identical body cells",
                        "To make energy", "To make proteins"],
            "correct": 1,
            "explanation": "Mitosis produces two genetically identical daughter cells for growth and repair.",
        },
        {
            "question": "How many daughter cells does mitosis produce?",
            "options": ["One", "Two", "Four", "Eight"],
            "correct": 1,
            "explanation": "Mitosis ends with two identical daughter cells.",
        },
        {
            "question": "Which of these is a stage of mitosis?",
            "options": ["Photosynthesis", "Prophase", "Fermentation", "Translation"],
            "correct": 1,
            "explanation": "Prophase is the first stage of mitosis, when chromosomes become visible.",
        },
    ],
    "water cycle": [
        {
            "question": "What is evaporation in the water cycle?",
            "options": ["Water falling as rain", "Water turning into vapour and rising",
                        "Water soaking into the ground", "Water freezing into ice"],
            "correct": 1,
            "explanation": "Evaporation is liquid water turning into vapour and rising into the air.",
        },
        {
            "question": "What is condensation?",
            "options": ["Water vapour cooling to form clouds", "Water running into rivers",
                        "Water being drunk by plants", "Water turning into snow"],
            "correct": 0,
            "explanation": "Condensation is water vapour cooling and changing back into liquid droplets (clouds).",
        },
        {
            "question": "What is precipitation?",
            "options": ["Water evaporating from lakes", "Water falling from clouds as rain or snow",
                        "Water moving underground", "Water being stored in oceans"],
            "correct": 1,
            "explanation": "Precipitation is water falling from clouds as rain, snow or hail.",
        },
    ],
    "periodic table": [
        {
            "question": "What does the periodic table organise?",
            "options": ["Animals by size", "Elements by atomic number",
                        "Planets by distance", "Rocks by colour"],
            "correct": 1,
            "explanation": "The periodic table orders the elements by atomic number.",
        },
        {
            "question": "What is the chemical symbol for gold?",
            "options": ["Ag", "Gd", "Au", "Go"],
            "correct": 2,
            "explanation": "Gold's symbol is Au, from its Latin name aurum.",
        },
        {
            "question": "Elements in the same group of the periodic table have...",
            "options": ["The same number of protons", "Similar chemical properties",
                        "The same mass", "The same colour"],
            "correct": 1,
            "explanation": "Elements in a group share similar chemical properties because they have the same number of outer electrons.",
        },
    ],
    "chemistry": [
        {
            "question": "What is an atom?",
            "options": ["The smallest unit of an element", "A type of molecule",
                        "A charged particle", "A chemical reaction"],
            "correct": 0,
            "explanation": "An atom is the smallest unit of an element that keeps its chemical properties.",
        },
        {
            "question": "What is the pH of a neutral solution at 25°C?",
            "options": ["0", "7", "14", "1"],
            "correct": 1,
            "explanation": "A neutral solution (like pure water) has pH 7.",
        },
        {
            "question": "Which of these is a chemical change?",
            "options": ["Melting ice", "Cutting paper", "Burning wood", "Dissolving sugar"],
            "correct": 2,
            "explanation": "Burning wood makes new substances (ash, smoke, carbon dioxide); the others only change form.",
        },
    ],
}


def _generic_quiz(topic: str) -> list:
    """Ten generic study questions for a topic with no bank
    (§91: the bank held 3, so a request for 10 fell back to 3
    — the default is 10 now, and the fallback must genuinely
    produce 10).

    Labelled as generic by the question wording — they test study
    method for the topic, not facts about it, so nothing is invented.
    """
    t = topic or "this topic"
    if is_arabic(t):
        return [
            {
                "question": f"ما أفضل خطوة أولى عند البدء في دراسة {t}؟",
                "options": [
                    "حفظ كل شيء مرة واحدة",
                    "تعلم المصطلحات الأساسية والصورة الكبيرة أولاً",
                    "البدء بأصعب الأسئلة",
                    "إعادة قراءة الملاحظات فقط",
                ],
                "correct": 1,
                "explanation": "المصطلحات الأساسية والصورة الكبيرة "
                               "تجعل باقي الموضوع أسهل للفهم.",
            },
            {
                "question": f"أي عادة دراسية تساعد أكثر على تذكر {t}؟",
                "options": [
                    "إعادة قراءة الصفحة نفسها مرات كثيرة",
                    "اختبار نفسك من الذاكرة",
                    "تظليل كل شيء",
                    "المذاكرة ليلة الامتحان فقط",
                ],
                "correct": 1,
                "explanation": "اختبار النفس من الذاكرة أفضل من "
                               "إعادة القراءة للحفظ طويل المدى.",
            },
            {
                "question": f"بعد دراسة {t}، ماذا تفعل أولاً؟",
                "options": [
                    "الانتقال لموضوع آخر دون رجوع",
                    "اختبار نفسك ومراجعة ما أخطأت فيه",
                    "التخلص من ملاحظاتك",
                    "دراسة موضوع مختلف فوراً",
                ],
                "correct": 1,
                "explanation": "اختبار سريع لنفسك يوضح ما ثبت في "
                               "ذهنك وما يحتاج مراجعة أخرى.",
            },
            {
                "question": f"ماذا تفعل عندما تتعثر في فهم {t}؟",
                "options": [
                    "أتوقف عن المذاكرة",
                    "أقسم الموضوع لأجزاء صغيرة وأجرب جزءاً واحداً",
                    "أتخطى كل شيء",
                    "أحفظ الإجابة",
                ],
                "correct": 1,
                "explanation": "تقسيم الموضوع الصعب لأجزاء صغيرة "
                               "يجعل كل جزء أسهل للفهم.",
            },
            {
                "question": f"كيف تتأكد أنك فهمت {t} فعلاً؟",
                "options": [
                    "أشرحه بكلماتي الخاصة",
                    "أعيد قراءته مرة واحدة",
                    "أنسخ الملاحظات",
                    "أظلله",
                ],
                "correct": 0,
                "explanation": "شرح الموضوع بكلماتك الخاصة يكشف "
                               "ما فهمته فعلاً وما حفظته فقط.",
            },
            {
                "question": f"متى أفضل وقت لمراجعة {t} بعد تعلمه أول مرة؟",
                "options": [
                    "بعد أسبوع فقط",
                    "فوراً ثم مرة أخرى بعد يوم",
                    "أبداً",
                    "قبل الامتحان فقط",
                ],
                "correct": 1,
                "explanation": "مراجعة سريعة فوراً ثم بعد يوم "
                               "تثبت المعلومة أفضل من تأجيلها.",
            },
            {
                "question": f"أي ملاحظات تساعد أكثر عند مراجعة {t}؟",
                "options": [
                    "ملخص قصير بكلماتي الخاصة",
                    "نسخة من الفصل كاملاً",
                    "ملاحظات لا أقرأها أبداً",
                    "العنوان فقط",
                ],
                "correct": 0,
                "explanation": "ملخص قصير بكلماتك الخاصة يراجع "
                               "أسرع من الفصل كاملاً.",
            },
            {
                "question": f"ما أفضل طريقة للتدرب على {t} قبل الاختبار؟",
                "options": [
                    "أجيب عن الأسئلة دون النظر إلى الإجابات أولاً",
                    "أقرأ الأسئلة والإجابات معاً",
                    "أقرأ العناوين فقط",
                    "أخمن دون مذاكرة",
                ],
                "correct": 0,
                "explanation": "الإجابة دون النظر أولاً تدرب "
                               "الذاكرة كما يفعل الاختبار الحقيقي.",
            },
            {
                "question": f"لماذا يساعد توزيع مذاكرة {t} على فترات؟",
                "options": [
                    "يعطي الذاكرة وقتاً لتثبيت المعلومة بين الجلسات",
                    "يجعل الموضوع أقصر",
                    "يلغي الحاجة إلى التدريب",
                    "ينفع للمواضيع السهلة فقط",
                ],
                "correct": 0,
                "explanation": "فترات الراحة بين الجلسات تساعد "
                               "الذاكرة على تثبيت المعلومة.",
            },
            {
                "question": f"ماذا تفعل مع الأخطاء التي تقع فيها أثناء التدرب على {t}؟",
                "options": [
                    "أتجاهلها",
                    "أراجعها وأعرف سببها",
                    "أخفيها",
                    "أكرر الخطأ نفسه",
                ],
                "correct": 1,
                "explanation": "مراجعة الخطأ ومعرفة سببه تمنع "
                               "تكراره في الاختبار.",
            },
        ]
    return [
        {
            "question": f"What is the best first step when you start studying {t}?",
            "options": [
                "Memorise everything at once",
                "Learn the key terms and the big picture first",
                "Skip to the hardest questions",
                "Only re-read your notes",
            ],
            "correct": 1,
            "explanation": "Key terms and the big picture give the rest of the topic something to hang on.",
        },
        {
            "question": f"Which study habit helps most for remembering {t}?",
            "options": [
                "Re-reading the same page many times",
                "Testing yourself from memory",
                "Highlighting everything",
                "Studying only the night before",
            ],
            "correct": 1,
            "explanation": "Retrieval practice — testing yourself — beats re-reading for long-term memory.",
        },
        {
            "question": f"After studying {t}, what should you do first?",
            "options": [
                "Move on and never look back",
                "Quiz yourself and review what you got wrong",
                "Throw your notes away",
                "Study a different topic immediately",
            ],
            "correct": 1,
            "explanation": "A quick self-quiz shows what stuck and what needs another look.",
        },
        {
            "question": f"What should you do when you get stuck on {t}?",
            "options": [
                "Give up",
                "Break it into smaller parts and try one part",
                "Skip everything",
                "Memorise the answer",
            ],
            "correct": 1,
            "explanation": "A hard topic broken into smaller parts is a set of easy ones.",
        },
        {
            "question": f"How can you check you really understand {t}?",
            "options": [
                "Explain it in your own words",
                "Re-read it once",
                "Copy the notes",
                "Highlight it",
            ],
            "correct": 0,
            "explanation": "Explaining in your own words exposes what you memorised without understanding.",
        },
        {
            "question": f"When is the best time to review {t} after first learning it?",
            "options": [
                "A week later only",
                "Right away and again after a day",
                "Never",
                "Only before the exam",
            ],
            "correct": 1,
            "explanation": "A quick review right away, then again after a day, beats one late review.",
        },
        {
            "question": f"Which notes help most when revising {t}?",
            "options": [
                "Your own short summary in your own words",
                "A photocopy of the whole chapter",
                "Notes you never read",
                "Only the title",
            ],
            "correct": 0,
            "explanation": "A short summary in your own words revises faster than the whole chapter.",
        },
        {
            "question": f"What is a good way to practise {t} before a test?",
            "options": [
                "Answer questions without looking at the answers first",
                "Read the questions and answers together",
                "Only read the headings",
                "Guess without studying",
            ],
            "correct": 0,
            "explanation": "Answering without peeking trains recall the way the test itself does.",
        },
        {
            "question": f"Why does spacing out your study of {t} help?",
            "options": [
                "It gives memory time to settle between sessions",
                "It makes the topic shorter",
                "It removes the need to practise",
                "It works only for easy topics",
            ],
            "correct": 0,
            "explanation": "Gaps between sessions give memory time to consolidate what you learned.",
        },
        {
            "question": f"What should you do with mistakes you make while practising {t}?",
            "options": [
                "Ignore them",
                "Review them and find out why they happened",
                "Hide them",
                "Repeat the same mistake",
            ],
            "correct": 1,
            "explanation": "Reviewing a mistake and its cause stops it coming back in the test.",
        },
    ]


def generate_quiz(topic: str, count: int = 3) -> dict:
    """Return `count` multiple-choice questions for a topic
    (§88: the student may ask for one question — the bank is
    sliced to the requested count. §91: the bank holds 3 per
    topic and the generic bank held 3, so a request for 10
    silently came back as 3 — a topic bank is now PADDED with
    distinct generic questions up to the requested count, so
    the fallback genuinely produces `count` questions, never
    fewer. The padding questions are study-method questions,
    labelled generic by their wording, so no fact about the
    topic is invented).

    Deterministic: from QUIZ_BANK for a known topic, otherwise the
    generic bank. The LLM (in agent.py) may replace this content when
    a key is present, but this fallback is always available.
    """
    count = max(1, min(10, count))
    topic = canonical_topic(topic) or "general study"
    questions = _bank_lookup(QUIZ_BANK, topic)
    picked = [dict(q) for q in (questions or [])]
    if len(picked) < count:
        seen = {q["question"] for q in picked}
        for q in _generic_quiz(topic):
            if len(picked) >= count:
                break
            if q["question"] not in seen:
                picked.append(dict(q))
                seen.add(q["question"])
    return {"topic": topic, "questions": picked[:count],
            "bank": "topic" if questions is not None else "generic"}


def _quiz_is_arabic(quiz: dict) -> bool:
    """The quiz's language, from its first question — the same
    language-of-message rule the rest of the tutor uses (decision
    85): an Arabic question is graded in Arabic, an English one
    in English. Falls back to the topic when the quiz has no
    questions yet."""
    questions = quiz.get("questions") or []
    if questions:
        return is_arabic(questions[0].get("question") or "")
    return is_arabic(quiz.get("topic") or "")


def _finish_grading(quiz: dict, is_correct: bool, feedback: str) -> dict:
    """Advance the quiz after a graded answer and build the result
    dict. Shared by the letter grader and the LLM free-text grader,
    so both update score/index/summary the same way. Mutates the
    quiz dict. The finished summary follows the quiz's language
    (§94): an Arabic quiz ends with an Arabic summary, not
    "Quiz finished: ..."."""
    questions = quiz.get("questions") or []
    idx = quiz.get("current_index", 0)
    if idx >= len(questions):
        return {
            "finished": True,
            "correct": None,
            "feedback": ("الاختبار ده خلص خلاص."
                         if _quiz_is_arabic(quiz)
                         else "That quiz is already finished."),
            "score": quiz.get("score", 0),
            "total": len(questions),
            "next_question": None,
        }
    if is_correct:
        quiz["score"] = quiz.get("score", 0) + 1
    quiz["current_index"] = idx + 1
    quiz["total_answered"] = quiz.get("total_answered", 0) + 1
    finished = quiz["current_index"] >= len(questions)
    result = {
        "finished": finished,
        "correct": is_correct,
        "feedback": feedback,
        "score": quiz.get("score", 0),
        "total": len(questions),
        "question_index": idx,
        "next_question": None if finished else questions[quiz["current_index"]],
    }
    if finished:
        if _quiz_is_arabic(quiz):
            result["summary"] = (
                f"انتهى الاختبار: {quiz.get('score', 0)}/"
                f"{len(questions)} إجابة صحيحة في "
                f"{quiz.get('topic', 'هذا الموضوع')}.")
        else:
            result["summary"] = (
                f"Quiz finished: {quiz.get('score', 0)}/{len(questions)} "
                f"correct on {quiz.get('topic', 'this topic')}.")
    return result


def evaluate_answer(quiz: dict, answer_text: str) -> dict:
    """Grade the student's answer to the current quiz question.

    Returns correct/incorrect + feedback + the next question, or a
    score summary when the quiz is finished. Mutates the quiz dict
    (advances the index, updates the score). The feedback follows
    the QUESTION's language (§94, decision 85): an Arabic question
    is graded with Arabic feedback, an English one with English —
    the answer's own language does not decide it, so an Arabic
    "الإجابة هي b" to an English question still gets "Correct!".
    """
    questions = quiz.get("questions") or []
    idx = quiz.get("current_index", 0)
    if idx >= len(questions):
        return {
            "finished": True,
            "correct": None,
            "feedback": ("الاختبار ده خلص خلاص."
                         if _quiz_is_arabic(quiz)
                         else "That quiz is already finished."),
            "score": quiz.get("score", 0),
            "total": len(questions),
            "next_question": None,
        }
    question = questions[idx]
    chosen = _parse_answer(answer_text, question)
    correct_idx = question["correct"]
    is_correct = chosen is not None and chosen == correct_idx
    ar = is_arabic(question["question"])
    if chosen is None:
        feedback = (
            f"مش قادر أحدد قصدك أنهي اختيار. الإجابة الصحيحة كانت "
            f"{chr(97 + correct_idx).upper()}) "
            f"{question['options'][correct_idx]}. "
            f"{question['explanation']}"
        ) if ar else (
            f"I could not tell which option you meant. The correct "
            f"answer was {chr(97 + correct_idx).upper()}) "
            f"{question['options'][correct_idx]}. "
            f"{question['explanation']}"
        )
    elif is_correct:
        feedback = (f"صحيح! {question['explanation']}" if ar
                    else f"Correct! {question['explanation']}")
    else:
        picked = question["options"][chosen] if 0 <= chosen < len(question["options"]) else answer_text
        feedback = (
            f"مش بالظبط — اخترت {picked}. الإجابة الصحيحة هي "
            f"{chr(97 + correct_idx).upper()}) "
            f"{question['options'][correct_idx]}. "
            f"{question['explanation']}"
        ) if ar else (
            f"Not quite — you picked {picked}. The correct answer is "
            f"{chr(97 + correct_idx).upper()}) "
            f"{question['options'][correct_idx]}. "
            f"{question['explanation']}"
        )
    return _finish_grading(quiz, is_correct, feedback)


def _parse_answer(answer_text: str, question: dict) -> int | None:
    """Parse an answer into a 0-based option index, or None.

    Accepts a letter (a-d), a number (1-4), "option b", "answer is c",
    or the full option text.
    """
    text = (answer_text or "").strip().lower()
    # Full option text match first.
    for i, opt in enumerate(question["options"]):
        if opt.lower() == text:
            return i
    m = re.search(r"\b([a-d])\b", text)
    if m:
        return ord(m.group(1)) - ord("a")
    m = re.search(r"\b([1-4])\b", text)
    if m:
        return int(m.group(1)) - 1
    return None
