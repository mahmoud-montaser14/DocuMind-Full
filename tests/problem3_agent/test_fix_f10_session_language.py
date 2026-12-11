"""Stage F10 — session language, shared by every mode.

session_language votes by SCRIPT (F10 fix of the F9 vote):
a message votes Arabic when it carries any Arabic letter,
else English when it carries at least two Latin words (a
sentence in a Latin-script language — English, in this
two-language system). A bare Latin word ("fractions",
"LLMs") votes nothing: a single word is usually a topic or
a name, language-neutral in either session. The old
stopword detector returned "unknown" for short English
imperatives ("Explain photosynthesis", "make flashcards"),
so a whole English session voted nothing and the session
rule silently did nothing. reply_language still takes the
explicit instruction first, then the session vote, then
the current message's script.

Unlisted cases throughout: none of these messages appear
in the production code or the F9 tests.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem3_agent.agent.language import (
    explicit_language_request, reply_language, session_language)


def test_session_language_short_english_imperatives_vote():
    # The F10 bug: these have no English stopwords, so the
    # old detector called them "unknown" and the session
    # voted nothing.
    assert session_language([
        "Explain photosynthesis",
        "make flashcards",
    ]) == "English"
    assert session_language(["Quiz me on mitosis"]) == "English"
    assert session_language(["Write a summary of the chapter"]) \
        == "English"


def test_session_language_bare_latin_word_abstains():
    # A single word is a topic or a name, not a sentence.
    assert session_language(["fractions"]) is None
    assert session_language(["LLMs"]) is None
    assert session_language(["123", "photosynthesis"]) is None
    assert session_language(["2+2"]) is None


def test_session_language_majority_and_recency_with_sentences():
    ar = "علّمني الكسور"
    en = "Explain fractions to me"
    assert session_language([ar, ar, en]) == "Arabic"
    assert session_language([en, en, ar]) == "English"
    # Tie: the most recent determinable message wins.
    assert session_language([ar, en]) == "English"
    assert session_language([en, ar]) == "Arabic"
    # A bare word does not break a tie — it does not vote.
    assert session_language([ar, en, "fractions"]) == "English"


def test_session_language_mixed_script_and_other_scripts():
    # Any Arabic letter makes the message Arabic, even with
    # English words beside it.
    assert session_language(["اشرح photosynthesis بالتفصيل"]) \
        == "Arabic"
    # Other scripts abstain (the system answers in
    # Arabic/English only).
    assert session_language(["Привет, как дела"]) is None
    assert session_language(["こんにちは世界"]) is None


def test_session_language_assistant_never_votes():
    assert session_language([
        {"role": "assistant", "content": "Here is the answer."},
        {"role": "user", "content": "علّمني الكسور"},
    ]) == "Arabic"
    assert session_language([
        {"role": "assistant", "content": "Explain it in English."},
    ]) is None


def test_reply_language_session_beats_current_message_script():
    # The current message is often an auto-filled title
    # ("LLMs", a topic) — the session decides, not it.
    assert reply_language(
        "التمثيل الضوئي",
        ["Explain photosynthesis", "make flashcards"]) == "English"
    assert reply_language(
        "LLMs",
        ["اشرح لي الموضوع", "اعمل بطاقات"]) == "Arabic"


def test_reply_language_explicit_instruction_mid_session():
    # "answer in English" in the HISTORY is not detected by
    # explicit_language_request (it reads the current message
    # only) — but it votes English as a sentence, and the
    # recency tie-break makes it win over an earlier Arabic
    # message.
    assert reply_language(
        "LLMs", ["اشرح لي", "answer in English"]) == "English"
    assert reply_language(
        "LLMs", ["answer in English", "اشرح لي"]) == "Arabic"


def test_reply_language_explicit_current_message_still_wins():
    # An explicit instruction in the CURRENT message beats
    # the session vote.
    assert explicit_language_request("رد بالعربي") == "Arabic"
    assert reply_language(
        "رد بالعربي",
        ["Explain photosynthesis", "make flashcards"]) == "Arabic"
    assert reply_language(
        "answer in English",
        ["اشرح لي الموضوع", "اعمل بطاقات"]) == "English"
    # No explicit instruction anywhere: the session vote
    # decides, even when the current message's script
    # disagrees with it.
    assert reply_language(
        "اشرح لي الموضوع",
        ["Explain photosynthesis", "answer in English"]) \
        == "English"
    # A language the system does not answer in falls back
    # to the session, never to English.
    assert reply_language(
        "LLMs", ["اشرح لي الموضوع"]) == "Arabic"
