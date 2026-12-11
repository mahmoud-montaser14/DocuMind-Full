"""Problem 4 tests — run from inside problem4_inclusive/ or from the
repo root: pytest -q (no LLM key needed; fallback paths)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem4_inclusive import llm
from problem4_inclusive.app import router as learn_router
from problem4_inclusive.simplify import (
    MAX_TEXT_CHARS,
    _fragment_reason,
    _is_verb_word,
    extract_facts,
    extract_key_words,
    reading_level,
    simplify,
    validate_llm_output,
)

app = FastAPI()
app.include_router(learn_router)
client = TestClient(app)
SAMPLES_4 = Path(__file__).resolve().parents[2] / "src" / "problem4_inclusive" / "sample_passages"


def _simplify(text, age_group="7-9"):
    r = client.post("/learn/simplify",
                    json={"text": text, "age_group": age_group,
                          "highlight_keywords": True})
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture
def force_fallback(monkeypatch):
    """Force the rule-based fallback even when a key is set: the
    tests that pin fallback behaviour (sentence splitting, the
    synonym dictionary, the mode label) must not depend on which
    path the LLM takes. Without this, the same tests fail when run
    with a key, because the LLM rewrites the text instead."""
    monkeypatch.setattr("problem4_inclusive.simplify.llm.available",
                        lambda: False)
    yield


def test_simplify_happy_path(force_fallback):
    """Shorter sentences, facts kept, key words and read-aloud
    script present, mode honestly labelled fallback (no key). No
    sentence is a fragment, and no sentence in the science passage
    is over 12 words — its long sentences all had a safe split (a
    "when" clause and three relative clauses; see
    test_no_fragments_in_sample_passages)."""
    text = (SAMPLES_4 / "science-water-cycle.txt").read_text().strip()
    body = _simplify(text)
    assert body["mode"] == "rule-based-fallback", body["mode"]
    assert body["original_text"] == text
    assert body["simplified_text"]
    assert body["sentences"]
    before = reading_level(text)
    after = body["reading_level_after"]
    assert after["average_words_per_sentence"] < before["average_words_per_sentence"]
    assert all(_fragment_reason(s) is None for s in body["sentences"]), body["sentences"]
    assert sum(1 for s in body["sentences"] if len(s.split()) > 12) == 0
    assert body["key_words"], body
    assert all("word" in kw and "definition" in kw for kw in body["key_words"])
    assert "[pause]" in body["read_aloud_script"]
    assert body["formatting_hints"]["font_size"]
    assert body["formatting_hints"]["line_spacing"]


def test_all_sample_passages_simplify(force_fallback):
    """Every sample passage: shorter sentences after, no sentence
    is a fragment, every number and name still present."""
    for path in sorted(SAMPLES_4.glob("*.txt")):
        text = path.read_text().strip()
        body = _simplify(text)
        assert body["mode"] == "rule-based-fallback", path.name
        before = reading_level(text)
        after = body["reading_level_after"]
        assert after["average_words_per_sentence"] < before["average_words_per_sentence"], path.name
        assert all(_fragment_reason(s) is None for s in body["sentences"]), (path.name, body["sentences"])
        facts = extract_facts(text)
        for number in facts["numbers"]:
            assert number in body["simplified_text"], (path.name, number)
        for name in facts["names"]:
            assert name.lower() in body["simplified_text"].lower(), (path.name, name)


def test_hard_word_replacement(force_fallback):
    """At least three dictionary entries are replaced with simpler
    synonyms by the fallback."""
    text = ("We utilise this tool approximately every day, and it is "
            "difficult to commence the enormous task without help.")
    body = _simplify(text)
    simple = body["simplified_text"].lower()
    assert "utilise" not in simple
    assert "use" in simple
    assert "approximately" not in simple
    assert "about" in simple
    assert "commence" not in simple
    assert "start" in simple
    assert "difficult" not in simple
    assert "hard" in simple
    assert "enormous" not in simple
    assert "very big" in simple


def test_hard_word_list_grew_from_live_failures(force_fallback):
    """The hard-word list grew from words the model actually kept
    in live runs and probes (fifth round): "mysterious",
    "extraordinary", "magnificent", "particularly", "splendid",
    "however" and "necessary". The fallback replaces them, and the
    validator rejects them in LLM output."""
    text = ("The mysterious and extraordinary palace was "
            "particularly magnificent, and the splendid ceremony "
            "was necessary. They stayed, however, because they "
            "were curious.")
    body = _simplify(text)
    simple = body["simplified_text"].lower()
    for hard in ("mysterious", "extraordinary", "magnificent",
                 "particularly", "splendid", "necessary", "however"):
        assert hard not in simple, (hard, simple)
    for easy in ("strange", "amazing", "very beautiful", "wonderful",
                 "needed", "but"):
        assert easy in simple, (easy, simple)
    cases = {
        "mysterious": ("The room was mysterious.", "strange"),
        "extraordinary": ("The palace was extraordinary.", "amazing"),
        "magnificent": ("The palace was magnificent.", "very beautiful"),
        "particularly": ("The palace was particularly big.", "very"),
        "splendid": ("The ceremony was splendid.", "wonderful"),
        "necessary": ("It was necessary to be careful.", "needed"),
        "however": ("However, they were careful.", "but"),
    }
    for hard, (sentence, easy) in cases.items():
        ok, reason = validate_llm_output(sentence, sentence)
        assert not ok and "hard word" in reason and easy in reason, (
            hard, reason)


def test_empty_text_rejected():
    for bad in ("", "   "):
        r = client.post("/learn/simplify", json={"text": bad})
        assert r.status_code == 400, r.text


def test_over_limit_text_rejected():
    text = "word " * ((MAX_TEXT_CHARS // 5) + 10)
    assert len(text) > MAX_TEXT_CHARS
    r = client.post("/learn/simplify", json={"text": text})
    assert r.status_code == 400, r.text
    assert str(MAX_TEXT_CHARS) in r.json()["detail"]


def test_disallowed_word_rejected():
    r = client.post("/learn/simplify",
                    json={"text": "The brave knight fought the monster with a sword."})
    assert r.status_code == 400, r.text


def test_invalid_age_group_rejected():
    r = client.post("/learn/simplify",
                    json={"text": "A short passage.", "age_group": "13-15"})
    assert r.status_code == 400, r.text


def test_highlight_keywords_off_returns_no_key_words():
    body = _simplify("The Sun heats the water in the oceans.")
    assert body["key_words"]
    r = client.post("/learn/simplify",
                    json={"text": "The Sun heats the water in the oceans.",
                          "highlight_keywords": False})
    assert r.status_code == 200, r.text
    assert r.json()["key_words"] == []


def test_sample_endpoint(force_fallback):
    r = client.get("/learn/sample")
    assert r.status_code == 200, r.text
    body = r.json()
    assert "water" in body["text"].lower()
    expected = body["expected"]
    assert expected["mode"] == "rule-based-fallback"
    assert expected["simplified_text"]
    assert expected["sentences"]
    assert "[pause]" in expected["read_aloud_script"]


def test_numbers_and_names_preserved():
    """The Moon-landing passage: every number and name verbatim in
    the simplified output."""
    text = (SAMPLES_4 / "numbers-moon-landing.txt").read_text().strip()
    body = _simplify(text)
    for token in ("1969", "11", "3", "20", "384,400", "21", "24", "8"):
        assert token in body["simplified_text"], token
    for name in ("Neil Armstrong", "Buzz Aldrin", "Michael Collins",
                 "Apollo", "Moon", "Earth"):
        assert name in body["simplified_text"], name


def test_age_group_changes_sentence_target(force_fallback):
    """Age 7-9 targets shorter sentences than 10-12: an 11-word
    passage (two clauses joined by a comma) is split for 7-9
    (target 10) but kept as one sentence for 10-12 (target 12)."""
    text = "The brown fox jumps over the dog, and it runs away."
    young = _simplify(text, age_group="7-9")
    assert len(young["sentences"]) == 2, young["sentences"]
    assert all(len(s.split()) <= 10 for s in young["sentences"])
    older = _simplify(text, age_group="10-12")
    assert len(older["sentences"]) == 1, older["sentences"]


# --- Fragment-free splitting -----------------------------------------
# The old splitter cut long clauses at an arbitrary word boundary,
# which made fragments ("The water cycle is the trip that water."
# / "Makes again and again around our planet."). The new splitter
# only breaks at commas and guarded conjunctions, and a clause with
# no safe break stays whole. These tests pin that behaviour.

def test_no_fragments_in_sample_passages(force_fallback):
    """No sentence in any sample passage is a fragment (by the
    detector), and the headline fragments from the old output are
    gone."""
    for path in sorted(SAMPLES_4.glob("*.txt")):
        text = path.read_text().strip()
        body = _simplify(text)
        for sentence in body["sentences"]:
            assert _fragment_reason(sentence) is None, (path.name, sentence)
    science = _simplify(
        (SAMPLES_4 / "science-water-cycle.txt").read_text().strip())
    joined = " ".join(science["sentences"])
    for bad in ("The water cycle is the trip that water.",
                "Makes again and again around our planet.",
                "Rivers and lakes.",
                "Of the surface of the Earth.",
                "Back to the very big oceans."):
        assert bad not in science["sentences"], bad
    # The old headline sentence is now split at its relative
    # clause, not kept whole: the head clause and the rewritten
    # relative clause are both complete sentences.
    assert "The water cycle is the trip." in science["sentences"]
    assert ("Water makes the trip again and again around our planet."
            in science["sentences"])
    assert "The clouds grow heavy." in science["sentences"]
    assert "The water falls back to Earth as rain." in science["sentences"]
    moon = _simplify(
        (SAMPLES_4 / "numbers-moon-landing.txt").read_text().strip())
    for bad in ("The trip from Earth.", "Was a small step for him."):
        assert bad not in moon["sentences"], bad
    assert all(not s.startswith("1969") for s in moon["sentences"]), moon["sentences"]
    assert all("To the Moon covers" not in s for s in moon["sentences"]), moon["sentences"]


def test_date_not_split():
    """A date is never torn apart by a split: "24 July 1969"
    stays in one sentence."""
    text = (SAMPLES_4 / "numbers-moon-landing.txt").read_text().strip()
    body = _simplify(text)
    assert any("24 July 1969" in s for s in body["sentences"]), body["sentences"]
    assert any("20 July 1969" in s for s in body["sentences"]), body["sentences"]


def test_conjunction_guards(force_fallback):
    """The guards that stop a conjunction split making a fragment:
    a verb after the conjunction shares the subject, so the split
    repeats the subject ("Armstrong stepped out first and said..."
    -> "Armstrong stepped out first." + "Armstrong said...") instead
    of dropping it ("Said the Moon." would be a fragment); a
    repeated-word idiom ("again and again") is never split; and a
    part after the conjunction with no finite verb ("8 days in
    space") is never split off AS A CONJUNCTION — but it IS split
    off by the trailing-"after" rewrite ("It was after 8 days in
    space."), which keeps the whole phrase as a complete sentence
    instead of dropping it as a fragment."""
    text = ("Armstrong stepped out first and said the Moon was a "
            "small step for him.")
    body = _simplify(text)
    assert body["sentences"] == [
        "Armstrong stepped out first.",
        "Armstrong said the Moon was a small step for him.",
    ], body["sentences"]
    assert "Said the Moon." not in body["sentences"]
    text = ("The water cycle is the journey that water makes again "
            "and again around our planet.")
    body = _simplify(text)
    assert len(body["sentences"]) == 2, body["sentences"]
    assert "Makes again and again" not in " ".join(body["sentences"])
    text = ("They returned to Earth on 24 July 1969 after 8 days "
            "in space.")
    body = _simplify(text)
    assert body["sentences"] == [
        "They returned to Earth on 24 July 1969.",
        "It was after 8 days in space.",
    ], body["sentences"]


def test_shared_subject_split_needs_a_visible_subject(force_fallback):
    """The shared-subject split only fires when the subject is at
    the start of the clause. "In 1969, Apollo 11 flew to the Moon
    and landed safely." used to stay one sentence because the
    subject was buried after the time phrase — but the time phrase
    is now moved to the end of its clause first, so the subject is
    visible and the split correctly fires: "Apollo 11 flew to the
    Moon." + "Apollo 11 landed safely in 1969.". A subject that
    stays buried — after an adverbial that is NOT a time phrase —
    is still never guessed: "Under the old bench in the park the
    small grey cat sat and waited for Sara all afternoon." stays
    one sentence."""
    text = "In 1969, Apollo 11 flew to the Moon and landed safely."
    body = _simplify(text)
    assert body["sentences"] == [
        "Apollo 11 flew to the Moon.",
        "Apollo 11 landed safely in 1969.",
    ], body["sentences"]
    text = ("Under the old bench in the park the small grey cat sat "
            "and waited for Sara all afternoon.")
    body = _simplify(text)
    assert len(body["sentences"]) == 1, body["sentences"]


def test_subordinator_split(force_fallback):
    """A sentence starting with a time subordinating conjunction
    splits by dropping it: "When the clouds grow heavy, the water
    falls..." -> "The clouds grow heavy." + "The water falls...".
    "Because" is not split — dropping it would lose the reason."""
    text = ("When the clouds grow heavy, the water falls back to "
            "Earth as rain.")
    body = _simplify(text)
    assert body["sentences"] == [
        "The clouds grow heavy.",
        "The water falls back to Earth as rain.",
    ], body["sentences"]
    text = ("Because it rained, the children stayed at home and "
            "read their books all afternoon.")
    body = _simplify(text)
    # "Because" is kept, joined to its main clause with a comma —
    # the reason is not lost by dropping it.
    assert ("Because it rained, the children stayed at home."
            in body["sentences"]), body["sentences"]


def test_relative_clause_split(force_fallback):
    """A relative clause splits by repeating its head noun: as the
    subject when the clause starts with a verb ("the rivers that
    flow back" -> "The rivers flow back..."), as the object when
    the clause has its own subject ("the trip that water makes" ->
    "Water makes the trip..."), and with no "that" ("the milk she
    had put" -> "She had put the milk..."). A "that" after a verb
    ("He said that the Moon...") is not a relative clause and never
    splits."""
    cases = [
        ("The rain feeds the rivers that flow back to the very big oceans.",
         ["The rain feeds the rivers.",
          "The rivers flow back to the very big oceans."]),
        ("They made paper from a tall plant called papyrus that grew near the river.",
         ["They made paper from a tall plant called papyrus.",
          "The papyrus grew near the river."]),
        ("After a long time the cat crept forward to sniff the milk she had put in a blue bowl.",
         ["After a long time the cat crept forward to sniff the milk.",
          "She had put the milk in a blue bowl."]),
    ]
    for text, expected in cases:
        body = _simplify(text)
        assert body["sentences"] == expected, body["sentences"]
    text = ("Armstrong stepped out first and said that the Moon was "
            "a small step for him and for all people on Earth.")
    body = _simplify(text)
    # The "that" after "said" is a complementizer, not a relative
    # clause: the clause stays intact, it is not split into a
    # fragment starting with "That".
    assert ("Armstrong said that the Moon was a small step for him "
            "and for all people on Earth." in body["sentences"]), body["sentences"]


def test_time_adverbial_move(force_fallback):
    """A leading time phrase moves to the end of its clause:
    "Long ago, the people of ancient Egypt built huge pyramids of
    stone." -> "The people of ancient Egypt built huge pyramids of
    stone long ago.". Every word is kept and the meaning is the
    same — only the order changes, so the clause can split on its
    own instead of staying joined to the phrase. A phrase that is
    not a time phrase ("Because it rained, ...") never moves."""
    text = ("Long ago, the people of ancient Egypt built huge "
            "pyramids of stone.")
    body = _simplify(text)
    assert body["sentences"] == [
        "The people of ancient Egypt built huge pyramids of stone "
        "long ago.",
    ], body["sentences"]
    text = ("In 1969, Apollo 11 flew to the Moon with 3 astronauts "
            "on board.")
    body = _simplify(text)
    assert body["sentences"] == [
        "Apollo 11 flew to the Moon in 1969.",
        "3 astronauts were on board.",
    ], body["sentences"]


def test_trailing_place_pp_split(force_fallback):
    """A trailing phrase of place splits off with its head noun
    repeated: "Sara found a small grey cat under the old bench in
    the park." -> "Sara found a small grey cat." + "The cat was
    under the old bench in the park.". With "X of Y" the head is
    X, not Y: "pyramids of stone beside the River Nile" gives
    "The pyramids were beside the River Nile.", not "The stone
    was...". A date ("on 24 July 1969") never splits this way."""
    text = ("Sara found a small grey cat under the old bench in "
            "the park.")
    body = _simplify(text)
    assert body["sentences"] == [
        "Sara found a small grey cat.",
        "The cat was under the old bench in the park.",
    ], body["sentences"]
    text = ("Long ago, the people of ancient Egypt built huge "
            "pyramids of stone beside the River Nile.")
    body = _simplify(text)
    assert ("The pyramids were beside the River Nile."
            in body["sentences"]), body["sentences"]
    assert ("The people of ancient Egypt built huge pyramids of "
            "stone long ago." in body["sentences"]), body["sentences"]


def test_appositive_split(force_fallback):
    """An appositive splits into the clause and "It was ...":
    "The largest one, the Great Pyramid of Giza, was built for
    King Khufu around 2560 BC." -> "The largest one was built for
    King Khufu around 2560 BC." + "It was the Great Pyramid of
    Giza.". A middle part with a verb is not an appositive and
    never splits."""
    text = ("The largest one, the Great Pyramid of Giza, was built "
            "for King Khufu around 2560 BC.")
    body = _simplify(text)
    assert body["sentences"] == [
        "The largest one was built for King Khufu around 2560 BC.",
        "It was the Great Pyramid of Giza.",
    ], body["sentences"]


def test_compound_subject_split(force_fallback):
    """Two proper names sharing one past-tense verb phrase split
    by repeating the verb phrase — except when the second half can
    say "did too" instead: "Neil Armstrong and Buzz Aldrin landed
    on the Moon on 20 July 1969." -> "Neil Armstrong landed on the
    Moon on 20 July 1969." + "Buzz Aldrin did too, on 20 July
    1969.". The date stays in the second sentence, so a child
    reading it alone still knows when he landed, and the
    antecedent is the immediately preceding sentence, so "did too"
    is recoverable. The ellipsis does NOT fire when the verb
    phrase has a purpose infinitive ("Sara and her mother wanted
    to start the search..." stays repeated — "did too" would be
    unclear about what was wanted) or a number that is not a date
    ("collected 21 kilograms" stays repeated — the number would be
    dropped). A second subject that is a possessive plus a noun
    ("her mother") splits too, but only when the clause is over 12
    words — a good 12-word sentence ("Sara and her mother went
    back to the park the next day.") stays whole."""
    text = ("Neil Armstrong and Buzz Aldrin landed on the Moon on "
            "20 July 1969.")
    body = _simplify(text)
    assert body["sentences"] == [
        "Neil Armstrong landed on the Moon on 20 July 1969.",
        "Buzz Aldrin did too, on 20 July 1969.",
    ], body["sentences"]
    text = ("Sara and her mother wanted to start the search for "
            "the cat's home.")
    body = _simplify(text)
    assert body["sentences"] == [
        "Sara wanted to start the search for the cat's home.",
        "Her mother wanted to start the search for the cat's home.",
    ], body["sentences"]
    text = ("Neil Armstrong and Buzz Aldrin collected 21 kilograms "
            "of Moon rock.")
    body = _simplify(text)
    assert body["sentences"] == [
        "Neil Armstrong collected 21 kilograms of Moon rock.",
        "Buzz Aldrin collected 21 kilograms of Moon rock.",
    ], body["sentences"]
    text = "Sara and her mother went back to the park the next day."
    body = _simplify(text)
    assert len(body["sentences"]) == 1, body["sentences"]


def test_purpose_infinitive_split(force_fallback):
    """A trailing purpose infinitive splits by repeating the
    subject with "wanted to": "The builders used ramps and
    sledges to lift the heavy stone blocks." -> "The builders used
    ramps and sledges." + "The builders wanted to lift the heavy
    stone blocks.". A copula as the main verb does not split:
    "It was hard for Sara to stay still." stays one sentence —
    "It wanted to stay still." would be nonsense."""
    text = ("The builders used ramps and sledges to lift the heavy "
            "stone blocks.")
    body = _simplify(text)
    assert body["sentences"] == [
        "The builders used ramps and sledges.",
        "The builders wanted to lift the heavy stone blocks.",
    ], body["sentences"]
    text = "It was hard for Sara to stay still."
    body = _simplify(text)
    assert len(body["sentences"]) == 1, body["sentences"]


def test_with_on_board_split(force_fallback):
    """A "with <group> on board" phrase splits off: "Apollo 11
    flew to the Moon with 3 astronauts on board." -> "Apollo 11
    flew to the Moon." + "3 astronauts were on board.". A general
    "with" phrase does not split: "They found a poster with a
    phone number on the school gate." stays one sentence — the
    poster is on the gate, not the number."""
    text = ("Apollo 11 flew to the Moon with 3 astronauts on "
            "board.")
    body = _simplify(text)
    assert body["sentences"] == [
        "Apollo 11 flew to the Moon.",
        "3 astronauts were on board.",
    ], body["sentences"]
    text = ("They found a poster with a phone number on the "
            "school gate.")
    body = _simplify(text)
    assert len(body["sentences"]) == 1, body["sentences"]


def test_no_long_sentences_and_all_key_words_defined(force_fallback):
    """The headline for this round: no sentence in any sample
    passage is over 12 words, no sentence is a fragment, and every
    key word has a definition — 20/20 across the four passages
    (was 7 long sentences and 15/20 before)."""
    for path in sorted(SAMPLES_4.glob("*.txt")):
        text = path.read_text().strip()
        body = _simplify(text)
        assert all(len(s.split()) <= 12 for s in body["sentences"]), (
            path.name, body["sentences"])
        assert all(_fragment_reason(s) is None for s in body["sentences"]), (
            path.name, body["sentences"])
        assert all(kw["definition"] for kw in body["key_words"]), (
            path.name, body["key_words"])


def test_verb_lexicon_covers_sample_passages():
    """Every sentence of the original passages is grammatical, so
    the fragment detector must see a verb in each one. If a verb
    is missing from the lexicon, a grammatical sentence is misread
    as a fragment — this once happened with "jumps" ("The brown
    fox jumps over the dog." was treated as having no verb)."""
    from problem4_inclusive.simplify import _has_verb, split_sentences
    for path in sorted(SAMPLES_4.glob("*.txt")):
        text = path.read_text().strip()
        for sentence in split_sentences(text):
            assert _has_verb(sentence), (path.name, sentence)


def test_glossary_singular_and_names(force_fallback):
    """Key words are looked up by their base form (clouds -> cloud,
    called -> call, found -> find), and names are not key words —
    a name is not a word a child needs defined."""
    words = extract_key_words(
        "The clouds gather. The oceans are big. The rivers flow.",
        exclude=set())
    by_word = {kw["word"]: kw["definition"] for kw in words}
    assert by_word["clouds"] == "a group of tiny drops of water in the sky"
    assert by_word["oceans"] == "a very big sea"
    assert by_word["rivers"] == "a long flow of water across the land"
    words = extract_key_words("Sara called the cat. Sara built a house.",
                              exclude={"Sara"})
    assert all(kw["word"] != "sara" for kw in words), words
    by_word = {kw["word"]: kw["definition"] for kw in words}
    assert by_word["called"] == "to give a name to something"
    assert by_word["built"] == "to make something by putting parts together"
    story = _simplify(
        (SAMPLES_4 / "story-lost-cat.txt").read_text().strip())
    assert all(kw["word"] != "sara" for kw in story["key_words"])
    assert sum(1 for kw in story["key_words"] if kw["definition"]) >= 4


# --- LLM validation ------------------------------------------------------
# The validator is what stands between a wrong LLM output and a
# child: a bad simplification must be rejected, never shown.

def test_llm_validation_rejects_fragment():
    """A fragmented LLM output must never reach a child: a
    sentence with no verb ("Rivers and lakes.") is rejected, and a
    sentence ending in a dangling relative clause ("The water cycle
    is the trip that water.") is rejected too — the detector now
    sees a relative pronoun plus a bare verb at the end. "I know
    that water." is not this: "that" there follows a verb, so it
    is a demonstrative, and a complete relative clause ("that
    listened") ends in an inflected verb, not a bare one."""
    original = ("The water cycle is the journey that water makes "
                "again and again around our planet.")
    bad = "The water cycle is the trip that water makes. Rivers and lakes."
    ok, reason = validate_llm_output(bad, original)
    assert not ok, reason
    assert "fragment" in reason
    bad = "The water cycle is the trip. Of the surface of the Earth."
    ok, reason = validate_llm_output(bad, original)
    assert not ok, reason
    assert "fragment" in reason
    bad = "The water cycle is the trip that water."
    ok, reason = validate_llm_output(bad, original)
    assert not ok, reason
    assert "fragment" in reason
    assert _fragment_reason("I know that water.") is None
    assert _fragment_reason("He spoke to people that listened.") is None


def test_llm_validation_returns_all_failures_at_once():
    """The validator reports every failure, not just the first:
    an output with a long sentence AND a hard word names both, so
    the single retry can fix them together. Returning one failure
    at a time wasted the retry — a live science run failed on
    "approximately", fixed it, then failed on "enormous" with no
    attempts left and fell back."""
    original = ("Water covers approximately 71 percent of the "
                "surface of the Earth, and the rain feeds the "
                "rivers that flow back to the enormous oceans.")
    bad = ("Water covers approximately 71 percent of the surface "
           "of the Earth and the rain feeds the rivers that flow "
           "back to the enormous oceans.")
    ok, reason = validate_llm_output(bad, original)
    assert not ok, reason
    assert "too long" in reason
    assert "hard word" in reason and "approximately" in reason
    assert "enormous" in reason


def test_goes_is_a_verb():
    """A 3rd-person -es verb ("goes") is a verb: the verb list was
    built by adding "s" to every base verb, which makes "gos" for
    "go", not "goes" — so "It goes around our planet." was wrongly
    called a fragment with no verb in a live science run, and the
    retry repeated the same sentence because the reason made no
    sense to the model."""
    assert _is_verb_word("goes")
    assert _fragment_reason("It goes around our planet.") is None


def test_subordinator_sentence_with_main_clause_is_not_a_fragment():
    """A sentence starting with a subordinating conjunction is a
    fragment only when it is SHORT (the subordinate clause alone:
    "When the clouds grow heavy."). A longer one contains a main
    clause ("After a long time the cat crept forward.", 8 words)
    and is a complete sentence — the old limit of 8 words wrongly
    rejected exactly that in a live story run."""
    assert _fragment_reason("After a long time the cat crept forward.") is None
    assert _fragment_reason("When the clouds grow heavy.") is not None
    assert _fragment_reason("Because it rained.") is not None


def test_llm_validation_rejects_long_sentence():
    """A sentence over 12 words is rejected, even when it is
    faithful — the prompt already says at most 12, and the
    validator now enforces it. The model copied history's opening
    sentence whole (16 words) in a live run, and the old validator
    passed it."""
    original = ("Long ago, the people of ancient Egypt built huge "
                "pyramids of stone beside the River Nile.")
    bad = original
    ok, reason = validate_llm_output(bad, original)
    assert not ok and "too long" in reason
    good = ("Long ago, the people of Egypt built huge pyramids of "
            "stone. The pyramids were beside the River Nile.")
    assert validate_llm_output(good, original)[0]


def test_llm_validation_rejects_hard_word():
    """A hard word the model kept ("approximately", "enormous") is
    rejected with its easy replacement, so the retry can fix that
    exact word. "difficult" and "journey" are rejected too since
    the fifth round: live runs showed the model keeps them ("The
    water cycle is a journey.", "It was difficult for Sara..."),
    and the fallback already replaces them with "hard" and "trip",
    so the validator and the fallback now agree. Ordinary words a
    child knows ("important", "believe") are still NOT rejected."""
    original = ("Water covers approximately 71 percent of the "
                "surface of the Earth.")
    bad = original
    ok, reason = validate_llm_output(bad, original)
    assert not ok and "hard word" in reason and "about" in reason
    good = "Water covers about 71 percent of the surface of the Earth."
    assert validate_llm_output(good, original)[0]
    bad = "It was difficult for Sara to stay still."
    ok, reason = validate_llm_output(bad, bad)
    assert not ok and "hard word" in reason and "hard" in reason
    good = "It was hard for Sara to stay still."
    assert validate_llm_output(good, good)[0]
    bad = "The water cycle is a journey."
    ok, reason = validate_llm_output(bad, bad)
    assert not ok and "hard word" in reason and "trip" in reason
    ordinary = "It was important to believe her."
    assert validate_llm_output(ordinary, ordinary)[0]


def test_two_word_sentence_can_be_complete():
    """A 2-word sentence with a subject and a verb ("She waited.")
    is a complete sentence, not a fragment — the old rule rejected
    any 2-word sentence, and a live story run was rejected for
    exactly that ("She waited." as its own sentence).
    "Waited patiently." has a verb but no subject, so it is still
    a fragment, and a phrase with no verb ("Rivers and lakes.") is
    caught by the no-verb rule."""
    assert _fragment_reason("She waited.") is None
    assert _fragment_reason("Cats sleep.") is None
    assert _fragment_reason("Waited patiently.") == "1-2 words"
    assert _fragment_reason("Rivers and lakes.") is not None


def test_llm_validation_rejects_tense_change():
    """A verb the original uses in the perfect must stay in the
    perfect: "Sara put the milk in a blue bowl." changes "she had
    put" to a simple past — the milk was already there — so it is
    rejected. Keeping the perfect ("She had put the milk in a blue
    bowl.") validates, and a verb the original uses in the simple
    past ("landed") may stay in the simple past."""
    original = ("After a long time the cat crept forward to sniff "
                "the milk she had put in a blue bowl.")
    bad = ("After a long time the cat crept forward to sniff the "
           "milk. Sara put the milk in a blue bowl.")
    ok, reason = validate_llm_output(bad, original)
    assert not ok, reason
    assert "tense" in reason
    good = ("After a long time the cat crept forward to sniff the "
            "milk. She had put the milk in a blue bowl.")
    ok, reason = validate_llm_output(good, original)
    assert ok, reason
    original = "Neil Armstrong landed on the Moon in 1969."
    good = "Neil Armstrong landed on the Moon in 1969."
    ok, reason = validate_llm_output(good, original)
    assert ok, reason


def test_llm_validation_rejects_past_perfect_progressive_change():
    """A verb the original uses in the past perfect progressive
    ("had been running") must stay perfect: "Sara ran." loses the
    perfect — she had already been running — so it is rejected,
    and so is "Sara was running." ("was" is a progressive with no
    perfect auxiliary). "Sara had run." keeps the perfect and
    validates, and keeping the longer form ("She had been
    running.") validates too. A verb the original uses in the
    simple past ("landed") is unaffected."""
    original = ("Sara had been running for an hour when the cat "
                "came, and Neil Armstrong landed on the Moon.")
    bad = ("Sara ran for an hour when the cat came. Neil Armstrong "
           "landed on the Moon.")
    ok, reason = validate_llm_output(bad, original)
    assert not ok, reason
    assert "tense" in reason
    bad = ("Sara was running for an hour when the cat came. Neil "
           "Armstrong landed on the Moon.")
    ok, reason = validate_llm_output(bad, original)
    assert not ok, reason
    assert "tense" in reason
    good = ("Sara had run for an hour when the cat came. Neil "
            "Armstrong landed on the Moon.")
    ok, reason = validate_llm_output(good, original)
    assert ok, reason
    good = ("She had been running for an hour when the cat came. "
            "Neil Armstrong landed on the Moon.")
    ok, reason = validate_llm_output(good, original)
    assert ok, reason


def test_fallback_rewrites_past_perfect_progressive(force_fallback):
    """The fallback shortens a past perfect progressive with its
    perfect form, keeping the aspect: "had been running" -> "had
    run", not "ran". An -ing verb with no known past form keeps
    its longer form — guessing ("runned") would be worse."""
    text = "Sara had been running for an hour when the cat came."
    body = _simplify(text)
    assert "had run" in body["simplified_text"], body["sentences"]
    assert "had been running" not in body["simplified_text"]
    text = "Sara had been wandering for an hour when the cat came."
    body = _simplify(text)
    assert "had been wandering" in body["simplified_text"], (
        body["sentences"])


def test_llm_validation_rejects_ungrounded_sentence():
    """An invented sentence must be rejected even when it is short
    and changes no number or name: "He spoke to people." shares no
    content word with the original, so it is invented content. A
    faithful sentence always mentions something from the original
    — the good story output (126 words, subject repetition) still
    validates."""
    original = ("Armstrong stepped out first and said the Moon was "
                "a small step for him.")
    bad = ("Armstrong stepped out first. He spoke to people. He "
           "said the Moon was a small step for him.")
    ok, reason = validate_llm_output(bad, original)
    assert not ok, reason
    assert "ungrounded" in reason
    good = ("Armstrong stepped out first. He said the Moon was a "
            "small step for him.")
    ok, reason = validate_llm_output(good, original)
    assert ok, reason


def test_llm_validation_accepts_pronoun_only_sentence():
    """A sentence with no content words at all ("It does this again
    and again.") asserts nothing on its own — its meaning comes
    from the sentence before it — so it cannot invent a fact, and
    it passes. (The first version of the grounding check rejected
    exactly this sentence in a live science run, and the passage
    fell back even though the output was faithful.)"""
    original = ("The water cycle is the journey that water makes "
                "again and again around our planet.")
    good = ("Water makes a trip around our planet. It does this "
            "again and again.")
    ok, reason = validate_llm_output(good, original)
    assert ok, reason


def test_llm_validation_rejects_missing_number():
    original = ("Water covers approximately 71 percent of the Earth, "
                "and the trip takes about 3 days.")
    bad = "Water covers much of the Earth, and the trip takes some days."
    ok, reason = validate_llm_output(bad, original)
    assert not ok, reason
    assert "71" in reason or "3" in reason


def test_llm_validation_accepts_derived_name():
    """A name counts as kept when a derived form appears: an
    output that says "Egyptians" has not lost the fact "Egypt",
    so it validates. A name with no word starting with it at all
    is still rejected (see test_llm_validation_rejects_missing_name)."""
    original = ("Long ago, the people of ancient Egypt built huge "
                "pyramids of stone beside the River Nile.")
    good = ("Long ago, people built huge stone pyramids by the River "
            "Nile. Egyptians built the Great Pyramid.")
    ok, reason = validate_llm_output(good, original)
    assert ok, reason


def test_llm_validation_rejects_missing_name():
    original = "Neil Armstrong landed on the Moon in 1969."
    bad = "A man landed on the Moon in 1969."
    ok, reason = validate_llm_output(bad, original)
    assert not ok, reason
    assert "Armstrong" in reason or "Neil" in reason


def test_llm_validation_rejects_longer_output():
    original = "The Sun heats water."
    bad = ("The Sun, which is a very big and very hot star in the sky, "
           "heats the water in the oceans and rivers every day.")
    ok, reason = validate_llm_output(bad, original)
    assert not ok
    assert "longer" in reason


def test_llm_validation_accepts_slightly_longer_output():
    """Splitting one long sentence into several short ones repeats
    the subject ("The cat was cold. The cat was hungry."), so the
    output may be a little longer than the original — that is not
    padding. It is only rejected when it is both >20% longer and
    >5 words longer."""
    original = ("Sara found a small grey cat under the old bench in "
                "the park, and the cat was cold, hungry and too shy "
                "to come near her.")
    good = ("Sara found a small grey cat. The cat was under the old "
            "bench. The cat was cold and hungry. It was too shy to "
            "come near her.")
    ok, reason = validate_llm_output(good, original)
    assert ok, reason


def test_llm_validation_rejects_blocklisted_word():
    original = "The brave knight fought for his king and won the day."
    bad = "The knight killed the monster."
    ok, reason = validate_llm_output(bad, original)
    assert not ok
    assert "blocklisted" in reason


def test_llm_validation_accepts_good_output():
    original = ("Water covers approximately 71 percent of the Earth, "
                "and Neil Armstrong flew in 1969.")
    good = "Water covers 71 percent of the Earth. Neil Armstrong flew in 1969."
    ok, reason = validate_llm_output(good, original)
    assert ok, reason


def test_llm_failure_falls_back(monkeypatch):
    """The LLM returns a bad simplification (missing number) three
    times: the retries are used up and the honest rule-based
    fallback answers instead, with the numbers still preserved."""
    monkeypatch.setenv("LLM_API_KEY", "fake-key-for-test")
    calls = {"n": 0}

    def _bad_chat(messages, temperature=0.0, max_tokens=1024):
        calls["n"] += 1
        return "Water covers much of the Earth."

    monkeypatch.setattr("problem4_inclusive.simplify.llm.chat", _bad_chat)
    result = simplify("Water covers approximately 71 percent of the Earth.",
                      "7-9")
    assert calls["n"] == 3, calls  # one attempt + two retries
    assert result["mode"] == "rule-based-fallback", result["mode"]
    assert "71" in result["simplified_text"]


def test_llm_repair_retry_uses_reason(monkeypatch):
    """The retry is told the exact validation failure of the first
    try, so the model can fix that mistake instead of repeating
    it: the first call returns an output missing a number, the
    second call's prompt names the missing number, and the second
    call returns a good output — mode is 'llm', not a fallback."""
    monkeypatch.setenv("LLM_API_KEY", "fake-key-for-test")
    prompts: list[str] = []

    def _flaky_chat(messages, temperature=0.0, max_tokens=1024):
        prompts.append(messages[0]["content"])
        if len(prompts) == 1:
            return "Water covers much of the Earth."
        return "Water covers 71 percent of the Earth."

    monkeypatch.setattr("problem4_inclusive.simplify.llm.chat", _flaky_chat)
    result = simplify("Water covers approximately 71 percent of the Earth.",
                      "7-9")
    assert len(prompts) == 2, prompts
    assert "71" in prompts[1], prompts[1]
    assert result["mode"] == "llm", result["mode"]
    assert "71" in result["simplified_text"]


def test_sentence_level_retry_fixes_one_bad_sentence(monkeypatch):
    """When the whole-passage attempts fail on one sentence only,
    that sentence alone is retried — the good sentences are kept,
    not thrown away. The stub returns the same bad output (a kept
    hard word) for all three whole attempts, then fixes just that
    sentence on the focused retry: 4 calls total, mode 'llm'."""
    monkeypatch.setenv("LLM_API_KEY", "fake-key-for-test")
    calls = {"n": 0}

    def _stub_chat(messages, temperature=0.0, max_tokens=1024):
        calls["n"] += 1
        prompt = messages[0]["content"]
        if "Simplify this one sentence" in prompt:
            assert "approximately" in prompt, prompt
            return "Water covers about 71 percent of the Earth."
        return ("Water covers approximately 71 percent of the "
                "Earth. The Sun heats the water.")

    monkeypatch.setattr("problem4_inclusive.simplify.llm.chat", _stub_chat)
    result = simplify("Water covers approximately 71 percent of the "
                      "Earth, and the Sun heats the water.", "7-9")
    assert calls["n"] == 4, calls
    assert result["mode"] == "llm", result["mode"]
    assert "approximately" not in result["simplified_text"]
    assert "71" in result["simplified_text"]


def test_sentence_level_retry_gives_up_and_falls_back(monkeypatch):
    """When the sentence-level retry cannot fix the failing
    sentence either (two focused tries, still a hard word), the
    honest rule-based fallback answers instead: 3 whole attempts
    + 2 sentence tries = 5 calls, mode 'rule-based-fallback',
    facts still preserved."""
    monkeypatch.setenv("LLM_API_KEY", "fake-key-for-test")
    calls = {"n": 0}

    def _stub_chat(messages, temperature=0.0, max_tokens=1024):
        calls["n"] += 1
        prompt = messages[0]["content"]
        if "Simplify this one sentence" in prompt:
            return "Water covers approximately 71 percent of the Earth."
        return ("Water covers approximately 71 percent of the "
                "Earth. The Sun heats the water.")

    monkeypatch.setattr("problem4_inclusive.simplify.llm.chat", _stub_chat)
    result = simplify("Water covers approximately 71 percent of the "
                      "Earth, and the Sun heats the water.", "7-9")
    assert calls["n"] == 5, calls
    assert result["mode"] == "rule-based-fallback", result["mode"]
    assert "71" in result["simplified_text"]


@pytest.mark.skipif(not llm.available(),
                    reason="needs LLM_API_KEY; fallback cannot test the LLM path")
def test_simplify_llm_mode():
    """With a real key, the LLM path labels itself 'llm' and keeps
    every fact. 1 LLM call."""
    text = (SAMPLES_4 / "numbers-moon-landing.txt").read_text().strip()
    result = simplify(text, "7-9")
    assert result["mode"] == "llm", result["mode"]
    for token in ("1969", "384,400"):
        assert token in result["simplified_text"], token


# --- LLM config resolution (no real API calls) -------------------------

_LLM_ENV_VARS = ("LLM_API_KEY", "OPENAI_API_KEY", "LLM_BASE_URL",
                 "LLM_MODEL")


@pytest.fixture
def _clean_llm_env(monkeypatch):
    """Start each config test with no LLM variables set at all."""
    for var in _LLM_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def test_llm_config_gemini_default(_clean_llm_env):
    """Only LLM_API_KEY set: the Gemini defaults, exactly as before —
    Gemini endpoint and gemini-3.5-flash-lite."""
    _clean_llm_env.setenv("LLM_API_KEY", "fake-gemini-key")
    config = llm.resolve_llm_config()
    assert config is not None
    assert config.api_key == "fake-gemini-key"
    assert config.base_url == (
        "https://generativelanguage.googleapis.com/v1beta/openai")
    assert config.model == "gemini-3.5-flash-lite"
    assert llm.available()
    assert llm.model_name() == "gemini-3.5-flash-lite"


def test_llm_config_gemini_model_override(_clean_llm_env):
    """LLM_API_KEY plus LLM_MODEL: Gemini endpoint, chosen model."""
    _clean_llm_env.setenv("LLM_API_KEY", "fake-gemini-key")
    _clean_llm_env.setenv("LLM_MODEL", "gemini-2.5-flash")
    config = llm.resolve_llm_config()
    assert config is not None
    assert config.base_url == (
        "https://generativelanguage.googleapis.com/v1beta/openai")
    assert config.model == "gemini-2.5-flash"


def test_llm_config_openai_key(_clean_llm_env):
    """Only OPENAI_API_KEY set: OpenAI's endpoint, gpt-4o-mini default."""
    _clean_llm_env.setenv("OPENAI_API_KEY", "fake-openai-key")
    config = llm.resolve_llm_config()
    assert config is not None
    assert config.api_key == "fake-openai-key"
    assert config.base_url == "https://api.openai.com/v1"
    assert config.model == "gpt-4o-mini"
    assert llm.available()


def test_llm_config_openai_key_with_model(_clean_llm_env):
    """OPENAI_API_KEY plus LLM_MODEL: OpenAI endpoint, chosen model."""
    _clean_llm_env.setenv("OPENAI_API_KEY", "fake-openai-key")
    _clean_llm_env.setenv("LLM_MODEL", "gpt-4o")
    config = llm.resolve_llm_config()
    assert config is not None
    assert config.base_url == "https://api.openai.com/v1"
    assert config.model == "gpt-4o"


def test_llm_config_openai_key_beats_gemini_key(_clean_llm_env):
    """Both keys set, no custom endpoint: the OpenAI key wins, per
    the resolution order (base URL, then OPENAI_API_KEY, then
    Gemini defaults)."""
    _clean_llm_env.setenv("LLM_API_KEY", "fake-gemini-key")
    _clean_llm_env.setenv("OPENAI_API_KEY", "fake-openai-key")
    config = llm.resolve_llm_config()
    assert config is not None
    assert config.api_key == "fake-openai-key"
    assert config.base_url == "https://api.openai.com/v1"
    assert config.model == "gpt-4o-mini"


def test_llm_config_custom_endpoint(_clean_llm_env):
    """Custom LLM_BASE_URL + LLM_MODEL + LLM_API_KEY: all three used
    as given, and LLM_API_KEY is the key."""
    _clean_llm_env.setenv("LLM_API_KEY", "fake-key")
    _clean_llm_env.setenv("LLM_BASE_URL", "https://proxy.example.com/v1/")
    _clean_llm_env.setenv("LLM_MODEL", "my-model")
    config = llm.resolve_llm_config()
    assert config is not None
    assert config.api_key == "fake-key"
    assert config.base_url == "https://proxy.example.com/v1"
    assert config.model == "my-model"


def test_llm_config_custom_endpoint_with_openai_key(_clean_llm_env):
    """Custom LLM_BASE_URL with only OPENAI_API_KEY set: the endpoint
    is used with the OpenAI key."""
    _clean_llm_env.setenv("OPENAI_API_KEY", "fake-openai-key")
    _clean_llm_env.setenv("LLM_BASE_URL", "https://proxy.example.com/v1")
    _clean_llm_env.setenv("LLM_MODEL", "my-model")
    config = llm.resolve_llm_config()
    assert config is not None
    assert config.api_key == "fake-openai-key"
    assert config.base_url == "https://proxy.example.com/v1"
    assert config.model == "my-model"


def test_llm_config_custom_endpoint_prefers_llm_key(_clean_llm_env):
    """Custom endpoint with both keys set: LLM_API_KEY is the key."""
    _clean_llm_env.setenv("LLM_API_KEY", "fake-gemini-key")
    _clean_llm_env.setenv("OPENAI_API_KEY", "fake-openai-key")
    _clean_llm_env.setenv("LLM_BASE_URL", "https://proxy.example.com/v1")
    config = llm.resolve_llm_config()
    assert config is not None
    assert config.api_key == "fake-gemini-key"
    assert config.base_url == "https://proxy.example.com/v1"


def test_llm_config_no_key_fallback(_clean_llm_env):
    """No key at all: no config, not available — callers stay in
    labelled fallback mode. A custom endpoint alone is not enough."""
    assert llm.resolve_llm_config() is None
    assert not llm.available()
    _clean_llm_env.setenv("LLM_BASE_URL", "https://proxy.example.com/v1")
    assert llm.resolve_llm_config() is None
    assert not llm.available()


def test_llm_config_placeholder_key_is_no_key(_clean_llm_env):
    """A shipped placeholder value (as in an unfilled .env copied
    from .env.example) does not count as a key, for either variable."""
    _clean_llm_env.setenv("LLM_API_KEY", "your_gemini_api_key_here")
    _clean_llm_env.setenv("OPENAI_API_KEY", "your_openai_api_key_here")
    assert llm.resolve_llm_config() is None
    assert not llm.available()


def test_llm_chat_uses_resolved_config(monkeypatch, _clean_llm_env):
    """chat() posts to the resolved endpoint with the resolved model
    and key — no real API call (httpx.post is stubbed)."""
    _clean_llm_env.setenv("OPENAI_API_KEY", "fake-openai-key")
    _clean_llm_env.setenv("LLM_MODEL", "gpt-4o")
    monkeypatch.setattr(llm, "_MIN_INTERVAL_S", 0.0)
    seen: dict = {}

    class _FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "short text."}}]}

    def _fake_post(url, headers, json, timeout):
        seen["url"] = url
        seen["headers"] = headers
        seen["json"] = json
        return _FakeResp()

    monkeypatch.setattr(llm.httpx, "post", _fake_post)
    out = llm.chat([{"role": "user", "content": "Simplify this."}])
    assert out == "short text."
    assert seen["url"] == "https://api.openai.com/v1/chat/completions"
    assert seen["headers"] == {"Authorization": "Bearer fake-openai-key"}
    assert seen["json"]["model"] == "gpt-4o"


def test_llm_chat_no_key_raises(monkeypatch, _clean_llm_env):
    """chat() with no key raises instead of calling anything."""
    monkeypatch.setattr(llm, "_MIN_INTERVAL_S", 0.0)
    with pytest.raises(RuntimeError, match="No LLM API key"):
        llm.chat([{"role": "user", "content": "Simplify this."}])


def test_llm_config_custom_endpoint_default_follows_llm_key(_clean_llm_env):
    """Custom endpoint + LLM_API_KEY, no LLM_MODEL -> the Gemini
    model is the default for a Gemini key."""
    _clean_llm_env.setenv("LLM_API_KEY", "fake-gemini-key")
    _clean_llm_env.setenv("LLM_BASE_URL", "https://proxy.example.com/v1/")
    config = llm.resolve_llm_config()
    assert config is not None
    assert config.base_url == "https://proxy.example.com/v1"
    assert config.model == "gemini-3.5-flash-lite"
    assert config.api_key == "fake-gemini-key"


def test_llm_config_custom_endpoint_default_follows_openai_key(_clean_llm_env):
    """Custom endpoint + only OPENAI_API_KEY, no LLM_MODEL -> the
    OpenAI model is the default for an OpenAI key."""
    _clean_llm_env.setenv("OPENAI_API_KEY", "fake-openai-key")
    _clean_llm_env.setenv("LLM_BASE_URL", "https://proxy.example.com/v1/")
    config = llm.resolve_llm_config()
    assert config is not None
    assert config.base_url == "https://proxy.example.com/v1"
    assert config.model == "gpt-4o-mini"
    assert config.api_key == "fake-openai-key"
