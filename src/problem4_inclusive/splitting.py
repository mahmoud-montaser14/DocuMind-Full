"""Problem 4 simplifier: sentence and fragment splitting.

Split out of ``simplify.py`` (Phase 2 refactor, 2026-12-09). Sentence
segmentation, fragment detection, and the long-sentence splitters —
moved whole, no behavior change. Lexicon tables live in ``lexicon``.
"""
from __future__ import annotations

import re
from .lexicon import (
    LONG_SENTENCE_WORDS,
    SIMPLE_WORDS,
    STOPWORDS,
    _AUXILIARIES,
    _CONJUNCTIONS,
    _COORD,
    _DESIRE_VERBS,
    _ED_EXCEPTIONS,
    _FUNCTION_WORDS,
    _ING_EXCEPTIONS,
    _INSERT_AFTER_VERB_OK,
    _IRREGULAR_PAST,
    _MONTHS,
    _NUMBER_RE,
    _PLACE_PREPS,
    _PPP_PAST,
    _PPP_RE,
    _PREPOSITIONS,
    _SUBJECT_PRONOUNS,
    _SUBORDINATING,
    _TIME_NOUNS,
    _TIME_PHRASES,
    _VERBS,
    _WORD_RE,
)


def _match_time_phrase(words: list[str]) -> int:
    """Length of the time phrase at the start of these words, or 0.
    "In <year>" ("In 1969") is a time phrase too. Words are matched
    lowercased and without trailing commas."""
    clean = [w.rstrip(",").lower() for w in words]
    for n in (3, 2, 1):
        if len(clean) >= n and tuple(clean[:n]) in _TIME_PHRASES:
            return n
    if (len(clean) >= 2 and clean[0] == "in"
            and re.fullmatch(r"\d{4}", clean[1])):
        return 2
    return 0


def _strip_trailing_time(words: list[str]) -> tuple[list[str], list[str]]:
    """Split off a trailing time phrase ("long ago", "in 1969",
    "the next day"), if the words end with one. Used by the
    rewrite splits: the time phrase stays with the first part
    ("Apollo 11 flew to the Moon in 1969."), it is never dropped
    and never moved into the new sentence."""
    for n in (3, 2, 1):
        if len(words) > n and _match_time_phrase(words[-n:]) == n:
            return words[:-n], words[-n:]
    return words, []


def _is_past_tense(word: str) -> bool:
    """Is this word a past-tense verb (not an auxiliary)?
    Auxiliaries are excluded: copying "were" into a singular
    subject would give "Neil Armstrong were...", which is wrong,
    so a compound-subject split must not copy one."""
    clean = word.rstrip(",").lower()
    if clean in _AUXILIARIES:
        return False
    if clean in _IRREGULAR_PAST:
        return True
    return (len(clean) > 4 and clean.endswith("ed")
            and clean not in _ED_EXCEPTIONS)


def split_sentences(text: str) -> list[str]:
    """Split on sentence-ending punctuation; keep the punctuation."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _replace_hard_words(sentence: str) -> str:
    """Replace dictionary hard words, keeping first-letter case."""

    def _repl(match: re.Match) -> str:
        word = match.group(0)
        simple = SIMPLE_WORDS.get(word.lower())
        if simple is None:
            return word
        if word[0].isupper():
            simple = simple[0].upper() + simple[1:]
        return simple

    return _WORD_RE.sub(_repl, sentence)


def _simplify_perfect_progressive(sentence: str) -> str:
    """Rewrite a past perfect progressive with its shorter perfect
    form, keeping the perfect aspect: "had been running" ->
    "had run", not "ran". Only verbs in _PPP_PAST are rewritten —
    an -ing verb with no entry keeps its longer form, because
    guessing a past form ("runned") would be worse."""

    def _repl(match: re.Match) -> str:
        entry = _PPP_PAST.get(match.group(2).lower())
        if entry is None:
            return match.group(0)
        return f"{match.group(1)} {entry[1]}"

    return _PPP_RE.sub(_repl, sentence)


def _is_content_word(word: str) -> bool:
    """A word a sentence may end on: not a short function word."""
    clean = word.strip(",.").lower()
    return len(clean) >= 3 and clean not in _FUNCTION_WORDS


def _is_verb_word(word: str) -> bool:
    """Is this word a verb (for the fragment check)? A word in the
    verb list, or a word ending in -ed / -ing that is not a known
    noun (morning, king). A word right after "to" is an infinitive
    ("to lift", "to come") and does NOT count — it has no subject."""
    clean = word.strip(",.!?").lower()
    if clean in _VERBS:
        return True
    if len(clean) > 4 and clean.endswith("ed") \
            and clean not in _ED_EXCEPTIONS:
        return True
    if len(clean) > 5 and clean.endswith("ing") \
            and clean not in _ING_EXCEPTIONS:
        return True
    return False


def _is_base_form_verb(word: str) -> bool:
    """Is this word a verb in its base form (not inflected)? A
    relative clause ending in a base-form verb ("that water") is
    dangling; one ending in an inflected verb ("that listened",
    "that flows", "that grew") is complete."""
    clean = word.rstrip(",.!?").lower()
    if clean in _IRREGULAR_PAST:
        return False
    if len(clean) > 3 and (clean.endswith("s") or clean.endswith("ed")
                           or clean.endswith("ing")):
        return False
    return _is_verb_word(word)


def _has_verb(sentence: str) -> bool:
    """Does the sentence contain a finite verb? Infinitives ("to
    lift", "to come") do not count."""
    words = sentence.replace(".", " ").replace(",", " ").split()
    for i, word in enumerate(words):
        if i > 0 and words[i - 1].lower().rstrip(",") == "to":
            continue
        if _is_verb_word(word):
            return True
    return False


def _starts_with_verb(sentence: str) -> bool:
    """Does the sentence start with a verb ("Was built...", "Makes
    ...")? Used by the repair pass: such a sentence is the
    continuation of the fragment before it."""
    words = sentence.split()
    return bool(words) and _is_verb_word(words[0])


def _fragment_reason(sentence: str) -> str | None:
    """Why this sentence is a fragment, or None if it reads as a
    sentence. A heuristic, documented as one: it catches the
    fragments the splitter can still produce (a clause packed
    alone), not every ungrammatical sentence. The split stage is
    what prevents most fragments; this is the safety net."""
    words = sentence.split()
    # A 1-word sentence is always a fragment. A 2-word sentence is
    # one too, unless it is a complete subject + verb ("She
    # waited.", "Cats sleep."). "Waited patiently." has a verb but
    # no subject, so it stays a fragment — and a 2-word phrase with
    # no verb ("Rivers and lakes.") is caught by the no-verb rule
    # below anyway.
    if len(words) <= 2:
        if len(words) == 1:
            return "1-2 words"
        first_word = words[0].rstrip(",.!?").lower()
        is_subject = (first_word in _SUBJECT_PRONOUNS
                      or first_word in ("the", "a")
                      or (words[0][0].isupper()
                          and not _is_verb_word(words[0])))
        if not (is_subject and _has_verb(sentence)):
            return "1-2 words"
    first = words[0].rstrip(",").lower()
    # A sentence starting with a subordinating conjunction and no
    # comma is a fragment only when it is SHORT — a subordinate
    # clause alone ("When the clouds grow heavy.", 5 words). A
    # longer sentence starting with one almost always contains a
    # main clause ("After a long time the cat crept forward.", 8
    # words, complete), and the old limit of 8 wrongly rejected
    # exactly that in a live run.
    if (first in _SUBORDINATING and ", " not in sentence
            and len(words) <= 5):
        return "starts with a subordinating conjunction"
    if not _has_verb(sentence):
        return "no verb"
    # A short sentence starting with a preposition and no comma is
    # a phrase, not a sentence ("To the Moon covers 384,400
    # kilometres.", "Onto her lap and fell asleep."). The word
    # limit matters: "At last the cat climbed onto her lap and fell
    # asleep." also starts with a preposition, but it has a subject
    # and a verb, so it is a sentence.
    if (first in _PREPOSITIONS and ", " not in sentence
            and len(words) <= 6):
        return "starts with a preposition"
    # A sentence ending in a relative pronoun plus a bare verb
    # ("The water cycle is the trip that water.") is a fragment:
    # the relative clause has no verb with an object and no
    # completion. A base-form verb ("water", "plant") is the tell
    # — a complete relative clause ends in an inflected verb
    # ("that listened", "that grew", "that flows"). "I know that
    # water." is not this: "that" there follows a verb ("know"),
    # so it is a demonstrative, not a relative pronoun.
    if len(words) >= 3:
        last = words[-1].rstrip(",.!?").lower()
        prev = words[-2].rstrip(",.!?").lower()
        before_prev = words[-3].rstrip(",.!?").lower()
        if (prev in ("that", "which", "who")
                and _is_base_form_verb(last)
                and not _is_verb_word(before_prev)):
            return "dangling relative clause"
    return None


def _has_finite_verb(words: list[str]) -> bool:
    """Do these words contain a finite verb? An infinitive ("to
    lift", "to sniff") does not count — "sledges to lift the heavy
    stone blocks" has no finite verb, so splitting before it would
    make a fragment."""
    for i, word in enumerate(words):
        if i > 0 and words[i - 1].lower().rstrip(",") == "to":
            continue
        if _is_verb_word(word):
            return True
    return False


def _conjunction_split_ok(before: list[str], after: list[str]) -> bool:
    """Is this conjunction a safe place to split a clause? A split
    is safe only when: both sides have at least 3 words (a leading
    coordinating conjunction does not count), the part before ends
    on a content word, it is not a repeated-word idiom ("again and
    again"), the part after does not start with a verb, the part
    after contains a finite verb (else the split makes a verbless
    fragment — "sledges to lift the heavy stone blocks"), it does
    not split a name, and the part before does not start with a
    subordinating conjunction (it would be a dependent clause on
    its own — "when the clouds grow heavy" is not a sentence).
    A verb after the conjunction shares the subject with the part
    before it ("Armstrong stepped out first and said the Moon"),
    so this function says no — that case is split by
    _shared_subject_split instead, which repeats the subject
    ("Armstrong said the Moon...") rather than dropping it."""
    b = list(before)
    while b and b[0].rstrip(",").lower() in _COORD:
        b.pop(0)
    if len(b) < 3 or len(after) < 3:
        return False
    if not _is_content_word(b[-1]):
        return False
    if b[-1].rstrip(",").lower() == after[0].rstrip(",").lower():
        return False
    if _is_verb_word(after[0]):
        return False
    if not _has_finite_verb(after):
        return False
    if b[-1][0].isupper() and after[0][0].isupper():
        return False
    if b and b[0].rstrip(",").lower() in _SUBORDINATING:
        return False
    return True


def _first_verb_index(words: list[str],
                      skip_auxiliaries: bool = False,
                      start: int = 0) -> int | None:
    """Index of the first verb in these words, or None. A word
    after "to" is an infinitive and never counts. Auxiliaries are
    skipped only when asked: for the subject of a clause ("The cat
    was cold" -> subject "The cat") the copula "was" counts; for
    the verb to insert a head noun after ("she had put the milk")
    it does not — the main verb is "put". ``start`` skips the
    subject: in an object relative clause ("water makes...") the
    first word is the subject, so the verb is searched from index
    1 — a verb word at index 0 there is the subject, not the
    verb."""
    for i in range(start, len(words)):
        word = words[i]
        if i > 0 and words[i - 1].rstrip(",").lower() == "to":
            continue
        clean = word.rstrip(",").lower()
        if skip_auxiliaries and clean in _AUXILIARIES:
            continue
        if _is_verb_word(word):
            return i
    return None


def _subject_phrase(words: list[str]) -> list[str] | None:
    """The subject of a clause: the words before its first verb.
    Returns None unless it is 1-3 words, contains no conjunction,
    and starts with a capitalised word, "the"/"a", a pronoun, or a
    possessive ("her mother") — so "High in the sky, the mist cools" (subject buried after an
    adverbial) is never misread as having the subject "High in
    the sky", and "In 1969, Apollo 11 flew" is never read as
    "In 1969, Apollo 11"."""
    verb_i = _first_verb_index(words)
    if verb_i is None:
        return None
    subject = [w.rstrip(",") for w in words[:verb_i]]
    if not (1 <= len(subject) <= 3):
        return None
    if any(w.lower() in _CONJUNCTIONS for w in subject):
        return None
    first = subject[0]
    if not (first[0].isupper() or first.lower() in ("the", "a")
            or first.lower() in _SUBJECT_PRONOUNS
            or first.lower() in ("her", "his", "their", "my", "our",
                                 "your")):
        return None
    return subject


def _clause_subject(words: list[str]) -> list[str] | None:
    """The subject of a clause: the words before its first finite
    verb. Returns None unless it is 1-5 words, starts with a
    capitalised word, "the"/"a", or a pronoun, and contains no
    subordinating conjunction and no leading preposition — so
    "After a long time the cat crept" (subject buried after an
    adverbial) is never misread, and "In 1969, Apollo 11 flew"
    is never read as "In 1969, Apollo 11". Used by the
    purpose-infinitive split, which repeats the subject. (The
    shared-subject split uses the stricter _subject_phrase above:
    1-3 words and no conjunction at all.)"""
    verb_i = _first_verb_index(words)
    if verb_i is None:
        return None
    subject = [w.rstrip(",") for w in words[:verb_i]]
    if not (1 <= len(subject) <= 5):
        return None
    if any(w.lower() in _SUBORDINATING for w in subject):
        return None
    if subject[0].rstrip(",").lower() in _PREPOSITIONS:
        return None
    first = subject[0]
    if not (first[0].isupper() or first.lower() in ("the", "a")
            or first.lower() in _SUBJECT_PRONOUNS
            or first.lower() in ("her", "his", "their", "my", "our",
                                 "your")):
        return None
    return subject


def _pp_head_noun(before: list[str]) -> str | None:
    """The head noun of the object before a prepositional phrase:
    the last content noun, except "X of Y" gives X ("pyramids of
    stone" -> "pyramids"). Returns None if no noun is found. A
    word that is a verb ("water" is a verb as well as a noun) is
    skipped as a head — the split that calls this also skips a
    preposition whose word before it is a verb, so the two guards
    agree."""
    words = [w.rstrip(",") for w in before]
    for idx in range(len(words) - 1, -1, -1):
        w = words[idx]
        if _is_verb_word(w) or w.lower() in STOPWORDS or w[0].isdigit():
            continue
        if idx >= 2 and words[idx - 1].lower() == "of":
            head = words[idx - 2]
            if (not _is_verb_word(head) and head.lower() not in STOPWORDS
                    and not head[0].isdigit()):
                return head
        return w
    return None


def _shared_subject_split(words: list[str]) -> tuple[list[str], list[str]] | None:
    """Split a clause at a coordinating conjunction that joins two
    verb phrases with one shared subject: "Armstrong stepped out
    first and said the Moon..." -> "Armstrong stepped out first."
    + "Armstrong said the Moon...". The subject is repeated in the
    second part — repeating a name is safe, dropping it would make
    a fragment ("Said the Moon."). Returns None unless the part
    before the conjunction has a short, explicit subject (see
    _subject_phrase), the part after starts with a finite verb,
    and both parts have at least 3 words."""
    for i, word in enumerate(words):
        if word.rstrip(",").lower() not in _COORD:
            continue
        before, after = words[:i], words[i + 1:]
        if len(before) < 3 or len(after) < 3:
            continue
        if not _is_content_word(before[-1]):
            continue
        if before[-1].rstrip(",").lower() == after[0].rstrip(",").lower():
            continue
        if before and before[0].rstrip(",").lower() in _SUBORDINATING:
            continue
        if not _is_verb_word(after[0]):
            continue
        if not _has_finite_verb(after):
            continue
        subject = _subject_phrase(before)
        if subject is None:
            continue
        return before, subject + after
    return None


def _relative_split(words: list[str]) -> tuple[list[str], list[str]] | None:
    """Split a clause at a relative clause: "the trip that water
    makes again and again" -> "The water cycle is the trip." +
    "Water makes the trip again and again around our planet.";
    "the rivers that flow back" -> "The rain feeds the rivers." +
    "The rivers flow back to the very big oceans."; "the milk she
    had put in a blue bowl" (no "that") -> "...to sniff the milk."
    + "She had put the milk in a blue bowl.". The head noun is
    repeated in the second part — as the subject ("The rivers
    flow...") when the clause starts with a verb, or as the object
    ("Water makes the trip...") when the clause has its own
    subject. Returns None unless the head is a content noun (not a
    verb — "He said that the Moon..." must not split), both parts
    are complete clauses, and the second part can be built without
    guessing: the verb after which the head noun goes must be
    followed by an adverb, a preposition, or nothing — if a noun
    follows it, the clause already has an object."""
    split_i = None
    head = None
    for i, word in enumerate(words):
        clean = word.rstrip(",").lower()
        if (clean == "that" and i > 0
                and _is_content_word(words[i - 1])
                and not _is_verb_word(words[i - 1])):
            split_i, head = i, words[i - 1].rstrip(",")
            break
        if (clean in _SUBJECT_PRONOUNS and i > 0
                and _is_content_word(words[i - 1])
                and not _is_verb_word(words[i - 1])):
            split_i, head = i, words[i - 1].rstrip(",")
            break
    if split_i is None:
        return None
    is_that = words[split_i].rstrip(",").lower() == "that"
    head_part = words[:split_i]
    clause = words[split_i + 1:] if is_that else words[split_i:]
    if len(head_part) < 3 or len(clause) < 2:
        return None
    if not _has_finite_verb(head_part):
        return None
    # Subject relative: the clause starts with a verb — the head
    # noun is its subject. Two shapes: an auxiliary ("has gone",
    # "was made") or a verb followed by a non-verb ("flow back",
    # "grew near"). A verb followed by another verb ("water
    # makes") is NOT this — "water" is the subject and "makes" is
    # the verb, so that case falls through to the object relative
    # below. ("Water" is a verb as well as a noun, so the first
    # word alone cannot tell the two apart; the word after it
    # can.)
    first = clause[0].rstrip(",").lower()
    if (first in _AUXILIARIES
            or (_is_verb_word(clause[0])
                and (len(clause) < 2 or not _is_verb_word(clause[1])))):
        if not _has_finite_verb(clause):
            return None
        second = (["The", head] if not head[0].isupper() else [head]) + clause
        return head_part, second
    # Object relative: the clause has its own subject — find its
    # main verb (starting after the subject: the subject is
    # clause[0], so a verb word there is the subject, not the
    # verb — "water makes") and put "the <head>" after it.
    verb_i = _first_verb_index(clause, skip_auxiliaries=True, start=1)
    if verb_i is None:
        return None
    after_verb = clause[verb_i + 1:]
    if after_verb and after_verb[0].rstrip(",").lower() not in _INSERT_AFTER_VERB_OK:
        return None
    head_words = ["the", head] if not head[0].isupper() else [head]
    second = (clause[:verb_i + 1] + head_words + after_verb)
    return head_part, second


def _split_trailing_date(words: list[str]) -> tuple[list[str], list[str]]:
    """Split off a trailing date/time phrase ("on 20 July 1969",
    "in 1969", "the next day", "long ago"), if the words end with
    one. The date phrase is never dropped by the ellipsis rule —
    a child reading the second sentence alone must still see
    when it happened."""
    if len(words) >= 4:
        tail = words[-4:]
        if (tail[0].rstrip(",").lower() == "on"
                and tail[1].rstrip(",").isdigit()
                and tail[2].rstrip(",").lower() in _MONTHS
                and re.fullmatch(r"\d{4}", tail[3].rstrip(","))):
            return words[:-4], tail
    for n in (3, 2, 1):
        if len(words) > n and _match_time_phrase(words[-n:]) == n:
            return words[:-n], words[-n:]
    return words, []


def _ellipsis_second(a: list[str], b: list[str]) -> list[str] | None:
    """Ellipsis form of the second half of a compound-subject
    split: "Buzz Aldrin landed on the Moon on 20 July 1969." ->
    "Buzz Aldrin did too, on 20 July 1969.". Only when the two
    halves share the whole verb phrase, the dropped part has no
    number outside its trailing date phrase (a date is never
    dropped; any other number would be), and no purpose infinitive
    ("to start ..." — "did too" would be unclear about what was
    wanted). The antecedent is the immediately preceding sentence,
    so "did too" is recoverable — and the date stays in the
    sentence, so a child reading it alone still knows when."""
    i = 0
    while (i < len(a) and i < len(b)
           and a[-1 - i].rstrip(",").lower()
           == b[-1 - i].rstrip(",").lower()):
        i += 1
    if i == 0 or i >= len(b):
        return None
    rest = b[len(b) - i:]
    subject2 = b[:len(b) - i]
    if not subject2 or not _has_finite_verb(rest):
        return None
    core, date = _split_trailing_date(rest)
    if not core:
        return None
    if _NUMBER_RE.search(" ".join(core)):
        return None
    for j, word in enumerate(core):
        if (word.rstrip(",").lower() == "to" and j + 1 < len(core)
                and _is_verb_word(core[j + 1])):
            return None
    if date:
        return subject2 + ["did", "too,"] + date
    return subject2 + ["did", "too"]


def _compound_subject_split(words: list[str]) -> tuple[list[str], list[str]] | None:
    """Split a clause at "and" joining two subjects that share one
    past-tense verb phrase: "Neil Armstrong and Buzz Aldrin landed
    on the Moon on 20 July 1969." -> "Neil Armstrong landed ..."
    + "Buzz Aldrin landed ...". Only past tense — the verb form is
    the same for one subject or two ("landed"), while a
    present-tense verb would need agreement ("shine" -> "shines")
    and an auxiliary would too ("was" -> "were"). Both subjects
    must be 1-2 capitalised words: "Sara and her mother" does not
    split that way — "her" is not a name. A second subject that is
    a possessive plus a noun ("her mother", "his brother") splits
    too, but only when the clause is over 12 words: it is a last
    resort for a long sentence, not a reason to split a good
    11-12 word sentence ("Sara and her mother went back to the
    park the next day." stays whole)."""
    if len(words) <= 1:
        return None
    for i, word in enumerate(words):
        if word.rstrip(",").lower() != "and":
            continue
        before = list(words[:i])
        while before and before[0].rstrip(",").lower() in _COORD:
            before.pop(0)
        if not (1 <= len(before) <= 2):
            continue
        if not all(w[0].isupper() for w in before):
            continue
        if _has_finite_verb(before):
            continue
        after = words[i + 1:]
        if len(after) < 3:
            continue
        name_len = 0
        for j in range(min(2, len(after))):
            if after[j][0].isupper():
                name_len = j + 1
            else:
                break
        if name_len == 0:
            # A possessive plus a noun ("her mother"): only for a
            # clause over 12 words, and only with a past verb.
            if (len(words) > LONG_SENTENCE_WORDS
                    and len(after) >= 3
                    and after[0].rstrip(",").lower() in (
                        "her", "his", "their", "my", "our", "your")
                    and not _is_verb_word(after[1])
                    and after[1].rstrip(",").lower() not in STOPWORDS
                    and not after[1][0].isdigit()):
                name_len = 2
            else:
                continue
        if name_len >= len(after):
            continue
        verb = after[name_len].rstrip(",")
        if not _is_past_tense(verb):
            continue
        rest = after[name_len:]
        return before + rest, after[:name_len] + rest
    return None


def _with_on_board_split(words: list[str]) -> tuple[list[str], list[str]] | None:
    """Split a clause at "with <group> on board": "Apollo 11 flew
    to the Moon with 3 astronauts on board." -> "Apollo 11 flew to
    the Moon." + "3 astronauts were on board.". Only this shape —
    a general "with" split would guess the wrong head ("a poster
    with a phone number on the school gate" is the poster, not the
    number). The group agrees in number: "3 astronauts" -> "were",
    "one astronaut" -> "was". A trailing time phrase ("in 1969")
    stays with the first part."""
    core, time = _strip_trailing_time(words)
    for i, word in enumerate(core):
        if word.rstrip(",").lower() != "with":
            continue
        on_i = None
        for j in range(i + 1, len(core) - 1):
            if (core[j].rstrip(",").lower() == "on"
                    and core[j + 1].rstrip(",").lower() == "board"):
                on_i = j
                break
        if on_i is None or on_i + 2 != len(core):
            continue
        group = core[i + 1:on_i]
        if not group or _has_finite_verb(group):
            continue
        before = core[:i]
        if len(before) < 3 or not _has_finite_verb(before):
            continue
        first_word = group[0].rstrip(",").lower()
        plural = (first_word.isdigit() and int(first_word) != 1) or (
            len(group) > 1 and group[-1].rstrip(",").lower().endswith("s"))
        verb = "were" if plural else "was"
        return before + time, group + [verb, "on", "board"]
    return None


def _trailing_place_pp_split(words: list[str]) -> tuple[list[str], list[str]] | None:
    """Split a clause at a trailing prepositional phrase of place:
    "Sara found a small grey cat under the old bench in the park."
    -> "Sara found a small grey cat." + "The cat was under the old
    bench in the park.". The head noun is the last noun before the
    preposition — with "X of Y" ("pyramids of stone") the head is
    X, not Y. "was"/"were" agree with the head. A trailing time
    phrase ("long ago") stays with the first part. Skipped when the
    phrase is a date ("on 24 July 1969" — the word after the
    preposition is a number), when the head is a time word ("8 days
    in space" — the head would be "days"), and when the part before
    contains "with" (the attachment is ambiguous: "a poster with a
    phone number on the school gate" is the poster, not the
    number)."""
    core, time = _strip_trailing_time(words)
    for i, word in enumerate(core):
        prep = word.rstrip(",").lower()
        if prep not in _PLACE_PREPS or i == 0:
            continue
        pp = core[i:]
        if len(pp) < 3:
            continue
        nxt = pp[1].rstrip(",").lower() if len(pp) > 1 else ""
        if nxt and (nxt[0].isdigit() or nxt in (
                "january", "february", "march", "april", "may", "june",
                "july", "august", "september", "october", "november",
                "december")):
            continue
        before = core[:i]
        if len(before) < 3 or not _has_finite_verb(before):
            continue
        if any(w.rstrip(",").lower() == "with" for w in before):
            continue
        if _is_verb_word(before[-1]):
            continue
        head = _pp_head_noun(before)
        if head is None or head[0].isupper():
            continue
        if head.lower() in _TIME_NOUNS:
            continue
        plural = (len(head) > 3 and head.lower().endswith("s")
                  and not head.lower().endswith("ss"))
        verb = "were" if plural else "was"
        return before + time, ["The", head, verb] + pp
    return None


def _trailing_after_split(words: list[str]) -> tuple[list[str], list[str]] | None:
    """Split a clause at a trailing "after"/"before" phrase: "They
    returned to Earth on 24 July 1969 after 8 days in space." ->
    "They returned to Earth on 24 July 1969." + "It was after 8
    days in space.". The second sentence keeps the whole phrase
    with a dummy subject, so nothing is lost — "after" is not
    dropped the way a conjunction is. "Because" is not split this
    way: dropping it would lose the reason. The "after"/"before"
    must be trailing (its phrase runs to the end of the clause)
    and the part before it must be a complete clause."""
    for i, word in enumerate(words):
        if word.rstrip(",").lower() not in ("after", "before"):
            continue
        if i == 0:
            continue
        before = list(words[:i])
        while before and before[0].rstrip(",").lower() in _COORD:
            before.pop(0)
        if len(before) < 3 or not _has_finite_verb(before):
            continue
        after_phrase = words[i:]
        if len(after_phrase) < 2:
            continue
        return before, ["It", "was", word.rstrip(",")] + after_phrase[1:]
    return None


def _purpose_infinitive_split(words: list[str]) -> tuple[list[str], list[str]] | None:
    """Split a clause at a trailing purpose infinitive: "Sara and
    her mother went back to the park to start the search for the
    cat's home." -> "Sara and her mother went back to the park."
    + "Sara and her mother wanted to start the search for the
    cat's home.". The subject is repeated (never guessed as a
    pronoun), and "wanted to" keeps the purpose: they went back
    in order to start the search. The main verb must be a content
    verb — "It was hard for Sara to stay still." does not split:
    "was" is a copula, and "It wanted to stay still." would be
    nonsense. A trailing time phrase ("the next day") stays with
    the first part."""
    core, time = _strip_trailing_time(words)
    for i, word in enumerate(core):
        if word.rstrip(",").lower() != "to":
            continue
        if i == 0 or i + 1 >= len(core):
            continue
        if core[i - 1].rstrip(",").lower() == "for":
            continue
        verb = core[i + 1].rstrip(",").lower()
        if verb in _AUXILIARIES or verb == "be" \
                or not _is_verb_word(core[i + 1]):
            continue
        infinitive = core[i:]
        if len(infinitive) < 3:
            continue
        before = list(core[:i])
        while before and before[0].rstrip(",").lower() in _COORD:
            before.pop(0)
        if len(before) < 3:
            continue
        main_verb_i = _first_verb_index(before, skip_auxiliaries=True)
        if main_verb_i is None:
            continue
        if before[main_verb_i].rstrip(",").lower() in _DESIRE_VERBS:
            continue
        subject = _clause_subject(before)
        if subject is None:
            continue
        return before + time, subject + ["wanted", "to"] + core[i + 1:]
    return None


def _split_clause(words: list[str], max_words: int) -> list[list[str]]:
    """Split one comma-clause, if a safe split exists. The
    conjunction nearest the middle is tried first, then each part
    is split again if it is still too long. If no conjunction
    qualifies, a shared-subject split is tried ("Armstrong stepped
    out first and said the Moon..." -> two sentences with the
    subject repeated), then a relative-clause split ("the trip that
    water makes..." -> "The water cycle is the trip." + "Water
    makes the trip..."). If none qualifies, the clause stays whole
    — a long grammatical sentence beats two fragments. The
    conjunction word itself is dropped: each part stands on its
    own."""
    if len(words) <= max_words:
        return [words]
    best = None
    for i, word in enumerate(words):
        if word.rstrip(",").lower() not in _CONJUNCTIONS:
            continue
        if not _conjunction_split_ok(words[:i], words[i + 1:]):
            continue
        dist = abs(i - len(words) / 2)
        if best is None or dist < best[0]:
            best = (dist, i)
    if best is not None:
        i = best[1]
        return (_split_clause(words[:i], max_words)
                + _split_clause(words[i + 1:], max_words))
    shared = _shared_subject_split(words)
    if shared is not None:
        a, b = shared
        return _split_clause(a, max_words) + _split_clause(b, max_words)
    relative = _relative_split(words)
    if relative is not None:
        a, b = relative
        return _split_clause(a, max_words) + _split_clause(b, max_words)
    compound = _compound_subject_split(words)
    if compound is not None:
        a, b = compound
        a_pieces = _split_clause(a, max_words)
        b_pieces = _split_clause(b, max_words)
        # Controlled ellipsis: when both halves stay whole, the
        # second half may say "did too" instead of repeating the
        # whole verb phrase — its antecedent is the immediately
        # preceding sentence, and the date is kept (see
        # _ellipsis_second). When either half splits further, the
        # antecedent is no longer the sentence right before it, so
        # the full repetition stays.
        if len(a_pieces) == 1 and len(b_pieces) == 1:
            ell = _ellipsis_second(a, b)
            if ell is not None:
                b_pieces = [ell]
        return a_pieces + b_pieces
    on_board = _with_on_board_split(words)
    if on_board is not None:
        a, b = on_board
        return _split_clause(a, max_words) + _split_clause(b, max_words)
    place = _trailing_place_pp_split(words)
    if place is not None:
        a, b = place
        return _split_clause(a, max_words) + _split_clause(b, max_words)
    after = _trailing_after_split(words)
    if after is not None:
        a, b = after
        return _split_clause(a, max_words) + _split_clause(b, max_words)
    purpose = _purpose_infinitive_split(words)
    if purpose is not None:
        a, b = purpose
        return _split_clause(a, max_words) + _split_clause(b, max_words)
    return [words]


def _is_dependent(words: list[str]) -> bool:
    """Does this clause start with a subordinating conjunction
    (after a leading "and"/"but"/"so")? Such a clause is dependent
    — it must join the clause after it, never stand alone."""
    w = list(words)
    while w and w[0].rstrip(",").lower() in _COORD:
        w.pop(0)
    return bool(w) and w[0].rstrip(",").lower() in _SUBORDINATING


def _join_sentences(a: str, b: str, names: set[str]) -> str:
    """Join two sentences with a comma, lowercasing the first word
    of the second unless it is a name or "I"."""
    a = a.strip().rstrip(".!?")
    b = b.strip().rstrip(".!?")
    first, _, rest = b.partition(" ")
    if first.rstrip(".") not in names and first != "I":
        first = first[0].lower() + first[1:]
    return a + ", " + first + (" " + rest if rest else "") + "."


def _repair_fragments(sentences: list[str], names: set[str]) -> list[str]:
    """Merge any fragment sentence into a neighbour, so the output
    never reads as fragments. A fragment that introduces the next
    sentence (it starts with a subordinating conjunction, or the
    next sentence starts with a verb — the fragment is its subject)
    merges forward; any other fragment merges into the previous
    sentence. Merging wins over the word-count target: grammar
    beats shortness. Runs until no fragment remains or nothing
    changes (at most 3 passes)."""
    sentences = list(sentences)
    for _pass in range(3):
        if not any(_fragment_reason(s) for s in sentences):
            break
        out: list[str] = []
        i = 0
        while i < len(sentences):
            s = sentences[i]
            if _fragment_reason(s) is None:
                out.append(s)
                i += 1
                continue
            first = s.split()[0].rstrip(",").lower() if s.split() else ""
            nxt = sentences[i + 1] if i + 1 < len(sentences) else None
            forward = (first in _SUBORDINATING
                       or (nxt is not None and _starts_with_verb(nxt)))
            if forward and nxt is not None:
                out.append(_join_sentences(s, nxt, names))
                i += 2
            elif out:
                out[-1] = _join_sentences(out[-1], s, names)
                i += 1
            elif nxt is not None:
                out.append(_join_sentences(s, nxt, names))
                i += 2
            else:
                out.append(s)
                i += 1
        sentences = out
    return sentences


def _finish_sentence(text: str) -> str:
    """Drop a leading coordinating conjunction ("And ...", "So ..."),
    capitalise the first word, end with a full stop. A leading
    subordinating conjunction ("When ...", "After ...") is kept:
    dropping it would turn a dependent clause into a different
    sentence."""
    words = text.strip().rstrip(".!?").split()
    while len(words) > 1 and words[0].rstrip(",").lower() in _COORD:
        words.pop(0)
    if not words:
        return text.strip()
    out = " ".join(words)
    return out[0].upper() + out[1:] + "."


def _move_time_adverbial(sentence: str, max_words: int) -> str | None:
    """Move a leading time phrase to the end of its clause: "Long
    ago, the people built huge pyramids." -> "The people built huge
    pyramids long ago.". Only when the sentence is over the target,
    starts with a time phrase followed by a comma, and the clause
    after it is complete (it starts with a subject and has a finite
    verb). Moving the phrase lets the clause split on its own — a
    leading time phrase otherwise joins the clause after it and the
    two together stay over the target. Returns the rewritten
    sentence, or None."""
    words = sentence.strip().split()
    if len(words) <= max_words:
        return None
    segments: list[list[str]] = []
    current: list[str] = []
    for w in words:
        current.append(w.rstrip(","))
        if w.endswith(","):
            segments.append(current)
            current = []
    if current:
        segments.append(current)
    if len(segments) < 2:
        return None
    phrase_len = _match_time_phrase(segments[0])
    if phrase_len == 0 or phrase_len != len(segments[0]):
        return None
    clause = segments[1]
    if len(clause) < 3 or not _has_finite_verb(clause):
        return None
    first = clause[0].lower()
    if not (clause[0][0].isupper() or first in ("the", "a")
            or first in _SUBJECT_PRONOUNS):
        return None
    phrase = segments[0]
    phrase = [phrase[0].lower()] + phrase[1:]
    new_first = clause + phrase
    out = ", ".join([" ".join(new_first)]
                    + [" ".join(s) for s in segments[2:]])
    return out


def _split_appositive(sentence: str, max_words: int) -> list[str] | None:
    """Split a sentence at an appositive: "The largest one, the
    Great Pyramid of Giza, was built for King Khufu around 2560
    BC." -> "The largest one was built for King Khufu around 2560
    BC." + "It was the Great Pyramid of Giza.". The appositive
    names the subject, so the second sentence says so with a dummy
    subject ("It was ...") and the first keeps the verb. Only when
    the sentence is over the target and has exactly this shape: a
    short subject, a noun phrase with no verb, and a clause
    starting with a verb. A sentence whose middle part has a verb
    ("High in the sky, the mist cools...") is not an appositive
    and never splits."""
    words = sentence.strip().split()
    if len(words) <= max_words:
        return None
    parts = [p.strip() for p in sentence.strip().rstrip(".!?").split(", ")]
    if len(parts) != 3:
        return None
    first, appositive, rest = parts
    first_words = first.split()
    if not (1 <= len(first_words) <= 4):
        return None
    if _has_finite_verb(first_words):
        return None
    if not (first_words[0][0].isupper()
            or first_words[0].lower() in ("the", "a")
            or first_words[0].lower() in _SUBJECT_PRONOUNS):
        return None
    app_words = appositive.split()
    if not (2 <= len(app_words) <= 6):
        return None
    if _has_finite_verb(app_words):
        return None
    if not (app_words[0].lower() in ("the", "a", "an")
            or app_words[0][0].isupper()):
        return None
    rest_words = rest.split()
    if len(rest_words) < 3 or not _is_verb_word(rest_words[0]):
        return None
    if not _has_finite_verb(rest_words):
        return None
    return [first + " " + rest, "It was " + appositive]


def _split_subordinator(sentence: str, max_words: int) -> list[str] | None:
    """Split a sentence that starts with a time subordinating
    conjunction ("When the clouds grow heavy, the water falls back
    to Earth as rain.") into two sentences by dropping the
    conjunction: "The clouds grow heavy." + "The water falls back
    to Earth as rain.". Only when the sentence is over the target,
    the part before the first comma is a complete clause (subject
    + finite verb) once the conjunction is dropped, and the part
    after it is a complete clause too. "Because" is not split —
    dropping it would lose the reason, not just the timing."""
    words = sentence.strip().split()
    if len(words) <= max_words:
        return None
    first = words[0].rstrip(",").lower()
    if first not in {"when", "while", "after", "before"}:
        return None
    comma_i = None
    for i, word in enumerate(words):
        if word.endswith(","):
            comma_i = i
            break
    if comma_i is None:
        return None
    sub = [w.rstrip(",") for w in words[1:comma_i + 1]]
    main = [w.rstrip(",") for w in words[comma_i + 1:]]
    if len(sub) < 3 or len(main) < 3:
        return None
    if not _has_finite_verb(sub) or not _has_finite_verb(main):
        return None
    if main[0].rstrip(",").lower() in _SUBORDINATING:
        return None
    return (_split_long_sentence(" ".join(sub), max_words)
            + _split_long_sentence(" ".join(main), max_words))


def _split_long_sentence(sentence: str, max_words: int) -> list[str]:
    """Split one sentence into sentences of at most ``max_words``.

    Only safe breaks are used: commas, and guarded conjunctions
    (see _conjunction_split_ok). A clause with no safe break stays
    whole, even if it is over the target — the old code cut such a
    clause at an arbitrary word boundary ("The water cycle is the
    trip that water." / "Makes again and again around our
    planet."), which is how the fragments were made. A comma
    inside a number such as 384,400 is one word, so it never
    breaks there. Pieces from a conjunction split stand alone
    (joining two independent clauses with a comma would be a comma
    splice); comma-clauses are packed together, joined with ", ",
    up to the target — except a dependent clause (one starting
    with a subordinating conjunction), which always joins the
    clause after it, even over the target.
    """
    clean = sentence.strip().rstrip(".!?").strip()
    words = clean.split()
    if len(words) <= max_words:
        return [_finish_sentence(clean)]
    # A sentence starting with a time phrase ("Long ago, ...",
    # "In 1969, ...") is rewritten by moving the phrase to the end
    # of its clause, before the comma-clause logic sees it — the
    # packer would otherwise keep the phrase joined to the clause
    # after it, because a leading fragment is never emitted alone.
    moved = _move_time_adverbial(clean, max_words)
    if moved is not None:
        return _split_long_sentence(moved, max_words)
    # A sentence starting with a time subordinating conjunction
    # ("When the clouds grow heavy, ...") is split by dropping the
    # conjunction, before the comma-clause logic sees it — the
    # packer would otherwise keep the two clauses joined, because
    # a dependent clause must never stand alone with "when" in it.
    sub_split = _split_subordinator(clean, max_words)
    if sub_split is not None:
        return sub_split
    # Clauses: a new clause starts after a comma.
    clauses: list[list[str]] = [[]]
    for word in words:
        clauses[-1].append(word.rstrip(","))
        if word.endswith(","):
            clauses.append([])
    clauses = [c for c in clauses if c]
    # Each comma-clause is either kept whole (packable) or split at
    # a guarded conjunction into standalone pieces.
    units: list[tuple[list[str], bool]] = []
    for clause in clauses:
        pieces = _split_clause(clause, max_words)
        if len(pieces) == 1:
            units.append((pieces[0], True))
        else:
            for piece in pieces:
                units.append((piece, False))
    # Pack the packable units into sentences of at most max_words.
    # A group that would read as a fragment ("High in the sky.")
    # is never emitted alone, and a unit that would read as a
    # fragment on its own ("rivers and lakes") is never left to
    # start a group — it joins the group before it, even over the
    # target — UNLESS it belongs with the unit after it: a fragment
    # that is the subject of the next unit's verb ("the largest
    # one, the Great Pyramid of Giza" before "was built...") joins
    # forward instead. (A dependent unit — "when the clouds grow
    # heavy" — always belongs with the unit after it, via the
    # dependent rule below.)
    groups: list[list[list[str]]] = []
    current: list[list[str]] = []
    current_len = 0
    for idx, (piece, packable) in enumerate(units):
        if not packable:
            if current:
                groups.append(current)
                current = []
                current_len = 0
            groups.append([piece])
            continue
        if (current and current_len + len(piece) > max_words
                and not _is_dependent(current[-1])
                and not _group_is_fragment(current)
                and not (_unit_is_fragment(piece)
                         and not _is_dependent(piece)
                         and not _fragment_belongs_forward(units, idx))):
            groups.append(current)
            current = []
            current_len = 0
        current.append(piece)
        current_len += len(piece)
    if current:
        groups.append(current)
    sentences = [_finish_sentence(", ".join(" ".join(p) for p in group))
                 for group in groups]
    # Post-steps, applied to each packed sentence: a group that
    # starts with a subordinating conjunction ("When the clouds
    # grow heavy, the water falls...") is split by dropping the
    # conjunction — the packer kept the two clauses joined because
    # a dependent clause must never stand alone with "when" in it,
    # but without "when" it is a sentence. (The pre-step at the top
    # of this function catches a sentence that starts with "when";
    # this catches one that only became a group after packing, e.g.
    # after an "and" earlier in the sentence.) A group with an
    # appositive ("The largest one, the Great Pyramid of Giza, was
    # built...") is split into the clause and "It was ...".
    out: list[str] = []
    for s in sentences:
        sub = _split_subordinator(s, max_words)
        pieces = sub if sub is not None else [s]
        for piece in pieces:
            app = _split_appositive(piece, max_words)
            if app is not None:
                for part in app:
                    out.extend(_split_long_sentence(part, max_words))
            else:
                out.append(piece)
    return out


def _unit_starts_with_verb(piece: list[str]) -> bool:
    """Does this unit start with a verb (after a leading
    coordinating conjunction)?"""
    w = list(piece)
    while w and w[0].rstrip(",").lower() in _COORD:
        w.pop(0)
    return bool(w) and _is_verb_word(w[0])


def _fragment_belongs_forward(units: list[tuple[list[str], bool]],
                              idx: int) -> bool:
    """Does the fragment unit at ``idx`` belong with the unit after
    it, rather than the group before it? Look past any further
    fragment units to the first unit that reads as a sentence: if
    it starts with a verb, the fragment is its subject ("the
    largest one, the Great Pyramid of Giza" before "was built..."),
    so it joins forward."""
    j = idx
    while j < len(units) and _unit_is_fragment(units[j][0]):
        j += 1
    if j >= len(units):
        return False
    return _unit_starts_with_verb(units[j][0])


def _group_is_fragment(group: list[list[str]]) -> bool:
    """Would this group of units read as a fragment on its own?
    (Used by the packer: a fragment group is never emitted alone.)"""
    text = ", ".join(" ".join(p) for p in group)
    return _fragment_reason(_finish_sentence(text)) is not None


def _unit_is_fragment(piece: list[str]) -> bool:
    """Would this unit read as a fragment on its own? (Used by the
    packer: a fragment unit never starts a group.)"""
    return _fragment_reason(_finish_sentence(" ".join(piece))) is not None
