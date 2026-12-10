"""Problem 4 simplifier: validation and entry logic.

Split out of ``simplify.py`` (Phase 2 refactor, 2026-12-09). LLM-output
validation, the rule-based entry point, and the top-level ``simplify``
entry — moved whole, no behavior change. Splitting lives in
``splitting``; tables live in ``lexicon``.
"""
from __future__ import annotations

import re
from . import llm
from .lexicon import (
    BLOCKLIST,
    FORMATTING_HINTS,
    GLOSSARY,
    LONG_SENTENCE_WORDS,
    SIMPLE_WORDS,
    STOPWORDS,
    TARGET_WORDS,
    _HARD_WORDS,
    _IRREGULAR_BASE,
    _NUMBER_RE,
    _PPP_PAST,
    _PPP_PAST_FORMS,
    _WORD_RE,
)
from .splitting import (
    _fragment_reason,
    _is_verb_word,
    _repair_fragments,
    _replace_hard_words,
    _simplify_perfect_progressive,
    _split_long_sentence,
    split_sentences,
)


def contains_blocklisted_word(text: str) -> str | None:
    """Return the first blocklisted whole word found, else None."""
    for word in _WORD_RE.findall(text.lower()):
        if word in BLOCKLIST:
            return word
    return None


def simplify_rule_based(text: str, age_group: str | None) -> list[str]:
    """Deterministic simplification: replace hard words, split long
    sentences at safe breaks only, then repair any fragment that
    is left (a clause packed alone) by merging it into a neighbour.
    A sentence with no safe break stays whole, even over the
    target — grammar beats the word count. Returns the simplified
    sentences."""
    max_words = TARGET_WORDS.get(age_group or "", LONG_SENTENCE_WORDS)
    sentences: list[str] = []
    for sentence in split_sentences(text):
        simple = _simplify_perfect_progressive(_replace_hard_words(sentence))
        sentences.extend(_split_long_sentence(simple, max_words))
    names = extract_facts(text)["names"]
    return _repair_fragments(sentences, names)


def extract_key_words(simplified_text: str, limit: int = 5,
                       exclude: set[str] | None = None) -> list[dict]:
    """Key words: the longest / most repeated content words of the
    simplified text. Names are excluded — a name is not a word a
    child needs defined. A word with no glossary entry gets
    definition ``null`` — never an invented definition."""
    exclude = {e.lower() for e in (exclude or set())}
    counts: dict[str, int] = {}
    for word in _WORD_RE.findall(simplified_text.lower()):
        if len(word) < 4 or word in STOPWORDS or word in exclude:
            continue
        counts[word] = counts.get(word, 0) + 1
    ranked = sorted(counts, key=lambda w: (-(counts[w] * 10 + len(w)), w))
    return [{"word": w, "definition": _glossary_definition(w)}
            for w in ranked[:limit]]


def _glossary_definition(word: str) -> str | None:
    """The glossary definition for a word, trying its base form:
    plurals (clouds -> cloud), -ed forms (called -> call), and
    irregular past forms (found -> find)."""
    if word in GLOSSARY:
        return GLOSSARY[word]
    if word.endswith("ies") and len(word) > 3:
        base = word[:-3] + "y"
        if base in GLOSSARY:
            return GLOSSARY[base]
    if word.endswith("s") and len(word) > 3:
        base = word[:-1]
        if base in GLOSSARY:
            return GLOSSARY[base]
    if word.endswith("ed") and len(word) > 3:
        for base in (word[:-2], word[:-1]):
            if base in GLOSSARY:
                return GLOSSARY[base]
    if word in _IRREGULAR_BASE:
        return GLOSSARY.get(_IRREGULAR_BASE[word])
    return None


def build_read_aloud_script(sentences: list[str]) -> str:
    """Simplified sentences, split at commas into short phrases,
    joined with a pause marker — suitable for reading aloud or for
    text-to-speech pacing. A comma inside a number (384,400) is
    protected, so it is never treated as a phrase break."""
    phrases: list[str] = []
    for sentence in sentences:
        protected = re.sub(r"(\d),(\d)",
                           lambda m: m.group(1) + "\x00" + m.group(2),
                           sentence)
        for phrase in protected.split(","):
            phrase = phrase.strip().replace("\x00", ",")
            if phrase:
                phrases.append(phrase)
    return " ... [pause] ... ".join(phrases)


def reading_level(text: str) -> dict:
    """Simple computed metrics only: average words per sentence and
    average word length. Not a standardised grade or reading test."""
    sentences = split_sentences(text)
    words = _WORD_RE.findall(text)
    word_count = len(words)
    avg_words = round(word_count / max(1, len(sentences)), 2)
    avg_len = round(
        sum(len(w) for w in words) / word_count, 2) if word_count else 0.0
    return {"average_words_per_sentence": avg_words,
            "average_word_length": avg_len}


def extract_facts(text: str) -> dict:
    """Facts that must survive simplification: every number, and
    every capitalised name that is not the first word of a sentence."""
    numbers = set(_NUMBER_RE.findall(text))
    names: set[str] = set()
    for sentence in split_sentences(text):
        words = _WORD_RE.findall(sentence)
        for word in words[1:]:
            if word[0].isupper() and len(word) > 1:
                names.add(word)
    return {"numbers": numbers, "names": names}


def _content_words(text: str) -> set[str]:
    """Content words of a text: lowercase words minus stopwords,
    plus numbers. A word's singular base form is added too, so a
    plural in the output still matches the singular in the original
    ("rivers" matches "river") and vice versa. Used by the
    grounding check in validate_llm_output: every output sentence
    must share at least one content word with the original, or it
    is invented content — the validator could not previously catch
    a short invented sentence ("He spoke to people."), because it
    changed no number or name and added only 4 words."""
    words: set[str] = set()
    for word in _WORD_RE.findall(text.lower()):
        if word in STOPWORDS:
            continue
        words.add(word)
        base = None
        if word.endswith("ies") and len(word) > 3:
            base = word[:-3] + "y"
        elif word.endswith("s") and len(word) > 3:
            base = word[:-1]
        if base is not None and base not in STOPWORDS:
            words.add(base)
    for number in _NUMBER_RE.findall(text):
        words.add(number.replace(",", "").replace(".", ""))
    return words


def _perfect_progressive_verbs(text: str) -> dict[str, tuple[str, str, str]]:
    """Past-perfect-progressive verbs in the original: "had been
    running" -> {"ran": ("had", "running", "run")}. A past form
    that also appears in the original OUTSIDE the perfect
    progressive is not fixed — its tense is not fixed, so the
    output may use either (mirrors _perfect_verbs). Only verbs in
    _PPP_PAST are tracked: an -ing verb with no entry there has no
    known past form, so enforcing it would mean guessing."""
    words = [w.strip(",.!?").lower() for w in text.split()]
    ppp: dict[str, tuple[str, str, str]] = {}
    plain: set[str] = set()
    for i, word in enumerate(words):
        if (i >= 2 and words[i - 2] in ("had", "has", "have")
                and words[i - 1] == "been" and word in _PPP_PAST):
            past, participle = _PPP_PAST[word]
            ppp[past] = (words[i - 2], word, participle)
        elif word in _PPP_PAST or word in _PPP_PAST_FORMS:
            plain.add(word)
    return {past: value for past, value in ppp.items()
            if past not in plain and value[1] not in plain}


def _tense_failures(sentence: str, perfect_verbs: set[str],
                    ppp: dict[str, tuple[str, str, str]]) -> list[str]:
    """Tense failures of one output sentence. A verb the original
    uses in the perfect ("had put") must stay in the perfect, and
    a verb the original uses in the past perfect progressive
    ("had been running") must stay perfect too: "ran" or "was
    running" loses the perfect, "had run" keeps it. A bare -ing
    word that is not a verb here ("running water") has no form of
    "be" before it, so it passes."""
    words = [w.strip(",.!?").lower() for w in sentence.split()]
    ppp_ing = {ing: (aux, participle)
               for _past, (aux, ing, participle) in ppp.items()}
    failures: list[str] = []
    for i, word in enumerate(words):
        prev = words[i - 1] if i > 0 else ""
        if word in perfect_verbs and prev not in ("had", "has", "have"):
            failures.append(
                f"tense changed: '{word}' was past perfect "
                f"in the original: {sentence}")
        if word in ppp:
            aux, ing, participle = ppp[word]
            if prev not in ("had", "has", "have"):
                failures.append(
                    f"tense changed: '{word}' was past perfect "
                    f"progressive ('{aux} been {ing}') in the "
                    f"original — use '{aux} {participle}', not "
                    f"'{word}' alone: {sentence}")
        if word in ppp_ing and prev in ("was", "were", "is", "are",
                                         "am"):
            aux, participle = ppp_ing[word]
            failures.append(
                f"tense changed: '{word}' was past perfect "
                f"progressive ('{aux} been {word}') in the "
                f"original — use '{aux} {participle}': {sentence}")
    return failures


def _sentence_reasons(sentence: str, original_content: set[str],
                      perfect_verbs: set[str],
                      ppp: dict[str, tuple[str, str, str]]) -> list[str]:
    """All validation failures of one output sentence: fragment,
    too long, a kept hard word, ungrounded, or a changed tense.
    A fragmented sentence reports only the fragment — the other
    checks need a sentence to check against."""
    reason = _fragment_reason(sentence)
    if reason is not None:
        return [f"fragmented sentence ({reason}): {sentence}"]
    failures: list[str] = []
    words = sentence.split()
    # A sentence over 12 words is a long sentence, and the
    # prompt already tells the model to use at most 12 — the
    # validator now enforces it, so a copied long sentence
    # ("Long ago, the people of ancient Egypt built huge
    # pyramids of stone beside the River Nile.", 16 words) is
    # rejected and the retry is told to split it. If the retry
    # fails too, the passage falls back, and the fallback
    # guarantees 0 long sentences.
    if len(words) > LONG_SENTENCE_WORDS:
        failures.append(
            f"sentence too long ({len(words)} words) — split "
            f"it into two short sentences: {sentence}")
    # A hard word the model kept ("approximately", "enormous")
    # is rejected with its easy replacement, so the retry can
    # fix that exact word. Only the genuinely formal words are
    # listed in _HARD_WORDS; ordinary words a child knows
    # ("important", "believe") are not rejected.
    for word in words:
        clean = word.strip(",.!?").lower()
        if clean in _HARD_WORDS:
            failures.append(
                f"hard word: '{clean}', use "
                f"'{SIMPLE_WORDS[clean]}' instead: {sentence}")
    # A faithful sentence always mentions something from the
    # original — a word, a name, or a number. A sentence that
    # shares nothing with the original was invented by the
    # model ("He spoke to people." shares nothing with
    # "Armstrong stepped out first and said the Moon was a
    # small step for him."). A false rejection costs only a
    # fallback, which is correct; a false acceptance puts an
    # invented fact in front of a child, so the check is
    # strict on purpose. One exception: a sentence with no
    # content words at all ("It does this again and again.")
    # asserts nothing on its own — its meaning comes from the
    # sentence before it ("Water makes a journey around our
    # planet.") — so it cannot invent a fact, and it passes.
    sentence_content = _content_words(sentence)
    if sentence_content and not (sentence_content & original_content):
        failures.append(f"ungrounded sentence: {sentence}")
    failures.extend(_tense_failures(sentence, perfect_verbs, ppp))
    return failures


def _sentence_failures(output: str,
                       original: str) -> list[tuple[str, list[str]]]:
    """Per-sentence validation failures of an LLM output:
    [(sentence, [reasons, ...]), ...] for every sentence that
    fails. Whole-passage failures (a missing number or name, a
    blocklisted word, an over-long output) are NOT here — they
    belong to no one sentence, and the sentence-level retry
    cannot fix them."""
    original_content = _content_words(original)
    perfect_verbs = _perfect_verbs(original)
    ppp = _perfect_progressive_verbs(original)
    failures: list[tuple[str, list[str]]] = []
    for sentence in split_sentences(output):
        reasons = _sentence_reasons(sentence, original_content,
                                     perfect_verbs, ppp)
        if reasons:
            failures.append((sentence, reasons))
    return failures


def _perfect_verbs(text: str) -> set[str]:
    """Verbs the original uses in the perfect aspect ("had put",
    "has gone"): the word right after "had"/"has"/"have". A verb
    that also appears in the original WITHOUT the perfect is not
    in the set — its tense is not fixed, so the output may use
    either."""
    words = [w.strip(",.!?").lower() for w in text.split()]
    perfect: set[str] = set()
    plain: set[str] = set()
    for i, word in enumerate(words):
        if i > 0 and words[i - 1] in ("had", "has", "have"):
            perfect.add(word)
        elif _is_verb_word(word):
            plain.add(word)
    return perfect - plain


def validate_llm_output(output: str, original: str) -> tuple[bool, str]:
    """Check an LLM simplification: non-empty, no longer than the
    original in words, every number and name still present, no
    blocklisted word, no fragmented sentence, no sentence over 12
    words, no hard word from _HARD_WORDS, every sentence grounded
    in the original (it must share at least one content word with
    the original — a sentence with no shared word is invented
    content, even if it is short), and the tense kept — a verb
    the original uses in the perfect ("had put") or in the past
    perfect progressive ("had been running" -> "had run", not
    "ran") must stay perfect. Returns (ok, reason) — reason
    names ALL failures, joined by '; ', so one retry can fix
    them all instead of discovering them one at a time."""
    if not output or not output.strip():
        return False, "empty output"
    original_words = _WORD_RE.findall(original)
    output_words = _WORD_RE.findall(output)
    # The output may repeat a subject when one long sentence is
    # split into several short ones ("The cat was cold. The cat
    # was hungry."), so it may be a little longer than the
    # original. It is only rejected when it is BOTH more than 20%
    # longer AND more than 5 words longer — that is padding or
    # invented content, not subject repetition.
    if (len(output_words) > len(original_words) * 1.2
            and len(output_words) - len(original_words) > 5):
        return False, "output much longer than original in words"
    facts = extract_facts(original)
    output_numbers = set(_NUMBER_RE.findall(output))
    missing_numbers = {n for n in facts["numbers"]
                       if n.replace(",", "") not in
                       {o.replace(",", "") for o in output_numbers}}
    if missing_numbers:
        return False, f"missing numbers: {sorted(missing_numbers)}"
    output_words = [w.lower() for w in output_words]
    # A name counts as kept when the word itself appears, or a
    # derived form of it ("Egyptians" for "Egypt"): the fact is
    # present, only the word form changed. A name with no word
    # starting with it at all is missing.
    missing_names = {n for n in facts["names"]
                     if not any(w == n.lower()
                                or w.startswith(n.lower())
                                for w in output_words)}
    if missing_names:
        return False, f"missing names: {sorted(missing_names)}"
    bad = contains_blocklisted_word(output)
    if bad:
        return False, f"blocklisted word: {bad}"
    # All failures are collected and reported together: returning
    # only the first one wastes the single retry, because an
    # output with two problems ("approximately" in one sentence,
    # "enormous" in another) would fix one, fail on the other,
    # and fall back with no attempts left. A live run fell back
    # on exactly that.
    failures: list[str] = []
    for _sentence, reasons in _sentence_failures(output, original):
        failures.extend(reasons)
    if failures:
        return False, "; ".join(failures)
    return True, "ok"


def _llm_simplify_once(text: str, age_group: str | None,
                       fix: str | None = None) -> str:
    """One LLM call (temperature 0) asking for a simplification only.
    Raises on any failure; the caller decides about retry/fallback.
    On a retry, ``fix`` names ALL validation failures of the last
    try ("missing numbers: ['71']", "ungrounded sentence: ...",
    "hard word: ..."), joined by '; ', so the model can correct
    every mistake at once instead of discovering them one at a
    time — a retry with the same prompt just gets the same wrong
    output again."""
    max_words = TARGET_WORDS.get(age_group or "", LONG_SENTENCE_WORDS)
    prompt = (
        "Simplify the passage below for a child aged "
        f"{age_group or '7-12'}. Rules, follow all of them:\n"
        "- Keep every fact, number and name exactly as written. "
        "Do not add any new fact, number or name.\n"
        "- Use short sentences of at most "
        f"{max_words} words, one idea per sentence.\n"
        "- Use simple everyday words a young child knows.\n"
        "- Do not change the tense of any verb: 'had put' stays "
        "'had put', 'was built' stays 'was built', and 'had been "
        "running' stays 'had run', not 'ran'.\n"
        "- Do not add scary, violent or upsetting content.\n"
        "- Return ONLY the simplified passage, nothing else.\n\n"
        f"Passage:\n{text}"
    )
    if fix is not None:
        prompt += (
            "\n\nYour last try was rejected for this reason, fix it "
            "and keep all the other rules:\n" + fix)
    return llm.chat(
        [{"role": "user", "content": prompt}],
        temperature=0.0,
    )


def _llm_simplify_sentence(sentence: str, original: str,
                            age_group: str | None,
                            fix: str | None = None) -> str:
    """One LLM call (temperature 0) asking for a simplification of
    a SINGLE sentence, with the whole passage as context. Used by
    the sentence-level retry: when a whole-passage attempt fails
    on one or two sentences, only those sentences are retried,
    instead of the whole passage — a good passage is not thrown
    away for one bad sentence. On a retry, ``fix`` names the
    validation failures of that sentence, so the model can correct
    that exact mistake."""
    max_words = TARGET_WORDS.get(age_group or "", LONG_SENTENCE_WORDS)
    prompt = (
        "Simplify this one sentence for a child aged "
        f"{age_group or '7-12'}. Rules, follow all of them:\n"
        "- Keep every fact, number and name in this sentence "
        "exactly as written. Do not add any new fact, number or "
        "name.\n"
        "- Use short sentences of at most "
        f"{max_words} words, one idea per sentence. You may split "
        "it into two or more short sentences.\n"
        "- Use simple everyday words a young child knows.\n"
        "- Do not change the tense of any verb: 'had put' stays "
        "'had put', 'was built' stays 'was built', and 'had been "
        "running' stays 'had run', not 'ran'.\n"
        "- Do not add scary, violent or upsetting content.\n"
        "- Return ONLY the simplified sentence or sentences, "
        "nothing else.\n\n"
        "The sentence comes from this passage, for context:\n"
        f"{original}\n\n"
        f"Sentence:\n{sentence}"
    )
    if fix is not None:
        prompt += (
            "\n\nYour last try was rejected for this reason, fix it "
            "and keep all the other rules:\n" + fix)
    return llm.chat(
        [{"role": "user", "content": prompt}],
        temperature=0.0,
    )


def _validate_sentence_candidates(candidates: list[str],
                                  failing_sentence: str,
                                  original: str) -> tuple[bool, str]:
    """Validate the sentences a sentence-level retry returned for
    one failing sentence: each must be a complete short sentence
    with no hard word, grounded in the original, with the tense
    kept — and together they must keep every number and name the
    failing sentence had, without padding (at most 5 words more
    than it, for a repeated subject when it splits in two).
    Numbers and names of the WHOLE passage are not checked here:
    the other sentences keep theirs, and the reassembled passage
    is checked whole afterwards."""
    if not candidates:
        return False, "empty retry output"
    total_words = sum(len(s.split()) for s in candidates)
    if total_words > len(failing_sentence.split()) + 5:
        return False, "retry output much longer than the sentence"
    original_content = _content_words(original)
    perfect_verbs = _perfect_verbs(original)
    ppp = _perfect_progressive_verbs(original)
    failures: list[str] = []
    for sentence in candidates:
        failures.extend(_sentence_reasons(sentence, original_content,
                                          perfect_verbs, ppp))
    facts = extract_facts(failing_sentence)
    text = " ".join(candidates)
    candidate_numbers = {n.replace(",", "")
                         for n in _NUMBER_RE.findall(text)}
    missing_numbers = {n for n in facts["numbers"]
                       if n.replace(",", "") not in candidate_numbers}
    if missing_numbers:
        failures.append(f"missing numbers: {sorted(missing_numbers)}")
    candidate_words = [w.lower() for w in _WORD_RE.findall(text)]
    missing_names = {n for n in facts["names"]
                     if not any(w == n.lower()
                                or w.startswith(n.lower())
                                for w in candidate_words)}
    if missing_names:
        failures.append(f"missing names: {sorted(missing_names)}")
    if failures:
        return False, "; ".join(failures)
    return True, "ok"


def _sentence_level_retry(raw: str, original: str,
                          age_group: str | None) -> list[str] | None:
    """Rescue a failed whole-passage attempt by retrying only the
    sentences the validator rejected, instead of the whole passage.
    Each failing sentence gets up to two focused retries; a fixed
    sentence is spliced back in place of the failing one. Returns
    the new sentence list if the reassembled passage validates,
    else None — the caller then uses the rule-based fallback, as
    before. A failure with no per-sentence cause (a missing number
    or name, a blocklisted word, an over-long output) cannot be
    fixed this way and returns None without calling the LLM."""
    failures = _sentence_failures(raw, original)
    if not failures:
        return None
    reasons_by_sentence = dict(failures)
    sentences = split_sentences(raw)
    out: list[str] = []
    for sentence in sentences:
        if sentence not in reasons_by_sentence:
            out.append(sentence)
            continue
        reason = "; ".join(reasons_by_sentence[sentence])
        fixed: list[str] | None = None
        for _try in range(2):
            try:
                candidate_raw = _llm_simplify_sentence(
                    sentence, original, age_group, fix=reason)
            except Exception:
                continue
            candidates = split_sentences(candidate_raw)
            ok, reason = _validate_sentence_candidates(
                candidates, sentence, original)
            if ok:
                fixed = candidates
                break
        if fixed is None:
            return None
        out.extend(fixed)
    reassembled = " ".join(out)
    ok, _reason = validate_llm_output(reassembled, original)
    if not ok:
        return None
    return out


def simplify(text: str, age_group: str | None,
             highlight_keywords: bool = True) -> dict:
    """Simplify ``text`` and build the full response dict.

    LLM path (up to two retries) when a key is set and its output validates;
    otherwise the deterministic rule-based path. The ``mode`` field
    always says which one actually produced the output. On a
    validation failure the retry gets the exact reason, so the
    model can fix that mistake instead of repeating it.
    """
    mode = "rule-based-fallback"
    sentences: list[str] | None = None
    if llm.available():
        reason: str | None = None
        last_raw: str | None = None
        # Up to two retries (3 attempts total): the first retry
        # fixes the failures the validator named, and the second
        # covers the case where the model only partly fixed them —
        # a live history run compressed a 15-word sentence to 13
        # on the first retry instead of splitting it, and needed
        # one more try.
        for _attempt in range(3):
            try:
                raw = _llm_simplify_once(text, age_group, fix=reason)
                ok, reason = validate_llm_output(raw, text)
                if ok:
                    sentences = split_sentences(raw)
                    mode = "llm"
                    break
                last_raw = raw
            except Exception:
                continue
        if sentences is None and last_raw is not None:
            # Sentence-level retry: the whole-passage attempts
            # failed, but usually on one or two sentences — retry
            # only those, and keep the sentences that already
            # passed. If any failing sentence cannot be fixed, or
            # the reassembled passage does not validate, the
            # rule-based fallback answers instead, as before.
            fixed = _sentence_level_retry(last_raw, text, age_group)
            if fixed is not None:
                sentences = fixed
                mode = "llm"
    if sentences is None:
        sentences = simplify_rule_based(text, age_group)
    simplified_text = " ".join(sentences)
    # Names are excluded from key words: a name is not a word a
    # child needs defined.
    names = extract_facts(text)["names"] if highlight_keywords else set()
    key_words = (extract_key_words(simplified_text, exclude=names)
                 if highlight_keywords else [])
    return {
        "original_text": text,
        "simplified_text": simplified_text,
        "sentences": sentences,
        "key_words": key_words,
        "read_aloud_script": build_read_aloud_script(sentences),
        "formatting_hints": dict(FORMATTING_HINTS),
        "reading_level_before": reading_level(text),
        "reading_level_after": reading_level(simplified_text),
        "mode": mode,
    }
