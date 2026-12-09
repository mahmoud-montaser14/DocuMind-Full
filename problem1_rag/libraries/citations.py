"""Live Multi-Library Arabic RAG — citations + evidence context
(phase 5, spec §6–§7).

Rules, enforced here:

* A citation shows ONLY verified fields. Missing values stay out
  — never inferred, never invented. A missing edition renders as
  «بيانات الطبعة غير متاحة» (spec §10); a missing page is simply
  absent (never inferred from the text); a missing URL is absent
  (never constructed beyond the provider's own link).
* Incomplete citations are visibly distinguished: every citation
  carries its ``citation_status`` (``verified`` / ``partial`` /
  ``unavailable``), and the answer layer renders partial ones as
  such. Editions are never merged: two results from different
  editions cite separately, each under its own evidence ID.
* Evidence IDs (``[L1]``, ``[L2]``, …) are stable per request and
  are the ONLY citation tokens the LLM may emit. Anything else
  (``[L99]``, ``[doc#...]``, a bare book name) is not a citation
  to retrieved evidence — the verification helpers below catch it.
* Displayed text is ALWAYS the provider's verbatim passage. The
  normalised ranking copy never appears here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .normalize import normalize_arabic, normalize_tokens
from .ranking import RankedResult
from .schema import LibraryResult

EDITION_UNAVAILABLE = "بيانات الطبعة غير متاحة"

_CITE_RE = re.compile(r"\[L(\d+)\]")


def evidence_id(index: int) -> str:
    """Stable per-request evidence ID: index 0 -> "L1"."""
    return f"L{index + 1}"


@dataclass
class Citation:
    """One rendered citation: the display string plus the
    verified fields behind it (so the client can render a
    source card without re-parsing the string)."""

    evidence_id: str
    text: str
    book_title: str | None
    author: str | None
    volume: int | None
    volume_label: str | None
    page: int | None
    printed_page: int | None
    edition: str | None
    publisher: str | None
    source_url: str | None
    source_library: str
    citation_status: str

    def to_dict(self) -> dict:
        return {
            "evidence_id": self.evidence_id,
            "citation": self.text,
            "book_title": self.book_title,
            "author": self.author,
            "volume": self.volume,
            "volume_label": self.volume_label,
            "page": self.page,
            "printed_page": self.printed_page,
            "edition": self.edition,
            "publisher": self.publisher,
            "source_url": self.source_url,
            "source_library": self.source_library,
            "citation_status": self.citation_status,
        }


def format_citation(result: LibraryResult, index: int) -> Citation:
    """Render spec §6's citation format — «اسم الكتاب — المؤلف،
    الجزء، الصفحة، الطبعة، رابط المصدر» — with only the fields
    actually present. Missing edition -> the «بيانات الطبعة غير
    متاحة» sentence; missing page/volume/URL/author are omitted,
    never padded."""
    parts: list[str] = []
    title = (result.book_title or "").strip()
    parts.append(f"«{title}»" if title else "كتاب غير معروف العنوان")
    if (result.author or "").strip():
        parts.append(f"المؤلف: {result.author.strip()}")
    volume = result.volume_label or (
        f"الجزء {result.volume}" if result.volume is not None
        else None)
    if volume:
        parts.append(volume)
    page = result.printed_page if result.printed_page is not None \
        else result.page
    if page is not None:
        parts.append(f"الصفحة {page}")
    if (result.edition or "").strip():
        parts.append(f"الطبعة: {result.edition.strip()}")
    else:
        parts.append(EDITION_UNAVAILABLE)
    if (result.publisher or "").strip():
        parts.append(f"الناشر: {result.publisher.strip()}")
    if (result.source_url or "").strip():
        parts.append(result.source_url.strip())
    return Citation(
        evidence_id=evidence_id(index),
        text=" — ".join(parts),
        book_title=result.book_title,
        author=result.author,
        volume=result.volume,
        volume_label=result.volume_label,
        page=result.page,
        printed_page=result.printed_page,
        edition=result.edition,
        publisher=result.publisher,
        source_url=result.source_url,
        source_library=result.source_library,
        citation_status=result.citation_status,
    )


def build_evidence_context(ranked: list[RankedResult], *,
                           max_chars: int = 12_000,
                           per_passage_chars: int = 2_500) -> tuple[str, list[Citation]]:
    """Structured evidence context for the LLM: one block per
    ranked passage with its evidence ID, citation line, verbatim
    text (truncated, marked as an excerpt), and citation status.
    Returns ``(context_text, citations)``. The caller caps the
    total; a passage longer than `per_passage_chars` is cut with
    an explicit «مقتطف» marker — a snippet is never presented
    as a full verified passage."""
    blocks: list[str] = []
    citations: list[Citation] = []
    used = 0
    for i, item in enumerate(ranked):
        citation = format_citation(item.result, i)
        citations.append(citation)
        text = (item.result.text or "").strip()
        if len(text) > per_passage_chars:
            text = (text[:per_passage_chars].rstrip()
                    + "\n… (مقتطف من النص، وليس الصفحة كاملة)")
        status_note = {
            "verified": "استشهاد مكتمل",
            "partial": "استشهاد جزئي — بعض بيانات المصدر غير متاحة",
            "unavailable": "لا يمكن توثيق المصدر بدقة",
        }.get(item.result.citation_status, "استشهاد جزئي")
        block = (f"[{citation.evidence_id}] {citation.text}\n"
                 f"({status_note}; مكتبة: {item.result.source_library})\n"
                 f"{text}")
        if used + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        used += len(block)
    return "\n\n---\n\n".join(blocks), citations


def extract_cited_ids(answer: str) -> set[str]:
    """Evidence IDs the answer actually cites (``[L<n>]``)."""
    return {f"L{int(n)}" for n in _CITE_RE.findall(answer or "")}


def verify_citations(answer: str, valid_ids: set[str],
                     ) -> tuple[set[str], set[str], bool]:
    """Check an answer's citations against the evidence that
    was actually retrieved. Returns ``(cited, unknown,
    missing)``: `cited` = IDs used, `unknown` = IDs used but
    never retrieved (fabricated or stale), `missing` = True
    when the answer cites nothing at all."""
    cited = extract_cited_ids(answer)
    return cited, cited - set(valid_ids), not cited


def strip_unknown_citations(answer: str, valid_ids: set[str]) -> str:
    """Remove ``[L<n>]`` markers that do not map to retrieved
    evidence. The sentence stays; the false citation goes —
    the answer never keeps a pointer to evidence that was
    never retrieved."""
    def _keep(match: re.Match) -> str:
        return match.group(0) if f"L{int(match.group(1))}" in valid_ids \
            else ""
    return _CITE_RE.sub(_keep, answer or "")


# -- list renumbering (one list per section) ---------------------------

_AR_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
# A numbered list item, in every shape the models actually emit
# (live 2026-12-08: «1 - item» with spaces round the dash was
# the common one, plus «N:», «N.item», «(N)», «• N.»):
#   optional indent / bullet, optional opening paren, the
#   number, then a separator — a close paren, or an optional
#   space + . - ) – — : — and the item text. The text after
#   the separator must start with whitespace or a non-digit:
#   a bare «2026-12-09» or «3:30» at line start is a date /
#   time, never a list item, and «12.5%» is a decimal — the
#   no-space + digit guard keeps all three out. Groups:
#   (1) indent/bullet/paren, (2) number, (3) separator,
#   (4) item text (leading space kept, so rebuilding is
#   byte-identical apart from the number).
_LIST_ITEM_RE = re.compile(
    r"^(\s*(?:[-•]\s+)?\(?)([0-9٠-٩]+)"
    r"((?:\)|\s*[.\-\)–—:]))"
    r"((?:\s+.*|[^\d\s].*))$")
_THEME_HEADING_RE = re.compile(r"^\s*(?:#{1,3}\s*)?الموضوع\s*[:：]")


def _to_ar_digits(n: int) -> str:
    return str(n).translate(_AR_DIGITS)


def is_numbered_list_item(line: str) -> bool:
    """True when `line` is a numbered list item in any shape
    `renumber_lists` recognises (see `_LIST_ITEM_RE`)."""
    return _LIST_ITEM_RE.match(line or "") is not None


def strip_list_number_prefix(line: str) -> str | None:
    """`line` with its list-number prefix removed, or None
    when `line` is not a numbered list item. The shared
    helper for `_dedupe_repeated_lists` (research.py), so the
    two modules never drift apart on what counts as a list
    item."""
    match = _LIST_ITEM_RE.match(line or "")
    if not match:
        return None
    return match.group(4).strip()


def renumber_lists(text: str) -> str:
    """Restart list numbering at 1 for every list in `text`.

    Generated answers commonly number ONE list across several
    sections (a second madhhab's list continuing 14–21 after
    the first list's 1–13), so the numbers contradict the
    list's own count ("ثمانية أركان" reading 14–21). A list
    is a run of line-start list items (any of the shapes in
    `_LIST_ITEM_RE`); blank lines do not break it, but any
    other non-blank line (a heading, a prose sentence, a new
    section) ends it, so the next list restarts at 1 — and a
    theme heading («الموضوع: …») always restarts it, so
    numbering restarts at 1 per theme even when two themes'
    lists would otherwise run together. The numeral system
    of the first item (Western / Arabic-Indic) is kept for
    the whole list; the separator (``.`` / ``-`` / ``)`` /
    ``:`` …) and its surrounding spaces are kept per item.
    Lines that are not list items pass through untouched —
    fatwa numbers and page references mid-line are never
    renumbered, and neither are line-start dates («2026-…»)
    or times («3:30»)."""
    if not text:
        return text
    lines = text.split("\n")
    out: list[str] = []
    counter = 0
    use_ar = False
    for line in lines:
        match = _LIST_ITEM_RE.match(line)
        if match:
            if counter == 0:
                use_ar = bool(re.search(r"[٠-٩]", match.group(2)))
            counter += 1
            num = (_to_ar_digits(counter) if use_ar
                   else str(counter))
            out.append(f"{match.group(1)}{num}{match.group(3)}"
                       f"{match.group(4)}")
            continue
        if line.strip() == "":
            out.append(line)
            continue
        # Any other non-blank line ends the current list — a
        # theme heading does so explicitly, so numbering
        # restarts at 1 per theme.
        counter = 0
        out.append(line)
    return "\n".join(out)


# -- count-vs-list reconciliation --------------------------------------
# A stated count («15 ركناً») is LLM-copied from source prose;
# truncation and _dedupe_repeated_lists can silently shorten
# the list that follows it, so the answer claims 15 while
# showing 6 (live 2026-12-08, Maliki theme). The patterns
# below match the RAW text (character classes for alef / taa
# / ya variants, so spans map 1:1 onto the original); only
# the VALUE lookup normalises. Number words are tried
# longest-first (teens before ones), so «خمسة عشر» is one
# number 15, never «خمسة» + a stray «عشر».
_NUMBER_WORD_PATTERNS: tuple[tuple[int, str], ...] = (
    (20, r"عشرون"),
    (19, r"تسع[ةه]\s+عشر"),
    (18, r"ثماني[ةه]\s+عشر"),
    (17, r"سبع[ةه]\s+عشر"),
    (16, r"ست[ةه]\s+عشر"),
    (15, r"خمس[ةه]\s+عشر"),
    (14, r"اربع[ةه]\s+عشر"),
    (13, r"ثلاث[ةه]\s+عشر"),
    (12, r"اثن[اي]\s+عشر"),
    (11, r"[اأإآ]حد\s+عشر"),
    (10, r"عشر[ةه]"),
    (9, r"تسع[ةه]"),
    (8, r"ثماني[ةه]"),
    (7, r"سبع[ةه]"),
    (6, r"ست[ةه]"),
    (5, r"خمس[ةه]"),
    (4, r"اربع[ةه]"),
    (3, r"ثلاث[ةه]"),
    (2, r"اثن[اي]ن"),
    (1, r"واحد"),
)
_NUMBER_WORD_VALUES = {
    "واحد": 1, "اثنان": 2, "اثنين": 2, "ثلاثه": 3, "اربعه": 4,
    "خمسه": 5, "سته": 6, "سبعه": 7, "ثمانيه": 8, "تسعه": 9,
    "عشره": 10, "احد عشر": 11, "اثنا عشر": 12, "اثني عشر": 12,
    "ثلاثه عشر": 13, "اربعه عشر": 14, "خمسه عشر": 15,
    "سته عشر": 16, "سبعه عشر": 17, "ثمانيه عشر": 18,
    "تسعه عشر": 19, "عشرون": 20,
}
_NUMBER_WORDS_OUT = {
    1: "واحد", 2: "اثنان", 3: "ثلاثة", 4: "أربعة", 5: "خمسة",
    6: "ستة", 7: "سبعة", 8: "ثمانية", 9: "تسعة", 10: "عشرة",
    11: "أحد عشر", 12: "اثنا عشر", 13: "ثلاثة عشر",
    14: "أربعة عشر", 15: "خمسة عشر", 16: "ستة عشر",
    17: "سبعة عشر", 18: "ثمانية عشر", 19: "تسعة عشر",
    20: "عشرون",
}
_NUM_RE = r"(?:[0-9٠-٩]+|%s)" % "|".join(
    pat for _, pat in _NUMBER_WORD_PATTERNS)
# Countable nouns as written: (pattern, singular stem, plural).
# The stem is what the dual / singular-accusative forms are
# built from; the plural is what counts 3–10 take.
_COUNT_NOUNS: tuple[tuple[str, str, str], ...] = (
    (r"ركن(?:اً|ً|ا)?", "ركن", "أركان"),
    (r"أركان", "ركن", "أركان"),
    (r"شرط(?:اً|ً|ا)?", "شرط", "شروط"),
    (r"شروط", "شرط", "شروط"),
    (r"بند(?:اً|ً|ا)?", "بند", "بنود"),
    (r"بنود", "بند", "بنود"),
    (r"حكم(?:اً|ً|ا)?", "حكم", "أحكام"),
    (r"أحكام", "حكم", "أحكام"),
    (r"قول(?:اً|ً|ا)?", "قول", "أقوال"),
    (r"أقوال", "قول", "أقوال"),
    (r"مس[أا]ل[ةه]", "مسألة", "مسائل"),
    (r"مسائل", "مسألة", "مسائل"),
    (r"فرض(?:اً|ً|ا)?", "فرض", "فرائض"),
    (r"فرائض", "فرض", "فرائض"),
    (r"سن[ةه]", "سنة", "سنن"),
    (r"سنن", "سنة", "سنن"),
    (r"واجب(?:اً|ً|ا)?", "واجب", "واجبات"),
    (r"واجبات", "واجب", "واجبات"),
    (r"ناقض(?:اً|ً|ا)?", "ناقض", "نواقض"),
    (r"نواقض", "ناقض", "نواقض"),
)


def _parse_claim_number(raw: str) -> int | None:
    """A count token — Western / Arabic-Indic digits, or an
    Arabic number word — as an int, else None."""
    raw = (raw or "").strip()
    if not raw:
        return None
    if re.fullmatch(r"[0-9٠-٩]+", raw):
        digits = raw.translate(
            str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
        return int(digits)
    return _NUMBER_WORD_VALUES.get(normalize_arabic(raw).strip())


def _render_number(count: int, *, words: bool, use_ar: bool) -> str:
    """`count` in the claim's own form: words stay words
    (past 20 there is no word form here — digits), digits
    stay digits in the claim's numeral system."""
    if words and count in _NUMBER_WORDS_OUT:
        return _NUMBER_WORDS_OUT[count]
    if use_ar:
        return _to_ar_digits(count)
    return str(count)


def _render_count(stem: str, plural: str, count: int, *,
                  words: bool, use_ar: bool) -> str:
    """The count phrase for `count` items: dual for 2, plural
    for 3–10, singular accusative for 11+ — the noun form
    follows the corrected number, so a corrected count never
    leaves a mismatched noun behind («6 ركناً» would still
    be wrong)."""
    if count == 1:
        return f"{stem} واحد" if words else f"1 {stem}"
    if count == 2:
        if stem.endswith(("ة", "ه")):
            return stem[:-1] + "تان"
        return stem + "ان"
    num = _render_number(count, words=words, use_ar=use_ar)
    if count <= 10:
        return f"{num} {plural}"
    if stem.endswith(("ة", "ه")):
        return f"{num} {stem}"
    return f"{num} {stem}اً"


def _find_count_claim(line: str):
    """The first count claim in `line`, if any:
    ``(kind, match, stem, plural)`` — kind ``"before"`` for
    «15 ركناً» / «خمسة عشر ركناً», ``"after"`` for «عدد
    الأركان 15» / «أركانها 15». None when the line states no
    count."""
    best = None
    for noun_pat, stem, plural in _COUNT_NOUNS:
        match = re.search(r"(%s)\s+(%s)" % (_NUM_RE, noun_pat), line)
        if match and (best is None or match.start() < best[0]):
            best = (match.start(), "before", match, stem, plural)
    if best is not None:
        return best
    for noun_pat, stem, plural in _COUNT_NOUNS:
        for template in (r"عدد\s+(?:ال)?%s\s+(%s)",
                         r"%sها\s+(%s)"):
            match = re.search(template % (noun_pat, _NUM_RE), line)
            if match and (best is None or match.start() < best[0]):
                best = (match.start(), "after", match, stem, plural)
    return best


def _rewrite_count_claim(line: str, shown: int) -> str | None:
    """Rewrite the first count claim in `line` when it states
    more items than `shown`, else None. A claim the shown
    list supports is never touched."""
    found = _find_count_claim(line)
    if found is None:
        return None
    _, kind, match, stem, plural = found
    claimed = _parse_claim_number(match.group(1))
    if claimed is None or claimed <= shown:
        return None
    num_raw = match.group(1)
    words = not re.fullmatch(r"[0-9٠-٩]+", num_raw)
    use_ar = bool(re.search(r"[٠-٩]", num_raw))
    if kind == "before":
        replacement = _render_count(
            stem, plural, shown, words=words, use_ar=use_ar)
        return line[:match.start()] + replacement + line[match.end():]
    new_num = _render_number(shown, words=words, use_ar=use_ar)
    start, end = match.span(1)
    return line[:start] + new_num + line[end:]


def _reconcile_counts(text: str) -> str:
    """Reconcile a stated item count with the list actually
    shown: a theme that says «15 ركناً» but lists 6 items —
    because retrieval or dedupe shortened the list — must
    never state 15. The count claim lives in the prose line
    (or theme heading) directly above the list; when it
    states more than the list shows, it is rewritten to the
    shown count (noun form adjusted). A claim the list
    supports is never touched, and a list with no claim is
    left alone. Runs AFTER dedupe + renumber, so the length
    it sees is the length the reader sees."""
    if not text:
        return text
    lines = text.split("\n")
    out = list(lines)
    total = len(lines)
    i = 0
    while i < total:
        if not _LIST_ITEM_RE.match(lines[i]):
            i += 1
            continue
        # A list run: items, blank lines allowed inside.
        j = i
        items = 0
        while j < total:
            if _LIST_ITEM_RE.match(lines[j]):
                items += 1
                j += 1
            elif lines[j].strip() == "":
                j += 1
            else:
                break
        # Candidate claim lines: nearest non-blank lines
        # above the list, at most two, never past a theme
        # heading (a heading belongs to this list; the
        # previous theme's prose does not).
        candidates: list[int] = []
        k = i - 1
        while k >= 0 and len(candidates) < 2:
            if lines[k].strip() == "":
                k -= 1
                continue
            if _LIST_ITEM_RE.match(lines[k]):
                break
            candidates.append(k)
            if _THEME_HEADING_RE.match(lines[k]):
                break
            k -= 1
        for idx in candidates:
            rewritten = _rewrite_count_claim(out[idx], items)
            if rewritten is not None:
                out[idx] = rewritten
                break
        i = j
    return "\n".join(out)


# A first line is a restatement of the question when most of
# ITS tokens come from the question (stemmed, stopwords
# removed — the same tokenisation ranking uses). A genuine
# opening sentence shares only the topic words ("نواقض
# الإسلام عشرة أُسس..." shares 1/9 with its question), while
# a title that echoes the question ("بحثٌ شاملٌ ... عن نواقد
# الإسلام والأقوال في المسألة ...") shares 8/11. The 0.6
# line-side ratio is the discriminator, and a line shorter
# than 4 tokens is never stripped: a short topic lead-in
# ("نواقض الإسلام عشرة") is content, not an echo. The
# comparison is token-based, never a word list — ANY question
# restated this way is stripped, whatever its topic. A
# separator-only line directly under the stripped title
# ("---") goes with it. If stripping would leave the answer
# empty, the original is kept.
_QUESTION_RESTATEMENT_OVERLAP = 0.6
_QUESTION_RESTATEMENT_MIN_TOKENS = 4
_SEPARATOR_RE = re.compile(r"^\s*[-*_=\s]{3,}\s*$")


def strip_question_restatement(answer: str, question: str) -> str:
    """Drop a first line that merely restates `question`.

    The model often opens a libraries answer by echoing the
    user's question as a title — which also copies the user's
    spelling errors into the reply ("عن نواقد الإسلام"). The
    title carries no content, so it is removed; the body is
    untouched. Only the FIRST non-empty line is ever examined,
    and only when it is mostly question words.
    """
    if not answer or not question:
        return answer
    question_tokens = set(normalize_tokens(question))
    if not question_tokens:
        return answer
    lines = answer.split("\n")
    first_idx = next(
        (i for i, line in enumerate(lines) if line.strip()), None)
    if first_idx is None:
        return answer
    # Mandated section headings are never an echo: compare
    # opens with "موضوع المسألة" and research themes with
    # "الموضوع: <name>" — both are parsed by exact heading
    # match downstream, so a first line that IS one of them
    # (even with the topic appended on the same line) stays.
    from .normalize import normalize_arabic
    first_norm = normalize_arabic(lines[first_idx])
    if (first_norm.startswith("موضوع المساله")
            or first_norm.startswith("الموضوع")):
        return answer
    line_tokens = normalize_tokens(lines[first_idx])
    if len(line_tokens) < _QUESTION_RESTATEMENT_MIN_TOKENS:
        return answer
    shared = len(set(line_tokens) & question_tokens)
    if shared / len(line_tokens) < _QUESTION_RESTATEMENT_OVERLAP:
        return answer
    rest = lines[first_idx + 1:]
    # A bare separator under the title ("---") belongs to it.
    if rest and _SEPARATOR_RE.match(rest[0]):
        rest = rest[1:]
    stripped = "\n".join(rest).strip()
    return stripped if stripped else answer
