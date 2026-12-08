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

from .normalize import normalize_tokens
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
_LIST_ITEM_RE = re.compile(
    r"^(\s*)([0-9٠-٩]+)([.\-\)–—])(\s+.*)$")


def _to_ar_digits(n: int) -> str:
    return str(n).translate(_AR_DIGITS)


def renumber_lists(text: str) -> str:
    """Restart list numbering at 1 for every list in `text`.

    Generated answers commonly number ONE list across several
    sections (a second madhhab's list continuing 14–21 after
    the first list's 1–13), so the numbers contradict the
    list's own count ("ثمانية أركان" reading 14–21). A list
    is a run of line-start ``N.`` / ``N-`` / ``N)`` items;
    blank lines do not break it, but any other non-blank line
    (a heading, a prose sentence, a new section) ends it, so
    the next list restarts at 1. The numeral system of the
    first item (Western / Arabic-Indic) is kept for the whole
    list; the separator (``.`` / ``-`` / ``)``) is kept per
    item. Lines that are not list items pass through
    untouched — fatwa numbers and page references mid-line
    are never renumbered."""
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
        # Any other non-blank line ends the current list.
        counter = 0
        out.append(line)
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
