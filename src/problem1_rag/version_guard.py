"""Invented model/product version guard (Stage F9).

Versions are the one claim the generic "only the documents"
rule never held — live, a notebook quiz certified GPT-5.4 /
Gemini 3.1 Pro / Claude Sonnet 5, none of which exists, and
an audio script asserted the same three. The check is the
name+number PAIR against the source text the model actually
saw — never a list of real versions (that list rots), never
the bare number alone.

This module is the shared home for the pair rule. It
imports nothing from the app (only ``re``) so both the
notebook actions (``problem1_rag``) and the tutor quiz
(``problem3_agent``) can use it. ``audio_overview.py`` §106
carries its own copy of the same rule — it cannot import
this module's sibling there without a cycle (audio_overview
imports ``.notebooks``), so the two copies must stay in
sync; the tests in ``test_fix106_audio_summary.py`` and
``test_f9_quiz_versions.py`` pin the shared cases.
"""
from __future__ import annotations

import re


# §106: the version-pair pattern. A dotted number (7.3,
# 7.3.1) after a name is always a version claim; a bare
# integer (Sonnet 5) only mid-sentence — at a sentence start
# the capital is positional ("In 99 cases" is not a
# version), except the word "version" itself, which is a
# version claim anywhere. 4+-digit bare integers (years,
# counts) are never versions. F9: the number must be
# SEPARATED from the name (space, hyphen, or "v") — a
# number glued to the name (CO2, H2O, C6H12O6, GPT4) is
# part of the token itself (a chemical formula, a product
# code), not a version claim.
_VERSION_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?P<name>(?:[A-Z][A-Za-z0-9]*(?:[ -][A-Z][A-Za-z0-9]*)?)"
    r"|version|الإصدار)"
    r"(?:[ -]+v?|v)"
    r"(?P<num>\d+(?:\.\d+)+|[0-9]{1,3})"
    r"(?!\d)(?!\.\d)")


def _norm_version_text(text: str) -> str:
    """Lowercase, hyphens to spaces, single spaces — so docs
    "Atlas-7.3" and script "Atlas 7.3" are the same pair."""
    return re.sub(r"\s+", " ",
                  (text or "").replace("-", " ").lower()).strip()


def _pair_is_sourced(name: str, num: str, flat_source: str) -> bool:
    pair = _norm_version_text(name + " " + num)
    return bool(re.search(r"(?<!\w)" + re.escape(pair)
                         + r"(?!\w)(?!\.\d)", flat_source))


def unsourced_version_pairs(text: str,
                            source_text: str | None
                            ) -> list[tuple[str, str]]:
    """Every (name, number) version pair in `text` that the
    source never states verbatim. No source means no check:
    returns [] (the §106 no-context rule — the endpoints
    never call this with empty source). The pair is the
    claim: "Gemini 3.1 Pro" is (Gemini, 3.1) only when the
    source never says it; a bare "Gemini" with no number is
    never a version claim."""
    if not text or not source_text:
        return []
    flat = _norm_version_text(source_text)

    def _is_version_claim(m: re.Match) -> bool:
        name, num = m.group("name"), m.group("num")
        if "." not in num and name.lower() not in (
                "version", "الإصدار"):
            before = text[:m.start()]
            if before.strip() == "" or re.search(
                    r"[.!?؟]\s*$", before):
                return False
        return True

    return [(m.group("name"), m.group("num"))
            for m in _VERSION_RE.finditer(text)
            if _is_version_claim(m)
            and not _pair_is_sourced(
                m.group("name"), m.group("num"), flat)]


def drop_unsourced_versions(text: str,
                            source_text: str | None) -> str:
    """Return `text` with every version number the source
    never states (as a name+number pair) removed; the bare
    name stays. Same semantics as §106's
    ``_drop_unsourced_versions``: a dotted number after a
    name is always a version claim, a bare integer only
    mid-sentence, "version"/"الإصدار" anywhere, 4+-digit
    bare integers never. No source means no check: the text
    returns unchanged. Idempotent."""
    if not text or not source_text:
        return text
    flat = _norm_version_text(source_text)

    def _replace(m: re.Match) -> str:
        name, num = m.group("name"), m.group("num")
        if "." not in num and name.lower() not in (
                "version", "الإصدار"):
            before = text[:m.start()]
            if before.strip() == "" or re.search(
                    r"[.!?؟]\s*$", before):
                return m.group(0)
        if _pair_is_sourced(name, num, flat):
            return m.group(0)
        return name

    return _VERSION_RE.sub(_replace, text)
