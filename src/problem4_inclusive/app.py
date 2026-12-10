"""Problem 4 — Inclusive Learning router: simplify a passage for a
child with reading difficulties.

No uploads, no storage: the request text is simplified in memory and
nothing is saved. No child data is stored — the endpoint is
stateless per request (see README.md, "Privacy and safety").

This tool does not diagnose dyslexia or any reading difficulty, and
it does not treat one. It only rewrites a passage into shorter
sentences with simpler words, and the original text is always
returned alongside the simplified version.
"""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter
from fastapi import HTTPException
from pydantic import BaseModel

from problem1_rag.logging_config import Timer, new_trace_id
from .simplify import (
    MAX_TEXT_CHARS,
    contains_blocklisted_word,
    simplify,
)

router = APIRouter(prefix="/learn", tags=["problem4-inclusive-learning"])

_SAMPLES_DIR = Path(__file__).resolve().parent / "sample_passages"
SAMPLE_FILE = _SAMPLES_DIR / "science-water-cycle.txt"


class SimplifyRequest(BaseModel):
    text: str
    age_group: str | None = None
    highlight_keywords: bool = True


@router.post("/simplify")
def simplify_endpoint(body: SimplifyRequest):
    trace_id = new_trace_id()
    text = (body.text or "").strip()
    if not text:
        raise HTTPException(
            status_code=400, detail="Empty text: a passage is required.")
    if len(text) > MAX_TEXT_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Text is too long; limit is {MAX_TEXT_CHARS} characters.",
        )
    if body.age_group is not None and body.age_group not in ("7-9", "10-12"):
        raise HTTPException(
            status_code=400,
            detail="age_group must be '7-9' or '10-12'.",
        )
    bad = contains_blocklisted_word(text)
    if bad:
        raise HTTPException(
            status_code=400,
            detail="Text contains a word this tool does not accept for "
                   "young readers.",
        )
    with Timer("simplify", trace_id):
        result = simplify(text, body.age_group, body.highlight_keywords)
    return {"trace_id": trace_id, **result}


@router.get("/sample")
def sample_endpoint():
    """One sample passage and its expected simplified output, for
    the demo: the water-cycle passage, simplified in fallback mode
    (no key needed), so the expected output is deterministic."""
    trace_id = new_trace_id()
    text = SAMPLE_FILE.read_text(encoding="utf-8").strip()
    with Timer("simplify", trace_id):
        expected = simplify(text, "7-9", highlight_keywords=True)
    return {"trace_id": trace_id, "text": text, "age_group": "7-9",
            "expected": expected}
