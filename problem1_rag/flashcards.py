"""Flashcards + Anki export (decision 78): one-click flashcards
from a notebook's documents.

POST /notebooks/{id}/flashcards generates cards with ONE LLM
call (problem1's llm.chat, failover chain included), grounded
only in the notebook's own chunks — the prompt forbids facts
beyond the documents, and the questions are written in the
request's language (the topic endpoint) or the documents'
language (the notebook endpoint, which has no request). The cards are SAVED (the caller owns
them) and returned; GET lists the caller's saved cards for
that notebook, newest first; DELETE removes one. GET
/notebooks/{id}/flashcards/export.apkg builds a real .apkg
(genanki, pure Python) — one deck named after the notebook,
one model (front=question, back=answer) — and returns the raw
bytes as an attachment.

Auth: require_account_user on every route (401 anonymous when
configured; unconfigured Supabase -> GETs answer empty and
writes are 503, same as notebooks — there is no server to
sync to, and the browser stays local-only). A notebook of
another user reads exactly as absent (404); a card of another
user deletes exactly as absent (404). Supabase failures are
502 — a flashcards call that cannot reach the server must not
pretend success.

Honest limits: generation sees the notebook's chunks capped
at 12,000 chars (the notebooks._notebook_context cap), stated
in the prompt when the cap cuts; a card the model returns
malformed (empty question/answer, not an object) is dropped,
never saved; when nothing usable parses, the call is a 502,
not a fake deck — EXCEPT on the library topic path (§90),
where an uncovered topic falls back to general-knowledge
cards (grounded: false) instead of failing, because a study
deck about a normal topic is expected to exist; a notebook
deck never falls back, and an LLM failure (503) never does.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import uuid

import genanki
from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel

from . import llm
from .auth import Principal, require_account_user
from .notebooks import (
    EMPTY_NOTEBOOK_DETAIL, NO_LLM_DETAIL, _TRUNCATED_NOTE,
    _library_context_for_topic, _notebook_context, _notebook_or_404)
from .supabase_store import SupabaseError, supabase as _sb

router = APIRouter(tags=["flashcards"])

MAX_COUNT = 20
MAX_CARD_CHARS = 2000
EMPTY_CARDS_DETAIL = "This notebook has no flashcards yet."

# One fixed model for every deck (front=question, back=answer),
# so a card re-exported from another notebook keeps its shape.
_MODEL_ID = 1607392319
_MODEL = genanki.Model(
    _MODEL_ID, "DocuMind Flashcards",
    fields=[{"name": "Question"}, {"name": "Answer"}],
    templates=[{"name": "Card 1",
                "qfmt": "{{Question}}",
                "afmt": "{{FrontSide}}<hr id=\"answer\">{{Answer}}"}],
    css=".card { font-family: arial; font-size: 20px; "
        "text-align: center; }")

# Arabic cards keep technical terms in English in their
# standard form — never translated (the per-message language
# rule, change 5).
_AR_TERMS_RULE = (
    " When the cards are Arabic, write Arabic prose but keep "
    "technical terms in English in their standard form — "
    "never translate a technical term into Arabic.")

_GENERATE_SYSTEM = (
    "You write flashcards from the documents below in {lang}. "
    "Write {count_word} flashcards{topic} as JSON only: "
    "{{\"cards\": [{{\"question\": ..., \"answer\": ...}}]}}. "
    "Each question tests one fact from the documents; each "
    "answer is short — one sentence or a short phrase — and "
    "comes only from the documents. Never invent a fact that "
    "is not in the documents. Write the questions and answers "
    "in {lang}.{terms}{topic_rule}")

# §89 defect 1 (off-topic card 1 of 10): a topic deck grounded
# in the whole library can pull in an unrelated document (the
# live deck about "water cycle" opened with a card about a
# TEDx talk) and the model padded the deck with a card about
# it — "about {topic}" alone does not bind every card to the
# topic. A topic deck is about the topic only, and fewer
# on-topic cards beat a full deck with off-topic padding.
_TOPIC_RULE = (
    " Every card must be about {topic}: use only facts from "
    "the documents that are about the topic, and never turn "
    "a fact that is not about the topic into a card. If the "
    "documents hold fewer than {count} facts about the "
    "topic, write fewer cards rather than padding the deck "
    "with off-topic cards.")

# §90: the library topic endpoint falls back to general
# knowledge when the library does not cover the topic (see
# _generate_cards_general_knowledge and
# generate_topic_flashcards). The system prompt says so in
# plain words — there are no documents to ground in — and the
# topic rule still binds every card to the topic, so the
# fallback can never pad the deck with off-topic cards either.
_GENERATE_GENERAL_SYSTEM = (
    "You write flashcards about {topic} in {lang}, from your "
    "own general knowledge. "
    "Write {count_word} flashcards about {topic} as JSON only: "
    "{{\"cards\": [{{\"question\": ..., \"answer\": ...}}]}}. "
    "Each question tests one fact about the topic; each "
    "answer is short — one sentence or a short phrase — and "
    "correct. Write the questions and answers in {lang}.{terms}"
    "{topic_rule}")

# The topic rule for the general-knowledge prompt: the same
# every-card binding as _TOPIC_RULE, without any mention of
# documents (there are none on this path).
_TOPIC_RULE_GENERAL = (
    " Every card must be about {topic}. If you cannot write "
    "{count} distinct on-topic cards, write fewer cards rather "
    "than padding the deck with off-topic cards.")


class GenerateRequest(BaseModel):
    count: int = 10


class TopicGenerateRequest(BaseModel):
    """{"topic": ..., "notebook_id"?: ..., "count"?: ...} —
    decision 84: flashcards about a topic, optionally from
    one notebook. Without a notebook the cards are grounded
    in the library documents that cover the topic, and are
    NOT stored (there is no notebook to attach them to). The
    topic is required WITHOUT a notebook (there is nothing
    else to ground the cards in); WITH a notebook it is
    optional — the Studio tab generates from the whole
    notebook without asking for one, and must never fail
    with "topic must not be empty."""
    topic: str = ""
    notebook_id: str | None = None
    count: int = 10


def _generate_cards_from_text(text: str, truncated: bool,
                              count: int, topic: str | None = None,
                              source: str = "the notebook") \
        -> list[dict]:
    """One LLM call -> [{question, answer}], grounded only
    in `text`. The shared core of both generation endpoints:
    the notebook-bound one (Studio tab) and the topic one
    (unified modes). `topic` narrows the cards to that topic
    ("" when the whole context is the subject); `source`
    names where the text came from, for the prompt. The
    cards' language follows the TOPIC when one is given (an
    Arabic request gets Arabic cards even from English
    documents) and the documents otherwise — the notebook
    endpoint has no request. 502 when the model returns
    nothing usable; 503 (RuntimeError) when the LLM call
    itself fails."""
    lang = _request_language(topic, text)
    lang_name = "Arabic" if lang == "ar" else "English"
    topic = (topic or "").strip()
    topic_clause = (f" about {topic}" if topic else "")
    system = _GENERATE_SYSTEM.format(
        lang=lang_name,
        count_word=(f"up to {count}" if topic
                    else f"exactly {count}"),
        topic=topic_clause,
        terms=_AR_TERMS_RULE if lang == "ar" else "",
        topic_rule=(_TOPIC_RULE.format(topic=topic, count=count)
                    if topic else ""))
    user_prompt = f"Documents (from {source}):\n\n{text}"
    if truncated:
        user_prompt += f"\n\n{_TRUNCATED_NOTE}"
    try:
        reply = llm.chat(
            [{"role": "system", "content": system},
             {"role": "user", "content": user_prompt}],
            temperature=0.0, max_tokens=4096,
            timeout_s=25.0, max_attempts=1, min_interval=0.0)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    cards = _parse_cards(reply)
    if not cards:
        raise HTTPException(
            status_code=502,
            detail="The model did not return usable flashcards.")
    # §96 (P2-8): the requested count is enforced — a model
    # that returns 30 cards for a 10-card request no longer
    # inflates the deck (or the stored rows).
    return cards[:count]


def _generate_cards_general_knowledge(topic: str, count: int) \
        -> list[dict]:
    """One LLM call -> [{question, answer}] from the model's own
    general knowledge — no documents at all. The §90 fallback
    for the library topic endpoint when the library does not
    cover the topic: flashcards are a study tool, and a user
    asking for cards about a normal topic expects cards, not
    a 400/502. The topic rule still binds every card to the
    topic, and the language still follows the request (an
    Arabic topic gets Arabic cards). 502 when the model
    returns nothing usable; 503 (RuntimeError) when the LLM
    call itself fails — same contract as the grounded call."""
    topic = (topic or "").strip()
    lang = _request_language(topic, "")
    lang_name = "Arabic" if lang == "ar" else "English"
    system = _GENERATE_GENERAL_SYSTEM.format(
        lang=lang_name,
        count_word=f"up to {count}",
        topic=topic,
        terms=_AR_TERMS_RULE if lang == "ar" else "",
        topic_rule=_TOPIC_RULE_GENERAL.format(topic=topic,
                                              count=count))
    try:
        reply = llm.chat(
            [{"role": "system", "content": system},
             {"role": "user", "content": f"Topic: {topic}"}],
            temperature=0.0, max_tokens=4096,
            timeout_s=25.0, max_attempts=1, min_interval=0.0)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    cards = _parse_cards(reply)
    if not cards:
        raise HTTPException(
            status_code=502,
            detail="The model did not return usable flashcards.")
    # §96 (P2-8): see _generate_cards_from_text — the count
    # is enforced here too, on the general-knowledge path.
    return cards[:count]


@router.post("/notebooks/flashcards")
def generate_topic_flashcards(req: TopicGenerateRequest,
                              user: Principal = Depends(
                                  require_account_user)):
    """Generate cards about a topic: from one notebook's
    documents when notebook_id is given (stored, like the
    notebook-bound endpoint), otherwise from the library
    documents that cover the topic (returned only, stored
    false — there is no notebook to attach them to). 400
    when count is not 1–20 or the topic is empty without a
    notebook; 404 when the notebook is not the caller's; 503
    with no LLM; 502 when the model returns nothing usable or
    Supabase fails. With a notebook and no topic the cards
    cover the whole notebook (the Studio tab never asks for a
    topic) and are stored. Returns {"cards":
    [{question, answer, id?}], "stored": bool, "notebook_id":
    str | null, "grounded": bool} — the unstored cards carry
    no id.

    §90: "grounded" tells the client where the cards came
    from. A library topic the library does not cover falls
    back to the model's general knowledge (grounded false)
    instead of failing: flashcards are a study tool and a
    user asking for cards about a normal topic expects
    cards. The fallback runs when the library has no
    covering documents (the old 400) AND when the grounded
    call returns nothing usable — the model, told never to
    invent and never to pad off-topic, answers {"cards": []}
    when the retrieved documents hold no facts about the
    topic (the live water-cycle 502). A notebook deck never
    falls back: cards from a notebook are that notebook's
    sources by definition, so an uncovered notebook topic
    still 502s. An LLM failure (503) never falls back either
    — there is no second model to try.
    """
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Flashcards are not configured.")
    topic = (req.topic or "").strip()
    notebook_id = (req.notebook_id or "").strip() or None
    # The topic is required only when there is no notebook to
    # ground the cards in: with a notebook the whole notebook
    # is the subject (the Studio tab's "generate" needs no
    # topic at all — the live 0f85ac9 failure was exactly this
    # 400, "topic must not be empty.", from a Studio click).
    if not topic and notebook_id is None:
        raise HTTPException(status_code=400,
                            detail="topic must not be empty.")
    if not 1 <= req.count <= MAX_COUNT:
        raise HTTPException(
            status_code=400,
            detail=f"count must be 1–{MAX_COUNT}.")
    if not llm.available():
        raise HTTPException(status_code=503, detail=NO_LLM_DETAIL)
    if notebook_id is not None:
        text, truncated = _notebook_context(user, notebook_id)
        cards = _generate_cards_from_text(text, truncated, req.count,
                                          topic=topic,
                                          source="the notebook")
        try:
            rows = _sb.add_flashcards(cards, notebook_id,
                                      user.user_id, user.token)
        except SupabaseError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Supabase unavailable: {exc}") from exc
        return {"cards": [_card_shape(r) for r in rows], "stored": True,
                "notebook_id": notebook_id, "grounded": True}
    grounded = True
    try:
        text, truncated = _library_context_for_topic(user, topic)
        cards = _generate_cards_from_text(text, truncated, req.count,
                                          topic=topic,
                                          source="the library")
    except HTTPException as exc:
        # §90 fallback (library scope only): no covering
        # documents, or the grounded call returned nothing
        # usable — generate from general knowledge instead.
        # Anything else (an LLM failure is 503, a Supabase
        # failure is a 502 with a different detail) is a real
        # error and propagates untouched.
        if (exc.status_code == 400
                and "cover this topic" in (exc.detail or "")):
            cards = _generate_cards_general_knowledge(topic, req.count)
            grounded = False
        elif (exc.status_code == 502
                and "usable flashcards" in (exc.detail or "")):
            cards = _generate_cards_general_knowledge(topic, req.count)
            grounded = False
        else:
            raise
    return {"cards": cards, "stored": False,
            "notebook_id": None, "grounded": grounded}


@router.post("/notebooks/{notebook_id}/flashcards")
def generate_flashcards(notebook_id: str, req: GenerateRequest,
                        user: Principal = Depends(require_account_user)):
    """Generate cards from the notebook's documents: one LLM
    call, grounded only in those documents, then saved. 400
    when count is not 1–20 or the notebook is empty; 404 when
    the notebook is not the caller's; 503 with no LLM; 502
    when the model returns nothing usable or Supabase fails."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Flashcards are not configured.")
    if not 1 <= req.count <= MAX_COUNT:
        raise HTTPException(
            status_code=400,
            detail=f"count must be 1–{MAX_COUNT}.")
    if not llm.available():
        raise HTTPException(status_code=503, detail=NO_LLM_DETAIL)
    text, truncated = _notebook_context(user, notebook_id)
    cards = _generate_cards_from_text(text, truncated, req.count)
    try:
        rows = _sb.add_flashcards(cards, notebook_id,
                                  user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    return {"cards": [_card_shape(r) for r in rows]}


def _is_arabic(text: str) -> bool:
    """True when the text carries Arabic letters (script
    detection — the same rule the retrieval layer uses)."""
    return any("\u0600" <= ch <= "\u06ff" for ch in (text or ""))


_LATIN_RE = re.compile(r"[A-Za-z]")


def _request_language(topic: str | None, docs_text: str) -> str:
    """The cards' language follows the USER's request, never
    the documents: an Arabic topic gets Arabic cards even
    when every document is English. A topic with no Arabic
    script is English; a language-neutral topic (an acronym
    alone) or no topic at all falls back to the documents'
    language."""
    if _is_arabic(topic):
        return "ar"
    if topic and _LATIN_RE.search(topic):
        return "en"
    return "ar" if _is_arabic(docs_text) else "en"


def _parse_cards(reply: str) -> list[dict]:
    """The model's JSON reply, as [{question, answer}].

    Accepts {"cards": [...]} or a bare list; drops anything
    malformed (not an object, empty question or answer) instead
    of saving it; [] when the reply is not usable JSON at all.
    Questions and answers are capped at MAX_CARD_CHARS."""
    text = (reply or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return []
    if isinstance(parsed, dict):
        items = parsed.get("cards")
    elif isinstance(parsed, list):
        items = parsed
    else:
        return []
    if not isinstance(items, list):
        return []
    out = []
    for item in items:
        if not isinstance(item, dict):
            continue
        question = item.get("question")
        answer = item.get("answer")
        if not isinstance(question, str) or not isinstance(answer, str):
            continue
        question = question.strip()
        answer = answer.strip()
        if not question or not answer:
            continue
        out.append({"question": question[:MAX_CARD_CHARS],
                    "answer": answer[:MAX_CARD_CHARS]})
    return out


def _card_shape(row: dict) -> dict:
    return {"id": row["id"], "question": row["question"],
            "answer": row["answer"]}


def _deck_id(notebook_id: str) -> int:
    """A stable Anki deck id for one notebook (1..2**31-1),
    derived from the notebook id — re-exporting the same
    notebook reuses the same deck."""
    digest = hashlib.sha256(notebook_id.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % (2 ** 31 - 1) + 1


def _build_apkg(title: str, notebook_id: str,
                cards: list[dict]) -> bytes:
    """The .apkg bytes: one deck named after the notebook,
    one note per card (front=question, back=answer). genanki
    writes a zip (collection.anki2 + media); a BytesIO keeps
    it in memory, nothing touches disk."""
    deck = genanki.Deck(_deck_id(notebook_id), title)
    for card in cards:
        deck.add_note(genanki.Note(
            model=_MODEL,
            fields=[card["question"], card["answer"]]))
    buf = io.BytesIO()
    genanki.Package(deck).write_to_file(buf)
    return buf.getvalue()


def _apkg_filename(title: str) -> str:
    """An attachment filename from the notebook title:
    ASCII-only (Content-Disposition safe), anything else
    falls back to "flashcards"."""
    safe = "".join(ch if ch.isalnum() or ch in " -_" else "_"
                   for ch in (title or "")).strip()
    safe = safe.replace(" ", "_").strip("_")
    safe = safe.encode("ascii", "ignore").decode("ascii")
    return f"{safe or 'flashcards'}.apkg"


@router.get("/notebooks/{notebook_id}/flashcards")
def list_flashcards(notebook_id: str,
                    user: Principal = Depends(require_account_user)):
    """The caller's saved cards for the notebook, newest
    first — or 404 when the notebook is not theirs."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        return {"cards": []}
    _notebook_or_404(user, notebook_id)
    try:
        rows = _sb.list_flashcards(notebook_id, user.user_id,
                                   user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    return {"cards": [_card_shape(r) for r in rows]}


@router.delete("/flashcards/{card_id}")
def delete_flashcard(card_id: str,
                     user: Principal = Depends(require_account_user)):
    """Delete one card. A card the caller does not own — or a
    malformed id — is treated exactly as absent (404)."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Flashcards are not configured.")
    try:
        uuid.UUID(card_id)
    except (ValueError, AttributeError):
        raise HTTPException(
            status_code=404,
            detail=f"Unknown flashcard '{card_id}'.") from None
    try:
        row = _sb.delete_flashcard(card_id, user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown flashcard '{card_id}'.")
    return {"id": card_id}


@router.get("/notebooks/{notebook_id}/flashcards/export.apkg")
def export_flashcards(notebook_id: str,
                      user: Principal = Depends(require_account_user)):
    """The notebook's saved cards as a real .apkg (one deck
    named after the notebook), returned as raw bytes with an
    attachment filename. 400 when there are no cards yet; 404
    when the notebook is not the caller's."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Flashcards are not configured.")
    notebook = _notebook_or_404(user, notebook_id)
    try:
        rows = _sb.list_flashcards(notebook_id, user.user_id,
                                   user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    if not rows:
        raise HTTPException(status_code=400, detail=EMPTY_CARDS_DETAIL)
    title = notebook.get("title") or "flashcards"
    data = _build_apkg(title, notebook_id, rows)
    return Response(
        content=data, media_type="application/octet-stream",
        headers={"Content-Disposition":
                 f'attachment; filename="{_apkg_filename(title)}"'})
