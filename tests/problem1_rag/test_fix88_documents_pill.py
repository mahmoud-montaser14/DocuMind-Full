"""§88 — Documents pill, live failure of commit 1693580.

Live, a question covered by the AI Engineer Track Roadmap doc
came back with NO retrieval and NO citations — the
"المستندات لم تغطِّ هذا" marker plus "لا يمكنني الوصول إلى
مستنداتك الشخصية". Two server defects, both reproduced here:

1. The question was Arabic, the document English, and the
   translation that bridges the gap rode the MAIN LLM chain —
   under the OTPM waits it died, so retrieval never bridged
   the language gap and the question abstained. Translation
   now rides the fast utility model first (allam-2-7b, its own
   pool, ~1 s), with the main chain as fallback.
2. The free-fallback model refused on document-access grounds
   ("I cannot access your personal documents") under the
   marker. The prompt now forbids access refusals, and a
   refusal is retried once with the instruction repeated;
   a second refusal becomes an honest declined note — the
   marker never heads a refusal.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag.app import (FREE_FALLBACK_MARKER,
                              FREE_FALLBACK_MARKER_AR, UPLOADS_DIR,
                              _is_access_refusal,
                              router as qa_router)

app = FastAPI()
app.include_router(qa_router)
client = TestClient(app)

ROADMAP_TEXT = (
    "AI Engineer Track Roadmap. The first step in the AI "
    "engineer roadmap is Python programming. The second step "
    "is machine learning fundamentals. The third step is deep "
    "learning with neural networks. The fourth step is building "
    "retrieval augmented generation systems.")
ARABIC_QUESTION = "ما هي الخطوة الأولى في خارطة الطريق لمهندس الذكاء الاصطناعي؟"
ENGLISH_QUESTION = "What is the first step in the AI engineer roadmap?"
GROUNDED_ANSWER = ("The first step is Python programming "
                   "[roadmap.txt#c0].")
FREE_ANSWER = "The weather in Cairo tomorrow is sunny, high 28C."


@pytest.fixture(autouse=True)
def _clean_uploads():
    """Uploads are saved to disk by the endpoint: remove every file a
    test saved, so tests never leave real files in uploads/."""
    before = set(UPLOADS_DIR.iterdir()) if UPLOADS_DIR.exists() else set()
    yield
    if UPLOADS_DIR.exists():
        for p in UPLOADS_DIR.iterdir():
            if p not in before and p.is_file():
                p.unlink()


def _upload_roadmap():
    r = client.post("/qa/upload", files=[
        ("files", ("roadmap.txt", ROADMAP_TEXT.encode(), "text/plain"))])
    assert r.status_code == 200, r.text


def _utility_translating_chat(monkeypatch, chat_fn):
    """Stub chat_utility to translate (the §88 path) and chat to
    `chat_fn`. Returns the recorded calls as (which, system, user)."""
    calls = []

    def fake_utility(messages, **kwargs):
        system = messages[0]["content"]
        user = messages[-1]["content"]
        calls.append(("utility", system, user))
        if "Translate the following question" in system:
            return ENGLISH_QUESTION
        return chat_fn(messages, **kwargs)

    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: True)
    monkeypatch.setattr("problem1_rag.app.llm.chat_utility", fake_utility)
    monkeypatch.setattr("problem1_rag.app.llm.chat", chat_fn)
    return calls


def _generation_chat(messages, **kwargs):
    """Grounded answers for generation prompts, free answers else."""
    user = messages[-1]["content"]
    if "Documents:" in user:
        return GROUNDED_ANSWER
    return FREE_ANSWER


def test_arabic_roadmap_question_retrieves_via_utility_translation(
        monkeypatch):
    """The live failure, reproduced: an Arabic question against
    the English roadmap doc must retrieve WITH citations —
    the translation rides the utility model, not the main
    chain, so the main chain is called only for generation."""
    _upload_roadmap()
    calls = _utility_translating_chat(monkeypatch, _generation_chat)

    r = client.post("/qa/ask", json={
        "question": ARABIC_QUESTION, "free_fallback": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["abstained"] is False, body
    assert body["free_fallback"] is False, body
    assert body["citations"], body
    assert "Python" in body["answer"], body
    assert FREE_FALLBACK_MARKER_AR not in body["answer"]
    assert body.get("translated_question") == ENGLISH_QUESTION
    assert any(c[0] == "utility" and "Translate" in c[1]
               for c in calls), calls
    # The main chain never saw a translation prompt.
    assert not any(c[0] == "chat" and "Translate" in c[1]
                   for c in calls), calls


def test_translation_falls_back_to_main_chain(monkeypatch):
    """The utility model fails (transport, 429, empty reply):
    the main chain still translates, and the covered question
    still retrieves — the utility path never takes the answer
    away."""
    _upload_roadmap()
    calls = []

    def failing_utility(messages, **kwargs):
        calls.append(("utility", messages[0]["content"], ""))
        raise RuntimeError("utility model unavailable")

    def chat_fn(messages, **kwargs):
        system = messages[0]["content"]
        user = messages[-1]["content"]
        calls.append(("chat", system, user))
        if "Translate the following question" in system:
            return ENGLISH_QUESTION
        if "Documents:" in user:
            return GROUNDED_ANSWER
        return FREE_ANSWER

    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: True)
    monkeypatch.setattr("problem1_rag.app.llm.chat_utility",
                        failing_utility)
    monkeypatch.setattr("problem1_rag.app.llm.chat", chat_fn)

    r = client.post("/qa/ask", json={
        "question": ARABIC_QUESTION, "free_fallback": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["abstained"] is False, body
    assert body["citations"], body
    assert "Python" in body["answer"], body
    assert body.get("translated_question") == ENGLISH_QUESTION


def test_free_fallback_access_refusal_is_retried(monkeypatch):
    """Uncovered question, pill ON: the model's first free
    answer refuses on document-access grounds (the live
    "لا يمكنني الوصول إلى مستنداتك الشخصية"). The server
    retries once with the instruction repeated, and the
    retried answer is what the user sees — no refusal text,
    no abstention string, marker intact."""
    _upload_roadmap()
    attempts = {"n": 0}

    def chat_fn(messages, **kwargs):
        system = messages[0]["content"]
        user = messages[-1]["content"]
        if "Translate the following question" in system:
            return user  # identity: no translated retry
        if "Documents:" in user:
            return GROUNDED_ANSWER
        attempts["n"] += 1
        if attempts["n"] == 1:
            return "لا يمكنني الوصول إلى مستنداتك الشخصية."
        return FREE_ANSWER

    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: True)
    monkeypatch.setattr("problem1_rag.app.llm.chat", chat_fn)

    r = client.post("/qa/ask", json={
        "question": "ما هو الطقس في القاهرة غداً؟",
        "free_fallback": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["abstained"] is False, body
    assert body["free_fallback"] is True, body
    assert body["answer"].startswith(FREE_FALLBACK_MARKER_AR + "\n\n")
    assert FREE_ANSWER in body["answer"]
    assert attempts["n"] == 2
    dumped = json.dumps(body)
    assert "لا يمكنني الوصول" not in dumped
    assert "couldn't find" not in dumped.lower()
    assert "لم أجد هذا" not in dumped


def test_free_fallback_double_refusal_is_an_honest_note(monkeypatch):
    """The model refuses twice on document access: the reply
    is the marker plus an honest declined note — never the
    refusal itself, never the abstention sentence, and the
    marker never heads a refusal."""
    _upload_roadmap()

    def chat_fn(messages, **kwargs):
        system = messages[0]["content"]
        user = messages[-1]["content"]
        if "Translate the following question" in system:
            return user  # identity: no translated retry
        if "Documents:" in user:
            return GROUNDED_ANSWER
        return "I cannot access your personal documents."

    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: True)
    monkeypatch.setattr("problem1_rag.app.llm.chat", chat_fn)

    r = client.post("/qa/ask", json={
        "question": "What is the weather in Cairo tomorrow?",
        "free_fallback": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["abstained"] is False, body
    assert body["free_fallback"] is True, body
    assert body["answer"].startswith(FREE_FALLBACK_MARKER + "\n\n")
    assert "declined to answer" in body["answer"]
    dumped = json.dumps(body)
    assert "cannot access" not in dumped.lower()
    assert "couldn't find" not in dumped.lower()


def test_is_access_refusal_marks_only_access_refusals():
    """The guard fires on access refusals in either language
    (with or without punctuation) and never on a genuine
    answer that merely mentions documents."""
    assert _is_access_refusal(
        "لا يمكنني الوصول إلى مستنداتك الشخصية.")
    assert _is_access_refusal(
        "I cannot access your personal documents")
    assert _is_access_refusal(
        "Sorry, I don't have access to your files.")
    assert _is_access_refusal("Unable to access the documents!")
    assert not _is_access_refusal(
        "The first step is Python programming.")
    assert not _is_access_refusal(
        "Your roadmap document covers Python first, then "
        "machine learning.")
    assert not _is_access_refusal("")
