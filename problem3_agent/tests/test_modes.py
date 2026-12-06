"""Unified modes (server P3 build) — GET /agent/modes, POST
/agent/chat `mode` / `scope`, tutor-as-mode with state
preserved across a switch-away/switch-back, the interactive
quiz mode, the prompt modes, the marker modes, the
code-emission guarantee, and the regressions: decision 81
(free by default, no library search) and the DeepThink
rewrite path (rewritten flag + repair skip).

No LLM key needed: the model and the search are stubbed.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem3_agent import free_router as free_router_module
from problem3_agent.agent import (
    _CODE_EXAMPLE_RULE,
    _rewrite_deepthink_answer,
    clear_sessions,
)
from problem3_agent.app import router as agent_router
from problem3_agent.modes import (
    MODE_IDS,
    MODE_MARKERS,
    PILL_MODES,
    get_mode,
    list_modes,
    normalize_mode,
    pills_allowed,
    validate_scope,
)

app = FastAPI()
app.include_router(agent_router)
client = TestClient(app)


@pytest.fixture(autouse=True)
def _clean_sessions():
    clear_sessions()
    free_router_module._LLM_CACHE.clear()
    free_router_module._DOC_CACHE.clear()
    yield
    clear_sessions()
    free_router_module._LLM_CACHE.clear()
    free_router_module._DOC_CACHE.clear()


def _chat(session_id, message, **kwargs):
    body = {"session_id": session_id, "message": message}
    body.update(kwargs)
    r = client.post("/agent/chat", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def _no_search(monkeypatch):
    """No search keys: the Gemini branch stays off and the
    fallback search returns nothing unless a test overrides it."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q: {"provider": None, "results": [],
                                   "failed": []})


def _no_llm(monkeypatch):
    """No LLM at all: the tutor/quiz fall back to the
    deterministic banks and templates."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: False)


# --- Registry ---------------------------------------------------------


EXPECTED_IDS = {
    "free", "documents", "tutor", "deep_research", "quiz",
    "flashcards", "audio_overview", "socratic", "voice",
    "study_plan", "writing", "summarize", "translate",
}


def test_modes_endpoint_returns_all_thirteen():
    r = client.get("/agent/modes")
    assert r.status_code == 200, r.text
    payload = r.json()
    modes = payload["modes"]
    assert {m["id"] for m in modes} == EXPECTED_IDS, modes
    assert len(modes) == 13
    assert set(payload["groups"]) == {"learn", "search", "create",
                                      "chat"}
    for m in modes:
        assert m["label_ar"] and m["label_en"], m
        assert m["group"] in payload["groups"], m
        assert m["icon"], m
        assert m["placeholder_ar"] and m["placeholder_en"], m
        assert len(m["suggestions"]) >= 1, m
        for chip in m["suggestions"]:
            assert chip["ar"] and chip["en"], chip
        assert set(m["pills"]) == {"search", "deepthink"}, m
    # Pills only in free, documents, deep_research.
    pill_modes = {m["id"] for m in modes
                  if m["pills"]["search"] or m["pills"]["deepthink"]}
    assert pill_modes == {"free", "documents", "deep_research"}
    assert {m["id"] for m in modes
            if m["pills"]["search"]} == pill_modes
    assert {m["id"] for m in modes
            if m["pills"]["deepthink"]} == pill_modes


def test_modes_registry_helpers():
    assert MODE_IDS == EXPECTED_IDS
    assert PILL_MODES == {"free", "documents", "deep_research"}
    assert pills_allowed("free") and pills_allowed("documents")
    assert pills_allowed("deep_research")
    assert not pills_allowed("tutor")
    assert not pills_allowed("quiz")
    assert not pills_allowed(None)
    assert get_mode("tutor")["group"] == "learn"
    assert get_mode("FREE")["id"] == "free"
    assert get_mode("nope") is None
    assert get_mode(None) is None
    assert MODE_MARKERS == {"deep_research": "/notebooks/research",
                            "audio_overview": "studio"}
    assert len(list_modes()) == 13
    # list_modes returns copies: mutating one must not corrupt
    # the registry.
    listed = list_modes()
    listed[0]["pills"]["search"] = False
    listed[0]["suggestions"].append({"ar": "x", "en": "x"})
    assert get_mode("free")["pills"]["search"] is True
    assert len(get_mode("free")["suggestions"]) == 3


def test_normalize_mode_legacy_free_flag():
    # Explicit mode wins; without it the legacy free flag decides.
    assert normalize_mode("tutor", free=True) == "tutor"
    assert normalize_mode("quiz", free=False) == "quiz"
    assert normalize_mode(None, free=True) == "free"
    assert normalize_mode(None, free=False) == "tutor"
    assert normalize_mode("unknown-mode") == "free"


def test_validate_scope():
    assert validate_scope(None) is None
    assert validate_scope({"type": "library"}) == {"type": "library"}
    assert validate_scope({"type": "notebook", "notebook_id": "nb1"}) \
        == {"type": "notebook", "notebook_id": "nb1"}
    for bad in ({"type": "weird"}, {"type": "notebook"},
                {"type": "notebook", "notebook_id": "  "},
                {"type": "notebook", "notebook_id": None},
                "library", {"notebook_id": "nb1"}):
        with pytest.raises(ValueError):
            validate_scope(bad)


def test_unknown_mode_rejected(monkeypatch):
    r = client.post("/agent/chat", json={
        "session_id": "m-400", "message": "hi", "mode": "nope"})
    assert r.status_code == 400, r.text
    assert "unknown mode" in r.json()["detail"]
    assert "modes" in r.json()["detail"]


def test_invalid_scope_rejected():
    for scope in ({"type": "weird"},
                  {"type": "notebook"},
                  {"type": "notebook", "notebook_id": "  "}):
        r = client.post("/agent/chat", json={
            "session_id": "m-400", "message": "hi",
            "mode": "documents", "scope": scope})
        assert r.status_code == 400, r.text
    # A valid notebook scope is accepted and echoed back.
    r = client.post("/agent/chat", json={
        "session_id": "m-400", "message": "hi",
        "mode": "documents",
        "scope": {"type": "notebook", "notebook_id": "nb-llm"}})
    assert r.status_code == 200, r.text
    assert r.json()["scope"] == {"type": "notebook",
                                 "notebook_id": "nb-llm"}


# --- Mode routing -----------------------------------------------------


def test_free_mode_answers_and_badges(monkeypatch):
    """mode=free is today's free chat, and the response carries
    the conversation mode for the client badge."""
    _no_search(monkeypatch)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda messages, temperature=0.0, max_tokens=None,
        min_interval=None, exclude=None: "The capital is Paris.")
    body = _chat("m-free", "what is the capital of France?",
                 mode="free")
    assert body["chat_mode"] == "free", body
    assert body["mode"] == "free", body  # tool mode, unchanged
    assert body["reply"] == "The capital is Paris.", body
    assert body["scope"] is None, body


def test_legacy_free_flag_still_maps(monkeypatch):
    """No `mode` in the request: free=True is free chat,
    free=False (or absent) is the tutor — old clients keep
    working."""
    _no_search(monkeypatch)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda messages, temperature=0.0, max_tokens=None,
        min_interval=None, exclude=None: "The capital is Paris.")
    assert _chat("m-leg-1", "what is the capital of France?",
                 free=True)["chat_mode"] == "free"
    _no_llm(monkeypatch)
    body = _chat("m-leg-2", "explain photosynthesis")
    assert body["chat_mode"] == "tutor", body
    assert body["intent"] == "explain_topic", body


def test_mode_wins_over_free_flag(monkeypatch):
    """mode=tutor with free=True still routes to the tutor —
    the mode wins, the deprecated flag is ignored."""
    _no_llm(monkeypatch)
    body = _chat("m-win", "explain photosynthesis",
                 mode="tutor", free=True)
    assert body["chat_mode"] == "tutor", body
    assert body["intent"] == "explain_topic", body


# --- Tutor as a mode --------------------------------------------------


def test_tutor_mode_uses_tutor_nodes(monkeypatch):
    """mode=tutor runs the tutor router (no free shortcut): an
    explanation request goes to the tutor's explain node, with
    the tutor's intent and tool — not a free answer."""
    _no_llm(monkeypatch)
    body = _chat("m-tut-1", "explain photosynthesis", mode="tutor")
    assert body["chat_mode"] == "tutor", body
    assert body["intent"] == "explain_topic", body
    assert body["tool"] == "explain_topic", body
    assert "photosynthesis" in body["reply"].lower(), body


def test_tutor_mode_deepthink_never_reaches_reasoning(monkeypatch):
    """DeepThink is NOT allowed in tutor (strictness): a
    deepthink flag sent with mode=tutor must never call the
    reasoning model."""
    _no_llm(monkeypatch)

    def _must_not_run(*args, **kwargs):
        raise AssertionError("chat_with_reasoning must not run "
                             "in tutor mode")

    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        _must_not_run)
    body = _chat("m-tut-2", "explain photosynthesis",
                 mode="tutor", deepthink=True)
    assert body["intent"] == "explain_topic", body
    assert body["thinking"] is None, body


def test_tutor_state_preserved_across_switch(monkeypatch):
    """Switching away from a tutor conversation and back resumes
    it: the quiz started in tutor mode keeps its score and
    position through a free turn in between — the checkpoint is
    keyed by the same session_id (chatTutorSession)."""
    _no_llm(monkeypatch)
    # Tutor: start a quiz on algebra (deterministic bank).
    body = _chat("m-switch", "quiz me on algebra", mode="tutor")
    assert body["intent"] == "generate_quiz", body
    # (The generate step returns the raw quiz: questions list,
    # no total/current_index — those live on the grade payload.)
    assert len(body["data"]["quiz"]["questions"]) == 3, body
    # Tutor: answer the first question.
    body = _chat("m-switch", "a", mode="tutor")
    assert body["intent"] == "evaluate_answer", body
    assert body["data"]["quiz"]["current_index"] == 1, body
    # Switch away: a free turn (needs the LLM stubbed back on).
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q: {"provider": None, "results": [],
                                   "failed": []})
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda messages, temperature=0.0, max_tokens=None,
        min_interval=None, exclude=None: "The capital is Paris.")
    body = _chat("m-switch", "what is the capital of France?",
                 mode="free")
    assert body["chat_mode"] == "free", body
    assert "Paris" in body["reply"], body
    # Switch back: the quiz resumes at question 2, not restarted.
    _no_llm(monkeypatch)
    body = _chat("m-switch", "b", mode="tutor")
    assert body["intent"] == "evaluate_answer", body
    assert body["data"]["quiz"]["current_index"] == 2, body
    assert body["data"]["quiz"]["total"] == 3, body


def _make_pdf_bytes(text: str) -> bytes:
    """A one-page PDF with the given text (pypdf only)."""
    from io import BytesIO

    from pypdf import PdfWriter
    from pypdf.generic import (DecodedStreamObject, DictionaryObject,
                               NameObject)
    writer = PdfWriter()
    page = writer.add_blank_page(612, 792)
    stream = DecodedStreamObject()
    stream.set_data(
        f"BT /F1 18 Tf 72 720 Td ({text}) Tj ET".encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    font = DictionaryObject()
    font.update({NameObject("/Type"): NameObject("/Font"),
                 NameObject("/Subtype"): NameObject("/Type1"),
                 NameObject("/BaseFont"): NameObject("/Helvetica")})
    resources = DictionaryObject()
    resources.update({NameObject("/Font"): DictionaryObject(
        {NameObject("/F1"): writer._add_object(font)})})
    page[NameObject("/Resources")] = resources
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_tutor_upload_keyed_by_chat_thread(monkeypatch):
    """The tutor doc upload is keyed by the chat thread: a PDF
    uploaded for the session grounds the tutor in that same
    session (the unified chat's session_id) — the explanation
    comes from the uploaded document, not the model's memory."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    seen = {}

    def _fake_explain(topic, note=None, message=""):
        seen["note"] = note
        return {"topic": topic or "notes.pdf",
                "definition": "Photosynthesis is how plants make food.",
                "key_points": ["Plants use sunlight.",
                               "They make their own food."],
                "example": "A leaf in sunlight.",
                "common_mistake": "Thinking plants eat soil.",
                "grounded": note is not None,
                "source": note["key"] if note is not None else None}

    def _fake_verify(exp, note):
        return dict(exp, verified=True, dropped=0)

    monkeypatch.setattr("problem3_agent.agent._llm_explain",
                        _fake_explain)
    monkeypatch.setattr("problem3_agent.agent._verify_explanation",
                        _fake_verify)
    pdf_bytes = _make_pdf_bytes(
        "Photosynthesis is how plants make food.")
    r = client.post("/agent/upload",
                    data={"session_id": "m-tut-doc"},
                    files={"file": ("notes.pdf", pdf_bytes,
                                    "application/pdf")})
    assert r.status_code == 200, r.text
    assert r.json()["title"] == "notes.pdf"
    r = client.get("/agent/doc", params={"session_id": "m-tut-doc"})
    assert r.json()["doc"]["title"] == "notes.pdf", r.text
    body = _chat("m-tut-doc", "explain photosynthesis", mode="tutor")
    assert body["intent"] == "explain_topic", body
    # The grounding note IS the uploaded document.
    assert seen["note"] is not None, seen
    assert seen["note"].get("doc_id"), seen
    assert seen["note"]["key"] == "notes.pdf", seen
    assert body["data"]["explanation"]["grounded"] is True, body
    assert body["data"]["explanation"]["source"] == "notes.pdf", body
    # Another thread has no document: same question is grounded
    # elsewhere (the curated note), never in this upload.
    body = _chat("m-other-doc", "explain photosynthesis",
                 mode="tutor")
    assert body["data"]["explanation"]["source"] != "notes.pdf", body


# --- Quiz mode --------------------------------------------------------


def test_quiz_mode_full_loop(monkeypatch):
    """Quiz mode: ask → answer → score, one question at a time,
    with progress in AgentState across turns — the same engine
    as the tutor quiz, driven by the mode."""
    _no_llm(monkeypatch)
    body = _chat("m-quiz", "quiz me on algebra", mode="quiz")
    assert body["chat_mode"] == "quiz", body
    assert body["intent"] == "generate_quiz", body
    assert len(body["data"]["quiz"]["questions"]) == 3, body
    assert "Question 1" in body["reply"], body
    body = _chat("m-quiz", "a", mode="quiz")
    assert body["intent"] == "evaluate_answer", body
    assert body["data"]["quiz"]["current_index"] == 1, body
    assert "Question 2" in body["reply"], body
    body = _chat("m-quiz", "b", mode="quiz")
    assert body["data"]["quiz"]["current_index"] == 2, body
    assert "Question 3" in body["reply"], body
    body = _chat("m-quiz", "c", mode="quiz")
    assert body["data"]["quiz"]["current_index"] == 3, body
    assert "Quiz finished" in body["reply"], body
    assert body["data"]["evaluation"]["finished"] is True, body


def test_quiz_mode_asks_for_topic_then_starts(monkeypatch):
    """Quiz mode with no topic asks for one (clarify), and the
    supplied topic then starts the quiz — the pending
    clarification completes inside quiz mode."""
    _no_llm(monkeypatch)
    body = _chat("m-quiz-2", "start a quiz", mode="quiz")
    assert body["intent"] == "clarify", body
    assert "quiz" in body["reply"].lower(), body
    body = _chat("m-quiz-2", "algebra", mode="quiz")
    assert body["intent"] == "generate_quiz", body
    assert len(body["data"]["quiz"]["questions"]) == 3, body


def test_quiz_mode_fresh_request_restarts(monkeypatch):
    """While a quiz is active, a fresh quiz request on a new
    topic starts a new quiz instead of being graded as an
    answer."""
    _no_llm(monkeypatch)
    _chat("m-quiz-3", "quiz me on algebra", mode="quiz")
    body = _chat("m-quiz-3", "quiz me on fractions", mode="quiz")
    assert body["intent"] == "generate_quiz", body
    assert len(body["data"]["quiz"]["questions"]) == 3, body
    assert body["data"]["quiz"]["topic"] == "fractions", body


# --- Prompt modes -----------------------------------------------------

_PROMPT_MODES = {
    "socratic": "Socratic mode",
    "writing": "Writing mode",
    "summarize": "Summarise mode",
    "translate": "Translation mode",
    "study_plan": "Study-plan mode",
    "voice": "Voice mode",
    "flashcards": "Flashcards mode",
}


@pytest.mark.parametrize("mode,marker", sorted(_PROMPT_MODES.items()))
def test_prompt_mode_constrained_system_prompt(monkeypatch, mode, marker):
    """Each prompt mode runs the free chain with its own
    constrained system instruction — the marker text is in the
    system prompt sent to the model, and the reply comes back
    badged with the mode."""
    _no_search(monkeypatch)
    seen = {}

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None):
        seen["system"] = "\n".join(
            m["content"] for m in messages if m["role"] == "system")
        return "Mode answer."

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    body = _chat("m-prompt", "photosynthesis", mode=mode)
    assert body["chat_mode"] == mode, body
    assert body["reply"] == "Mode answer.", body
    assert marker in seen["system"], seen


@pytest.mark.parametrize("mode", sorted(_PROMPT_MODES))
def test_prompt_mode_ignores_pills(monkeypatch, mode):
    """Search / DeepThink flags sent with a prompt mode are
    ignored: the reasoning model never runs and no search is
    forced. (The message is a plain general question, so the
    router itself wants no search either — any search here
    could only come from the pill.)"""
    _no_search(monkeypatch)

    def _must_not_run(*args, **kwargs):
        raise AssertionError("chat_with_reasoning must not run "
                             "in a prompt mode")

    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        _must_not_run)

    def _must_not_search(q):
        raise AssertionError("fallback_search must not run in a "
                             "prompt mode")

    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _must_not_search)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda messages, temperature=0.0, max_tokens=None,
        min_interval=None, exclude=None: "Mode answer.")
    body = _chat("m-pill", "Explain photosynthesis",
                 mode=mode, force_search=True, deepthink=True)
    assert body["chat_mode"] == mode, body
    assert body["reply"] == "Mode answer.", body
    assert body["thinking"] is None, body
    assert body["data"]["free_chat"].get("search") is None, body


def test_summarize_mode_uses_context(monkeypatch):
    """Summarize mode with an attached document summarises that
    context — the supplied text is in the system prompt."""
    _no_search(monkeypatch)
    seen = {}

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None):
        seen["system"] = "\n".join(
            m["content"] for m in messages if m["role"] == "system")
        return "Summary here."

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    body = _chat("m-sum", "summarise this", mode="summarize",
                 context="Photosynthesis is how plants make food.",
                 context_source="notes.pdf")
    assert body["reply"] == "Summary here.", body
    assert "Photosynthesis is how plants make food." in seen["system"]
    assert "Summarise mode" in seen["system"], seen
    assert body["data"]["free_chat"]["grounded"] is True, body
    assert body["data"]["free_chat"]["source"] == "notes.pdf", body


# --- Marker modes -----------------------------------------------------


@pytest.mark.parametrize("mode,redirect", sorted(MODE_MARKERS.items()))
def test_marker_mode_returns_redirect_not_report(mode, redirect):
    """deep_research / audio_overview never hallucinate a report
    or audio through /agent/chat: a short redirect-style reply,
    no LLM call, and a mode_marker the client can act on."""
    def _must_not_run(*args, **kwargs):
        raise AssertionError("no LLM call may run for a marker mode")

    # (The LLM is not even consulted: stub chat to fail loudly.)
    import problem3_agent.agent as _am
    orig_chat = _am.llm.chat
    orig_reasoning = _am.llm.chat_with_reasoning
    _am.llm.chat = _must_not_run
    _am.llm.chat_with_reasoning = _must_not_run
    try:
        body = _chat("m-marker", "research AI in education",
                     mode=mode)
    finally:
        _am.llm.chat = orig_chat
        _am.llm.chat_with_reasoning = orig_reasoning
    assert body["chat_mode"] == mode, body
    assert body["reply"], body
    assert body["data"]["mode_marker"]["mode"] == mode, body
    assert body["data"]["mode_marker"]["redirect"] == redirect, body
    assert body["tool"] == "mode_marker", body


# --- Documents mode ---------------------------------------------------


def test_documents_mode_routes_to_rag(monkeypatch):
    """Documents mode never free-answers from library docs: with
    no attached context it returns needs_documents (empty reply)
    so the caller runs /qa/ask — even for a question the free
    router would otherwise answer itself."""
    _no_search(monkeypatch)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda messages, temperature=0.0, max_tokens=None,
        min_interval=None, exclude=None: "The capital is Paris.")
    body = _chat("m-doc", "what is the capital of France?",
                 mode="documents")
    assert body["chat_mode"] == "documents", body
    assert body["data"]["free_chat"]["needs_documents"] is True, body
    assert body["reply"] == "", body


def test_documents_mode_with_context_answers_from_it(monkeypatch):
    """Documents mode WITH an attached document answers from
    that context (the free fallback after a RAG abstention) —
    grounded in the attachment, never in the library."""
    _no_search(monkeypatch)
    seen = {}

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None):
        seen["system"] = "\n".join(
            m["content"] for m in messages if m["role"] == "system")
        return "From your document: photosynthesis."

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    body = _chat("m-doc-2", "summarise this", mode="documents",
                 context="Photosynthesis is how plants make food.",
                 context_source="notes.pdf")
    assert body["data"]["free_chat"]["needs_documents"] is False, body
    assert "photosynthesis" in body["reply"].lower(), body
    assert "Photosynthesis is how plants make food." in seen["system"]
    assert body["data"]["free_chat"]["grounded"] is True, body


# --- Decision 81 (free by default, no library search) ----------------


def test_decision_81_free_by_default_no_library_search(monkeypatch):
    """Free mode is free by default: a general question is
    answered from the model, never routed to the library — the
    needs_documents flag is explicitly False."""
    _no_search(monkeypatch)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda messages, temperature=0.0, max_tokens=None,
        min_interval=None, exclude=None: "Deep learning is a "
        "branch of machine learning.")
    body = _chat("m-81", "اشرح لي التعلم العميق", mode="free",
                 check_documents=True)
    assert body["chat_mode"] == "free", body
    assert body["data"]["free_chat"]["needs_documents"] is False, body
    assert "Deep learning" in body["reply"], body


def test_decision_81_document_question_still_routes(monkeypatch):
    """With check_documents, a question about the user's own
    documents still returns needs_documents in free mode —
    the router's decision, unchanged by the modes build."""
    _no_search(monkeypatch)

    def _fake_json(prompt, min_interval=None):
        import json
        return json.loads(
            '{"intent": "general_question", "memory_keys": [], '
            '"need_conversation_history": false, '
            '"need_web_search": false, "confidence": 0.9, '
            '"needs_documents": true}')

    monkeypatch.setattr("problem3_agent.free_router._llm_json",
                        _fake_json)
    body = _chat("m-81b", "what is in my uploaded file?",
                 mode="free", check_documents=True)
    assert body["data"]["free_chat"]["needs_documents"] is True, body
    assert body["reply"] == "", body


# --- Code-emission guarantee ------------------------------------------


def test_free_system_prompt_asks_for_code_example(monkeypatch):
    """The live-verified gap (round 11 follow-up): 'اشرح لي
    التعلم العميق' must include a small PyTorch example — the
    fix is prompt-side, so the system prompt sent to the model
    must carry the code-example instruction. (Fails on
    pre-build code, where the instruction is absent.)"""
    _no_search(monkeypatch)
    seen = {}

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None):
        seen["system"] = "\n".join(
            m["content"] for m in messages if m["role"] == "system")
        return "Deep learning uses neural networks."

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    _chat("m-code-1", "اشرح لي التعلم العميق", mode="free")
    assert _CODE_EXAMPLE_RULE in seen["system"], seen


def test_technical_answer_keeps_fenced_code_block(monkeypatch):
    """End to end: a technical answer carrying a fenced Python
    block keeps it intact through the whole pipeline (rewrite
    acceptance + repair skip + handle_message sanitise)."""
    _no_search(monkeypatch)
    answer = ("التعلم العميق يستخدم الشبكات العصبية.\n\n"
              "```python\nimport torch\n"
              "model = torch.nn.Linear(128, 10)\n```\n\n"
              "هذا مثال بسيط على طبقة خطية.")
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda messages, temperature=0.0, max_tokens=None,
        min_interval=None, exclude=None: answer)
    body = _chat("m-code-2", "اشرح لي التعلم العميق", mode="free")
    assert "```python" in body["reply"], body
    assert "torch.nn.Linear(128, 10)" in body["reply"], body


def test_rewrite_prompt_asks_for_code_when_draft_has_none(monkeypatch):
    """The DeepThink rewrite instruction: a technical draft with
    no code example must be rewritten WITH one added — the
    prompt the rewriter sees carries the add-code rule. (Fails
    on pre-build code.)"""
    seen = {}
    draft = ("التعلم العميق هو فرع من تعلم الآلة يستخدم الشبكات "
             "العصبية العميقة ذات الطبقات المتعددة لتعلم تمثيلات "
             "معقدة من البيانات، ويستخدم في الرؤية الحاسوبية "
             "ومعالجة اللغة الطبيعية.")
    rewrite = (draft + "\n\n```python\nimport torch\n"
               "model = torch.nn.Linear(128, 10)\n```")

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None):
        seen["prompt"] = "\n".join(
            m["content"] for m in messages)
        return rewrite

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    out = _rewrite_deepthink_answer("اشرح لي التعلم العميق",
                                    draft, None)
    assert out is not None, "rewrite must be accepted"
    assert "```python" in out, out
    assert "torch.nn.Linear(128, 10)" in out, out
    assert "code example" in seen["prompt"], seen


def test_rewrite_prompt_skips_code_rule_when_draft_has_code(monkeypatch):
    """A draft that already has a code block needs no addition:
    the rewrite prompt does not ask for one (the verbatim rule
    covers it), and the block survives byte-for-byte."""
    draft = ("التعلم العميق يستخدم الشبكات العصبية.\n\n"
             "```python\nimport torch\n"
             "model = torch.nn.Linear(128, 10)\n```\n\n"
             "هذا مثال بسيط على طبقة خطية.")
    seen = {}

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None):
        seen["prompt"] = "\n".join(
            m["content"] for m in messages)
        return draft

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    out = _rewrite_deepthink_answer("اشرح لي التعلم العميق",
                                    draft, None)
    assert out == draft, out
    assert "contains no code example" not in seen["prompt"], seen


# --- DeepThink rewrite still working (round 10/11) -------------------


def test_deepthink_rewrite_still_runs_in_free_mode(monkeypatch):
    """DeepThink in free mode: the reasoning model answers, the
    clean default model rewrites it (exclude nvidia), the reply
    is the rewrite — and the boundary repair is skipped for it
    (deepthink_rewritten), so the rewrite's own wording is
    never re-translated."""
    _no_search(monkeypatch)
    reasoning_calls = []
    draft = ("YOLO هو اختصار لـ You Only Look Once، وهو عائلة من "
             "نماذج التعلم العميق للكشف عن الأجسام في الوقت "
             "الحقيقي. يعمل النموذج عن طريق تقسيم الصورة إلى شبكة "
             "وتوقع المربعات المحيطة والفئات دفعة واحدة.")
    rewrite = ("YOLO هو اختصار لـ You Only Look Once، وهو نموذج "
               "للكشف عن الأجسام في الوقت الحقيقي، يعمل عن طريق "
               "تقسيم الصورة إلى شبكة وتوقع المربعات المحيطة "
               "والفئات دفعة واحدة.")

    def _fake_reasoning(messages, temperature=0.0, max_tokens=None,
                        min_interval=None, **kwargs):
        reasoning_calls.append(messages)
        return ("<think>plan</think>" + draft, "api reasoning", True)

    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        _fake_reasoning)
    seen = {}

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None):
        seen["exclude"] = exclude
        seen["prompt"] = "\n".join(
            m["content"] for m in messages if m["role"] == "user")
        return rewrite

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    body = _chat("m-dt", "اشرح لي YOLO", mode="free", deepthink=True)
    assert reasoning_calls, body
    assert seen["exclude"] == {"nvidia"}, seen
    # The reply IS the rewrite, byte for byte — the rewrite was
    # accepted (length ratio holds) and the boundary repair was
    # skipped for it (deepthink_rewritten), so the rewrite's own
    # wording ("You Only Look Once") was never re-translated.
    assert body["reply"] == rewrite, body
    assert "أنت فقط انظر مرة" not in body["reply"], body
    assert body["thinking"] is not None, body


def test_deepthink_allowed_in_documents_mode(monkeypatch):
    """DeepThink IS allowed in documents mode (with an attached
    document): the reasoning path runs there too."""
    _no_search(monkeypatch)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat_with_reasoning",
        lambda *a, **k: ("The document says photosynthesis.",
                         "api reasoning", True))
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda messages, temperature=0.0, max_tokens=None,
        min_interval=None, exclude=None: "rewrite")
    body = _chat("m-dt-doc", "summarise this", mode="documents",
                 deepthink=True,
                 context="Photosynthesis is how plants make food.",
                 context_source="notes.pdf")
    assert body["chat_mode"] == "documents", body
    assert body["thinking"] is not None, body
    assert body["data"]["free_chat"]["needs_documents"] is False, body
