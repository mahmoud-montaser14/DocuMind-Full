"""§96 — server fix round, problem1 side.

P0-2/P1-4: /qa/ask generation failure -> honest payload, never a
bare 500. P1-5: empty library + Documents pill -> free answer,
not a 400. P1-6: chat-sync stale PUT keeps the server copy.
P1-9: Orpheus per-day budget. P1-10: library relevance token
matching. P2-1: grounded /qa/ask carries `retrieved`. P2-6:
chat-sessions pagination. P2-7: metadata cap + citations shape.
F6: audio-overview synthesis budgets + diagnosable timeout.
F7: library-meta questions answer from the real documents.
E2: notebook study plans render a real table. E3: deep-research
library relevance — an off-topic report cites NO library doc
and carries the honest "nothing relevant" note.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag import app as qa_app
from problem1_rag import audio_overview as ao
from problem1_rag import chat_sync as chat_sync_module
from problem1_rag import deep_research as dr
from problem1_rag import notebooks as nb
from problem1_rag.app import FREE_FALLBACK_MARKER, UPLOADS_DIR
from problem1_rag.chat_sync import _validate_messages
from problem1_rag.orpheus_budget import (
    remaining as budget_remaining,
    reset_for_tests as budget_reset,
    try_consume,
)
from tests.problem1_rag.test_supabase_store import (
    FakeSupabase, _store_with_fake)

app = FastAPI()
app.include_router(qa_app.router)
app.include_router(chat_sync_module.router)
app.include_router(nb.router)
app.include_router(dr.router)
client = TestClient(app)

SAMPLES_1 = Path(__file__).resolve().parents[2] / "src" / "problem1_rag" / "sample_docs"
A = {"Authorization": "Bearer <redacted>"}
B = {"Authorization": "Bearer <redacted>"}
FREE_ANSWER = "The weather in Cairo tomorrow is sunny, high 28C."
GROUNDED_ANSWER = ("Annual leave is 21 days per year "
                   "[leave-policy.txt#c0].")
AI_EDU_TEXT = (
    "Artificial intelligence is transforming education. "
    "AI tutors help students learn, and education with AI is "
    "personalised for every student. Students also surf the web "
    "for learning resources.")


@pytest.fixture(autouse=True)
def _clean_uploads():
    before = set(UPLOADS_DIR.iterdir()) if UPLOADS_DIR.exists() else set()
    yield
    if UPLOADS_DIR.exists():
        for p in UPLOADS_DIR.iterdir():
            if p not in before and p.is_file():
                p.unlink()


def _clear_state():
    qa_app.store.clear()
    qa_app._history.clear()
    qa_app._loaded_files.clear()
    qa_app.stores.clear()
    qa_app._histories.clear()
    qa_app._notebook_histories.clear()
    qa_app._loaded_files_by_user.clear()


@pytest.fixture
def nb_env(monkeypatch):
    fake = FakeSupabase()
    sb = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb)
    monkeypatch.setattr("problem1_rag.notebooks._sb", sb)
    monkeypatch.setattr("problem1_rag.deep_research._sb", sb)
    monkeypatch.setattr("problem1_rag.library_meta._sb", sb)
    monkeypatch.setattr("problem1_rag.chat_sync._sb", sb)
    monkeypatch.setenv("SUPABASE_URL", "https://fake.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-service-key")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "test-anon-key")
    auth_client = httpx.Client(
        transport=httpx.MockTransport(fake.handler),
        base_url="https://fake.supabase.co")
    monkeypatch.setattr("problem1_rag.auth._client", auth_client)
    monkeypatch.setattr("problem1_rag.auth._cache", {})
    _clear_state()
    yield fake, sb
    _clear_state()


def _upload(headers, filename="notes.txt", text="hello world"):
    return client.post("/qa/upload", files=[
        ("files", (filename, text.encode(), "text/plain"))],
        headers=headers)


def _fake_chat_factory(grounded_reply):
    def fake_chat(messages, **kwargs):
        system = messages[0]["content"]
        user = messages[-1]["content"]
        if "Translate the following question" in system:
            return user
        if "Documents:" in user:
            return grounded_reply
        return FREE_ANSWER
    return fake_chat


def _stub_results(question, n=2):
    digest = hashlib.sha256(question.encode("utf-8")).hexdigest()[:8]
    return [{"title": f"Result {i + 1} on {question}",
             "snippet": f"Snippet {i + 1} about {question}.",
             "link": f"https://example.com/{digest}/{i + 1}",
             "content": f"Page content {i + 1} about {question}."}
            for i in range(n)]


@pytest.fixture
def research_env(nb_env, monkeypatch):
    fake, sb = nb_env

    def fake_chat(messages, **kwargs):
        system = messages[0]["content"]
        user_text = messages[1]["content"]
        if "sub-questions" in system:
            return json.dumps({"questions": [
                f"{user_text} — history",
                f"{user_text} — current state",
                f"{user_text} — outlook"]})
        if "research report" in system:
            topic = user_text.split("\n", 1)[0].removeprefix("Topic: ")
            return json.dumps({
                "title": f"Report: {topic}",
                "sections": [
                    {"title": "Background",
                     "text": "Background from the sources [1]."},
                    {"title": "Outlook",
                     "text": "Outlook from the sources [2]."}]})
        raise AssertionError("unexpected LLM call: " + system[:60])

    def fake_search(query, **kwargs):
        return {"provider": "serper",
                "results": _stub_results(query), "failed": []}

    monkeypatch.setattr(dr.llm, "available", lambda: True)
    monkeypatch.setattr(dr.llm, "chat", fake_chat)
    monkeypatch.setattr(dr, "fallback_search", fake_search)
    yield fake, sb


def _research_topic(headers, topic, notebook_id=None):
    body = {"topic": topic}
    if notebook_id is not None:
        body["notebook_id"] = notebook_id
    return client.post("/notebooks/research", headers=headers, json=body)


def _mk_notebook(headers, title="Study"):
    r = client.post("/notebooks", headers=headers, json={"title": title})
    assert r.status_code == 201, r.text
    return r.json()["id"]


# --- F7: library-meta questions ---------------------------------------


def test_meta_question_answers_from_real_documents(monkeypatch):
    """The live failure: "ما أهم النقاط في مستنداتي؟" fell back
    ungrounded with no citations. Now it answers from the
    ACTUAL library — titles + opening chunks, cited — with
    mode library-meta, never the generic free fallback."""
    for p in sorted(SAMPLES_1.glob("*.txt")):
        r = client.post("/qa/upload", files=[
            ("files", (p.name, p.read_bytes(), "text/plain"))])
        assert r.status_code == 200, r.text
    monkeypatch.setattr("problem1_rag.app.llm.available",
                        lambda: False)
    r = client.post("/qa/ask", json={
        "question": "ما أهم النقاط في مستنداتي؟",
        "free_fallback": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["mode"] == "library-meta", body
    assert body["abstained"] is False
    assert body["free_fallback"] is False
    assert body["citations"], body
    assert body["retrieved"], body
    # A real document from the uploaded samples is named.
    assert "leave-policy.txt" in body["answer"], body
    assert FREE_FALLBACK_MARKER not in body["answer"]
    assert "لم أجد هذا" not in body["answer"]


def test_meta_question_english_and_pill_off(monkeypatch):
    """Same behaviour in English, and with the pill OFF — a
    meta question is a grounded answer, not a free fallback,
    so the flag does not gate it."""
    for p in sorted(SAMPLES_1.glob("*.txt")):
        client.post("/qa/upload", files=[
            ("files", (p.name, p.read_bytes(), "text/plain"))])
    monkeypatch.setattr("problem1_rag.app.llm.available",
                        lambda: False)
    r = client.post("/qa/ask", json={
        "question": "summarize my documents"})
    assert r.status_code == 200, r.text
    assert r.json()["mode"] == "library-meta", r.json()


def test_topic_question_mentioning_a_document_is_not_meta(monkeypatch):
    """A topic question that merely mentions a document keeps
    its topic — it must NOT get the library-meta answer."""
    for p in sorted(SAMPLES_1.glob("*.txt")):
        client.post("/qa/upload", files=[
            ("files", (p.name, p.read_bytes(), "text/plain"))])
    monkeypatch.setattr("problem1_rag.app.llm.available",
                        lambda: False)
    r = client.post("/qa/ask", json={
        "question": "what does my document say about photosynthesis?",
        "free_fallback": True})
    assert r.status_code == 200, r.text
    assert r.json()["mode"] != "library-meta", r.json()
    assert r.json()["mode"] == "free-fallback", r.json()


# --- P1-5: empty library + pill ----------------------------------------


def test_empty_library_with_pill_goes_to_free_answer(monkeypatch):
    """Empty library + Documents pill + free_fallback -> a free
    answer with the marker, not a 400."""
    monkeypatch.setattr("problem1_rag.app.llm.available",
                        lambda: False)
    r = client.post("/qa/ask", json={
        "question": "What is the weather tomorrow?",
        "free_fallback": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["free_fallback"] is True
    assert body["mode"] == "free-fallback", body


# --- P1-4: generation failure is an honest payload ----------------------


def test_generation_failure_is_honest_not_a_500(monkeypatch):
    """Answerable retrieval, then the generation call raises:
    the response is the honest generation-failed payload in
    the same shape — never a bare 500."""
    for p in sorted(SAMPLES_1.glob("*.txt")):
        client.post("/qa/upload", files=[
            ("files", (p.name, p.read_bytes(), "text/plain"))])

    def flaky_chat(messages, **kwargs):
        if "Documents:" in messages[-1]["content"]:
            raise RuntimeError("provider down")
        return FREE_ANSWER

    monkeypatch.setattr("problem1_rag.app.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem1_rag.app.llm.chat", flaky_chat)
    r = client.post("/qa/ask", json={
        "question": "How many days of annual leave do employees get?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["mode"] == "generation-failed", body
    assert body["abstained"] is False
    assert body["retrieved"], body  # the chunks that grounded it
    assert "21" not in body["answer"]  # nothing invented


def test_generation_failure_with_pill_falls_back_free(monkeypatch):
    """Same failure with the pill ON: the free fallback answers
    instead of the error note."""
    for p in sorted(SAMPLES_1.glob("*.txt")):
        client.post("/qa/upload", files=[
            ("files", (p.name, p.read_bytes(), "text/plain"))])

    def flaky_chat(messages, **kwargs):
        if "Documents:" in messages[-1]["content"]:
            raise RuntimeError("provider down")
        return FREE_ANSWER

    monkeypatch.setattr("problem1_rag.app.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem1_rag.app.llm.chat", flaky_chat)
    r = client.post("/qa/ask", json={
        "question": "How many days of annual leave do employees get?",
        "free_fallback": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["mode"] == "free-fallback", body
    assert FREE_ANSWER in body["answer"]


# --- P2-1: grounded return carries retrieved -----------------------------


def test_grounded_return_carries_retrieved(monkeypatch):
    """The grounded answer carries the same `retrieved` list as
    the abstention branches, so clients render chunks without
    special-casing the success path."""
    for p in sorted(SAMPLES_1.glob("*.txt")):
        client.post("/qa/upload", files=[
            ("files", (p.name, p.read_bytes(), "text/plain"))])
    monkeypatch.setattr("problem1_rag.app.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem1_rag.app.llm.chat",
                        _fake_chat_factory(GROUNDED_ANSWER))
    r = client.post("/qa/ask", json={
        "question": "How many days of annual leave do employees get?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["mode"] == "llm-grounded", body
    assert body["retrieved"], body
    assert all("text" in chunk for chunk in body["retrieved"])
    assert body["citations"], body


# --- P1-6 / P2-6 / P2-7: chat sync ----------------------------------------


def test_stale_put_keeps_server_copy(nb_env):
    """A PUT whose array is strictly shorter than the server
    copy (and no newer timestamp) must not clobber it: the
    response says kept_server and the server messages stay."""
    short = [{"who": "user", "text": "hello"}]
    long = ([{"who": "user", "text": f"msg {i}"} for i in range(5)])
    r = client.put("/chat/sessions/s1", headers=A,
                   json={"title": "long", "messages": long})
    assert r.status_code == 200, r.text
    r = client.put("/chat/sessions/s1", headers=A,
                   json={"title": "stale", "messages": short})
    assert r.status_code == 200, r.text
    assert r.json().get("kept_server") is True, r.json()
    body = client.get("/chat/sessions", headers=A).json()
    assert len(body["sessions"][0]["messages"]) == 5


def test_newer_shorter_put_is_a_legitimate_trim(nb_env):
    """A shorter array WITH a newer timestamp is a legitimate
    trim (the user deleted messages) and goes through."""
    long = [{"who": "user", "text": f"msg {i}"} for i in range(5)]
    client.put("/chat/sessions/s2", headers=A,
               json={"title": "long", "messages": long})
    short = [{"who": "user", "text": "hello"}]
    r = client.put("/chat/sessions/s2", headers=A,
                   json={"title": "trimmed", "messages": short,
                         "updated_at": 9999999999.0})
    assert r.status_code == 200, r.text
    assert r.json().get("kept_server") is None, r.json()
    body = client.get("/chat/sessions", headers=A).json()
    assert len(body["sessions"][0]["messages"]) == 1


def test_sessions_pagination(nb_env):
    """limit/offset paginate; the paginated response adds
    `total`; without the params the shape is exactly the old
    one."""
    for i in range(3):
        client.put(f"/chat/sessions/p{i}", headers=A,
                   json={"title": f"c{i}",
                         "messages": [{"who": "user", "text": "hi"}]})
    body = client.get("/chat/sessions", headers=A).json()
    assert "total" not in body  # old shape unchanged
    assert len(body["sessions"]) == 3
    page = client.get("/chat/sessions?limit=2&offset=0",
                      headers=A).json()
    assert len(page["sessions"]) == 2 and page["total"] == 3
    page2 = client.get("/chat/sessions?limit=2&offset=2",
                       headers=A).json()
    assert len(page2["sessions"]) == 1 and page2["total"] == 3
    r = client.get("/chat/sessions?limit=0", headers=A)
    assert r.status_code == 400


def test_validate_messages_metadata_cap_and_shapes():
    """Metadata over ~4 KB is a 400; citations/sources must be
    lists of objects with scalar values only."""
    big = {"who": "bot", "text": "hi",
           "meta": {"blob": "x" * 5000}}
    with pytest.raises(Exception) as exc:
        _validate_messages([big])
    assert exc.value.status_code == 400
    bad_shape = {"who": "bot", "text": "hi",
                 "citations": [{"chunk_id": {"nested": True}}]}
    with pytest.raises(Exception) as exc:
        _validate_messages([bad_shape])
    assert exc.value.status_code == 400
    bad_list = {"who": "bot", "text": "hi", "sources": "not-a-list"}
    with pytest.raises(Exception) as exc:
        _validate_messages([bad_list])
    assert exc.value.status_code == 400
    # Thinking/audio are excluded from the cap: a large
    # DeepThink block passes validation.
    ok = {"who": "bot", "text": "hi",
          "thinking": "t" * 9000,
          "citations": [{"chunk_id": "c0", "doc_id": "d0"}]}
    assert _validate_messages([ok])[0]["thinking"] == "t" * 9000


# --- P1-9: Orpheus budget --------------------------------------------------


def test_orpheus_budget_caps_and_refuses(monkeypatch):
    """A small test limit: 3 units consume, the 4th refuses,
    and remaining() tracks it. The counter is per model."""
    monkeypatch.setenv("DOCUMIND_ORPHEUS_DAILY_LIMIT", "3")
    budget_reset()
    model = "canopylabs/orpheus-v1-english"
    assert try_consume(model) is True
    assert try_consume(model) is True
    assert try_consume(model) is True
    assert try_consume(model) is False
    assert budget_remaining(model) == 0
    assert try_consume("canopylabs/orpheus-arabic-saudi") is True
    budget_reset()


def test_synthesize_orpheus_refuses_when_budget_spent(monkeypatch):
    """With the day's budget spent, the overview refuses
    Orpheus with the honest budget note — and never sends a
    request the day cannot afford."""
    monkeypatch.setenv("DOCUMIND_ORPHEUS_DAILY_LIMIT", "1")
    budget_reset()
    assert try_consume("canopylabs/orpheus-v1-english") is True
    monkeypatch.setattr(
        ao, "_orpheus_config",
        lambda lang: {"api_key": "k",
                      "model": "canopylabs/orpheus-v1-english",
                      "voice": "autumn"})
    monkeypatch.setattr(
        ao, "_orpheus_request_chunk",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("must not be called")))
    audio, reason = ao._synthesize_orpheus(
        "Hello world, this is a test.", "en")
    assert audio is None
    assert "budget" in (reason or "").lower(), reason
    budget_reset()


# --- F6: synthesis budgets ---------------------------------------------------


def test_synthesis_budgets_fit_the_function_timeout():
    """§96 (F6, live): the old 20 s total / 12 s Orpheus budget
    could not speak a full overview — Orpheus abandoned
    mid-script and gTTS got ~8 s. The new budgets still fit
    under Vercel's ~60 s cap: script (≤15 s) + synthesis
    (≤40 s) = ≤55 s."""
    assert ao.SYNTH_TIMEOUT_SECONDS == 40.0
    assert ao.ORPHEUS_BUDGET_SECONDS == 25.0
    assert 15.0 + ao.SYNTH_TIMEOUT_SECONDS <= 55.0


def test_synthesis_timeout_keeps_the_causes(monkeypatch):
    """When the synthesis thread times out, the error keeps the
    accumulated causes (Orpheus's reason) instead of a bare
    'timed out' — the next failure must be diagnosable."""
    monkeypatch.setattr(ao, "SYNTH_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(
        ao, "_synthesize_orpheus",
        lambda script, lang: (None, "orpheus_failed: boom"))
    monkeypatch.setattr(
        ao, "_synthesize_gtts",
        lambda script, lang: time.sleep(2))
    audio, error = ao._synthesize("Hello world.", "en")
    assert audio is None
    assert "synthesis_timed_out" in error, error
    assert "orpheus_failed: boom" in error, error


# --- P1-10: library relevance token matching ---------------------------------


class _FakeSB:
    def __init__(self, docs, chunks):
        self._docs = docs
        self._chunks = chunks

    def live_documents(self, user_id, token):
        return self._docs

    def chunks_for(self, doc_ids, user_id, token):
        return self._chunks


def _user():
    from problem1_rag.auth import Principal
    return Principal(user_id="u1", token="t")


def test_library_relevance_needs_real_overlap(monkeypatch):
    """Token-set matching with word boundaries: topic "art"
    must NOT match a chunk about "part", and one incidental
    mention ("surf the web") must NOT cite the document."""
    monkeypatch.setattr(
        dr, "_sb", _FakeSB(
            [{"doc_id": "d1", "original_name": "notes.txt"}],
            [{"doc_id": "d1",
              "text": "This is part of the plan for the art show."}]))
    text, docs, ok = dr._library_context_best_effort(
        _user(), "art", ["art history", "art techniques"])
    # "art" occurs once, the title has no art, and the chunk
    # shares no distinctive aspect token: not relevant.
    assert text == "" and docs == [] and ok is True
    # A chunk that IS about art (the word recurs) counts.
    monkeypatch.setattr(
        dr, "_sb", _FakeSB(
            [{"doc_id": "d1", "original_name": "notes.txt"}],
            [{"doc_id": "d1",
              "text": "Art is expression. Great art moves people; "
                      "art history studies art across ages."}]))
    text, docs, ok = dr._library_context_best_effort(
        _user(), "art", ["art history", "art techniques"])
    assert docs == [{"doc_id": "d1", "title": "notes.txt"}]
    assert "Art is expression" in text


def test_library_relevance_stopwords_dropped(monkeypatch):
    """Stopwords never qualify: "the history of art" matches
    on history/art, not on "the"/"of"."""
    monkeypatch.setattr(
        dr, "_sb", _FakeSB(
            [{"doc_id": "d1", "original_name": "notes.txt"}],
            [{"doc_id": "d1",
              "text": "The history of art spans centuries of "
                      "painting and sculpture."}]))
    text, docs, ok = dr._library_context_best_effort(
        _user(), "the history of art",
        ["history of art", "art movements"])
    assert docs == [{"doc_id": "d1", "title": "notes.txt"}]


# --- E3: off-topic deep research ----------------------------------------------


def test_off_topic_research_cites_no_library_doc(research_env):
    """The live E3 failure: a "surfing" report cited the
    AI-in-education document (it merely says "surf the web")
    with no honest note. Now the library contributes nothing,
    no library source is cited, and the report carries the
    "From your library — nothing relevant" section."""
    assert _upload(A, "ai-education.txt", AI_EDU_TEXT).status_code == 200
    r = _research_topic(A, "surfing")
    assert r.status_code == 200, r.text
    body = r.json()
    assert not [s for s in body["sources"]
                if s.get("kind") == "library"], body["sources"]
    titles = [s["title"] for s in body["report"]["sections"]]
    assert "From your library" in titles, titles


def test_on_topic_research_still_cites_library(research_env):
    """The control: the same library DOES get cited for a
    topic it actually covers."""
    assert _upload(A, "ai-education.txt", AI_EDU_TEXT).status_code == 200
    r = _research_topic(A, "AI in education")
    assert r.status_code == 200, r.text
    body = r.json()
    assert [s for s in body["sources"]
            if s.get("kind") == "library"], body["sources"]
    titles = [s["title"] for s in body["report"]["sections"]]
    assert "From your library" not in titles


# --- E2: notebook study plan is a table ----------------------------------------


def _seed_notebook(headers, doc="notes.txt", text="Photosynthesis "
                   "is how plants make food from light."):
    assert _upload(headers, doc, text).status_code == 200
    nb_id = _mk_notebook(headers, "Study")
    r = client.post(f"/notebooks/{nb_id}/documents",
                    headers=headers, json={"doc_id": doc})
    assert r.status_code == 200, r.text
    return nb_id


def test_notebook_plan_renders_a_table(nb_env, monkeypatch):
    """An unlisted-topic notebook plan (photosynthesis) renders
    a real markdown table — not headings and bullets."""
    nb_id = _seed_notebook(A)
    plan = json.dumps({
        "topic": "photosynthesis", "days": 2, "level": "beginner",
        "plan": [
            {"day": 1, "topic": "What photosynthesis is",
             "activities": ["Read the intro", "Draw the process",
                            "List the inputs"],
             "review": "What do plants need?"},
            {"day": 2, "topic": "Light reactions",
             "activities": ["Study the light stage",
                            "Compare with the dark stage",
                            "Quiz yourself"],
             "review": "Where do light reactions happen?"}],
        "tip": "Review daily."})
    monkeypatch.setattr("problem1_rag.notebooks.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem1_rag.notebooks.llm.chat",
                        lambda messages, **kw: plan)
    r = client.post(f"/notebooks/{nb_id}/plan",
                    headers=A, json={"lang": "ar"})
    assert r.status_code == 200, r.text
    text = r.json()["text"]
    assert "| اليوم | الموضوع | المهمة |" in text, text
    assert "| 1 | What photosynthesis is | Read the intro |" in text
    assert "| 2 | Light reactions | مراجعة:" in text


def test_notebook_plan_bad_json_falls_back_to_text(nb_env, monkeypatch):
    """Unusable JSON never fails the action: the raw text is
    returned, as before."""
    nb_id = _seed_notebook(A)
    monkeypatch.setattr("problem1_rag.notebooks.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem1_rag.notebooks.llm.chat",
                        lambda messages, **kw: "Day 1: intro\n"
                        "Day 2: light reactions")
    r = client.post(f"/notebooks/{nb_id}/plan",
                    headers=A, json={"lang": "en"})
    assert r.status_code == 200, r.text
    assert r.json()["text"].startswith("Day 1: intro")
