"""§97 — server fix round, problem1 side.

3a: a library-meta question in Documents mode + source بحث
("لخّص لي باختصار ما الموجود في مستنداتي") used to be
answered by a web search / free answer that asked the user
to send the documents the library already holds. Now the
detector (with attached-pronoun clitics: "تلخصلي") plus the
agent free node answer it from the real inventory, whatever
source is selected — and the /qa/ask path does the same.
3b: off-topic deep research still cited irrelevant library
docs on one stray mention + generic aspect words; the gate
now needs the topic token to recur, not one stray word.
Item 4: the audio-overview coverage pre-check disagreed with
generation for a notebook scope (and for a meta-question
topic) — covered iff the scope has documents.
3e: "اسمع الملخص" plays gTTS with no reason given — the
response now carries voice_note with the Orpheus cause when
the fallback spoke, and the >10-chunk fail-fast never burns
budget on a script that cannot finish inside 10 RPM.
Item 10: GET /notebooks/{id}/overview — the Chat tab's
prepared overview, cached by source fingerprint.
Item 11: Studio generations (mindmap / slides / data-table)
+ GET /studio/outputs, saved like research reports.
Item 12: add-source endpoints — pasted text / OCR — and the
capabilities probe. VIDEO was not built (no video model).
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag import app as qa_app
from problem1_rag import audio_overview as ao
from problem1_rag import deep_research as dr
from problem1_rag import notebooks as nb
from problem1_rag import ocr as ocr_module
from problem1_rag.app import FREE_FALLBACK_MARKER, UPLOADS_DIR
from problem1_rag.library_meta import is_library_meta_question
from tests.problem1_rag.test_audio_overview import (
    A, B, SCRIPT_EN, _mk_notebook, _overview_topic,
    _seed_notebook, _upload, anon_env, ao_env, llm_env,
)
from tests.problem1_rag.test_supabase_store import (
    FakeSupabase, _store_with_fake)

app = FastAPI()
app.include_router(qa_app.router)
app.include_router(nb.router)
app.include_router(ao.router)
app.include_router(dr.router)
client = TestClient(app)

AI_EDU_TEXT = (
    "Artificial intelligence is transforming education. "
    "AI tutors help students learn, and education with AI is "
    "personalised for every student. Students also surf the web "
    "for learning resources.")
ROADMAP_TEXT = (
    "AI Engineer Track Roadmap. The best roadmap for engineers "
    "covers machine learning techniques. Take a cooking break "
    "between study sessions.")
GEEK_TEXT = (
    "LLM architecture explained. Transformers changed the "
    "history of language models. Many players in the field "
    "use attention methods. Football fans also read this guide.")
LEAVE_TEXT = ("Annual leave is 21 days per year. The maximum annual "
              "leave that can be carried over is 7 days; the rest is "
              "forfeited.")
SALES_TEXT = ("Sales report. Q1 sold 100 units, Q2 sold 150 units, "
              "Q3 sold 120 units. Revenue in 2024 was 50000, in "
              "2025 it was 62000.")


@pytest.fixture(autouse=True)
def _clean_uploads():
    before = set(UPLOADS_DIR.iterdir()) if UPLOADS_DIR.exists() else set()
    yield
    if UPLOADS_DIR.exists():
        for p in UPLOADS_DIR.iterdir():
            if p not in before and p.is_file():
                p.unlink()


@pytest.fixture(autouse=True)
def _reset_overview_cache():
    nb.reset_overview_cache_for_tests()
    yield
    nb.reset_overview_cache_for_tests()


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


def _add_doc(headers, nb_id, doc_id):
    return client.post(f"/notebooks/{nb_id}/documents",
                       headers=headers, json={"doc_id": doc_id})


def _seed_notebook_here(headers, doc="leave.txt", text=LEAVE_TEXT,
                        title="Physics"):
    assert _upload(headers, doc, text).status_code == 200
    row = _mk_notebook(headers, title)
    assert _add_doc(headers, row["id"], doc).status_code == 200
    return row["id"]


def _coverage(headers, topic, notebook_id=None):
    params = {"topic": topic}
    if notebook_id is not None:
        params["notebook_id"] = notebook_id
    return client.get("/notebooks/audio-overview/coverage",
                      params=params, headers=headers)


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
    return client.post("/notebooks/research", headers=headers,
                       json=body)


def _mock_nb_llm(monkeypatch, reply):
    """The notebook LLM: available, records its prompts, answers
    `reply` (a string, or a callable of the messages)."""
    calls = []

    def fake_chat(messages, **kwargs):
        calls.append((messages, kwargs))
        return reply(messages) if callable(reply) else reply

    monkeypatch.setattr(nb.llm, "available", lambda: True)
    monkeypatch.setattr(nb.llm, "chat", fake_chat)
    return calls


# --- 3a: the detector (intent-based, incl. clitics) ------------------------


@pytest.mark.parametrize("question", [
    "لخّص لي باختصار ما الموجود في مستنداتي",
    "ما أهم النقاط في مستنداتي؟",
    "summarize my documents",
    "لخص لي مستنداتي",
    "ما الموجود في مستنداتي؟",
    "اعطني ملخص مستنداتي باختصار",
    "ايه الملفات الموجودة عندي؟",
    "وش في ملفاتي؟",
    "عدد لي المستندات اللي عندي",
    "show me what's in my library",
    "what's in my documents",
    "list my documents",
    "ما هي مستنداتي؟",
    "اعطني قائمة بمستنداتي",
    "اخبرني ما هي الملفات لدي",
    # Attached pronoun clitics (§97): the beneficiary rides on
    # the verb itself in Egyptian Arabic.
    "ممكن تلخصلي مستنداتي؟",
    "لخصيلي مستنداتي",
    "اختصرلي ملفاتي باختصار",
    "عددلي الملفات اللي عندي",
    "ممكن توريني اللي في مكتبتي؟",
])
def test_detector_meta_phrasings(question):
    assert is_library_meta_question(question) is True, question


@pytest.mark.parametrize("question", [
    "what does my document say about photosynthesis?",
    "لخص لي الكسور من مستنداتي",
    "مستنداتي عن الكسور",
    "هل يوجد في مكتبتي شيء عن الكسور؟",
    "what is the weather tomorrow?",
    "اشرح لي الكسور",
    "لخص لي درس الكسور",
    "ما هي عاصمة فرنسا؟",
    # The clitic rule must not rescue a TOPIC question: the
    # topic token still survives it.
    "تلخصلي الكسور من مستنداتي؟",
    "ممكن تلخصلي درس الكسور؟",
    "ايه اللي مكتوب عن الكسور؟",
])
def test_detector_topic_phrasings_are_not_meta(question):
    assert is_library_meta_question(question) is False, question


# --- 3a: /qa/ask answers a meta question from the inventory -----------------


def test_ask_live_sentence_answers_from_library(monkeypatch):
    """The live 3a sentence, through /qa/ask: mode library-meta
    with real titles + citations — never a free answer asking
    the user to send the documents."""
    for name, text in (("leave-policy.txt", LEAVE_TEXT),
                       ("ai-education.txt", AI_EDU_TEXT)):
        assert _upload(None, name, text).status_code == 200
    monkeypatch.setattr("problem1_rag.app.llm.available",
                        lambda: False)
    r = client.post("/qa/ask", json={
        "question": "لخّص لي باختصار ما الموجود في مستنداتي",
        "free_fallback": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["mode"] == "library-meta", body
    assert body["abstained"] is False
    assert body["citations"], body
    assert "leave-policy.txt" in body["answer"], body
    assert "ai-education.txt" in body["answer"], body
    assert "لم أجد هذا" not in body["answer"]
    assert FREE_FALLBACK_MARKER not in body["answer"]


@pytest.mark.parametrize("question", [
    "اعطني ملخص مستنداتي باختصار",
    "ايه الملفات الموجودة عندي؟",
    "وش في ملفاتي؟",
    "عدد لي المستندات اللي عندي",
    "ممكن تلخصلي مستنداتي؟",
    "show me what's in my library",
])
def test_ask_unlisted_meta_phrasings(monkeypatch, question):
    """Unlisted wordings of the same intent — the answer is the
    inventory in every case, not just the one live sentence."""
    assert _upload(None, "leave-policy.txt",
                   LEAVE_TEXT).status_code == 200
    monkeypatch.setattr("problem1_rag.app.llm.available",
                        lambda: False)
    r = client.post("/qa/ask", json={
        "question": question, "free_fallback": True})
    assert r.status_code == 200, r.text
    assert r.json()["mode"] == "library-meta", (question, r.json())
    assert "leave-policy.txt" in r.json()["answer"], r.json()


def test_ask_topic_question_still_not_meta(monkeypatch):
    """A topic question that mentions the documents keeps its
    topic — the meta answer must not swallow it."""
    assert _upload(None, "leave-policy.txt",
                   LEAVE_TEXT).status_code == 200
    monkeypatch.setattr("problem1_rag.app.llm.available",
                        lambda: False)
    r = client.post("/qa/ask", json={
        "question": "لخص لي الكسور من مستنداتي",
        "free_fallback": True})
    assert r.status_code == 200, r.text
    assert r.json()["mode"] != "library-meta", r.json()


# --- 3b: deep-research relevance gate ----------------------------------------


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


@pytest.mark.parametrize("topic,questions,doc_text", [
    # One incidental mention + two distinctive aspect words:
    # the old gate (1 token + ≥2 distinctive aspects) cited
    # this; the §97 gate must not.
    ("cooking",
     ["cooking techniques", "best cooking recipes",
      "cooking methods"],
     ROADMAP_TEXT),
    ("football",
     ["football tactics", "football history",
      "best football players"],
     GEEK_TEXT),
    ("gardening",
     ["gardening techniques", "best gardening tools",
      "gardening for beginners"],
     AI_EDU_TEXT + " The best techniques help students learn, "
     "and gardening tips are shared too."),
])
def test_off_topic_single_mention_never_cites(monkeypatch, topic,
                                              questions, doc_text):
    monkeypatch.setattr(
        dr, "_sb", _FakeSB(
            [{"doc_id": "d1", "original_name": "notes.txt"}],
            [{"doc_id": "d1", "text": doc_text}]))
    text, docs, ok = dr._library_context_best_effort(
        _user(), topic, questions)
    assert ok is True
    assert text == "" and docs == [], (topic, docs)


def test_on_topic_still_cites(monkeypatch):
    """Two distinct topic tokens still cite — the gate was
    raised, not closed."""
    monkeypatch.setattr(
        dr, "_sb", _FakeSB(
            [{"doc_id": "d1", "original_name": "ai-education.txt"}],
            [{"doc_id": "d1", "text": AI_EDU_TEXT}]))
    text, docs, ok = dr._library_context_best_effort(
        _user(), "AI in education",
        ["AI in education history", "AI tutors",
         "education with AI"])
    assert docs == [{"doc_id": "d1", "title": "ai-education.txt"}]
    assert "Artificial intelligence" in text


def test_genuinely_topical_single_token_still_cites(monkeypatch):
    """A chunk genuinely ABOUT one token still cites: the token
    recurs (2x) AND the chunk discusses ≥3 distinctive aspects
    of it — the aspects corroborate a recurring token, they
    just cannot rescue a single stray mention any more."""
    monkeypatch.setattr(
        dr, "_sb", _FakeSB(
            [{"doc_id": "d1", "original_name": "art.txt"}],
            [{"doc_id": "d1",
              "text": "Art is about history. Art galleries show "
                      "techniques; critics discuss movements."}]))
    text, docs, ok = dr._library_context_best_effort(
        _user(), "art",
        ["art history", "art techniques", "art movements"])
    assert docs == [{"doc_id": "d1", "title": "art.txt"}]


def test_off_topic_research_end_to_end_cites_nothing(research_env):
    """End to end, unlisted topic (not surfing): a cooking
    report over an AI/education library cites NO library doc
    and carries the honest 'From your library' note."""
    assert _upload(A, "ai-education.txt", AI_EDU_TEXT).status_code == 200
    assert _upload(A, "roadmap.txt", ROADMAP_TEXT).status_code == 200
    assert _upload(A, "llm-guide.txt", GEEK_TEXT).status_code == 200
    r = _research_topic(A, "cooking")
    assert r.status_code == 200, r.text
    body = r.json()
    assert not [s for s in body["sources"]
                if s.get("kind") == "library"], body["sources"]
    titles = [s["title"] for s in body["report"]["sections"]]
    assert "From your library" in titles, titles


# --- Item 4: coverage pre-check mirrors generation --------------------------


def test_coverage_notebook_meta_title_covered(ao_env):
    """The live item-4 failure: notebook "LLM" has documents,
    chat title "ما أهم النقاط في مستنداتي؟" is a META question
    (not a topic) — the notebook is covered, because
    generation reads the whole notebook."""
    nb_id = _seed_notebook(A)
    r = _coverage(A, "ما أهم النقاط في مستنداتي؟",
                  notebook_id=nb_id)
    assert r.status_code == 200, r.text
    assert r.json()["covered"] is True, r.json()


def test_coverage_empty_notebook_meta_title_uncovered(ao_env):
    """An empty notebook is uncovered even for a meta title:
    there is nothing to generate from."""
    empty_id = _mk_notebook(A, "Empty")["id"]
    r = _coverage(A, "ما أهم النقاط في مستنداتي؟",
                  notebook_id=empty_id)
    assert r.status_code == 200, r.text
    assert r.json()["covered"] is False, r.json()


def test_coverage_library_meta_topic_covered(ao_env):
    """Library scope + meta topic: covered iff the library has
    documents — a whole-scope overview, not a retrieval."""
    _upload(A, "leave.txt")
    r = _coverage(A, "ما أهم النقاط في مستنداتي؟")
    assert r.status_code == 200, r.text
    assert r.json()["covered"] is True, r.json()


def test_coverage_library_real_topic_still_gated(ao_env):
    """Library scope + a REAL topic nothing covers: still
    uncovered — the honest refusal survives."""
    _upload(A, "leave.txt")
    r = _coverage(A, "quantum entanglement")
    assert r.status_code == 200, r.text
    assert r.json()["covered"] is False, r.json()


def test_topic_overview_library_meta_generates(llm_env, monkeypatch):
    """Generation agrees with the pre-check: library scope +
    meta topic generates a script grounded in the library
    docs (the mock LLM's prompt carries the doc text)."""
    _fake, _sb, calls = llm_env
    _upload(A, "leave.txt")
    monkeypatch.setattr(
        ao, "_synthesize_gtts",
        lambda script, lang: (b"fake-mp3", "audio/mpeg"))
    r = _overview_topic(A, "ما أهم النقاط في مستنداتي؟")
    assert r.status_code == 200, r.text
    assert r.json()["script"] == SCRIPT_EN, r.json()
    assert calls, "no LLM call made"
    prompt = calls[0][0][-1]["content"]
    assert "Annual leave is 21 days" in prompt, prompt


# --- 3e: the voice that actually spoke, and why ------------------------------


def _script_stub(monkeypatch):
    # §107: _script takes length as a 4th argument now — the
    # stub mirrors its signature.
    monkeypatch.setattr(ao, "_script",
                        lambda text, lang, topic=None, length="standard": SCRIPT_EN)


def test_overview_orpheus_failure_names_gtts_and_the_cause(monkeypatch):
    """The live 3e shape: Orpheus fails (429), gTTS speaks.
    The response names gTTS as the engine AND carries the
    Orpheus cause in voice_note — audio_error stays None
    (§91 pins that: the fallback worked), but the user can
    finally see why this is not the Orpheus voice."""
    _script_stub(monkeypatch)
    monkeypatch.setattr(
        ao, "_synthesize_orpheus",
        lambda script, lang: (None, "orpheus_failed: HTTP 429"))
    monkeypatch.setattr(
        ao, "_synthesize_gtts",
        lambda script, lang: (b"fake-mp3-bytes", "audio/mpeg"))
    body = ao._overview_response("Annual leave is 21 days.", "en")
    assert body["audio_status"] == "ok", body
    assert body["audio_error"] is None, body
    assert body["voice_engine"] == "gtts", body
    assert body["voice_note"] is not None, body
    assert "orpheus_failed" in body["voice_note"], body
    assert "429" in body["voice_note"], body


def test_overview_orpheus_success_has_no_note(monkeypatch):
    """Orpheus spoke: voice_engine orpheus, no note, no error —
    nothing to explain."""
    _script_stub(monkeypatch)
    monkeypatch.setattr(
        ao, "_synthesize_orpheus",
        lambda script, lang: ((b"fake-wav", "audio/wav"), None))
    monkeypatch.setattr(
        ao, "_synthesize_gtts",
        lambda script, lang: (_ for _ in ()).throw(
            AssertionError("gTTS called despite Orpheus success")))
    body = ao._overview_response("Annual leave is 21 days.", "en")
    assert body["audio_status"] == "ok", body
    assert body["audio_error"] is None, body
    assert body["voice_engine"] == "orpheus", body
    assert body["voice_note"] is None, body


def test_orpheus_fail_fast_never_calls_a_chunk(monkeypatch):
    """§97 (3e): a script needing >10 chunks cannot finish
    inside Groq's 10 RPM window + the 25 s budget — the 11th
    request would 429 mid-script. The fail-fast refuses
    BEFORE any chunk request (and before touching the daily
    budget) and says so in the reason."""
    script = ("Hello world. " * 200).strip()
    assert len(ao._split_orpheus_chunks(script)) > 10
    monkeypatch.setattr(
        ao, "_orpheus_config",
        lambda lang: {"api_key": "k",
                      "model": "canopylabs/orpheus-v1-english",
                      "voice": "autumn"})
    monkeypatch.setattr(
        ao, "_orpheus_request_chunk",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("must not be called")))
    consumed = []
    monkeypatch.setattr(
        "problem1_rag.audio_overview.try_consume",
        lambda model: consumed.append(model) or True)
    audio, reason = ao._synthesize_orpheus(script, "en")
    assert audio is None
    assert consumed == [], consumed
    assert "10/min" in (reason or ""), reason
    assert "11" in (reason or "") or "requests" in (reason or ""), reason


# --- Item 10: GET /notebooks/{id}/overview -----------------------------------


def _overview_get(headers, nb_id, language=None):
    params = {}
    if language is not None:
        params["language"] = language
    return client.get(f"/notebooks/{nb_id}/overview",
                      params=params, headers=headers)


def test_overview_grounded_summary(ao_env, monkeypatch):
    """One LLM call, grounded in the notebook's documents only:
    the call's context carries the doc text, and the response
    carries source_count + sorted doc_ids + the summary."""
    calls = _mock_nb_llm(monkeypatch, "Leave is 21 days a year.")
    nb_id = _seed_notebook(A)
    r = _overview_get(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["notebook_id"] == nb_id, body
    assert body["source_count"] == 1, body
    assert body["doc_ids"] == ["leave.txt"], body
    assert body["summary"] == "Leave is 21 days a year.", body
    assert body["error"] is None, body
    assert len(calls) == 1, calls
    prompt = calls[0][0][-1]["content"]
    assert "Annual leave is 21 days" in prompt, prompt


def test_overview_cache_hit_calls_llm_once(ao_env, monkeypatch):
    """Same sources twice → the LLM is called once; the second
    call is the cache."""
    calls = _mock_nb_llm(monkeypatch, "Leave is 21 days a year.")
    nb_id = _seed_notebook(A)
    assert _overview_get(A, nb_id).status_code == 200
    assert _overview_get(A, nb_id).status_code == 200
    assert len(calls) == 1, calls


def test_overview_regenerates_when_sources_change(ao_env, monkeypatch):
    """Add a document → regenerated (LLM called again, new
    source list); remove it → regenerated again."""
    calls = _mock_nb_llm(monkeypatch, "Summary.")
    nb_id = _seed_notebook(A)
    assert _overview_get(A, nb_id).status_code == 200
    assert len(calls) == 1
    assert _upload(A, "second.txt", "Second document text.").status_code == 200
    assert _add_doc(A, nb_id, "second.txt").status_code == 200
    body = _overview_get(A, nb_id).json()
    assert len(calls) == 2, calls
    assert body["source_count"] == 2, body
    assert body["doc_ids"] == ["leave.txt", "second.txt"], body
    r = client.delete(f"/notebooks/{nb_id}/documents/second.txt",
                      headers=A)
    assert r.status_code == 200, r.text
    body = _overview_get(A, nb_id).json()
    # Removing the doc restores the ORIGINAL source set, so the
    # first cached summary is reused legitimately — no third
    # LLM call. (A changed source set regenerates; an identical
    # one does not.)
    assert len(calls) == 2, calls
    assert body["doc_ids"] == ["leave.txt"], body


def test_overview_fingerprint_covers_rename():
    """The fingerprint itself: a rename (same ids, different
    display name) changes it, so the cache cannot serve a
    stale summary after a rename."""
    fp = nb._overview_fingerprint
    base = fp(["d1"], {"d1": "a.txt"}, "text")
    assert fp(["d1"], {"d1": "b.txt"}, "text") != base
    assert fp(["d1", "d2"], {"d1": "a.txt", "d2": "c.txt"},
              "text") != base
    assert fp(["d1"], {"d1": "a.txt"}, "other text") != base
    assert fp(["d1"], {"d1": "a.txt"}, "text") == base


def test_overview_empty_notebook_no_llm_call(ao_env, monkeypatch):
    """Empty notebook: source_count 0, doc_ids [], summary null
    — and the LLM is never called at all."""
    calls = _mock_nb_llm(monkeypatch, "Summary.")
    empty_id = _mk_notebook(A, "Empty")["id"]
    r = _overview_get(A, empty_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["source_count"] == 0, body
    assert body["doc_ids"] == [], body
    assert body["summary"] is None, body
    assert body["error"] is None, body
    assert calls == [], calls


def test_overview_llm_failure_is_null_plus_error(ao_env, monkeypatch):
    """A failed generation returns summary null + a short error
    — never invented text — and still carries the source list."""
    monkeypatch.setattr(nb.llm, "available", lambda: True)

    def _boom(messages, **kwargs):
        raise RuntimeError("provider down")

    monkeypatch.setattr(nb.llm, "chat", _boom)
    nb_id = _seed_notebook(A)
    r = _overview_get(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["summary"] is None, body
    assert body["error"], body
    assert body["source_count"] == 1, body
    assert body["doc_ids"] == ["leave.txt"], body


def test_overview_no_llm_is_null_plus_error(ao_env, monkeypatch):
    """No language model configured: same shape, honest error."""
    monkeypatch.setattr(nb.llm, "available", lambda: False)
    nb_id = _seed_notebook(A)
    r = _overview_get(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["summary"] is None, body
    assert "No language model" in (body["error"] or ""), body


def test_overview_foreign_notebook_404(ao_env, monkeypatch):
    """Another user's notebook reads exactly as absent — and
    the LLM is never called for it."""
    calls = _mock_nb_llm(monkeypatch, "Summary.")
    nb_id = _seed_notebook(A)
    r = _overview_get(B, nb_id)
    assert r.status_code == 404, r.text
    assert calls == [], calls


# --- Item 11: Studio generations --------------------------------------------


MINDMAP_JSON = json.dumps({
    "label": "Annual leave policy",
    "children": [
        {"label": "Entitlement",
         "children": [{"label": "21 days per year", "children": []}]},
        {"label": "Carry over",
         "children": [{"label": "7 days maximum", "children": []}]},
    ]})
SLIDES_JSON = json.dumps({
    "title": "Annual leave",
    "slides": [
        {"title": f"Slide {i}",
         "bullets": [f"Point {i}a", f"Point {i}b"]}
        for i in range(1, 8)]})
DATATABLE_JSON = json.dumps({
    "tables": [
        {"title": "Sales by quarter",
         "headers": ["Quarter", "Units"],
         "rows": [["Q1", 100], ["Q2", 150], ["Q3", 120]]},
        {"title": "Revenue",
         "headers": ["Year", "Revenue"],
         "rows": [["2024", 50000], ["2025", 62000]]}],
    "charts": [
        {"title": "Units per quarter",
         "labels": ["Q1", "Q2", "Q3"],
         "values": [100, 150, 120]}]})


def _studio(headers, nb_id, kind, lang="en"):
    return client.post(f"/notebooks/{nb_id}/studio/{kind}",
                       headers=headers, json={"lang": lang})


def test_mindmap_grounded_and_saved(ao_env, monkeypatch):
    """A mind map from the notebook's docs: the LLM's context
    carries the doc text, the tree is the returned structure,
    and the output is saved — GET /studio/outputs lists it."""
    calls = _mock_nb_llm(monkeypatch, MINDMAP_JSON)
    nb_id = _seed_notebook(A)
    r = _studio(A, nb_id, "mindmap")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["notebook_id"] == nb_id, body
    assert body["error"] is None, body
    tree = body["tree"]
    assert tree["label"] == "Annual leave policy", body
    assert len(tree["children"]) == 2, body
    assert tree["children"][0]["children"][0]["label"] == \
        "21 days per year", body
    prompt = calls[0][0][-1]["content"]
    assert "Annual leave is 21 days" in prompt, prompt
    outs = client.get(f"/notebooks/{nb_id}/studio/outputs",
                      headers=A).json()["outputs"]
    assert len(outs) == 1, outs
    assert outs[0]["kind"] == "mindmap", outs
    assert outs[0]["title"] == "Mind map: Annual leave policy", outs
    assert outs[0]["id"].startswith("studio-mindmap-"), outs
    assert outs[0]["created_at"], outs


def test_slides_grounded_structure(ao_env, monkeypatch):
    """Slides: ~6–10 slides, title + bullets each, from the
    docs — and listed as a saved output."""
    calls = _mock_nb_llm(monkeypatch, SLIDES_JSON)
    nb_id = _seed_notebook(A)
    r = _studio(A, nb_id, "slides")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["error"] is None, body
    assert body["title"] == "Annual leave", body
    assert len(body["slides"]) == 7, body
    assert body["slides"][0] == {
        "title": "Slide 1",
        "bullets": ["Point 1a", "Point 1b"]}, body
    prompt = calls[0][0][-1]["content"]
    assert "Annual leave is 21 days" in prompt, prompt
    outs = client.get(f"/notebooks/{nb_id}/studio/outputs",
                      headers=A).json()["outputs"]
    assert [o["kind"] for o in outs] == ["slides"], outs


def test_data_table_copies_numbers(ao_env, monkeypatch):
    """Tables + chart: the numbers are copied from the docs
    (asserted exactly), never invented."""
    calls = _mock_nb_llm(monkeypatch, DATATABLE_JSON)
    nb_id = _seed_notebook_here(A, "sales.txt", SALES_TEXT)
    r = _studio(A, nb_id, "data-table")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["error"] is None, body
    assert len(body["tables"]) == 2, body
    assert body["tables"][0]["rows"] == [
        ["Q1", "100"], ["Q2", "150"], ["Q3", "120"]], body
    assert body["charts"] == [
        {"title": "Units per quarter",
         "labels": ["Q1", "Q2", "Q3"],
         "values": [100, 150, 120],
         # §98 (F-07): every chart value carries its sourced
         # tag — 100/150/120 are all in the sales text.
         "value_sourced": [True, True, True]}], body
    prompt = calls[0][0][-1]["content"]
    assert "Q1 sold 100 units" in prompt, prompt


def test_data_table_numberless_docs_honest_note(ao_env, monkeypatch):
    """Docs with no tabular/numeric content: tables [] +
    charts [] + the honest no-tabular-content note — and
    nothing is saved (an empty output is not an output)."""
    _mock_nb_llm(monkeypatch, json.dumps({"tables": [], "charts": []}))
    nb_id = _seed_notebook(A)
    r = _studio(A, nb_id, "data-table")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["tables"] == [] and body["charts"] == [], body
    assert "tabular content" in (body["error"] or "").lower(), body
    outs = client.get(f"/notebooks/{nb_id}/studio/outputs",
                      headers=A).json()["outputs"]
    assert outs == [], outs


def test_data_table_drops_mismatched_rows_and_bad_values(
        ao_env, monkeypatch):
    """Structural validation: a row shorter than its headers is
    dropped (never padded with invented cells), and a chart
    value that is not a number drops its pair (never a
    guessed number)."""
    _mock_nb_llm(monkeypatch, json.dumps({
        "tables": [{"title": "T",
                    "headers": ["A", "B"],
                    "rows": [["x"], ["x", "y"], ["x", "y", "z"]]}],
        "charts": [{"title": "C",
                    "labels": ["a", "b", "c"],
                    "values": [1, "two", 3]}]}))
    nb_id = _seed_notebook_here(A, "sales.txt", SALES_TEXT)
    body = _studio(A, nb_id, "data-table").json()
    assert body["error"] is None, body
    assert body["tables"][0]["rows"] == [["x", "y"]], body
    assert body["charts"][0]["labels"] == ["a", "c"], body
    assert body["charts"][0]["values"] == [1, 3], body


@pytest.mark.parametrize("kind,empty", [
    ("mindmap", {"tree": None}),
    ("slides", {"title": None, "slides": []}),
    ("data-table", {"tables": [], "charts": []}),
])
def test_studio_empty_notebook_no_llm_call(ao_env, monkeypatch,
                                           kind, empty):
    """Empty notebook: honest error, empty payload, no LLM
    call at all."""
    calls = _mock_nb_llm(monkeypatch, MINDMAP_JSON)
    empty_id = _mk_notebook(A, "Empty")["id"]
    r = _studio(A, empty_id, kind)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["error"], body
    for key, value in empty.items():
        assert body[key] == value, body
    assert calls == [], calls


@pytest.mark.parametrize("kind", ["mindmap", "slides", "data-table"])
def test_studio_foreign_notebook_404(ao_env, monkeypatch, kind):
    """Another user's notebook: 404, LLM never called."""
    calls = _mock_nb_llm(monkeypatch, MINDMAP_JSON)
    nb_id = _seed_notebook(A)
    r = _studio(B, nb_id, kind)
    assert r.status_code == 404, r.text
    assert calls == [], calls


@pytest.mark.parametrize("kind,bad_reply", [
    ("mindmap", "not json at all"),
    ("mindmap", json.dumps({"label": "only a root"})),
    ("mindmap", json.dumps({"children": []})),
    ("slides", "```json\n{bad json\n```"),
    ("slides", json.dumps({"slides": [{"title": 123}]})),
    ("data-table", "nope"),
])
def test_studio_malformed_llm_json_is_honest_error(
        ao_env, monkeypatch, kind, bad_reply):
    """Malformed LLM JSON (or a structure with nothing usable):
    an honest error, an empty payload — never broken output,
    never a 500."""
    _mock_nb_llm(monkeypatch, bad_reply)
    nb_id = _seed_notebook(A)
    r = _studio(A, nb_id, kind)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["error"], body
    if kind == "mindmap":
        assert body["tree"] is None, body
    elif kind == "slides":
        assert body["slides"] == [], body
    else:
        assert body["tables"] == [] and body["charts"] == [], body


def test_studio_outputs_lists_newest_first_and_research(
        ao_env, monkeypatch):
    """The outputs list: newest first, kinds from the doc_id
    prefix — including a research report, which is saved
    through the same pattern."""
    _mock_nb_llm(monkeypatch, MINDMAP_JSON)
    nb_id = _seed_notebook(A)
    assert _studio(A, nb_id, "mindmap").status_code == 200
    _mock_nb_llm(monkeypatch, SLIDES_JSON)
    assert _studio(A, nb_id, "slides").status_code == 200
    assert _upload(A, "research-quantum-abcdef01.txt",
                   "Deep Research: Quantum batteries\n\nBody."
                   ).status_code == 200
    assert _add_doc(A, nb_id,
                    "research-quantum-abcdef01.txt").status_code == 200
    outs = client.get(f"/notebooks/{nb_id}/studio/outputs",
                      headers=A).json()["outputs"]
    assert [o["kind"] for o in outs] == [
        "research", "slides", "mindmap"], outs
    # The research title is the topic slug (chunking collapses
    # newlines, so the saved text's first line is not the title).
    assert outs[0]["title"] == "Deep Research: Quantum", outs


def test_studio_outputs_empty_and_foreign(ao_env, monkeypatch):
    """No outputs yet → []; another user's notebook → 404."""
    _mock_nb_llm(monkeypatch, MINDMAP_JSON)
    nb_id = _seed_notebook(A)
    r = client.get(f"/notebooks/{nb_id}/studio/outputs", headers=A)
    assert r.status_code == 200, r.text
    assert r.json() == {"outputs": []}, r.json()
    r = client.get(f"/notebooks/{nb_id}/studio/outputs", headers=B)
    assert r.status_code == 404, r.text


# --- Item 12: add-source endpoints ------------------------------------------


def _text_source(headers, nb_id, body):
    return client.post(f"/notebooks/{nb_id}/sources/text",
                       headers=headers, json=body)


def test_text_source_creates_retrievable_doc(ao_env):
    """Pasted text lands in the notebook's documents through
    the same storage as uploads — retrievable via the
    notebook context (RAG/chat/Studio can use it at once)."""
    nb_id = _seed_notebook(A)
    r = _text_source(A, nb_id, {
        "title": "My notes", "text": "hello world from my notes",
        "language": "ar"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["title"] == "My notes", body
    assert body["doc_id"].startswith("text-my-notes-"), body
    assert body["doc_id"].endswith(".txt"), body
    docs = client.get(f"/notebooks/{nb_id}/documents",
                      headers=A).json()["documents"]
    assert body["doc_id"] in docs, docs
    ctx = client.get(f"/notebooks/{nb_id}/context",
                     headers=A).json()
    assert "hello world from my notes" in ctx["text"], ctx


def test_text_source_default_title_is_dated(ao_env):
    """No title → a date-based title is generated, never a
    blank one."""
    nb_id = _seed_notebook(A)
    r = _text_source(A, nb_id, {"text": "some pasted text"})
    assert r.status_code == 200, r.text
    title = r.json()["title"]
    assert re.match(r"Pasted text — \d{4}-\d{2}-\d{2} "
                    r"\d{2}:\d{2} UTC$", title), title


def test_text_source_transcript_title_preserved(ao_env):
    """The recorder path sends its own date/time title — it is
    kept exactly, not replaced by the default."""
    nb_id = _seed_notebook(A)
    r = _text_source(A, nb_id, {
        "title": "Recording — 2026-12-07 12:30",
        "text": "transcript of the recording"})
    assert r.status_code == 200, r.text
    assert r.json()["title"] == "Recording — 2026-12-07 12:30", r.json()


@pytest.mark.parametrize("text", ["", "   ", "\n\t "])
def test_text_source_empty_text_400(ao_env, text):
    """Empty (or whitespace-only) text is an honest 400 —
    never an empty document."""
    nb_id = _seed_notebook(A)
    r = _text_source(A, nb_id, {"text": text})
    assert r.status_code == 400, r.text
    assert "text must not be empty" in r.json()["detail"], r.json()
    docs = client.get(f"/notebooks/{nb_id}/documents",
                      headers=A).json()["documents"]
    assert docs == ["leave.txt"], docs


@pytest.mark.parametrize("endpoint", ["text", "ocr", "capabilities"])
def test_sources_foreign_notebook_404(ao_env, endpoint):
    """All three source endpoints enforce notebook ownership."""
    nb_id = _seed_notebook(A)
    if endpoint == "text":
        r = _text_source(B, nb_id, {"text": "x"})
    elif endpoint == "ocr":
        r = client.post(f"/notebooks/{nb_id}/sources/ocr",
                        headers=B,
                        files={"file": ("p.png", b"xx", "image/png")})
    else:
        r = client.get(f"/notebooks/{nb_id}/sources/capabilities",
                       headers=B)
    assert r.status_code == 404, r.text


def test_capabilities_without_key_is_unavailable(ao_env, monkeypatch):
    """No Gemini key configured: the probe says so honestly,
    with a reason — no billable call was made to find out."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    nb_id = _seed_notebook(A)
    r = client.get(f"/notebooks/{nb_id}/sources/capabilities",
                   headers=A)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ocr_available"] is False, body
    assert body["ocr_reason"], body
    assert "GEMINI_API_KEY" in body["ocr_reason"], body


def test_capabilities_with_key_is_available(ao_env, monkeypatch):
    """A configured Gemini key: available, no reason needed."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    nb_id = _seed_notebook(A)
    r = client.get(f"/notebooks/{nb_id}/sources/capabilities",
                   headers=A)
    assert r.status_code == 200, r.text
    assert r.json() == {"ocr_available": True,
                        "ocr_reason": None}, r.json()


def test_ocr_unavailable_without_key(ao_env, monkeypatch):
    """The OCR endpoint without a key: 503 with the honest
    {error: ocr_unavailable, reason} body — no document."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    nb_id = _seed_notebook(A)
    r = client.post(f"/notebooks/{nb_id}/sources/ocr",
                    headers=A,
                    files={"file": ("p.png", b"xx", "image/png")})
    assert r.status_code == 503, r.text
    assert r.json()["error"] == "ocr_unavailable", r.json()
    assert r.json()["reason"], r.json()
    docs = client.get(f"/notebooks/{nb_id}/documents",
                      headers=A).json()["documents"]
    assert docs == ["leave.txt"], docs


def _ocr_env(monkeypatch, fake_extract=None):
    """A key configured + the vision call stubbed."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    if fake_extract is not None:
        monkeypatch.setattr(
            "problem1_rag.notebooks.ocr.extract_text", fake_extract)


def test_ocr_mocked_creates_text_doc(ao_env, monkeypatch):
    """Mocked Gemini vision: the extracted text becomes a TEXT
    document in the notebook — {doc_id, title, chars} — and
    the title comes from the image filename."""
    _ocr_env(monkeypatch,
             lambda image_bytes, mime_type: (
                 "Extracted line one.\nExtracted line two."))
    nb_id = _seed_notebook(A)
    r = client.post(f"/notebooks/{nb_id}/sources/ocr",
                    headers=A,
                    files={"file": ("photo.png", b"fake-png-bytes",
                                    "image/png")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["doc_id"].startswith("ocr-photo-"), body
    assert body["title"] == "photo", body
    assert body["chars"] == len(
        "Extracted line one.\nExtracted line two."), body
    docs = client.get(f"/notebooks/{nb_id}/documents",
                      headers=A).json()["documents"]
    assert body["doc_id"] in docs, docs
    ctx = client.get(f"/notebooks/{nb_id}/context",
                     headers=A).json()
    assert "Extracted line one." in ctx["text"], ctx


def test_ocr_no_text_is_honest_error_no_doc(ao_env, monkeypatch):
    """Vision returns no readable text: 422 ocr_no_text and
    NO document is created."""
    _ocr_env(monkeypatch, lambda image_bytes, mime_type: "   ")
    nb_id = _seed_notebook(A)
    r = client.post(f"/notebooks/{nb_id}/sources/ocr",
                    headers=A,
                    files={"file": ("p.png", b"xx", "image/png")})
    assert r.status_code == 422, r.text
    assert r.json()["error"] == "ocr_no_text", r.json()
    docs = client.get(f"/notebooks/{nb_id}/documents",
                      headers=A).json()["documents"]
    assert docs == ["leave.txt"], docs


def test_ocr_provider_failure_is_honest_error(ao_env, monkeypatch):
    """The vision call itself fails: 502 ocr_failed, no doc."""
    def _boom(image_bytes, mime_type):
        raise ocr_module.OCRError("Gemini vision call failed: 500")

    _ocr_env(monkeypatch, _boom)
    nb_id = _seed_notebook(A)
    r = client.post(f"/notebooks/{nb_id}/sources/ocr",
                    headers=A,
                    files={"file": ("p.png", b"xx", "image/png")})
    assert r.status_code == 502, r.text
    assert r.json()["error"] == "ocr_failed", r.json()
    docs = client.get(f"/notebooks/{nb_id}/documents",
                      headers=A).json()["documents"]
    assert docs == ["leave.txt"], docs


def test_ocr_non_image_is_rejected(ao_env, monkeypatch):
    """A non-image upload is a 400 — never the raw file saved
    as a document."""
    _ocr_env(monkeypatch,
             lambda image_bytes, mime_type: "should not run")
    nb_id = _seed_notebook(A)
    r = client.post(f"/notebooks/{nb_id}/sources/ocr",
                    headers=A,
                    files={"file": ("notes.txt", b"hello",
                                    "text/plain")})
    assert r.status_code == 400, r.text
    assert r.json()["error"] == "ocr_invalid_file", r.json()
    docs = client.get(f"/notebooks/{nb_id}/documents",
                      headers=A).json()["documents"]
    assert docs == ["leave.txt"], docs


# --- Item 12: the OCR module itself -----------------------------------------


class _FakeVisionResp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def test_ocr_extract_text_parses_generate_content(monkeypatch):
    """The vision call: same generateContent transport as the
    search grounding (same model, same key header), with an
    inlineData image part — the reply parts join into text."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    seen = {}

    def _capture(url, json=None, headers=None, timeout=None):
        seen["url"] = url
        seen["headers"] = headers
        seen["json"] = json
        return _FakeVisionResp({"candidates": [{"content": {"parts": [
            {"text": "Hello "}, {"text": "world."}]}}]})

    text = ocr_module.extract_text(b"fake-bytes", "image/png",
                                   http_post=_capture)
    assert text == "Hello world.", text
    assert "generateContent" in seen["url"], seen["url"]
    assert "gemini-3.5-flash-lite" in seen["url"], seen["url"]
    assert seen["headers"]["x-goog-api-key"] == "test-gemini-key"
    parts = seen["json"]["contents"][0]["parts"]
    assert parts[0]["text"] and "Transcribe" in parts[0]["text"]
    assert parts[1]["inlineData"]["mimeType"] == "image/png"
    assert parts[1]["inlineData"]["data"]


def test_ocr_extract_text_no_candidates_is_error(monkeypatch):
    """No candidates: OCRError, never an invented transcript."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    def _empty(url, json=None, headers=None, timeout=None):
        return _FakeVisionResp({"candidates": []})

    with pytest.raises(ocr_module.OCRError):
        ocr_module.extract_text(b"xx", "image/png",
                                http_post=_empty)


def test_ocr_extract_text_http_failure_is_error(monkeypatch):
    """An HTTP failure: OCRError, never an invented transcript."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    def _fail(url, json=None, headers=None, timeout=None):
        raise RuntimeError("connection reset")

    with pytest.raises(ocr_module.OCRError):
        ocr_module.extract_text(b"xx", "image/png", http_post=_fail)


def test_ocr_available_matches_key(monkeypatch):
    """The probe is a configuration check: key → available,
    no/placeholder key → unavailable with a reason."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    assert ocr_module.ocr_available() == (True, None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    available, reason = ocr_module.ocr_available()
    assert available is False and reason
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    assert ocr_module.ocr_available()[0] is False


# --- Item 11 (follow-up): open / delete one saved Studio output --------
# GET /notebooks/{id}/studio/outputs/{output_id} and DELETE on the
# same resource — the two endpoints the §97 client already calls.
# Open returns the saved document's raw text verbatim (the Storage
# object written at ingest, not the overlapping chunks); delete
# removes the output from the notebook via the existing
# notebook-document removal, scoped to output doc_ids only.


def _outputs(headers, nb_id):
    r = client.get(f"/notebooks/{nb_id}/studio/outputs", headers=headers)
    assert r.status_code == 200, r.text
    return r.json()["outputs"]


def _seed_mindmap_output(monkeypatch, headers=A):
    """A notebook with one saved mindmap output; returns
    (notebook_id, the list row for it)."""
    _mock_nb_llm(monkeypatch, MINDMAP_JSON)
    nb_id = _seed_notebook(headers)
    assert _studio(headers, nb_id, "mindmap").status_code == 200
    outs = _outputs(headers, nb_id)
    assert len(outs) == 1, outs
    return nb_id, outs[0]


def _seed_research_output(headers=A):
    """A notebook with one saved research report; returns
    (notebook_id, output_id, the exact uploaded text)."""
    text = "Deep Research: Quantum batteries\n\nBody."
    nb_id = _seed_notebook(headers)
    assert _upload(headers, "research-quantum-abcdef01.txt",
                   text).status_code == 200
    assert _add_doc(headers, nb_id,
                    "research-quantum-abcdef01.txt").status_code == 200
    return nb_id, "research-quantum-abcdef01.txt", text


def test_studio_output_open_mindmap_returns_saved_text(
        ao_env, monkeypatch):
    """GET a saved mindmap: {id, kind, title, text} with the
    saved text verbatim — title line first, then the indented
    branches — and the title/kind matching the list row."""
    nb_id, listed = _seed_mindmap_output(monkeypatch)
    r = client.get(
        f"/notebooks/{nb_id}/studio/outputs/{listed['id']}", headers=A)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["id"] == listed["id"], body
    assert body["kind"] == "mindmap", body
    assert body["title"] == listed["title"] == \
        "Mind map: Annual leave policy", body
    assert body["text"].startswith(
        "Mind map: Annual leave policy\n"), body
    assert "- 21 days per year" in body["text"], body
    assert "- 7 days maximum" in body["text"], body


def test_studio_output_open_research_returns_saved_text(ao_env):
    """GET a saved research report: the uploaded text back
    byte-for-byte, kind research, slug-derived title."""
    nb_id, output_id, text = _seed_research_output()
    r = client.get(f"/notebooks/{nb_id}/studio/outputs/{output_id}",
                   headers=A)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body == {"id": output_id, "kind": "research",
                    "title": "Deep Research: Quantum",
                    "text": text}, body


def test_studio_output_open_non_output_doc_404(ao_env, monkeypatch):
    """A plain library doc in the notebook is not an output:
    404, and the doc is untouched."""
    nb_id, _listed = _seed_mindmap_output(monkeypatch)
    r = client.get(f"/notebooks/{nb_id}/studio/outputs/leave.txt",
                   headers=A)
    assert r.status_code == 404, r.text
    docs = client.get(f"/notebooks/{nb_id}/documents",
                      headers=A).json()["documents"]
    assert docs == ["leave.txt",
                    _outputs(A, nb_id)[0]["id"]], docs


def test_studio_output_open_foreign_notebook_404(ao_env, monkeypatch):
    """Another user's notebook: 404 — the output reads exactly
    as absent, never as another user's document."""
    nb_id, listed = _seed_mindmap_output(monkeypatch)
    r = client.get(
        f"/notebooks/{nb_id}/studio/outputs/{listed['id']}", headers=B)
    assert r.status_code == 404, r.text


def test_studio_output_open_other_notebook_404(ao_env, monkeypatch):
    """An output id that lives in the library but in a
    DIFFERENT notebook of the same user: 404 for this
    notebook — membership, not just the prefix, decides."""
    nb_id, listed = _seed_mindmap_output(monkeypatch)
    other_id = _mk_notebook(A, "Other")["id"]
    r = client.get(
        f"/notebooks/{other_id}/studio/outputs/{listed['id']}",
        headers=A)
    assert r.status_code == 404, r.text


def test_studio_output_open_delete_anonymous_503(anon_env):
    """Anonymous: the same honest 503 as the list endpoint —
    for both the open and the delete."""
    r = client.get("/notebooks/whatever/studio/outputs/"
                   "studio-mindmap-x-abcdef01.txt")
    assert r.status_code == 503, r.text
    r = client.delete("/notebooks/whatever/studio/outputs/"
                      "studio-mindmap-x-abcdef01.txt")
    assert r.status_code == 503, r.text


def test_studio_output_delete_removes_from_list(ao_env, monkeypatch):
    """DELETE: {ok: true}; the list no longer shows the output
    and opening it afterwards 404s."""
    nb_id, listed = _seed_mindmap_output(monkeypatch)
    r = client.delete(
        f"/notebooks/{nb_id}/studio/outputs/{listed['id']}", headers=A)
    assert r.status_code == 200, r.text
    assert r.json() == {"ok": True}, r.json()
    assert _outputs(A, nb_id) == [], _outputs(A, nb_id)
    r = client.get(
        f"/notebooks/{nb_id}/studio/outputs/{listed['id']}", headers=A)
    assert r.status_code == 404, r.text


def test_studio_output_delete_non_output_doc_404_and_survives(
        ao_env, monkeypatch):
    """DELETE on a plain notebook doc: 404 and nothing is
    deleted — the doc is still in the notebook afterwards."""
    nb_id, listed = _seed_mindmap_output(monkeypatch)
    r = client.delete(f"/notebooks/{nb_id}/studio/outputs/leave.txt",
                      headers=A)
    assert r.status_code == 404, r.text
    docs = client.get(f"/notebooks/{nb_id}/documents",
                      headers=A).json()["documents"]
    assert docs == ["leave.txt", listed["id"]], docs
    assert _outputs(A, nb_id)[0]["id"] == listed["id"]


def test_studio_output_delete_foreign_404(ao_env, monkeypatch):
    """Another user deleting the output: 404, and the output
    is still listed for its owner."""
    nb_id, listed = _seed_mindmap_output(monkeypatch)
    r = client.delete(
        f"/notebooks/{nb_id}/studio/outputs/{listed['id']}", headers=B)
    assert r.status_code == 404, r.text
    assert _outputs(A, nb_id)[0]["id"] == listed["id"]
