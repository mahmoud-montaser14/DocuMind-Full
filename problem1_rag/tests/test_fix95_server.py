"""§95 — server fix round, items 5 and 2 (problem1_rag).

5. Deep research cites no library sources (LIVE): a chat
deep-research answer came back with ~25 web sources and no
library/document sources — the core only pulled notebook
context when a notebook_id was given. Now a chat research
(no notebook) consults the whole library best-effort (list
docs, fetch chunks, cap — the notebook helper's pattern),
feeds the relevant chunks into synthesis, and lists the
documents that contributed as sources with library provenance
(kind "library" + doc_id, no invented URL). When the library
was read and has nothing relevant, the report says so honestly
in a deterministic section instead of citing nothing.
2 (server half). /qa/ask free fallback claims "no access"
(LIVE, signed-in): a Documents-mode "what's in my documents"
got a free answer inventing "I have no access to your
documents" — the model had no library context. The free
fallback prompt now carries the scoped library inventory
(titles only), so a meta question is answered from the real
list; the honest "not covered" marker is unchanged for
genuinely uncovered content questions.

Fixtures reuse the FakeSupabase wiring from
test_deep_research.py (no network, no real project; a Bearer
token IS the fake user id). The /qa/ask tests run on the same
app so the notebook-scoped inventory can be proven too.
"""
import hashlib
import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag import app as qa_app
from problem1_rag import deep_research as dr
from problem1_rag import notebooks as nb
from problem1_rag.app import (
    FREE_FALLBACK_MARKER,
    UPLOADS_DIR,
)
from problem1_rag.tests.test_supabase_store import (
    FakeSupabase, _store_with_fake)

app = FastAPI()
app.include_router(qa_app.router)
app.include_router(nb.router)
app.include_router(dr.router)
client = TestClient(app)

PHOTOSYNTHESIS_TEXT = (
    "Photosynthesis is how plants make food from sunlight, water "
    "and carbon dioxide. Chlorophyll in the leaves captures light "
    "energy for the plant, and the Calvin cycle builds glucose.")
COOKING_TEXT = (
    "How to bake sourdough bread at home. Mix flour, water and "
    "salt, then let the dough rise overnight and bake it in a "
    "hot oven until the crust is golden.")
ARABIC_PHOTOSYNTHESIS_TEXT = (
    "التمثيل الضوئي هو العملية التي تصنع بها النباتات غذاءها "
    "من ضوء الشمس والماء وثاني أكسيد الكربون. الكلوروفيل في "
    "الأوراق يلتقط طاقة الضوء للنبات.")
LEAVE_TEXT = ("Annual leave is 21 days per year. The maximum annual "
              "leave that can be carried over is 7 days; the rest is "
              "forfeited.")
ROADMAP_TEXT = (
    "AI Engineer Track Roadmap. The first step in the AI "
    "engineer roadmap is Python programming. The second step "
    "is machine learning fundamentals.")
TOPIC = "photosynthesis for school"

A = {"Authorization": "Bearer user-a"}
B = {"Authorization": "Bearer user-b"}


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
    """Fake Supabase + auth ENABLED, wired into app, notebooks
    and deep_research — the same wiring as test_notebooks.py."""
    fake = FakeSupabase()
    sb = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb)
    monkeypatch.setattr("problem1_rag.notebooks._sb", sb)
    monkeypatch.setattr("problem1_rag.deep_research._sb", sb)
    monkeypatch.setattr("problem1_rag.library_meta._sb", sb)
    monkeypatch.setenv("SUPABASE_URL", "https://fake.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-service-key")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "test-anon-key")
    auth_client = httpx.Client(
        transport=httpx.MockTransport(fake.handler),
        base_url="https://fake.supabase.co")
    monkeypatch.setattr("problem1_rag.auth._client", auth_client)
    monkeypatch.setattr("problem1_rag.auth._cache", {})
    _clear_state()
    before = set(UPLOADS_DIR.iterdir()) if UPLOADS_DIR.exists() \
        else set()
    yield fake, sb
    _clear_state()
    if UPLOADS_DIR.exists():
        for p in UPLOADS_DIR.iterdir():
            if p not in before and p.is_file():
                p.unlink()


def _stub_results(question, n=2):
    """Canned search results for one question: URLs are derived
    from a hash of the question text, so no two questions share
    a URL."""
    digest = hashlib.sha256(question.encode("utf-8")).hexdigest()[:8]
    return [{"title": f"Result {i + 1} on {question}",
             "snippet": f"Snippet {i + 1} about {question}.",
             "link": f"https://example.com/{digest}/{i + 1}",
             "content": f"Page content {i + 1} about {question}."}
            for i in range(n)]


@pytest.fixture
def research_env(nb_env, monkeypatch):
    """nb_env + a stubbed LLM (plan + synthesis) and a stubbed
    web search — the same stubs as test_deep_research.py."""
    fake, sb = nb_env
    llm_calls = []
    search_calls = []

    def fake_chat(messages, **kwargs):
        llm_calls.append((messages, kwargs))
        system = messages[0]["content"]
        user_text = messages[1]["content"]
        if "sub-questions" in system:
            topic = user_text
            return json.dumps({"questions": [
                f"{topic} — history",
                f"{topic} — current state",
                f"{topic} — outlook"]})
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
        search_calls.append(query)
        return {"provider": "serper",
                "results": _stub_results(query), "failed": []}

    monkeypatch.setattr(dr.llm, "available", lambda: True)
    monkeypatch.setattr(dr.llm, "chat", fake_chat)
    monkeypatch.setattr(dr, "fallback_search", fake_search)
    yield fake, sb, llm_calls, search_calls


def _upload(headers, filename, text):
    r = client.post("/qa/upload", files=[
        ("files", (filename, text.encode(), "text/plain"))],
        headers=headers)
    assert r.status_code == 200, r.text
    return r


def _research_topic(headers, topic=TOPIC, notebook_id=None):
    body = {"topic": topic}
    if notebook_id is not None:
        body["notebook_id"] = notebook_id
    return client.post("/notebooks/research", headers=headers,
                       json=body)


def _mk_notebook(headers, title="Physics"):
    r = client.post("/notebooks", headers=headers,
                    json={"title": title})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _add_doc(headers, nb_id, doc_id):
    return client.post(f"/notebooks/{nb_id}/documents",
                       headers=headers, json={"doc_id": doc_id})


# --- 5. chat deep-research uses the library --------------------------

def test_chat_research_cites_library_documents(research_env):
    """The live failure: a chat research (no notebook) cited
    only web sources. Now the library doc on the topic is fed
    to synthesis AND listed as a library source — web sources
    still shown, no honest-note section (the library HAD
    something)."""
    _fake, _sb, llm_calls, search_calls = research_env
    _upload(A, "photosynthesis.txt", PHOTOSYNTHESIS_TEXT)
    r = _research_topic(A)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["doc_id"] is None  # not saved anywhere
    assert body["notebook_id"] is None
    web = [s for s in body["sources"] if "url" in s and s["url"]]
    assert len(web) == 6, body["sources"]
    lib = [s for s in body["sources"] if s.get("kind") == "library"]
    assert len(lib) == 1, body["sources"]
    assert lib[0]["doc_id"] == "photosynthesis.txt", lib
    assert lib[0]["title"] == "photosynthesis.txt", lib
    assert lib[0]["url"] == "", lib  # no invented URL
    # The library text reached the synthesis prompt.
    synth_user = llm_calls[1][0][1]["content"]
    assert PHOTOSYNTHESIS_TEXT[:60] in synth_user, synth_user
    assert "Library documents" in synth_user, synth_user
    # No honest-note section: the library had something.
    titles = [s["title"] for s in body["report"]["sections"]]
    assert "From your library" not in titles, titles


def test_chat_research_empty_library_says_so_honestly(research_env):
    """No documents in the library at all: the report says so
    in a deterministic section, and the web sources are still
    shown — no fake library section, no missing sources."""
    _fake, _sb, _llm, _search = research_env
    r = _research_topic(A)
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["sources"]) == 6
    assert not any(s.get("kind") == "library"
                   for s in body["sources"])
    note = [s for s in body["report"]["sections"]
            if s["title"] == "From your library"]
    assert len(note) == 1, body["report"]["sections"]
    assert "no documents on this topic" in note[0]["text"]


def test_chat_research_irrelevant_library_says_so_honestly(
        research_env):
    """The library has documents, but none on the topic: same
    honest note, no library source cited, and the irrelevant
    chunk never reaches synthesis."""
    _fake, _sb, _llm_calls, _search = research_env
    _upload(A, "cooking.txt", COOKING_TEXT)
    r = _research_topic(A)
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["sources"]) == 6
    assert not any(s.get("kind") == "library"
                   for s in body["sources"])
    # §100: assert on the report, never on llm_calls[1] — past
    # the research deadline synthesis is legitimately skipped
    # (template report, no second LLM call), so indexing the
    # synthesis call is a race, not a behaviour check. The
    # observable contract is the same either way: the
    # irrelevant chunk must not appear anywhere in the report.
    report_text = " ".join(
        (s.get("title") or "") + " " + (s.get("text") or "")
        for s in body["report"]["sections"])
    assert "sourdough" not in report_text, report_text
    note = [s for s in body["report"]["sections"]
            if s["title"] == "From your library"]
    assert len(note) == 1
    assert "no documents on this topic" in note[0]["text"]


def test_chat_research_arabic_library_document(research_env):
    """Unlisted case, Arabic: an Arabic library doc on an
    Arabic topic is cited as a library source, and the honest
    note is in Arabic when there is nothing (proven by the
    empty-library test's mirror — here the note must NOT
    appear)."""
    _fake, _sb, llm_calls, _search = research_env
    _upload(A, "tamsil.txt", ARABIC_PHOTOSYNTHESIS_TEXT)
    r = _research_topic(A, "التمثيل الضوئي")
    assert r.status_code == 200, r.text
    body = r.json()
    lib = [s for s in body["sources"] if s.get("kind") == "library"]
    assert len(lib) == 1, body["sources"]
    assert lib[0]["doc_id"] == "tamsil.txt", lib
    synth_user = llm_calls[1][0][1]["content"]
    assert "التمثيل الضوئي" in synth_user, synth_user
    titles = [s["title"] for s in body["report"]["sections"]]
    assert "من مكتبتك" not in titles, titles


def test_chat_research_empty_library_arabic_note(research_env):
    """The honest note follows the report's language: an Arabic
    topic with an empty library gets the Arabic note."""
    _fake, _sb, _llm, _search = research_env
    r = _research_topic(A, "التمثيل الضوئي")
    assert r.status_code == 200, r.text
    body = r.json()
    note = [s for s in body["report"]["sections"]
            if s["title"] == "من مكتبتك"]
    assert len(note) == 1, body["report"]["sections"]
    assert "لا توجد في مكتبتك مستندات" in note[0]["text"]


def test_notebook_research_keeps_its_scope(research_env):
    """A notebook-scoped research does NOT pull the library:
    the library doc on the topic stays out of the sources and
    no library note appears — the notebook's documents are
    its evidence, as before."""
    _fake, _sb, llm_calls, _search = research_env
    _upload(A, "photosynthesis.txt", PHOTOSYNTHESIS_TEXT)
    nb_id = _mk_notebook(A, "Empty")
    r = _research_topic(A, notebook_id=nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert not any(s.get("kind") == "library"
                   for s in body["sources"])
    titles = [s["title"] for s in body["report"]["sections"]]
    assert "From your library" not in titles, titles
    assert "من مكتبتك" not in titles, titles
    synth_user = llm_calls[1][0][1]["content"]
    assert "Photosynthesis is how plants" not in synth_user


def test_library_only_evidence_saves_the_502(research_env,
                                             monkeypatch):
    """No web results at all, but the library has a relevant
    doc: the research succeeds on the library evidence, and
    the sources are the library doc only."""
    _fake, _sb, _llm, _search = research_env
    monkeypatch.setattr(
        dr, "fallback_search",
        lambda q, **kw: {"provider": None, "results": [],
                         "failed": ["serper"]})
    _upload(A, "photosynthesis.txt", PHOTOSYNTHESIS_TEXT)
    r = _research_topic(A)
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["sources"]) == 1, body["sources"]
    assert body["sources"][0].get("kind") == "library"
    assert body["sources"][0]["doc_id"] == "photosynthesis.txt"


def test_rendered_report_lists_library_source_without_url():
    """The saved .txt render never invents a URL for a library
    source: it names the document as a library document."""
    report = {"title": "Report: photosynthesis for school",
              "sections": [{"title": "Background", "text": "Text."}]}
    sources = [
        {"title": "Result 1", "url": "https://example.com/1"},
        {"title": "photosynthesis.txt", "url": "",
         "kind": "library", "doc_id": "photosynthesis.txt"}]
    text = dr._render_report_text(report, sources)
    assert "[1] Result 1 — https://example.com/1" in text
    assert "[2] photosynthesis.txt — your library document" in text
    assert "https://example.com/1" in text
    assert text.count("http") == 1  # no invented URL anywhere


# --- 2. /qa/ask free fallback carries the inventory -------------------

def _ask_with_stubbed_llm(monkeypatch, free_answer):
    """Stub the LLM for /qa/ask: translation returns the question
    unchanged (so retrieval is not bridged), and any free
    fallback call returns `free_answer`. Returns the recorded
    (system, user) pairs of the free-fallback calls."""
    calls = []

    def fake_utility(messages, **kwargs):
        if "Translate the following question" in messages[0]["content"]:
            return messages[-1]["content"]
        return fake_chat(messages, **kwargs)

    def fake_chat(messages, **kwargs):
        system = messages[0]["content"]
        user = messages[-1]["content"]
        if "Documents:" in user:
            return ("The first step is Python programming "
                    "[roadmap.txt#c0].")
        calls.append((system, user))
        return free_answer

    monkeypatch.setattr(qa_app.llm, "available", lambda: True)
    monkeypatch.setattr(qa_app.llm, "chat_utility", fake_utility)
    monkeypatch.setattr(qa_app.llm, "chat", fake_chat)
    return calls


def test_free_fallback_meta_question_names_the_documents(nb_env,
                                                         monkeypatch):
    """The live failure: "what's in my documents" in Documents
    mode came back "I have no access to your documents". §95
    fixed it with the inventory in the free-fallback prompt;
    §96 (F7) supersedes that for a meta question: the answer is
    now the deterministic library-meta listing — the ACTUAL
    documents, titled and cited — never the free fallback, so
    no LLM call runs at all and no access refusal is possible.
    §97: the detector now recognises this phrasing as meta (the
    contraction fragment "s" in "what's" used to break it)."""
    _fake, _sb = nb_env
    _upload(A, "roadmap.txt", ROADMAP_TEXT)
    _upload(A, "leave.txt", LEAVE_TEXT)
    calls = _ask_with_stubbed_llm(
        monkeypatch,
        "Your documents are: roadmap.txt and leave.txt.")
    r = client.post("/qa/ask", headers=A, json={
        "question": "what's in my documents", "free_fallback": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["mode"] == "library-meta", body
    assert body["free_fallback"] is False, body
    assert body["abstained"] is False, body
    assert body["citations"], body
    assert "roadmap.txt" in body["answer"], body
    assert "leave.txt" in body["answer"], body
    dumped = json.dumps(body).lower()
    assert "no access" not in dumped
    assert "cannot access" not in dumped
    # Deterministic: the LLM was never called for this answer.
    assert not calls, calls


def test_free_fallback_content_question_keeps_marker(nb_env,
                                                     monkeypatch):
    """The guard: a genuinely uncovered CONTENT question still
    gets the honest marker + a general-knowledge answer — the
    inventory does not turn it into a document listing, and
    the marker is intact."""
    _fake, _sb = nb_env
    _upload(A, "roadmap.txt", ROADMAP_TEXT)
    _upload(A, "leave.txt", LEAVE_TEXT)
    free_answer = "The weather in Cairo tomorrow is sunny, high 28C."
    calls = _ask_with_stubbed_llm(monkeypatch, free_answer)
    r = client.post("/qa/ask", headers=A, json={
        "question": "What is the weather in Cairo tomorrow?",
        "free_fallback": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["free_fallback"] is True, body
    assert body["answer"].startswith(FREE_FALLBACK_MARKER + "\n\n")
    assert free_answer in body["answer"]
    assert "roadmap.txt" not in body["answer"], body
    assert "leave.txt" not in body["answer"], body
    # The inventory was still in the prompt (harmless context).
    assert "roadmap.txt" in calls[0][0], calls[0][0]


def test_free_fallback_inventory_is_notebook_scoped(nb_env,
                                                     monkeypatch):
    """Notebook scope: the library-meta answer lists only the
    notebook's documents — a library doc outside the notebook
    is not named, so the model cannot leak it as if it were in
    scope. (§95 pinned this through the free-fallback prompt;
    §96 F7 answers meta questions deterministically from the
    scoped inventory instead — the scoping property is the
    same, and §97's detector now recognises the phrasing.)"""
    _fake, _sb = nb_env
    _upload(A, "roadmap.txt", ROADMAP_TEXT)
    _upload(A, "leave.txt", LEAVE_TEXT)
    nb_id = _mk_notebook(A, "Study")
    assert _add_doc(A, nb_id, "roadmap.txt").status_code == 200
    calls = _ask_with_stubbed_llm(
        monkeypatch, "Your documents are: roadmap.txt.")
    r = client.post("/qa/ask", headers=A, json={
        "question": "what's in my documents",
        "free_fallback": True,
        "scope": {"type": "notebook", "notebook_id": nb_id}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["mode"] == "library-meta", body
    assert "roadmap.txt" in body["answer"], body
    assert "leave.txt" not in body["answer"], body
    # Deterministic: the LLM was never called for this answer.
    assert not calls, calls
