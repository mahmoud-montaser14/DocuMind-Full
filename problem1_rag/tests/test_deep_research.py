"""Decision 77 tests — Deep Research.

All tests use the in-memory FakeSupabase from
test_supabase_store.py: no network, no real project. A Bearer
token IS the fake user id — "user-a" / "user-b" are two
different users. The LLM and the web search are both stubbed
(the search stub returns canned results with real-looking
URLs; the LLM stub answers the plan call with questions and
the synthesis call with a report), so the suite proves the
wiring — planning, per-question search, source assembly,
synthesis grounding, notebook save — without a key or the
network. The topics used are unlisted: nothing in the
production code names them, so a pass means the flow is
generic, not tuned to the test data.

Honest limit (same as decisions 70/75): true RLS enforcement
can only be proven against the live project — the fake
enforces the same owner checks in Python as a test-double of
the policies.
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
from problem1_rag.supabase_store import SupabaseError
from problem1_rag.tests.test_supabase_store import (
    FakeSupabase, _store_with_fake)

# Same pattern as test_notebooks.py: a minimal app with just the
# routers under test.
app = FastAPI()
app.include_router(qa_app.router)
app.include_router(nb.router)
app.include_router(dr.router)
client = TestClient(app)

LEAVE_TEXT = ("Annual leave is 21 days per year. The maximum annual "
              "leave that can be carried over is 7 days; the rest is "
              "forfeited.")
TOPIC = "quantum batteries for grid storage"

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


@pytest.fixture
def anon_env(monkeypatch):
    """Fake Supabase wired in, auth DISABLED (no env vars)."""
    fake = FakeSupabase()
    sb = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb)
    monkeypatch.setattr("problem1_rag.notebooks._sb", sb)
    monkeypatch.setattr("problem1_rag.deep_research._sb", sb)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    auth_client = httpx.Client(
        transport=httpx.MockTransport(fake.handler),
        base_url="https://fake.supabase.co")
    monkeypatch.setattr("problem1_rag.auth._client", auth_client)
    monkeypatch.setattr("problem1_rag.auth._cache", {})
    _clear_state()
    yield fake, sb
    _clear_state()


def _upload(headers, filename="notes.txt", text=LEAVE_TEXT):
    return client.post("/qa/upload", files=[
        ("files", (filename, text.encode(), "text/plain"))],
        headers=headers)


def _mk_notebook(headers, title="Physics"):
    r = client.post("/notebooks", headers=headers,
                    json={"title": title})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _add_doc(headers, nb_id, doc_id):
    return client.post(f"/notebooks/{nb_id}/documents",
                       headers=headers, json={"doc_id": doc_id})


def _seed_notebook(headers, doc="leave.txt", text=LEAVE_TEXT):
    assert _upload(headers, doc, text).status_code == 200
    nb_id = _mk_notebook(headers, "Study")
    assert _add_doc(headers, nb_id, doc).status_code == 200
    return nb_id


def _stub_results(question, n=2):
    """Canned search results for one question: URLs are derived
    from a hash of the question text, so no two questions share
    a URL and the test can tell exactly which results survived."""
    digest = hashlib.sha256(question.encode("utf-8")).hexdigest()[:8]
    return [{"title": f"Result {i + 1} on {question}",
             "snippet": f"Snippet {i + 1} about {question}.",
             "link": f"https://example.com/{digest}/{i + 1}",
             "content": f"Page content {i + 1} about {question}."}
            for i in range(n)]


@pytest.fixture
def research_env(nb_env, monkeypatch):
    """nb_env + a stubbed LLM (plan + synthesis) and a stubbed
    web search. The plan stub derives its questions from the
    topic, so an unlisted topic still gets sensible questions;
    the synthesis stub returns a fixed-shape report."""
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
            # The synthesis prompt leads with "Topic: <topic>".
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


def _research(headers, nb_id, topic=TOPIC):
    return client.post(f"/notebooks/{nb_id}/research",
                       headers=headers, json={"topic": topic})


# --- 1. Happy path -----------------------------------------------------


def test_research_happy_path(research_env):
    _fake, _sb, llm_calls, search_calls = research_env
    nb_id = _seed_notebook(A)
    r = _research(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    # The report comes from the synthesis stub.
    assert body["report"]["title"] == f"Report: {TOPIC}"
    assert [s["title"] for s in body["report"]["sections"]] == [
        "Background", "Outlook"]
    # Exactly two LLM calls: one plan, one synthesis.
    assert len(llm_calls) == 2
    assert "sub-questions" in llm_calls[0][0][0]["content"]
    assert "research report" in llm_calls[1][0][0]["content"]
    assert llm_calls[0][0][1]["content"] == TOPIC
    assert llm_calls[0][1]["temperature"] == 0.0
    assert llm_calls[1][1]["temperature"] == 0.0
    # One search per planned question (3 <= 5 cap), each the
    # stub's question text.
    assert len(search_calls) == 3
    assert search_calls == [f"{TOPIC} — history",
                            f"{TOPIC} — current state",
                            f"{TOPIC} — outlook"]
    # The notebook's own documents reached the synthesis prompt
    # as the extra source.
    assert LEAVE_TEXT in llm_calls[1][0][1]["content"]
    # Sources are exactly the stubbed results (2 per question),
    # in order — no invented URLs — plus the notebook's own
    # document (§96, P1-3: notebook-scoped research cites its
    # own documents).
    expected = []
    for q in search_calls:
        expected.extend(_stub_results(q))
    assert body["sources"] == [
        {"title": res["title"], "url": res["link"]}
        for res in expected] + [
        {"title": "leave.txt", "url": "", "kind": "notebook",
         "doc_id": "leave.txt"}]
    # The report was saved into the notebook.
    doc_id = body["doc_id"]
    assert doc_id is not None
    assert doc_id.startswith("research-quantum-batteries-for-grid-st")
    assert doc_id.endswith(".txt")
    r = client.get(f"/notebooks/{nb_id}/documents", headers=A)
    assert r.status_code == 200, r.text
    assert doc_id in r.json()["documents"]
    # ... and it is a real library document.
    docs = client.get("/qa/documents", headers=A).json()["documents"]
    assert any(d["doc_id"] == doc_id for d in docs)


def test_research_unlisted_topic(research_env):
    """A topic nowhere in the code gets the same treatment —
    the flow is generic, not tuned to the test data."""
    _fake, _sb, _llm, search_calls = research_env
    topic = "solar-powered desalination in the Red Sea"
    nb_id = _mk_notebook(A, "Empty")
    r = _research(A, nb_id, topic)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["report"]["title"] == f"Report: {topic}"
    assert len(search_calls) == 3
    assert all(topic in q for q in search_calls)
    assert len(body["sources"]) == 6
    assert all(s["url"].startswith("https://example.com/")
               for s in body["sources"])
    assert body["doc_id"] is not None


def test_report_sources_match_stubbed_results(research_env):
    """Every returned source URL is one the search returned,
    and every search result is in the list — nothing invented,
    nothing dropped. The section text carries no URLs at all
    (references are [n] numbers, resolved against `sources`)."""
    _fake, _sb, _llm, search_calls = research_env
    nb_id = _mk_notebook(A, "Empty")
    r = _research(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    stubbed_urls = {res["link"] for q in search_calls
                    for res in _stub_results(q)}
    returned_urls = {s["url"] for s in body["sources"]}
    assert returned_urls == stubbed_urls
    assert len(body["sources"]) == len(stubbed_urls)
    for section in body["report"]["sections"]:
        assert "http" not in section["text"]


def test_sources_are_top_level_and_rendered_report_lists_them(
        research_env):
    """Fix round 2 (live, 2026-12-06): the Studio render read
    r.sources (inside `report`) and showed no sources list —
    the endpoint returns `sources` at the TOP level, and the
    rendered report document lists them. The contract the UI
    depends on: `report` carries no `sources` key; the
    top-level `sources` are real search URLs (title + URL);
    and the rendered report text lists every one of them, so
    the [n] citations in the sections resolve against it."""
    _fake, _sb, _llm, search_calls = research_env
    nb_id = _mk_notebook(A, "Empty")
    r = _research(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert "sources" not in body["report"]
    sources = body["sources"]
    assert len(sources) == 6
    for source in sources:
        assert source["title"]
        assert source["url"].startswith("https://")
    text = dr._render_report_text(body["report"], sources)
    assert "Sources:" in text
    for source in sources:
        assert source["title"] in text
        assert source["url"] in text
    assert "[1]" in text and "[2]" in text


def test_research_empty_notebook_works(research_env):
    """An empty notebook is fine — the web is the source."""
    _fake, _sb, _llm, _search = research_env
    nb_id = _mk_notebook(A, "Empty")
    r = _research(A, nb_id)
    assert r.status_code == 200, r.text
    assert r.json()["doc_id"] is not None


# --- 2. Search failures ------------------------------------------------


def test_one_failing_search_does_not_fail_research(research_env,
                                                   monkeypatch):
    """One dead provider (the stub raises for one sub-question)
    skips that question — the research still succeeds with the
    other questions' results."""
    _fake, _sb, _llm, search_calls = research_env

    def flaky_search(query, **kwargs):
        search_calls.append(query)
        if "current state" in query:
            raise RuntimeError("provider down")
        return {"provider": "serper",
                "results": _stub_results(query), "failed": []}

    monkeypatch.setattr(dr, "fallback_search", flaky_search)
    nb_id = _mk_notebook(A, "Empty")
    r = _research(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    # Only the two surviving questions' results (2 each).
    expected = []
    for q in (f"{TOPIC} — history", f"{TOPIC} — outlook"):
        expected.extend(_stub_results(q))
    assert body["sources"] == [
        {"title": res["title"], "url": res["link"]}
        for res in expected]
    assert body["doc_id"] is not None


def test_all_searches_fail_but_notebook_docs_save_it(research_env,
                                                     monkeypatch):
    """No web results at all, but the notebook has documents:
    the synthesis runs on the notebook evidence instead."""
    _fake, _sb, llm_calls, _search = research_env
    monkeypatch.setattr(
        dr, "fallback_search",
        lambda q, **kw: {"provider": None, "results": [],
                         "failed": ["serper"]})
    nb_id = _seed_notebook(A)
    r = _research(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    # §96 (P1-3): the notebook's own documents are cited —
    # the sources list is no longer empty when the notebook
    # saved the research.
    assert body["sources"] == [
        {"title": "leave.txt", "url": "", "kind": "notebook",
         "doc_id": "leave.txt"}]
    assert body["doc_id"] is not None
    assert LEAVE_TEXT in llm_calls[1][0][1]["content"]


def test_no_evidence_at_all_is_502(research_env, monkeypatch):
    """No search results AND an empty notebook: there is
    nothing to ground a report in, so the endpoint says so
    instead of inventing one."""
    _fake, _sb, llm_calls, _search = research_env
    monkeypatch.setattr(
        dr, "fallback_search",
        lambda q, **kw: {"provider": None, "results": [],
                         "failed": ["serper"]})
    nb_id = _mk_notebook(A, "Empty")
    r = _research(A, nb_id)
    assert r.status_code == 502, r.text
    assert "no results" in r.json()["detail"]
    # The synthesis LLM call never ran — nothing to synthesize.
    assert len(llm_calls) == 1


# --- 3. LLM fallbacks --------------------------------------------------


def test_plan_failure_falls_back_to_topic(research_env, monkeypatch):
    """The plan call raises (transient provider failure): the
    topic itself becomes the single sub-question."""
    _fake, _sb, _llm, search_calls = research_env

    def flaky_chat(messages, **kwargs):
        if "sub-questions" in messages[0]["content"]:
            raise RuntimeError("provider down")
        return json.dumps({
            "title": f"Report: {TOPIC}",
            "sections": [{"title": "Findings",
                          "text": "Findings from the sources [1]."}]})

    monkeypatch.setattr(dr.llm, "chat", flaky_chat)
    nb_id = _mk_notebook(A, "Empty")
    r = _research(A, nb_id)
    assert r.status_code == 200, r.text
    assert search_calls == [TOPIC]
    assert len(r.json()["sources"]) == 2


def test_plan_bad_json_falls_back_to_topic(research_env, monkeypatch):
    """The plan call answers non-JSON: same fallback."""
    _fake, _sb, _llm, search_calls = research_env

    def bad_plan_chat(messages, **kwargs):
        if "sub-questions" in messages[0]["content"]:
            return "not json at all"
        return json.dumps({
            "title": f"Report: {TOPIC}",
            "sections": [{"title": "Findings",
                          "text": "Findings [1]."}]})

    monkeypatch.setattr(dr.llm, "chat", bad_plan_chat)
    nb_id = _mk_notebook(A, "Empty")
    r = _research(A, nb_id)
    assert r.status_code == 200, r.text
    assert search_calls == [TOPIC]


def test_synthesis_bad_json_falls_back_to_template(research_env,
                                                  monkeypatch):
    """The synthesis call answers non-JSON: the deterministic
    template report is built from the search results instead —
    one section per sub-question, text from the snippets."""
    _fake, _sb, _llm, search_calls = research_env

    def bad_synth_chat(messages, **kwargs):
        if "research report" in messages[0]["content"]:
            return "not json at all"
        return json.dumps({"questions": [f"{TOPIC} — history"]})

    monkeypatch.setattr(dr.llm, "chat", bad_synth_chat)
    nb_id = _mk_notebook(A, "Empty")
    r = _research(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["report"]["title"] == TOPIC
    assert len(body["report"]["sections"]) == 1
    section = body["report"]["sections"][0]
    assert section["title"] == f"{TOPIC} — history"
    assert "Page content 1 about" in section["text"]
    assert body["doc_id"] is not None


def test_search_calls_capped_at_five(research_env, monkeypatch):
    """A plan that returns 7 questions still runs at most 5
    searches — the first 5 questions."""
    _fake, _sb, _llm, search_calls = research_env

    def many_questions_chat(messages, **kwargs):
        if "sub-questions" in messages[0]["content"]:
            return json.dumps({"questions": [
                f"{TOPIC} — q{i}" for i in range(7)]})
        return json.dumps({
            "title": f"Report: {TOPIC}",
            "sections": [{"title": "Findings",
                          "text": "Findings [1]."}]})

    monkeypatch.setattr(dr.llm, "chat", many_questions_chat)
    nb_id = _mk_notebook(A, "Empty")
    r = _research(A, nb_id)
    assert r.status_code == 200, r.text
    assert len(search_calls) == 5
    assert search_calls == [f"{TOPIC} — q{i}" for i in range(5)]


# --- 4. Save failure ---------------------------------------------------


def test_save_failure_still_returns_report(research_env, monkeypatch):
    """The ingest fails (storage down): the report is still
    returned, with doc_id null."""
    _fake, _sb, _llm, _search = research_env
    from fastapi import HTTPException as _HTTPException
    monkeypatch.setattr(
        dr, "ingest_text_document",
        lambda *a, **kw: (_ for _ in ()).throw(
            _HTTPException(status_code=502, detail="storage down")))
    nb_id = _mk_notebook(A, "Empty")
    r = _research(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["doc_id"] is None
    assert body["report"]["title"] == f"Report: {TOPIC}"
    assert len(body["sources"]) == 6


def test_notebook_add_failure_still_returns_report(research_env,
                                                  monkeypatch):
    """The ingest succeeds but the notebook add fails (e.g. the
    50-doc cap): same — report returned, doc_id null. The
    document stays in the library, like the links flow."""
    _fake, _sb, _llm, _search = research_env
    monkeypatch.setattr(
        dr, "_sb",
        _FailingAddStore(_sb))
    nb_id = _mk_notebook(A, "Empty")
    r = _research(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["doc_id"] is None
    assert len(body["sources"]) == 6
    doc_id = [d["doc_id"] for d in
              client.get("/qa/documents", headers=A).json()["documents"]
              if d["doc_id"].startswith("research-")]
    assert len(doc_id) == 1  # saved in the library, not the notebook


class _FailingAddStore:
    """A store wrapper whose add_notebook_document always fails
    (the 50-doc cap path), delegating everything else."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def add_notebook_document(self, *args, **kwargs):
        raise SupabaseError("notebook full")


# --- 5. Auth / validation ----------------------------------------------


def test_empty_topic_400(research_env):
    _fake, _sb, llm_calls, search_calls = research_env
    nb_id = _mk_notebook(A, "Empty")
    for bad in ("", "   "):
        r = client.post(f"/notebooks/{nb_id}/research",
                        headers=A, json={"topic": bad})
        assert r.status_code == 400, r.text
        assert r.json()["detail"] == "topic must not be empty."
    assert llm_calls == [] and search_calls == []


def test_unknown_notebook_404(research_env):
    _fake, _sb, _llm, _search = research_env
    r = _research(A, "nb-9999")
    assert r.status_code == 404, r.text


def test_cross_user_notebook_404(research_env):
    """User B researching user A's notebook reads exactly as
    absent — and nothing of A's is touched."""
    _fake, _sb, llm_calls, search_calls = research_env
    nb_id = _seed_notebook(A)
    r = _research(B, nb_id)
    assert r.status_code == 404, r.text
    assert llm_calls == [] and search_calls == []
    r = client.get(f"/notebooks/{nb_id}/documents", headers=A)
    assert r.json()["documents"] == ["leave.txt"]


def test_research_needs_llm(nb_env, monkeypatch):
    """No LLM configured: 503 before any search runs."""
    _fake, _sb = nb_env
    monkeypatch.setattr(dr.llm, "available", lambda: False)
    nb_id = _seed_notebook(A)
    r = _research(A, nb_id)
    assert r.status_code == 503, r.text
    assert r.json()["detail"] == "No language model is configured."


def test_anonymous_research_503(anon_env):
    """Unconfigured Supabase (anonymous): 503, like the other
    notebook writes."""
    _fake, _sb = anon_env
    r = client.post("/notebooks/nb-1/research",
                    json={"topic": TOPIC})
    assert r.status_code == 503, r.text
    assert r.json()["detail"] == "Deep Research is not configured."


# --- 6. Decision 84: topic endpoint (notebook optional) ----------------


def _research_topic(headers, topic=TOPIC, notebook_id=None):
    body = {"topic": topic}
    if notebook_id is not None:
        body["notebook_id"] = notebook_id
    return client.post("/notebooks/research", headers=headers,
                       json=body)


def test_topic_research_with_notebook_saves_like_the_studio_tab(
        research_env):
    """With a notebook_id the topic endpoint behaves exactly
    like POST /notebooks/{id}/research: same report, same
    sources, saved into the notebook."""
    _fake, _sb, llm_calls, search_calls = research_env
    nb_id = _seed_notebook(A)
    r = _research_topic(A, notebook_id=nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["report"]["title"] == f"Report: {TOPIC}"
    assert body["notebook_id"] == nb_id
    # 6 web sources + the notebook's own document (§96, P1-3).
    assert len(body["sources"]) == 7
    assert {"title": "leave.txt", "url": "", "kind": "notebook",
            "doc_id": "leave.txt"} in body["sources"]
    doc_id = body["doc_id"]
    assert doc_id is not None
    assert doc_id.startswith("research-quantum-batteries-for-grid-st")
    r = client.get(f"/notebooks/{nb_id}/documents", headers=A)
    assert doc_id in r.json()["documents"]
    assert len(llm_calls) == 2 and len(search_calls) == 3


def test_topic_research_without_notebook_is_not_saved(research_env):
    """Without a notebook_id the report is grounded in web
    search alone and is NOT saved anywhere: doc_id null, and
    no research- document appears in the library."""
    _fake, _sb, llm_calls, search_calls = research_env
    r = _research_topic(A)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["report"]["title"] == f"Report: {TOPIC}"
    assert body["doc_id"] is None
    assert body["notebook_id"] is None
    assert len(body["sources"]) == 6
    assert len(llm_calls) == 2 and len(search_calls) == 3
    docs = client.get("/qa/documents", headers=A).json()["documents"]
    assert not any(d["doc_id"].startswith("research-")
                   for d in docs)


def test_topic_research_unlisted_topic_without_notebook(research_env):
    _fake, _sb, _llm, search_calls = research_env
    topic = "perovskite solar cells for desert grids"
    r = _research_topic(A, topic)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["report"]["title"] == f"Report: {topic}"
    assert body["doc_id"] is None
    assert len(search_calls) == 3
    assert all(topic in q for q in search_calls)


def test_topic_research_unknown_notebook_404(research_env):
    _fake, _sb, llm_calls, search_calls = research_env
    r = _research_topic(A, notebook_id="nb-9999")
    assert r.status_code == 404, r.text
    assert llm_calls == [] and search_calls == []


def test_topic_research_cross_user_notebook_404(research_env):
    _fake, _sb, llm_calls, search_calls = research_env
    nb_id = _seed_notebook(A)
    r = _research_topic(B, notebook_id=nb_id)
    assert r.status_code == 404, r.text
    assert llm_calls == [] and search_calls == []


def test_topic_research_empty_topic_400(research_env):
    _fake, _sb, llm_calls, search_calls = research_env
    for bad in ("", "   "):
        r = _research_topic(A, bad)
        assert r.status_code == 400, r.text
        assert r.json()["detail"] == "topic must not be empty."
    assert llm_calls == [] and search_calls == []


def test_topic_research_no_evidence_502(research_env, monkeypatch):
    """No notebook and a search that returns nothing: 502,
    not an invented report."""
    _fake, _sb, llm_calls, _search = research_env
    monkeypatch.setattr(
        dr, "fallback_search",
        lambda query, **kwargs: {"provider": "serper",
                                 "results": [], "failed": []})
    r = _research_topic(A)
    assert r.status_code == 502, r.text
    assert "no results" in r.json()["detail"]


def test_topic_research_anonymous_503(anon_env):
    _fake, _sb = anon_env
    r = _research_topic(None, TOPIC)
    assert r.status_code == 503, r.text
    assert r.json()["detail"] == "Deep Research is not configured."


# --- Change 5: the report follows the topic's language ----------------


def test_research_report_uses_topic_language_arabic(research_env):
    """Change 5: an Arabic topic gets an Arabic report — the
    plan questions AND the synthesis run in Arabic, not in the
    (English) search results' language. (Fails on pre-change
    code, where neither prompt named a language at all.)"""
    _fake, _sb, llm_calls, search_calls = research_env
    topic = "الذكاء الاصطناعي في التعليم"
    r = client.post("/notebooks/research", headers=A,
                    json={"topic": topic})
    assert r.status_code == 200, r.text
    assert r.json()["report"]["title"] == f"Report: {topic}"
    assert len(llm_calls) == 2
    plan_system = llm_calls[0][0][0]["content"]
    synth_system = llm_calls[1][0][0]["content"]
    assert "Write the questions in Arabic" in plan_system, plan_system
    assert "Write the report in Arabic" in synth_system, synth_system
    assert "keep technical terms in English" in synth_system, \
        synth_system


def test_research_report_uses_topic_language_english(research_env):
    """The mirror: an English topic gets an English report."""
    _fake, _sb, llm_calls, search_calls = research_env
    r = client.post("/notebooks/research", headers=A,
                    json={"topic": "quantum batteries for grid storage"})
    assert r.status_code == 200, r.text
    plan_system = llm_calls[0][0][0]["content"]
    synth_system = llm_calls[1][0][0]["content"]
    assert "Write the questions in English" in plan_system, plan_system
    assert "Write the report in English" in synth_system, synth_system
