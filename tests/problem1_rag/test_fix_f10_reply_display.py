"""Stage F10 — reply display: streaming, sources, attachments,
session context (server side).

- Bare URLs in answer text are rewritten into markdown links
  (domain as visible text); the saved .txt keeps raw URLs.
- Flashcards follow the session language, not the topic alone.
- Libraries prompts answer in the session language ("en" swaps
  the Arabic language lines for English, nothing else).
- /qa/upload returns the first file's extracted text (capped).
- The stream twins (/libraries/compare/stream,
  /libraries/research/stream, /notebooks/research/stream,
  /notebooks/flashcards/stream, /notebooks/{id}/flashcards/stream)
  emit the same contract as /qa/ask/stream: token deltas in
  order (where the payload is prose), progress stages (where
  it is structured JSON), then `done` with the FULL payload
  exactly as the plain endpoint returns it, or `error`.

Unlisted cases throughout: none of these topics, URLs or
messages appear in the production code.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag import app as qa_app
from problem1_rag import deep_research as dr
from problem1_rag import flashcards as fc
from problem1_rag.libraries import rag as lib_rag
from problem1_rag.libraries import research as lib_research
from problem1_rag.libraries import router as lib_router
from tests.problem1_rag.test_deep_research import (
    _stub_results, nb_env)  # noqa: F401  (fixture)
from tests.problem1_rag.test_flashcards import (  # noqa: F401
    fc_env, llm_env)
from tests.problem1_rag.test_libraries_compare import (
    _chat_disagreement, _run, _service_two, _zero_embed)
from tests.problem1_rag.test_libraries_research import _FakeChat

A = {"Authorization": "Bearer <redacted>"}


def _sse_frames(text):
    """[(event, data-dict)] for one SSE body, in order."""
    frames = []
    for chunk in (text or "").split("\n\n"):
        chunk = chunk.strip()
        if not chunk:
            continue
        event = None
        data = ""
        for line in chunk.splitlines():
            if line.startswith("event: "):
                event = line[7:].strip()
            elif line.startswith("data: "):
                data = line[6:]
        frames.append((event, json.loads(data) if data else None))
    return frames


# --- 1. Bare-URL rewriting ---------------------------------------


def test_strip_bare_urls_rewrites_to_domain_link():
    out = dr._strip_bare_urls(
        "See https://example.com/a%20b?x=1 for details.")
    assert out == ("See [example.com]"
                   "(https://example.com/a%20b?x=1) for details.")
    # A trailing sentence period is punctuation, not URL.
    assert dr._strip_bare_urls("At https://docs.python.org/3/.") == \
        "At [docs.python.org](https://docs.python.org/3/)."
    # A URL already inside a markdown link is left alone.
    assert dr._strip_bare_urls(
        "See [the docs](https://example.com/guide).") == \
        "See [the docs](https://example.com/guide)."
    # Several URLs in one text, each linked by its domain.
    out = dr._strip_bare_urls(
        "a https://one.example/x and https://two.example/y/z?q=1")
    assert out == ("a [one.example](https://one.example/x) and "
                   "[two.example](https://two.example/y/z?q=1)")
    # No URL: the text is unchanged.
    assert dr._strip_bare_urls("Plain text, no links.") == \
        "Plain text, no links."
    # An http URL rewrites the same way.
    assert "[example.com](http://example.com/p)" in \
        dr._strip_bare_urls("see http://example.com/p")


def test_sanitize_report_urls_only_touches_section_text():
    report = {"title": "T", "sections": [
        {"title": "Background",
         "text": "Read https://example.com/a%20b first."},
        {"title": "Outlook", "text": "No links here."}]}
    out = dr._sanitize_report_urls(report)
    # The URL survives only inside the link's href — never
    # as bare text.
    assert "[example.com](https://example.com/a%20b)" in \
        out["sections"][0]["text"]
    assert not re.search(r"(?<!\]\()https://example\.com/a%20b",
                         out["sections"][0]["text"])
    assert out["sections"][1]["text"] == "No links here."
    # The input is not mutated (the saved .txt is built from
    # the original report, with its raw URLs intact).
    assert "https://example.com/a%20b" in report["sections"][0]["text"]
    # ... and the saved .txt really does keep raw URLs.
    txt = dr._render_report_text(
        report, [{"title": "Result", "url": "https://example.com/x"}])
    assert "https://example.com/x" in txt


# --- 2. Flashcards session language -------------------------------


def test_flashcards_request_language_follows_session():
    # An Arabic session, an acronym topic, English documents:
    # Arabic cards (the topic alone used to say English).
    assert fc._request_language(
        "LLMs", "English documents here",
        ["اشرح لي الموضوع", "اعمل بطاقات"]) == "ar"
    # An English session, an Arabic topic: English cards.
    assert fc._request_language(
        "التمثيل الضوئي", "وثائق عربية",
        ["Explain photosynthesis", "make flashcards"]) == "en"
    # An explicit instruction mid-session wins (through the
    # vote: "answer in English" is a sentence, and recency
    # breaks the tie).
    assert fc._request_language(
        "LLMs", "وثائق عربية",
        ["اشرح لي", "answer in English"]) == "en"
    # No session: the old topic/documents rule is untouched.
    assert fc._request_language("التمثيل الضوئي", "English docs",
                                None) == "ar"
    assert fc._request_language("Photosynthesis", "وثائق عربية",
                                None) == "en"


# --- 3. Libraries prompts, session language ------------------------


def test_library_grounding_prompt_english_swaps_language_lines():
    ar = lib_rag.library_grounding_system_prompt("ar")
    assert "أجب بالعربية" in ar
    en = lib_rag.library_grounding_system_prompt("en")
    assert "Answer in English" in en
    assert "أجب بالعربية" not in en
    assert len(en) > 100
    # Live E2E 2026-12-10: the two swapped lines alone did
    # not hold against Arabic rules + Arabic evidence — the
    # "en" prompt carries an explicit translate block, first
    # and last.
    assert "translate it into English" in en
    assert en.startswith("LANGUAGE")
    assert en.rstrip().endswith("[L<n>] citation markers stay exactly as they are.")


def test_compare_and_research_prompts_english():
    en_compare = lib_research.compare_system_prompt("en")
    en_research = lib_research.research_system_prompt("en")
    for en in (en_compare, en_research):
        assert "Answer in English" in en
        assert "أجب بالعربية" not in en
        # Live E2E 2026-12-10: the explicit translate block,
        # first and last (see the grounding-prompt test above).
        assert "translate it into English" in en
        assert en.startswith("LANGUAGE")
    # Section headings stay Arabic in both: the parsers read
    # them (the content is English, the headings are the
    # parser's Arabic labels).
    assert "موضوع المسألة" in en_compare
    assert "الموضوع:" in en_research
    # "ar" returns the constants verbatim.
    assert lib_research.compare_system_prompt("ar") == \
        lib_research.COMPARE_SYSTEM_PROMPT
    assert lib_research.research_system_prompt("ar") == \
        lib_research.RESEARCH_SYSTEM_PROMPT


def _capturing(fn):
    """A chat that records every messages list it is called
    with, then delegates to `fn`."""
    calls = []

    def wrapped(messages, **kwargs):
        calls.append(messages)
        return fn(messages, **kwargs)

    wrapped.calls = calls
    return wrapped


def test_library_user_prompt_switches_language_with_session():
    # The live E2E caught this: the SYSTEM line alone does
    # not hold — an Arabic user message over Arabic evidence
    # made the model answer in Arabic even with the English
    # system line. The user prompt must switch too.
    cap = _capturing(lambda m, **k: "The pillars are six [L1].")
    out = _run(lib_rag.answer_from_libraries(
        question="ما هي شروط صحة البيع عند الفقهاء؟",
        session_messages=["Explain photosynthesis", "What is 2+2?"],
        chat=cap, chat_available=True, service=_service_two(),
        embed_fn=_zero_embed))
    assert out["answer"]
    # The chat is called twice: query expansion first, then
    # the synthesis — the synthesis is the call carrying the
    # evidence block.
    synth = [m for m in cap.calls
             if any("<library-evidence>" in (msg.get("content") or "")
                    for msg in m)]
    assert len(synth) == 1
    system, user = synth[0][0]["content"], synth[0][1]["content"]
    assert "answering in English" in system
    assert user.startswith("Question:")
    assert "Answer the question entirely in English" in user
    assert "translating the Arabic evidence into English" in user
    assert "السؤال" not in user
    # Arabic session: the Arabic prompt is untouched.
    cap_ar = _capturing(lambda m, **k: "شروط صحة البيع سبعة [L1].")
    _run(lib_rag.answer_from_libraries(
        question="ما هي شروط صحة البيع عند الفقهاء؟",
        session_messages=["اشرح لي البيع", "ما هي الشروط؟"],
        chat=cap_ar, chat_available=True, service=_service_two(),
        embed_fn=_zero_embed))
    assert cap_ar.calls[-1][1]["content"].startswith("السؤال:")
    assert "أجب بالعربية" in cap_ar.calls[-1][0]["content"]
    # No session: the question's own language rules (Arabic
    # question -> Arabic prompt).
    cap_none = _capturing(lambda m, **k: "شروط صحة البيع سبعة [L1].")
    _run(lib_rag.answer_from_libraries(
        question="ما هي شروط صحة البيع عند الفقهاء؟", session_messages=None,
        chat=cap_none, chat_available=True, service=_service_two(),
        embed_fn=_zero_embed))
    assert cap_none.calls[-1][1]["content"].startswith("السؤال:")


def test_compare_and_research_user_prompts_switch_language():
    # Compare: English session -> "Issue:" + English
    # instruction; Arabic session -> "المسألة:". (The chat
    # is called for query expansion first; the synthesis is
    # the call carrying the evidence block.)
    cap = _capturing(_chat_disagreement)
    _run(lib_research.compare_from_libraries(
        question="قارن بين أقوال العلماء في شروط صحة البيع عند الفقهاء",
        session_messages=["Explain photosynthesis", "What is 2+2?"],
        chat=cap, chat_available=True, service=_service_two(),
        embed_fn=_zero_embed))
    synth_c = [m for m in cap.calls
               if any("<library-evidence>" in (msg.get("content") or "")
                      for msg in m)]
    assert len(synth_c) == 1
    user = synth_c[0][1]["content"]
    assert user.startswith("Issue:")
    assert "in English" in user
    assert "المسألة" not in user
    cap_ar = _capturing(_chat_disagreement)
    _run(lib_research.compare_from_libraries(
        question="قارن بين أقوال العلماء في شروط صحة البيع عند الفقهاء",
        session_messages=["اشرح لي البيع"],
        chat=cap_ar, chat_available=True, service=_service_two(),
        embed_fn=_zero_embed))
    synth_ar = [m for m in cap_ar.calls
                if any("<library-evidence>" in (msg.get("content") or "")
                       for msg in m)]
    assert len(synth_ar) == 1
    assert synth_ar[0][1]["content"].startswith("المسألة:")
    # Research: the synthesis call (not the expansion call)
    # carries the topic prompt in the session language.
    fake = _FakeChat()
    cap_r = _capturing(fake)
    _run(lib_research.research_from_libraries(
        topic="شروط صحة البيع عند الفقهاء",
        session_messages=["Explain photosynthesis", "What is 2+2?"],
        chat=cap_r, chat_available=True, service=_service_two(),
        embed_fn=_zero_embed))
    synth = [m for m in cap_r.calls
             if any("Topic:" in (msg.get("content") or "")
                    or "الموضوع:" in (msg.get("content") or "")
                    for msg in m if msg.get("role") == "user")]
    assert len(synth) == 1
    synth_user = [msg["content"] for msg in synth[0]
                  if msg.get("role") == "user"][0]
    assert synth_user.startswith("Topic:")
    assert "in English" in synth_user


# --- 4. /qa/upload returns the extracted text ----------------------


def test_upload_returns_extracted_text_capped():
    app = FastAPI()
    app.include_router(qa_app.router)
    client = TestClient(app)
    text = ("Mahmoud Mohamed Montaser Helmy is an AI engineer "
            "based in Qena, Egypt.")
    r = client.post("/qa/upload", files=[
        ("files", ("cv.txt", text.encode(), "text/plain"))])
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["text"] == text
    assert body["chunks_indexed"] > 0
    # A long file is capped at 12,000 chars (a book does not
    # ride in the response; its chunks stay searchable).
    long_text = "word " * 4000  # 20,000 chars
    r = client.post("/qa/upload", files=[
        ("files", ("long.txt", long_text.encode(), "text/plain"))])
    assert r.status_code == 200, r.text
    assert len(r.json()["text"]) == 12000


# --- 5. Libraries stream endpoints ---------------------------------


def _lib_client(monkeypatch, chat):
    lib_router._set_service(_service_two())
    monkeypatch.setattr(lib_router, "_llm_for_request",
                        lambda: (chat, True))
    app = FastAPI()
    app.include_router(lib_router.router)
    return TestClient(app)


@pytest.fixture(autouse=True)
def _reset_lib_service():
    yield
    lib_router._set_service(None)


def _streaming_compare_chat(messages, **kwargs):
    cb = kwargs.get("on_token")
    if cb:
        cb("القول الأول ")
        cb("سبعة شروط [L1].")
    return _chat_disagreement(messages, **kwargs)


def test_compare_stream_tokens_then_done(monkeypatch):
    client = _lib_client(monkeypatch, _streaming_compare_chat)
    r = client.post("/libraries/compare/stream", json={
        "question": "ما هي شروط صحة البيع؟", "source_scope": "all"})
    assert r.status_code == 200, r.text
    frames = _sse_frames(r.text)
    events = [e for e, _ in frames]
    assert "done" in events
    # Tokens arrive, in order, before done.
    tokens = [d["text"] for e, d in frames if e == "token"]
    assert tokens == ["القول الأول ", "سبعة شروط [L1]."]
    assert events.index("token") < events.index("done")
    done = [d for e, d in frames if e == "done"][0]
    assert done["comparison"]
    assert done["sections"]
    assert done["question"] == "ما هي شروط صحة البيع؟"
    assert done["citations"]


def test_compare_stream_empty_question_is_400(monkeypatch):
    client = _lib_client(monkeypatch, _streaming_compare_chat)
    r = client.post("/libraries/compare/stream", json={
        "question": "   ", "source_scope": "all"})
    assert r.status_code == 400


class _StreamingFakeChat(_FakeChat):
    """_FakeChat that also emits the summary as token deltas."""

    def __call__(self, messages, **kwargs):
        cb = kwargs.get("on_token")
        if cb and "صيغ بحث" not in messages[0]["content"]:
            cb("الموضوع: شروط البيع ")
            cb("سبعة شروط [L1].")
        return super().__call__(messages, **kwargs)


def test_research_stream_tokens_then_done(monkeypatch):
    client = _lib_client(monkeypatch, _StreamingFakeChat())
    r = client.post("/libraries/research/stream", json={
        "topic": "شروط صحة البيع", "source_scope": "all"})
    assert r.status_code == 200, r.text
    frames = _sse_frames(r.text)
    events = [e for e, _ in frames]
    assert "done" in events
    tokens = [d["text"] for e, d in frames if e == "token"]
    assert tokens == ["الموضوع: شروط البيع ", "سبعة شروط [L1]."]
    done = [d for e, d in frames if e == "done"][0]
    assert done["themes"]
    assert done["bibliography"]
    assert done["topic"] == "شروط صحة البيع"


# --- 6. Deep research stream ----------------------------------------


@pytest.fixture
def research_env_stream(nb_env, monkeypatch):
    """research_env with a synthesis stub that emits token
    deltas (proving the token path) and a section that pastes
    a bare URL (proving the sanitizer runs on the stream's
    `done` payload)."""
    fake, sb = nb_env

    def fake_chat(messages, **kwargs):
        system = messages[0]["content"]
        user_text = messages[1]["content"]
        if "sub-questions" in system:
            topic = user_text
            return json.dumps({"questions": [
                f"{topic} — history", f"{topic} — current state"]})
        if "research report" in system:
            topic = user_text.split("\n", 1)[0].removeprefix("Topic: ")
            # The stub answers in the language the system
            # prompt names — so the session-language test can
            # prove the report follows the session, not the
            # topic.
            arabic = "in Arabic" in system
            payload = json.dumps({
                "title": f"Report: {topic}",
                "sections": [
                    {"title": "Background" if not arabic else "خلفية",
                     "text": ("Background from the sources [1]. "
                              "See https://example.com/a%20b?x=1."
                              if not arabic else
                              "خلفية من المصادر [1].")},
                    {"title": "Outlook" if not arabic else "نظرة",
                     "text": ("Outlook from the sources [2]."
                              if not arabic else
                              "نظرة مستقبلية من المصادر [2].")}]})
            cb = kwargs.get("on_token")
            if cb:
                cb(payload[:30])
                cb(payload[30:])
            return payload
        raise AssertionError("unexpected LLM call: " + system[:60])

    def fake_search(query, **kwargs):
        return {"provider": "serper",
                "results": _stub_results(query), "failed": []}

    monkeypatch.setattr(dr.llm, "available", lambda: True)
    monkeypatch.setattr(dr.llm, "chat", fake_chat)
    monkeypatch.setattr(dr, "fallback_search", fake_search)
    yield fake, sb


def test_research_stream_progress_tokens_done_and_no_raw_url(
        research_env_stream):
    from tests.problem1_rag.test_deep_research import client
    r = client.post("/notebooks/research/stream",
                    headers=A, json={"topic": "quantum batteries"})
    assert r.status_code == 200, r.text
    frames = _sse_frames(r.text)
    events = [e for e, _ in frames]
    # Progress names the phases, tokens stream, done closes.
    stages = [d["stage"] for e, d in frames if e == "progress"]
    assert stages == ["plan", "search", "explain"], stages
    tokens = [d["text"] for e, d in frames if e == "token"]
    assert len(tokens) == 2 and "".join(tokens)
    assert events.index("done") == len(events) - 1
    done = [d for e, d in frames if e == "done"][0]
    assert done["report"]["title"] == "Report: quantum batteries"
    assert done["sources"]
    # The bare URL the model pasted never reaches the reply:
    # it arrives only as a markdown link's href.
    body_text = json.dumps(done["report"], ensure_ascii=False)
    assert "[example.com](https://example.com/a%20b?x=1)" in body_text
    assert not re.search(r"(?<!\]\()https://example\.com/a%20b\?x=1",
                         body_text)


def test_research_stream_session_language(research_env_stream):
    """An Arabic session with an acronym topic: the report
    is ARABIC (the topic alone would flip it English) — the
    stub answers in the language the system prompt names,
    so Arabic section text proves the session decided."""
    from tests.problem1_rag.test_deep_research import client
    r = client.post("/notebooks/research/stream", headers=A, json={
        "topic": "LLMs",
        "session_messages": ["اشرح لي الموضوع", "اعمل بحث عميق"]})
    assert r.status_code == 200, r.text
    frames = _sse_frames(r.text)
    done = [d for e, d in frames if e == "done"][0]
    sections = done["report"]["sections"]
    assert sections[0]["title"] == "خلفية"
    assert "خلفية من المصادر" in sections[0]["text"]


# --- 7. Flashcards stream -------------------------------------------


def test_flashcards_topic_stream_progress_then_done(llm_env):
    from tests.problem1_rag.test_flashcards import (
        _seed_notebook, client)
    nb_id = _seed_notebook(A)
    r = client.post("/notebooks/flashcards/stream", headers=A, json={
        "topic": "annual leave", "notebook_id": nb_id, "count": 2})
    assert r.status_code == 200, r.text
    frames = _sse_frames(r.text)
    events = [e for e, _ in frames]
    # A deck is JSON, not prose: no tokens stream — a
    # progress stage names the wait instead.
    assert "token" not in events
    assert [d["stage"] for e, d in frames if e == "progress"] == ["quiz"]
    done = [d for e, d in frames if e == "done"][0]
    assert len(done["cards"]) == 2
    assert done["stored"] is True
    assert done["grounded"] is True


def test_flashcards_bound_stream_progress_then_done(llm_env):
    from tests.problem1_rag.test_flashcards import (
        _seed_notebook, client)
    nb_id = _seed_notebook(A)
    r = client.post(f"/notebooks/{nb_id}/flashcards/stream",
                    headers=A, json={"count": 2})
    assert r.status_code == 200, r.text
    frames = _sse_frames(r.text)
    events = [e for e, _ in frames]
    assert "token" not in events
    assert [d["stage"] for e, d in frames if e == "progress"] == ["quiz"]
    done = [d for e, d in frames if e == "done"][0]
    assert len(done["cards"]) == 2


def test_flashcards_stream_error_event_on_empty_notebook(llm_env):
    from tests.problem1_rag.test_flashcards import (
        _mk_notebook, client)
    row = _mk_notebook(A, "Empty")
    r = client.post(f"/notebooks/{row['id']}/flashcards/stream",
                    headers=A, json={"count": 2})
    assert r.status_code == 200, r.text
    frames = _sse_frames(r.text)
    # Progress fires before the generation, which then fails
    # on the empty notebook — progress + error, no done.
    assert [e for e, _ in frames] == ["progress", "error"]
    assert "message" in frames[1][1]
