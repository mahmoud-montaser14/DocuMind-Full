"""§106 (worker E) — audio-overview scripts must not assert
model/product version numbers the sources never state.

Live failure (?v=105 live-verify): a generated audio-overview
script mentioned GPT-5.4, Gemini 3.1 Pro and Claude Sonnet 5 —
versions that do not exist. The script prompt
(`problem1_rag/audio_overview.py`, `_SCRIPT_SYSTEM`) says only
"Use ONLY the documents below; do not add facts from outside
them", and the script is returned verbatim — unlike the
notebook summary path, which runs `_mark_unsourced_numbers`
(`problem1_rag/notebooks.py:544-548`), the audio path has no
post-generation check at all. (That helper would not have
caught it either: it explicitly skips version-like tokens
such as "1.2.3", `notebooks.py:1255-1260`.)

The fix under test (see
`hidden_files/section106/worker-e-audio-history-spec.md`):
a grounding rule in the system prompt — a version number may
be stated ONLY when it appears verbatim in the documents —
PLUS a deterministic server-side guard,
`ao._drop_unsourced_versions(script, context_text)`, applied
in `_script()` (the one choke point shared by the notebook,
topic and stream endpoints): a version mention whose
name+number pair never appears in the context has the number
dropped and the bare name kept. No list of real model
versions anywhere — the check is "does this exact name+number
appear in the sources", so it generalises to models that do
not exist yet. A spoken script must not carry a "(غير موثّق)"
mark (it would be read aloud), so unsourced versions are
DROPPED, not marked.

Test content is deliberately invented (Atlas / Beacon /
Meridian / Kestrel — none of them real products), plus one
test in the shape of the live failure, so the tests prove
generalisation rather than memorising the live strings.
The LLM is stubbed throughout; no live calls. The synthesis
backend is stubbed or made to fail (`_no_audio`), so a
failed synthesis never stores a cache entry and the
fingerprint cache cannot leak a script between tests.

These tests are RED on the pre-fix code: `_script()` returns
the stubbed script verbatim and `_drop_unsourced_versions`
does not exist yet.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag import app as qa_app
from problem1_rag import audio_overview as ao
from problem1_rag import notebooks as nb
from problem1_rag.tests.test_supabase_store import (
    FakeSupabase, _store_with_fake)

# Same minimal-app pattern as test_audio_overview.py.
app = FastAPI()
app.include_router(qa_app.router)
app.include_router(nb.router)
app.include_router(ao.router)
client = TestClient(app)

# Invented products only — no real model names, so a pass
# cannot come from memorising the live GPT/Gemini/Claude
# strings. Sourced version in the docs: "Beacon 2" only.
DOC_MODELS = (
    "Atlas is an open language model for summarising reports. "
    "Beacon 2 is the second release of the Beacon assistant, "
    "used for drafting emails. "
    "Meridian handles scheduling and reminders.")
# What a hallucinating LLM returns for those docs: Atlas 7.3
# (dotted, never stated), Meridian 4 (bare integer after a
# capitalised name, never stated), Kestrel 1.0 (a product the
# docs never mention at all) — plus ordinary numbers that
# MUST survive: "21 days" (bare integer after a lowercase
# word) and "2024" (a year).
HALLUCINATED_SCRIPT = (
    "Welcome to your overview. Atlas 7.3 leads the comparison, "
    "while Beacon 2 drafts your emails, Meridian 4 handles "
    "scheduling, and Kestrel 1.0 is the newest option. "
    "The team waited 21 days for approval in 2024.")
CLEANED_SCRIPT = (
    "Welcome to your overview. Atlas leads the comparison, "
    "while Beacon 2 drafts your emails, Meridian handles "
    "scheduling, and Kestrel is the newest option. "
    "The team waited 21 days for approval in 2024.")

A = {"Authorization": "Bearer user-a"}

SCRIPT_EN = ("Welcome to your overview. Annual leave is 21 days per "
             "year, and at most 7 days can be carried over.")


def _clear_state():
    qa_app.store.clear()
    qa_app._history.clear()
    qa_app._loaded_files.clear()
    qa_app.stores.clear()
    qa_app._histories.clear()
    qa_app._notebook_histories.clear()
    qa_app._loaded_files_by_user.clear()


@pytest.fixture
def ao_env(monkeypatch):
    """Fake Supabase + auth ENABLED — same wiring as
    test_audio_overview.py's ao_env."""
    fake = FakeSupabase()
    sb = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb)
    monkeypatch.setattr("problem1_rag.notebooks._sb", sb)
    monkeypatch.setattr("problem1_rag.library_meta._sb", sb)
    monkeypatch.setenv("SUPABASE_URL", "https://fake.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-service-key")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "test-anon-key")
    import httpx
    auth_client = httpx.Client(
        transport=httpx.MockTransport(fake.handler),
        base_url="https://fake.supabase.co")
    monkeypatch.setattr("problem1_rag.auth._client", auth_client)
    monkeypatch.setattr("problem1_rag.auth._cache", {})
    _clear_state()
    yield fake, sb
    _clear_state()


@pytest.fixture
def llm_env(ao_env, monkeypatch):
    """ao_env + a fake LLM that records its prompts and
    returns a fixed spoken script."""
    fake, sb = ao_env
    calls = []

    def fake_chat(messages, **kwargs):
        calls.append((messages, kwargs))
        return SCRIPT_EN

    monkeypatch.setattr(ao.llm, "available", lambda: True)
    monkeypatch.setattr(ao.llm, "chat", fake_chat)
    yield fake, sb, calls


def _upload(headers, filename="notes.txt", text=DOC_MODELS):
    return client.post("/qa/upload", files=[
        ("files", (filename, text.encode(), "text/plain"))],
        headers=headers)


def _mk_notebook(headers, title="Models"):
    r = client.post("/notebooks", headers=headers,
                    json={"title": title})
    assert r.status_code == 201, r.text
    return r.json()


def _add_doc(headers, nb_id, doc_id):
    return client.post(f"/notebooks/{nb_id}/documents",
                       headers=headers, json={"doc_id": doc_id})


def _seed_notebook(headers, doc="models.txt", text=DOC_MODELS,
                   title="Models"):
    assert _upload(headers, doc, text).status_code == 200
    row = _mk_notebook(headers, title)
    assert _add_doc(headers, row["id"], doc).status_code == 200
    return row["id"]


def _no_audio(monkeypatch):
    """The synthesis backend fails — the endpoint still
    returns the script with audio_available=false, and (as a
    side effect the tests rely on) no cache entry is stored."""
    monkeypatch.setattr(
        ao, "_synthesize_gtts",
        lambda script, lang: (_ for _ in ()).throw(
            RuntimeError("gTTS down")))


def _hallucinating_llm(monkeypatch):
    monkeypatch.setattr(
        ao.llm, "chat",
        lambda messages, **kw: HALLUCINATED_SCRIPT)


# --- 1. The guard itself (unit) ---------------------------------------


def test_live_shape_versions_dropped_names_kept():
    """The live failure in shape: the docs name GPT, Gemini
    and Claude with NO versions; the script asserts 5.4, 3.1
    and 5. Names survive, numbers go."""
    ctx = "GPT, Gemini and Claude are popular language models."
    script = ("GPT-5.4, Gemini 3.1 Pro and Claude Sonnet 5 "
              "lead the field.")
    assert ao._drop_unsourced_versions(script, ctx) == (
        "GPT, Gemini Pro and Claude Sonnet lead the field.")


def test_invented_models_unsourced_versions_dropped():
    """Unlisted invented models: dotted (Atlas 7.3), bare
    integer after a capitalised name (Meridian 4), and a
    product absent from the docs entirely (Kestrel 1.0)."""
    assert ao._drop_unsourced_versions(
        HALLUCINATED_SCRIPT, DOC_MODELS) == CLEANED_SCRIPT


def test_sourced_versions_kept_verbatim():
    """A version the docs DO state — dotted and bare — is
    kept exactly as written."""
    ctx = ("Atlas 7.3 was released in spring. "
           "Beacon 2 drafts emails.")
    script = "Atlas 7.3 is fast, and Beacon 2 drafts emails."
    assert ao._drop_unsourced_versions(script, ctx) == script


def test_hyphen_vs_space_spelling_still_counts_as_sourced():
    """The docs write Atlas-7.3, the script writes Atlas 7.3:
    the same name+number pair, so it is sourced."""
    ctx = "Atlas-7.3 was released in spring."
    assert ao._drop_unsourced_versions(
        "Atlas 7.3 is fast.", ctx) == "Atlas 7.3 is fast."


def test_multidot_version_dropped():
    """Atlas 7.3.1 with no such version in the docs. This is
    the case _mark_unsourced_numbers explicitly exempts as
    "version-like" (notebooks.py) — the audio guard must NOT
    exempt it, because versions are exactly what it guards."""
    ctx = "Atlas is an open language model."
    assert ao._drop_unsourced_versions(
        "Atlas 7.3.1 is the newest release.", ctx) == (
            "Atlas is the newest release.")


def test_version_word_keeps_word_drops_number():
    """A bare 'version 9.1' claim with nothing behind it:
    the number goes, the word 'version' stays (dropping the
    word too would leave 'The new is out')."""
    ctx = "Atlas is an open language model."
    assert ao._drop_unsourced_versions(
        "The new version 9.1 is out.", ctx) == (
            "The new version is out.")


def test_v_prefix_dropped_with_number():
    """'Atlas v9.1' — the attached 'v' goes with the number,
    the name stays."""
    ctx = "Atlas is an open language model."
    assert ao._drop_unsourced_versions(
        "Atlas v9.1 is fast.", ctx) == "Atlas is fast."


def test_ordinary_numbers_and_years_untouched():
    """Numbers that are not version claims are never touched:
    a count after a lowercase word (waited 21 days), a year
    (in 2024), and a count at a sentence start."""
    ctx = DOC_MODELS
    script = ("The team waited 21 days for approval in 2024. "
              "21 days is a long time.")
    assert ao._drop_unsourced_versions(script, ctx) == script


def test_empty_context_returns_unchanged():
    """No context means no check — the script returns
    unchanged, never with every number stripped (the same
    fail-open convention as _mark_unsourced_numbers). The
    endpoints never call the guard with empty context (an
    empty notebook 400s first)."""
    script = "Atlas 7.3 leads the field."
    assert ao._drop_unsourced_versions(script, "") == script
    assert ao._drop_unsourced_versions(script, None) == script


def test_drop_is_idempotent():
    """Applying the guard twice changes nothing the second
    time — a cached or re-processed script is stable."""
    once = ao._drop_unsourced_versions(
        HALLUCINATED_SCRIPT, DOC_MODELS)
    assert once == CLEANED_SCRIPT
    assert ao._drop_unsourced_versions(once, DOC_MODELS) == once


# --- 2. The prompt ------------------------------------------------------


def test_system_prompt_states_version_grounding_rule(llm_env,
                                                    monkeypatch):
    """The system prompt must carry the version rule, not
    just the generic 'only the documents' line — that line
    was already there when the live hallucination happened."""
    _fake, _sb, calls = llm_env
    _no_audio(monkeypatch)
    nb_id = _seed_notebook(A)
    r = client.post(f"/notebooks/{nb_id}/audio-overview",
                    headers=A)
    assert r.status_code == 200, r.text
    system = calls[0][0][0]["content"]
    assert "version" in system.lower(), system
    assert "verbatim" in system.lower(), system


# --- 3. End to end: every overview endpoint -----------------------------


def test_notebook_endpoint_drops_hallucinated_versions(
        llm_env, monkeypatch):
    """The Studio-tab endpoint returns the cleaned script:
    no invented version anywhere, the sourced 'Beacon 2'
    intact, ordinary numbers intact."""
    _fake, _sb, _calls = llm_env
    _no_audio(monkeypatch)
    _hallucinating_llm(monkeypatch)
    nb_id = _seed_notebook(A)
    r = client.post(f"/notebooks/{nb_id}/audio-overview",
                    headers=A)
    assert r.status_code == 200, r.text
    assert r.json()["script"] == CLEANED_SCRIPT


def test_topic_endpoint_drops_hallucinated_versions(
        llm_env, monkeypatch):
    """The chat 'اسمع الملخص' endpoint goes through the same
    _script() choke point, so it gets the same guard."""
    _fake, _sb, _calls = llm_env
    _no_audio(monkeypatch)
    _hallucinating_llm(monkeypatch)
    nb_id = _seed_notebook(A)
    r = client.post("/notebooks/audio-overview", headers=A,
                    json={"topic": "Atlas Beacon Meridian",
                          "notebook_id": nb_id})
    assert r.status_code == 200, r.text
    assert r.json()["script"] == CLEANED_SCRIPT


def test_stream_endpoint_drops_hallucinated_versions(
        llm_env, monkeypatch):
    """The §105 streamed endpoint: the script rides in the
    `done` event, and it must be the cleaned script too."""
    _fake, _sb, _calls = llm_env
    _hallucinating_llm(monkeypatch)
    monkeypatch.setattr(
        ao, "_synthesize_gtts",
        lambda script, lang: (b"fake-mp3", "audio/mpeg"))
    nb_id = _seed_notebook(A)
    r = client.post("/notebooks/audio-overview/stream",
                    headers=A,
                    json={"topic": "Atlas Beacon Meridian",
                          "notebook_id": nb_id})
    assert r.status_code == 200, r.text
    done = None
    for line in r.text.splitlines():
        if line.startswith("data:"):
            payload = json.loads(line[len("data:"):].strip())
            if payload.get("script") is not None:
                done = payload
    assert done is not None, r.text
    assert done["script"] == CLEANED_SCRIPT
