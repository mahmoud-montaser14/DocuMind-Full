"""§88 — Audio Overview coverage pre-check.

Decision: the overview stays DOCUMENT-GROUNDED — its script
uses ONLY the documents, so a topic nothing covers still
cannot generate (the generation endpoint's 400 stays). What
changes is WHEN the user learns it: the client calls
GET /notebooks/audio-overview/coverage before generating and
shows "no documents cover this topic" up front, instead of
starting a generation that fails. The pre-check is one
retrieval with no LLM call, and it uses the same relevance
gate as the generation endpoint, so the two never disagree.

Also pinned here: the script generation's LLM call is
bounded (15 s, 1 attempt per provider) — the unbounded
chain is what let an overview run ~4.5 min before a 504.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.tests.test_audio_overview import (  # noqa: E402
    A, B, _overview_topic, _seed_notebook, _upload, ao_env, app,
    client, llm_env,
)


def _coverage(headers, topic, notebook_id=None):
    params = {"topic": topic}
    if notebook_id is not None:
        params["notebook_id"] = notebook_id
    return client.get("/notebooks/audio-overview/coverage",
                      params=params, headers=headers)


def test_coverage_covered_library(ao_env):
    _upload(A, "leave.txt")
    r = _coverage(A, "annual leave")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["covered"] is True, body
    assert body["topic"] == "annual leave"
    assert body["notebook_id"] is None
    assert body["doc_ids"], body


def test_coverage_uncovered_library(ao_env):
    """The live photosynthesis case: a topic nothing covers
    reads as uncovered here — and the client shows that up
    front instead of starting a generation that 400s."""
    _upload(A, "leave.txt")
    r = _coverage(A, "quantum entanglement")
    assert r.status_code == 200, r.text
    assert r.json()["covered"] is False
    assert r.json()["doc_ids"] == []


def test_coverage_empty_topic_400(ao_env):
    r = _coverage(A, "   ")
    assert r.status_code == 400, r.text
    assert r.json()["detail"] == "topic must not be empty."


def test_coverage_unknown_notebook_404(ao_env):
    r = _coverage(A, "annual leave", notebook_id="nb-9999")
    assert r.status_code == 404, r.text


def test_coverage_notebook_scoped(ao_env):
    """Notebook scope: covered by that notebook's documents, not
    the wider library. §97 (item 4): generation for a notebook
    reads the WHOLE notebook, so the topic retrieval gate must
    not gate the pre-check — a notebook with documents is
    covered for ANY topic (even one nothing in it covers: the
    generation still succeeds, from the notebook's documents),
    and an empty notebook is uncovered even when the wider
    library covers the topic."""
    nb_id = _seed_notebook(A)
    r = _coverage(A, "annual leave", notebook_id=nb_id)
    assert r.status_code == 200, r.text
    assert r.json()["covered"] is True
    r = _coverage(A, "quantum entanglement", notebook_id=nb_id)
    assert r.status_code == 200, r.text
    assert r.json()["covered"] is True, r.json()
    # An empty notebook is uncovered, even though the library
    # (leave.txt, uploaded by _seed_notebook) covers the topic.
    from problem1_rag.tests.test_audio_overview import _mk_notebook
    empty_id = _mk_notebook(A, "Empty")["id"]
    r = _coverage(A, "annual leave", notebook_id=empty_id)
    assert r.status_code == 200, r.text
    assert r.json()["covered"] is False, r.json()


def test_coverage_cross_user_notebook_404(ao_env):
    nb_id = _seed_notebook(A)
    r = _coverage(B, "annual leave", notebook_id=nb_id)
    assert r.status_code == 404, r.text


def test_script_generation_call_is_bounded(llm_env, monkeypatch):
    """The overview's script call is one short attempt per
    provider (15 s), not the unbounded chain that 504'd live
    after ~4.5 min."""
    from problem1_rag.tests.test_audio_overview import _no_audio
    _fake, _sb, calls = llm_env
    _no_audio(monkeypatch)
    nb_id = _seed_notebook(A)
    r = _overview_topic(A, "annual leave", notebook_id=nb_id)
    assert r.status_code == 200, r.text
    assert calls, "the script generation must call the LLM"
    kwargs = calls[0][1]
    assert kwargs.get("timeout_s") == 15.0, kwargs
    assert kwargs.get("max_attempts") == 1, kwargs
