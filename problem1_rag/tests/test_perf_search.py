"""Perf round — deep-research fan-out + batched semantic gate
(plan §3.8a).

Contract under test:
- _run_searches fans the 5 sub-question searches out
  concurrently (ThreadPoolExecutor, max 5 workers): five ~0.4 s
  searches cost ~0.4 s of wall time, not ~2 s. Results are
  gathered BY INDEX, so the returned order is still question
  order; URLs are still deduplicated in question order; one
  dead search is skipped, never fatal; a spent deadline calls
  nothing.
- The semantic gate's encodes are batched into ONE model.encode
  call with a list (_semantic_similarities) instead of one call
  per (topic, chunk) pair — and _library_context_best_effort
  resolves all its gate candidates from that one call. The gate
  is inert on Vercel (§99 Option 1: no sentence-transformers
  there), so this helps local/dev most — but the batching is
  proven here all the same. Fail-open is preserved: model
  unavailable or an encode failure means "no semantic rescue",
  never a crash.
"""

import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from problem1_rag import deep_research as dr
from problem1_rag.auth import Principal


# ------------------------------------------------------------------
# _run_searches fan-out
# ------------------------------------------------------------------

def _search_fake(sleep_s=0.0, fail_question=None, results=None):
    """fallback_search stub: records calls, sleeps to simulate a
    real provider, optionally raises for one question, returns
    one result per question (unique link per question) unless
    `results` (a dict question -> results) is given."""
    calls: list[str] = []

    def _fake(question, budget_s=None):
        calls.append(question)
        time.sleep(sleep_s)
        if fail_question is not None and question == fail_question:
            raise RuntimeError("provider down")
        if results is not None:
            res = results.get(question, [])
        else:
            res = [{"title": f"Result for {question}",
                    "link": "https://example.com/"
                    + question.replace(" ", "-")}]
        return {"provider": "serper", "results": res, "failed": []}

    return _fake, calls


def test_run_searches_fans_out_concurrently(monkeypatch):
    fake, calls = _search_fake(sleep_s=0.4)
    monkeypatch.setattr("problem1_rag.deep_research.fallback_search",
                        fake)
    questions = ["q one", "q two", "q three"]
    started = time.monotonic()
    out = dr._run_searches(questions)
    elapsed = time.monotonic() - started
    # Sequential would take >= 1.2 s; the fan-out takes one
    # leg's time.
    assert elapsed < 0.7
    assert sorted(calls) == sorted(questions)
    # Results are gathered by index: question order, not
    # completion order.
    assert [q for q, _ in out] == questions
    assert all(len(res) == 1 for _q, res in out)


def test_run_searches_failure_skips_one_question(monkeypatch):
    fake, calls = _search_fake(fail_question="q two")
    monkeypatch.setattr("problem1_rag.deep_research.fallback_search",
                        fake)
    out = dr._run_searches(["q one", "q two", "q three"])
    assert sorted(calls) == ["q one", "q three", "q two"]
    by_q = dict(out)
    assert by_q["q one"] != []
    assert by_q["q two"] == []
    assert by_q["q three"] != []


def test_run_searches_deadline_spent_calls_nothing(monkeypatch):
    fake, calls = _search_fake()
    monkeypatch.setattr("problem1_rag.deep_research.fallback_search",
                        fake)
    out = dr._run_searches(["q one", "q two"],
                           deadline=time.monotonic() - 1.0)
    assert calls == []
    assert out == [("q one", []), ("q two", [])]


def test_run_searches_dedups_by_url_in_question_order(monkeypatch):
    shared = {"title": "Shared result",
              "link": "https://example.com/shared"}
    fake, _ = _search_fake(results={
        "q one": [shared,
                  {"title": "Only one",
                   "link": "https://example.com/only-one"}],
        "q two": [dict(shared),
                  {"title": "Only two",
                   "link": "https://example.com/only-two"}],
    })
    monkeypatch.setattr("problem1_rag.deep_research.fallback_search",
                        fake)
    out = dr._run_searches(["q one", "q two"])
    by_q = dict(out)
    assert [r["link"] for r in by_q["q one"]] == [
        "https://example.com/shared", "https://example.com/only-one"]
    # The shared URL is kept at its first (question-order) seat
    # and dropped from the second question.
    assert [r["link"] for r in by_q["q two"]] == [
        "https://example.com/only-two"]


# ------------------------------------------------------------------
# Batched semantic gate
# ------------------------------------------------------------------

class _FakeModel:
    """Sentence-transformer stand-in: encode records its calls
    and returns pre-set unit vectors."""

    def __init__(self, vectors):
        self.calls: list[list[str]] = []
        self.vectors = vectors

    def encode(self, texts, convert_to_numpy=True,
               normalize_embeddings=True):
        self.calls.append(list(texts))
        return np.array(self.vectors, dtype=float)


def test_semantic_similarities_one_encode_call(monkeypatch):
    """Three chunks: exactly ONE model.encode call, with the
    topic + all three texts — and the cosines are right."""
    unit = math.sqrt(0.5)
    model = _FakeModel([
        [1.0, 0.0],   # topic
        [1.0, 0.0],   # chunk 1: parallel -> 1.0
        [0.0, 1.0],   # chunk 2: orthogonal -> 0.0
        [unit, unit],  # chunk 3: 45 degrees -> ~0.707
    ])
    monkeypatch.setattr("problem1_rag.deep_research._semantic_model",
                        lambda: model)
    sims = dr._semantic_similarities(
        "quantum entanglement", ["c one", "c two", "c three"])
    assert len(model.calls) == 1
    assert model.calls[0] == ["quantum entanglement",
                              "c one", "c two", "c three"]
    assert sims[0] == pytest.approx(1.0)
    assert sims[1] == pytest.approx(0.0)
    assert sims[2] == pytest.approx(0.7071, abs=1e-3)


def test_semantic_similarities_model_unavailable(monkeypatch):
    monkeypatch.setattr("problem1_rag.deep_research._semantic_model",
                        lambda: None)
    sims = dr._semantic_similarities("quantum entanglement",
                                     ["c one", "c two"])
    assert sims == [None, None]


def test_semantic_similarities_encode_failure_is_fail_open(monkeypatch):
    class _BrokenModel:
        def encode(self, *args, **kwargs):
            raise RuntimeError("model down")

    monkeypatch.setattr("problem1_rag.deep_research._semantic_model",
                        lambda: _BrokenModel())
    sims = dr._semantic_similarities("quantum entanglement",
                                     ["c one"])
    assert sims == [None]


def test_semantic_similarity_wrapper_still_works(monkeypatch):
    model = _FakeModel([[1.0, 0.0], [1.0, 0.0]])
    monkeypatch.setattr("problem1_rag.deep_research._semantic_model",
                        lambda: model)
    assert dr._semantic_similarity("quantum entanglement",
                                   "c one") == pytest.approx(1.0)
    assert len(model.calls) == 1


# ------------------------------------------------------------------
# _library_context_best_effort: one batched encode for all
# gate candidates
# ------------------------------------------------------------------

def test_library_context_batches_the_gate(monkeypatch):
    """Three chunks: one shares two topic tokens (token rule —
    in without the gate), one is a paraphrase with no shared
    token (rescued by the gate), one is unrelated with no shared
    token (gate score 0 — out). Exactly one encode call, for the
    two gate candidates only."""
    chunks = [
        {"doc_id": "doc1",
         "text": "Quantum entanglement links particles across "
                 "distance."},
        {"doc_id": "doc1",
         "text": "Particles share linked states instantly."},
        {"doc_id": "doc1",
         "text": "The chef prepared a spicy soup."},
    ]
    fake_sb = SimpleNamespace(
        live_documents=lambda user_id, token: [
            {"doc_id": "doc1", "original_name": "Physics notes"}],
        chunks_for=lambda doc_ids, user_id, token: chunks)
    monkeypatch.setattr("problem1_rag.deep_research._sb", fake_sb)
    model = _FakeModel([
        [1.0, 0.0],  # topic
        [1.0, 0.0],  # paraphrase chunk: parallel -> rescued
        [0.0, 1.0],  # unrelated chunk: orthogonal -> out
    ])
    monkeypatch.setattr("problem1_rag.deep_research._semantic_model",
                        lambda: model)
    user = Principal(user_id="u1", token="tok")
    text, docs, read_ok = dr._library_context_best_effort(
        user, "quantum entanglement")
    assert read_ok is True
    assert len(model.calls) == 1
    assert model.calls[0] == [
        "quantum entanglement",
        "Particles share linked states instantly.",
        "The chef prepared a spicy soup."]
    assert "Quantum entanglement links particles" in text
    assert "Particles share linked states instantly." in text
    assert "spicy soup" not in text
    assert docs == [{"doc_id": "doc1", "title": "Physics notes"}]


def test_library_context_gate_unavailable_keeps_token_rule(monkeypatch):
    """Model unavailable: the token-rule chunk is still cited;
    the paraphrase (no shared token) is not rescued — and no
    encode is attempted."""
    chunks = [
        {"doc_id": "doc1",
         "text": "Quantum entanglement links particles across "
                 "distance."},
        {"doc_id": "doc1",
         "text": "Particles share linked states instantly."},
    ]
    fake_sb = SimpleNamespace(
        live_documents=lambda user_id, token: [
            {"doc_id": "doc1", "original_name": "Physics notes"}],
        chunks_for=lambda doc_ids, user_id, token: chunks)
    monkeypatch.setattr("problem1_rag.deep_research._sb", fake_sb)
    monkeypatch.setattr("problem1_rag.deep_research._semantic_model",
                        lambda: None)
    user = Principal(user_id="u1", token="tok")
    text, docs, read_ok = dr._library_context_best_effort(
        user, "quantum entanglement")
    assert read_ok is True
    assert "Quantum entanglement links particles" in text
    assert "Particles share linked states instantly." not in text
    assert docs == [{"doc_id": "doc1", "title": "Physics notes"}]
