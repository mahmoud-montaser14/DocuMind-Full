"""§98 coordinator reconciliation tests (audit findings F-11, N-30).

Two gaps the four §98 workers left open, closed here by the
coordinator — one regression test per fix. All offline
(HF_HUB_OFFLINE=1), no network, no real project.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag import audio_overview as ao
from problem1_rag.chunking import chunk_text
from problem1_rag.embeddings import VectorStore
from problem1_rag.tests.test_supabase_store import (
    FakeSupabase,
    _store_with_fake,
)


def _seed_library(sb):
    """One normal doc + two p5/ docs (by doc_id, by saved_name)."""
    for doc_id, saved_name, text in [
        ("notes.txt", "00000001_notes.txt",
         "Annual leave is twenty days."),
        ("p5/extract.pdf", "00000002_extract.pdf",
         "P5 extraction content here."),
        ("extract2.pdf", "p5/00000003_extract2.pdf",
         "Second p5 content here."),
    ]:
        chunks = chunk_text(text, doc_id=doc_id)
        sb.ingest(doc_id, saved_name, doc_id, "text/plain",
                  len(text.encode()),
                  [{"i": i, "t": c.text} for i, c in enumerate(chunks)])


def test_load_all_skips_p5_namespace():
    """§98 (F-11): load_all never indexes a p5/ doc into the
    Problem 1 library — neither by doc_id prefix nor by
    saved_name prefix. The normal doc is indexed."""
    sb = _store_with_fake(FakeSupabase())
    _seed_library(sb)
    store = VectorStore()
    loaded_files: set[str] = set()
    result = sb.load_all(store, loaded_files)
    assert result["files_loaded"] == 1, result
    assert loaded_files == {"00000001_notes.txt"}, loaded_files
    assert result["chunks_indexed"] == 1, result


def test_sync_skips_p5_namespace():
    """§98 (F-11): the watermark sync skips p5/ rows too, so a
    later p5 upload can never leak into the in-memory index."""
    sb = _store_with_fake(FakeSupabase())
    _seed_library(sb)
    store = VectorStore()
    loaded_files: set[str] = set()
    result = sb.sync(store, loaded_files)
    assert result["checked"] is True, result
    assert result["changed"] == 1, result
    assert loaded_files == {"00000001_notes.txt"}, loaded_files


def test_audio_script_uses_bounded_call(monkeypatch):
    """§98 (N-30): the audio-overview script goes through the
    one bounded call — same shape as before (15 s, one
    attempt, no throttle), now via bounded_llm_call."""
    seen: dict = {}

    def fake_chat(messages, **kwargs):
        seen.update(kwargs)
        seen["messages"] = messages
        return "  Hello world.  "

    monkeypatch.setattr(ao.llm, "chat", fake_chat)
    assert ao._script("Some context text.", "en") == "Hello world."
    assert seen["timeout_s"] == 15.0
    assert seen["max_attempts"] == 1
    assert seen["min_interval"] == 0.0
    assert seen["temperature"] == 0.3
    assert seen["max_tokens"] == 800  # §105.5: script cap 1200 → 800
    assert seen["messages"][0]["role"] == "system"
    assert "Some context text." in seen["messages"][1]["content"]


def test_audio_script_failure_propagates(monkeypatch):
    """§98 (N-30): a total LLM failure still propagates (the
    caller answers honestly) — bounded_llm_call changes the
    bounding, not the failure contract."""
    def failing_chat(messages, **kwargs):
        raise RuntimeError("provider down")

    monkeypatch.setattr(ao.llm, "chat", failing_chat)
    with pytest.raises(RuntimeError, match="provider down"):
        ao._script("Some context text.", "en")
