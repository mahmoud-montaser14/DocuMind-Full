"""Coding mode (2026-12-08, option 1 — in-app chat mode): the
seventh slider mode, code files as library sources, chunked +
relevance-selected code context, and Groq-vs-Gemini routing
for long code prompts.

No LLM key needed: the model and the search are stubbed, and
the code-context lookup runs against a fake store.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem3_agent import free_router as free_router_module
from problem3_agent.agent import (
    _CODE_CONTEXT_MAX_CHARS,
    _CODING_GEMINI_PROMPT_TOKENS,
    _code_context_for,
    _coding_prefers_gemini,
    _coding_prompt_tokens,
    clear_sessions,
    handle_message,
)
from problem3_agent.app import router as agent_router
from problem3_agent.modes import get_mode, list_modes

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
                        lambda q, **kwargs: {"provider": None, "results": [],
                                   "failed": []})


def _fake_llm(monkeypatch, seen):
    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, **kwargs):
        seen["system"] = "\n".join(
            m["content"] for m in messages if m["role"] == "system")
        seen["exclude"] = exclude
        seen["n_messages"] = len(messages)
        return "```python\ndef f():\n    return 1\n```\nMode answer."
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)


# --- Registry ---------------------------------------------------------

def test_coding_mode_listed_last_with_placeholder_and_suggestions():
    modes = list_modes()
    assert len(modes) == 7
    coding = modes[-1]
    assert coding["id"] == "coding"
    assert coding["label_ar"] == "البرمجة"
    assert coding["label_en"] == "Coding"
    assert coding["placeholder_ar"] == "اسأل عن الكود…"
    assert coding["placeholder_en"] == "Ask about code…"
    suggestions = coding["suggestions"]
    assert len(suggestions) == 3
    text = " ".join(s.get("ar", "") + " " + s.get("en", "")
                    for s in suggestions)
    assert "دالة" in text and "function" in text
    assert "خطأ" in text and "error" in text
    assert "راجع" in text and "Review" in text
    assert get_mode("coding")["id"] == "coding"
    assert coding["pills"].get("deepthink") is True
    assert coding["pills"].get("documents") is True
    assert coding["pills"].get("search") is True


# --- System prompt ----------------------------------------------------

_CODING_TASKS = [
    "Explain this Python function:\n```python\ndef add(a, b):\n    return a + b\n```",
    "Help me fix this JavaScript error:\n```\nTypeError: Cannot read properties of undefined\n```\n```js\nconsole.log(user.name)\n```",
    "Review this Go code:\n```go\nfunc main() { fmt.Println(\"hi\") }\n```",
    "Write a Rust function that reverses a string",
    "Convert this Java method to Python:\n```java\nint square(int x) { return x * x; }\n```",
    "Suggest a refactor for this C++ loop:\n```cpp\nfor (int i = 0; i < n; i++) { s += a[i]; }\n```",
]


@pytest.mark.parametrize("task", _CODING_TASKS)
def test_coding_turn_uses_coding_system_prompt(monkeypatch, task):
    """Every unlisted coding task — explain / debug / review /
    generate / convert / refactor, across languages — runs the
    free chain with the coding instruction in the system prompt,
    and the reply comes back badged with the mode."""
    _no_search(monkeypatch)
    seen = {}
    _fake_llm(monkeypatch, seen)
    body = _chat("m-coding", task, mode="coding")
    assert body["chat_mode"] == "coding", body
    assert "Coding mode" in seen["system"], seen
    assert "fenced code block" in seen["system"], seen
    assert "never claim to have run" in seen["system"].lower() \
        or "Never claim to have run" in seen["system"], seen
    assert body["reply"].startswith("```python"), body


# --- Code context -----------------------------------------------------

class _FakeStore:
    def __init__(self, docs):
        self._docs = docs

    def documents(self):
        return [{"doc_id": d, "chunks": 1} for d in self._docs]


def _patch_code_lookup(monkeypatch, docs, hits):
    """Wire _code_context_for to a fake library: `docs` are the
    indexed filenames, `hits` are the chunks retrieve() returns
    (already filtered to the code doc_ids by the fake)."""
    store = _FakeStore(docs)
    monkeypatch.setattr("problem1_rag.app._sync_supabase",
                        lambda user: True)
    monkeypatch.setattr("problem1_rag.app._context_for",
                        lambda user: (store, [], True))
    monkeypatch.setattr("problem1_rag.auth.Principal",
                        lambda user_id, token=None: object())
    monkeypatch.setattr(
        "problem1_rag.retrieval.retrieve",
        lambda s, q, top_k=5, doc_ids=None: [
            h for h in hits
            if doc_ids is None or h["doc_id"] in doc_ids])


class _Trace:
    def __init__(self):
        self.steps = []

    def add(self, kind, detail):
        self.steps.append((kind, detail))


def _state():
    return {"library_user_id": "user-1", "library_token": "tok"}


def test_code_context_selects_code_files_only(monkeypatch):
    _patch_code_lookup(monkeypatch,
                       docs=["utils.py", "main.go", "notes.pdf",
                             "readme.txt"],
                       hits=[
                           {"doc_id": "utils.py",
                            "chunk_id": "c1", "text": "def add(a, b):",
                            "combined_score": 0.9},
                           {"doc_id": "main.go",
                            "chunk_id": "c2", "text": "func main() {}",
                            "combined_score": 0.8},
                           {"doc_id": "notes.pdf",
                            "chunk_id": "c3",
                            "text": "meeting notes",
                            "combined_score": 0.95},
                       ])
    trace = _Trace()
    got = _code_context_for(_state(), "how does add work?", trace)
    assert got is not None
    text, files = got
    assert files == ["utils.py", "main.go"], files
    assert "utils.py" in text and "def add(a, b):" in text
    assert "main.go" in text and "func main() {}" in text
    assert "notes.pdf" not in text
    assert "meeting notes" not in text
    assert "```python" in text and "```go" in text


def test_code_context_relevance_gate_drops_weak_chunks(monkeypatch):
    _patch_code_lookup(monkeypatch, docs=["a.py"],
                       hits=[{"doc_id": "a.py", "chunk_id": "c1",
                              "text": "def x(): pass",
                              "combined_score": 0.05}])
    trace = _Trace()
    assert _code_context_for(_state(), "unrelated?", trace) is None
    assert any(k == "code_context_none" for k, _ in trace.steps)


def test_code_context_caps_total_chars(monkeypatch):
    big = "x = 1\n" * 5000
    _patch_code_lookup(monkeypatch, docs=["big.py"],
                       hits=[{"doc_id": "big.py", "chunk_id": "c1",
                              "text": big, "combined_score": 0.9},
                             {"doc_id": "big.py", "chunk_id": "c2",
                              "text": "def tail(): pass",
                              "combined_score": 0.8}])
    trace = _Trace()
    got = _code_context_for(_state(), "what is in big.py?", trace)
    assert got is not None
    text, files = got
    assert len(text) <= _CODE_CONTEXT_MAX_CHARS, len(text)
    assert files == ["big.py"]


def test_code_context_none_without_code_files(monkeypatch):
    _patch_code_lookup(monkeypatch, docs=["notes.pdf"], hits=[])
    trace = _Trace()
    assert _code_context_for(_state(), "anything?", trace) is None


def test_code_context_none_when_anonymous(monkeypatch):
    trace = _Trace()
    assert _code_context_for({}, "explain this", trace) is None


def test_code_context_fails_open_on_retrieval_error(monkeypatch):
    monkeypatch.setattr("problem1_rag.app._sync_supabase",
                        lambda user: True)
    monkeypatch.setattr("problem1_rag.app._context_for",
                        lambda user: (_FakeStore(["a.py"]), [], True))
    monkeypatch.setattr("problem1_rag.auth.Principal",
                        lambda user_id, token=None: object())

    def _boom(*args, **kwargs):
        raise RuntimeError("store down")
    monkeypatch.setattr("problem1_rag.retrieval.retrieve", _boom)
    trace = _Trace()
    assert _code_context_for(_state(), "explain this", trace) is None
    assert any(k == "code_context_failed" for k, _ in trace.steps)


# --- Long-context routing ---------------------------------------------

def test_coding_prompt_token_estimate_counts_history():
    system = "s" * 4000
    clean = "q" * 4000
    history = [{"role": "user", "content": "h" * 4000}]
    assert _coding_prompt_tokens(system, clean, history) == 3000
    assert _coding_prompt_tokens(system, clean, None) == 2000


def test_coding_prefers_gemini_only_past_threshold():
    assert _coding_prefers_gemini(100) is False
    assert _coding_prefers_gemini(_CODING_GEMINI_PROMPT_TOKENS) is False
    assert _coding_prefers_gemini(
        _CODING_GEMINI_PROMPT_TOKENS + 1) is True


def test_short_coding_turn_stays_on_groq_chain(monkeypatch):
    """A normal coding question generates on the default chain
    — no Groq exclusion, so Qwen (then gpt-oss-120b) answers."""
    from problem1_rag.quota_state import reset_for_tests
    # A Groq-failure streak left by an earlier test in the
    # batch would exclude Groq via §98 stickiness — reset it,
    # so this test measures the Gemini routing only.
    reset_for_tests()
    _no_search(monkeypatch)
    seen = {}
    _fake_llm(monkeypatch, seen)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.resolve_llm_chain",
        lambda: [{"name": "primary",
                  "base_url": "https://api.groq.com/openai/v1",
                  "model": "qwen/qwen3.8-27b"},
                 {"name": "groq-120b",
                  "base_url": "https://api.groq.com/openai/v1",
                  "model": "openai/gpt-oss-120b"},
                 {"name": "gemini",
                  "base_url": "https://generativelanguage.googleapis.com",
                  "model": "gemini-3.5-flash-lite"}])
    body = _chat("m-coding-short",
                 "Explain this function:\n```python\ndef f(): pass\n```",
                 mode="coding")
    assert body["chat_mode"] == "coding", body
    assert seen["exclude"] in (None, set()), seen


def test_long_coding_turn_excludes_groq_for_gemini(monkeypatch):
    """A coding turn whose prompt is past the Groq token budget
    (a big pasted file) excludes both Groq providers, so the
    chain starts at Gemini — the 8K TPM cap is not escaped by
    failing over from Qwen to gpt-oss-120b, since both are Groq."""
    from problem1_rag.quota_state import reset_for_tests
    # Same streak reset as the short-turn test: the exclusion
    # asserted here must come from the Gemini routing, not
    # from §98 stickiness left by an earlier test.
    reset_for_tests()
    _no_search(monkeypatch)
    seen = {}
    _fake_llm(monkeypatch, seen)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.resolve_llm_chain",
        lambda: [{"name": "primary",
                  "base_url": "https://api.groq.com/openai/v1",
                  "model": "qwen/qwen3.8-27b"},
                 {"name": "groq-120b",
                  "base_url": "https://api.groq.com/openai/v1",
                  "model": "openai/gpt-oss-120b"},
                 {"name": "gemini",
                  "base_url": "https://generativelanguage.googleapis.com",
                  "model": "gemini-3.5-flash-lite"}])
    long_code = "```python\n" + ("x = compute_value(i)\n" * 1200) + "```"
    body = _chat("m-coding-long",
                 "Explain what this file does:\n" + long_code,
                 mode="coding")
    assert body["chat_mode"] == "coding", body
    assert seen["exclude"] == {"primary", "groq-120b"}, seen


def test_coding_turn_with_library_code_context(monkeypatch):
    """A signed-in coding turn retrieves the relevant library
    code and the model sees it in the system prompt."""
    _no_search(monkeypatch)
    seen = {}
    _fake_llm(monkeypatch, seen)
    _patch_code_lookup(monkeypatch, docs=["calc.py"],
                       hits=[{"doc_id": "calc.py", "chunk_id": "c1",
                              "text": "def add(a, b):\n    return a + b",
                              "combined_score": 0.9}])
    state = {"library_user_id": "user-1", "library_token": "tok"}
    out = handle_message("s-coding-ctx", "How does add work?",
                         mode="coding",
                         library_user_id=state["library_user_id"],
                         library_token=state["library_token"])
    assert out["chat_mode"] == "coding", out
    assert "calc.py" in seen["system"], seen
    assert "def add(a, b):" in seen["system"], seen
