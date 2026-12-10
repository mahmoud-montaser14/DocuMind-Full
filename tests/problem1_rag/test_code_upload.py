"""Coding mode — code files as library sources: the upload
allowlist accepts source-code extensions, the loader decodes
them as UTF-8 text, a long code file chunks like any other
document, and non-text files are still rejected.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag.app import UPLOADS_DIR, router as qa_router, store
from problem1_rag.chunking import chunk_text
from problem1_rag.pdf_loader import (
    CODE_EXTENSIONS, DocumentLoadError, extract_text)

app = FastAPI()
app.include_router(qa_router)
client = TestClient(app)


@pytest.fixture(autouse=True)
def _clean_uploads():
    before = set(UPLOADS_DIR.iterdir()) if UPLOADS_DIR.exists() else set()
    yield
    if UPLOADS_DIR.exists():
        for p in UPLOADS_DIR.iterdir():
            if p not in before and p.is_file():
                p.unlink()


def test_code_extensions_cover_the_brief():
    for ext in (".py", ".js", ".ts", ".java", ".cpp", ".go", ".rs",
                ".c", ".h"):
        assert ext in CODE_EXTENSIONS, ext


def test_extract_text_decodes_code_files():
    text = extract_text("utils.py",
                        b"def add(a, b):\n    return a + b\n")
    assert "def add(a, b):" in text
    assert extract_text("main.go", b"package main\n") == "package main\n"
    assert extract_text("app.ts",
                        "const x: number = 1;\n".encode()) == \
        "const x: number = 1;\n"


def test_extract_text_rejects_binary_renamed_to_py():
    with pytest.raises(DocumentLoadError):
        extract_text("evil.py", b"\x00\x01\x02\xff\xfe" * 10)


def test_extract_text_still_rejects_unsupported():
    with pytest.raises(DocumentLoadError):
        extract_text("evil.exe", b"MZ" + b"\x00" * 10)


def test_upload_accepts_code_files_and_indexes_them():
    before_chunks = len(store)
    files = [
        ("files", ("utils.py",
                   b"def add(a, b):\n    return a + b\n", "text/x-python")),
        ("files", ("main.go",
                   b"package main\nfunc main() {}\n", "text/plain")),
        ("files", ("app.js",
                   b"function greet() { return 'hi'; }\n",
                   "text/javascript")),
    ]
    r = client.post("/qa/upload", files=files)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["chunks_indexed"] > 0
    assert len(store) == before_chunks + body["chunks_indexed"]
    names = {d["filename"] for d in body["documents"]}
    assert names == {"utils.py", "main.go", "app.js"}, names


def test_upload_code_file_answers_from_it():
    code = ("def factorial(n):\n"
            "    if n <= 1:\n"
            "        return 1\n"
            "    return n * factorial(n - 1)\n")
    r = client.post("/qa/upload",
                    files=[("files", ("fact.py", code.encode(),
                                      "text/x-python"))])
    assert r.status_code == 200, r.text
    r = client.post("/qa/ask", json={"question":
                                     "What does factorial do?"})
    assert r.status_code == 200, r.text
    assert "factorial" in r.json()["answer"].lower()


def test_long_code_file_chunks_like_any_document():
    code = "".join(f"def func_{i}():\n    return {i}\n" for i in range(200))
    chunks = chunk_text(code, doc_id="big.py")
    assert len(chunks) > 1
    assert all(c.text for c in chunks)
    assert "".join(c.text for c in chunks).replace(" ", "") \
        .startswith("deffunc_0():return0")


def test_upload_rejects_exe_and_saves_nothing():
    before = set(UPLOADS_DIR.iterdir()) if UPLOADS_DIR.exists() else set()
    r = client.post("/qa/upload",
                    files=[("files", ("evil.exe", b"MZ" + b"\x00" * 10,
                                      "application/octet-stream"))])
    assert r.status_code == 400, r.text
    assert "source-code files" in r.json()["detail"]
    after = set(UPLOADS_DIR.iterdir()) if UPLOADS_DIR.exists() else set()
    assert after == before
