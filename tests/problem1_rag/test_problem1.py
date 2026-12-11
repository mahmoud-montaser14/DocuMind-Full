"""Problem 1 tests — run from inside problem1_rag/ or from the repo root:
pytest -q (no LLM key needed; fallback paths)."""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag.app import UPLOADS_DIR, router as qa_router, store
from problem1_rag.chunking import chunk_text
from problem1_rag.embeddings import tokenize
from problem1_rag.pdf_loader import DocumentLoadError, extract_text

app = FastAPI()
app.include_router(qa_router)
client = TestClient(app)
SAMPLES_1 = Path(__file__).resolve().parents[2] / "src" / "problem1_rag" / "sample_docs"


@pytest.fixture(autouse=True)
def _clean_uploads():
    """Uploads are saved to disk by the endpoint: remove every file a
    test saved, so tests never leave real files in uploads/."""
    before = set(UPLOADS_DIR.iterdir()) if UPLOADS_DIR.exists() else set()
    yield
    if UPLOADS_DIR.exists():
        for p in UPLOADS_DIR.iterdir():
            if p not in before and p.is_file():
                p.unlink()


def _saved_files():
    return list(UPLOADS_DIR.iterdir()) if UPLOADS_DIR.exists() else []


def test_chunking_keeps_sentences():
    chunks = chunk_text("Hello world. " * 200, doc_id="d")
    assert chunks and all(c.text for c in chunks)


def test_empty_file_rejected():
    try:
        extract_text("empty.txt", b"")
    except DocumentLoadError:
        return
    raise AssertionError("empty file should be rejected")


def test_qa_factual_and_abstention():
    files = [("files", (p.name, p.read_bytes(), "text/plain"))
             for p in sorted(SAMPLES_1.glob("*.txt"))]
    r = client.post("/qa/upload", files=files)
    assert r.status_code == 200, r.text
    assert r.json()["chunks_indexed"] > 0

    r = client.post("/qa/ask", json={"question": "How many days of annual leave do employees get?"})
    assert r.status_code == 200, r.text
    assert not r.json()["abstained"]
    assert "21" in r.json()["answer"] or r.json()["citations"]

    r = client.post("/qa/ask", json={"question": "What is the weather in Cairo tomorrow?"})
    assert r.status_code == 200, r.text
    assert r.json()["abstained"], "out-of-scope question must abstain, not hallucinate"


def test_qa_abstention_returns_retrieved_chunks():
    """The abstention carries the top retrieved chunks (with text)
    so the chat's free fallback can see the document and answer
    about it instead of hitting the same dead end. The RAG section
    itself still shows only the honest abstention."""
    files = [("files", (p.name, p.read_bytes(), "text/plain"))
             for p in sorted(SAMPLES_1.glob("*.txt"))]
    r = client.post("/qa/upload", files=files)
    assert r.status_code == 200, r.text

    r = client.post("/qa/ask", json={"question": "What is the weather in Cairo tomorrow?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["abstained"]
    assert body["retrieved"], body
    assert all("text" in c and c["text"] and "doc_id" in c
               for c in body["retrieved"]), body
    # The chunks are real document text (the leave policy), not
    # a restatement of the question.
    assert any("leave" in c["text"].lower() for c in body["retrieved"])


def test_qa_follow_up_rewrite():
    """Q4 regression test: a follow-up with no content tokens of its own
    ("And what about the second one?") must be rewritten from history
    before retrieval, not abstain with best score 0.0."""
    files = [("files", (p.name, p.read_bytes(), "text/plain"))
             for p in sorted(SAMPLES_1.glob("*.txt"))]
    r = client.post("/qa/upload", files=files)
    assert r.status_code == 200, r.text

    r = client.post("/qa/ask", json={"question": "What is the maximum annual leave that can be carried over, and what happens to the rest?"})
    assert r.status_code == 200, r.text
    assert not r.json()["abstained"]

    r = client.post("/qa/ask", json={"question": "And what about the second one?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert not body["abstained"], f"follow-up must not abstain: {body}"
    assert body.get("rewritten_question"), "rewritten question must be reported"
    assert body["best_score"] > 0.12
    # The "second one" is what happens to the rest: it is forfeited.
    assert "forfeit" in body["answer"].lower(), body["answer"]


def test_qa_follow_up_detection_does_not_rewrite_standalone():
    """Standalone unanswerable / out-of-scope questions must NOT be
    rewritten from history, even right after a real question."""
    files = [("files", (p.name, p.read_bytes(), "text/plain"))
             for p in sorted(SAMPLES_1.glob("*.txt"))]
    r = client.post("/qa/upload", files=files)
    assert r.status_code == 200, r.text

    r = client.post("/qa/ask", json={"question": "How many days of annual leave do employees get?"})
    assert r.status_code == 200, r.text

    r = client.post("/qa/ask", json={"question": "What is the weather in Cairo tomorrow?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["abstained"], "out-of-scope question must still abstain"
    assert body.get("rewritten_question") is None

    # Q8 has real topic tokens ("sick", "leave", "days") even though it
    # contains the word "there": it must not be rewritten from history.
    r = client.post("/qa/ask", json={"question": "How many days of sick leave are there?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert not body["abstained"]
    assert body.get("rewritten_question") is None
    assert "10" in body["answer"]


def test_follow_up_rewrite_prompt_covers_both_policies(monkeypatch):
    """Decision 35: an ambiguous follow-up must be answered with BOTH
    policies, not one. Pins the mechanism with a stubbed LLM (no key
    needed): the rewrite prompt sent to the model must carry the
    do-not-pick-one instruction, a both-policies rewrite must retrieve
    both policy chunks, and the answer must carry both figures."""
    captured_rewrite_prompts: list[str] = []

    def fake_chat(messages, **kwargs):
        system = messages[0]["content"]
        if "Rewrite the follow-up question" in system:
            captured_rewrite_prompts.append(system)
            return ("What happens to annual leave days that are not carried "
                    "over, in both the English leave policy and the Arabic "
                    "leave policy?")
        return ("English leave policy: up to 7 days may be carried over, "
                "the rest are forfeited [leave-policy.txt#c0]. Arabic leave "
                "policy: up to 5 days may be carried over, the rest are lost "
                "[arabic-leave-policy.txt#c0].")

    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: True)
    monkeypatch.setattr("problem1_rag.app.llm.chat", fake_chat)

    files = [("files", (p.name, p.read_bytes(), "text/plain"))
             for p in sorted(SAMPLES_1.glob("*.txt"))]
    r = client.post("/qa/upload", files=files)
    assert r.status_code == 200, r.text

    # Q3 first, so the history's previous answer covers both policies.
    r = client.post("/qa/ask", json={"question": "What is the maximum annual leave that can be carried over, and what happens to the rest?"})
    assert r.status_code == 200, r.text
    assert not r.json()["abstained"]

    r = client.post("/qa/ask", json={"question": "And what about the second one?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert not body["abstained"], f"follow-up must not abstain: {body}"
    assert captured_rewrite_prompts, "rewrite must go through the LLM when one is available"
    assert "never to the order of policies" in captured_rewrite_prompts[0]
    assert "Never name a single policy or document" in captured_rewrite_prompts[0]
    assert "must cover all of them" in captured_rewrite_prompts[0]
    assert body.get("rewritten_question", "").startswith(
        "What happens to annual leave days that are not carried over")
    assert "Arabic" in body["rewritten_question"]
    cited_docs = {c["doc_id"] for c in body["citations"]}
    assert "leave-policy.txt" in cited_docs
    assert "arabic-leave-policy.txt" in cited_docs
    assert "7" in body["answer"] and "5" in body["answer"], body["answer"]


def test_system_prompt_ambiguous_follow_up_rule():
    """Decision 35: the grounding prompt must tell the model to answer
    for each policy when a follow-up could refer to more than one."""
    from problem1_rag.prompts import SYSTEM_PROMPT
    assert "instead of choosing one" in SYSTEM_PROMPT
    assert "labelled with its source" in SYSTEM_PROMPT


def test_follow_up_rewrite_narrowing_to_one_policy_is_rejected(monkeypatch):
    """Decision 35, guard: the Dec 3 live failure, replayed. The LLM
    rewrite resolved "the second one" to the second policy listed
    ("... in arabic-leave-policy.txt?") — the deterministic guard
    must reject it and fall back to the previous question, which
    keeps the question general so generation can answer both."""
    captured_rewrite_prompts: list[str] = []

    def fake_chat(messages, **kwargs):
        system = messages[0]["content"]
        if "Rewrite the follow-up question" in system:
            captured_rewrite_prompts.append(system)
            return ("What happens to the rest of the annual leave that "
                    "cannot be carried over in arabic-leave-policy.txt?")
        return ("English leave policy: up to 7 days may be carried over, "
                "the rest are forfeited [leave-policy.txt#c0]. Arabic leave "
                "policy: up to 5 days may be carried over, the rest are lost "
                "[arabic-leave-policy.txt#c0].")

    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: True)
    monkeypatch.setattr("problem1_rag.app.llm.chat", fake_chat)

    files = [("files", (p.name, p.read_bytes(), "text/plain"))
             for p in sorted(SAMPLES_1.glob("*.txt"))]
    r = client.post("/qa/upload", files=files)
    assert r.status_code == 200, r.text

    q3 = "What is the maximum annual leave that can be carried over, and what happens to the rest?"
    r = client.post("/qa/ask", json={"question": q3})
    assert r.status_code == 200, r.text
    assert not r.json()["abstained"]

    r = client.post("/qa/ask", json={"question": "And what about the second one?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert not body["abstained"], f"follow-up must not abstain: {body}"
    assert captured_rewrite_prompts, "rewrite must go through the LLM when one is available"
    # The narrowing rewrite is rejected: the reported rewrite is the
    # deterministic fallback (previous question + follow-up), with no
    # document filename in it.
    assert body.get("rewritten_question", "").startswith(q3)
    assert ".txt" not in body["rewritten_question"]
    assert "7" in body["answer"] and "5" in body["answer"], body["answer"]


def test_upload_saves_file_with_random_prefix():
    """A valid upload is saved to uploads/ as <8-digit-random>_<name>,
    with the same bytes, and the response reports the saved name."""
    content = b"Annual leave is 21 days per year."
    r = client.post("/qa/upload",
                    files=[("files", ("leave-note.txt", content, "text/plain"))])
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["saved_files"], body
    saved_name = body["saved_files"][0]
    assert re.fullmatch(r"\d{8}_leave-note\.txt", saved_name), saved_name
    assert body["documents"][0]["saved_as"] == saved_name
    # The client renders the document list optimistically from the
    # upload response, so each entry must carry its chunk count.
    assert body["documents"][0]["chunks"] == 1, body["documents"][0]
    assert body["chunks_indexed"] == 1
    saved_path = UPLOADS_DIR / saved_name
    assert saved_path.is_file()
    assert saved_path.read_bytes() == content


def test_upload_same_filename_twice_gets_different_names():
    """Re-uploading the same original filename must never overwrite:
    the two saved files get different random numbers."""
    content = b"Annual leave is 21 days per year."
    names = []
    for _ in range(2):
        r = client.post("/qa/upload",
                        files=[("files", ("leave-note.txt", content, "text/plain"))])
        assert r.status_code == 200, r.text
        names.append(r.json()["saved_files"][0])
    assert names[0] != names[1], names
    assert (UPLOADS_DIR / names[0]).is_file()
    assert (UPLOADS_DIR / names[1]).is_file()


def test_upload_rejects_unsupported_type_and_saves_nothing():
    """A .exe (or .jpg) upload is rejected 400 and nothing is saved
    or indexed."""
    before_files = _saved_files()
    before_chunks = len(store)
    r = client.post("/qa/upload",
                    files=[("files", ("evil.exe", b"MZ" + b"\x00" * 10,
                                      "application/octet-stream"))])
    assert r.status_code == 400, r.text
    assert "only .pdf, .txt and source-code files" in r.json()["detail"]
    assert _saved_files() == before_files
    assert len(store) == before_chunks

    r = client.post("/qa/upload",
                    files=[("files", ("photo.jpg", b"\xff\xd8\xff" + b"\x00" * 10,
                                      "image/jpeg"))])
    assert r.status_code == 400, r.text
    assert _saved_files() == before_files


def test_upload_rejects_oversized_file(monkeypatch):
    """An oversized file is rejected 413 and nothing is saved. The
    size limit is overridden in the test — no real 10 MB file is made."""
    monkeypatch.setattr("problem1_rag.app.MAX_UPLOAD_BYTES", 10)
    before_files = _saved_files()
    r = client.post("/qa/upload",
                    files=[("files", ("big.txt", b"x" * 20, "text/plain"))])
    assert r.status_code == 413, r.text
    assert "10 MB" in r.json()["detail"]
    assert _saved_files() == before_files


def test_upload_rejected_file_in_multi_upload_saves_nothing():
    """Atomic per request: if one file in a multi-file upload is
    rejected, the whole request fails and no file is saved or indexed."""
    before_files = _saved_files()
    before_chunks = len(store)
    r = client.post("/qa/upload", files=[
        ("files", ("good.txt", b"Annual leave is 21 days per year.", "text/plain")),
        ("files", ("evil.exe", b"MZ" + b"\x00" * 10, "application/octet-stream")),
    ])
    assert r.status_code == 400, r.text
    assert _saved_files() == before_files
    assert len(store) == before_chunks
    assert not any(p.name.endswith("good.txt") for p in _saved_files())


def test_upload_collision_generates_new_number(monkeypatch):
    """If <random>_<name> already exists, a new random number is drawn
    instead of overwriting. The first draw is forced to collide with a
    pre-created file; the second draw must be used, and the old file
    must be left untouched."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    colliding = UPLOADS_DIR / "12345678_leave-note.txt"
    colliding.write_bytes(b"old file, must not be overwritten")
    draws = iter([2_345_678, 77_654_321])  # +10_000_000 -> 12345678, then 87654321
    monkeypatch.setattr("problem1_rag.app.secrets.randbelow",
                        lambda n: next(draws))
    try:
        r = client.post("/qa/upload",
                        files=[("files", ("leave-note.txt",
                                          b"Annual leave is 21 days per year.",
                                          "text/plain"))])
        assert r.status_code == 200, r.text
        saved_name = r.json()["saved_files"][0]
        assert saved_name == "87654321_leave-note.txt", saved_name
        assert colliding.read_bytes() == b"old file, must not be overwritten"
        assert (UPLOADS_DIR / saved_name).read_bytes() == \
            b"Annual leave is 21 days per year."
    finally:
        colliding.unlink(missing_ok=True)


def test_load_saved_uploads_indexes_files_and_is_idempotent(monkeypatch, tmp_path):
    """Startup auto-load: files placed in the shared uploads/ folder
    are indexed and answerable without calling /qa/upload, and
    calling it twice does not double-index."""
    from problem1_rag.app import load_saved_uploads
    monkeypatch.setattr("problem1_rag.app.UPLOADS_DIR", tmp_path)
    (tmp_path / "11111111_leave-note.txt").write_text(
        "Annual leave is 21 days per year. The maximum annual leave "
        "that can be carried over is 7 days; the rest is forfeited.")
    (tmp_path / "22222222_policy.txt").write_text(
        "Employees must request leave 5 working days in advance.")
    result = load_saved_uploads()
    assert result["files_loaded"] == 2, result
    assert result["files_skipped"] == []
    assert result["chunks_indexed"] > 0
    first_total = len(store)

    r = client.post("/qa/ask", json={
        "question": "How many days of annual leave do employees get?"})
    assert r.status_code == 200, r.text
    assert not r.json()["abstained"]
    assert "21" in r.json()["answer"]

    # Second call: same files, same index size — never double-indexed.
    result2 = load_saved_uploads()
    assert result2["files_loaded"] == 2, result2
    assert len(store) == first_total


def test_load_saved_uploads_skips_bad_files_without_crashing(monkeypatch, tmp_path):
    """A corrupted PDF, an empty file and an unsupported type in
    uploads/ are skipped with reasons — startup never crashes
    because of one bad file."""
    from problem1_rag.app import load_saved_uploads
    monkeypatch.setattr("problem1_rag.app.UPLOADS_DIR", tmp_path)
    (tmp_path / "11111111_good.txt").write_text(
        "Annual leave is 21 days per year.")
    (tmp_path / "22222222_bad.pdf").write_bytes(b"not a pdf at all")
    (tmp_path / "33333333_empty.txt").write_bytes(b"")
    (tmp_path / "44444444_photo.jpg").write_bytes(b"\xff\xd8\xff" + b"\x00" * 10)
    result = load_saved_uploads()
    assert result["files_loaded"] == 1, result
    skipped = {s["filename"] for s in result["files_skipped"]}
    assert skipped == {"22222222_bad.pdf", "33333333_empty.txt",
                       "44444444_photo.jpg"}, result
    assert result["chunks_indexed"] > 0

    r = client.post("/qa/ask", json={
        "question": "How many days of annual leave do employees get?"})
    assert r.status_code == 200, r.text
    assert not r.json()["abstained"]


def test_qa_documents_lists_indexed_documents():
    """GET /qa/documents shows what is currently indexed (doc_id +
    chunk count), including files auto-loaded on startup."""
    files = [("files", (p.name, p.read_bytes(), "text/plain"))
             for p in sorted(SAMPLES_1.glob("*.txt"))]
    r = client.post("/qa/upload", files=files)
    assert r.status_code == 200, r.text

    r = client.get("/qa/documents")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["total_documents"] >= 4
    assert body["total_chunks"] > 0
    by_doc = {d["doc_id"]: d["chunks"] for d in body["documents"]}
    assert "leave-policy.txt" in by_doc
    assert by_doc["leave-policy.txt"] > 0


def test_uploads_shared_across_problems(monkeypatch, tmp_path):
    """Both problems save into the SAME shared uploads/ folder at the
    repo root: the same original filename uploaded via Problem 1 and
    via Problem 5 gets two different random numbers, and both files
    exist in the shared folder."""
    monkeypatch.setattr("problem1_rag.app.UPLOADS_DIR", tmp_path)
    monkeypatch.setattr("problem5_extraction.app.UPLOADS_DIR", tmp_path)
    from fastapi import FastAPI as _FastAPI
    from problem5_extraction.app import router as _p5_router
    p5_app = _FastAPI()
    p5_app.include_router(_p5_router)
    p5_client = TestClient(p5_app)

    content = b"Annual leave is 21 days per year."
    r1 = client.post("/qa/upload",
                     files=[("files", ("shared-name.txt", content, "text/plain"))])
    assert r1.status_code == 200, r1.text
    name1 = r1.json()["saved_files"][0]
    r5 = p5_client.post("/extract/upload",
                        files={"file": ("shared-name.txt", content, "text/plain")})
    assert r5.status_code == 200, r5.text
    name5 = r5.json()["saved_as"]
    assert re.fullmatch(r"\d{8}_shared-name\.txt", name1), name1
    assert re.fullmatch(r"\d{8}_shared-name\.txt", name5), name5
    assert name1 != name5, (name1, name5)
    assert (tmp_path / name1).is_file()
    assert (tmp_path / name5).is_file()


# --- Arabic support (2026-11-30) ---------------------------------------
# Retrieval tokenises Arabic (U+0600–U+06FF letters/digits), removes
# Arabic stopwords and normalises alef/teh-marbuta/diacritics, so an
# Arabic question retrieves the Arabic document instead of scoring ~0.
ARABIC_SAMPLE = SAMPLES_1 / "arabic-leave-policy.txt"
ENGLISH_SAMPLES = [p for p in sorted(SAMPLES_1.glob("*.txt"))
                   if p.name != "arabic-leave-policy.txt"]


def test_arabic_tokenization():
    """Arabic words survive tokenisation, Arabic stopwords are
    removed, Arabic-Indic digits normalise to Western digits, and
    English tokenisation is byte-for-byte unchanged."""
    # Morphological normalisation (2026-12-02): ال stripped, ون/ين
    # stripped, أيام -> يوم, ة -> ه then dropped, so the query and
    # the document meet on the same stems.
    tokens = tokenize("كم عدد أيام الإجازة السنوية التي يحصل عليها الموظفون؟")
    assert "اجاز" in tokens and "سنوي" in tokens
    assert "يوم" in tokens
    assert "موظف" in tokens
    for stop in ("كم", "التي"):
        assert stop not in tokens, tokens
    # ؟ must not glue itself to the previous word.
    assert not any("؟" in t for t in tokens)
    # Arabic-Indic digits: ٢٥ -> 25, so a question written with
    # Eastern digits matches a document written with Western ones.
    # يوما stems to يوم (tanwin alif stripped).
    assert tokenize("٢٥ يوما") == ["25", "يوم"]
    # Alef / teh-marbuta normalisation: الإجازة and الاجازه match.
    assert tokenize("الإجازة") == tokenize("الاجازه")
    # English behaviour unchanged.
    assert tokenize("How many days of annual leave do employees get?") == \
        ["many", "days", "annual", "leave", "employees", "get"]


def test_arabic_morphology_forms_match():
    """Different Arabic word forms of the same word tokenise to the
    same stem — the morphology fix (2026-12-02). Each pair is one
    word in two forms that used to be different tokens."""
    pairs = [
        ("للإجازة", "الإجازة"),      # لل (ل + elided ال) vs ال
        ("والإجازة", "إجازة"),       # attached و + ال vs bare
        ("الإجازات", "الإجازة"),     # plural ات vs singular ة
        ("الموظفون", "الموظفين"),    # plural ون vs ين
        ("الموظفون", "موظف"),        # plural vs singular
        ("الأيام", "يوم"),           # broken plural vs singular
        ("يوما", "يوم"),             # tanwin alif vs singular
        ("يومان", "يوم"),            # dual ان vs singular
        ("بحد", "الحد"),             # attached prefix ب vs ال
        ("للموظفين", "الموظفون"),    # لل vs ال, ين vs ون
        ("ترحيلها", "ترحيل"),        # possessive ها vs bare
        ("الباقي", "للباقي"),        # ال vs لل, same stem
    ]
    for a, b in pairs:
        assert tokenize(a) == tokenize(b), (a, b, tokenize(a), tokenize(b))
    # Attached question word: وماذا is dropped like ماذا.
    assert tokenize("وماذا") == tokenize("ماذا") == []
    # Stopwords never leak as stems: التي must not become تي.
    assert tokenize("التي") == []
    assert "تي" not in tokenize("والتي ذهبت إلى العمل")


def test_arabic_morphology_retrieval():
    """The two morphology probes that abstained before the fix must
    now answer end-to-end (fallback): M1 (singular يوم / موظف) and
    M7 (الأيام / الترحيل with ال) scored 0.106 / 0.000 before the
    fix — below the 0.12 threshold — and now score 0.764 / 0.496."""
    r = client.post("/qa/upload", files=[
        ("files", (ARABIC_SAMPLE.name, ARABIC_SAMPLE.read_bytes(), "text/plain"))])
    assert r.status_code == 200, r.text

    r = client.post("/qa/ask", json={
        "question": "كم يوم إجازة سنوية يستحق الموظف؟"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert not body["abstained"], body
    assert "25" in body["answer"], body["answer"]
    assert body["best_score"] > 0.5, body

    r = client.post("/qa/ask", json={
        "question": "ما الذي يحدث للأيام المتبقية بعد الترحيل؟"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert not body["abstained"], body
    assert "تفقد" in body["answer"], body["answer"]
    assert body["best_score"] > 0.12, body


def test_english_scores_unchanged_by_morphology():
    """English retrieval scores are byte-identical after the Arabic
    morphology fix (stemming only touches tokens with Arabic
    letters). Scores are the pre-fix values from evaluation.md."""
    from problem1_rag.chunking import chunk_text as _chunk_text
    from problem1_rag.embeddings import VectorStore as _VS
    from problem1_rag.retrieval import retrieve as _retrieve
    store = _VS()
    for p in ENGLISH_SAMPLES:
        for chunk in _chunk_text(p.read_text(encoding="utf-8"), doc_id=p.name):
            store.add(chunk.id, chunk.doc_id, chunk.text)
    expected = {
        "How many days of annual leave do employees get?": ("leave-policy.txt", 0.572),
        "How long is the assessment duration?": ("assessment-info.txt", 0.339),
        "What is the maximum annual leave that can be carried over, and what happens to the rest?": ("leave-policy.txt", 0.457),
        "How much paid time off per year do staff receive?": ("leave-policy.txt", 0.321),
        "What voltage does the thermostat need?": ("product-manual.txt", 0.263),
        "What is the company's maternity leave policy?": ("leave-policy.txt", 0.372),
        "How many days of sick leave are there?": ("hr-update.txt", 0.590),
        "How many working days in advance must leave be requested?": ("leave-policy.txt", 0.578),
        "What is the weather in Cairo tomorrow?": ("product-manual.txt", 0.082),
    }
    for question, (doc, score) in expected.items():
        top = _retrieve(store, question, top_k=5)[0]
        assert top["doc_id"] == doc, (question, top)
        assert abs(top["combined_score"] - score) < 0.001, (question, top)


def test_arabic_qa_factual_and_abstention():
    """Arabic factual question -> correct extractive answer (25 days);
    Arabic out-of-scope question -> abstention, not hallucination."""
    r = client.post("/qa/upload", files=[
        ("files", (ARABIC_SAMPLE.name, ARABIC_SAMPLE.read_bytes(), "text/plain"))])
    assert r.status_code == 200, r.text
    assert r.json()["chunks_indexed"] > 0

    r = client.post("/qa/ask", json={
        "question": "كم عدد أيام الإجازة السنوية التي يحصل عليها الموظفون؟"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert not body["abstained"], body
    assert "25" in body["answer"], body["answer"]
    assert body["best_score"] > 0.12

    r = client.post("/qa/ask", json={"question": "ما حالة الطقس في القاهرة غدا؟"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["abstained"], "Arabic out-of-scope question must abstain"
    assert body["citations"] == []


def test_arabic_follow_up():
    """Arabic follow-up with no topic tokens of its own — written
    with the attached conjunction و ("وماذا عن الجزء الثاني؟") — must
    be rewritten from history before retrieval, not abstain at 0.0.
    The "second part" of the carry-over question is what happens to
    the rest: it is forfeited (تفقد)."""
    r = client.post("/qa/upload", files=[
        ("files", (ARABIC_SAMPLE.name, ARABIC_SAMPLE.read_bytes(), "text/plain"))])
    assert r.status_code == 200, r.text

    r = client.post("/qa/ask", json={
        "question": "ما الحد الأقصى للإجازة السنوية التي يمكن ترحيلها، وماذا يحدث للباقي؟"})
    assert r.status_code == 200, r.text
    assert not r.json()["abstained"]
    assert "5" in r.json()["answer"]

    r = client.post("/qa/ask", json={"question": "وماذا عن الجزء الثاني؟"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert not body["abstained"], f"Arabic follow-up must not abstain: {body}"
    assert body.get("rewritten_question"), "rewritten question must be reported"
    assert body["best_score"] > 0.12
    assert "تفقد" in body["answer"], body["answer"]


def test_english_golden_behaviour_unchanged():
    """English golden-set behaviour is unchanged by the Arabic work:
    the same 4 English sample docs answer Q1 (21 days), Q3 (7 days
    carried over, rest forfeited) and abstain on Q10 (weather)."""
    files = [("files", (p.name, p.read_bytes(), "text/plain"))
             for p in ENGLISH_SAMPLES]
    assert len(files) == 4
    r = client.post("/qa/upload", files=files)
    assert r.status_code == 200, r.text

    r = client.post("/qa/ask", json={
        "question": "How many days of annual leave do employees get?"})
    assert r.status_code == 200, r.text
    assert not r.json()["abstained"]
    assert "21" in r.json()["answer"]

    r = client.post("/qa/ask", json={
        "question": "What is the maximum annual leave that can be carried over, and what happens to the rest?"})
    assert r.status_code == 200, r.text
    assert not r.json()["abstained"]
    assert "7" in r.json()["answer"]
    assert "forfeit" in r.json()["answer"].lower()

    r = client.post("/qa/ask", json={"question": "What is the weather in Cairo tomorrow?"})
    assert r.status_code == 200, r.text
    assert r.json()["abstained"]


# --- Decision 62: DELETE /qa/documents/{doc_id} ---------------------


def test_qa_delete_document_removes_chunks_and_file():
    """Deleting an indexed document removes its chunks from the
    list/counts and its saved file from disk, so it can no longer
    answer questions — the stale-transcript hijack (decision 62)
    is removable at last."""
    store.clear()
    r = client.post("/qa/upload", files=[
        ("files", ("leave-note.txt",
                   b"Annual leave is 21 days per year. The maximum annual "
                   b"leave that can be carried over is 7 days.",
                   "text/plain")),
        ("files", ("manual-note.txt",
                   b"The thermostat needs 24 volts. Install it on a dry wall.",
                   "text/plain"))])
    assert r.status_code == 200, r.text
    saved_name = [s for s in r.json()["saved_files"]
                  if s.endswith("_leave-note.txt")][0]
    assert (UPLOADS_DIR / saved_name).is_file()

    before = client.get("/qa/documents").json()
    assert [d for d in before["documents"]
            if d["doc_id"] == "leave-note.txt"], before
    total_before = before["total_chunks"]

    r = client.delete("/qa/documents/leave-note.txt")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["doc_id"] == "leave-note.txt", body
    assert body["chunks_removed"] > 0, body
    assert saved_name in body["files_deleted"], body
    assert body["total_chunks"] == total_before - body["chunks_removed"], body

    after = client.get("/qa/documents").json()
    assert not [d for d in after["documents"]
                if d["doc_id"] == "leave-note.txt"], after
    assert not (UPLOADS_DIR / saved_name).exists()
    # The other document is untouched.
    assert [d for d in after["documents"]
            if d["doc_id"] == "manual-note.txt"], after

    # The deleted document is really gone: its question abstains.
    r = client.post("/qa/ask", json={
        "question": "How many days of annual leave do employees get?"})
    assert r.status_code == 200, r.text
    assert r.json()["abstained"], r.json()


def test_qa_delete_unknown_document_returns_404():
    r = client.delete("/qa/documents/no-such-document.txt")
    assert r.status_code == 404, r.text


def test_qa_delete_rejects_path_traversal():
    """A doc_id that tries to escape the uploads folder is
    rejected 400 — the id is used as a filename."""
    from fastapi import HTTPException

    from problem1_rag.app import delete_document
    for bad in ("../secret.txt", "..\\secret.txt", "a/b.txt", ".."):
        with pytest.raises(HTTPException) as exc:
            delete_document(bad)
        assert exc.value.status_code == 400, bad


def test_qa_delete_removes_file_so_restart_does_not_reindex(monkeypatch, tmp_path):
    """The production incident (decision 62): a stale transcript
    sat in the index and hijacked every answer. Deleting it must
    also delete its file, so a restart (load_saved_uploads) does
    not bring it back."""
    from problem1_rag.app import load_saved_uploads
    monkeypatch.setattr("problem1_rag.app.UPLOADS_DIR", tmp_path)
    store.clear()
    r = client.post("/qa/upload", files=[
        ("files", ("sampled.mp3.txt",
                   b"SamplyLED.com sells LED strip lights and LED bulbs.",
                   "text/plain"))])
    assert r.status_code == 200, r.text
    assert [d for d in client.get("/qa/documents").json()["documents"]
            if d["doc_id"] == "sampled.mp3.txt"]

    r = client.delete("/qa/documents/sampled.mp3.txt")
    assert r.status_code == 200, r.text
    assert list(tmp_path.iterdir()) == [], "saved file must be gone"

    result = load_saved_uploads()
    assert result["files_loaded"] == 0, result
    assert not [d for d in store.documents()
                if d["doc_id"] == "sampled.mp3.txt"]


def test_no_score_threshold_separates_unrelated_from_doc_questions():
    """Decision 62, part B (measured, not assumed): an unrelated
    Arabic question AND a 'summarize this document' question BOTH
    score 0.000 against the same English document — the hash
    retrieval shares no tokens with either — while a topical
    question scores 0.615. No combined-score threshold can
    separate 'unrelated' from 'asking about the document', so the
    abstention `retrieved` list is deliberately NOT gated by
    score; the hijack is fixed in the free chat instead (the
    model ignores a document that does not cover the question)."""
    from problem1_rag.chunking import chunk_text as _chunk_text
    from problem1_rag.embeddings import VectorStore as _VS
    from problem1_rag.retrieval import retrieve as _retrieve
    store = _VS()
    text = ("SamplyLED.com is an online store for LED lighting. "
            "SamplyLED offers LED strip lights, LED bulbs and LED "
            "panels for homes and offices. Customers can order LED "
            "products on SamplyLED.com and the store ships across "
            "the country.")
    for chunk in _chunk_text(text, doc_id="sampled.mp3.txt"):
        store.add(chunk.id, chunk.doc_id, chunk.text)
    assert _retrieve(store, "النهارده اي", top_k=5)[0]["combined_score"] < 0.05
    assert _retrieve(store, "سعر الدولار النهاردة كام؟", top_k=5)[0]["combined_score"] < 0.05
    assert _retrieve(store, "Summarize this document", top_k=5)[0]["combined_score"] < 0.05
    assert _retrieve(store, "لخص الملف", top_k=5)[0]["combined_score"] < 0.05
    assert _retrieve(store, "What is SamplyLED.com about?", top_k=5)[0]["combined_score"] > 0.5


# --- Decision 66-fix-2: fallback-only query translation ---------
# Live 2026-12-05: an Arabic question about an English document
# abstained ("عايز رود ماب"), while the same question in English
# answered fine — token retrieval has zero cross-lingual overlap.
# The fix translates the question once, only when the first
# retrieval abstains, and retries. These tests index ONE
# language's document at a time (the shared store is cleared
# first and the full set restored afterwards), with a stubbed
# LLM that translates by a small map — the production code has
# no word lists; the fake is only the stand-in for the model.
def _upload_only(*names):
    store.clear()
    files = [("files", (n, (SAMPLES_1 / n).read_bytes(), "text/plain"))
             for n in names]
    r = client.post("/qa/upload", files=files)
    assert r.status_code == 200, r.text


def _upload_all():
    files = [("files", (p.name, p.read_bytes(), "text/plain"))
             for p in sorted(SAMPLES_1.glob("*.txt"))]
    r = client.post("/qa/upload", files=files)
    assert r.status_code == 200, r.text


def _fake_translating_chat(translations, generation_answer, calls):
    """Fake llm.chat: translation calls (system prompt asks to
    translate) return the mapped translation; generation calls
    return the canned grounded answer. Every call is recorded
    in `calls` as ('translate'|'generate', system, user)."""
    def fake_chat(messages, **kwargs):
        system = messages[0]["content"]
        user = messages[1]["content"] if len(messages) > 1 else ""
        if "Translate the following question into" in system:
            calls.append(("translate", system, user))
            return translations.get(user, user)
        calls.append(("generate", system, user))
        return generation_answer
    return fake_chat


def test_translation_retry_arabic_question_english_doc(monkeypatch):
    """Arabic annual-leave question, English-only store: first
    retrieval abstains, the translated retry answers 21 days."""
    calls = []
    translations = {"كم عدد أيام الإجازة السنوية التي يستحقها الموظفون؟":
                    "How many days of annual leave do employees get?"}
    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: True)
    monkeypatch.setattr("problem1_rag.app.llm.chat",
                        _fake_translating_chat(
                            translations,
                            "Annual leave is 21 days per year [leave-policy.txt#c0].",
                            calls))
    _upload_only("leave-policy.txt")
    try:
        r = client.post("/qa/ask", json={"question": "كم عدد أيام الإجازة السنوية التي يستحقها الموظفون؟"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert not body["abstained"], body
        assert "21" in body["answer"], body["answer"]
        assert body.get("translated_question") == "How many days of annual leave do employees get?"
        assert {c["doc_id"] for c in body["citations"]} == {"leave-policy.txt"}
        assert sum(1 for c in calls if c[0] == "translate") == 1
    finally:
        _upload_all()


def test_translation_retry_arabic_sick_leave_english_doc(monkeypatch):
    """Unlisted second Arabic case: sick leave (10 days) exists
    only in the English document — the Arabic question must
    answer 10, not hallucinate the Arabic policy's 14."""
    calls = []
    translations = {"كم عدد أيام الإجازة المرضية في السنة؟":
                    "How many days of sick leave do employees get per year?"}
    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: True)
    monkeypatch.setattr("problem1_rag.app.llm.chat",
                        _fake_translating_chat(
                            translations,
                            "Sick leave is 10 days per year [leave-policy.txt#c0].",
                            calls))
    _upload_only("leave-policy.txt")
    try:
        r = client.post("/qa/ask", json={"question": "كم عدد أيام الإجازة المرضية في السنة؟"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert not body["abstained"], body
        assert "10" in body["answer"], body["answer"]
        assert body.get("translated_question") == "How many days of sick leave do employees get per year?"
    finally:
        _upload_all()


def test_translation_retry_english_question_arabic_doc(monkeypatch):
    """Mirror direction: an English sick-leave question against
    an Arabic-only store answers 14 days after translation."""
    calls = []
    translations = {"How many days of sick leave do employees get per year?":
                    "كم عدد أيام الإجازة المرضية في السنة؟"}
    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: True)
    monkeypatch.setattr("problem1_rag.app.llm.chat",
                        _fake_translating_chat(
                            translations,
                            "Sick leave is 14 days per year [arabic-leave-policy.txt#c0].",
                            calls))
    _upload_only("arabic-leave-policy.txt")
    try:
        r = client.post("/qa/ask", json={"question": "How many days of sick leave do employees get per year?"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert not body["abstained"], body
        assert "14" in body["answer"], body["answer"]
        assert body.get("translated_question") == "كم عدد أيام الإجازة المرضية في السنة؟"
        assert {c["doc_id"] for c in body["citations"]} == {"arabic-leave-policy.txt"}
    finally:
        _upload_all()


def test_translation_both_languages_still_abstains(monkeypatch):
    """A question absent from the documents in both languages
    still abstains — translation is attempted once, generation
    is never called."""
    calls = []
    translations = {"What is the weather in Cairo tomorrow?":
                    "ما هو الطقس في القاهرة غدا؟"}
    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: True)
    monkeypatch.setattr("problem1_rag.app.llm.chat",
                        _fake_translating_chat(translations, "unused", calls))
    _upload_only("leave-policy.txt")
    try:
        r = client.post("/qa/ask", json={"question": "What is the weather in Cairo tomorrow?"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["abstained"], body
        assert body.get("translated_question") == "ما هو الطقس في القاهرة غدا؟"
        assert sum(1 for c in calls if c[0] == "translate") == 1
        assert not any(c[0] == "generate" for c in calls)
    finally:
        _upload_all()


def test_no_translation_when_first_retrieval_passes(monkeypatch):
    """Normal questions pay no extra call: a same-language
    question that retrieves fine never reaches the translator."""
    calls = []
    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: True)
    monkeypatch.setattr("problem1_rag.app.llm.chat",
                        _fake_translating_chat(
                            {},
                            "Annual leave is 21 days per year [leave-policy.txt#c0].",
                            calls))
    _upload_only("leave-policy.txt")
    try:
        r = client.post("/qa/ask", json={"question": "How many days of annual leave do employees get?"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert not body["abstained"], body
        assert "21" in body["answer"], body["answer"]
        assert body.get("translated_question") is None
        assert not any(c[0] == "translate" for c in calls)
    finally:
        _upload_all()


def test_translation_failure_abstains_safely(monkeypatch):
    """A failing translation never crashes the ask: it abstains
    exactly as before, with a 200."""
    calls = []

    def failing_chat(messages, **kwargs):
        system = messages[0]["content"]
        if "Translate the following question into" in system:
            calls.append(("translate", system, ""))
            raise RuntimeError("provider down")
        calls.append(("generate", system, ""))
        return "unused"

    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: True)
    monkeypatch.setattr("problem1_rag.app.llm.chat", failing_chat)
    _upload_only("leave-policy.txt")
    try:
        r = client.post("/qa/ask", json={"question": "كم عدد أيام الإجازة السنوية التي يستحقها الموظفون؟"})
        assert r.status_code == 200, r.text
        assert r.json()["abstained"], r.json()
        assert not any(c[0] == "generate" for c in calls)
    finally:
        _upload_all()


def test_question_language_detection():
    from problem1_rag.app import _question_language
    assert _question_language("عايز رود ماب") == "ar"
    assert _question_language("What is the roadmap to become an AI engineer?") == "en"
    assert _question_language("ما هي roadmap؟") == "ar"
    assert _question_language("What is 2+2?") == "en"
    assert _question_language("") == "en"


def test_translate_question_prompt_and_identity(monkeypatch):
    """The translation prompt names the target language and asks
    for the translation only; an identical 'translation' is no
    translation at all (None)."""
    from problem1_rag.app import _translate_question
    calls = []
    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: True)
    monkeypatch.setattr("problem1_rag.app.llm.chat",
                        _fake_translating_chat(
                            {"عايز رود ماب": "I want a roadmap"},
                            "unused", calls))
    assert _translate_question("عايز رود ماب") == "I want a roadmap"
    kind, system, user = calls[0]
    assert kind == "translate"
    assert "Translate the following question into English" in system
    assert "Output only the translation" in system
    assert user == "عايز رود ماب"
    # Identity: the model returning the input unchanged is None.
    monkeypatch.setattr("problem1_rag.app.llm.chat",
                        _fake_translating_chat({}, "unused", calls))
    assert _translate_question("عايز رود ماب") is None


def test_translate_question_none_without_llm(monkeypatch):
    from problem1_rag.app import _translate_question
    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: False)
    assert _translate_question("عايز رود ماب") is None


# --- Decision 66-fix-2a: scoped retrieval filtered AFTER top-k ---
# Live failure 2026-12-06 ~00:05 EET (deployed ae19f9d): the Arabic
# question "عايز رود ماب" about the English roadmap-en.txt in test
# notebook "66test" abstained twice, although the P1 suite was
# green. Root cause: retrieve() took the GLOBAL top-10 dense hits
# and only then filtered to the notebook's doc_ids — a 2-token
# translated question ("I want a roadmap") cannot outrank a
# same-topic library document (the user's 38-chunk roadmap PDF),
# so the notebook's chunk never survived the pre-filter and the
# retry returned nothing. The §66-fix-2 tests never caught it:
# _upload_only() leaves exactly one document in the store, so
# there was nothing to crowd the target out. The fix moves the
# doc_ids filter into VectorStore.search, BEFORE the top-k cut.
# These tests index a CROWDED store (same-topic library documents
# that outrank the notebook document on dense score) and ask
# through the real notebook route.
def test_scoped_retrieve_filters_before_top_k():
    """Retrieve-level pin: with 12 same-topic distractors in the
    store, a notebook-scoped translated query still finds its
    own document — the old code returned nothing here."""
    from problem1_rag.embeddings import VectorStore
    from problem1_rag.retrieval import is_answerable, retrieve
    store = VectorStore()
    for i in range(12):
        store.add(f"distractor-{i:02d}.txt#c0",
                  f"distractor-{i:02d}.txt",
                  "This roadmap is for beginners who want to learn "
                  "artificial intelligence and become AI engineers.")
    store.add("roadmap-en.txt#c0", "roadmap-en.txt",
              "AI Engineer Roadmap\n\nStep 1: Learn Python programming "
              "and data structures.\nStep 2: Study machine learning "
              "fundamentals including linear regression and "
              "classification.")
    results = retrieve(store, "I want a roadmap", top_k=5,
                       doc_ids={"roadmap-en.txt"})
    assert len(results) == 1, results
    assert results[0]["doc_id"] == "roadmap-en.txt"
    assert is_answerable(results), results
    # The unscoped path is unchanged: the distractors still rank
    # first when no scope is given.
    unscoped = retrieve(store, "I want a roadmap", top_k=5)
    assert unscoped[0]["doc_id"] != "roadmap-en.txt"
    # An empty scope still scores nothing.
    assert retrieve(store, "I want a roadmap", top_k=5,
                    doc_ids=set()) == []


@pytest.fixture
def nb_env_66(monkeypatch):
    """Fake Supabase + auth, wired into app and notebooks, with a
    client mounting BOTH routers (the module client mounts only
    the qa router). Mirrors test_notebooks.py's nb_env."""
    import httpx

    from problem1_rag import app as qa_app
    from tests.problem1_rag.test_supabase_store import (
        FakeSupabase, _store_with_fake)
    fake = FakeSupabase()
    sb = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb)
    monkeypatch.setattr("problem1_rag.notebooks._sb", sb)
    monkeypatch.setattr("problem1_rag.chat_sync._sb", sb)
    monkeypatch.setenv("SUPABASE_URL", "https://fake.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-service-key")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "test-anon-key")
    auth_client = httpx.Client(
        transport=httpx.MockTransport(fake.handler),
        base_url="https://fake.supabase.co")
    monkeypatch.setattr("problem1_rag.auth._client", auth_client)
    monkeypatch.setattr("problem1_rag.auth._cache", {})
    qa_app.store.clear()
    qa_app._history.clear()
    qa_app._loaded_files.clear()
    qa_app.stores.clear()
    qa_app._histories.clear()
    qa_app._notebook_histories.clear()
    qa_app._loaded_files_by_user.clear()
    yield fake, sb
    qa_app.store.clear()
    qa_app._history.clear()
    qa_app._loaded_files.clear()
    qa_app.stores.clear()
    qa_app._histories.clear()
    qa_app._notebook_histories.clear()
    qa_app._loaded_files_by_user.clear()


def test_notebook_translation_retry_with_crowded_library(nb_env_66,
                                                         monkeypatch):
    """The live failure end to end through the notebook chat
    route: an Arabic question about the notebook's English doc,
    with a crowded same-topic library behind it. Before the
    66-fix-2a fix this abstained — the translated retry's chunks
    never survived the global top-10 dense pre-filter."""
    from problem1_rag import notebooks as nb

    nb_app = FastAPI()
    nb_app.include_router(qa_router)
    nb_app.include_router(nb.router)
    nb_client = TestClient(nb_app)
    auth = {"Authorization": "Bearer <redacted>"}
    calls = []
    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: True)
    monkeypatch.setattr("problem1_rag.app.llm.chat",
                        _fake_translating_chat(
                            {"عايز رود ماب": "I want a roadmap"},
                            "Step 1: Learn Python programming and data "
                            "structures. [roadmap-en.txt#c0].",
                            calls))
    # Crowded library: 12 same-topic documents that outrank the
    # notebook document on dense score for the translated query.
    for i in range(12):
        r = nb_client.post("/qa/upload", headers=auth, files=[
            ("files", (f"distractor-{i:02d}.txt",
                       b"This roadmap is for beginners who want to learn "
                       b"artificial intelligence and become AI engineers.",
                       "text/plain"))])
        assert r.status_code == 200, r.text
    r = nb_client.post("/qa/upload", headers=auth, files=[
        ("files", ("roadmap-en.txt",
                   b"AI Engineer Roadmap\n\nStep 1: Learn Python programming "
                   b"and data structures.\nStep 2: Study machine learning "
                   b"fundamentals including linear regression and "
                   b"classification.\nStep 3: Learn deep learning with "
                   b"TensorFlow and PyTorch.\nStep 4: Study "
                   b"retrieval-augmented generation (RAG) and large "
                   b"language models.\nStep 5: Build portfolio projects "
                   b"and apply for AI engineer jobs.",
                   "text/plain"))])
    assert r.status_code == 200, r.text
    r = nb_client.post("/notebooks", headers=auth,
                       json={"title": "66test"})
    assert r.status_code == 201, r.text
    nb_id = r.json()["id"]
    r = nb_client.post(f"/notebooks/{nb_id}/documents", headers=auth,
                       json={"doc_id": "roadmap-en.txt"})
    assert r.status_code in (200, 201), r.text
    r = nb_client.post("/qa/ask", headers=auth,
                       json={"question": "عايز رود ماب",
                             "notebook_id": nb_id})
    assert r.status_code == 200, r.text
    body = r.json()
    assert not body["abstained"], body
    assert "Python" in body["answer"], body["answer"]
    assert body.get("translated_question") == "I want a roadmap"
    assert {c["doc_id"] for c in body["citations"]} == {"roadmap-en.txt"}
    assert sum(1 for c in calls if c[0] == "translate") == 1


# --- Decision 66-fix-2b: split-compound translation renders 0.000 ---
# Second live failure 2026-12-06 ~00:33 EET (deployed e5d13d2, the
# 66-fix-2a fix already in): the Arabic question "عايز رود ماب"
# about the English roadmap-en.txt in fresh test notebook
# "66test2" abstained TWICE (second try after a page reload),
# although the P1 suite was green and the 2a fix was deployed.
# Root cause, established by elimination + reproduction:
#  - the live store path IS the fixed one (deployed e5d13d2,
#    VectorStore.search pre-filters doc_ids) and the cross-
#    instance sync heals a fresh store (see the test below);
#  - a total translation-call failure is unlikely (the LLM chain
#    was answering in the same round — "What is 2+2?" free chat);
#  - the split rendering IS fatal: with the translation stubbed
#    as "I want a road map" the ask abstains end to end at
#    best_score 0.000, while "I want a roadmap" answers at
#    0.205 — and a deterministic split rendering predicts exactly
#    the two identical live abstentions. The live primary is
#    Groq Qwen, whose rendering cannot be probed from here (its
#    key lives only in Vercel); Gemini renders "roadmap" via the
#    same prompt, so the fix makes the retry robust to EITHER
#    rendering instead of betting on one model. Fix: the retry
#    also tries the translated question with adjacent content
#    tokens glued ("road map" -> "roadmap"), a general mechanism
#    with no word lists — the unglued translation is tried first.
def test_glued_query_bridges_split_compound():
    """Unit pin: gluing adjacent content tokens turns a split
    compound back into the document's single token."""
    from problem1_rag.app import _glued_query
    assert _glued_query("I want a road map") == "wantroad roadmap"
    assert _glued_query("I want a roadmap") == "wantroadmap"
    # Fewer than two content tokens: no variant.
    assert _glued_query("roadmap") is None
    assert _glued_query("") is None
    assert _glued_query("What is it?") is None


def test_notebook_translation_retry_split_rendering(nb_env_66,
                                                   monkeypatch):
    """End to end through the notebook chat route: the model
    renders the borrowed compound as two words ("I want a road
    map") and the translated retry must still answer — before
    the 66-fix-2b fix this abstained at best_score 0.000."""
    from problem1_rag import notebooks as nb

    nb_app = FastAPI()
    nb_app.include_router(qa_router)
    nb_app.include_router(nb.router)
    nb_client = TestClient(nb_app)
    auth = {"Authorization": "Bearer <redacted>"}
    calls = []
    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: True)
    monkeypatch.setattr("problem1_rag.app.llm.chat",
                        _fake_translating_chat(
                            {"عايز رود ماب": "I want a road map"},
                            "Step 1: Learn Python programming and data "
                            "structures. [roadmap-en.txt#c0].",
                            calls))
    # Crowded library, as live: 12 same-topic documents that
    # outrank the notebook document on dense score.
    for i in range(12):
        r = nb_client.post("/qa/upload", headers=auth, files=[
            ("files", (f"distractor-{i:02d}.txt",
                       b"This roadmap is for beginners who want to learn "
                       b"artificial intelligence and become AI engineers.",
                       "text/plain"))])
        assert r.status_code == 200, r.text
    r = nb_client.post("/qa/upload", headers=auth, files=[
        ("files", ("roadmap-en.txt",
                   b"AI Engineer Roadmap\n\nStep 1: Learn Python programming "
                   b"and data structures.\nStep 2: Study machine learning "
                   b"fundamentals including linear regression and "
                   b"classification.\nStep 3: Learn deep learning with "
                   b"TensorFlow and PyTorch.\nStep 4: Study "
                   b"retrieval-augmented generation (RAG) and large "
                   b"language models.\nStep 5: Build portfolio projects "
                   b"and apply for AI engineer jobs.",
                   "text/plain"))])
    assert r.status_code == 200, r.text
    r = nb_client.post("/notebooks", headers=auth,
                       json={"title": "66test2"})
    assert r.status_code == 201, r.text
    nb_id = r.json()["id"]
    r = nb_client.post(f"/notebooks/{nb_id}/documents", headers=auth,
                       json={"doc_id": "roadmap-en.txt"})
    assert r.status_code in (200, 201), r.text
    r = nb_client.post("/qa/ask", headers=auth,
                       json={"question": "عايز رود ماب",
                             "notebook_id": nb_id})
    assert r.status_code == 200, r.text
    body = r.json()
    assert not body["abstained"], body
    assert "Python" in body["answer"], body["answer"]
    assert body.get("translated_question") == "I want a road map"
    assert {c["doc_id"] for c in body["citations"]} == {"roadmap-en.txt"}
    assert sum(1 for c in calls if c[0] == "translate") == 1


def test_notebook_ask_heals_store_from_supabase_across_instances(
        nb_env_66, monkeypatch):
    """Live-path pin: on Vercel each request may hit a different
    serverless instance, so the ask must heal its in-memory store
    from Supabase via sync() — the 66-fix-2a end-to-end test never
    exercised this (upload and ask share one store there). The
    upload + notebook happen on "instance 1"; every in-memory
    store and watermark is then wiped and a fresh SupabaseStore
    is wired in, so the ask runs on a simulated second instance
    with a cold store. It must still answer from the notebook's
    document. This test fails if the sync path breaks."""
    import problem1_rag.app as qa_app
    from problem1_rag import notebooks as nb
    from tests.problem1_rag.test_supabase_store import (
        _store_with_fake)

    fake, _sb = nb_env_66
    nb_app = FastAPI()
    nb_app.include_router(qa_router)
    nb_app.include_router(nb.router)
    nb_client = TestClient(nb_app)
    auth = {"Authorization": "Bearer <redacted>"}
    calls = []
    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: True)
    monkeypatch.setattr("problem1_rag.app.llm.chat",
                        _fake_translating_chat(
                            {"عايز رود ماب": "I want a roadmap"},
                            "Step 1: Learn Python programming and data "
                            "structures. [roadmap-en.txt#c0].",
                            calls))
    r = nb_client.post("/qa/upload", headers=auth, files=[
        ("files", ("roadmap-en.txt",
                   b"AI Engineer Roadmap\n\nStep 1: Learn Python programming "
                   b"and data structures.\nStep 2: Study machine learning "
                   b"fundamentals including linear regression and "
                   b"classification.\nStep 3: Learn deep learning with "
                   b"TensorFlow and PyTorch.\nStep 4: Study "
                   b"retrieval-augmented generation (RAG) and large "
                   b"language models.\nStep 5: Build portfolio projects "
                   b"and apply for AI engineer jobs.",
                   "text/plain"))])
    assert r.status_code == 200, r.text
    r = nb_client.post("/notebooks", headers=auth,
                       json={"title": "66test2"})
    assert r.status_code == 201, r.text
    nb_id = r.json()["id"]
    r = nb_client.post(f"/notebooks/{nb_id}/documents", headers=auth,
                       json={"doc_id": "roadmap-en.txt"})
    assert r.status_code in (200, 201), r.text

    # --- a DIFFERENT Vercel instance serves the ask: fresh
    # in-memory stores AND a fresh SupabaseStore (fresh watermarks).
    qa_app.store.clear()
    qa_app._history.clear()
    qa_app._loaded_files.clear()
    qa_app.stores.clear()
    qa_app._histories.clear()
    qa_app._notebook_histories.clear()
    qa_app._loaded_files_by_user.clear()
    sb2 = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb2)
    monkeypatch.setattr("problem1_rag.notebooks._sb", sb2)
    monkeypatch.setattr("problem1_rag.chat_sync._sb", sb2)

    r = nb_client.post("/qa/ask", headers=auth,
                       json={"question": "عايز رود ماب",
                             "notebook_id": nb_id})
    assert r.status_code == 200, r.text
    body = r.json()
    assert not body["abstained"], body
    assert "Python" in body["answer"], body["answer"]
    assert {c["doc_id"] for c in body["citations"]} == {"roadmap-en.txt"}


# --- Decision 66-fix-2c: the model abstains at GENERATION, not retrieval ---
# Third live failure 2026-12-06 ~00:57 EET (deployed 0c568c4, the
# 66-fix-2b fix already in): the Arabic question "عايز رود ماب" in
# fresh test notebook "66test3" (roadmap-en.txt, 1 chunk) answered
# literally "I couldn't find this in the uploaded documents.",
# twice — BUT this time the citation roadmap-en.txt#c0 APPEARED
# with the answer, with an RAG badge (second try also
# "llm-grounded"). The previous two live failures showed NO
# citations at all. Retrieval now works; the failure moved to
# generation. Root cause, established by code + client reading
# and a real-model probe (not by guessing):
#  - the notebook client renders citations ONLY from
#    d.citations, and the abstention branch returns
#    citations=[] — so a citation + "llm-grounded" mode means
#    generation RAN and the model itself output the abstention
#    sentence. The retrieved chunks ARE passed into the
#    generation context (same `results` list feeds both), and
#    the retry scores 0.205 live, so neither a missing context
#    nor a threshold explains it.
#  - the identical prompt (Arabic question + English chunk,
#    SYSTEM_PROMPT, temperature 0) through a real model
#    (Gemini gemini-3.5-flash-lite, surrogate key) answers
#    grounded in Arabic with citations — so the prompt is
#    answerable, and the live primary (Groq Qwen) is the one
#    that cannot bridge the Arabic question to the English
#    chunk. Deterministic at temperature 0: two identical
#    abstentions.
# Fix: when generation returns the abstention sentence DESPITE
# answerable retrieval on a translated retry, retry generation
# ONCE with the question in the documents' language (the
# translated question) plus the original question and an
# instruction to answer in the original language. The retry
# fires only on a model abstention after translation — normal
# generation is untouched, and a second abstention (or a failed
# call) keeps the honest abstention. The retry-question shape
# was verified against a real model: it answers grounded in the
# user's language with per-step citations, where a bare
# translated question answers in the documents' language.
def _fake_abstaining_then_answering_chat(translations, answers, calls):
    """Fake llm.chat: translation calls return the mapped
    translation; generation calls return answers[0], then
    answers[1], ... (the last one repeats). Every call is
    recorded in `calls` as ('translate'|'generate', system,
    user)."""
    state = {"generate": 0}

    def fake_chat(messages, **kwargs):
        system = messages[0]["content"]
        user = messages[1]["content"] if len(messages) > 1 else ""
        if "Translate the following question into" in system:
            calls.append(("translate", system, user))
            return translations.get(user, user)
        calls.append(("generate", system, user))
        idx = min(state["generate"], len(answers) - 1)
        state["generate"] += 1
        return answers[idx]

    return fake_chat


def _setup_66test3_notebook(nb_client, auth, title="66test3"):
    """Crowded library + roadmap-en.txt in a fresh test notebook,
    as live: 12 same-topic distractors, the notebook holds only
    roadmap-en.txt. Returns the notebook id."""
    for i in range(12):
        r = nb_client.post("/qa/upload", headers=auth, files=[
            ("files", (f"distractor-{i:02d}.txt",
                       b"This roadmap is for beginners who want to learn "
                       b"artificial intelligence and become AI engineers.",
                       "text/plain"))])
        assert r.status_code == 200, r.text
    r = nb_client.post("/qa/upload", headers=auth, files=[
        ("files", ("roadmap-en.txt",
                   b"AI Engineer Roadmap\n\nStep 1: Learn Python programming "
                   b"and data structures.\nStep 2: Study machine learning "
                   b"fundamentals including linear regression and "
                   b"classification.\nStep 3: Learn deep learning with "
                   b"TensorFlow and PyTorch.\nStep 4: Study "
                   b"retrieval-augmented generation (RAG) and large "
                   b"language models.\nStep 5: Build portfolio projects "
                   b"and apply for AI engineer jobs.",
                   "text/plain"))])
    assert r.status_code == 200, r.text
    r = nb_client.post("/notebooks", headers=auth, json={"title": title})
    assert r.status_code == 201, r.text
    nb_id = r.json()["id"]
    r = nb_client.post(f"/notebooks/{nb_id}/documents", headers=auth,
                       json={"doc_id": "roadmap-en.txt"})
    assert r.status_code in (200, 201), r.text
    return nb_id


def test_generation_retry_question_shape():
    """Unit pin: the retry question carries the translated question
    (documents' language) plus the original and the answer-language
    instruction — the shape verified against a real model."""
    from problem1_rag.app import _generation_retry_question
    assert _generation_retry_question(
        "I want a road map", "عايز رود ماب", "ar") == (
        "I want a road map (the user originally asked in Arabic: "
        "عايز رود ماب; answer in Arabic)")
    assert _generation_retry_question(
        "What is the sick leave?", "ما هي الإجازة المرضية؟", "ar").endswith(
        "; answer in Arabic)")
    assert _generation_retry_question(
        "ما هي الإجازة المرضية؟", "What is the sick leave?", "en").endswith(
        "; answer in English)")


def test_notebook_generation_retry_after_model_abstention(nb_env_66,
                                                          monkeypatch):
    """The live 66test3 failure end to end: retrieval finds the
    chunk (citation present) but the model abstains on the
    cross-lingual prompt — generation must retry once with the
    translated question and return the grounded answer. Before
    the 66-fix-2c fix this returned the abstention sentence with
    mode llm-grounded and the citation attached."""
    from problem1_rag import notebooks as nb
    from problem1_rag.app import ABSTENTION_TEXT

    nb_app = FastAPI()
    nb_app.include_router(qa_router)
    nb_app.include_router(nb.router)
    nb_client = TestClient(nb_app)
    auth = {"Authorization": "Bearer <redacted>"}
    calls = []
    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: True)
    monkeypatch.setattr(
        "problem1_rag.app.llm.chat",
        _fake_abstaining_then_answering_chat(
            {"عايز رود ماب": "I want a road map"},
            [ABSTENTION_TEXT,
             "الخطوة 1: تعلم برمجة بايثون [roadmap-en.txt#c0]."],
            calls))
    nb_id = _setup_66test3_notebook(nb_client, auth)
    r = nb_client.post("/qa/ask", headers=auth,
                       json={"question": "عايز رود ماب",
                             "notebook_id": nb_id})
    assert r.status_code == 200, r.text
    body = r.json()
    assert not body["abstained"], body
    assert "بايثون" in body["answer"], body["answer"]
    assert body["answer"].strip() != ABSTENTION_TEXT
    assert body.get("translated_question") == "I want a road map"
    assert body.get("generation_retried") is True
    assert {c["doc_id"] for c in body["citations"]} == {"roadmap-en.txt"}
    assert sum(1 for c in calls if c[0] == "translate") == 1
    # Exactly two generation calls: the abstaining one, then the retry.
    assert sum(1 for c in calls if c[0] == "generate") == 2
    # The retry prompt asks in the documents' language and says to
    # answer in the user's language.
    retry_user = [c[2] for c in calls if c[0] == "generate"][1]
    assert "I want a road map" in retry_user
    assert "عايز رود ماب" in retry_user
    assert "answer in Arabic" in retry_user


def test_notebook_generation_retry_second_abstention_stays_honest(
        nb_env_66, monkeypatch):
    """If the retry generation ALSO abstains, the answer stays the
    honest abstention sentence — the retry must never invent an
    answer, and it must not loop. The sentence is in the
    question's language (change 5: the Arabic question gets
    the Arabic abstention), and the flag says abstained — the
    model-abstention path used to return the English sentinel
    with abstained False, and only the client's text-equality
    fallback caught it."""
    from problem1_rag import notebooks as nb
    from problem1_rag.app import ABSTENTION_TEXT, ABSTENTION_TEXT_AR

    nb_app = FastAPI()
    nb_app.include_router(qa_router)
    nb_app.include_router(nb.router)
    nb_client = TestClient(nb_app)
    auth = {"Authorization": "Bearer <redacted>"}
    calls = []
    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: True)
    monkeypatch.setattr(
        "problem1_rag.app.llm.chat",
        _fake_abstaining_then_answering_chat(
            {"عايز رود ماب": "I want a road map"},
            [ABSTENTION_TEXT, ABSTENTION_TEXT],
            calls))
    nb_id = _setup_66test3_notebook(nb_client, auth)
    r = nb_client.post("/qa/ask", headers=auth,
                       json={"question": "عايز رود ماب",
                             "notebook_id": nb_id})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"].strip() == ABSTENTION_TEXT_AR
    assert body["abstained"] is True
    assert body.get("generation_retried") is False
    assert body.get("translated_question") == "I want a road map"
    assert sum(1 for c in calls if c[0] == "generate") == 2


def test_notebook_generation_no_retry_when_first_answers(nb_env_66,
                                                         monkeypatch):
    """Guard: when the first generation answers (the capable-model
    case), no second generation call happens — the retry fires
    ONLY on a model abstention after translation."""
    from problem1_rag import notebooks as nb

    nb_app = FastAPI()
    nb_app.include_router(qa_router)
    nb_app.include_router(nb.router)
    nb_client = TestClient(nb_app)
    auth = {"Authorization": "Bearer <redacted>"}
    calls = []
    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: True)
    monkeypatch.setattr(
        "problem1_rag.app.llm.chat",
        _fake_translating_chat(
            {"عايز رود ماب": "I want a road map"},
            "Step 1: Learn Python programming and data "
            "structures. [roadmap-en.txt#c0].",
            calls))
    nb_id = _setup_66test3_notebook(nb_client, auth)
    r = nb_client.post("/qa/ask", headers=auth,
                       json={"question": "عايز رود ماب",
                             "notebook_id": nb_id})
    assert r.status_code == 200, r.text
    body = r.json()
    assert not body["abstained"], body
    assert "Python" in body["answer"], body["answer"]
    assert body.get("generation_retried") is False
    assert sum(1 for c in calls if c[0] == "generate") == 1


# --- Change 5: the abstention speaks the question's language ----------


def test_abstention_text_follows_question_language():
    """Change 5: a retrieval abstention is shown in the
    question's language — an Arabic question gets the Arabic
    sentence, an English question the English sentinel. (Fails
    on pre-change code, where every abstention was English.)
    The flag stays the machine-readable signal either way."""
    from problem1_rag.app import ABSTENTION_TEXT, ABSTENTION_TEXT_AR

    r = client.post("/qa/upload", files=[
        ("files", (ARABIC_SAMPLE.name, ARABIC_SAMPLE.read_bytes(),
                   "text/plain"))])
    assert r.status_code == 200, r.text
    r = client.post("/qa/ask", json={
        "question": "ما حالة الطقس في القاهرة غدا؟"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["abstained"] is True, body
    assert body["answer"] == ABSTENTION_TEXT_AR, body
    assert body["citations"] == []
    r = client.post("/qa/ask", json={
        "question": "What is the weather in Cairo tomorrow?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["abstained"] is True, body
    assert body["answer"] == ABSTENTION_TEXT, body
