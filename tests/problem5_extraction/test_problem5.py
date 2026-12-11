"""Problem 5 tests — run from inside problem5_extraction/ or from the
repo root: pytest -q (no LLM key needed; fallback paths)."""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem5_extraction import llm
from problem5_extraction.app import UPLOADS_DIR, router as extract_router
from problem5_extraction.extraction import extract

app = FastAPI()
app.include_router(extract_router)
client = TestClient(app)
SAMPLES_5 = Path(__file__).resolve().parents[2] / "src" / "problem5_extraction" / "sample_docs"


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


@pytest.fixture
def _no_llm(monkeypatch):
    """Force the rule-based fallback even when a key is set, so
    fallback tests are deterministic whether the suite runs with or
    without LLM_API_KEY. (Without this, a with-key run takes the LLM
    path and every fallback-mode assertion fails — the old Arabic
    fallback test had the same flaw.)"""
    monkeypatch.setattr("problem5_extraction.llm.available",
                        lambda: False)


def _saved_files():
    return list(UPLOADS_DIR.iterdir()) if UPLOADS_DIR.exists() else []


def test_uploads_dir_is_shared_repo_root():
    """Uploads are centralized: Problem 5 saves into the same shared
    uploads/ folder at the repo root as Problem 1 (decision 9)."""
    from problem1_rag.app import UPLOADS_DIR as p1_uploads
    root = Path(__file__).resolve().parents[2]
    assert UPLOADS_DIR == root / "uploads"
    assert UPLOADS_DIR == p1_uploads


def test_extraction_clean_and_missing_field():
    invoice, mode = extract((SAMPLES_5 / "invoice-001-clean.txt").read_text())
    assert invoice.total_amount == 1750.00
    assert invoice.invoice_number == "INV-2026-001"
    assert not invoice.missing_fields or "buyer_name" not in str(invoice.missing_fields)

    invoice2, _ = extract((SAMPLES_5 / "invoice-002-no-buyer.txt").read_text())
    assert invoice2.buyer_name is None
    assert any("buyer_name" in m for m in invoice2.missing_fields)


def test_extract_endpoint():
    r = client.post("/extract/upload",
                    files={"file": ("invoice-001-clean.txt",
                                    (SAMPLES_5 / "invoice-001-clean.txt").read_bytes(),
                                    "text/plain")})
    assert r.status_code == 200, r.text
    assert r.json()["invoice"]["total_amount"] == 1750.00


def test_upload_saves_file_with_random_prefix():
    """A valid upload is saved to uploads/ as <8-digit-random>_<name>,
    with the same bytes, and the response reports the saved name."""
    content = (SAMPLES_5 / "invoice-001-clean.txt").read_bytes()
    r = client.post("/extract/upload",
                    files={"file": ("invoice-001-clean.txt", content, "text/plain")})
    assert r.status_code == 200, r.text
    body = r.json()
    saved_name = body.get("saved_as")
    assert saved_name, body
    assert re.fullmatch(r"\d{8}_invoice-001-clean\.txt", saved_name), saved_name
    assert body["filename"] == "invoice-001-clean.txt"
    saved_path = UPLOADS_DIR / saved_name
    assert saved_path.is_file()
    assert saved_path.read_bytes() == content


def test_upload_same_filename_twice_gets_different_names():
    """Re-uploading the same invoice must never overwrite: the two
    saved files get different random numbers."""
    content = (SAMPLES_5 / "invoice-001-clean.txt").read_bytes()
    names = []
    for _ in range(2):
        r = client.post("/extract/upload",
                        files={"file": ("invoice-001-clean.txt", content, "text/plain")})
        assert r.status_code == 200, r.text
        names.append(r.json()["saved_as"])
    assert names[0] != names[1], names
    assert (UPLOADS_DIR / names[0]).is_file()
    assert (UPLOADS_DIR / names[1]).is_file()


def test_upload_rejects_unsupported_type_and_saves_nothing():
    """A .exe (or .jpg) upload is rejected 400 and nothing is saved."""
    before_files = _saved_files()
    r = client.post("/extract/upload",
                    files={"file": ("evil.exe", b"MZ" + b"\x00" * 10,
                                    "application/octet-stream")})
    assert r.status_code == 400, r.text
    assert "only .pdf and .txt" in r.json()["detail"]
    assert _saved_files() == before_files

    r = client.post("/extract/upload",
                    files={"file": ("photo.jpg", b"\xff\xd8\xff" + b"\x00" * 10,
                                    "image/jpeg")})
    assert r.status_code == 400, r.text
    assert _saved_files() == before_files


def test_upload_rejects_oversized_file(monkeypatch):
    """An oversized file is rejected 413 and nothing is saved. The
    size limit is overridden in the test — no real 10 MB file is made."""
    monkeypatch.setattr("problem5_extraction.app.MAX_UPLOAD_BYTES", 10)
    before_files = _saved_files()
    r = client.post("/extract/upload",
                    files={"file": ("big.txt", b"x" * 20, "text/plain")})
    assert r.status_code == 413, r.text
    assert "10 MB" in r.json()["detail"]
    assert _saved_files() == before_files


def test_upload_collision_generates_new_number(monkeypatch):
    """If <random>_<name> already exists, a new random number is drawn
    instead of overwriting. The first draw is forced to collide with a
    pre-created file; the second draw must be used, and the old file
    must be left untouched."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    colliding = UPLOADS_DIR / "12345678_invoice-001-clean.txt"
    colliding.write_bytes(b"old file, must not be overwritten")
    draws = iter([2_345_678, 77_654_321])  # +10_000_000 -> 12345678, then 87654321
    monkeypatch.setattr("problem5_extraction.app.secrets.randbelow",
                        lambda n: next(draws))
    try:
        content = (SAMPLES_5 / "invoice-001-clean.txt").read_bytes()
        r = client.post("/extract/upload",
                        files={"file": ("invoice-001-clean.txt", content, "text/plain")})
        assert r.status_code == 200, r.text
        saved_name = r.json()["saved_as"]
        assert saved_name == "87654321_invoice-001-clean.txt", saved_name
        assert colliding.read_bytes() == b"old file, must not be overwritten"
        assert (UPLOADS_DIR / saved_name).read_bytes() == content
    finally:
        colliding.unlink(missing_ok=True)


# --- Arabic invoice (2026-11-30) ---------------------------------------
# The rule-based fallback used to be English-only regex, so it could not
# extract an Arabic invoice at all (every field null). Since 2026-12-02
# it has an Arabic regex path (labels فاتورة رقم / التاريخ / البائع /
# المشتري / العملة / الإجمالي + item lines), so the fallback now reads
# the Arabic invoice too. The old "cannot extract" test was replaced
# by the test below; the LLM test still runs with a key.
ARABIC_INVOICE = SAMPLES_5 / "invoice-arabic-001.txt"


def test_arabic_invoice_fallback_extracts(_no_llm):
    """Without an LLM key the Arabic rule-based fallback now extracts
    the Arabic invoice fully: 6/6 scalar fields + 2/2 line items,
    no consistency warnings. Mode is labelled arabic fallback."""
    invoice, mode = extract(ARABIC_INVOICE.read_text(encoding="utf-8"))
    assert "rule-based-fallback-arabic" in mode, mode
    assert invoice.invoice_number == "INV-2026-101", invoice
    assert invoice.invoice_date == "2026-11-20", invoice
    assert invoice.seller_name == "شركة النيل للتوريدات", invoice
    assert invoice.buyer_name == "شركة القاهرة للتقنية", invoice
    assert invoice.total_amount == 1750.00, invoice
    assert invoice.currency == "EGP", invoice
    assert len(invoice.line_items) == 2, invoice
    assert invoice.line_items[0].description == "حامل لابتوب"
    assert invoice.line_items[0].quantity == 2
    assert invoice.line_items[0].unit_price == 450.00
    assert invoice.line_items[1].description == "موزع USB-C"
    assert invoice.line_items[1].quantity == 1
    assert invoice.line_items[1].unit_price == 850.00
    assert invoice.consistency_warnings == [], invoice
    assert invoice.missing_fields == [], invoice


def test_arabic_invoice_fallback_arabic_indic_digits(_no_llm):
    """Arabic-Indic digits (١٧٥٠٫٠٠) are normalised, so an invoice
    written with them extracts the same numbers as Western digits."""
    text = (ARABIC_INVOICE.read_text(encoding="utf-8")
            .replace("1750.00", "١٧٥٠٫٠٠")
            .replace("450.00", "٤٥٠٫٠٠")
            .replace("850.00", "٨٥٠٫٠٠"))
    invoice, mode = extract(text)
    assert "rule-based-fallback-arabic" in mode, mode
    assert invoice.total_amount == 1750.00, invoice
    assert invoice.line_items[0].unit_price == 450.00, invoice
    assert invoice.line_items[1].unit_price == 850.00, invoice
    assert invoice.consistency_warnings == [], invoice


@pytest.mark.skipif(not llm.available(),
                    reason="needs LLM_API_KEY (Gemini); fallback cannot read Arabic")
def test_arabic_invoice_llm():
    """With the real LLM, the Arabic invoice extracts fully:
    INV-2026-101, 2026-11-20, النيل seller, القاهرة buyer,
    total 1750.00 EGP, 2 line items. 1 LLM call."""
    invoice, mode = extract(ARABIC_INVOICE.read_text(encoding="utf-8"))
    assert mode.startswith("llm"), mode
    assert invoice.invoice_number == "INV-2026-101", invoice
    assert invoice.invoice_date == "2026-11-20", invoice
    assert invoice.seller_name is not None and "النيل" in invoice.seller_name, invoice
    assert invoice.buyer_name is not None and "القاهرة" in invoice.buyer_name, invoice
    assert invoice.total_amount == 1750.00, invoice
    assert invoice.currency == "EGP", invoice
    assert len(invoice.line_items) == 2, invoice


# --- Consistency checks (2026-12-02) ----------------------------------
# sum(line items) == total and a real ISO date, flagged in
# consistency_warnings instead of silently accepted. A warning never
# changes a value.
from problem5_extraction.schemas import Invoice, LineItem  # noqa: E402


def test_consistency_flags_invalid_date(_no_llm):
    """invoice-012 prints 2026-02-30, a date that does not exist.
    The value is extracted faithfully (not silently fixed) and the
    check flags it. Runs without a key (fallback path)."""
    invoice, _ = extract(
        (SAMPLES_5 / "invoice-012-invalid-date.txt").read_text())
    assert invoice.invoice_date == "2026-02-30", invoice
    assert len(invoice.consistency_warnings) == 1, invoice
    assert "2026-02-30" in invoice.consistency_warnings[0]
    assert "not a real calendar date" in invoice.consistency_warnings[0]


def test_consistency_flags_inconsistent_total_arabic_fallback(_no_llm):
    """invoice-arabic-002 prints total 2000.00 but its items sum to
    1750.00. The Arabic fallback extracts the items, so the check
    fires even without a key — and the printed total is kept, not
    overwritten with the computed sum."""
    invoice, mode = extract(
        (SAMPLES_5 / "invoice-arabic-002-inconsistent.txt")
        .read_text(encoding="utf-8"))
    assert "rule-based-fallback-arabic" in mode, mode
    assert invoice.total_amount == 2000.00, invoice
    assert len(invoice.consistency_warnings) == 1, invoice
    assert "2000.00" in invoice.consistency_warnings[0]
    assert "1750.00" in invoice.consistency_warnings[0]


def test_consistency_accepts_consistent_invoices(_no_llm):
    """Clean invoices get no warnings: 001 in fallback (no items, so
    the total check cannot run and is skipped) and the Arabic invoice
    in fallback (items present, sum matches the total)."""
    inv1, _ = extract((SAMPLES_5 / "invoice-001-clean.txt").read_text())
    assert inv1.consistency_warnings == [], inv1
    inv2, _ = extract(ARABIC_INVOICE.read_text(encoding="utf-8"))
    assert inv2.consistency_warnings == [], inv2


def test_consistency_total_check_skipped_when_tax_present():
    """invoice-005 is legitimate: Subtotal 900 + Tax 90 = Total 990,
    so its line items (900) do not equal its total (990). The check
    must not flag that — it is skipped when the source text mentions
    tax/subtotal/discount/shipping. Pinned directly on the schema so
    it runs without a key."""
    inv = Invoice(total_amount=990.00, line_items=[
        LineItem(description="Laptop stand", quantity=2, unit_price=450.00)])
    inv.check_consistency("Subtotal: 900.00\nTax (10%): 90.00\nTotal: 990.00")
    assert inv.consistency_warnings == [], inv


def test_consistency_flags_mismatched_total_direct():
    """Direct schema check: items summing to 1750 against a printed
    total of 2000, with no tax words in the text, is flagged."""
    inv = Invoice(total_amount=2000.00, line_items=[
        LineItem(description="Laptop stand", quantity=2, unit_price=450.00),
        LineItem(description="USB-C hub", quantity=1, unit_price=850.00)])
    inv.check_consistency("Total: 2000.00")
    assert len(inv.consistency_warnings) == 1, inv
    assert "does not match sum of line items" in inv.consistency_warnings[0]


def test_consistency_skipped_when_total_or_items_missing():
    """No total (007) or no items means the total check cannot run —
    skipped, not failed. A null total is already in missing_fields;
    the check must never compute a total from the items."""
    inv = Invoice(total_amount=None, line_items=[
        LineItem(description="Office chair", quantity=1, unit_price=3200.00)])
    inv.check_consistency("no total printed")
    assert inv.consistency_warnings == [], inv
    inv2 = Invoice(total_amount=1750.00, line_items=[])
    inv2.check_consistency("no items printed")
    assert inv2.consistency_warnings == [], inv2


@pytest.mark.skipif(not llm.available(),
                    reason="needs LLM_API_KEY (Gemini)")
def test_consistency_llm_flags_inconsistent_total():
    """With the LLM, invoice-011 (printed total 2000, items sum 1750,
    no tax lines) is flagged, while invoice-005 (tax explains the
    difference) and the clean invoices are accepted with no warnings.
    3 LLM calls (011, 005, 001)."""
    inv11, mode = extract(
        (SAMPLES_5 / "invoice-011-inconsistent-total.txt").read_text())
    assert mode.startswith("llm"), mode
    assert inv11.total_amount == 2000.00, inv11
    assert len(inv11.line_items) == 2, inv11
    assert len(inv11.consistency_warnings) == 1, inv11
    assert "does not match sum of line items" in inv11.consistency_warnings[0]

    inv5, _ = extract(
        (SAMPLES_5 / "invoice-005-ambiguous-total.txt").read_text())
    assert inv5.total_amount == 990.00, inv5
    assert inv5.consistency_warnings == [], inv5

    inv1, _ = extract((SAMPLES_5 / "invoice-001-clean.txt").read_text())
    assert inv1.consistency_warnings == [], inv1
