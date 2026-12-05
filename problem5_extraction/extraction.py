"""Extraction for Problem 5: LLM path + rule-based fallback.

LLM path: prompt for JSON, validate with Pydantic, one repair retry
(re-prompt with the validation error), then partial result with missing
fields marked null — never an invented value.

Rule-based fallback (no LLM_API_KEY): regex extraction for the standard
invoice fields, in English and in Arabic. Labelled in the response so
the evaluator can tell which path produced the result.

Every result, from either path, also runs the cheap consistency checks
in schemas.Invoice.check_consistency: a total that does not match the
line items, or a date that is not a real ISO date, is flagged in
`consistency_warnings` instead of silently accepted. A warning never
changes a value.
"""
from __future__ import annotations

import json
import re

from . import llm
from .schemas import Invoice, LineItem

_EXTRACTION_PROMPT = """Extract the invoice below as JSON with exactly these keys:
invoice_number, invoice_date (ISO YYYY-MM-DD), seller_name, buyer_name,
total_amount (number), currency, line_items (list of
{{description, quantity, unit_price}}).
Use null for any field that is not present. Do not invent values.
Do not compute, sum or infer any value: if no total is printed on the
invoice, total_amount must be null even if it could be calculated from
the line items. A derived total is an invented value.
Return JSON only, no explanation.

Invoice text:
{text}
"""


def _rule_based(text: str) -> Invoice:
    if re.search(r"[\u0600-\u06FF]", text):
        return _rule_based_arabic(text)
    return _rule_based_english(text)


_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def _normalize_arabic_numerals(s: str) -> str:
    """Arabic-Indic digits (١٧٥٠) -> Western (1750); Arabic decimal
    separator (٫) -> '.', thousands separator (٬) dropped."""
    return (s.translate(_ARABIC_DIGITS)
             .replace("٫", ".").replace("٬", ""))


def _to_iso_date(raw: str | None) -> str | None:
    """Normalise a DD/MM/YYYY date to ISO; an ISO date passes through."""
    if raw is None:
        return None
    m = re.fullmatch(r"(\d{2})/(\d{2})/(\d{4})", raw)
    if m:
        return f"{m.group(3)}-{m.group(2)}-{m.group(1)}"
    return raw


def _rule_based_arabic(text: str) -> Invoice:
    """Rule-based extraction for an Arabic invoice, no LLM needed.

    Matches the Arabic labels used by invoice-arabic-001.txt:
    فاتورة رقم / التاريخ / البائع / المشتري / العملة / الإجمالي, and
    item lines "- <وصف>، الكمية <n>، سعر الوحدة <price>". Numbers may
    use Western or Arabic-Indic digits. The total pattern is anchored
    to the start of a line, so "المجموع الفرعي" (subtotal) is never
    mistaken for the total — the same trap as English "Subtotal".
    """
    num = _normalize_arabic_numerals(text)

    def find(pattern: str, source: str = text):
        m = re.search(pattern, source, re.IGNORECASE | re.MULTILINE)
        return m.group(1).strip() if m else None

    total = find(r"(?m)^\s*(?:الإجمالي(?:\s*المستحق)?|المجموع|"
                 r"إجمالي\s*المبلغ|المبلغ\s*الإجمالي)"
                 r"\s*[:：]?\s*([0-9][0-9,]*\.?[0-9]*)", num)
    date = _to_iso_date(find(
        r"التاريخ\s*[:：]?\s*(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4})", num))
    items = []
    for m in re.finditer(
            r"(?m)^\s*[-•]?\s*(.+?)[،,]\s*(?:الكمية|العدد)\s*[:：]?\s*"
            r"([0-9]+(?:\.[0-9]+)?)[،,]\s*سعر\s*الوحدة\s*[:：]?\s*"
            r"([0-9][0-9,]*\.?[0-9]*)", num):
        items.append(LineItem(
            description=m.group(1).strip(),
            quantity=float(m.group(2)),
            unit_price=float(m.group(3).replace(",", ""))))
    inv = Invoice(
        invoice_number=find(r"(?:فاتورة\s*رقم|رقم\s*الفاتورة)"
                            r"\s*[:：]?\s*([A-Za-z0-9\-/]+)"),
        invoice_date=date,
        seller_name=find(r"البائع\s*[:：]?\s*(.+)"),
        buyer_name=find(r"المشتري\s*[:：]?\s*(.+)"),
        total_amount=float(total.replace(",", "")) if total else None,
        currency=find(r"العملة\s*[:：]?\s*([A-Za-z]{3})"),
        line_items=items,
    )
    return inv.with_missing()


def _rule_based_english(text: str) -> Invoice:
    def find(pattern: str):
        m = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        return m.group(1).strip() if m else None

    total = find(r"total[:\s]*([0-9][0-9,]*\.?[0-9]*)")
    inv = Invoice(
        invoice_number=find(r"invoice\s*(?:no\.?|number|#)[:\s]*([A-Za-z0-9\-/]+)"),
        invoice_date=find(r"date[:\s]*(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4})"),
        seller_name=find(r"seller[:\s]*(.+)"),
        buyer_name=find(r"buyer[:\s]*(.+)"),
        total_amount=float(total.replace(",", "")) if total else None,
        currency=find(r"currency[:\s]*([A-Z]{3})"),
    )
    return inv.with_missing()


def _fallback_mode(reason: str, text: str) -> str:
    lang = "arabic" if re.search(r"[\u0600-\u06FF]", text) else "english"
    return f"rule-based-fallback-{lang} ({reason})"


def extract(text: str) -> tuple[Invoice, str]:
    """Return (invoice, mode). mode is 'llm' or 'rule-based-fallback'.

    Every returned invoice has passed check_consistency: see
    schemas.Invoice for what is flagged and what is skipped."""
    if not llm.available():
        return (_rule_based(text).check_consistency(text),
                _fallback_mode("no LLM_API_KEY", text))
    raw = llm.chat([{"role": "user",
                     "content": _EXTRACTION_PROMPT.format(text=text[:6000])}],
                   max_tokens=2048)
    try:
        data = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
        inv = Invoice(**data).with_missing().check_consistency(text)
        return inv, "llm"
    except Exception as exc:
        # One repair retry: re-prompt with the validation error.
        repair = llm.chat([{"role": "user", "content": (
            f"The previous output failed validation: {exc}\n"
            "Return valid JSON only, matching the invoice schema, "
            "with null for missing fields.\n\nInvoice text:\n" + text[:6000])}],
                          max_tokens=2048)
        try:
            data = json.loads(repair[repair.index("{"):repair.rindex("}") + 1])
            inv = Invoice(**data).with_missing().check_consistency(text)
            return inv, "llm (after 1 repair retry)"
        except Exception:
            return (_rule_based(text).check_consistency(text),
                    _fallback_mode("llm output invalid", text))
