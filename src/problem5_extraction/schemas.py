"""Pydantic invoice schema for Problem 5.

A missing value a user can see is safe; an invented value a user trusts
is dangerous — so every field is Optional, and `missing_fields` records
what was not found, with a reason.

`consistency_warnings` is a second, cheap verification layer: it flags
an extracted result that contradicts itself (a total that does not
match the line items, a date that is not a real ISO date) instead of
silently accepting it. A warning never changes a value — the extracted
value stays as printed, and the caller decides what to do with it.
"""
from __future__ import annotations

import datetime
import re

from pydantic import BaseModel, Field


class LineItem(BaseModel):
    description: str | None = None
    quantity: float | None = None
    unit_price: float | None = None


# Words in the source text that mean the printed total is NOT just the
# line-item sum (tax, a subtotal line, a discount, shipping). When any
# of them appear, the total-vs-items check does not apply: e.g.
# invoice-005 prints Subtotal 900 + Tax 90 = Total 990, so its line
# items (900) legitimately differ from its total (990) and flagging
# that would be a false positive. The check only runs when the invoice
# has no other charge lines, so a mismatch then really is inconsistent.
_TOTAL_CHECK_SKIP_WORDS = ("tax", "subtotal", "discount", "shipping",
                           "vat", "ضريبة", "المجموع الفرعي", "خصم",
                           "شحن")

# A mismatch smaller than this is rounding, not an inconsistency.
_TOTAL_TOLERANCE = 0.01


class Invoice(BaseModel):
    invoice_number: str | None = None
    invoice_date: str | None = None  # ISO date, validated by the caller
    seller_name: str | None = None
    buyer_name: str | None = None
    total_amount: float | None = None
    currency: str | None = None  # e.g. "EGP"
    line_items: list[LineItem] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    consistency_warnings: list[str] = Field(default_factory=list)

    def with_missing(self) -> "Invoice":
        """Fill missing_fields from the fields that are None/empty."""
        missing = []
        for field in ("invoice_number", "invoice_date", "seller_name",
                      "buyer_name", "total_amount", "currency"):
            if getattr(self, field) is None:
                missing.append(f"{field}: not_found")
        if not self.line_items:
            missing.append("line_items: not_found")
        self.missing_fields = missing
        return self

    def check_consistency(self, source_text: str | None = None) -> "Invoice":
        """Flag self-contradictions; never change a value.

        - invoice_date must be a real calendar date in ISO YYYY-MM-DD.
        - total_amount must equal the sum of line items, when the
          invoice has no other charge lines (see
          _TOTAL_CHECK_SKIP_WORDS) and every item has a quantity and
          a unit price. A missing total or missing items means the
          check cannot run — it is skipped, not failed: a null total
          is already reported in missing_fields, and computing a total
          from the items would be an invented value.
        Replaces consistency_warnings on every call (idempotent).
        """
        warnings: list[str] = []
        if self.invoice_date is not None:
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", self.invoice_date):
                warnings.append(
                    f"invoice_date {self.invoice_date!r} is not an ISO "
                    "date (YYYY-MM-DD)")
            else:
                try:
                    datetime.date.fromisoformat(self.invoice_date)
                except ValueError:
                    warnings.append(
                        f"invoice_date {self.invoice_date!r} is not a "
                        "real calendar date")
        if self.total_amount is not None and self.line_items:
            priced = [it for it in self.line_items
                      if it.quantity is not None
                      and it.unit_price is not None]
            if len(priced) == len(self.line_items):
                text = (source_text or "").lower()
                if not any(w in text for w in _TOTAL_CHECK_SKIP_WORDS):
                    items_sum = round(sum(it.quantity * it.unit_price
                                          for it in priced), 2)
                    if abs(items_sum - self.total_amount) > _TOTAL_TOLERANCE:
                        warnings.append(
                            f"total_amount {self.total_amount:.2f} does "
                            "not match sum of line items "
                            f"{items_sum:.2f} (difference "
                            f"{self.total_amount - items_sum:+.2f})")
        self.consistency_warnings = warnings
        return self
