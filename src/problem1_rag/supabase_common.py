"""Shared helpers for the Supabase store (split of supabase_store.py).

Phase 2 refactor, 2026-12-09. Module-level constants, the
``SupabaseError`` type, and the small pure helpers (env/URL resolution,
error parsing, the p5-document guard) — moved whole, no behavior change.
"""
from __future__ import annotations

import os
from datetime import datetime


BUCKET = "documind-uploads"
_PAGE = 500  # PostgREST default cap is 1000 rows; page below it
_TIMEOUT = 30.0
_EPOCH = "1970-01-01T00:00:00+00:00"


class SupabaseError(RuntimeError):
    """Supabase unreachable or rejected the request (mapped to 502)."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def _real_env(name: str) -> str | None:
    """Env value, or None when missing, blank, or a placeholder."""
    value = (os.environ.get(name) or "").strip()
    if not value or "your_" in value.lower() or value.lower() in {"<redacted>", "xxx"}:
        return None
    return value


def _real_url(name: str) -> str | None:
    """Env URL, or None when missing, a placeholder, or not http(s).

    The placeholder is https://your-project.supabase.co ("your-"
    with a hyphen, not "your_"), so both spellings are rejected.
    """
    value = _real_env(name)
    if value is None or not value.startswith(("http://", "https://")):
        return None
    if "your-" in value.lower():
        return None
    return value.rstrip("/")


def _is_missing_column_error(exc: SupabaseError) -> bool:
    """True when PostgREST reports a column that does not exist
    (42703) or is missing from its schema cache (PGRST204) —
    the live table predates the migration that added the
    column. Any other failure (a 403 grant, a 500, a missing
    table) is not a missing column and must not be retried."""
    text = str(exc)
    if "42703" in text or "PGRST204" in text:
        return True
    return "column" in text and (
        "does not exist" in text or "schema cache" in text)


def _parse_ts(value: str) -> datetime:
    """Parse a PostgREST timestamptz string (ISO 8601, maybe 'Z')."""
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _error_detail(resp: httpx.Response) -> str:
    """Short PostgREST error message, if any (never contains a key)."""
    try:
        data = resp.json()
    except Exception:
        return ""
    if isinstance(data, dict) and data.get("message"):
        return str(data["message"])[:200]
    return ""


def _is_p5_doc(row: dict) -> bool:
    """True when the row is a Problem 5 upload (§98, F-11).

    P5's uploads live under the p5/ namespace by contract
    (uploads/p5/ locally; a p5/ doc_id or saved_name prefix
    in Storage). Such rows are never indexed into the
    Problem 1 library — this mirrors the local
    load_saved_uploads skip. P5 is not mounted yet, so today
    this is a contract pin for any future sync that preserves
    the subdir prefix, not a live filter.
    """
    return (str(row.get("doc_id") or "").startswith("p5/")
            or str(row.get("saved_name") or "").startswith("p5/"))
