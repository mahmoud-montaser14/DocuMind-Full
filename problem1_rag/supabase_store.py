"""Supabase backing store for Problem 1 (decision 69).

Durable library behind the in-memory VectorStore: Storage holds the
file bytes, Postgres holds chunk text. Scoring is untouched — the
store rebuilds embeddings from chunk text with the existing
deterministic embed(), so a Supabase-loaded index scores
byte-identically to a memory-only one.

Transport is raw REST over httpx (already a dependency); no
supabase-py. Enabled only when SUPABASE_URL and
SUPABASE_SERVICE_ROLE_KEY are both set to non-placeholder values.
Keys are never logged, and request headers are never logged.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from urllib.parse import quote

import httpx

from .logging_config import logger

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


class SupabaseStore:
    """Raw-REST Supabase client for the Problem 1 library.

    `client` is injectable for tests (an httpx.Client backed by
    httpx.MockTransport); otherwise a real httpx.Client is created
    lazily. Every method that talks to Supabase raises
    SupabaseError on failure, except sync(), which never raises.
    """

    def __init__(self, url=None, service_key=None, client=None):
        self._url_arg = url
        self._key_arg = service_key
        self._client = client
        self._watermark: str | None = None
        self._watermark_dt: datetime | None = None

    @property
    def _url(self) -> str | None:
        if self._url_arg:
            return self._url_arg.rstrip("/")
        return _real_url("SUPABASE_URL")

    @property
    def _key(self) -> str | None:
        if self._key_arg:
            return self._key_arg
        return _real_env("SUPABASE_SERVICE_ROLE_KEY")

    def enabled(self) -> bool:
        return bool(self._url and self._key)

    # -- transport ----------------------------------------------------
    def _headers(self) -> dict:
        return {"apikey": self._key,
                "Authorization": f"Bearer {self._key}"}

    def _http(self):
        if self._client is not None:
            return self._client
        self._client = httpx.Client(base_url=self._url, timeout=_TIMEOUT)
        return self._client

    def _request(self, method: str, path: str, headers=None, **kwargs):
        if not self.enabled():
            raise SupabaseError("Supabase is not configured")
        merged = self._headers()
        if headers:
            merged.update(headers)
        try:
            resp = self._http().request(method, path, headers=merged, **kwargs)
        except httpx.HTTPError as exc:
            raise SupabaseError(
                f"Supabase {method} {path} unreachable: {type(exc).__name__}"
            ) from exc
        if resp.status_code >= 400:
            detail = _error_detail(resp)
            raise SupabaseError(
                f"Supabase {method} {path} -> HTTP {resp.status_code}"
                + (f": {detail}" if detail else ""),
                status_code=resp.status_code,
            )
        return resp

    def _paged_get(self, path: str, params: dict) -> list[dict]:
        """GET all rows, following PostgREST pagination at _PAGE."""
        rows: list[dict] = []
        offset = 0
        while True:
            page_params = dict(params)
            page_params["limit"] = _PAGE
            page_params["offset"] = offset
            page = self._request("GET", path, params=page_params).json()
            rows.extend(page)
            if len(page) < _PAGE:
                return rows
            offset += len(page)

    # -- writes (raise SupabaseError; the app maps to 502) -----------
    def put_object(self, name: str, data: bytes, mime: str) -> None:
        path = f"/storage/v1/object/{BUCKET}/{quote(name, safe='')}"
        self._request("PUT", path, content=data,
                      headers={"Content-Type": mime})

    def delete_object(self, name: str) -> None:
        """Delete a Storage object; a missing object is OK."""
        path = f"/storage/v1/object/{BUCKET}/{quote(name, safe='')}"
        try:
            self._request("DELETE", path)
        except SupabaseError as exc:
            if exc.status_code == 404:
                return
            raise

    def ingest(self, doc_id, saved_name, original_name, mime,
               size_bytes, chunks: list[dict]) -> None:
        """Atomic ingest via the ingest_document RPC (see schema)."""
        self._request("POST", "/rest/v1/rpc/ingest_document", json={
            "p_doc_id": doc_id, "p_saved_name": saved_name,
            "p_original_name": original_name, "p_mime": mime,
            "p_size_bytes": size_bytes,
            "p_chunks": [{"i": c["i"], "t": c["t"]} for c in chunks]})

    def soft_delete(self, doc_id: str) -> None:
        """Mark a document deleted (deleted_at = now); the row stays
        so other instances learn the delete through the sync."""
        now = datetime.now(timezone.utc).isoformat()
        self._request("PATCH", "/rest/v1/documents",
                      params={"doc_id": f"eq.{doc_id}"},
                      json={"deleted_at": now})

    # -- reads (raise SupabaseError; callers decide fail-open/closed) -
    def max_updated_at(self) -> str | None:
        resp = self._request("GET", "/rest/v1/documents", params={
            "select": "updated_at", "order": "updated_at.desc", "limit": 1})
        rows = resp.json()
        return rows[0]["updated_at"] if rows else None

    def live_documents(self) -> list[dict]:
        return self._paged_get("/rest/v1/documents", {
            "select": "*", "deleted_at": "is.null", "order": "doc_id.asc"})

    def get_document(self, doc_id: str) -> dict | None:
        """One document row (for the saved name on delete), or None."""
        resp = self._request("GET", "/rest/v1/documents", params={
            "select": "doc_id,saved_name,original_name,deleted_at,updated_at",
            "doc_id": f"eq.{doc_id}", "limit": 1})
        rows = resp.json()
        return rows[0] if rows else None

    def changed_documents(self, since: str) -> list[dict]:
        """Rows (live AND soft-deleted) updated after `since`."""
        return self._paged_get("/rest/v1/documents", {
            "select": "*", "updated_at": f"gt.{since}",
            "order": "updated_at.asc"})

    def chunks_for(self, doc_ids: list[str]) -> list[dict]:
        """Chunks of the given docs, paginated at _PAGE rows."""
        if not doc_ids:
            return []
        quoted = ",".join('"' + d.replace('"', '""') + '"' for d in doc_ids)
        return self._paged_get("/rest/v1/chunks", {
            "select": "chunk_id,doc_id,chunk_index,text",
            "doc_id": f"in.({quoted})",
            "order": "doc_id.asc,chunk_index.asc"})

    # -- sync / load (sync never raises) ------------------------------
    def sync(self, store, loaded_files: set[str]) -> dict:
        """Pull new/changed documents into the in-memory store.

        Watermark sync: one cheap max(updated_at) query; when
        nothing changed, no further traffic. Never raises: any
        Supabase failure is logged and the in-memory cache is left
        untouched (fail-open for reads).
        """
        if not self.enabled():
            return {"checked": False, "changed": 0}
        try:
            latest = self.max_updated_at()
        except SupabaseError as exc:
            logger.info("supabase sync: watermark check failed: %s", exc)
            return {"checked": False, "changed": 0, "error": str(exc)}
        if latest is None:
            return {"checked": True, "changed": 0}
        try:
            latest_dt = _parse_ts(latest)
        except ValueError:
            logger.info("supabase sync: unparsable updated_at %r", latest)
            return {"checked": False, "changed": 0}
        if self._watermark_dt is not None and latest_dt <= self._watermark_dt:
            return {"checked": True, "changed": 0}
        since = self._watermark or _EPOCH
        try:
            changed = self.changed_documents(since)
        except SupabaseError as exc:
            logger.info("supabase sync: changed-documents fetch failed: %s", exc)
            return {"checked": False, "changed": 0, "error": str(exc)}
        live_ids = [r["doc_id"] for r in changed if not r.get("deleted_at")]
        try:
            rows = self.chunks_for(live_ids) if live_ids else []
        except SupabaseError as exc:
            logger.info("supabase sync: chunk fetch failed: %s", exc)
            return {"checked": False, "changed": 0, "error": str(exc)}
        by_doc: dict[str, list[dict]] = {}
        for row in rows:
            by_doc.setdefault(row["doc_id"], []).append(row)
        changed_count = 0
        for row in changed:
            doc_id = row["doc_id"]
            if row.get("deleted_at"):
                store.remove_document(doc_id)
                loaded_files.discard(row["saved_name"])
                loaded_files.discard(doc_id)
            else:
                for name in [n for n in loaded_files
                             if n == doc_id or n.endswith("_" + doc_id)]:
                    loaded_files.discard(name)
                store.remove_document(doc_id)
                for chunk in by_doc.get(doc_id, []):
                    store.add(chunk["chunk_id"], chunk["doc_id"], chunk["text"])
                loaded_files.add(row["saved_name"])
            changed_count += 1
        new_wm = latest_dt
        for row in changed:
            try:
                new_wm = max(new_wm, _parse_ts(row["updated_at"]))
            except (ValueError, KeyError):
                pass
        self._watermark_dt = new_wm
        self._watermark = new_wm.isoformat()
        return {"checked": True, "changed": changed_count}

    def load_all(self, store, loaded_files: set[str]) -> dict:
        """Rebuild the in-memory index from Postgres (startup).

        Raises SupabaseError when Supabase is unreachable — the
        caller logs and returns an empty index instead of falling
        back to disk.
        """
        docs = self.live_documents()
        doc_ids = [d["doc_id"] for d in docs]
        rows = self.chunks_for(doc_ids) if doc_ids else []
        for chunk in rows:
            store.add(chunk["chunk_id"], chunk["doc_id"], chunk["text"])
        for doc in docs:
            loaded_files.add(doc["saved_name"])
        if docs:
            latest = max(_parse_ts(d["updated_at"]) for d in docs)
            self._watermark_dt = latest
            self._watermark = latest.isoformat()
        return {"files_loaded": len(docs), "files_skipped": [],
                "chunks_indexed": len(rows), "total_chunks": len(store)}


# Module-level singleton, mirroring `store = VectorStore()` in app.py.
supabase = SupabaseStore()
