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
from datetime import datetime, timedelta, timezone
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


class SupabaseStore:
    """Raw-REST Supabase client for the Problem 1 library.

    `client` is injectable for tests (an httpx.Client backed by
    httpx.MockTransport); otherwise a real httpx.Client is created
    lazily. Every method that talks to Supabase raises
    SupabaseError on failure, except sync(), which never raises.
    """

    def __init__(self, url=None, service_key=None, anon_key=None,
                 client=None):
        self._url_arg = url
        self._key_arg = service_key
        self._anon_arg = anon_key
        self._client = client
        self._watermark: str | None = None
        self._watermark_dt: datetime | None = None
        # Decision 70: per-user watermarks. The anonymous (no-user)
        # watermark keeps the legacy attributes above, so the
        # decision-69 tests that reset them keep working; a user
        # id maps to its own (watermark, datetime) pair here.
        self._user_watermarks: dict[str, tuple[str | None,
                                               datetime | None]] = {}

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

    @property
    def _anon_key(self) -> str | None:
        """The publishable anon key (decision 70): what request
        paths send as `apikey` next to the user's JWT. Never the
        service key — the anon key is public by design."""
        if self._anon_arg:
            return self._anon_arg
        return _real_env("SUPABASE_ANON_KEY")

    @property
    def url(self) -> str | None:
        """Public read-only view (GET /config serves it)."""
        return self._url

    @property
    def anon_key(self) -> str | None:
        """Public read-only view (GET /config serves it)."""
        return self._anon_key

    def enabled(self) -> bool:
        return bool(self._url and self._key)

    # -- transport ----------------------------------------------------
    def _headers(self, token=None) -> dict:
        """Request headers. With a user token (decision 70): the
        anon key + the user's JWT, so RLS enforces ownership.
        Without one: the service key (the decision-69 path —
        anonymous local runs and tests). There is deliberately NO
        silent upgrade: a caller that has a token must pass it;
        the app layer guarantees that (require_library_user 401s
        first), so a token-less call while configured is a caller
        bug, not a case to paper over."""
        if token is not None:
            apikey, bearer = self._anon_key, token
        else:
            apikey, bearer = self._key, self._key
        return {"apikey": apikey, "Authorization": f"Bearer {bearer}"}

    def _http(self):
        if self._client is not None:
            return self._client
        self._client = httpx.Client(base_url=self._url, timeout=_TIMEOUT)
        return self._client

    def _request(self, method: str, path: str, headers=None, token=None,
                 **kwargs):
        if not self.enabled():
            raise SupabaseError("Supabase is not configured")
        merged = self._headers(token)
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

    def _paged_get(self, path: str, params: dict, token=None) -> list[dict]:
        """GET all rows, following PostgREST pagination at _PAGE."""
        rows: list[dict] = []
        offset = 0
        while True:
            page_params = dict(params)
            page_params["limit"] = _PAGE
            page_params["offset"] = offset
            page = self._request("GET", path, params=page_params,
                                 token=token).json()
            rows.extend(page)
            if len(page) < _PAGE:
                return rows
            offset += len(page)

    # -- per-user watermarks (decision 70) ---------------------------
    def _get_watermark(self, user_id):
        if user_id is None:
            return self._watermark, self._watermark_dt
        return self._user_watermarks.get(user_id, (None, None))

    def _set_watermark(self, user_id, watermark, watermark_dt):
        if user_id is None:
            self._watermark = watermark
            self._watermark_dt = watermark_dt
        else:
            self._user_watermarks[user_id] = (watermark, watermark_dt)

    # -- writes (raise SupabaseError; the app maps to 502) -----------
    # Decision 70: every method takes (user_id, token). Both
    # default to None, which keeps the decision-69 anonymous /
    # service-role path (and its tests) working unchanged: the
    # object key is the bare saved name and no user_id filter is
    # sent. The app's request path always passes both when
    # configured (require_library_user guarantees a token), so a
    # user-scoped call is never silently downgraded there.
    def put_object(self, name: str, data: bytes, mime: str,
                   user_id=None, token=None) -> None:
        # Storage objects live under <user_id>/<saved_name>, so the
        # first path segment IS the owner (the §2 Storage policy
        # enforces exactly that).
        key = f"{user_id}/{name}" if user_id else name
        path = f"/storage/v1/object/{BUCKET}/{quote(key, safe='')}"
        self._request("PUT", path, content=data, token=token,
                      headers={"Content-Type": mime})

    def delete_object(self, name: str, user_id=None, token=None) -> None:
        """Delete a Storage object; a missing object is OK."""
        key = f"{user_id}/{name}" if user_id else name
        path = f"/storage/v1/object/{BUCKET}/{quote(key, safe='')}"
        try:
            self._request("DELETE", path, token=token)
        except SupabaseError as exc:
            if exc.status_code == 404:
                return
            raise

    def get_object(self, name: str, user_id=None, token=None) -> bytes:
        """Download a Storage object's raw bytes (§97: opening a
        saved Studio/research output returns its saved text
        verbatim — the chunks are overlapping and newline-
        collapsed, so they cannot reconstruct it; the object
        written at ingest is the only verbatim source). A
        missing object raises SupabaseError (404), like every
        other store read failure."""
        key = f"{user_id}/{name}" if user_id else name
        path = f"/storage/v1/object/{BUCKET}/{quote(key, safe='')}"
        resp = self._request("GET", path, token=token)
        return resp.content

    def ingest(self, doc_id, saved_name, original_name, mime,
               size_bytes, chunks: list[dict],
               user_id=None, token=None) -> None:
        """Atomic ingest via the ingest_document RPC (see schema).

        With a user, p_user_id is sent and the RPC raises unless
        auth.uid() = p_user_id (it is SECURITY DEFINER, so the
        check inside it is the enforcement)."""
        body = {
            "p_doc_id": doc_id, "p_saved_name": saved_name,
            "p_original_name": original_name, "p_mime": mime,
            "p_size_bytes": size_bytes,
            "p_chunks": [{"i": c["i"], "t": c["t"]} for c in chunks]}
        if user_id is not None:
            body["p_user_id"] = user_id
        self._request("POST", "/rest/v1/rpc/ingest_document", json=body,
                      token=token)

    def delete_document(self, doc_id: str, user_id=None,
                          token=None) -> dict | None:
        """Soft-delete one document, scoped to its owner — via the
        delete_document RPC (see supabase_schema_70.sql §8).

        Decision-70 follow-up (live cross-user delete,
        2026-12-05): the old implementation PATCHed
        /rest/v1/documents with doc_id + user_id eq filters.
        The app code, the fake and the request logs all show
        that PATCH as correctly scoped — yet live, user B
        deleting notes.txt also deleted user A's notes.txt.
        The leak is therefore in the PATCH-filter/RLS
        interaction in the live project, which the app cannot
        observe or reproduce against the fake. So the delete
        moves to a SECURITY DEFINER RPC, exactly like the
        ingest RPC (which has never leaked live): the function
        checks auth.uid() = p_user_id inside and updates ONLY
        where user_id = p_user_id and doc_id = p_doc_id, and
        returns the affected row (user_id, doc_id, saved_name)
        — or no row when the caller does not own the doc. The
        returned row's user_id is verified here too, so a
        foreign row can never be acted on. Replaces
        soft_delete (removed): one delete path, owned by the
        function, not by a query filter."""
        body = {"p_doc_id": doc_id}
        if user_id is not None:
            body["p_user_id"] = user_id
        resp = self._request("POST", "/rest/v1/rpc/delete_document",
                             json=body, token=token)
        rows = resp.json()
        if not rows:
            return None
        row = rows[0]
        if user_id is not None and row.get("user_id") != user_id:
            raise SupabaseError(
                "delete_document returned a row for another user")
        # §98 (N-36): audit hook — best-effort, never raises.
        self.log_audit_event("delete", user_id, "document", doc_id,
                             token=token)
        return row

    # -- chat history sync (decision 73) / memories (decision 74) --
    # Same transport and ownership rules as the library: reads go
    # through PostgREST with the caller's JWT (RLS + user_id
    # filter, then a Python filter as defence in depth, like
    # chunks_for); writes go through SECURITY DEFINER RPCs that
    # check auth.uid() = p_user_id inside (the decision-70 delete
    # lesson: a raw PATCH must never decide ownership).
    def list_chat_sessions(self, user_id=None,
                           token=None) -> list[dict]:
        """All of the caller's chat sessions, newest first
        (whole message arrays included — the browser merges them
        into its local cache). Decision 75: notebook_id rides
        along when the session is a notebook thread. Decision
        84: mode rides along (None for pre-mode threads) — it
        is the LATEST mode used in the session, not the mode
        the session belongs to: one thread holds many modes
        (change 2). §91: soft-deleted rows (deleted_at set) are
        excluded — by the PostgREST filter and, as defence in
        depth, by the Python filter below, the same pattern as
        the user_id check. §98: the monotonic version counter
        rides along when the version migration has run (None
        for pre-version rows — the handler then falls back to
        the §96 timestamp/length newer-wins rule)."""
        params = {"select": "session_id,title,messages,updated_at,"
                            "user_id,notebook_id,mode,deleted_at,"
                            "version",
                  "order": "updated_at.desc",
                  "deleted_at": "is.null"}
        if user_id is not None:
            params["user_id"] = f"eq.{user_id}"
        try:
            rows = self._paged_get("/rest/v1/chat_sessions", params,
                                   token=token)
        except SupabaseError as exc:
            if not _is_missing_column_error(exc):
                raise
            # §98: the live chat_sessions table predates the
            # version migration (supabase_schema_98_chat_version
            # .sql, NOT run live) — the SELECT naming `version`
            # 42703s. Retry without it and synthesize version
            # None, the same legacy-fallback pattern
            # list_memories uses for the §74 typed columns
            # (F-28). A permissions failure never retries — it
            # is not a missing column, and masking it would
            # hide a real grant problem.
            params = {"select": "session_id,title,messages,"
                                "updated_at,user_id,notebook_id,"
                                "mode,deleted_at",
                      "order": "updated_at.desc",
                      "deleted_at": "is.null"}
            if user_id is not None:
                params["user_id"] = f"eq.{user_id}"
            rows = self._paged_get("/rest/v1/chat_sessions", params,
                                   token=token)
            rows = [dict(r, version=None) for r in rows]
        if user_id is not None:
            rows = [r for r in rows if r.get("user_id") == user_id]
        return [r for r in rows if not r.get("deleted_at")]

    def list_deleted_chat_sessions(self, user_id=None, token=None,
                                   limit: int = 50) -> list[dict]:
        """Soft-deleted sessions from the last 30 days (§98,
        F-26 — the server side of the "restore chats" dialog,
        which used to list only local copies and never asked
        the server). Newest deletion first; each row carries
        session_id, title, deleted_at and user_id. Rows older
        than 30 days are past the restore window and never
        listed. When the live table predates the §91 soft-delete
        migration there is no deleted_at column at all — then
        no row can be soft-deleted, so the honest answer is an
        empty list (logged), not an error. Any other failure
        raises SupabaseError, like every other store read."""
        cutoff = (datetime.now(timezone.utc)
                  - timedelta(days=30)).isoformat()
        params = {"select": "session_id,title,deleted_at,user_id",
                  "order": "deleted_at.desc",
                  # A NULL deleted_at never satisfies `gt`, so
                  # this one filter excludes both live rows and
                  # rows deleted more than 30 days ago.
                  "deleted_at": f"gt.{cutoff}"}
        if user_id is not None:
            params["user_id"] = f"eq.{user_id}"
        try:
            rows = self._paged_get("/rest/v1/chat_sessions", params,
                                   token=token)
        except SupabaseError as exc:
            if not _is_missing_column_error(exc):
                raise
            logger.info(
                "supabase list_deleted: no deleted_at column "
                "(§91 migration not run live) — no soft-deleted "
                "sessions can exist")
            return []
        if user_id is not None:
            rows = [r for r in rows if r.get("user_id") == user_id]
        rows = [r for r in rows if r.get("deleted_at")]
        try:
            limit = int(limit)
        except (TypeError, ValueError):
            limit = 50
        return rows[:max(1, min(50, limit))]

    def upsert_chat_session(self, session_id: str, title: str,
                            messages: list, user_id=None,
                            token=None, notebook_id=None,
                            mode=None, version=None) -> None:
        """Save one session (whole message array) via the
        upsert_chat_session RPC. Decision 75: notebook_id is
        passed through when the session is a notebook thread
        (session id "nb:<notebook-id>"); omitted otherwise, so
        plain sessions are unchanged. Decision 84: mode is
        passed through the same way (p_mode); omitted
        otherwise. Change 2: mode is the LATEST mode used in
        the session, overwritten on every upsert — the
        per-message modes live on the messages themselves.
        §91: the upsert also CLEARS deleted_at — that is the
        restore contract: the client restores a deleted chat
        by re-PUTting it, and the row comes back alive. §98:
        version is the client's monotonic counter for this
        session (p_version); omitted (None) for legacy callers
        — the RPC then bumps the stored version itself, and
        the handler-side guard falls back to the §96
        timestamp/length rule. The RPC (once the §98 version
        migration has run) applies the write only when
        p_version is newer than the stored one, so a stale
        caller can never clobber a newer server copy even
        through a direct RPC call."""
        body = {"p_session_id": session_id, "p_title": title,
                "p_messages": messages}
        if user_id is not None:
            body["p_user_id"] = user_id
        if notebook_id is not None:
            body["p_notebook_id"] = notebook_id
        if mode is not None:
            body["p_mode"] = mode
        if version is not None:
            body["p_version"] = int(version)
        self._request("POST", "/rest/v1/rpc/upsert_chat_session",
                      json=body, token=token)

    def delete_chat_session(self, session_id: str, user_id=None,
                            token=None) -> dict | None:
        """Soft-delete one session via the delete_chat_session
        RPC (§91: it sets deleted_at, it no longer removes the
        row — the 2026-12-07 bulk-delete incident deleted the
        wrong chats and a hard delete has no undo). None when
        the caller does not own it, or when it is already
        deleted (the handler's 404 path). The returned row's
        user_id is verified here too, so a foreign row can
        never be acted on."""
        body = {"p_session_id": session_id}
        if user_id is not None:
            body["p_user_id"] = user_id
        resp = self._request("POST", "/rest/v1/rpc/delete_chat_session",
                             json=body, token=token)
        rows = resp.json()
        if not rows:
            return None
        row = rows[0]
        if user_id is not None and row.get("user_id") != user_id:
            raise SupabaseError(
                "delete_chat_session returned a row for another user")
        return row

    def restore_chat_session(self, session_id: str, user_id=None,
                             token=None) -> dict | None:
        """Restore a soft-deleted session via the
        restore_chat_session RPC (§91): it clears deleted_at
        when the row belongs to the caller, is deleted, and was
        deleted within the last 30 days. None when the caller
        does not own it, when it was never deleted, when it is
        already active, or when the 30-day window has passed
        (the handler's 404 path). The returned row's user_id is
        verified here too, so a foreign row can never be acted
        on."""
        body = {"p_session_id": session_id}
        if user_id is not None:
            body["p_user_id"] = user_id
        resp = self._request("POST", "/rest/v1/rpc/restore_chat_session",
                             json=body, token=token)
        rows = resp.json()
        if not rows:
            return None
        row = rows[0]
        if user_id is not None and row.get("user_id") != user_id:
            raise SupabaseError(
                "restore_chat_session returned a row for another user")
        return row

    def log_audit_event(self, event_type: str, user_id=None,
                        target_type=None, target_id=None,
                        detail=None, token=None) -> dict | None:
        """Write one audit event (§98, N-36) via the
        log_audit_event RPC — delete / restore / share /
        settings-change, one row per user action. NEVER raises
        and never blocks the caller: when Supabase is
        unconfigured, the migration has not run live (the RPC
        404s), or the write fails for any other reason, the
        event is dropped with a log line and None is returned.
        An audit bug must never break a delete, a restore or a
        settings toggle — the same fail-open rule as the
        Orpheus budget. Returns the inserted row when the
        write landed."""
        body = {"p_event_type": event_type}
        if user_id is not None:
            body["p_user_id"] = user_id
        if target_type is not None:
            body["p_target_type"] = target_type
        if target_id is not None:
            body["p_target_id"] = target_id
        if detail is not None:
            body["p_detail"] = detail
        try:
            resp = self._request(
                "POST", "/rest/v1/rpc/log_audit_event",
                json=body, token=token)
            rows = resp.json()
        except SupabaseError as exc:
            logger.info("audit event not recorded (%s): %s",
                        event_type, exc)
            return None
        except Exception as exc:  # noqa: BLE001 - audit is best-effort
            logger.info("audit event not recorded (%s): %s",
                        event_type, type(exc).__name__)
            return None
        return rows[0] if rows else None

    def list_memories(self, user_id=None, token=None) -> list[dict]:
        """All of the caller's saved facts, newest first. The
        74-memory-UI columns ride along when the migration has
        run (older rows carry NULL type/key/value)."""
        params = {"select": "id,content,created_at,user_id,"
                            "memory_type,memory_key,memory_value,"
                            "confidence,is_active",
                  # Fix round 6 (live 2026-12-06): the order was
                  # `created_at.desc` alone, and PostgREST's order
                  # for rows sharing a timestamp is NOT stable —
                  # the list could come back in a different order
                  # between two fetches, so the row the user
                  # clicked was not the row the UI thought it was
                  # and a delete removed the wrong memory. The id
                  # tiebreak makes the order deterministic (newest
                  # first, id descending within a timestamp), so
                  # the list the UI renders and the list the delete
                  # resolves against can never silently disagree.
                  "order": "created_at.desc,id.desc"}
        if user_id is not None:
            params["user_id"] = f"eq.{user_id}"
        try:
            rows = self._paged_get("/rest/v1/user_memories", params,
                                   token=token)
        except SupabaseError as exc:
            if not _is_missing_column_error(exc):
                raise
            # Fix round 5 (live, 2026-12-06): the live
            # user_memories table predates the 74-memory-UI
            # migration — its typed columns were never added
            # (the migration run's §4 failed with 42P13 and the
            # columns were never verified), so the typed SELECT
            # 42703s and the Memory screen rendered the failure
            # as "nothing saved yet". Retry with the legacy
            # columns so the saved facts still list; the typed
            # fields synthesize to their legacy defaults
            # (untyped facts group under "general", all active).
            # A permissions failure never retries — it is not a
            # missing column, and masking it would hide a real
            # grant problem.
            params = {"select": "id,content,created_at,user_id",
                      "order": "created_at.desc,id.desc"}
            if user_id is not None:
                params["user_id"] = f"eq.{user_id}"
            rows = self._paged_get("/rest/v1/user_memories", params,
                                   token=token)
            rows = [dict(r, memory_type="general", memory_key=None,
                         memory_value=None, confidence=None,
                         is_active=True) for r in rows]
        if user_id is not None:
            rows = [r for r in rows if r.get("user_id") == user_id]
        return rows

    def add_memory_typed(self, content: str, memory_type=None,
                         memory_key=None, memory_value=None,
                         confidence=None, user_id=None,
                         token=None) -> dict:
        """Insert one typed fact via the add_memory_typed RPC
        (decision 74-memory-UI); returns the inserted row with
        its type/key/value/confidence/active flag. Raises
        SupabaseError when the RPC refuses (user mismatch, or
        the 100-fact cap). For a profile key the RPC deactivates
        the caller's older active row with the same key first."""
        body = {"p_content": content}
        if user_id is not None:
            body["p_user_id"] = user_id
        if memory_type is not None:
            body["p_memory_type"] = memory_type
        if memory_key is not None:
            body["p_memory_key"] = memory_key
        if memory_value is not None:
            body["p_memory_value"] = memory_value
        if confidence is not None:
            body["p_confidence"] = confidence
        resp = self._request("POST", "/rest/v1/rpc/add_memory_typed",
                             json=body, token=token)
        rows = resp.json()
        if not rows:
            raise SupabaseError("add_memory_typed returned no row")
        return rows[0]

    def get_memory_enabled(self, user_id=None, token=None) -> bool:
        """The caller's memory toggle (decision 74-memory-UI).
        True when no settings row exists yet — memory is on by
        default, and the toggle only ever turns it off."""
        params = {"select": "memory_enabled", "limit": 1}
        if user_id is not None:
            params["user_id"] = f"eq.{user_id}"
        rows = self._paged_get("/rest/v1/user_settings", params,
                               token=token)
        if not rows:
            return True
        return bool(rows[0].get("memory_enabled", True))

    def set_memory_enabled(self, enabled: bool, user_id=None,
                           token=None) -> dict:
        """Upsert the caller's memory toggle via the
        set_memory_enabled RPC; returns the stored row."""
        body = {"p_enabled": bool(enabled)}
        if user_id is not None:
            body["p_user_id"] = user_id
        resp = self._request("POST", "/rest/v1/rpc/set_memory_enabled",
                             json=body, token=token)
        rows = resp.json()
        if not rows:
            raise SupabaseError("set_memory_enabled returned no row")
        # §98 (N-36): audit hook — best-effort, never raises.
        self.log_audit_event(
            "settings_change", user_id, "user_settings",
            str(user_id) if user_id is not None else None,
            detail={"memory_enabled": bool(enabled)}, token=token)
        return rows[0]

    def add_memory(self, content: str, user_id=None,
                   token=None) -> dict:
        """Insert one fact via the add_memory RPC; returns the
        inserted row (id, content, created_at). Raises
        SupabaseError when the RPC refuses (user mismatch, or
        the 100-fact cap)."""
        body = {"p_content": content}
        if user_id is not None:
            body["p_user_id"] = user_id
        resp = self._request("POST", "/rest/v1/rpc/add_memory",
                             json=body, token=token)
        rows = resp.json()
        if not rows:
            raise SupabaseError("add_memory returned no row")
        return rows[0]

    def delete_memory(self, memory_id: str, user_id=None,
                      token=None) -> dict | None:
        """Delete one fact via the delete_memory RPC; None when
        the caller does not own it (the handler's 404 path).
        The returned row's user_id is verified here too."""
        body = {"p_id": memory_id}
        if user_id is not None:
            body["p_user_id"] = user_id
        resp = self._request("POST", "/rest/v1/rpc/delete_memory",
                             json=body, token=token)
        rows = resp.json()
        if not rows:
            return None
        row = rows[0]
        if user_id is not None and row.get("user_id") != user_id:
            raise SupabaseError(
                "delete_memory returned a row for another user")
        return row

    # -- notebooks (decision 75) ------------------------------------
    # Thin wrappers over the §1 RPCs in supabase_schema_75.sql,
    # same call pattern as the chat-sync / memory methods above:
    # PostgREST /rest/v1/rpc/<name> with the caller's JWT, the
    # RPC checks auth.uid() = p_user_id inside, and a 404-style
    # empty return maps to None. SupabaseError propagates (the
    # notebooks router maps 'notebook full' to 400 and
    # 'already in notebook' to 409).
    def list_notebooks(self, user_id=None,
                       token=None) -> list[dict]:
        """The caller's notebooks, newest first, with doc counts."""
        body = {}
        if user_id is not None:
            body["p_user_id"] = user_id
        resp = self._request("POST", "/rest/v1/rpc/list_notebooks",
                             json=body, token=token)
        return resp.json()

    def create_notebook(self, title: str, user_id=None,
                        token=None) -> dict:
        """Create a notebook; returns the inserted row."""
        body = {"p_title": title}
        if user_id is not None:
            body["p_user_id"] = user_id
        resp = self._request("POST", "/rest/v1/rpc/create_notebook",
                             json=body, token=token)
        rows = resp.json()
        if not rows:
            raise SupabaseError("create_notebook returned no row")
        return rows[0]

    def rename_notebook(self, notebook_id: str, title: str,
                        user_id=None, token=None) -> dict | None:
        """Rename a notebook; None when the caller does not own
        it (the handler's 404 path)."""
        body = {"p_id": notebook_id, "p_title": title}
        if user_id is not None:
            body["p_user_id"] = user_id
        resp = self._request("POST", "/rest/v1/rpc/rename_notebook",
                             json=body, token=token)
        rows = resp.json()
        return rows[0] if rows else None

    def delete_notebook(self, notebook_id: str, user_id=None,
                        token=None) -> dict | None:
        """Delete a notebook (its notebook_documents cascade;
        library documents are untouched); None when the caller
        does not own it (the handler's 404 path)."""
        body = {"p_id": notebook_id}
        if user_id is not None:
            body["p_user_id"] = user_id
        resp = self._request("POST", "/rest/v1/rpc/delete_notebook",
                             json=body, token=token)
        rows = resp.json()
        return rows[0] if rows else None

    def list_notebook_documents(self, notebook_id: str, user_id=None,
                                token=None) -> list[str]:
        """The doc_ids in a notebook, in add order. Empty when
        the notebook is empty OR not owned — the caller checks
        ownership separately when it must tell them apart."""
        body = {"p_notebook_id": notebook_id}
        if user_id is not None:
            body["p_user_id"] = user_id
        resp = self._request(
            "POST", "/rest/v1/rpc/list_notebook_documents",
            json=body, token=token)
        return [r["doc_id"] for r in resp.json()]

    def add_notebook_document(self, notebook_id: str, doc_id: str,
                              user_id=None,
                              token=None) -> dict | None:
        """Add a document to a notebook; None when the notebook
        or the document is not the caller's (the handler's 404
        path). Raises SupabaseError('... already in notebook')
        on a duplicate and ('... notebook full') at the cap."""
        body = {"p_notebook_id": notebook_id, "p_doc_id": doc_id}
        if user_id is not None:
            body["p_user_id"] = user_id
        resp = self._request(
            "POST", "/rest/v1/rpc/add_notebook_document",
            json=body, token=token)
        rows = resp.json()
        return rows[0] if rows else None

    def remove_notebook_document(self, notebook_id: str, doc_id: str,
                                 user_id=None,
                                 token=None) -> dict | None:
        """Remove a document from a notebook; None when not
        owned / not present (the handler's 404 path)."""
        body = {"p_notebook_id": notebook_id, "p_doc_id": doc_id}
        if user_id is not None:
            body["p_user_id"] = user_id
        resp = self._request(
            "POST", "/rest/v1/rpc/remove_notebook_document",
            json=body, token=token)
        rows = resp.json()
        return rows[0] if rows else None

    # -- flashcards (decision 78) -----------------------------------
    # Thin wrappers over the RPCs in
    # supabase_schema_78_flashcards.sql, same call pattern as
    # the notebook methods above: writes go through SECURITY
    # DEFINER RPCs that check auth.uid() = p_user_id inside
    # (the decision-70 delete lesson); reads go through
    # PostgREST with the caller's JWT, enforced by the RLS
    # policy (the user_memories pattern, decision 74), then a
    # Python filter as defence in depth, like chunks_for.
    def add_flashcards(self, cards: list[dict], notebook_id: str,
                       user_id=None, token=None) -> list[dict]:
        """Insert a batch of generated cards for a notebook the
        caller owns; returns the inserted rows (id, question,
        answer, created_at). Raises SupabaseError when the RPC
        refuses (user mismatch, unknown notebook)."""
        body = {"p_notebook_id": notebook_id,
                "p_cards": [{"question": c["question"],
                             "answer": c["answer"]} for c in cards]}
        if user_id is not None:
            body["p_user_id"] = user_id
        resp = self._request("POST", "/rest/v1/rpc/add_flashcards",
                             json=body, token=token)
        rows = resp.json()
        if not rows:
            raise SupabaseError("add_flashcards returned no rows")
        return rows

    def list_flashcards(self, notebook_id: str, user_id=None,
                        token=None) -> list[dict]:
        """The caller's saved cards for a notebook, newest
        first. Empty when the notebook has no cards OR is not
        owned — the caller checks ownership separately when it
        must tell them apart."""
        params = {"select": "id,notebook_id,question,answer,"
                            "created_at,user_id",
                  "notebook_id": f"eq.{notebook_id}",
                  "order": "created_at.desc"}
        if user_id is not None:
            params["user_id"] = f"eq.{user_id}"
        rows = self._paged_get("/rest/v1/flashcards", params,
                               token=token)
        if user_id is not None:
            rows = [r for r in rows if r.get("user_id") == user_id]
        rows = [r for r in rows
                if r.get("notebook_id") == notebook_id]
        return rows

    def delete_flashcard(self, card_id: str, user_id=None,
                         token=None) -> dict | None:
        """Delete one card via the delete_flashcard RPC; None
        when the caller does not own it (the handler's 404
        path). The returned row's user_id is verified here
        too."""
        body = {"p_id": card_id}
        if user_id is not None:
            body["p_user_id"] = user_id
        resp = self._request("POST", "/rest/v1/rpc/delete_flashcard",
                             json=body, token=token)
        rows = resp.json()
        if not rows:
            return None
        row = rows[0]
        if user_id is not None and row.get("user_id") != user_id:
            raise SupabaseError(
                "delete_flashcard returned a row for another user")
        return row

    # -- share links (decision 80) ----------------------------------
    # Thin wrappers over the §2 RPCs in
    # supabase_schema_80_share_links.sql, same call pattern as
    # the notebook methods above. One share link per notebook
    # (unique on notebook_id): creating one that exists returns
    # the existing row, never a second token. get_share_link is
    # the PUBLIC lookup behind GET /share/{token}: it is called
    # with no user token (service key), and the RPC checks
    # nothing about the caller — the token itself is the
    # secret, and the row it names is all the caller may see.
    def create_share_link(self, share_token: str, notebook_id: str,
                          user_id=None, token=None) -> dict:
        """Create (or return the existing) share link for a
        notebook the caller owns; returns the row (token,
        notebook_id, created_at). Raises SupabaseError when the
        RPC refuses (user mismatch, unknown notebook)."""
        body = {"p_token": share_token, "p_notebook_id": notebook_id}
        if user_id is not None:
            body["p_user_id"] = user_id
        resp = self._request("POST", "/rest/v1/rpc/create_share_link",
                             json=body, token=token)
        rows = resp.json()
        if not rows:
            raise SupabaseError("create_share_link returned no row")
        return rows[0]

    def get_share_link_by_notebook(self, notebook_id: str, user_id=None,
                                   token=None) -> dict | None:
        """The caller's share link for a notebook, or None when
        there is none (or the notebook is not the caller's)."""
        body = {"p_notebook_id": notebook_id}
        if user_id is not None:
            body["p_user_id"] = user_id
        resp = self._request(
            "POST", "/rest/v1/rpc/get_share_link_by_notebook",
            json=body, token=token)
        rows = resp.json()
        return rows[0] if rows else None

    def get_share_link(self, share_token: str) -> dict | None:
        """PUBLIC lookup by token: the row (token, user_id,
        notebook_id, created_at), or None for an unknown /
        revoked token. Called with no user token — the RPC is
        the only gate, and the token is the credential."""
        resp = self._request("POST", "/rest/v1/rpc/get_share_link",
                             json={"p_token": share_token})
        rows = resp.json()
        return rows[0] if rows else None

    def delete_share_link(self, notebook_id: str, user_id=None,
                          token=None) -> dict | None:
        """Revoke the caller's share link for a notebook; None
        when there is no link (or the notebook is not the
        caller's) — the handler's 404 path."""
        body = {"p_notebook_id": notebook_id}
        if user_id is not None:
            body["p_user_id"] = user_id
        resp = self._request("POST", "/rest/v1/rpc/delete_share_link",
                             json=body, token=token)
        rows = resp.json()
        if not rows:
            return None
        # §98 (N-36): audit hook — best-effort, never raises.
        self.log_audit_event("share_revoke", user_id, "share_link",
                             notebook_id, token=token)
        return rows[0]

    # -- public-share reads (decision 80, fix round 3) -----------
    # Direct table reads for GET /share/{token} — NOT the
    # list_notebooks / list_notebook_documents RPCs. Those RPCs
    # check auth.uid() = p_user_id inside, and auth.uid() is
    # NULL for a service-key call, so they raise 'user
    # mismatch' for the anonymous share view (live 2026-12-06).
    # A direct read with the service key has no such check;
    # the share row's owner + notebook id scope every read, so
    # the anonymous view sees only that notebook's documents.
    # The service_role table grants these reads need landed in
    # fix round 2 (notebooks, notebook_documents).
    def get_notebook(self, notebook_id: str, user_id=None,
                     token=None) -> dict | None:
        """One notebook row by id, or None when it is absent
        or not the owner's."""
        params = {"select": "id,user_id,title,updated_at",
                  "id": f"eq.{notebook_id}", "limit": 1}
        if user_id is not None:
            params["user_id"] = f"eq.{user_id}"
        resp = self._request("GET", "/rest/v1/notebooks", params=params,
                             token=token)
        rows = resp.json()
        return rows[0] if rows else None

    def notebook_document_ids(self, notebook_id: str, user_id=None,
                              token=None) -> list[str]:
        """The doc_ids in a notebook, in add order (added_at)."""
        params = {"select": "doc_id",
                  "notebook_id": f"eq.{notebook_id}",
                  "order": "added_at.asc"}
        if user_id is not None:
            params["user_id"] = f"eq.{user_id}"
        rows = self._paged_get("/rest/v1/notebook_documents", params,
                               token=token)
        return [r["doc_id"] for r in rows]

    # -- reads (raise SupabaseError; callers decide fail-open/closed) -
    def max_updated_at(self, user_id=None, token=None) -> str | None:
        params = {"select": "updated_at", "order": "updated_at.desc",
                  "limit": 1}
        if user_id is not None:
            params["user_id"] = f"eq.{user_id}"
        resp = self._request("GET", "/rest/v1/documents", params=params,
                             token=token)
        rows = resp.json()
        return rows[0]["updated_at"] if rows else None

    def live_documents(self, user_id=None, token=None) -> list[dict]:
        params = {"select": "*", "deleted_at": "is.null",
                  "order": "doc_id.asc"}
        if user_id is not None:
            params["user_id"] = f"eq.{user_id}"
        return self._paged_get("/rest/v1/documents", params, token=token)

    def get_document(self, doc_id: str, user_id=None,
                     token=None) -> dict | None:
        """One document row (for the saved name on delete), or None.

        Scoped by user when one is given: another user's doc is
        treated exactly as absent (the caller falls through to
        its 404 path and never learns the doc exists)."""
        params = {"select": "doc_id,saved_name,original_name,deleted_at,updated_at,user_id",
                  "doc_id": f"eq.{doc_id}", "limit": 1}
        if user_id is not None:
            params["user_id"] = f"eq.{user_id}"
        resp = self._request("GET", "/rest/v1/documents", params=params,
                             token=token)
        rows = resp.json()
        return rows[0] if rows else None

    def changed_documents(self, since: str, user_id=None,
                          token=None) -> list[dict]:
        """Rows (live AND soft-deleted) updated after `since`."""
        params = {"select": "*", "updated_at": f"gt.{since}",
                  "order": "updated_at.asc"}
        if user_id is not None:
            params["user_id"] = f"eq.{user_id}"
        return self._paged_get("/rest/v1/documents", params, token=token)

    def chunks_for(self, doc_ids: list[str], user_id=None,
                   token=None) -> list[dict]:
        """Chunks of the given docs, paginated at _PAGE rows."""
        if not doc_ids:
            return []
        quoted = ",".join('"' + d.replace('"', '""') + '"' for d in doc_ids)
        params = {"select": "chunk_id,doc_id,chunk_index,text,user_id",
                  "doc_id": f"in.({quoted})",
                  "order": "doc_id.asc,chunk_index.asc"}
        if user_id is not None:
            params["user_id"] = f"eq.{user_id}"
        rows = self._paged_get("/rest/v1/chunks", params, token=token)
        # Defense in depth (decision-70 delete fix): a chunk for
        # another user must never reach this user's store, even
        # if the query layer ever leaks a foreign row.
        if user_id is not None:
            rows = [r for r in rows if r.get("user_id") == user_id]
        return rows

    # -- sync / load (sync never raises) ------------------------------
    def sync(self, store, loaded_files: set[str], user_id=None,
             token=None) -> dict:
        """Pull new/changed documents into the in-memory store.

        Watermark sync: one cheap max(updated_at) query; when
        nothing changed, no further traffic. Never raises: any
        Supabase failure is logged and the in-memory cache is left
        untouched (fail-open for reads). The watermark is
        per-user (decision 70): one user's sync never hides
        another user's changes.
        """
        if not self.enabled():
            return {"checked": False, "changed": 0}
        watermark, watermark_dt = self._get_watermark(user_id)
        try:
            latest = self.max_updated_at(user_id, token)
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
        if watermark_dt is not None and latest_dt <= watermark_dt:
            return {"checked": True, "changed": 0}
        since = watermark or _EPOCH
        try:
            changed = self.changed_documents(since, user_id, token)
        except SupabaseError as exc:
            logger.info("supabase sync: changed-documents fetch failed: %s", exc)
            return {"checked": False, "changed": 0, "error": str(exc)}
        # Defense in depth (decision-70 delete fix): a row for
        # another user must never remove from, or add to, this
        # user's store — even if the query layer ever leaks a
        # foreign row (two users share doc_ids like notes.txt,
        # so a foreign deleted row here would wipe the caller's
        # own document). The watermark below is computed from
        # the filtered rows for the same reason.
        if user_id is not None:
            changed = [r for r in changed
                       if r.get("user_id") == user_id]
        # §98 (F-11, coordinator): Problem 5's p5/ namespace is
        # never indexed into the Problem 1 library.
        changed = [r for r in changed if not _is_p5_doc(r)]
        live_ids = [r["doc_id"] for r in changed if not r.get("deleted_at")]
        try:
            rows = self.chunks_for(live_ids, user_id, token) if live_ids else []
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
        self._set_watermark(user_id, new_wm.isoformat(), new_wm)
        return {"checked": True, "changed": changed_count}

    def load_all(self, store, loaded_files: set[str], user_id=None,
                 token=None) -> dict:
        """Rebuild the in-memory index from Postgres (startup).

        Raises SupabaseError when Supabase is unreachable — the
        caller logs and returns an empty index instead of falling
        back to disk.
        """
        docs = self.live_documents(user_id, token)
        # Defense in depth (decision-70 delete fix): same rule
        # as sync() — a foreign row never enters this user's
        # store, even if the query layer leaks one.
        if user_id is not None:
            docs = [d for d in docs if d.get("user_id") == user_id]
        # §98 (F-11, coordinator): Problem 5's p5/ namespace is
        # never indexed into the Problem 1 library.
        docs = [d for d in docs if not _is_p5_doc(d)]
        doc_ids = [d["doc_id"] for d in docs]
        rows = self.chunks_for(doc_ids, user_id, token) if doc_ids else []
        for chunk in rows:
            store.add(chunk["chunk_id"], chunk["doc_id"], chunk["text"])
        for doc in docs:
            loaded_files.add(doc["saved_name"])
        if docs:
            latest = max(_parse_ts(d["updated_at"]) for d in docs)
            self._set_watermark(user_id, latest.isoformat(), latest)
        return {"files_loaded": len(docs), "files_skipped": [],
                "chunks_indexed": len(rows), "total_chunks": len(store)}


# Module-level singleton, mirroring `store = VectorStore()` in app.py.
supabase = SupabaseStore()
