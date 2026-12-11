"""Supabase store: chat sessions + audit log (split of supabase_store.py).

Phase 2 refactor, 2026-12-09. ``_ChatsMixin`` holds the chat-session
CRUD, soft-delete/restore, and the audit-log writer — moved whole, no
behavior change. ``SupabaseStore`` (in ``supabase_store.py``) inherits
it, so all callers are untouched.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from .logging_config import logger
from .supabase_common import SupabaseError, _is_missing_column_error


class _ChatsMixin:
    """Mixin for ``SupabaseStore`` — see module docstring."""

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
