"""Supabase store: typed memories + the memory toggle.

Split of ``supabase_store.py`` (Phase 2 refactor, 2026-12-09).
``_MemoriesMixin`` — moved whole, no behavior change. ``SupabaseStore``
(in ``supabase_store.py``) inherits it, so all callers are untouched.
"""
from __future__ import annotations

from .supabase_common import SupabaseError, _is_missing_column_error


class _MemoriesMixin:
    """Mixin for ``SupabaseStore`` — see module docstring."""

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
