"""Supabase store: watermark sync + startup load.

Split of ``supabase_store.py`` (Phase 2 refactor, 2026-12-09).
``_SyncMixin`` holds ``sync`` and ``load_all`` — moved whole, no
behavior change. ``SupabaseStore`` (in ``supabase_store.py``) inherits
it, so all callers are untouched.
"""
from __future__ import annotations

from .logging_config import logger
from .supabase_common import SupabaseError, _EPOCH, _is_p5_doc, _parse_ts


class _SyncMixin:
    """Mixin for ``SupabaseStore`` — see module docstring."""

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
