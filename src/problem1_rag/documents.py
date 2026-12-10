"""Supabase store: documents, notebooks, flashcards, share links.

Split of ``supabase_store.py`` (Phase 2 refactor, 2026-12-09).
``_DocumentsMixin`` — moved whole, no behavior change. NOTE:
``delete_document`` deliberately stays in ``supabase_store.py``: two
static test pins require ``"rpc/delete_document"`` and
``"def delete_document"`` in that file's text.
``SupabaseStore`` inherits this mixin, so all callers are untouched.
"""
from __future__ import annotations

from .supabase_common import SupabaseError


class _DocumentsMixin:
    """Mixin for ``SupabaseStore`` — see module docstring."""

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
