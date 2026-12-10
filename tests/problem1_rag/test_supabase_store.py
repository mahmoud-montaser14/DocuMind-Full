"""Decision 69 tests — Supabase-backed persistent library.

All tests use an in-memory fake Supabase behind httpx.MockTransport:
no network, no real project. The fake implements the same REST
surface the store uses (PostgREST documents/chunks, the
ingest_document RPC, Storage objects).
"""
import json
import re
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import unquote

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag import app as qa_app
from problem1_rag.chunking import chunk_text
from problem1_rag.embeddings import VectorStore
from problem1_rag.retrieval import retrieve
from problem1_rag.supabase_store import SupabaseError, SupabaseStore

app = FastAPI()
app.include_router(qa_app.router)
client = TestClient(app)
SAMPLES = Path(__file__).resolve().parents[2] / "src" / "problem1_rag" / "sample_docs"

LEAVE_TEXT = ("Annual leave is 21 days per year. The maximum annual "
              "leave that can be carried over is 7 days; the rest is "
              "forfeited.")
MANUAL_TEXT = "The thermostat needs 24 volts. Install it on a dry wall."


class _Documents(dict):
    """documents table keyed by (user_id, doc_id).

    Decision-70 extension: two users uploading the same filename
    are different rows, so the key must include the owner. The
    decision-69 tests read the table by plain doc_id
    (fake.documents["leave-note.txt"]); that lookup returns the
    anonymous (service-role) row, i.e. the (None, doc_id) entry.
    Handlers use the (user_id, doc_id) key directly.
    """

    def __getitem__(self, doc_id):
        if isinstance(doc_id, tuple):
            return super().__getitem__(doc_id)
        return super().__getitem__((None, doc_id))

    def __contains__(self, doc_id):
        if isinstance(doc_id, tuple):
            return super().__contains__(doc_id)
        return super().__contains__((None, doc_id))

    def get(self, doc_id, default=None):
        if isinstance(doc_id, tuple):
            return super().get(doc_id, default)
        return super().get((None, doc_id), default)


class FakeSupabase:
    """In-memory Supabase: documents + chunks tables, Storage objects.

    Timestamps come from a fake clock that ticks one second per
    write, so updated_at ordering is deterministic.

    Decision 70: rows carry user_id, and the handlers enforce
    ownership like the RLS policies do (a test-double of them):
    a Bearer token other than the service key IS the fake user
    id, and reads/writes are scoped to it. The service key
    bypasses the checks, like the real service_role. A fake
    GET /auth/v1/user answers {id, email} for any token except
    the known-bad ones ("bad-token", "expired-token") and the
    service key, which get 401.
    """

    def __init__(self):
        self.documents: _Documents = _Documents()
        self.chunks: dict = {}
        self.objects: dict[str, tuple[bytes, str]] = {}
        # Decision 73: chat sessions keyed by (user_id,
        # session_id); decision 74: memories keyed by id.
        self.chat_sessions: dict = {}
        self.memories: dict = {}
        self._memory_seq = 0
        # Decision 74-memory-UI: per-user memory toggle.
        self.user_settings: dict = {}
        # Decision 75: notebooks keyed by id, membership rows
        # keyed by (notebook_id, doc_id).
        self.notebooks: dict = {}
        self.notebook_documents: dict = {}
        self._notebook_seq = 0
        # Decision 78: flashcards keyed by id.
        self.flashcards: dict = {}
        self._flashcard_seq = 0
        # Decision 80: share links keyed by token.
        self.share_links: dict = {}
        # Fix round 3: per-table GRANTs, modelled after the
        # live project. A request's role comes from _caller
        # (service key -> service_role, any other token ->
        # authenticated, no token -> anon), and a direct table
        # read 403s when the role has no grant on that table,
        # exactly like PostgREST ("permission denied for table
        # ..."). The default mirrors the migration files + the
        # fix-round-2 patch: user_settings is granted to
        # authenticated AND service_role, never to anon. A test
        # can flip a grant off to reproduce a live
        # missing-grant state (the round-3 memory 403).
        self.table_grants: dict[str, set[str]] = {
            "user_settings": {"authenticated", "service_role"},
            # Fix round 5: user_memories carries the same
            # grants (74 §3 for authenticated, fix-round-2 §1
            # for service_role) — a test can flip one off to
            # reproduce a live missing-grant state.
            "user_memories": {"authenticated", "service_role"},
        }
        # Fix round 5: the live user_memories table predates
        # the 74-memory-UI migration — its typed columns were
        # never added (the migration run's §4 failed and the
        # columns were never verified). When True, a GET whose
        # select names a typed column 42703s, like live
        # PostgREST, so the store's legacy fallback can be
        # proven against the exact live failure.
        self.legacy_memories = False
        self.calls: list[tuple[str, str]] = []
        self.fail = False  # when True, every request is a 500
        self.fail_connect = False  # when True, requests raise ConnectError
        self._clock = datetime(2026, 12, 5, 0, 0, 0, tzinfo=timezone.utc)

    def _tick(self) -> str:
        self._clock += timedelta(seconds=1)
        return self._clock.isoformat()

    @staticmethod
    def _caller(request: httpx.Request):
        """(user_id, is_service_role) from the Authorization header.

        Bearer <token>: "test-service-key" is the service role
        (bypasses ownership, like real Supabase); any other token
        is the fake user id itself; no token is anonymous.
        """
        auth = request.headers.get("Authorization", "")
        token = auth[len("Bearer "):] if auth.startswith("Bearer ") else ""
        if token == "test-service-key":
            return None, True
        if not token:
            return None, False
        return token, False

    def handler(self, request: httpx.Request) -> httpx.Response:
        method = request.method
        path = request.url.path
        params = request.url.params
        self.calls.append((method, path))
        if self.fail_connect:
            raise httpx.ConnectError("fake unreachable", request=request)
        if self.fail:
            return httpx.Response(500, json={"message": "fake outage"})
        if path == "/auth/v1/user":
            return self._userinfo(request)
        if path == "/rest/v1/documents":
            return self._documents(method, params, request)
        if path == "/rest/v1/chunks":
            return self._chunks(params, request)
        if path == "/rest/v1/rpc/ingest_document":
            return self._ingest(request)
        if path == "/rest/v1/rpc/delete_document":
            return self._delete_document(request)
        if path == "/rest/v1/chat_sessions":
            return self._chat_sessions(method, params, request)
        if path == "/rest/v1/rpc/upsert_chat_session":
            return self._upsert_chat_session(request)
        if path == "/rest/v1/rpc/delete_chat_session":
            return self._delete_chat_session(request)
        if path == "/rest/v1/rpc/restore_chat_session":
            return self._restore_chat_session(request)
        if path == "/rest/v1/user_memories":
            return self._user_memories(method, params, request)
        if path == "/rest/v1/rpc/add_memory":
            return self._add_memory(request)
        if path == "/rest/v1/rpc/add_memory_typed":
            return self._add_memory_typed(request)
        if path == "/rest/v1/rpc/delete_memory":
            return self._delete_memory(request)
        if path == "/rest/v1/flashcards":
            return self._flashcards(method, params, request)
        if path == "/rest/v1/rpc/add_flashcards":
            return self._add_flashcards(request)
        if path == "/rest/v1/rpc/delete_flashcard":
            return self._delete_flashcard(request)
        if path == "/rest/v1/user_settings":
            return self._user_settings(method, params, request)
        if path == "/rest/v1/notebooks":
            return self._notebooks_table(method, params, request)
        if path == "/rest/v1/notebook_documents":
            return self._notebook_documents_table(method, params,
                                                  request)
        if path == "/rest/v1/rpc/set_memory_enabled":
            return self._set_memory_enabled(request)
        if path == "/rest/v1/rpc/create_notebook":
            return self._create_notebook(request)
        if path == "/rest/v1/rpc/rename_notebook":
            return self._rename_notebook(request)
        if path == "/rest/v1/rpc/delete_notebook":
            return self._delete_notebook(request)
        if path == "/rest/v1/rpc/add_notebook_document":
            return self._add_notebook_document(request)
        if path == "/rest/v1/rpc/remove_notebook_document":
            return self._remove_notebook_document(request)
        if path == "/rest/v1/rpc/list_notebooks":
            return self._list_notebooks(request)
        if path == "/rest/v1/rpc/list_notebook_documents":
            return self._list_notebook_documents(request)
        if path == "/rest/v1/rpc/create_share_link":
            return self._create_share_link(request)
        if path == "/rest/v1/rpc/get_share_link_by_notebook":
            return self._get_share_link_by_notebook(request)
        if path == "/rest/v1/rpc/get_share_link":
            return self._get_share_link(request)
        if path == "/rest/v1/rpc/delete_share_link":
            return self._delete_share_link(request)
        if path.startswith("/storage/v1/object/documind-uploads/"):
            name = unquote(path[len("/storage/v1/object/documind-uploads/"):])
            user, _service = self._caller(request)
            if user is not None and not name.startswith(user + "/"):
                return httpx.Response(
                    403, json={"message": "object outside own prefix"})
            if method == "PUT":
                self.objects[name] = (bytes(request.content),
                                      request.headers.get("Content-Type", ""))
                return httpx.Response(200, json={"Key": name})
            if method == "GET":
                # §97: opening a saved output downloads its
                # stored bytes — the verbatim text, not chunks.
                if name not in self.objects:
                    return httpx.Response(404, json={"message": "not found"})
                data, mime = self.objects[name]
                return httpx.Response(
                    200, content=data,
                    headers={"Content-Type": mime})
            if method == "DELETE":
                if name not in self.objects:
                    return httpx.Response(404, json={"message": "not found"})
                del self.objects[name]
                return httpx.Response(200, json={})
        return httpx.Response(404, json={"message": "unknown route"})

    def _userinfo(self, request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("Authorization", "")
        token = auth[len("Bearer "):] if auth.startswith("Bearer ") else ""
        if (not token or token in {"bad-token", "expired-token"}
                or token == "test-service-key"):
            return httpx.Response(401, json={"message": "invalid token"})
        return httpx.Response(
            200, json={"id": token, "email": f"{token}@example.com"})

    def _documents(self, method, params, request):
        user, _service = self._caller(request)
        if method == "GET":
            rows = [dict(r) for r in self.documents.values()]
            if user is not None:
                rows = [r for r in rows if r.get("user_id") == user]
            if params.get("deleted_at") == "is.null":
                rows = [r for r in rows if r.get("deleted_at") is None]
            if params.get("user_id", "").startswith("eq."):
                rows = [r for r in rows
                        if r.get("user_id") == params["user_id"][3:]]
            if params.get("doc_id", "").startswith("eq."):
                rows = [r for r in rows
                        if r["doc_id"] == params["doc_id"][3:]]
            if params.get("updated_at", "").startswith("gt."):
                since = params["updated_at"][3:]
                rows = [r for r in rows if r["updated_at"] > since]
            order = params.get("order", "")
            if order.startswith("updated_at.desc"):
                rows.sort(key=lambda r: r["updated_at"], reverse=True)
            elif order.startswith("updated_at"):
                rows.sort(key=lambda r: r["updated_at"])
            elif order.startswith("doc_id"):
                rows.sort(key=lambda r: r["doc_id"])
            rows = self._project(rows, params.get("select", "*"))
            offset = int(params.get("offset", 0))
            limit = int(params.get("limit", 1000))
            return httpx.Response(200, json=rows[offset:offset + limit])
        if method == "PATCH":
            # Faithful PostgREST semantics (decision-70 delete
            # fix): a PATCH updates EVERY row matching the query
            # filters, restricted by the caller's ownership (the
            # RLS simulation) — NOT just the caller's own
            # (user, doc_id) row. The old handler keyed on the
            # token user alone and ignored the user_id filter,
            # so it could not model a filter/RLS divergence at
            # all. A service-key PATCH with no user_id filter
            # updates every user's row with that doc_id — the
            # hazard the delete_document RPC removes (the app
            # never PATCHes anymore).
            body = json.loads(request.content or b"{}")
            if not params.get("doc_id", "").startswith("eq."):
                return httpx.Response(
                    400, json={"message": "doc_id filter required"})
            doc_id = params["doc_id"][3:]
            wanted_user = (params["user_id"][3:]
                           if params.get("user_id", "")
                           .startswith("eq.") else None)
            updated = []
            for (owner, did), row in list(self.documents.items()):
                if did != doc_id:
                    continue
                if wanted_user is not None and owner != wanted_user:
                    continue
                if user is not None and owner != user:
                    continue
                row.update(body)
                row["updated_at"] = self._tick()
                updated.append(dict(row))
            return httpx.Response(200, json=updated)
        return httpx.Response(405, json={"message": "method not allowed"})

    def _chunks(self, params, request):
        user, _service = self._caller(request)
        rows = [dict(r) for r in self.chunks.values()]
        if user is not None:
            rows = [r for r in rows if r.get("user_id") == user]
        if params.get("user_id", "").startswith("eq."):
            rows = [r for r in rows
                    if r.get("user_id") == params["user_id"][3:]]
        if params.get("doc_id", "").startswith("in.("):
            v = params["doc_id"]
            inner = v[4:-1] if v.endswith(")") else v[4:]
            # Strip the outer quotes first, then split on "," — the
            # first/last elements carry only one quote each, so
            # stripping a character off every element would eat
            # real filename characters.
            if inner.startswith('"') and inner.endswith('"'):
                inner = inner[1:-1]
            wanted = ([s.replace('""', '"')
                       for s in inner.split('","')] if inner else [])
            rows = [r for r in rows if r["doc_id"] in wanted]
        rows.sort(key=lambda r: (r["doc_id"], r["chunk_index"]))
        rows = self._project(rows, params.get("select", "*"))
        offset = int(params.get("offset", 0))
        limit = int(params.get("limit", 1000))
        return httpx.Response(200, json=rows[offset:offset + limit])

    @staticmethod
    def _project(rows, select):
        if select == "*":
            return rows
        cols = [c.strip() for c in select.split(",")]
        return [{c: r.get(c) for c in cols} for r in rows]

    def _delete_document(self, request):
        """The delete_document RPC (decision-70 delete fix).

        Mirrors the SQL in supabase_schema_70.sql §8: the
        caller must be the owner — a token whose user differs
        from p_user_id gets 403 "user mismatch", exactly like
        _ingest. The update touches ONLY the (p_user_id,
        p_doc_id) row and returns it; no row (empty list) when
        the caller does not own the doc. With no p_user_id
        (the service-role / anonymous path) only the ownerless
        row is touched."""
        user, _service = self._caller(request)
        body = json.loads(request.content or b"{}")
        p_doc_id = body.get("p_doc_id")
        p_user_id = body.get("p_user_id")
        if p_user_id is None:
            if user is not None:
                return httpx.Response(
                    403, json={"message": "delete_document: user mismatch"})
        elif user is not None and p_user_id != user:
            return httpx.Response(
                403, json={"message": "delete_document: user mismatch"})
        row = self.documents.get((p_user_id, p_doc_id))
        if row is None:
            return httpx.Response(200, json=[])
        now = self._tick()
        row["deleted_at"] = now
        row["updated_at"] = now
        # Decision 75 §3: a library-doc delete removes the doc
        # from every notebook that holds it. The real
        # delete_document RPC is a soft delete (UPDATE), so the
        # ON DELETE CASCADE never fires — the RPC itself deletes
        # the membership rows, and the fake mirrors that.
        for key in [k for k in self.notebook_documents
                    if k[1] == p_doc_id
                    and (p_user_id is None or
                         self.notebook_documents[k].get("user_id")
                         == p_user_id)]:
            del self.notebook_documents[key]
        return httpx.Response(200, json=[{
            "user_id": row["user_id"], "doc_id": row["doc_id"],
            "saved_name": row["saved_name"]}])

    # -- Decision 73: chat sessions ---------------------------------
    def _chat_sessions(self, method, params, request):
        if method != "GET":
            return httpx.Response(405, json={"message": "method not allowed"})
        user, _service = self._caller(request)
        rows = [dict(r) for r in self.chat_sessions.values()]
        if user is not None:
            rows = [r for r in rows if r.get("user_id") == user]
        if params.get("user_id", "").startswith("eq."):
            rows = [r for r in rows
                    if r.get("user_id") == params["user_id"][3:]]
        if params.get("session_id", "").startswith("eq."):
            rows = [r for r in rows
                    if r["session_id"] == params["session_id"][3:]]
        # §91: the store asks for deleted_at=is.null — a soft-
        # deleted row never lists. The Python filter is the
        # same defence in depth the store applies.
        if params.get("deleted_at") == "is.null":
            rows = [r for r in rows if not r.get("deleted_at")]
        rows.sort(key=lambda r: r["updated_at"], reverse=True)
        rows = self._project(rows, params.get("select", "*"))
        offset = int(params.get("offset", 0))
        limit = int(params.get("limit", 1000))
        return httpx.Response(200, json=rows[offset:offset + limit])

    def _upsert_chat_session(self, request):
        """The upsert_chat_session RPC (decision 73): the caller
        must be the owner — a token whose user differs from
        p_user_id gets 403, like _ingest. A void RPC answers
        204, like the real one."""
        user, _service = self._caller(request)
        body = json.loads(request.content or b"{}")
        p_user_id = body.get("p_user_id")
        if user is not None and p_user_id != user:
            return httpx.Response(
                403, json={"message": "upsert_chat_session: user mismatch"})
        session_id = body["p_session_id"]
        now = self._tick()
        old = self.chat_sessions.get((p_user_id, session_id), {})
        self.chat_sessions[(p_user_id, session_id)] = {
            "user_id": p_user_id, "session_id": session_id,
            "title": body.get("p_title", ""),
            "messages": body.get("p_messages", []),
            # Decision 75: the notebook_id round-trips (None for
            # a plain chat) so the client can open the notebook
            # view for a notebook thread.
            "notebook_id": body.get("p_notebook_id"),
            # Decision 84: the unified-mode label round-trips
            # (None for a pre-mode thread).
            "mode": body.get("p_mode"),
            # §91: the upsert clears deleted_at — the
            # restore-via-PUT contract: re-PUTting a deleted
            # chat brings it back.
            "deleted_at": None,
            "created_at": old.get("created_at", now),
            "updated_at": now}
        return httpx.Response(204)

    def _delete_chat_session(self, request):
        """The delete_chat_session RPC (§91, soft delete):
        mirrors _delete_document — 403 on a user mismatch,
        sets deleted_at on only the (p_user_id, p_session_id)
        row that is still live, returning it; empty list when
        the caller does not own the session or it is already
        deleted."""
        user, _service = self._caller(request)
        body = json.loads(request.content or b"{}")
        p_session_id = body.get("p_session_id")
        p_user_id = body.get("p_user_id")
        if p_user_id is None:
            if user is not None:
                return httpx.Response(
                    403, json={"message": "delete_chat_session: user mismatch"})
        elif user is not None and p_user_id != user:
            return httpx.Response(
                403, json={"message": "delete_chat_session: user mismatch"})
        # Mirrors the SQL: with no p_user_id (service role) the
        # id alone matches; with one, only that user's row — and
        # only while it is still live.
        deleted = []
        for key in [k for k in self.chat_sessions
                    if k[1] == p_session_id
                    and (p_user_id is None or k[0] == p_user_id)
                    and not self.chat_sessions[k].get("deleted_at")]:
            row = self.chat_sessions[key]
            row["deleted_at"] = self._tick()
            deleted.append({"user_id": row["user_id"],
                            "session_id": row["session_id"]})
        return httpx.Response(200, json=deleted)

    def _restore_chat_session(self, request):
        """The restore_chat_session RPC (§91): mirrors
        _delete_chat_session — 403 on a user mismatch, clears
        deleted_at on only the (p_user_id, p_session_id) row
        that is deleted and was deleted within the last 30
        days, returning it; empty list otherwise (not owned,
        never deleted, already active, or too old)."""
        user, _service = self._caller(request)
        body = json.loads(request.content or b"{}")
        p_session_id = body.get("p_session_id")
        p_user_id = body.get("p_user_id")
        if p_user_id is None:
            if user is not None:
                return httpx.Response(
                    403, json={"message": "restore_chat_session: user mismatch"})
        elif user is not None and p_user_id != user:
            return httpx.Response(
                403, json={"message": "restore_chat_session: user mismatch"})
        restored = []
        now = self._clock
        for key in [k for k in self.chat_sessions
                    if k[1] == p_session_id
                    and (p_user_id is None or k[0] == p_user_id)]:
            row = self.chat_sessions[key]
            deleted_at = row.get("deleted_at")
            if not deleted_at:
                continue
            when = datetime.fromisoformat(deleted_at)
            if (now - when).days > 30:
                continue
            row["deleted_at"] = None
            restored.append({"user_id": row["user_id"],
                             "session_id": row["session_id"]})
        return httpx.Response(200, json=restored)

    # -- Decision 74: memories ---------------------------------------
    def _user_memories(self, method, params, request):
        if method != "GET":
            return httpx.Response(405, json={"message": "method not allowed"})
        user, service = self._caller(request)
        role = ("service_role" if service else
                "authenticated" if user is not None else "anon")
        if role not in self.table_grants.get("user_memories", set()):
            return httpx.Response(
                403, json={"message": "permission denied for table "
                           "user_memories"})
        # Fix round 5: the live table predates the typed-column
        # migration — a SELECT naming memory_type / memory_key /
        # memory_value / confidence / is_active 42703s, exactly
        # like live PostgREST. The legacy columns still read.
        if self.legacy_memories:
            select = params.get("select", "*")
            if any(c in select for c in (
                    "memory_type", "memory_key", "memory_value",
                    "confidence", "is_active")):
                return httpx.Response(
                    400, json={"code": "42703",
                               "message": "column user_memories."
                                          "memory_type does not exist"})
        rows = [dict(r) for r in self.memories.values()]
        if user is not None:
            rows = [r for r in rows if r.get("user_id") == user]
        if params.get("user_id", "").startswith("eq."):
            rows = [r for r in rows
                    if r.get("user_id") == params["user_id"][3:]]
        # Fix round 6: the store asks for created_at.desc,id.desc
        # (the id tiebreak makes the order deterministic when
        # timestamps tie — live PostgREST's order for tied rows is
        # NOT stable, which is how a delete removed the wrong
        # memory). The fake honours the requested order: with the
        # tiebreak, ties sort by id descending; without it, ties
        # keep insertion order (one possible live outcome).
        # Recorded so tests can assert the tiebreak is requested.
        self.last_memories_order = params.get("order", "")
        if "id.desc" in self.last_memories_order:
            rows.sort(key=lambda r: (r["created_at"], r["id"]),
                      reverse=True)
        else:
            rows.sort(key=lambda r: r["created_at"], reverse=True)
        rows = self._project(rows, params.get("select", "*"))
        offset = int(params.get("offset", 0))
        limit = int(params.get("limit", 1000))
        return httpx.Response(200, json=rows[offset:offset + limit])

    def _add_memory(self, request):
        """The add_memory RPC (decision 74): 403 on a user
        mismatch; the 100-fact cap raises (500, like a real
        plpgsql RAISE); returns the inserted row."""
        user, _service = self._caller(request)
        body = json.loads(request.content or b"{}")
        p_user_id = body.get("p_user_id")
        if user is not None and p_user_id != user:
            return httpx.Response(
                403, json={"message": "add_memory: user mismatch"})
        count = sum(1 for r in self.memories.values()
                    if r.get("user_id") == p_user_id)
        if count >= 100:
            return httpx.Response(
                500, json={"message": "add_memory: memory limit "
                          "reached (100)"})
        self._memory_seq += 1
        mem_id = f"mem-{self._memory_seq:04d}"
        now = self._tick()
        self.memories[mem_id] = {
            "id": mem_id, "user_id": p_user_id,
            "content": body["p_content"], "created_at": now,
            "updated_at": now,
            "memory_type": "general", "memory_key": None,
            "memory_value": None, "confidence": None,
            "is_active": True}
        return httpx.Response(200, json=[{
            "id": mem_id, "content": body["p_content"],
            "created_at": now}])

    # -- Decision 74-memory-UI: typed memories + toggle -----------
    def _add_memory_typed(self, request):
        """The add_memory_typed RPC: like add_memory, plus the
        type/key/value/confidence columns — and a profile-key
        save supersedes the older active rows for that key
        (their is_active flips to false), so a name change never
        leaves two active names."""
        user, _service = self._caller(request)
        body = json.loads(request.content or b"{}")
        p_user_id = body.get("p_user_id")
        if user is not None and p_user_id != user:
            return httpx.Response(
                403, json={"message": "add_memory_typed: user mismatch"})
        key = body.get("p_memory_key")
        mtype = body.get("p_memory_type")
        if mtype == "profile" and key:
            for row in self.memories.values():
                if (row.get("user_id") == p_user_id
                        and row.get("memory_type") == "profile"
                        and row.get("memory_key") == key
                        and row.get("is_active", True)):
                    row["is_active"] = False
                    row["updated_at"] = self._tick()
        count = sum(1 for r in self.memories.values()
                    if r.get("user_id") == p_user_id
                    and r.get("is_active", True))
        if count >= 100:
            return httpx.Response(
                500, json={"message": "add_memory_typed: memory limit "
                          "reached (100)"})
        self._memory_seq += 1
        mem_id = f"mem-{self._memory_seq:04d}"
        now = self._tick()
        row = {
            "id": mem_id, "user_id": p_user_id,
            "content": body["p_content"], "created_at": now,
            "updated_at": now, "memory_type": mtype,
            "memory_key": key,
            "memory_value": body.get("p_memory_value"),
            "confidence": body.get("p_confidence"),
            "is_active": True}
        self.memories[mem_id] = row
        return httpx.Response(200, json=[dict(row)])

    def _user_settings(self, method, params, request):
        """The user_settings table (decision 74-memory-UI): GET
        only, scoped like the RLS policy — a caller reads only
        their own row; empty list when there is no row. Fix
        round 3: the role's GRANT is enforced, like PostgREST
        — a role with no grant on the table gets 403
        "permission denied for table user_settings" (the live
        memory-save 403: the request runs as `authenticated`,
        and the live grant for that role was missing)."""
        if method != "GET":
            return httpx.Response(405, json={"message": "method not allowed"})
        user, service = self._caller(request)
        role = ("service_role" if service else
                "authenticated" if user is not None else "anon")
        if role not in self.table_grants.get("user_settings", set()):
            return httpx.Response(
                403, json={"message": "permission denied for table "
                           "user_settings"})
        rows = [dict(r) for r in self.user_settings.values()]
        if user is not None:
            rows = [r for r in rows if r.get("user_id") == user]
        if params.get("user_id", "").startswith("eq."):
            rows = [r for r in rows
                    if r.get("user_id") == params["user_id"][3:]]
        rows = self._project(rows, params.get("select", "*"))
        return httpx.Response(200, json=rows)

    def _set_memory_enabled(self, request):
        """The set_memory_enabled RPC: upserts the caller's
        user_settings row; 403 on a user mismatch."""
        user, _service = self._caller(request)
        body = json.loads(request.content or b"{}")
        p_user_id = body.get("p_user_id")
        if user is not None and p_user_id != user:
            return httpx.Response(
                403, json={"message": "set_memory_enabled: user mismatch"})
        now = self._tick()
        row = {"user_id": p_user_id,
               "memory_enabled": bool(body.get("p_enabled", True)),
               "updated_at": now}
        self.user_settings[p_user_id] = row
        return httpx.Response(200, json=[dict(row)])

    def _delete_memory(self, request):
        """The delete_memory RPC (decision 74): mirrors
        _delete_document — 403 on a user mismatch, a real
        DELETE of only the caller's row, returning it; empty
        list when the caller does not own the memory."""
        user, _service = self._caller(request)
        body = json.loads(request.content or b"{}")
        p_id = body.get("p_id")
        p_user_id = body.get("p_user_id")
        if p_user_id is None:
            if user is not None:
                return httpx.Response(
                    403, json={"message": "delete_memory: user mismatch"})
        elif user is not None and p_user_id != user:
            return httpx.Response(
                403, json={"message": "delete_memory: user mismatch"})
        # Mirrors the SQL: with no p_user_id (service role) the
        # id alone matches; with one, only that user's row.
        row = self.memories.get(p_id)
        if row is None:
            return httpx.Response(200, json=[])
        if p_user_id is not None and row.get("user_id") != p_user_id:
            return httpx.Response(200, json=[])
        del self.memories[p_id]
        return httpx.Response(200, json=[{
            "id": row["id"], "user_id": row["user_id"]}])

    # -- Decision 78: flashcards ------------------------------------
    def _flashcards(self, method, params, request):
        """The flashcards table (decision 78): GET only, scoped
        like the RLS policy — a caller reads only their own
        cards for one notebook, newest first; empty list when
        there are none (or the notebook is not theirs)."""
        if method != "GET":
            return httpx.Response(405, json={"message": "method not allowed"})
        user, _service = self._caller(request)
        rows = [dict(r) for r in self.flashcards.values()]
        if user is not None:
            rows = [r for r in rows if r.get("user_id") == user]
        if params.get("user_id", "").startswith("eq."):
            rows = [r for r in rows
                    if r.get("user_id") == params["user_id"][3:]]
        if params.get("notebook_id", "").startswith("eq."):
            rows = [r for r in rows
                    if r.get("notebook_id") == params["notebook_id"][3:]]
        rows.sort(key=lambda r: r["created_at"], reverse=True)
        rows = self._project(rows, params.get("select", "*"))
        offset = int(params.get("offset", 0))
        limit = int(params.get("limit", 1000))
        return httpx.Response(200, json=rows[offset:offset + limit])

    def _add_flashcards(self, request):
        """The add_flashcards RPC (decision 78): 403 on a user
        mismatch; 500 'unknown notebook' when the notebook is
        not the caller's (the real RPC raises); inserts one row
        per card with a uuid id, like gen_random_uuid(), and
        returns the inserted rows."""
        user, _service = self._caller(request)
        body = json.loads(request.content or b"{}")
        p_user_id = body.get("p_user_id")
        if user is not None and p_user_id != user:
            return httpx.Response(
                403, json={"message": "add_flashcards: user mismatch"})
        p_notebook_id = body.get("p_notebook_id")
        nb = self.notebooks.get(p_notebook_id)
        if nb is None or nb.get("user_id") != p_user_id:
            return httpx.Response(
                500, json={"message": "add_flashcards: unknown notebook"})
        out = []
        for card in body.get("p_cards", []):
            self._flashcard_seq += 1
            card_id = str(uuid.uuid4())
            now = self._tick()
            row = {"id": card_id, "user_id": p_user_id,
                   "notebook_id": p_notebook_id,
                   "question": card.get("question"),
                   "answer": card.get("answer"),
                   "created_at": now}
            self.flashcards[card_id] = row
            out.append(dict(row))
        return httpx.Response(200, json=out)

    def _delete_flashcard(self, request):
        """The delete_flashcard RPC (decision 78): mirrors
        _delete_memory — 403 on a user mismatch, a real DELETE
        of only the caller's row, returning it; empty list when
        the caller does not own the card."""
        user, _service = self._caller(request)
        body = json.loads(request.content or b"{}")
        p_id = body.get("p_id")
        p_user_id = body.get("p_user_id")
        if p_user_id is None:
            if user is not None:
                return httpx.Response(
                    403, json={"message": "delete_flashcard: user mismatch"})
        elif user is not None and p_user_id != user:
            return httpx.Response(
                403, json={"message": "delete_flashcard: user mismatch"})
        # Mirrors the SQL: with no p_user_id (service role) the
        # id alone matches; with one, only that user's row.
        row = self.flashcards.get(p_id)
        if row is None:
            return httpx.Response(200, json=[])
        if p_user_id is not None and row.get("user_id") != p_user_id:
            return httpx.Response(200, json=[])
        del self.flashcards[p_id]
        return httpx.Response(200, json=[{
            "id": row["id"], "user_id": row["user_id"]}])

    # -- Decision 75: notebooks -------------------------------------
    def _notebook_owner(self, request, body):
        """(user_id, notebook row) for the caller's RPC, or the
        403/empty answer the SQL gives: a token whose user
        differs from p_user_id gets 403; a signed-in caller
        passing no p_user_id is rejected; a notebook the caller
        does not own reads as absent (None row)."""
        user, _service = self._caller(request)
        p_user_id = body.get("p_user_id")
        if p_user_id is None:
            if user is not None:
                return None, httpx.Response(
                    403, json={"message": "notebook: user mismatch"})
        elif user is not None and p_user_id != user:
            return None, httpx.Response(
                403, json={"message": "notebook: user mismatch"})
        nb_id = body.get("p_id") or body.get("p_notebook_id")
        row = self.notebooks.get(nb_id) if nb_id else None
        if nb_id and (row is None or row.get("user_id") != p_user_id):
            return (p_user_id, None), None
        return (p_user_id, row), None

    def _create_notebook(self, request):
        """The create_notebook RPC (decision 75): 403 on a user
        mismatch; returns the inserted row."""
        user, _service = self._caller(request)
        body = json.loads(request.content or b"{}")
        p_user_id = body.get("p_user_id")
        if user is not None and p_user_id != user:
            return httpx.Response(
                403, json={"message": "create_notebook: user mismatch"})
        self._notebook_seq += 1
        nb_id = f"nb-{self._notebook_seq:04d}"
        now = self._tick()
        self.notebooks[nb_id] = {
            "id": nb_id, "user_id": p_user_id,
            "title": body["p_title"], "created_at": now,
            "updated_at": now}
        return httpx.Response(200, json=[{
            "id": nb_id, "title": body["p_title"],
            "created_at": now, "updated_at": now}])

    def _rename_notebook(self, request):
        """The rename_notebook RPC: 403 on a user mismatch;
        empty list when the caller does not own the notebook."""
        body = json.loads(request.content or b"{}")
        (owner_row, err) = self._notebook_owner(request, body)
        if err is not None:
            return err
        p_user_id, row = owner_row
        if row is None:
            return httpx.Response(200, json=[])
        now = self._tick()
        row["title"] = body["p_title"]
        row["updated_at"] = now
        return httpx.Response(200, json=[{
            "id": row["id"], "title": row["title"],
            "updated_at": now}])

    def _delete_notebook(self, request):
        """The delete_notebook RPC: 403 on a user mismatch;
        empty list when not owned; the membership rows cascade
        (library documents are untouched)."""
        body = json.loads(request.content or b"{}")
        (owner_row, err) = self._notebook_owner(request, body)
        if err is not None:
            return err
        p_user_id, row = owner_row
        if row is None:
            return httpx.Response(200, json=[])
        nb_id = row["id"]
        del self.notebooks[nb_id]
        for key in [k for k in self.notebook_documents
                    if k[0] == nb_id]:
            del self.notebook_documents[key]
        return httpx.Response(200, json=[{"id": nb_id}])

    def _add_notebook_document(self, request):
        """The add_notebook_document RPC: 403 on a user
        mismatch; empty list when the notebook or the document
        is not the caller's; 500 'notebook full' at the 50-doc
        cap and 'already in notebook' on a duplicate, like a
        real plpgsql RAISE."""
        body = json.loads(request.content or b"{}")
        (owner_row, err) = self._notebook_owner(request, body)
        if err is not None:
            return err
        p_user_id, row = owner_row
        if row is None:
            return httpx.Response(200, json=[])
        doc_id = body["p_doc_id"]
        if (p_user_id, doc_id) not in self.documents:
            return httpx.Response(200, json=[])
        nb_id = row["id"]
        if (nb_id, doc_id) in self.notebook_documents:
            return httpx.Response(
                500, json={"message": "add_notebook_document: "
                          "already in notebook"})
        count = sum(1 for k in self.notebook_documents if k[0] == nb_id)
        if count >= 50:
            return httpx.Response(
                500, json={"message": "add_notebook_document: "
                          "notebook full"})
        now = self._tick()
        self.notebook_documents[(nb_id, doc_id)] = {
            "notebook_id": nb_id, "doc_id": doc_id,
            "user_id": p_user_id, "added_at": now}
        return httpx.Response(200, json=[{
            "notebook_id": nb_id, "doc_id": doc_id,
            "added_at": now}])

    def _remove_notebook_document(self, request):
        """The remove_notebook_document RPC: 403 on a user
        mismatch; empty list when not owned / not present."""
        body = json.loads(request.content or b"{}")
        (owner_row, err) = self._notebook_owner(request, body)
        if err is not None:
            return err
        p_user_id, row = owner_row
        if row is None:
            return httpx.Response(200, json=[])
        nb_id = row["id"]
        doc_id = body["p_doc_id"]
        key = (nb_id, doc_id)
        if key not in self.notebook_documents:
            return httpx.Response(200, json=[])
        del self.notebook_documents[key]
        return httpx.Response(200, json=[{
            "notebook_id": nb_id, "doc_id": doc_id}])

    def _notebooks_table(self, method, params, request):
        """The notebooks table (fix round 3): direct GET for the
        public share path — a service-key read sees any row the
        query filters name (RLS bypassed, like the real
        service_role); a user token reads only their own rows."""
        if method != "GET":
            return httpx.Response(405, json={"message": "method not allowed"})
        user, _service = self._caller(request)
        rows = [dict(r) for r in self.notebooks.values()]
        if user is not None:
            rows = [r for r in rows if r.get("user_id") == user]
        if params.get("id", "").startswith("eq."):
            rows = [r for r in rows if r["id"] == params["id"][3:]]
        if params.get("user_id", "").startswith("eq."):
            rows = [r for r in rows
                    if r.get("user_id") == params["user_id"][3:]]
        rows = self._project(rows, params.get("select", "*"))
        offset = int(params.get("offset", 0))
        limit = int(params.get("limit", 1000))
        return httpx.Response(200, json=rows[offset:offset + limit])

    def _notebook_documents_table(self, method, params, request):
        """The notebook_documents table (fix round 3): direct
        GET for the public share path; same scoping as
        _notebooks_table, in add order."""
        if method != "GET":
            return httpx.Response(405, json={"message": "method not allowed"})
        user, _service = self._caller(request)
        rows = [dict(v) for v in self.notebook_documents.values()]
        if user is not None:
            rows = [r for r in rows if r.get("user_id") == user]
        if params.get("notebook_id", "").startswith("eq."):
            rows = [r for r in rows
                    if r.get("notebook_id") == params["notebook_id"][3:]]
        if params.get("user_id", "").startswith("eq."):
            rows = [r for r in rows
                    if r.get("user_id") == params["user_id"][3:]]
        if params.get("order", "").startswith("added_at"):
            rows.sort(key=lambda r: r["added_at"])
        rows = self._project(rows, params.get("select", "*"))
        offset = int(params.get("offset", 0))
        limit = int(params.get("limit", 1000))
        return httpx.Response(200, json=rows[offset:offset + limit])

    def _list_notebooks(self, request):
        """The list_notebooks RPC: the caller's notebooks,
        newest first, with doc counts; 403 on a user mismatch.
        Fix round 3: the real RPC raises 'user mismatch' when
        auth.uid() is NULL (a service-key call) and p_user_id
        is set — the public share path hit exactly this live
        (HTTP 400), while the fake used to answer the call, so
        the bug escaped the tests. Modelled here as a 400."""
        user, service = self._caller(request)
        body = json.loads(request.content or b"{}")
        p_user_id = body.get("p_user_id")
        if service and p_user_id is not None:
            return httpx.Response(
                400, json={"message": "list_notebooks: user mismatch"})
        if user is not None and p_user_id != user:
            return httpx.Response(
                403, json={"message": "list_notebooks: user mismatch"})
        rows = [dict(r) for r in self.notebooks.values()
                if r.get("user_id") == p_user_id]
        rows.sort(key=lambda r: r["updated_at"], reverse=True)
        return httpx.Response(200, json=[{
            "id": r["id"], "title": r["title"],
            "doc_count": sum(
                1 for k in self.notebook_documents if k[0] == r["id"]),
            "updated_at": r["updated_at"]} for r in rows])

    def _list_notebook_documents(self, request):
        """The list_notebook_documents RPC: the doc_ids in a
        notebook, in add order; empty when the notebook is empty
        OR not owned — the caller checks ownership separately.
        Fix round 3: same service-key guard as
        _list_notebooks (auth.uid() NULL + p_user_id set is a
        'user mismatch' in the real RPC)."""
        user, service = self._caller(request)
        body = json.loads(request.content or b"{}")
        if service and body.get("p_user_id") is not None:
            return httpx.Response(
                400, json={"message": "list_notebook_documents: "
                           "user mismatch"})
        (owner_row, err) = self._notebook_owner(request, body)
        if err is not None:
            return err
        p_user_id, row = owner_row
        if row is None:
            return httpx.Response(200, json=[])
        nb_id = row["id"]
        docs = sorted(
            (v for k, v in self.notebook_documents.items()
             if k[0] == nb_id),
            key=lambda v: v["added_at"])
        return httpx.Response(200, json=[{"doc_id": v["doc_id"]}
                                         for v in docs])

    # -- Decision 80: share links -----------------------------------
    def _share_row(self, row):
        """The public shape of a share_links row (the same keys
        the real RPCs return)."""
        return {"token": row["token"], "user_id": row["user_id"],
                "notebook_id": row["notebook_id"],
                "created_at": row["created_at"]}

    def _create_share_link(self, request):
        """The create_share_link RPC: 403 on a user mismatch;
        500 'unknown notebook' when the notebook is not the
        caller's; one link per notebook — creating twice
        returns the existing row (the SQL's ON CONFLICT DO
        NOTHING + select)."""
        body = json.loads(request.content or b"{}")
        (owner_row, err) = self._notebook_owner(request, body)
        if err is not None:
            return err
        p_user_id, row = owner_row
        if row is None:
            return httpx.Response(
                500, json={"message": "create_share_link: "
                          "unknown notebook"})
        nb_id = row["id"]
        existing = next(
            (r for r in self.share_links.values()
             if r["notebook_id"] == nb_id
             and r["user_id"] == p_user_id), None)
        if existing is not None:
            return httpx.Response(200, json=[self._share_row(existing)])
        now = self._tick()
        link = {"token": body["p_token"], "user_id": p_user_id,
                "notebook_id": nb_id, "created_at": now}
        self.share_links[link["token"]] = link
        return httpx.Response(200, json=[self._share_row(link)])

    def _get_share_link_by_notebook(self, request):
        """The get_share_link_by_notebook RPC: 403 on a user
        mismatch; the row, or an empty list when there is no
        link (or the notebook is not the caller's)."""
        body = json.loads(request.content or b"{}")
        (owner_row, err) = self._notebook_owner(request, body)
        if err is not None:
            return err
        p_user_id, row = owner_row
        if row is None:
            return httpx.Response(200, json=[])
        link = next(
            (r for r in self.share_links.values()
             if r["notebook_id"] == row["id"]
             and r["user_id"] == p_user_id), None)
        if link is None:
            return httpx.Response(200, json=[])
        return httpx.Response(200, json=[self._share_row(link)])

    def _get_share_link(self, request):
        """The get_share_link RPC (PUBLIC): no auth check — the
        token is the credential. The row it names, or an empty
        list for an unknown / revoked token."""
        body = json.loads(request.content or b"{}")
        link = self.share_links.get(body.get("p_token"))
        if link is None:
            return httpx.Response(200, json=[])
        return httpx.Response(200, json=[self._share_row(link)])

    def _delete_share_link(self, request):
        """The delete_share_link RPC: 403 on a user mismatch;
        the deleted row, or an empty list when there is no link
        (or the notebook is not the caller's)."""
        body = json.loads(request.content or b"{}")
        (owner_row, err) = self._notebook_owner(request, body)
        if err is not None:
            return err
        p_user_id, row = owner_row
        if row is None:
            return httpx.Response(200, json=[])
        link = next(
            (r for r in self.share_links.values()
             if r["notebook_id"] == row["id"]
             and r["user_id"] == p_user_id), None)
        if link is None:
            return httpx.Response(200, json=[])
        del self.share_links[link["token"]]
        return httpx.Response(200, json=[self._share_row(link)])

    def _ingest(self, request):
        user, _service = self._caller(request)
        body = json.loads(request.content or b"{}")
        p_user_id = body.get("p_user_id")
        if user is not None and p_user_id != user:
            # RLS simulation: the RPC raises on a user mismatch.
            return httpx.Response(
                403, json={"message": "ingest_document: user mismatch"})
        doc_id = body["p_doc_id"]
        now = self._tick()
        self.chunks = {k: r for k, r in self.chunks.items()
                       if not (r["doc_id"] == doc_id
                               and r.get("user_id") == p_user_id)}
        # Uniqueness, like the real DB after the decision-70 fix:
        # UNIQUE (user_id, doc_id, chunk_index). The decision-69
        # unique (doc_id, chunk_index) had no owner in its key,
        # so two users with the same filename collided on it —
        # live failure 2026-12-05 (HTTP 409). The fake must
        # enforce the same constraint the real DB enforces, or
        # that bug class ships untested again. A violation is a
        # 409, exactly as PostgREST reports it.
        seen = {(r.get("user_id"), r["doc_id"], r["chunk_index"])
                for r in self.chunks.values()}
        for c in body["p_chunks"]:
            key = (p_user_id, doc_id, c["i"])
            if key in seen:
                return httpx.Response(
                    409, json={"message": "duplicate key value violates "
                              "unique constraint "
                              "\"chunks_user_doc_chunk_idx\""})
            seen.add(key)
        old = self.documents.get((p_user_id, doc_id), {})
        self.documents[(p_user_id, doc_id)] = {
            "user_id": p_user_id,
            "doc_id": doc_id, "saved_name": body["p_saved_name"],
            "original_name": body["p_original_name"],
            "mime": body["p_mime"], "size_bytes": body["p_size_bytes"],
            "chunk_count": len(body["p_chunks"]),
            "created_at": old.get("created_at", now),
            "updated_at": now, "deleted_at": None}
        for c in body["p_chunks"]:
            cid = f"{doc_id}#c{c['i']}"
            self.chunks[(p_user_id, cid)] = {
                "user_id": p_user_id, "chunk_id": cid, "doc_id": doc_id,
                "chunk_index": c["i"], "text": c["t"]}
        return httpx.Response(204)


def _store_with_fake(fake: FakeSupabase) -> SupabaseStore:
    transport = httpx.MockTransport(fake.handler)
    http_client = httpx.Client(transport=transport,
                               base_url="https://fake.supabase.co")
    return SupabaseStore(url="https://fake.supabase.co",
                         service_key="test-service-key",
                         anon_key="test-anon-key",
                         client=http_client)


@pytest.fixture
def sb_env(monkeypatch):
    """Fresh fake Supabase + enabled store wired into the app.

    Clears the module-level store/history/loaded-files before and
    after, so Supabase tests never leak into (or from) the
    memory-only tests.
    """
    fake = FakeSupabase()
    sb = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb)
    qa_app.store.clear()
    qa_app._history.clear()
    qa_app._loaded_files.clear()
    qa_app.stores.clear()
    qa_app._histories.clear()
    qa_app._loaded_files_by_user.clear()
    yield fake, sb
    qa_app.store.clear()
    qa_app._history.clear()
    qa_app._loaded_files.clear()
    qa_app.stores.clear()
    qa_app._histories.clear()
    qa_app._loaded_files_by_user.clear()


# --- 1. Config -------------------------------------------------------


def test_supabase_disabled_without_real_config(monkeypatch):
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    assert not SupabaseStore().enabled()
    monkeypatch.setenv("SUPABASE_URL", "https://abc.supabase.co")
    assert not SupabaseStore().enabled()  # key missing
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY",
                       "your_service_role_key_here")
    assert not SupabaseStore().enabled()  # placeholder key
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-service-key")
    assert SupabaseStore().enabled()
    monkeypatch.setenv("SUPABASE_URL", "https://your-project.supabase.co")
    assert not SupabaseStore().enabled()  # placeholder URL


# --- 2. Upload write-through ------------------------------------------


def test_upload_writes_through_to_supabase(sb_env):
    fake, _sb = sb_env
    r = client.post("/qa/upload", files=[
        ("files", ("leave-note.txt", LEAVE_TEXT.encode(), "text/plain"))])
    assert r.status_code == 200, r.text
    body = r.json()
    saved_name = body["saved_files"][0]
    assert re.fullmatch(r"\d{8}_leave-note\.txt", saved_name), saved_name
    # Nothing saved locally on the Supabase path.
    assert not (qa_app.UPLOADS_DIR / saved_name).exists()
    # Storage PUT got the exact bytes under the saved name.
    assert saved_name in fake.objects
    assert fake.objects[saved_name][0] == LEAVE_TEXT.encode()
    # The RPC got the exact chunk rows chunk_text() produces.
    row = fake.documents["leave-note.txt"]
    assert row["saved_name"] == saved_name
    assert row["original_name"] == "leave-note.txt"
    expected = chunk_text(LEAVE_TEXT, doc_id="leave-note.txt")
    stored = sorted((c for c in fake.chunks.values()
                     if c["doc_id"] == "leave-note.txt"),
                    key=lambda c: c["chunk_index"])
    assert [c["text"] for c in stored] == [c.text for c in expected]
    assert [c["chunk_id"] for c in stored] == [c.id for c in expected]
    # Memory indexed too.
    assert [d for d in client.get("/qa/documents").json()["documents"]
            if d["doc_id"] == "leave-note.txt"]


# --- 3. Scoring identity (the proof) ----------------------------------


def _baseline_store() -> VectorStore:
    store = VectorStore()
    for p in sorted(SAMPLES.glob("*.txt")):
        for chunk in chunk_text(p.read_text(encoding="utf-8"), doc_id=p.name):
            store.add(chunk.id, chunk.doc_id, chunk.text)
    return store


def _supabase_loaded_store(fake: FakeSupabase) -> VectorStore:
    sb = _store_with_fake(fake)
    for p in sorted(SAMPLES.glob("*.txt")):
        text = p.read_text(encoding="utf-8")
        chunks = chunk_text(text, doc_id=p.name)
        sb.put_object(f"00000001_{p.name}", text.encode(), "text/plain")
        sb.ingest(p.name, f"00000001_{p.name}", p.name, "text/plain",
                  len(text.encode()),
                  [{"i": i, "t": c.text} for i, c in enumerate(chunks)])
    store = VectorStore()
    sb.load_all(store, set())
    return store


def test_scoring_identical_between_supabase_and_memory(sb_env):
    fake, _sb = sb_env
    memory = _baseline_store()
    loaded = _supabase_loaded_store(fake)
    questions = [
        "How many days of annual leave do employees get?",
        "كم عدد أيام الإجازة السنوية التي يحصل عليها الموظفون؟",
        "What is the weather in Cairo tomorrow?",
    ]
    for q in questions:
        a = [(r["chunk_id"], round(r["combined_score"], 6))
             for r in retrieve(memory, q, top_k=5)]
        b = [(r["chunk_id"], round(r["combined_score"], 6))
             for r in retrieve(loaded, q, top_k=5)]
        assert a == b, q
    # The abstaining question scores below threshold in both.
    assert retrieve(loaded, questions[2], top_k=5)[0]["combined_score"] < 0.12


# --- 4. Startup load ---------------------------------------------------


def test_startup_load_rebuilds_from_supabase_only(sb_env, monkeypatch,
                                                  tmp_path):
    fake, sb = sb_env
    # Pre-populate Supabase directly (as if another instance uploaded).
    sb.ingest("leave-note.txt", "12345678_leave-note.txt", "leave-note.txt",
              "text/plain", len(LEAVE_TEXT),
              [{"i": 0, "t": LEAVE_TEXT}])
    # A disk file exists too — it must be IGNORED when Supabase is on.
    monkeypatch.setattr("problem1_rag.app.UPLOADS_DIR", tmp_path)
    (tmp_path / "99999999_disk-only.txt").write_text(MANUAL_TEXT)
    result = qa_app.load_saved_uploads()
    assert result["files_loaded"] == 1, result
    assert result["files_skipped"] == []
    assert result["chunks_indexed"] == 1
    assert result["total_chunks"] == 1
    assert [d["doc_id"] for d in qa_app.store.documents()] == ["leave-note.txt"]
    r = client.post("/qa/ask", json={
        "question": "How many days of annual leave do employees get?"})
    assert r.status_code == 200, r.text
    assert not r.json()["abstained"]


# --- 5. Cross-instance sync --------------------------------------------


def test_cross_instance_sync_via_ask(sb_env):
    fake, sb = sb_env
    r = client.post("/qa/upload", files=[
        ("files", ("leave-note.txt", LEAVE_TEXT.encode(), "text/plain"))])
    assert r.status_code == 200, r.text
    # Instance B: a fresh in-memory store, same Supabase.
    qa_app.store.clear()
    qa_app._history.clear()
    qa_app._loaded_files.clear()
    sb._watermark = None
    sb._watermark_dt = None
    assert qa_app.store.documents() == []
    # One /qa/documents call (sync) makes the document visible.
    body = client.get("/qa/documents").json()
    assert [d for d in body["documents"]
            if d["doc_id"] == "leave-note.txt"], body
    # A second sync is only the watermark query — no chunk fetch.
    chunk_calls_before = [c for c in fake.calls if c[1] == "/rest/v1/chunks"]
    client.get("/qa/documents")
    chunk_calls_after = [c for c in fake.calls if c[1] == "/rest/v1/chunks"]
    assert chunk_calls_after == chunk_calls_before


# --- 6. Delete propagates ----------------------------------------------


def test_delete_propagates_to_other_instances(sb_env):
    fake, sb = sb_env
    r = client.post("/qa/upload", files=[
        ("files", ("leave-note.txt", LEAVE_TEXT.encode(), "text/plain")),
        ("files", ("manual-note.txt", MANUAL_TEXT.encode(), "text/plain"))])
    assert r.status_code == 200, r.text
    saved = [s for s in r.json()["saved_files"]
             if s.endswith("_leave-note.txt")][0]
    # Instance B syncs and sees both docs.
    store_b = VectorStore()
    loaded_b: set[str] = set()
    sb_b = _store_with_fake(fake)
    sb_b.sync(store_b, loaded_b)
    assert {d["doc_id"] for d in store_b.documents()} == {
        "leave-note.txt", "manual-note.txt"}
    # Delete in A.
    r = client.delete("/qa/documents/leave-note.txt")
    assert r.status_code == 200, r.text
    assert r.json()["chunks_removed"] > 0
    assert saved not in fake.objects  # Storage DELETE was called
    assert fake.documents["leave-note.txt"]["deleted_at"] is not None
    assert not [d for d in client.get("/qa/documents").json()["documents"]
                if d["doc_id"] == "leave-note.txt"]
    # B's next sync removes it; a fresh load never resurrects it.
    sb_b.sync(store_b, loaded_b)
    assert {d["doc_id"] for d in store_b.documents()} == {"manual-note.txt"}
    store_c = VectorStore()
    sb_c = _store_with_fake(fake)
    sb_c.load_all(store_c, set())
    assert {d["doc_id"] for d in store_c.documents()} == {"manual-note.txt"}


# --- 7. Supabase down ---------------------------------------------------


def test_supabase_down_fails_closed_on_writes_and_open_on_reads(sb_env):
    fake, sb = sb_env
    # Upload while healthy so memory has something to answer from.
    r = client.post("/qa/upload", files=[
        ("files", ("leave-note.txt", LEAVE_TEXT.encode(), "text/plain"))])
    assert r.status_code == 200, r.text
    assert len(qa_app.store) > 0
    fake.fail = True
    # Upload -> 502, nothing indexed, no rows written.
    before = len(qa_app.store)
    r = client.post("/qa/upload", files=[
        ("files", ("other-note.txt", MANUAL_TEXT.encode(), "text/plain"))])
    assert r.status_code == 502, r.text
    assert len(qa_app.store) == before
    assert "other-note.txt" not in fake.documents
    assert not [d for d in client.get("/qa/documents").json()["documents"]
                if d["doc_id"] == "other-note.txt"]
    # Ask still answers from memory (fail-open).
    r = client.post("/qa/ask", json={
        "question": "How many days of annual leave do employees get?"})
    assert r.status_code == 200, r.text
    assert not r.json()["abstained"]
    # Delete -> 502, memory untouched.
    r = client.delete("/qa/documents/leave-note.txt")
    assert r.status_code == 502, r.text
    assert [d for d in qa_app.store.documents()
            if d["doc_id"] == "leave-note.txt"]


# --- 8. Pagination ------------------------------------------------------


def test_pagination_loads_more_than_1000_chunks(sb_env):
    fake, sb = sb_env
    sentences = [f"Sentence number {i} about annual leave and working days."
                 for i in range(6000)]
    text = " ".join(sentences)
    chunks = chunk_text(text, doc_id="big-doc.txt", size=200, overlap=20)
    assert len(chunks) > 1000, len(chunks)
    sb.ingest("big-doc.txt", "12345678_big-doc.txt", "big-doc.txt",
              "text/plain", len(text.encode()),
              [{"i": i, "t": c.text} for i, c in enumerate(chunks)])
    store = VectorStore()
    sb2 = _store_with_fake(fake)
    result = sb2.load_all(store, set())
    assert result["chunks_indexed"] == len(chunks), result
    assert len(store) == len(chunks)
    assert store.documents() == [{"doc_id": "big-doc.txt",
                                  "chunks": len(chunks)}]
    # The fake served more than one 500-row page.
    chunk_calls = [c for c in fake.calls if c[1] == "/rest/v1/chunks"]
    assert len(chunk_calls) >= 3, chunk_calls
    # The last chunk round-trips exactly.
    assert store.search("Sentence number 5999", top_k=1)


# --- 9. Stable identity ---------------------------------------------------


def test_stable_identity_across_restart(sb_env):
    fake, sb = sb_env
    r = client.post("/qa/upload", files=[
        ("files", ("leave-policy.txt", LEAVE_TEXT.encode(), "text/plain"))])
    assert r.status_code == 200, r.text
    saved_name = r.json()["saved_files"][0]
    assert saved_name != "leave-policy.txt"  # it has the random prefix
    assert [d["doc_id"] for d in
            client.get("/qa/documents").json()["documents"]] == ["leave-policy.txt"]
    # Simulate a restart: empty memory, fresh watermark, reload.
    qa_app.store.clear()
    qa_app._history.clear()
    qa_app._loaded_files.clear()
    sb._watermark = None
    sb._watermark_dt = None
    result = qa_app.load_saved_uploads()
    assert result["files_loaded"] == 1, result
    docs = client.get("/qa/documents").json()["documents"]
    assert [d["doc_id"] for d in docs] == ["leave-policy.txt"], docs


# --- 10. No leak ----------------------------------------------------------


def test_no_key_leaks(sb_env):
    fake, sb = sb_env
    # The module never logs the key or an Authorization header.
    source = (Path(__file__).resolve().parents[2] / "src" / "problem1_rag"
              / "supabase_store.py").read_text()
    assert source.count("Authorization") == 1  # only the header builder
    for line in source.splitlines():
        if "logger." in line:
            assert "Authorization" not in line
            assert "_key" not in line
            assert "headers" not in line.lower()
    # .env.example carries placeholders only.
    env_example = (Path(__file__).resolve().parents[2]
                   / ".env.example").read_text()
    for line in env_example.splitlines():
        if "SUPABASE" in line and "=" in line \
                and not line.strip().startswith("#"):
            raise AssertionError(
                f"uncommented Supabase line in .env.example: {line}")
    assert "your_supabase_service_role_key_here" in env_example
    assert "your_supabase_anon_key_here" in env_example
    # A Supabase error message never contains the key.
    fake.fail = True
    with pytest.raises(SupabaseError) as exc:
        sb.put_object("x.txt", b"x", "text/plain")
    assert "test-service-key" not in str(exc.value)


# --- 11. Fake enforces the user-scoped chunk uniqueness ----------


def test_fake_rejects_duplicate_chunk_index_with_409(sb_env):
    """The fake enforces UNIQUE (user_id, doc_id, chunk_index)
    like the real DB after the decision-70 fix. A batch with a
    repeated chunk index is a 409, exactly as PostgREST reports
    it — and nothing is written. Without this enforcement the
    fake lets through the exact ingest the live DB rejected on
    2026-12-05, so the bug class would ship untested again."""
    fake, sb = sb_env
    with pytest.raises(SupabaseError) as exc:
        sb.ingest("dup.txt", "12345678_dup.txt", "dup.txt",
                  "text/plain", 10,
                  [{"i": 0, "t": "first"}, {"i": 0, "t": "second"}])
    assert exc.value.status_code == 409
    assert "chunks_user_doc_chunk_idx" in str(exc.value)
    assert "dup.txt" not in fake.documents
    assert not [c for c in fake.chunks.values()
                if c["doc_id"] == "dup.txt"]


# --- 12. Delete RPC is user-scoped (decision-70 delete fix) -------


def _seed_two_users_same_filename(sb):
    sb.ingest("notes.txt", "11111111_notes.txt", "notes.txt",
              "text/plain", 10, [{"i": 0, "t": "A text"}],
              "user-a", "user-a")
    sb.ingest("notes.txt", "22222222_notes.txt", "notes.txt",
              "text/plain", 10, [{"i": 0, "t": "B text"}],
              "user-b", "user-b")
    sb.put_object("11111111_notes.txt", b"A", "text/plain",
                  "user-a", "user-a")
    sb.put_object("22222222_notes.txt", b"B", "text/plain",
                  "user-b", "user-b")


def test_delete_document_rpc_is_user_scoped(sb_env):
    """The delete_document RPC touches ONLY the caller's row:
    B deleting notes.txt soft-deletes B's row and leaves A's
    row (and A's Storage object) untouched. A token/user
    mismatch is a 403, and a doc the caller does not own
    returns None (the handler's 404 path). On the pre-fix
    tree this fails: there is no delete_document RPC, only
    the PATCH — the client raises SupabaseError (404)."""
    fake, sb = sb_env
    _seed_two_users_same_filename(sb)
    row = sb.delete_document("notes.txt", "user-b", "user-b")
    assert row is not None
    assert row["doc_id"] == "notes.txt"
    assert row["user_id"] == "user-b"
    assert row["saved_name"] == "22222222_notes.txt"
    assert fake.documents[("user-b", "notes.txt")]["deleted_at"] is not None
    assert fake.documents[("user-a", "notes.txt")]["deleted_at"] is None
    assert "user-a/11111111_notes.txt" in fake.objects
    assert "user-b/22222222_notes.txt" in fake.objects
    # A doc the caller does not own returns None.
    assert sb.delete_document("other.txt", "user-a", "user-a") is None
    # A token for another user than p_user_id is a 403.
    with pytest.raises(SupabaseError) as exc:
        sb.delete_document("notes.txt", "user-a", "user-b")
    assert exc.value.status_code == 403
    # A's own delete works and returns A's row.
    row = sb.delete_document("notes.txt", "user-a", "user-a")
    assert row is not None and row["user_id"] == "user-a"
    assert fake.documents[("user-a", "notes.txt")]["deleted_at"] is not None


def test_patch_without_user_filter_hits_every_users_row(sb_env):
    """Documents the hazard the RPC removes: real PostgREST
    PATCH semantics update EVERY row matching the query
    filters, restricted only by the caller's ownership. A
    service-key PATCH with no user_id filter therefore
    soft-deletes every user's row with that doc_id — which is
    what the old delete did whenever the filter/RLS scoping
    failed to hold. The app must never delete via PATCH."""
    fake, sb = sb_env
    _seed_two_users_same_filename(sb)
    sb._request("PATCH", "/rest/v1/documents",
                params={"doc_id": "eq.notes.txt"},
                json={"deleted_at": "2026-12-05T00:00:00+00:00"},
                token=None)
    assert fake.documents[("user-a", "notes.txt")]["deleted_at"] is not None
    assert fake.documents[("user-b", "notes.txt")]["deleted_at"] is not None


# --- 13. user_settings read: the role that really makes the call
# (fix round 3) -------------------------------------------------------
# Live 2026-12-06 the memory save 403d on GET /rest/v1/
# user_settings ("permission denied for table user_settings")
# even after fix round 2 granted service_role on the table —
# because the request never runs as service_role. Every
# get_memory_enabled call site passes the caller's token, and
# _headers(token) sends anon-key + user JWT, so the request
# runs as `authenticated`. The migration file grants
# authenticated, but the live table predates the file, so the
# live grant never landed (fix: supabase_schema_fix_round3_
# 2026-12-06.sql). These tests pin the call shape and prove
# the fake reproduces the live failure when that grant is
# missing.


def test_get_memory_enabled_sends_user_token_not_service_key(sb_env):
    """The call shape, pinned: a user-token call sends the
    anon key as `apikey` and the user JWT as bearer — the
    request runs as `authenticated`, never as service_role."""
    _fake, sb = sb_env
    assert sb._headers("user-a") == {
        "apikey": "test-anon-key",
        "Authorization": "Bearer user-a"}
    assert sb._headers(None) == {
        "apikey": "test-service-key",
        "Authorization": "Bearer test-service-key"}
    # No settings row yet: memory is on by default.
    assert sb.get_memory_enabled("user-a", "user-a") is True
    sb.set_memory_enabled(False, "user-a", "user-a")
    assert sb.get_memory_enabled("user-a", "user-a") is False


def test_get_memory_enabled_403_when_authenticated_grant_missing(sb_env):
    """The live bug, reproduced: with the `authenticated`
    grant on user_settings removed (the live state), the
    user-token read 403s with exactly the live error."""
    fake, sb = sb_env
    fake.table_grants["user_settings"].discard("authenticated")
    with pytest.raises(SupabaseError) as exc:
        sb.get_memory_enabled("user-a", "user-a")
    assert exc.value.status_code == 403
    assert "permission denied for table user_settings" in str(exc.value)


def test_get_memory_enabled_service_key_unaffected_by_that_grant(sb_env):
    """The service-key path never needed the `authenticated`
    grant — it kept working while the user-token path 403d,
    which is how fix round 2's verification (service_role
    has the grant) passed while live still failed."""
    fake, sb = sb_env
    fake.table_grants["user_settings"].discard("authenticated")
    sb.set_memory_enabled(False, "user-a", None)
    assert sb.get_memory_enabled("user-a", None) is False


# --- 15. Memory list: legacy user_memories table (fix round 5) -----
# Live 2026-12-06, the Memory screen stayed empty on c97bc64
# even though the chat save succeeded: the live user_memories
# table predates the 74-memory-UI migration, so a typed SELECT
# 42703s and the list/summary endpoints turn that into a 502
# the UI renders as "nothing saved yet". list_memories retries
# with the legacy columns, so the saved facts still list — and
# a permissions failure must never be masked by that retry.


def test_list_memories_legacy_table_falls_back(sb_env):
    fake, sb = sb_env
    fake.legacy_memories = True
    sb.add_memory("A fact.", "user-a", "user-a")
    rows = sb.list_memories("user-a", "user-a")
    assert [r["content"] for r in rows] == ["A fact."]
    assert rows[0]["memory_type"] == "general"
    assert rows[0]["memory_key"] is None
    assert rows[0]["is_active"] is True


def test_list_memories_no_fallback_on_403(sb_env):
    """A missing grant is a permissions failure, not a missing
    column: the fallback must not mask it."""
    fake, sb = sb_env
    fake.table_grants["user_memories"].discard("authenticated")
    with pytest.raises(SupabaseError) as exc:
        sb.list_memories("user-a", "user-a")
    assert exc.value.status_code == 403
    assert "permission denied for table user_memories" in str(exc.value)


def test_list_memories_tied_timestamps_have_stable_order(sb_env):
    """Fix round 6 (live 2026-12-06): the list asked for
    created_at.desc alone and PostgREST's order for rows sharing
    a timestamp is NOT stable — the list could come back in a
    different order between two fetches, so the row the user
    clicked was not the row the delete removed. The store now
    asks for an id tiebreak, so the order is deterministic: two
    rows sharing a timestamp list id-descending, on every call,
    in both the typed and the legacy paths."""
    fake, sb = sb_env
    same_time = "2026-12-06T06:00:00+00:00"
    for mem_id, content in (("mem-a", "First fact."),
                            ("mem-b", "Second fact.")):
        fake.memories[mem_id] = {
            "id": mem_id, "user_id": "user-a", "content": content,
            "created_at": same_time, "updated_at": same_time,
            "memory_type": "general", "memory_key": None,
            "memory_value": None, "confidence": None,
            "is_active": True}
    rows = sb.list_memories("user-a", "user-a")
    assert [r["id"] for r in rows] == ["mem-b", "mem-a"]
    assert fake.last_memories_order == "created_at.desc,id.desc"
    # The order is stable across a second fetch, and the legacy
    # fallback path asks for the same tiebreak.
    rows = sb.list_memories("user-a", "user-a")
    assert [r["id"] for r in rows] == ["mem-b", "mem-a"]
    fake.legacy_memories = True
    rows = sb.list_memories("user-a", "user-a")
    assert [r["id"] for r in rows] == ["mem-b", "mem-a"]
    assert fake.last_memories_order == "created_at.desc,id.desc"


# --- 14. Public share: owner RPCs refuse a service-key call
# (fix round 3) -------------------------------------------------------
# Live 2026-12-06, GET /share/{token} answered 400
# "list_notebooks: user mismatch": the public path called the
# owner RPCs with the service key, and auth.uid() is NULL for
# service_role, so the RPCs' auth.uid() = p_user_id check
# refuses. The fake used to answer those calls, so the bug
# escaped the tests. The fix reads the tables directly
# (get_notebook / notebook_document_ids); these tests pin
# both the RPC refusal and the direct reads.


def test_list_notebooks_service_key_with_user_is_user_mismatch(sb_env):
    """The live bug, reproduced at the store: a service-key
    list_notebooks with a p_user_id raises exactly the live
    400, and list_notebook_documents fails the same way."""
    fake, sb = sb_env
    row = sb.create_notebook("Physics", "user-a", "user-a")
    nb_id = row["id"]
    fake.notebook_documents[(nb_id, "leave.txt")] = {
        "notebook_id": nb_id, "doc_id": "leave.txt",
        "user_id": "user-a", "added_at": "2026-12-06T00:00:01+00:00"}
    with pytest.raises(SupabaseError) as exc:
        sb.list_notebooks("user-a", None)
    assert exc.value.status_code == 400
    assert "list_notebooks: user mismatch" in str(exc.value)
    with pytest.raises(SupabaseError) as exc:
        sb.list_notebook_documents(nb_id, "user-a", None)
    assert exc.value.status_code == 400
    assert "list_notebook_documents: user mismatch" in str(exc.value)
    # A user-token call is unaffected by the guard.
    assert [r["id"] for r in sb.list_notebooks("user-a", "user-a")] \
        == [nb_id]


def test_public_share_direct_reads_with_service_key(sb_env):
    """The fix: direct table reads with the service key return
    the notebook and its doc_ids, scoped to the owner — and
    another user's id reads exactly as absent."""
    fake, sb = sb_env
    row = sb.create_notebook("Physics", "user-a", "user-a")
    nb_id = row["id"]
    fake.notebook_documents[(nb_id, "leave.txt")] = {
        "notebook_id": nb_id, "doc_id": "leave.txt",
        "user_id": "user-a", "added_at": "2026-12-06T00:00:01+00:00"}
    got = sb.get_notebook(nb_id, "user-a", None)
    assert got is not None and got["title"] == "Physics"
    assert sb.notebook_document_ids(nb_id, "user-a", None) \
        == ["leave.txt"]
    assert sb.get_notebook(nb_id, "user-b", None) is None
    assert sb.notebook_document_ids(nb_id, "user-b", None) == []
    assert sb.get_notebook("nb-9999", "user-a", None) is None
