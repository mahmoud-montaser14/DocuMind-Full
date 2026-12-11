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

import httpx
from urllib.parse import quote
from .supabase_common import (
    BUCKET,
    SupabaseError,
    _PAGE,
    _TIMEOUT,
    _error_detail,
    _real_env,
    _real_url,
)
from .chats import _ChatsMixin
from .documents import _DocumentsMixin
from .memories import _MemoriesMixin
from .sync import _SyncMixin


class SupabaseStore(_ChatsMixin, _DocumentsMixin,
                    _MemoriesMixin, _SyncMixin):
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


# Module-level singleton, mirroring `store = VectorStore()` in app.py.
supabase = SupabaseStore()
