"""§99 platform tests — N-23 Supabase-backed per-user Orpheus quota.

- The per-user limit is read from the orpheus_quota_limits
  table (via the orpheus_consume RPC's third column), not
  from code: the fake Supabase below answers with a
  configurable limit, and the cap binds at exactly that
  value.
- Default 20 when no row exists for the model.
- In-memory fallback on RPC failure (fail-open, §96
  invariant): the env/default cap still binds per user.
- A changed limit takes effect without a code change: two
  different fake limits bind at their own values, and a
  stale cached limit never refuses — the next call asks the
  RPC and refreshes it.
- Old-shape §96 answers (no daily_limit column) still work:
  the env/default limit is the fallback.

No network, no real Supabase: the RPC is faked with
httpx.MockTransport, stateful per (model, user, day) like
the SQL in supabase_schema_99_orpheus_quota.sql.
"""
import json
import sys
import time
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag import orpheus_budget as ob

MODEL = "canopylabs/orpheus-v1-english"
_OTHER = "canopylabs/orpheus-arabic-saudi"


@pytest.fixture(autouse=True)
def _clean_budget(monkeypatch):
    """Fresh counters, no Supabase, default limits — unless a
    test sets them explicitly."""
    ob.reset_for_tests()
    monkeypatch.setattr(ob, "_client", None)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    monkeypatch.delenv("DOCUMIND_ORPHEUS_DAILY_LIMIT", raising=False)
    monkeypatch.delenv("DOCUMIND_ORPHEUS_PER_USER_DAILY_LIMIT",
                       raising=False)
    yield
    ob.reset_for_tests()
    ob._client = None


class _QuotaFake:
    """Stateful fake of the §99 orpheus_consume RPC: the
    global 80-request margin plus a per-user cap from `limit`
    (None = no row for the model → the 20/day default, the
    SQL's fallback). Every request body is recorded."""

    def __init__(self, limit):
        self.limit = limit
        self.user_used: dict[str, int] = {}
        self.global_used = 0
        self.calls: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/rest/v1/rpc/orpheus_consume"
        body = json.loads(request.content or b"{}")
        self.calls.append(body)
        n = int(body.get("p_n") or 0)
        uid = body.get("p_user_id")
        limit = self.limit if self.limit is not None else 20
        if uid is None:
            if self.global_used + n > 80:
                return httpx.Response(
                    200, json=[{"allowed": False,
                                "used": self.global_used,
                                "daily_limit": 80}])
            self.global_used += n
            return httpx.Response(
                200, json=[{"allowed": True,
                            "used": self.global_used,
                            "daily_limit": 80}])
        used = self.user_used.get(uid, 0)
        if used + n > limit:
            return httpx.Response(
                200, json=[{"allowed": False, "used": used,
                            "daily_limit": limit}])
        if self.global_used + n > 80:
            return httpx.Response(
                200, json=[{"allowed": False, "used": used,
                            "daily_limit": limit}])
        self.user_used[uid] = used + n
        self.global_used += n
        return httpx.Response(
            200, json=[{"allowed": True,
                        "used": self.user_used[uid],
                        "daily_limit": limit}])


def _rpc_client(monkeypatch, fake: _QuotaFake):
    client = httpx.Client(transport=httpx.MockTransport(fake.handler))
    monkeypatch.setattr(ob, "_client", client)
    monkeypatch.setenv("SUPABASE_URL", "https://fake.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-service-key")
    return client


def test_limit_read_from_config_table(monkeypatch):
    """§99 N-23: the fake's configured limit (5) binds — the
    6th consume for the user is refused by the RPC, the
    request carried p_user_id, and remaining() reports 0 for
    that user while another user still has their full 5."""
    fake = _QuotaFake(limit=5)
    _rpc_client(monkeypatch, fake)
    for _ in range(5):
        assert ob.try_consume(MODEL, user_id="user-a") is True
    assert ob.try_consume(MODEL, user_id="user-a") is False
    assert all(c.get("p_user_id") == "user-a"
               for c in fake.calls if c.get("p_n") == 1), fake.calls
    assert fake.user_used["user-a"] == 5
    assert ob.remaining(MODEL, user_id="user-a") == 0
    assert ob.remaining(MODEL, user_id="user-b") == 5
    # A refused consume spends nothing globally either.
    assert fake.global_used == 5
    assert ob.remaining(MODEL) == 75


def test_default_20_when_no_row_for_model(monkeypatch):
    """§99 N-23: no orpheus_quota_limits row for the model →
    the RPC applies the 20/day default (the fake's None)."""
    fake = _QuotaFake(limit=None)
    _rpc_client(monkeypatch, fake)
    assert ob.try_consume(MODEL, n=20, user_id="user-a") is True
    assert ob.try_consume(MODEL, user_id="user-a") is False
    assert ob.remaining(MODEL, user_id="user-a") == 0
    assert ob.remaining(MODEL, user_id="user-b") == 20


def test_changed_limit_takes_effect_without_code_change(monkeypatch):
    """§99 N-23: the same code binds at 3 with one configured
    limit and at 7 with another — the limit lives in the
    table, not in the code."""
    fake = _QuotaFake(limit=3)
    _rpc_client(monkeypatch, fake)
    for _ in range(3):
        assert ob.try_consume(MODEL, user_id="user-a") is True
    assert ob.try_consume(MODEL, user_id="user-a") is False
    # Fresh state, a different limit value — no code change.
    ob.reset_for_tests()
    fake2 = _QuotaFake(limit=7)
    _rpc_client(monkeypatch, fake2)
    for _ in range(7):
        assert ob.try_consume(MODEL, user_id="user-a") is True
    assert ob.try_consume(MODEL, user_id="user-a") is False


def test_stale_cached_limit_refreshes_from_rpc(monkeypatch):
    """§99 N-23: a dashboard change mid-day is at most one
    cache TTL late on the pre-check — a stale cached limit
    never refuses; the next call asks the RPC, which applies
    the new limit and refreshes the cache."""
    fake = _QuotaFake(limit=2)
    _rpc_client(monkeypatch, fake)
    assert ob.try_consume(MODEL, user_id="user-a") is True
    assert ob.try_consume(MODEL, user_id="user-a") is True
    # The cached limit (2) binds the pre-check: no RPC call.
    assert ob.try_consume(MODEL, user_id="user-a") is False
    assert len(fake.calls) == 2
    # The dashboard limit changes 2 → 5; the cached value
    # ages past the TTL.
    fake.limit = 5
    ob._rpc_per_user_limits[MODEL] = (
        2, time.monotonic() - ob._RPC_LIMIT_CACHE_TTL_S - 1)
    assert ob.try_consume(MODEL, user_id="user-a") is True
    assert ob._cached_rpc_limit(MODEL) == (5, True)
    assert ob.try_consume(MODEL, user_id="user-a") is True
    assert ob.try_consume(MODEL, user_id="user-a") is True
    assert ob.try_consume(MODEL, user_id="user-a") is False
    assert len(fake.calls) == 5


def test_rpc_failure_falls_back_to_memory_per_user(monkeypatch):
    """§99 N-23 (fail-open, §96 invariant): when the RPC is
    unreachable, the in-memory per-user cap still binds —
    one user cannot starve the rest even with no Supabase."""
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(ob, "_client", client)
    monkeypatch.setenv("SUPABASE_URL", "https://fake.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-service-key")
    monkeypatch.setenv("DOCUMIND_ORPHEUS_PER_USER_DAILY_LIMIT", "1")
    assert ob.try_consume(MODEL, user_id="user-a") is True
    assert ob.try_consume(MODEL, user_id="user-a") is False
    assert ob.try_consume(MODEL, user_id="user-b") is True
    assert ob.remaining(MODEL, user_id="user-a") == 0


def test_old_shape_rpc_answer_without_daily_limit(monkeypatch):
    """§99 N-23, backward compatibility: a pre-§99 (§96)
    answer carries no daily_limit — the call still works,
    the env/default limit backs the pre-check, and
    remaining() falls back to the in-memory remainder."""
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content or b"{}"))
        return httpx.Response(
            200, json=[{"allowed": True, "used": 5}])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(ob, "_client", client)
    monkeypatch.setenv("SUPABASE_URL", "https://fake.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-service-key")
    monkeypatch.setenv("DOCUMIND_ORPHEUS_PER_USER_DAILY_LIMIT", "1")
    assert ob.try_consume(MODEL, user_id="user-a") is True
    # No daily_limit was ever reported: the pre-check still
    # refuses the second consume without an RPC call (§98).
    assert ob.try_consume(MODEL, user_id="user-a") is False
    assert len(calls) == 1
    assert calls[0].get("p_user_id") == "user-a"
    assert ob.remaining(MODEL, user_id="user-a") == 0


def test_anonymous_rpc_call_carries_null_user(monkeypatch):
    """§99 N-23: an anonymous consume sends p_user_id null and
    the RPC's global path applies (daily_limit 80) — the
    global remainder still comes from the local mirror."""
    fake = _QuotaFake(limit=5)
    _rpc_client(monkeypatch, fake)
    assert ob.try_consume(MODEL) is True
    assert fake.calls[0].get("p_user_id") is None
    assert fake.global_used == 1
    assert ob.remaining(MODEL) == 79
