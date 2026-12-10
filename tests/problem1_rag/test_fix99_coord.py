"""§99 follow-up: static guard against PL/pgSQL RETURN QUERY fall-through.

Lesson (live 2026-12-07, N-23): in PL/pgSQL, ``RETURN QUERY`` appends
rows to the result but does NOT exit the function. The §99
``orpheus_consume`` had three early ``RETURN QUERY``s that fell through —
the anonymous path ran into a per-user INSERT with a NULL user_id
(live error 23502), and the cap-failure paths returned a second row.
The §99 tests used fakes and missed it; the live smoke test caught it.
The fix (``supabase_schema_fix_99_orpheus_return_2026-12-07.sql``) adds
a bare ``RETURN;`` after every early ``RETURN QUERY``.

Rule enforced here: in every ``supabase_schema_*.sql`` file, a
``RETURN QUERY`` that is not the last statement of its function body
must be followed by a bare ``RETURN;``. The checker is intentionally
strict: a bare ``RETURN;`` after any non-final ``RETURN QUERY`` is
always correct, so a flagged site is fixed by adding one — never by
editing the checker.

Known violations (already-applied files; never edit them — a fix is a
NEW migration file):
- ``supabase_schema_96_orpheus_budget.sql`` (1): the §96
  ``orpheus_consume`` cap-failure path falls through to a second
  ``RETURN QUERY``. Superseded live by the §99 definition + fix file.
- ``supabase_schema_99_orpheus_quota.sql`` (3): the three early
  ``RETURN QUERY``s. Superseded live by the fix file.
- ``supabase_schema_74_memory_ui.sql`` (1) and
  ``supabase_schema_fix_2026-12-06.sql`` (1): ``set_memory_enabled``
  returns a second identical row when the settings row already
  exists — the if-branch ``RETURN QUERY`` falls through into the
  INSERT, which raises unique_violation and the handler returns
  again. Same body in both files (fix round 2 re-created it);
  the live function is the fix-round-2 one. Live but latent (the
  caller reads the first row); fixed in §100 by a NEW migration
  file (``supabase_schema_fix_100_memory_enabled_return_2026-12-07.sql``)
  adding a bare ``RETURN;`` after the if-branch ``RETURN QUERY``.
  The two old files keep their counts here as documented
  history — they are applied files, never edited; the live
  function is the §100 definition once that file runs.

Limitations (documented, not hidden): the checker works on the
comment-stripped body text and skips ``END IF`` / ``END LOOP`` /
``END CASE`` closers. An ``EXCEPTION`` handler after a ``RETURN
QUERY`` is treated as a terminator (the handler only runs on error,
so the preceding statement either completed or raised). ``ELSE`` /
``ELSIF`` branches are not modelled — a ``RETURN QUERY`` directly
before one is flagged and the author adds the bare ``RETURN;``.
"""

import re
from pathlib import Path

import pytest

SQL_DIR = Path(__file__).resolve().parents[2] / "migrations"

# file name -> number of fall-through RETURN QUERYs known to be in it.
# The test fails if any file outside this set has one, or if a listed
# file's count changes (a fix must update this set with a reason).
KNOWN_VIOLATIONS = {
    "supabase_schema_74_memory_ui.sql": 1,
    "supabase_schema_96_orpheus_budget.sql": 1,
    "supabase_schema_99_orpheus_quota.sql": 3,
    "supabase_schema_fix_2026-12-06.sql": 1,
}

_CLOSER = re.compile(r"(?i)^(end\s+if|end\s+loop|end\s+case)\s*;")
_BARE_RETURN = re.compile(r"(?i)^return\s*;")
_END = re.compile(r"(?i)^end\s*;")
_EXCEPTION = re.compile(r"(?i)^exception\b")
_RETURN_QUERY = re.compile(r"(?i)\breturn\s+query\b")


def _strip_comments(sql: str) -> str:
    sql = re.sub(r"/\*.*?\*/", "", sql, flags=re.S)
    out = []
    for line in sql.splitlines():
        if "--" in line:
            line = line[: line.index("--")]
        out.append(line)
    return "\n".join(out)


def _fallthroughs(sql: str) -> list:
    """(line, next-statement preview) for every RETURN QUERY that falls
    through to further executable code instead of ending the function
    or a bare RETURN."""
    found = []
    for body in re.finditer(
        r"\bas\s+(\$[a-zA-Z_]*\$)(.*?)\1", sql, flags=re.S | re.I
    ):
        text = body.group(2)
        for m in _RETURN_QUERY.finditer(text):
            semi = text.find(";", m.end())
            if semi == -1:
                continue
            rest = text[semi + 1 :]
            while True:
                stripped = rest.lstrip()
                closer = _CLOSER.match(stripped)
                if not closer:
                    break
                rest = stripped[closer.end() :]
            nxt = stripped
            if nxt == "" or _END.match(nxt):
                continue  # last statement of the function
            if _BARE_RETURN.match(nxt):
                continue  # bare RETURN follows: exits cleanly
            if _EXCEPTION.match(nxt):
                continue  # handler section: runs only on error
            line = text[: m.start()].count("\n") + 1
            found.append((line, nxt[:60].replace("\n", " ")))
    return found


def test_return_query_fallthrough_guard():
    files = sorted(SQL_DIR.glob("supabase_schema_*.sql"))
    assert files, "no migration SQL files found"
    actual = {}
    details = {}
    for path in files:
        bad = _fallthroughs(_strip_comments(path.read_text()))
        if bad:
            actual[path.name] = len(bad)
            details[path.name] = bad
    assert actual == KNOWN_VIOLATIONS, (
        "RETURN QUERY fall-through set changed.\n"
        f"expected: {KNOWN_VIOLATIONS}\nactual: {actual}\n"
        f"details: {details}\n"
        "A new fall-through must be fixed with a bare RETURN; after the "
        "RETURN QUERY (new migration file if the old one already ran "
        "live) and this set updated with a reason."
    )


def test_fix_file_has_bare_return_after_every_early_return_query():
    """The §99 fix file is the pattern every future migration must
    follow: no fall-through at all."""
    path = SQL_DIR / "supabase_schema_fix_99_orpheus_return_2026-12-07.sql"
    assert _fallthroughs(_strip_comments(path.read_text())) == []


# Every RETURN QUERY fall-through fix file: each must scan clean.
# Add a new fix file here when one is written — the guard test
# above pins the historical violations in the applied files, this
# one pins that every fix file actually fixes its function.
FIX_FILES = [
    "supabase_schema_fix_99_orpheus_return_2026-12-07.sql",
    "supabase_schema_fix_100_memory_enabled_return_2026-12-07.sql",
]


def test_fix_files_have_no_return_query_fallthrough():
    for name in FIX_FILES:
        path = SQL_DIR / name
        assert path.exists(), f"fix file missing: {name}"
        assert _fallthroughs(_strip_comments(path.read_text())) == [], name
