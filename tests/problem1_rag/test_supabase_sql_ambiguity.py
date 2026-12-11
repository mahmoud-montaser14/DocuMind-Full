"""Static guard for the decision-75 fix-2 bug class (fix round 2).

FakeSupabase never runs real SQL, so an RPC body that Postgres
would reject at plan time passes every Python test — the live
call is the only thing that catches it. This test is the local
catch instead: it reads every supabase_schema*.sql file, extracts
each CREATE FUNCTION ... RETURNS TABLE body, and fails when a
bare (unqualified) reference to one of the function's own OUT
parameters appears where Postgres would resolve it against a
table column (plpgsql.variable_conflict = error, the default):
an ON CONFLICT column, or a bare name in a WHERE / RETURNING /
SELECT / GROUP BY / ORDER BY clause.

Legal positions are NOT flagged, and the test proves it:
- an INSERT target column list `(notebook_id, user_id, ...)`
- a SET target (`set title = p_title` — rename_notebook does
  this live with an OUT parameter of the same name)
- an output alias (`count(nd.doc_id) as doc_count`)
- a qualified reference (`share_links.notebook_id`,
  `v_row.token`, `excluded.memory_enabled`)
- a p_-prefixed parameter (`p_user_id`)

The three pre-fix bodies that failed live (create_share_link's
`on conflict (notebook_id)`, add_memory_typed's bare UPDATE
refs, set_memory_enabled's `on conflict (user_id)`) are kept
below as positive controls: the detector must flag them, or
the test is vacuous.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

_SQL_DIR = Path(__file__).resolve().parents[2] / "migrations"

# create or replace function public.<name>(<args>)
#   returns table(<cols>) ... as $<tag>$ <body> $<tag>$
# The argument and RETURNS TABLE lists use [^)]* (not .*?):
# a non-greedy .*? with DOTALL spans function boundaries and
# would pair one function's name with the NEXT function's
# RETURNS TABLE clause (ingest_document, which returns void,
# was silently paired with delete_document's table).
_FUNC_RE = re.compile(
    r"create\s+or\s+replace\s+function\s+public\.(\w+)\s*\(([^)]*)\)\s*"
    r"returns\s+table\s*\(([^)]*)\)",
    re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"as\s+(\$[A-Za-z0-9_]*\$)", re.IGNORECASE)


def _split_top_level(text: str) -> list[str]:
    """Split on commas that are not inside parentheses."""
    parts, depth, current = [], 0, []
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    if current:
        parts.append("".join(current))
    return parts


def _out_params(returns_list: str) -> list[str]:
    """OUT parameter names: the first identifier of each item."""
    names = []
    for item in _split_top_level(returns_list):
        match = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)", item)
        if match:
            names.append(match.group(1))
    return names


def _extract_functions(sql_text: str) -> list[tuple[str, list[str], str]]:
    """[(function name, OUT param names, body)] for every
    RETURNS TABLE function in the SQL text."""
    found = []
    for match in _FUNC_RE.finditer(sql_text):
        name, _args, returns_list = match.groups()
        tag_match = _TAG_RE.search(sql_text, match.end())
        if tag_match is None:
            continue
        tag = tag_match.group(1)
        body_start = tag_match.end()
        body_end = sql_text.find(tag, body_start)
        if body_end < 0:
            continue
        found.append((name, _out_params(returns_list),
                      sql_text[body_start:body_end]))
    return found


def _strip_comments(body: str) -> str:
    """Remove -- line comments (no -- appears inside the string
    literals these bodies use)."""
    return "\n".join(line.split("--", 1)[0] for line in body.splitlines())


def _find_violations(name: str, out_params: list[str],
                     body: str) -> list[str]:
    """Bare OUT-param references that Postgres would reject as
    ambiguous (plpgsql.variable_conflict = error)."""
    if not out_params:
        return []
    body = _strip_comments(body)
    wanted = set(out_params)
    violations: list[str] = []

    def _check(pattern: str, label: str) -> None:
        for match in re.finditer(pattern, body, re.IGNORECASE):
            col = match.group(1)
            if col in wanted:
                violations.append(
                    f"{name}: {label} uses bare out-parameter "
                    f"'{col}'")

    # ON CONFLICT (col, ...) — the live create_share_link /
    # set_memory_enabled failure.
    for match in re.finditer(
            r"on\s+conflict\s*\(([^)]*)\)", body, re.IGNORECASE):
        for col in match.group(1).split(","):
            col = col.strip()
            if col in wanted:
                violations.append(
                    f"{name}: on conflict uses bare out-parameter "
                    f"'{col}'")
    # Bare name after WHERE / AND / OR (a column reference in
    # a predicate). A name preceded by '.' is qualified and
    # fine; the keyword match itself is not the name, so the
    # lookbehind is not needed here — group(2) is the first
    # identifier after the keyword.
    _check(r"\b(?:where|and|or)\s+([A-Za-z_][A-Za-z0-9_]*)",
           "predicate")
    # Bare name right after RETURNING / SELECT / GROUP BY /
    # ORDER BY.
    _check(r"\breturning\s+([A-Za-z_][A-Za-z0-9_]*)", "returning")
    _check(r"\bselect\s+([A-Za-z_][A-Za-z0-9_]*)", "select")
    _check(r"\b(?:group|order)\s+by\s+([A-Za-z_][A-Za-z0-9_]*)",
           "group/order by")
    return violations


def _scan_file(path: Path) -> list[str]:
    """All violations in one SQL file."""
    violations = []
    for name, out_params, body in _extract_functions(
            path.read_text(encoding="utf-8")):
        violations.extend(_find_violations(name, out_params, body))
    return violations


# --- positive controls: the pre-fix bodies that failed live ---

_BUGGY_CREATE_SHARE_LINK = """
create or replace function public.create_share_link(
    p_token text, p_notebook_id uuid, p_user_id uuid)
  returns table (token text, user_id uuid,
                 notebook_id uuid, created_at timestamptz)
  language plpgsql security definer as $$
begin
  insert into public.share_links (token, user_id, notebook_id)
    values (p_token, p_user_id, p_notebook_id)
    on conflict (notebook_id) do nothing;
end;
$$;
"""

_BUGGY_ADD_MEMORY_TYPED = """
create or replace function public.add_memory_typed(
  p_user_id uuid, p_content text, p_memory_type text default null,
  p_memory_key text default null, p_memory_value text default null,
  p_confidence double precision default null
) returns table(id uuid, content text, created_at timestamptz,
                memory_type text, memory_key text,
                memory_value text, confidence double precision,
                is_active boolean)
security definer
as $$
begin
  update public.user_memories set is_active = false
    where user_id = p_user_id
      and memory_type = 'profile'
      and memory_key = p_memory_key
      and is_active;
end; $$ language plpgsql;
"""

_BUGGY_SET_MEMORY_ENABLED = """
create or replace function public.set_memory_enabled(
  p_user_id uuid, p_enabled boolean
) returns table(user_id uuid, memory_enabled boolean)
security definer
as $$
begin
  return query
    insert into public.user_settings (user_id, memory_enabled)
    values (p_user_id, p_enabled)
    on conflict (user_id) do update
      set memory_enabled = excluded.memory_enabled,
          updated_at = now()
    returning user_settings.user_id, user_settings.memory_enabled;
end; $$ language plpgsql;
"""


def test_no_ambiguous_out_param_refs_in_sql_files():
    """Every RETURNS TABLE RPC in every schema file is free of
    bare OUT-param references (the 75-fix-2 class)."""
    files = sorted(_SQL_DIR.glob("supabase_schema*.sql"))
    assert len(files) >= 5, f"expected schema files, found {files}"
    total_functions = 0
    all_violations: list[str] = []
    for path in files:
        functions = _extract_functions(
            path.read_text(encoding="utf-8"))
        total_functions += len(functions)
        for violation in _scan_file(path):
            all_violations.append(f"{path.name}: {violation}")
    # The scan must actually see functions, or a glob/regex
    # regression would pass vacuously.
    assert total_functions >= 20, (
        f"expected >= 20 RPCs scanned, got {total_functions}")
    assert not all_violations, (
        "bare OUT-parameter reference(s) that Postgres would "
        "reject as ambiguous:\n" + "\n".join(all_violations))


def test_detector_catches_known_bad_patterns():
    """The three pre-fix bodies that failed live are flagged."""
    cases = [
        (_BUGGY_CREATE_SHARE_LINK, "notebook_id"),
        (_BUGGY_ADD_MEMORY_TYPED, "memory_type"),
        (_BUGGY_SET_MEMORY_ENABLED, "user_id"),
    ]
    for sql_text, expected in cases:
        functions = _extract_functions(sql_text)
        assert len(functions) == 1
        name, out_params, body = functions[0]
        violations = _find_violations(name, out_params, body)
        assert any(expected in v for v in violations), (
            f"detector missed '{expected}' in {name}: {violations}")


def test_detector_accepts_fixed_bodies():
    """The fixed bodies (same text as the migration files and
    the live patch) are clean."""
    for path in (_SQL_DIR / "supabase_schema_80_share_links.sql",
                 _SQL_DIR / "supabase_schema_74_memory_ui.sql"):
        assert _scan_file(path) == [], path.name


def test_detector_accepts_legal_positions():
    """SET targets, INSERT lists, aliases and qualified refs
    are legal and must not be flagged."""
    sql_text = """
create or replace function public.rename_notebook(
  p_id uuid, p_title text, p_user_id uuid default null
) returns table(id uuid, title text,
                created_at timestamptz, updated_at timestamptz)
security definer
as $$
begin
  return query
    update public.notebooks set title = p_title
    where notebooks.id = p_id
      and (p_user_id is null or notebooks.user_id = p_user_id)
    returning notebooks.id, notebooks.title,
              notebooks.created_at, notebooks.updated_at;
end; $$ language plpgsql;
create or replace function public.list_notebooks(
  p_user_id uuid default null
) returns table(id uuid, title text, doc_count bigint,
                updated_at timestamptz)
security definer
as $$
begin
  return query
    select n.id, n.title,
           count(nd.doc_id) as doc_count, n.updated_at
    from public.notebooks n
    left join public.notebook_documents nd
      on nd.notebook_id = n.id
    where (p_user_id is null or n.user_id = p_user_id)
    group by n.id, n.title, n.updated_at
    order by n.updated_at desc;
end; $$ language plpgsql;
"""
    functions = _extract_functions(sql_text)
    assert len(functions) == 2
    for name, out_params, body in functions:
        assert _find_violations(name, out_params, body) == [], name
