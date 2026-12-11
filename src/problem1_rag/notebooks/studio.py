"""Notebooks: Studio outputs (mindmap / slides / data-table).

Split out of ``notebooks.py`` (Phase 2 refactor, 2026-12-09) into the
``notebooks/`` package. Studio generation, rendering, and the Studio
outputs CRUD — moved whole, no behavior change. Studio shares only
``_notebook_context`` / ``_generate`` (plus the number-sourcing
helpers) with the actions side, via ``_common``.
"""
from __future__ import annotations

import json
import re
import secrets
from fastapi import Depends, HTTPException
from .. import llm
from ..app import (
    DATA_ONLY_INSTRUCTION,
    _context_for,
    _delete_disk_files,
    ingest_text_document,
    wrap_data_context,
)
from ..auth import Principal, require_account_user
from ..bounded_call import bounded_llm_call
from ..supabase_store import SupabaseError
from ._common import (
    ActionRequest,
    EMPTY_NOTEBOOK_DETAIL,
    NO_LLM_DETAIL,
    _DATATABLE_SYSTEM,
    _LANG_NAMES,
    _MINDMAP_SYSTEM,
    _NO_TABULAR_DETAIL,
    _SLIDES_SYSTEM,
    _STUDIO_DOC_PREFIXES,
    _STUDIO_LLM_TIMEOUT_S,
    _STUDIO_MAX_CHARTS,
    _STUDIO_MAX_DEPTH,
    _STUDIO_MAX_NODES,
    _STUDIO_MAX_ROWS,
    _STUDIO_MAX_SLIDES,
    _STUDIO_MAX_TABLES,
    _TRUNCATED_NOTE,
    _lang_of,
    _notebook_context,
    _notebook_or_404,
    _number_sourced,
    _sb,
    router,
)


# --- Studio generations (§97, item 11) ---------------------------------
# Mind map / slides / data table from the notebook's documents
# only — NotebookLM parity except VIDEO, which is explicitly
# out (no video-generation model exists; a fake video
# endpoint would be worse than none).
#
# Storage reuses the research-report pattern exactly (see
# deep_research._save_report): the generation is saved as a
# .txt library document (ingest_text_document) and added to
# the notebook (add_notebook_document), so it shows up in the
# notebook's documents and in GET /studio/outputs. The save
# is best-effort: a failure never fails the generation — the
# response still carries the payload, like research. No new
# storage system was invented.


def _studio_doc_id(kind: str, title: str) -> str:
    """The saved document's id: studio-<kind>-<slug>-<8 hex>.txt
    (research- reports use the same shape with their topic).
    The random suffix makes each run a new document — a
    re-run must not overwrite the previous output."""
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:30]
    return f"studio-{kind}-{slug or 'output'}-{secrets.token_hex(4)}.txt"


def _parse_llm_json(reply: str):
    """The LLM's reply as a parsed object, or None: fenced
    ```json blocks are stripped first; anything unparseable
    is a generation failure, never served half-parsed."""
    text = (reply or "").strip()
    if not text:
        return None
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$",
                     text, re.DOTALL | re.IGNORECASE)
    if fence is not None:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return None


def _clean_label(value) -> str | None:
    """A node/slide/table label: a non-empty string, capped —
    or None when it is not one."""
    if not isinstance(value, str):
        return None
    label = value.strip()
    if not label:
        return None
    return label[:120]


def _clean_mindmap_node(node, depth: int,
                        budget: list[int]):
    """One mind-map node, validated: {label, children}. A
    malformed child is dropped, never served broken; the
    budget caps the whole tree so a runaway reply cannot
    blow up the response. None when the node itself is
    unusable."""
    if budget[0] <= 0 or depth > _STUDIO_MAX_DEPTH:
        return None
    if not isinstance(node, dict):
        return None
    label = _clean_label(node.get("label"))
    if label is None:
        return None
    budget[0] -= 1
    children = []
    raw_children = node.get("children") or []
    if isinstance(raw_children, list):
        for child in raw_children:
            cleaned = _clean_mindmap_node(child, depth + 1, budget)
            if cleaned is not None:
                children.append(cleaned)
    return {"label": label, "children": children}


def _clean_mindmap(data) -> dict | None:
    """The mind-map tree, or None: the root needs a label and
    at least one valid branch — a bare root is a degenerate
    map, not a mind map."""
    tree = _clean_mindmap_node(data, 0, [_STUDIO_MAX_NODES])
    if tree is None or not tree["children"]:
        return None
    return tree


def _clean_slides(data) -> tuple[str | None, list[dict] | None]:
    """(deck title, slides) or (None, None): a slide needs a
    title and 1–6 non-empty bullets; malformed slides are
    dropped. A bare list reply is accepted as the slides."""
    if isinstance(data, list):
        data = {"slides": data}
    if not isinstance(data, dict):
        return None, None
    raw = data.get("slides")
    if not isinstance(raw, list):
        return None, None
    slides: list[dict] = []
    for item in raw[:_STUDIO_MAX_SLIDES]:
        if not isinstance(item, dict):
            continue
        title = _clean_label(item.get("title"))
        bullets = item.get("bullets")
        if title is None or not isinstance(bullets, list):
            continue
        clean_bullets = []
        for bullet in bullets[:6]:
            if isinstance(bullet, str) and bullet.strip():
                clean_bullets.append(bullet.strip()[:200])
        if not clean_bullets:
            continue
        slides.append({"title": title, "bullets": clean_bullets})
    if not slides:
        return None, None
    deck_title = _clean_label(data.get("title")) or slides[0]["title"]
    return deck_title, slides


def _is_numeric_cell(value) -> tuple[bool, str | None]:
    """(is_numeric, canonical_text): a JSON number, or a string
    that parses as one ("49", "1,200", "49.5"), is numeric —
    the kind of cell a model can invent. Booleans are not
    numbers here (they render as Yes/No). The canonical text
    is the form the source check looks for ("49.0" -> "49")."""
    if isinstance(value, bool):
        return False, None
    if isinstance(value, (int, float)):
        return True, (str(int(value)) if float(value).is_integer()
                      else repr(value))
    if isinstance(value, str):
        raw = value.strip().replace(",", "").replace("٬", "")
        if not raw:
            return False, None
        try:
            num = float(raw)
        except ValueError:
            return False, None
        return True, (str(int(num)) if num.is_integer() else raw)
    return False, None


def _clean_datatable(data, context_text: str = "") -> tuple[list[dict], list[dict]]:
    """(tables, charts), structurally valid only. A table row
    must be exactly as long as its headers — a short/long
    row is dropped, never padded with invented cells. A
    chart value must be a real number — a non-numeric value
    drops its label/value pair, never a guessed number.
    Both lists may legitimately be empty: the caller then
    answers the honest no-tabular-content note.
    §98 (F-07): every NUMERIC cell is tagged sourced or
    "غير موثّق" (unsourced) — a table whose numbers cannot be
    found verbatim in the notebook context cannot be trusted
    server-side, so the tag travels with the table
    ("cell_sourced", parallel to "rows": True for text cells,
    which are not numbers, and for numeric cells found in the
    context; False for numeric cells the context never
    states) and with each chart ("value_sourced", parallel to
    "values"). The client renders the False cells with the
    "غير موثّق" mark; the saved .txt does the same (see
    _render_studio_text). Without context (the caller did not
    pass any) every numeric cell is unsourced — never
    presumed sourced."""
    tables: list[dict] = []
    charts: list[dict] = []
    if not isinstance(data, dict):
        return tables, charts
    raw_tables = data.get("tables")
    if isinstance(raw_tables, list):
        for item in raw_tables[:_STUDIO_MAX_TABLES]:
            if not isinstance(item, dict):
                continue
            title = _clean_label(item.get("title")) or "Table"
            headers = item.get("headers")
            if not isinstance(headers, list) or not headers:
                continue
            clean_headers = []
            for header in headers[:12]:
                if isinstance(header, str) and header.strip():
                    clean_headers.append(header.strip()[:120])
            if not clean_headers:
                continue
            rows = []
            rows_sourced = []
            raw_rows = item.get("rows")
            if isinstance(raw_rows, list):
                for row in raw_rows[:_STUDIO_MAX_ROWS]:
                    if not isinstance(row, list):
                        continue
                    if len(row) != len(clean_headers):
                        continue
                    clean_row = []
                    clean_sourced = []
                    ok = True
                    for cell in row:
                        if isinstance(cell, bool):
                            clean_row.append("Yes" if cell else "No")
                            clean_sourced.append(True)
                        elif isinstance(cell, (int, float)):
                            numeric, canonical = _is_numeric_cell(cell)
                            clean_row.append(str(cell))
                            clean_sourced.append(
                                _number_sourced(canonical or "",
                                                context_text)
                                if numeric else True)
                        elif isinstance(cell, str):
                            numeric, canonical = _is_numeric_cell(cell)
                            clean_row.append(cell.strip()[:200])
                            clean_sourced.append(
                                _number_sourced(canonical or "",
                                                context_text)
                                if numeric else True)
                        else:
                            ok = False
                            break
                    if ok:
                        rows.append(clean_row)
                        rows_sourced.append(clean_sourced)
            if not rows:
                continue
            tables.append({"title": title, "headers": clean_headers,
                           "rows": rows,
                           "cell_sourced": rows_sourced})
    raw_charts = data.get("charts")
    if isinstance(raw_charts, list):
        for item in raw_charts[:_STUDIO_MAX_CHARTS]:
            if not isinstance(item, dict):
                continue
            title = _clean_label(item.get("title")) or "Chart"
            labels = item.get("labels")
            values = item.get("values")
            if not isinstance(labels, list) \
                    or not isinstance(values, list):
                continue
            pairs = []
            for label, value in zip(labels, values):
                if not isinstance(label, str) or not label.strip():
                    continue
                if isinstance(value, bool) \
                        or not isinstance(value, (int, float)):
                    continue
                _numeric, canonical = _is_numeric_cell(value)
                pairs.append((label.strip()[:120], value,
                              _number_sourced(canonical or "",
                                              context_text)))
            if len(pairs) < 2:
                continue
            charts.append({"title": title,
                           "labels": [p[0] for p in pairs],
                           "values": [p[1] for p in pairs],
                           "value_sourced": [p[2] for p in pairs]})
    return tables, charts


def _render_studio_text(kind: str, title: str, payload: dict) -> str:
    """The saved .txt document for one Studio output: the
    first line is the human title GET /studio/outputs lists,
    then the content as plain text / markdown tables — the
    same 'title first, content after' shape as the research
    report's stored text."""
    if kind == "mindmap":
        lines = [f"Mind map: {title}", ""]

        def walk(node, depth):
            lines.append("  " * depth + "- " + node["label"])
            for child in node["children"]:
                walk(child, depth + 1)

        walk(payload["tree"], 0)
        return "\n".join(lines)
    if kind == "slides":
        lines = [f"Slides: {title}", ""]
        for slide in payload["slides"]:
            lines.append(f"## {slide['title']}")
            lines.append("")
            for bullet in slide["bullets"]:
                lines.append(f"- {bullet}")
            lines.append("")
        return "\n".join(lines)
    lines = [f"Data tables: {title}", ""]
    for table in payload["tables"]:
        lines.append(f"## {table['title']}")
        lines.append("")
        lines.append(" | ".join(table["headers"]))
        lines.append(" | ".join("---" for _ in table["headers"]))
        # §98 (F-07): a numeric cell the notebook context never
        # states is rendered with the "غير موثّق" mark, so the
        # saved document never presents an invented number as
        # fact. Text cells and sourced numbers render plain.
        sourced = table.get("cell_sourced") or []
        for i, row in enumerate(table["rows"]):
            marks = sourced[i] if i < len(sourced) else []
            cells = [
                (cell if j >= len(marks) or marks[j] else
                 f"{cell} (غير موثّق)")
                for j, cell in enumerate(row)]
            lines.append(" | ".join(cells))
        lines.append("")
    for chart in payload["charts"]:
        lines.append(f"## {chart['title']}")
        lines.append("")
        value_sourced = chart.get("value_sourced") or []
        for j, (label, value) in enumerate(
                zip(chart["labels"], chart["values"])):
            mark = "" if (j >= len(value_sourced)
                          or value_sourced[j]) else " (غير موثّق)"
            lines.append(f"- {label}: {value}{mark}")
        lines.append("")
    return "\n".join(lines)


def _save_studio_output(user: Principal, notebook_id: str,
                        kind: str, title: str,
                        payload: dict) -> str | None:
    """Save one Studio output into the notebook (shared ingest
    path + notebook add, the research-report flow).
    Best-effort: any failure returns None and the endpoint
    still returns the payload."""
    doc_id = _studio_doc_id(kind, title)
    try:
        ingest_text_document(
            user, doc_id, _render_studio_text(kind, title, payload))
    except Exception:  # noqa: BLE001 - save never fails generation
        return None
    try:
        row = _sb.add_notebook_document(notebook_id, doc_id,
                                        user.user_id, user.token)
    except SupabaseError:
        return None
    if row is None:
        return None
    return doc_id


def _studio_generate(user: Principal, notebook_id: str, kind: str,
                     system_template: str, lang: str):
    """One bounded LLM call for one Studio generation, over
    the whole notebook (the same context the audio overview
    uses). Returns (payload, error): the payload is the
    cleaned structure, the error a short honest string —
    never a broken structure, never invented content. An
    empty notebook is an error here (no LLM call at all);
    a Supabase failure still 502s."""
    if not llm.available():
        return None, NO_LLM_DETAIL
    try:
        text, truncated = _notebook_context(user, notebook_id)
    except HTTPException as exc:
        if exc.status_code == 400:
            # Empty notebook: _notebook_context's 400 is the
            # honest error, returned in-body per the contract.
            return None, EMPTY_NOTEBOOK_DETAIL
        raise
    system = system_template.format(lang=_LANG_NAMES[lang])
    # §98 (N-15): DATA delimiters + instruction, as in
    # _generate.
    system += DATA_ONLY_INSTRUCTION
    user_prompt = ("Documents (from the notebook):\n\n"
                   f"{wrap_data_context(text)}")
    if truncated:
        user_prompt += f"\n\n{_TRUNCATED_NOTE}"
    try:
        # §98 (N-30): the one bounded call (25 s, one attempt,
        # no throttle).
        reply = bounded_llm_call(
            llm,
            [{"role": "system", "content": system},
             {"role": "user", "content": user_prompt}],
            budget_s=_STUDIO_LLM_TIMEOUT_S, temperature=0.0)
    except RuntimeError as exc:
        return None, str(exc)
    data = _parse_llm_json(reply)
    if data is None:
        return None, ("The output could not be generated: the "
                      "model's reply was not valid JSON.")
    if kind == "mindmap":
        tree = _clean_mindmap(data)
        if tree is None:
            return None, ("The mind map could not be generated: "
                          "the model's reply had no usable "
                          "structure.")
        return {"tree": tree}, None
    if kind == "slides":
        title, slides = _clean_slides(data)
        if slides is None:
            return None, ("The slides could not be generated: "
                          "the model's reply had no usable "
                          "structure.")
        return {"title": title, "slides": slides}, None
    # §98 (F-07): the notebook context rides along so every
    # numeric cell can be tagged sourced / "غير موثّق".
    tables, charts = _clean_datatable(data, context_text=text)
    if not tables and not charts:
        # Honest, not empty: the docs genuinely hold no
        # tabular/numeric content — never invent numbers to
        # fill a table.
        return {"tables": [], "charts": []}, _NO_TABULAR_DETAIL
    return {"tables": tables, "charts": charts}, None


def _studio_endpoint(user: Principal, notebook_id: str, kind: str,
                     system_template: str, lang: str) -> dict:
    """One Studio generation endpoint: ownership first (404
    foreign), then generate, then save best-effort. The
    response shape is the contract: {notebook_id, <payload>,
    error} — error null on success."""
    _notebook_or_404(user, notebook_id)
    payload, error = _studio_generate(user, notebook_id, kind,
                                      system_template, lang)
    if payload is None:
        empty = {"mindmap": {"tree": None},
                 "slides": {"title": None, "slides": []},
                 "data-table": {"tables": [], "charts": []}}[kind]
        return {"notebook_id": notebook_id, **empty, "error": error}
    title = (payload.get("title")
             or (payload.get("tree") or {}).get("label")
             or (payload.get("tables") or [{}])[0].get("title")
             or (payload.get("charts") or [{}])[0].get("title")
             or "Studio output")
    if error is None:
        # The no-tabular-content answer is not an output to
        # save: an empty tables/charts document would be noise
        # in the notebook.
        _save_studio_output(user, notebook_id, kind, title, payload)
    return {"notebook_id": notebook_id, **payload, "error": error}


@router.post("/{notebook_id}/studio/mindmap")
def studio_mindmap(notebook_id: str, req: ActionRequest,
                   user: Principal = Depends(require_account_user)):
    """A mind map (central topic → branches → leaves) from the
    notebook's documents. {notebook_id, tree, error}."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    return _studio_endpoint(user, notebook_id, "mindmap",
                            _MINDMAP_SYSTEM, _lang_of(req))


@router.post("/{notebook_id}/studio/slides")
def studio_slides(notebook_id: str, req: ActionRequest,
                  user: Principal = Depends(require_account_user)):
    """A slide outline (6–10 slides, title + bullets) from the
    notebook's documents. {notebook_id, title, slides, error}."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    return _studio_endpoint(user, notebook_id, "slides",
                            _SLIDES_SYSTEM, _lang_of(req))


@router.post("/{notebook_id}/studio/data-table")
def studio_data_table(notebook_id: str, req: ActionRequest,
                      user: Principal = Depends(require_account_user)):
    """Structured tabular data from the notebook's documents:
    tables + up to 2 chartable series, only where the docs
    actually contain numbers. {notebook_id, tables, charts,
    error} — error carries the no-tabular-content note when
    the docs hold none."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    return _studio_endpoint(user, notebook_id, "data-table",
                            _DATATABLE_SYSTEM, _lang_of(req))


_OUTPUT_TITLE_PREFIXES = ("Mind map: ", "Slides: ",
                         "Data tables: ")


def _studio_output_title(doc_id: str, first_line: str | None) -> str:
    """The list title for one saved output.

    Research reports (research-<topic-slug>-<hex>.txt): the
    title is the topic slug, humanised — chunking collapses
    newlines, so the saved text's first line is NOT the title
    line ("Deep Research: Quantum batteries Background
    Background from the sources [1]…"); the slug IS the topic
    the report was researched on, so it is the only title
    signal that survives chunking.
    Studio outputs (studio-<kind>-…): the saved text starts
    with "<Kind>: <title>" and the chunker collapses the rest
    of the chunk onto the same line, so the title is cut at
    the first structural separator (" ## ", " - ", " | ").
    Anything else falls back to the doc_id humanised."""
    if doc_id.startswith("research-"):
        stem = doc_id[len("research-"):]
        if stem.endswith(".txt"):
            stem = stem[:-4]
        stem = re.sub(r"-[0-9a-f]{8}$", "", stem)
        topic = stem.replace("-", " ").strip()
        if topic:
            return "Deep Research: " + topic[0].upper() + topic[1:]
    if first_line:
        text = " ".join(first_line.split())
        for prefix in _OUTPUT_TITLE_PREFIXES:
            if text.startswith(prefix):
                rest = text[len(prefix):]
                cut = len(rest)
                for sep in (" ## ", " - ", " | "):
                    idx = rest.find(sep)
                    if idx != -1:
                        cut = min(cut, idx)
                title = (prefix + rest[:cut]).strip()
                if title:
                    return title[:120]
        return text[:120]
    stem = doc_id
    for prefix in _STUDIO_DOC_PREFIXES:
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
            break
    if stem.endswith(".txt"):
        stem = stem[:-4]
    stem = re.sub(r"-[0-9a-f]{8}$", "", stem)
    return stem.replace("-", " ").strip() or doc_id


@router.get("/{notebook_id}/studio/outputs")
def studio_outputs(notebook_id: str,
                   user: Principal = Depends(require_account_user)):
    """The notebook's saved Studio outputs, newest first:
    {outputs: [{id, kind, title, created_at}]}. The storage
    is the notebook's own documents — a saved output IS a
    document (research- / studio- prefix), so this lists the
    notebook's documents with those prefixes and reads each
    one's title from its saved text's first line. No new
    storage exists to list from."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    _notebook_or_404(user, notebook_id)
    try:
        doc_ids = _sb.list_notebook_documents(
            notebook_id, user.user_id, user.token)
        rows = _sb.live_documents(user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    meta = {r["doc_id"]: r for r in rows}
    wanted = []
    for doc_id in doc_ids:
        for prefix, kind in _STUDIO_DOC_PREFIXES.items():
            if doc_id.startswith(prefix):
                wanted.append((doc_id, kind))
                break
    if not wanted:
        return {"outputs": []}
    try:
        chunks = _sb.chunks_for([d for d, _ in wanted],
                                user.user_id, user.token)
    except SupabaseError:
        chunks = []
    first_lines: dict[str, str] = {}
    for row in chunks:
        doc_id = row["doc_id"]
        if doc_id in first_lines:
            continue
        text = (row.get("text") or "")
        for line in text.splitlines():
            if line.strip():
                first_lines[doc_id] = line.strip()
                break
    outputs = []
    # list_notebook_documents is add order (oldest first);
    # the list reads newest first.
    for doc_id, kind in reversed(wanted):
        row = meta.get(doc_id) or {}
        outputs.append({
            "id": doc_id,
            "kind": kind,
            "title": _studio_output_title(
                doc_id, first_lines.get(doc_id)),
            "created_at": row.get("created_at"),
        })
    return {"outputs": outputs}


def _studio_output_kind(output_id: str) -> str | None:
    """The output kind for a saved-output doc_id, or None when
    the id is not a Studio/research output at all (the prefix
    is what GET /studio/outputs lists on)."""
    for prefix, kind in _STUDIO_DOC_PREFIXES.items():
        if output_id.startswith(prefix):
            return kind
    return None


def _studio_output_or_404(user: Principal, notebook_id: str,
                          output_id: str) -> str:
    """The kind of one saved output of THIS notebook, or 404:
    ownership first (a foreign notebook reads as absent, like
    the list endpoint), then the output prefix (a non-output
    doc id is never an output), then notebook membership (a
    library doc that is not in this notebook is not this
    notebook's output)."""
    _notebook_or_404(user, notebook_id)
    kind = _studio_output_kind(output_id)
    if kind is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown studio output '{output_id}'.")
    try:
        doc_ids = _sb.list_notebook_documents(
            notebook_id, user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    if output_id not in doc_ids:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown studio output '{output_id}'.")
    return kind


@router.get("/{notebook_id}/studio/outputs/{output_id}")
def studio_output(notebook_id: str, output_id: str,
                  user: Principal = Depends(require_account_user)):
    """One saved Studio/research output, re-opened: {id, kind,
    title, text} where text is the saved document's raw text,
    verbatim. The client re-renders it by kind and falls back
    to plain text when the payload is not parseable by kind —
    so the text is never re-shaped here. The read is the
    Storage object written at ingest (get_object): the chunks
    are overlapping and newline-collapsed, so they cannot
    reconstruct the saved text — no raw-object read existed
    before this endpoint, and no new storage was invented for
    it. Anonymous 503s like the list endpoint; anything that
    is not this notebook's saved output 404s; Supabase down
    502s. No LLM call."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    kind = _studio_output_or_404(user, notebook_id, output_id)
    try:
        row = _sb.get_document(output_id, user.user_id, user.token)
        if row is None:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown studio output '{output_id}'.")
        data = _sb.get_object(row["saved_name"],
                              user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    text = data.decode("utf-8", errors="replace")
    first_line = next(
        (line.strip() for line in text.splitlines() if line.strip()),
        None)
    return {"id": output_id, "kind": kind,
            "title": _studio_output_title(output_id, first_line),
            "text": text}


@router.delete("/{notebook_id}/studio/outputs/{output_id}")
def delete_studio_output(notebook_id: str, output_id: str,
                         user: Principal = Depends(require_account_user)):
    """Delete one saved Studio/research output: {ok: true}.

    §99 (F-19, Mahmoud's decision 2): the delete is
    EVERYWHERE, not notebook-only. The output is a library
    document (saved by _save_studio_output through the shared
    ingest path), so deleting it removes the notebook
    membership (remove_notebook_document RPC, the same path
    DELETE /notebooks/{id}/documents/{doc_id} uses) AND the
    underlying library document — the delete_document RPC
    (soft-delete, owner-scoped, the decision-70 path), its
    Storage object, its in-memory index, and any disk file,
    exactly like DELETE /documents/{doc_id}. The output can
    never resurface in the library, in another notebook, or
    in RAG after this call.

    The prefix + notebook-membership checks in
    _studio_output_or_404 still scope the endpoint to output
    docs only — a non-output doc, a doc of another notebook,
    or a foreign notebook all 404 with nothing deleted. When
    the library row is already gone (membership lingered
    after a library delete) the notebook removal is still the
    result and the call succeeds. Anonymous 503s like the
    list endpoint; Supabase down 502s."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    _studio_output_or_404(user, notebook_id, output_id)
    try:
        row = _sb.remove_notebook_document(
            notebook_id, output_id, user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown studio output '{output_id}'.")
    # §99 (F-19): delete the library document too — the same
    # three steps DELETE /documents/{doc_id} takes (RPC row,
    # Storage object, in-memory index + disk files). A
    # Supabase failure here 502s like the library delete does;
    # the notebook membership above is already gone, and the
    # row soft-delete is what keeps the doc out of every
    # other notebook (§75 RPC behaviour).
    try:
        lib_row = _sb.delete_document(output_id, user.user_id,
                                      user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable, '{output_id}' was not "
                   f"deleted: {exc}") from exc
    if lib_row is not None:
        try:
            _sb.delete_object(lib_row["saved_name"], user.user_id,
                              user.token)
        except SupabaseError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Supabase unavailable, '{output_id}' was "
                       f"not deleted: {exc}") from exc
    user_store, _h, user_loaded = _context_for(user)
    user_store.remove_document(output_id)
    _delete_disk_files(output_id)
    user_loaded.discard(output_id)
    if lib_row is not None:
        user_loaded.discard(lib_row["saved_name"])
    return {"ok": True}
