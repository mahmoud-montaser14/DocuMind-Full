"""Notebooks (decision 75): group documents, ask within one
notebook, one-click summary / study plan / quiz.

GET /notebooks lists the caller's notebooks; POST creates one;
PATCH renames; DELETE removes one (its documents stay in the
library). Each notebook's documents are managed through
/notebooks/{id}/documents. The three actions generate plain
text from the notebook's own chunks with one LLM call each
(problem1's llm.chat, failover chain included) — the text is
returned, NOT stored server-side: the client appends it as a
bot message in the notebook's chat thread (session id
"nb:<notebook-id>"), so it persists through chat sync.

Auth: require_account_user on every route (401 anonymous
when configured; unconfigured Supabase -> GETs answer empty
and writes are 503, same as chat sync — there is no server
to sync to, and the browser stays local-only). Supabase
failures are 502 — a notebook call that cannot reach the
server must not pretend success (unlike ask, where the
in-memory cache can answer).

Honest limits (design §7): one thread per notebook (capped
at 200 messages like every chat); the actions generate plain
text, not interactive quizzes (decision 78) or audio
(decision 76); the 12,000-char context cap means a big
notebook's actions see an excerpt, stated in the prompt —
the scoped ASK has no such cap (retrieval is top-5 over all
the notebook's chunks).
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets

import httpx
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .. import llm, ocr
from ..app import (_context_for, _delete_disk_files,
                  _sync_supabase, DATA_ONLY_INSTRUCTION,
                  ingest_text_document, wrap_data_context)
from ..auth import Principal, require_account_user
from ..bounded_call import bounded_llm_call
from ..failopen import note_failopen as _note_failopen
from ..library_meta import is_library_meta_question
from ..links import (_clean_link_url, _fetch_link_content,
                   _fetch_link_text, _link_doc_id,
                   _transcript_header)
from ..retrieval import is_answerable, retrieve
from ..supabase_store import SupabaseError, supabase as _sb

from ._common import (
    router,
    MAX_TITLE_CHARS,
    MAX_NOTEBOOK_DOCS,
    MAX_CONTEXT_CHARS,
    EMPTY_NOTEBOOK_DETAIL,
    NO_LLM_DETAIL,
    _LANG_NAMES,
    _SUMMARY_SYSTEM,
    _OVERVIEW_SYSTEM,
    _PLAN_SYSTEM,
    _QUIZ_SYSTEM,
    _TRUNCATED_NOTE,
    _OVERVIEW_MAX_CONTEXT_CHARS,
    _OVERVIEW_TRUNCATED_NOTE,
    _MINDMAP_SYSTEM,
    _SLIDES_SYSTEM,
    _DATATABLE_SYSTEM,
    _STUDIO_DOC_PREFIXES,
    _STUDIO_MAX_NODES,
    _STUDIO_MAX_DEPTH,
    _STUDIO_MAX_SLIDES,
    _STUDIO_MAX_TABLES,
    _STUDIO_MAX_ROWS,
    _STUDIO_MAX_CHARTS,
    _STUDIO_LLM_TIMEOUT_S,
    _NO_TABULAR_DETAIL,
    TitleRequest,
    DocRequest,
    LinkRequest,
    ActionRequest,
    TextSourceRequest,
    _clean_title,
    _lang_of,
    _notebook_or_404,
    _notebook_doc_ids,
    _notebook_context,
    _library_context_whole,
    _coverage_for_topic,
    _library_context_for_topic,
    _format_notebook_plan,
    _plan_table_from_json,
    _generate,
    _UNSOURCED_MARK,
    _SKIP_SPAN_RE,
    _NUMBER_TOKEN_RE,
    _number_sourced,
    _mark_unsourced_numbers,
)
from .crud import (
    list_notebooks,
    create_notebook,
    rename_notebook,
    delete_notebook,
    list_notebook_documents,
    add_notebook_document,
    add_notebook_link,
    remove_notebook_document,
    notebook_context,
    _source_doc_id,
    _dated_title,
    _add_source_document,
    add_text_source,
    add_ocr_source,
    source_capabilities,
)
from .actions import (
    _OVERVIEW_CACHE_MAX,
    _overview_cache,
    _ARABIC_RE,
    _is_arabic,
    reset_overview_cache_for_tests,
    _overview_fingerprint,
    _overview_summary,
    notebook_overview,
    notebook_summary,
    notebook_plan,
    notebook_quiz,
)
from .studio import (
    _studio_doc_id,
    _parse_llm_json,
    _clean_label,
    _clean_mindmap_node,
    _clean_mindmap,
    _clean_slides,
    _is_numeric_cell,
    _clean_datatable,
    _render_studio_text,
    _save_studio_output,
    _studio_generate,
    _studio_endpoint,
    studio_mindmap,
    studio_slides,
    studio_data_table,
    _OUTPUT_TITLE_PREFIXES,
    _studio_output_title,
    studio_outputs,
    _studio_output_kind,
    _studio_output_or_404,
    studio_output,
    delete_studio_output,
)

__all__ = [
    "router",
    "MAX_TITLE_CHARS",
    "MAX_NOTEBOOK_DOCS",
    "MAX_CONTEXT_CHARS",
    "EMPTY_NOTEBOOK_DETAIL",
    "NO_LLM_DETAIL",
    "_LANG_NAMES",
    "_SUMMARY_SYSTEM",
    "_OVERVIEW_SYSTEM",
    "_PLAN_SYSTEM",
    "_QUIZ_SYSTEM",
    "_TRUNCATED_NOTE",
    "_OVERVIEW_MAX_CONTEXT_CHARS",
    "_OVERVIEW_TRUNCATED_NOTE",
    "_MINDMAP_SYSTEM",
    "_SLIDES_SYSTEM",
    "_DATATABLE_SYSTEM",
    "_STUDIO_DOC_PREFIXES",
    "_STUDIO_MAX_NODES",
    "_STUDIO_MAX_DEPTH",
    "_STUDIO_MAX_SLIDES",
    "_STUDIO_MAX_TABLES",
    "_STUDIO_MAX_ROWS",
    "_STUDIO_MAX_CHARTS",
    "_STUDIO_LLM_TIMEOUT_S",
    "_NO_TABULAR_DETAIL",
    "TitleRequest",
    "DocRequest",
    "LinkRequest",
    "ActionRequest",
    "TextSourceRequest",
    "_clean_title",
    "_lang_of",
    "_notebook_or_404",
    "_notebook_doc_ids",
    "_notebook_context",
    "_library_context_whole",
    "_coverage_for_topic",
    "_library_context_for_topic",
    "_format_notebook_plan",
    "_plan_table_from_json",
    "_generate",
    "_UNSOURCED_MARK",
    "_SKIP_SPAN_RE",
    "_NUMBER_TOKEN_RE",
    "_number_sourced",
    "_mark_unsourced_numbers",
    "list_notebooks",
    "create_notebook",
    "rename_notebook",
    "delete_notebook",
    "list_notebook_documents",
    "add_notebook_document",
    "add_notebook_link",
    "remove_notebook_document",
    "notebook_context",
    "_source_doc_id",
    "_dated_title",
    "_add_source_document",
    "add_text_source",
    "add_ocr_source",
    "source_capabilities",
    "_OVERVIEW_CACHE_MAX",
    "_overview_cache",
    "_ARABIC_RE",
    "_is_arabic",
    "reset_overview_cache_for_tests",
    "_overview_fingerprint",
    "_overview_summary",
    "notebook_overview",
    "notebook_summary",
    "notebook_plan",
    "notebook_quiz",
    "_studio_doc_id",
    "_parse_llm_json",
    "_clean_label",
    "_clean_mindmap_node",
    "_clean_mindmap",
    "_clean_slides",
    "_is_numeric_cell",
    "_clean_datatable",
    "_render_studio_text",
    "_save_studio_output",
    "_studio_generate",
    "_studio_endpoint",
    "studio_mindmap",
    "studio_slides",
    "studio_data_table",
    "_OUTPUT_TITLE_PREFIXES",
    "_studio_output_title",
    "studio_outputs",
    "_studio_output_kind",
    "_studio_output_or_404",
    "studio_output",
    "delete_studio_output",
]
