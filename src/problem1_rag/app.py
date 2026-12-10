"""Problem 1 — RAG / Document QA router.

POST /qa/upload  -> upload PDF/TXT, chunk, index
POST /qa/ask     -> grounded answer with citations, or abstention

Conversation history: the last question/answer pair is kept per session
and prepended as context (follow-up questions, golden-set Q4).

Follow-up rewriting (fix for Q4): a follow-up such as "And what about
the second one?" has no content tokens of its own, so the retrieval
gate (score 0.0) used to abstain before history could help. Follow-ups
are now rewritten from the previous question/answer *before* retrieval,
so the gate sees a standalone question. The original question is kept
in the response/history and in the generation prompt.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import queue
import re
import secrets
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from . import llm
from .auth import (Principal, auth_enabled, require_account_user,
                   require_library_user)
from .chunking import chunk_text
from .embeddings import ARABIC_STOPWORDS, STOPWORDS, VectorStore, tokenize
from .failopen import note_failopen as _note_failopen
from .quota_state import (
    record_llm_tokens_estimate as _record_llm_tokens_estimate)
# §97: the library-meta detector + answer live in library_meta.py
# (shared by /qa/ask, the audio-overview pre-check and the
# agent's free node); the private names below are aliases so
# existing callers and tests keep working.
from .library_meta import (
    _META_EXCERPT_CHARS,
    _META_MAX_DOCS,
    doc_names as _doc_names,
    is_library_meta_question as _is_library_meta_question,
    library_inventory as _library_inventory,
    library_meta_answer as _library_meta_answer,
    question_language as _question_language,
)
from .links import (_clean_link_url, _fetch_link_content, _link_doc_id,
                    _transcript_header)
from .logging_config import Timer, logger, new_trace_id
from .pdf_loader import CODE_EXTENSIONS, DocumentLoadError, extract_text
from .prompts import (FREE_FALLBACK_SYSTEM_PROMPT, SYSTEM_PROMPT,
                      build_user_prompt)
from .retrieval import RELEVANCE_THRESHOLD, is_answerable, retrieve
from .supabase_store import SupabaseError, supabase as _sb

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB per file

# Shared uploads folder at the repo root (parents[2] of this file's
# folder), used by both problems — not one folder per problem.
UPLOADS_DIR = Path(__file__).resolve().parents[2] / "uploads"

from .ask.routes import (
    LinkRequest,
    _chat_sync,
    _sse_event,
    add_library_link,
    ask,
    ask_stream,
    delete_document,
    list_deleted_sessions,
    list_documents,
    router,
    upload,
)

from .ask.context import (
    AskRequest,
    AskScope,
    DATA_CONTEXT_END,
    DATA_CONTEXT_START,
    DATA_ONLY_INSTRUCTION,
    _QA_MIN_TIMEOUT_S,
    _QA_REQUEST_BUDGET_S,
    _context_for,
    _deadline_spent,
    _histories,
    _history,
    _history_for,
    _loaded_files,
    _loaded_files_by_user,
    _loaded_files_for,
    _notebook_histories,
    _remaining_timeout,
    _request_deadline,
    _store_for,
    store,
    stores,
    wrap_data_context,
)

from .ask.ingest import (
    ALLOWED_UPLOAD_EXTENSIONS,
    MAX_FILENAME_ATTEMPTS,
    MAX_LIBRARY_CHUNKS_PER_USER,
    MAX_LIBRARY_DOCS_PER_USER,
    P5_UPLOADS_SUBDIR,
    _TMP_UPLOADS_DIR,
    _delete_disk_files,
    _library_cap_reached,
    _new_saved_name,
    _read_upload_bounded,
    _safe_filename,
    _save_upload_unique,
    _sync_supabase,
    _validate_extension,
    ingest_text_document,
    load_saved_uploads,
)

from .ask.followup import (
    _POLICY_QUALIFIER,
    _REFERENCE_WORDS,
    _glued_query,
    _is_follow_up,
    _rewrite_follow_up,
    _rewrite_names_single_policy,
    _translate_question,
)

from .ask.fallback import (
    ABSTENTION_TEXT,
    ABSTENTION_TEXT_AR,
    FREE_FALLBACK_MARKER,
    FREE_FALLBACK_MARKER_AR,
    _ACCESS_REFUSAL_MARKERS,
    _abstention_text,
    _free_fallback_answer,
    _free_fallback_declined_text,
    _free_fallback_marker,
    _free_fallback_no_model_text,
    _generation_failed_text,
    _generation_retry_question,
    _is_access_refusal,
)

from .ask.ask_pipeline import _ask_impl
