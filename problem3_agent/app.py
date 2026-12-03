"""Problem 3 — Agentic Study Assistant router: POST /agent/chat.

No uploads in this problem — there is no shared uploads/ folder use
here. Session state is in-memory only (see agent.py).
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .agent import handle_message
from .logging_config import Timer, new_trace_id

router = APIRouter(prefix="/agent", tags=["problem3-agent"])


class ChatRequest(BaseModel):
    session_id: str
    message: str
    free: bool = False


@router.post("/chat")
def chat(req: ChatRequest):
    if not req.message or not req.message.strip():
        raise HTTPException(status_code=400,
                            detail="message must not be empty.")
    if not req.session_id or not req.session_id.strip():
        raise HTTPException(status_code=400,
                            detail="session_id must not be empty.")
    trace_id = new_trace_id()
    with Timer("chat", trace_id):
        return handle_message(req.session_id.strip(), req.message,
                              free=req.free)
