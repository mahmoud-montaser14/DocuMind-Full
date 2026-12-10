"""Run the expanded 20-query Problem 1 eval with the REAL Gemini LLM.

Fetches the stored custom.gemini credential surrogate (never printed
or logged), sets it as LLM_API_KEY, pins LLM_MODEL to
gemini-3.5-flash-lite, points LLM_BASE_URL at Gemini's
OpenAI-compatible endpoint, overwrites NO_PROXY/no_proxy with
"localhost,127.0.0.1" (assignment, not setdefault — the shell value
has a bracketed IPv6 address that breaks httpx), then runs
run_expanded_eval.main().

Usage (from the repo root):
    HF_HUB_OFFLINE=1 /tmp/p1-venv/bin/python problem1_rag/run_expanded_eval_llm.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import dynamic_credential_entry  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "problem1_rag"))

if __name__ == "__main__":
    entry = dynamic_credential_entry("custom.gemini")
    surrogate = str(entry["surrogate"]).strip()
    if not surrogate.startswith("hsurr:"):
        raise RuntimeError("Gemini surrogate was not returned as expected.")
    os.environ["LLM_API_KEY"] = surrogate
    os.environ["LLM_MODEL"] = "gemini-3.5-flash-lite"
    os.environ["LLM_BASE_URL"] = "https://generativelanguage.googleapis.com/v1beta/openai/"
    os.environ["NO_PROXY"] = "localhost,127.0.0.1"
    os.environ["no_proxy"] = "localhost,127.0.0.1"

    from run_expanded_eval import main as run_main  # noqa: E402

    run_main()
