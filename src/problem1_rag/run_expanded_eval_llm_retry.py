"""Retry the LLM queries that 429'd in the expanded eval (run 2).

The full 20-query LLM run hit Gemini free-tier 429s on Q5, Q12,
Q15, Q17, Q18, Q19 (each burning 3 attempts). This script re-asks
just those six, in a fresh session (all six are standalone questions
with topic tokens — none depends on history), with a 60 s gap between
asks on top of the client's own 7 s throttle, and records the raw
JSON next to the main run. If a query 429s again it is recorded as
an error, not retried in a loop — the quota is the quota.

Usage: HF_HUB_OFFLINE=1 /tmp/p1-venv/bin/python problem1_rag/run_expanded_eval_llm_retry.py
(re-uses run_expanded_eval_llm.py's credential setup by importing it
is not possible — it runs on import — so the env setup is repeated
here; same recipe, same model.)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import dynamic_credential_entry  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

RETRY = [
    (5, "How much paid time off per year do staff receive?", "paraphrase of Q1", "21 days"),
    (12, "When do I need to put in my leave request?", "paraphrase of Q9", "5 working days in advance"),
    (15, "كم يوم إجازة سنوية يستحق الموظف؟", "Arabic morphology (singular يوم/موظف)", "25 days"),
    (17, "ما عدد أيام الإجازات السنوية للموظفين؟", "Arabic morphology (plural الإجازات/الموظفين)", "25 days"),
    (18, "كم عدد الأيام المرضية في السنة؟", "Arabic morphology (الأيام المرضية)", "14 days"),
    (19, "هل يمكنني ترحيل إجازتي غير المستخدمة إلى السنة القادمة؟", "Arabic paraphrase (carry-over)", "max 5 days"),
]


def main() -> None:
    entry = dynamic_credential_entry("custom.gemini")
    surrogate = str(entry["surrogate"]).strip()
    if not surrogate.startswith("hsurr:"):
        raise RuntimeError("Gemini surrogate was not returned as expected.")
    os.environ["LLM_API_KEY"] = surrogate
    os.environ["LLM_MODEL"] = "gemini-3.5-flash-lite"
    os.environ["LLM_BASE_URL"] = "https://generativelanguage.googleapis.com/v1beta/openai/"
    os.environ["NO_PROXY"] = "localhost,127.0.0.1"
    os.environ["no_proxy"] = "localhost,127.0.0.1"

    from fastapi import FastAPI  # noqa: E402
    from fastapi.testclient import TestClient  # noqa: E402

    from problem1_rag import llm  # noqa: E402
    from problem1_rag.app import UPLOADS_DIR, router as qa_router  # noqa: E402

    print(f"LLM available: {llm.available()} (model: {llm.model_name()})")
    app = FastAPI()
    app.include_router(qa_router)
    client = TestClient(app)
    samples = ROOT / "src" / "problem1_rag" / "sample_docs"
    before = set(UPLOADS_DIR.iterdir()) if UPLOADS_DIR.exists() else set()
    try:
        files = [("files", (p.name, p.read_bytes(), "text/plain"))
                 for p in sorted(samples.glob("*.txt"))]
        up = client.post("/qa/upload", files=files)
        assert up.status_code == 200, up.text
        out = []
        for i, (num, q, kind, expected) in enumerate(RETRY):
            if i:
                print("waiting 60 s between asks (rate-limit spacing)...")
                time.sleep(60)
            try:
                r = client.post("/qa/ask", json={"question": q})
                body = r.json()
            except Exception as exc:
                body = {"error": str(exc), "abstained": None, "best_score": None,
                        "citations": [], "mode": "error"}
                print(f"Q{num} ERROR: {exc}")
                out.append({"n": num, "query": q, "type": kind, "expected": expected,
                            "status": None, "response": body})
                continue
            out.append({"n": num, "query": q, "type": kind, "expected": expected,
                        "status": r.status_code, "response": body})
            print(f"Q{num} abstained={body.get('abstained')} best={body.get('best_score')} mode={body.get('mode')}")
            print(f"  answer: {str(body.get('answer'))[:300]}")
        path = ROOT / "src" / "problem1_rag" / "expanded-eval-20q-llm-retry.json"
        path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
        print(f"\nraw JSON: {path}")
    finally:
        if UPLOADS_DIR.exists():
            for p in UPLOADS_DIR.iterdir():
                if p not in before and p.is_file():
                    p.unlink()
        print("cleaned up saved upload files")


if __name__ == "__main__":
    main()
