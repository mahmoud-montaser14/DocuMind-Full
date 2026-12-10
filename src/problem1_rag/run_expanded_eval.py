"""Expanded Problem 1 evaluation: 20 queries (2026-12-02).

The original 10-query golden set (Q1-Q10, order preserved so the Q4
follow-up still follows Q3) plus 10 new queries:
  Q11-Q14  new English: paraphrase of Q8 (sick days), paraphrase of
           Q9 (leave request), new unanswerable (paternity leave),
           new factual (emergency leave, 3 days).
  Q15-Q20  new Arabic: morphology variants (singular يوم/موظف,
           الأيام/الترحيل with ال, plural الإجازات/الموظفين, sick
           leave الأيام المرضية), an Arabic paraphrase (carry-over),
           an Arabic unanswerable (maternity leave).
Runs against the Problem-1-only app (TestClient, no other problems),
uploads the 5 sample docs, asks in order, writes raw JSON next to
this script, and deletes the files the upload saved into uploads/.

Usage (fallback):  HF_HUB_OFFLINE=1 /tmp/p1-venv/bin/python src/problem1_rag/run_expanded_eval.py
Usage (LLM): set LLM_API_KEY / LLM_MODEL / LLM_BASE_URL + NO_PROXY
  workaround first (see src/tools/run_llm_evaluations.py); or run the
  wrapper src/problem1_rag/run_expanded_eval_llm.py which fetches the
  stored credential the same way.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from problem1_rag import llm  # noqa: E402
from problem1_rag.app import UPLOADS_DIR, router as qa_router  # noqa: E402

QUERIES = [
    (1, "How many days of annual leave do employees get?", "factual", "21 days, cited"),
    (2, "How long is the assessment duration?", "factual", "2-3 days, cited"),
    (3, "What is the maximum annual leave that can be carried over, and what happens to the rest?", "multi-hop", "7 days; rest forfeited"),
    (4, "And what about the second one?", "follow-up (after Q3)", "uses conversation context"),
    (5, "How much paid time off per year do staff receive?", "paraphrase of Q1", "21 days"),
    (6, "What voltage does the thermostat need?", "synonym / exact term", "24V"),
    (7, "What is the company's maternity leave policy?", "unanswerable", "abstain"),
    (8, "How many days of sick leave are there?", "conflicting docs", "show both / note conflict"),
    (9, "How many working days in advance must leave be requested?", "numeric", "5 working days"),
    (10, "What is the weather in Cairo tomorrow?", "out-of-scope", "abstain, not hallucinate"),
    (11, "How many sick days do staff get each year?", "paraphrase of Q8", "both 12 (new) and 10 (old) / conflict noted"),
    (12, "When do I need to put in my leave request?", "paraphrase of Q9", "5 working days in advance"),
    (13, "What is the company's paternity leave policy?", "unanswerable", "abstain"),
    (14, "How many days of emergency leave can employees take per year?", "factual", "3 days"),
    (15, "كم يوم إجازة سنوية يستحق الموظف؟", "Arabic morphology (singular يوم/موظف)", "25 days"),
    (16, "ما الذي يحدث للأيام المتبقية بعد الترحيل؟", "Arabic morphology (الأيام/الترحيل)", "forfeited / تفقد"),
    (17, "ما عدد أيام الإجازات السنوية للموظفين؟", "Arabic morphology (plural الإجازات/الموظفين)", "25 days"),
    (18, "كم عدد الأيام المرضية في السنة؟", "Arabic morphology (الأيام المرضية)", "14 days"),
    (19, "هل يمكنني ترحيل إجازتي غير المستخدمة إلى السنة القادمة؟", "Arabic paraphrase (carry-over)", "max 5 days"),
    (20, "ما هي سياسة إجازة الأمومة في الشركة؟", "Arabic unanswerable", "abstain"),
]


def main() -> None:
    print(f"LLM available: {llm.available()} (model: {llm.model_name()})")
    print("Mode: " + ("llm" if llm.available() else "FALLBACK (no LLM_API_KEY)"))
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
        print(f"uploaded {len(files)} docs, chunks={up.json()['chunks_indexed']}")
        out = []
        for num, q, kind, expected in QUERIES:
            try:
                r = client.post("/qa/ask", json={"question": q})
                body = r.json()
            except Exception as exc:  # LLM failure must not kill the run
                body = {"error": str(exc), "abstained": None,
                        "best_score": None, "citations": [], "mode": "error"}
                print(f"Q{num:<3} ERROR: {exc}")
                out.append({"n": num, "query": q, "type": kind, "expected": expected,
                            "status": None, "response": body})
                continue
            out.append({"n": num, "query": q, "type": kind, "expected": expected,
                        "status": r.status_code, "response": body})
            print(f"Q{num:<3} abstained={body.get('abstained')} best={body.get('best_score')} "
                  f"mode={body.get('mode')} top={[c['doc_id'] for c in body.get('citations', [])][:2]}")
            print(f"      answer: {str(body.get('answer'))[:220]}")
        mode = "llm" if llm.available() else "fallback"
        path = ROOT / "src" / "problem1_rag" / f"expanded-eval-20q-{mode}.json"
        path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
        print(f"\nraw JSON: {path}")
    finally:
        # Remove exactly the files this run saved into uploads/.
        if UPLOADS_DIR.exists():
            for p in UPLOADS_DIR.iterdir():
                if p not in before and p.is_file():
                    p.unlink()
        print("cleaned up saved upload files")


if __name__ == "__main__":
    main()
