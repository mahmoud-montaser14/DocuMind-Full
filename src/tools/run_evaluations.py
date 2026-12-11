"""Reproducible evaluation harness for Problems 1–5.

Runs the 10-query golden set (Problem 1), all 10 sample invoices
(Problem 5), the 5 sample audio files (Problem 2), the 3 agent
scenarios (Problem 3) and the 4 sample passages (Problem 4) against
the live app and writes raw JSON to `eval-results/p1-golden-set.json`,
`eval-results/p5-invoices.json`, `eval-results/p2-audio.json`,
`eval-results/p3-agent.json` and `eval-results/p4-inclusive.json`.

Usage (from the repo root, venv active):
    python tools/run_evaluations.py

Fallback mode (no LLM_API_KEY): the app answers with the labelled
extractive / rule-based fallbacks — results are still real, but they
measure the fallback, not the LLM. Re-run the exact same command after
setting a key to get the LLM numbers for comparison:

    export LLM_API_KEY=<gemini-or-openai-compatible-key>
    export LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/  # Gemini, OpenAI-compatible endpoint
    python tools/run_evaluations.py

The preferred LLM re-run is tools/run_llm_evaluations.py: it fetches
the stored custom.gemini credential as a surrogate (never printed),
pins LLM_MODEL=gemini-3.5-flash-lite, and sets the NO_PROXY
workaround below. Verified working model (2026-11-30):
gemini-3.5-flash-lite. gemini-2.5-flash and gemini-2.0-flash return
404 "no longer available"; gemini-3.8-flash timed out;
gemini-3-flash-preview worked first, then hit its 20/day free-tier
quota. The LLM client throttles to one call per 7 s so the ~20-call
evaluation burst does not 429.

NO_PROXY workaround in this environment: httpx fails unless
NO_PROXY/no_proxy is simplified to "localhost,127.0.0.1" (keep
https_proxy as-is). Without that, httpx raises InvalidURL
Invalid port ':1]'.

Then copy the new numbers into problem1_rag/evaluation.md and
problem5_extraction/evaluation.md (each file has a "Re-run with a real
LLM" section describing what to update).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from problem1_rag import llm  # noqa: E402
from main import app  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "eval-results"
OUT.mkdir(exist_ok=True)

P1_QUERIES = [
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
]


def run_p1(client: TestClient) -> list[dict]:
    samples = ROOT / "src" / "problem1_rag" / "sample_docs"
    files = [("files", (p.name, p.read_bytes(), "text/plain"))
             for p in sorted(samples.glob("*.txt"))]
    up = client.post("/qa/upload", files=files)
    assert up.status_code == 200, up.text
    out = []
    for num, q, kind, expected in P1_QUERIES:
        r = client.post("/qa/ask", json={"question": q})
        out.append({"n": num, "query": q, "type": kind, "expected": expected,
                    "status": r.status_code, "response": r.json()})
    return out


def run_p5(client: TestClient) -> dict:
    samples = ROOT / "src" / "problem5_extraction" / "sample_docs"
    out = {}
    for p in sorted(samples.iterdir()):
        ctype = "application/pdf" if p.suffix == ".pdf" else "text/plain"
        r = client.post("/extract/upload",
                        files={"file": (p.name, p.read_bytes(), ctype)})
        try:
            body = r.json()
        except Exception:
            body = {"raw": r.text}
        out[p.name] = {"status": r.status_code, "response": body}
    return out


def run_p2(client: TestClient) -> dict:
    samples = ROOT / "src" / "problem2_audio" / "sample_audio"
    out = {}
    for name in ("meeting-clear.wav", "meeting-noisy.wav",
                 "meeting-unclear.wav", "meeting-2min.wav",
                 "silence.wav", "corrupted.wav"):
        p = samples / name
        r = client.post("/audio/upload",
                        files={"file": (p.name, p.read_bytes(), "audio/wav")})
        try:
            body = r.json()
        except Exception:
            body = {"raw": r.text}
        out[name] = {"status": r.status_code, "response": body}
    return out


def run_p3(client: TestClient) -> list[dict]:
    out = []

    def chat(session: str, message: str) -> dict:
        r = client.post("/agent/chat",
                        json={"session_id": session, "message": message})
        return {"status": r.status_code, "response": r.json()}

    out.append({"turn": "scenario1-plan",
                **chat("eval-s1", "Give me a 3 day study plan for photosynthesis")})
    out.append({"turn": "scenario1-quiz-on-it",
                **chat("eval-s1", "Now give me a quiz on it")})
    out.append({"turn": "scenario2-ambiguous",
                **chat("eval-s2", "help me study")})
    out.append({"turn": "scenario2-completion",
                **chat("eval-s2", "photosynthesis")})
    out.append({"turn": "scenario3-forced-error",
                **chat("eval-s3", "Give me a quiz on photosynthesis [force-tool-error]")})
    return out


def run_p4(client: TestClient) -> dict:
    samples = ROOT / "src" / "problem4_inclusive" / "sample_passages"
    out = {}
    for p in sorted(samples.glob("*.txt")):
        text = p.read_text(encoding="utf-8")
        r = client.post("/learn/simplify",
                        json={"text": text, "age_group": "7-9"})
        try:
            body = r.json()
        except Exception:
            body = {"raw": r.text}
        out[p.name] = {"status": r.status_code, "response": body}
    return out


def main() -> None:
    print(f"LLM available: {llm.available()} (model: {llm.model_name()})")
    print("Mode: " + ("llm" if llm.available() else "FALLBACK (no LLM_API_KEY)"))
    client = TestClient(app)
    p1 = run_p1(client)
    (OUT / "p1-golden-set.json").write_text(json.dumps(p1, indent=2))
    p5 = run_p5(client)
    (OUT / "p5-invoices.json").write_text(json.dumps(p5, indent=2))
    p2 = run_p2(client)
    (OUT / "p2-audio.json").write_text(json.dumps(p2, indent=2))
    p3 = run_p3(client)
    (OUT / "p3-agent.json").write_text(json.dumps(p3, indent=2))
    p4 = run_p4(client)
    (OUT / "p4-inclusive.json").write_text(json.dumps(p4, indent=2))
    print(f"\nProblem 1: {len(p1)} queries -> {OUT / 'p1-golden-set.json'}")
    for q in p1:
        r = q["response"]
        print(f"  Q{q['n']}: abstained={r.get('abstained')} "
              f"best={r.get('best_score')} mode={r.get('mode')}")
    print(f"\nProblem 5: {len(p5)} documents -> {OUT / 'p5-invoices.json'}")
    for name, res in p5.items():
        inv = res["response"].get("invoice", {})
        print(f"  {name}: {res['status']} mode={res['response'].get('mode')} "
              f"total={inv.get('total_amount')} missing={inv.get('missing_fields')}")
    print(f"\nProblem 2: {len(p2)} audio files -> {OUT / 'p2-audio.json'}")
    for name, res in p2.items():
        r = res["response"]
        print(f"  {name}: {res['status']} mode={r.get('mode')} "
              f"duration={r.get('duration_s')} total_time={r.get('total_time_s')}")
    print(f"\nProblem 3: {len(p3)} turns -> {OUT / 'p3-agent.json'}")
    for turn in p3:
        r = turn["response"]
        print(f"  {turn['turn']}: {turn['status']} intent={r.get('intent')} "
              f"tool={r.get('tool')} mode={r.get('mode')}")
    print(f"\nProblem 4: {len(p4)} passages -> {OUT / 'p4-inclusive.json'}")
    for name, res in p4.items():
        r = res["response"]
        before = (r.get("reading_level_before") or {})
        after = (r.get("reading_level_after") or {})
        print(f"  {name}: {res['status']} mode={r.get('mode')} "
              f"words/sentence {before.get('average_words_per_sentence')} -> "
              f"{after.get('average_words_per_sentence')}")


if __name__ == "__main__":
    main()
