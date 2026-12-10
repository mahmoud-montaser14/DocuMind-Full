"""Re-run the Aspirant evaluations with the REAL Gemini LLM.

Fetches the stored custom.gemini credential surrogate (never printed
or logged), sets it as LLM_API_KEY, pins LLM_MODEL to the working
model gemini-3-flash-preview, points LLM_BASE_URL at Gemini's
OpenAI-compatible endpoint, simplifies NO_PROXY for httpx in this
environment, then runs tools/run_evaluations.py main().

Working model (verified 2026-11-30): gemini-3.5-flash-lite.
gemini-2.5-flash and gemini-2.0-flash return 404 "no longer available";
gemini-3.8-flash timed out. gemini-3-flash-preview worked for the first
LLM re-run but its free-tier daily quota (20 generate requests/day)
was exhausted by the re-runs and retries on 2026-11-30 ("retry in
~23h"), so the Q4-fix re-run uses gemini-3.5-flash-lite, which has a
separate quota. Do not change the model without re-testing, and keep
the total LLM calls in one run low: the golden set + invoices need
19 calls (10 generations + 1 follow-up rewrite + 8 extractions).

NO_PROXY workaround: httpx fails in this VM unless NO_PROXY/no_proxy
is simplified to "localhost,127.0.0.1" (keep https_proxy as-is).
Without that, httpx raises InvalidURL Invalid port ':1]'.

Usage (from the repo root):
    /tmp/aspirant-venv/bin/python tools/run_llm_evaluations.py

Outputs: eval-results/p1-golden-set.json, eval-results/p5-invoices.json,
eval-results/p2-audio.json, eval-results/p3-agent.json and
eval-results/p4-inclusive.json are overwritten with the LLM-mode
results; copies are also saved as *-llm.json. The previous (fallback)
files are preserved first as *-fallback.json if they exist.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import dynamic_credential_entry  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "tools"))

OUT = ROOT / "eval-results"
OUT.mkdir(exist_ok=True)


def _preserve(name: str) -> None:
    src = OUT / name
    if src.exists():
        dst = OUT / name.replace(".json", "-fallback.json")
        if not dst.exists():
            shutil.copyfile(src, dst)


def main() -> None:
    # Fetch surrogate only; never print or log it.
    entry = dynamic_credential_entry("custom.gemini")
    surrogate = str(entry["surrogate"]).strip()
    if not surrogate.startswith("hsurr:"):
        raise RuntimeError("Gemini surrogate was not returned as expected.")

    os.environ["LLM_API_KEY"] = surrogate
    os.environ["LLM_MODEL"] = "gemini-3.5-flash-lite"
    os.environ["LLM_BASE_URL"] = "https://generativelanguage.googleapis.com/v1beta/openai/"
    os.environ["NO_PROXY"] = "localhost,127.0.0.1"
    os.environ["no_proxy"] = "localhost,127.0.0.1"

    _preserve("p1-golden-set.json")
    _preserve("p5-invoices.json")
    _preserve("p2-audio.json")
    _preserve("p3-agent.json")
    _preserve("p4-inclusive.json")

    from run_evaluations import main as run_main  # noqa: E402

    run_main()

    for name in ("p1-golden-set.json", "p5-invoices.json", "p2-audio.json",
                 "p3-agent.json", "p4-inclusive.json"):
        src = OUT / name
        if src.exists():
            shutil.copyfile(src, OUT / name.replace(".json", "-llm.json"))
    print("\nLLM-mode raw JSON also saved as *-llm.json; fallback preserved as *-fallback.json")


if __name__ == "__main__":
    main()
