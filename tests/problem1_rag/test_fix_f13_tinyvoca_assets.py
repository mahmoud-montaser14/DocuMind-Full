"""F13 — tiny-voca asset URLs: jsDelivr pinned to the tts-assets commit.

Root cause (2026-12-11, verified live): the browser tiny-voca chain
loads the ONNX Runtime engine script from jsDelivr under the branch ref
`@tts-assets`, and that ref INTERMITTENTLY 403s for `ort/ort.min.js`
(403 three times ~06:10 EET, 200 minutes later, same URL, same VM) —
so the ORT engine sometimes never loads and browser tiny-voca can never
start, while the Python API and the Flutter app (which bundle the
engine) work fine. The fix pins every jsDelivr asset URL to the
branch's commit hash; the hash URL returned 200 at both measurement
times and for every asset in the verification matrix.

These tests are STATIC assertions (the suite runs offline with
HF_HUB_OFFLINE=1): they pin the configured URLs. The live proof is
recorded separately in ~/workspace/stageF13_live/:
  - verify-configured-urls.mjs + .txt (ALL GREEN — every asset URL
    fetched live from the code as written)
  - ort-session-proof.mjs + .txt (PROOF COMPLETE — the ORT engine
    loads from the pinned URL and an InferenceSession creates with
    the real Hugging Face model: inputs tokens/stress/voice/speed,
    outputs audio/durations)

Unlisted cases: the pin is asserted per file (a fix that updates one
loader but not another fails), the Dart source and its compiled output
must agree, and the 41 MB arz_dict must stay on raw.githubusercontent
(jsDelivr 403s it — over the 20 MB/file cap — so it can never move
to jsDelivr).
"""

import re
from pathlib import Path

WT = Path(__file__).resolve().parents[2]
TINYVOCA_JS = WT / "web" / "tts" / "tiny-voca.js"
ESPEAK_JS = WT / "web" / "tts" / "espeak.js"
FRONTEND_JS = WT / "web" / "tts" / "frontend.js"
FRONTEND_DART = WT / "web" / "tts" / "frontend-dart" / "web_entry.dart"

PINNED_HASH = "cf283637da47513cf5841260ce0208c06bb5216d"
JSDELIVR_GH = "https://cdn.jsdelivr.net/gh/mahmoud-montaser14/DocuMind-Full"

SERVED = [TINYVOCA_JS, ESPEAK_JS, FRONTEND_JS, FRONTEND_DART]


def _urls(text):
    return re.findall(r"https?://[^\s\"'`]+", text)


def test_no_branch_ref_url_in_served_code():
    """No URL anywhere in the served tiny-voca code uses @tts-assets."""
    for path in SERVED:
        text = path.read_text(encoding="utf-8")
        bad = [u for u in _urls(text) if "@tts-assets" in u]
        assert not bad, f"{path.name} still loads from the branch ref: {bad}"


def test_jsdelivr_base_pins_the_hash():
    text = TINYVOCA_JS.read_text(encoding="utf-8")
    m = re.search(r'JSDELIVR_BASE = "([^"]+)"', text)
    assert m, "JSDELIVR_BASE missing"
    assert m.group(1) == f"{JSDELIVR_GH}@{PINNED_HASH}", m.group(1)


def test_ort_script_url_pins_the_hash():
    text = TINYVOCA_JS.read_text(encoding="utf-8")
    m = re.search(r'ORT_SCRIPT_URL = "([^"]+)"', text)
    assert m, "ORT_SCRIPT_URL missing"
    assert m.group(1) == f"{JSDELIVR_GH}@{PINNED_HASH}/ort/ort.min.js", m.group(1)


def test_ort_wasm_path_derives_from_the_base():
    """ORT_WASM_PATH must come from JSDELIVR_BASE (one source of truth)."""
    text = TINYVOCA_JS.read_text(encoding="utf-8")
    assert "ORT_WASM_PATH = JSDELIVR_BASE + \"/ort/\"" in text


def test_espeak_data_base_pins_the_hash():
    text = ESPEAK_JS.read_text(encoding="utf-8")
    m = re.search(r"DATA_BASE = '([^']+)'", text)
    assert m, "DATA_BASE missing"
    assert m.group(1) == f"{JSDELIVR_GH}@{PINNED_HASH}/assets/espeak", m.group(1)


def test_frontend_base_pins_the_hash_and_matches_its_source():
    """Compiled frontend.js and its Dart source must carry the same base."""
    js = FRONTEND_JS.read_text(encoding="utf-8")
    dart = FRONTEND_DART.read_text(encoding="utf-8")
    m_js = re.search(r'FetchAssetLoader\("([^"]+)"\)', js)
    m_dart = re.search(r"_frontendBase = '([^']+)'", dart)
    assert m_js and m_dart, "frontend base missing in js or dart source"
    expected = f"{JSDELIVR_GH}@{PINNED_HASH}/assets/frontend"
    assert m_js.group(1) == expected, m_js.group(1)
    assert m_dart.group(1) == expected, m_dart.group(1)


def test_model_url_unchanged_on_hugging_face():
    text = TINYVOCA_JS.read_text(encoding="utf-8")
    m = re.search(r'MODEL_URL = "([^"]+)"', text)
    assert m, "MODEL_URL missing"
    assert m.group(1) == (
        "https://huggingface.co/oddadmix/tiny-voca-neural-egyptian-code-switching"
        "/resolve/main/tiny-voca-neural-egyptian-fp32.onnx"
    ), m.group(1)


def test_arz_dict_stays_on_raw_githubusercontent():
    """41 MB arz_dict exceeds jsDelivr's 20 MB/file cap (403 live)."""
    text = ESPEAK_JS.read_text(encoding="utf-8")
    m = re.search(r"'arz_dict': '([^']+)'", text)
    assert m, "arz_dict URL missing"
    assert m.group(1) == (
        "https://raw.githubusercontent.com/mahmoud-montaser14/DocuMind-Full"
        "/tts-assets/assets/espeak/arz_dict"
    ), m.group(1)
    assert "jsdelivr" not in m.group(1)
