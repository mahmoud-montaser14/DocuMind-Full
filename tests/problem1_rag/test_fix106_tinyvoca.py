"""§106 worker A — tiny-voca: CSP + single-threaded ORT + step-tagged failures.

What these tests pin (see hidden_files/section106/worker-a-tinyvoca-spec.md):

* The app's own CSP (main.py CSP_VALUE) allows the three tiny-voca
  asset hosts for fetch/XHR and carries 'wasm-unsafe-eval' so the ORT
  + espeak wasm modules may compile — without 'unsafe-eval' (JS eval
  stays blocked) and without COOP/COEP (ORT 1.18.0 runs
  single-threaded; COEP would block the HF model fetch, whose CDN
  response carries no cross-origin-resource-policy header).
* The ORT loader pins numThreads = 1 and never references the threaded
  binary (onnxruntime-web 1.31.1 ships threaded-only and cannot even
  instantiate without cross-origin isolation; 1.18.0 is the newest
  release with ort-wasm-simd.wasm).
* Every pipeline failure carries a step (diacritize / frontend-tokens /
  espeak / ort-session / ort-run / ort-script / frontend-script), kept
  on TinyVoca.lastError, logged by tinyVocaSpeak, and passed through
  speakTinyVocaAwait so the fallback note can name it.

The Node-harness tests drive the REAL web/tts/tiny-voca.js in node
with a stubbed browser/ORT layer (fake document script loader, fake
fetch, fake ort + fake TinyVocaFrontend). All Arabic strings are
UNLISTED cases — none are the live-report examples.

Expected state on the UNFIXED tree: 3 pass (the no-COOP/COEP pin, the
happy path, the session retry) and 11 fail — the failures are the spec
not applied yet, not harness breakage. All 14 must pass after the
spec's edits 1-14 + the tts-assets branch step are applied.

Run: HF_HUB_OFFLINE=1 ~/aspirant-venv/bin/python -m pytest \
    tests/problem1_rag/test_fix106_tinyvoca.py -q -p no:cacheprovider
"""

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

WT = Path(__file__).resolve().parents[2]
MAIN_PY = WT / "main.py"
VERCEL_JSON = WT / "vercel.json"
TINYVOCA_JS = WT / "web" / "tts" / "tiny-voca.js"
ESPEAK_JS = WT / "web" / "tts" / "espeak.js"
INDEX_HTML = WT / "web" / "index.html"
# Phase 3: the tiny-voca client code moved out of web/index.html into
# web/js/tts.js — the step-tag markers below live there now.
TTS_JS = WT / "web" / "js" / "tts.js"

# Closed step vocabulary from the spec — the exact strings the
# orchestrator must tag failures with (and the note must display).
STEPS = [
    "ort-script",
    "frontend-script",
    "frontend-api",
    "frontend-supported",
    "diacritize",
    "frontend-tokens",
    "espeak",
    "ort-session",
    "ort-run",
]


def _csp_value():
    text = MAIN_PY.read_text(encoding="utf-8")
    m = re.search(r"CSP_VALUE\s*=\s*\((.*?)\)", text, re.DOTALL)
    assert m, "CSP_VALUE not found in main.py"
    return m.group(1)


# ------------------------------------------------------------------
# Static pins on the tree artifacts
# ------------------------------------------------------------------

def test_csp_allows_tinyvoca_hosts_and_wasm():
    csp = _csp_value()
    # WASM must be allowed to compile — narrow keyword only.
    assert "'wasm-unsafe-eval'" in csp
    assert "'unsafe-eval'" not in csp, "must not re-enable JS eval"
    # Every cross-origin fetch the pipeline makes must be allowed.
    for host in (
        "https://cdn.jsdelivr.net",       # tables, espeak data, ORT wasm
        "https://huggingface.co",         # model resolve URL (302 hop)
        "https://*.hf.co",                # model CDN redirect target
        "https://raw.githubusercontent.com",  # arz_dict (41 MB)
    ):
        assert host in csp, f"connect-src missing {host}"
    # The pre-existing allowances stay.
    assert "'self'" in csp
    assert "https://*.supabase.co" in csp


def test_no_coop_coep_headers_added():
    # Deliberate: no cross-origin isolation. ORT 1.18.0 single-threaded
    # needs none, and COEP: require-corp would block the HF model fetch.
    for path in (MAIN_PY, VERCEL_JSON):
        text = path.read_text(encoding="utf-8").lower()
        assert "cross-origin-opener-policy" not in text, path
        assert "cross-origin-embedder-policy" not in text, path


def test_ort_loader_pins_single_thread():
    text = TINYVOCA_JS.read_text(encoding="utf-8")
    assert re.search(r"numThreads\s*=\s*1", text), "numThreads must be pinned to 1"
    assert "ort-wasm-simd-threaded" not in text, (
        "the loader must never reference the threaded binary")
    # Loader URLs unchanged (harness check 481 pins them) — F13: the
    # jsDelivr URLs pin the tts-assets commit hash, not the branch ref
    # (the branch ref intermittently 403s on jsDelivr).
    assert "@cf283637da47513cf5841260ce0208c06bb5216d/ort/ort.min.js" in text
    assert 'executionProviders: ["wasm"]' in text


def test_step_tag_wiring_present():
    tv = TINYVOCA_JS.read_text(encoding="utf-8")
    assert "function _tag(" in tv
    assert "get lastError()" in tv
    assert "function diagnose(" in tv
    for step in STEPS:
        assert f'_tag("{step}"' in tv, f"step {step} never tagged in tiny-voca.js"
    assert "_classifyFrontendError" in tv
    tts = TTS_JS.read_text(encoding="utf-8")
    assert "[tiny-voca] failed at step=" in tts
    assert "step: r.step" in tts, "speakTinyVocaAwait must pass the step through"
    assert "tvFailStep" in tts, "live-voice note must name the failing step"
    assert "window.__tinyVocaLastError" in tts
    espeak = ESPEAK_JS.read_text(encoding="utf-8")
    # F16: fixed total cap → stall timeout (slow-but-alive
    # downloads must complete; Cache Storage after).
    assert "DATA_STALL_MS" in espeak
    assert "AbortController" in espeak


# ------------------------------------------------------------------
# Node harness: drive the real tiny-voca.js with stubbed browser/ORT
# ------------------------------------------------------------------

HARNESS = r"""
const fs = require('fs');
const scenario = JSON.parse(process.argv[2]);
const tvPath = process.argv[3];
const done = (o) => { fs.writeSync(1, JSON.stringify(o) + '\n'); process.exit(0); };

global.window = global;
const scriptFail = new Set(scenario.scriptFail || []);
let sessionCreateCalls = 0;

function defineGlobalsFor(url) {
  if (url.includes('ort.min.js')) {
    global.ort = {
      env: { wasm: {} },
      Tensor: class { constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; } },
      InferenceSession: {
        create: async (u, opts) => {
          sessionCreateCalls++;
          if (scenario.sessionCreate === 'fail') throw new Error(scenario.sessionCreateMessage || 'failed to fetch model');
          if (scenario.sessionCreate === 'fail-once' && sessionCreateCalls === 1) throw new Error('failed to fetch model');
          return { run: async (feeds) => {
            if (scenario.sessionRun === 'fail') throw new Error('inference failed');
            return { audio: { data: new Float32Array([0.1, -0.2, 0.05]) } };
          }};
        },
      },
    };
  } else if (url.includes('frontend.js')) {
    global.TinyVocaFrontend = {
      supported: () => true,
      textToTokenIds: async (text, voice) => {
        if (scenario.textToTokenIds === 'fail-espeak') throw new Error('espeak init failed: rc=1');
        if (scenario.textToTokenIds === 'fail-generic') throw new Error('failed to fetch table: HTTP 403');
        return { ids: [1, 18, 44, 2], stress: [0, 0, 1, 0], symbols: [], voiceIndex: 1, unknown: [] };
      },
    };
  } else if (url.includes('espeak.js')) {
    global.__tinyVocaEspeak = {
      verifyArzVoice: async () => {
        if (scenario.verifyArzVoice === 'fail') throw new Error('espeak init failed: rc=1');
      },
      phonemizeWords: async (words) => words.map(() => ''),
    };
  } else if (url.includes('gunzip.js')) {
    global.__tinyVocaGunzip = async (b) => '';
  }
}

global.document = {
  createElement(tag) {
    const el = { onload: null, onerror: null, _src: '' };
    Object.defineProperty(el, 'src', {
      set(u) { el._src = u; setTimeout(() => {
        if (scriptFail.has(u)) { if (el.onerror) el.onerror(new Error('load fail')); return; }
        defineGlobalsFor(u);
        if (el.onload) el.onload();
      }, 0); },
      get() { return el._src; },
    });
    return el;
  },
  head: { appendChild() {} },
  documentElement: { appendChild() {} },
};

global.fetch = async (url, opts) => {
  if (String(url).includes('/agent/diacritize')) {
    if (scenario.diacritize === 'fail500') return { ok: false, status: 500, json: async () => ({}) };
    if (scenario.diacritize === 'fail-empty') return { ok: true, status: 200, json: async () => ({}) };
    const body = JSON.parse(opts.body);
    return { ok: true, status: 200, json: async () => ({ diacritized_text: body.text }) };
  }
  throw new Error('unexpected fetch: ' + url);
};

require(tvPath);
const tv = global.TinyVoca;
if (!tv) done({ error: 'TinyVoca missing after load' });

(async () => {
  const action = scenario.action || 'synthesizeChunks';
  try {
    if (action === 'supported') {
      const ok = await tv.supported();
      done({ ok, lastError: tv.lastError || null, hasDiagnose: typeof tv.diagnose === 'function' });
    } else if (action === 'diagnose') {
      if (typeof tv.diagnose !== 'function') done({ error: 'missing:diagnose' });
      const r = await tv.diagnose();
      done({ result: r, lastError: tv.lastError || null });
    } else if (action === 'retry-session') {
      let first;
      try {
        await tv.synthesizeChunks(['البحر هادي والموج خفيف'], 'arzcs_female', () => {});
        first = { resolved: true };
      } catch (e) { first = { rejected: true, step: e.step || null, message: e.message }; }
      let second;
      try {
        const blobs = await tv.synthesizeChunks(['البحر هادي والموج خفيف'], 'arzcs_female', () => {});
        second = { resolved: true, blobs: blobs.length };
      } catch (e) { second = { rejected: true, step: e.step || null }; }
      done({ first, second });
    } else {
      let firstAudio = 0;
      const chunks = scenario.chunks || ['نص تجريبي للاختبار'];
      const blobs = await tv.synthesizeChunks(chunks, 'arzcs_female', () => { firstAudio++; });
      done({ resolved: true, blobs: blobs.length, firstAudio,
             blobType: blobs[0] instanceof Blob, lastError: tv.lastError || null });
    }
  } catch (e) {
    done({ rejected: true, step: e.step || null, message: e.message || String(e),
           lastError: tv.lastError || null });
  }
})().catch((e) => done({ harnessError: String(e && e.stack || e) }));
"""


def _run_node(scenario):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    with tempfile.TemporaryDirectory() as tmp:
        harness = Path(tmp) / "harness.cjs"
        harness.write_text(HARNESS, encoding="utf-8")
        proc = subprocess.run(
            [node, str(harness), json.dumps(scenario), str(TINYVOCA_JS)],
            capture_output=True, text=True, timeout=60,
        )
    assert proc.returncode == 0, f"node harness failed: {proc.stdout} {proc.stderr}"
    line = proc.stdout.strip().splitlines()[-1]
    return json.loads(line)


def test_diacritize_failure_reports_step():
    r = _run_node({"diacritize": "fail500",
                   "chunks": ["الجو جميل النهاردة والشمس طالعة"]})
    assert r.get("rejected") is True, r
    assert r.get("step") == "diacritize", r
    assert (r.get("lastError") or {}).get("step") == "diacritize", r


def test_diacritize_empty_reply_reports_step():
    r = _run_node({"diacritize": "fail-empty",
                   "chunks": ["الجو جميل النهاردة والشمس طالعة"]})
    assert r.get("rejected") is True, r
    assert r.get("step") == "diacritize", r


def test_espeak_failure_reports_step():
    r = _run_node({"textToTokenIds": "fail-espeak",
                   "chunks": ["أنا رايح السوق أشتري خضار"]})
    assert r.get("rejected") is True, r
    assert r.get("step") == "espeak", r
    assert (r.get("lastError") or {}).get("step") == "espeak", r


def test_frontend_tokens_failure_reports_step():
    r = _run_node({"textToTokenIds": "fail-generic",
                   "chunks": ["المذاكرة محتاجة تركيز وهدوء"]})
    assert r.get("rejected") is True, r
    assert r.get("step") == "frontend-tokens", r


def test_ort_session_failure_reports_step():
    r = _run_node({"sessionCreate": "fail",
                   "chunks": ["القطار وصل المحطة متأخر ساعة"]})
    assert r.get("rejected") is True, r
    assert r.get("step") == "ort-session", r


def test_ort_run_failure_reports_step():
    r = _run_node({"sessionRun": "fail",
                   "chunks": ["الولد الصغير بيلعب في الحديقة"]})
    assert r.get("rejected") is True, r
    assert r.get("step") == "ort-run", r


def test_happy_path_plays_first_chunk_first():
    r = _run_node({"chunks": ["صباح الخير يا جاري العزيز.", "عامل إيه النهاردة؟"]})
    assert r.get("resolved") is True, r
    assert r.get("blobs") == 2, r
    assert r.get("firstAudio") == 1, r
    assert r.get("blobType") is True, r


def test_ort_script_failure_reports_step():
    ort_url = ("https://cdn.jsdelivr.net/gh/mahmoud-montaser14/DocuMind-Full"
               "@cf283637da47513cf5841260ce0208c06bb5216d/ort/ort.min.js")
    r = _run_node({"action": "supported", "scriptFail": [ort_url]})
    assert r.get("ok") is False, r
    assert (r.get("lastError") or {}).get("step") == "ort-script", r


def test_diagnose_reports_espeak_step():
    r = _run_node({"action": "diagnose", "verifyArzVoice": "fail"})
    assert "error" not in r, r
    assert (r.get("result") or {}).get("ok") is False, r
    assert (r.get("result") or {}).get("step") == "espeak", r


def test_failed_session_does_not_poison_retry():
    # F16: session creation retries ONCE internally, so a
    # single transient create failure now resolves on the
    # first call; the no-poison property (a later call still
    # works) is unchanged.
    r = _run_node({"action": "retry-session", "sessionCreate": "fail-once"})
    assert (r.get("first") or {}).get("resolved") is True, r
    assert (r.get("second") or {}).get("resolved") is True, r
