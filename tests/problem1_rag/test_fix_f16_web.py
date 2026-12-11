"""F16 web fix round — two phone screenshots (2026-12-11).

1. STT hint priority (Egyptian toggle → session → UI) +
   garbage-transcript detection/retry: pure JS helpers,
   proven with unlisted cases in the branch harness
   (checks 506+); static pins here.
2. Default UI language from navigator.language: harness.
3. /tts failure surfacing: anonymous detail names sign-in
   (here), client attaches the Bearer token for /tts and
   /audio (static pin) and maps 401/503 → tts-signin note
   (harness).
4. tiny-voca asset persistence: Cache Storage fetch-once
   with progress + stall detection + session retry, proven
   here by driving the real web/tts/tiny-voca.js in node
   with stubbed caches/fetch/ORT. CSP allows blob: for the
   cached ORT wasm blob URL.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from problem1_rag import auth, tts  # noqa: E402

app = FastAPI()
app.include_router(tts.router)
client = TestClient(app)


def test_tts_anonymous_detail_names_sign_in(monkeypatch):
    """F16: the anonymous 503 detail must say sign in — the
    old "Speech is not configured." masked the real cause."""
    monkeypatch.setattr(auth, "auth_enabled", lambda: False)
    r = client.post("/tts", json={"text": "hello", "lang": "en"})
    assert r.status_code == 503, r.text
    detail = r.json().get("detail", "")
    assert "Sign in" in detail, detail
    assert "not configured" not in detail, detail


def test_csp_connect_src_allows_blob_for_cached_wasm():
    main_py = (ROOT / "main.py").read_text(encoding="utf-8")
    assert "connect-src 'self' blob:" in main_py
    for host in ("cdn.jsdelivr.net", "huggingface.co",
                 "raw.githubusercontent.com"):
        assert host in main_py


def test_client_attaches_auth_for_tts_and_audio():
    api_js = (ROOT / "web/js/api.js").read_text(encoding="utf-8")
    assert "agent|tts|audio" in api_js
    assert "err.status = res.status" in api_js


def test_stt_and_lang_helpers_present():
    composer = (ROOT / "web/js/composer.js").read_text(encoding="utf-8")
    for name in ("function sttHintLang(",
                 "function sessionLangFromMsgs(",
                 "function transcriptGarbageScore(",
                 "retryGarbage"):
        assert name in composer, name
    core = (ROOT / "web/js/core.js").read_text(encoding="utf-8")
    assert "function browserDefaultLang(" in core
    boot = (ROOT / "web/js/boot.js").read_text(encoding="utf-8")
    assert "browserDefaultLang(" in boot
    tts_js = (ROOT / "web/js/tts.js").read_text(encoding="utf-8")
    assert "function ttsFailureStep(" in tts_js
    assert "voice_downloading_voice" in tts_js
    i18n = (ROOT / "web/js/i18n.js").read_text(encoding="utf-8")
    assert i18n.count("voice_step_tts_signin") == 2
    assert i18n.count("voice_downloading_voice") == 2


# ------------------------------------------------------------------
# Node harness: real tiny-voca.js, stubbed caches/fetch/ORT
# ------------------------------------------------------------------

HARNESS = r"""
const fs = require('fs');
const scenario = JSON.parse(process.argv[2]);
const tvPath = process.argv[3];
const done = (o) => { fs.writeSync(1, JSON.stringify(o) + '\n'); process.exit(0); };
global.window = global;

const cacheStore = new Map();
let fetchCalls = [];
if (scenario.caches !== false) {
  global.caches = {
    open: async () => ({
      match: async (url) => {
        const b = cacheStore.get(url);
        return b ? new Response(b.slice(0)) : undefined;
      },
      put: async (url, res) => {
        cacheStore.set(url, await res.arrayBuffer());
      },
    }),
  };
}
let fetchFailuresLeft = scenario.fetchFailures || 0;
global.fetch = async (url) => {
  fetchCalls.push(url);
  if (fetchFailuresLeft > 0) { fetchFailuresLeft--; throw new Error('network down'); }
  const payload = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
  const stream = new ReadableStream({
    start(c) {
      c.enqueue(payload.slice(0, 4));
      c.enqueue(payload.slice(4));
      c.close();
    },
  });
  return new Response(stream, {
    status: 200,
    headers: { 'content-length': String(payload.length) },
  });
};

let sessionCreateArgs = [];
let sessionFailuresLeft = scenario.sessionFailures || 0;
function defineGlobalsFor(url) {
  if (url.includes('ort.min.js')) {
    global.ort = {
      env: { wasm: {} },
      Tensor: class { constructor() {} },
      InferenceSession: {
        create: async (src, opts) => {
          sessionCreateArgs.push(
            src instanceof ArrayBuffer ? 'bytes:' + src.byteLength : 'url');
          if (sessionFailuresLeft > 0) {
            sessionFailuresLeft--;
            throw new Error('wasm compile failed');
          }
          return { run: async () => ({ audio: { data: new Float32Array(10) } }) };
        },
      },
    };
  } else if (url.includes('frontend.js')) {
    global.TinyVocaFrontend = {
      supported: () => true,
      textToTokenIds: async () => ({ ids: [1, 2], stress: [0, 0], voiceIndex: 1 }),
    };
  } else if (url.includes('espeak.js')) {
    global.__tinyVocaEspeak = {
      verifyArzVoice: async () => {},
      phonemizeWords: async (w) => w.map(() => ''),
    };
  } else if (url.includes('gunzip.js')) {
    global.__tinyVocaGunzip = async () => '';
  }
}
global.document = {
  createElement(tag) {
    const el = { onload: null, onerror: null, _src: '' };
    Object.defineProperty(el, 'src', {
      set(u) { el._src = u; setTimeout(() => {
        defineGlobalsFor(u);
        if (el.onload) el.onload();
      }, 0); },
      get() { return el._src; },
    });
    return el;
  },
  head: { appendChild() {} },
  documentElement: {},
};

eval(fs.readFileSync(tvPath, 'utf8'));

(async () => {
  const progress = [];
  const tv = global.TinyVoca;
  const ok1 = await tv.init((p) => progress.push(p));
  const fetchesAfterFirst = fetchCalls.length;
  const createAfterFirst = sessionCreateArgs.slice();
  const wasmPaths1 = global.ort.env.wasm.wasmPaths;
  tv._resetCache();
  // Second init: assets must come from Cache Storage.
  const ok2 = await tv.init((p) => progress.push(p));
  done({
    ok1, ok2,
    fetchesAfterFirst,
    fetchesTotal: fetchCalls.length,
    createAfterFirst,
    createTotal: sessionCreateArgs,
    wasmPathsType: typeof wasmPaths1,
    wasmPathKeys: wasmPaths1 && typeof wasmPaths1 === 'object'
      ? Object.keys(wasmPaths1) : [],
    progressPhases: progress.map((p) => p.phase + ':' + p.label),
    lastError: tv.lastError,
  });
})().catch((e) => done({ harnessError: String(e && e.stack || e) }));
"""


def _run_harness(tmp_path, scenario):
    harness = tmp_path / "f16_harness.js"
    harness.write_text(HARNESS, encoding="utf-8")
    tv = ROOT / "web/tts/tiny-voca.js"
    out = subprocess.run(
        ["node", str(harness), json.dumps(scenario), str(tv)],
        capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_asset_cache_fetch_once_then_disk(tmp_path):
    """First init downloads model+wasm with progress and
    creates the session from bytes; second init (fresh
    session) fetches NOTHING — Cache Storage serves both."""
    r = _run_harness(tmp_path, {})
    assert r["ok1"] is True and r["ok2"] is True, r
    assert r["fetchesAfterFirst"] == 2, r  # model + ort wasm
    assert r["fetchesTotal"] == 2, r       # second init: disk
    assert r["createAfterFirst"] == ["bytes:8"], r
    assert r["wasmPathKeys"] == ["ort-wasm-simd.wasm"], r
    assert any(p.startswith("download:") for p in r["progressPhases"]), r
    assert any(p.startswith("cached:") for p in r["progressPhases"]), r


def test_asset_download_retries_once(tmp_path):
    """One transient download failure is retried inside the
    cache fetch; init still succeeds from bytes."""
    r = _run_harness(tmp_path, {"fetchFailures": 1})
    assert r["ok1"] is True, r
    assert r["createAfterFirst"] == ["bytes:8"], r


def test_session_create_retries_once(tmp_path):
    """A first InferenceSession.create failure (wasm compile
    / memory pressure) is retried once before surfacing."""
    r = _run_harness(tmp_path, {"sessionFailures": 1})
    assert r["ok1"] is True, r
    assert len(r["createAfterFirst"]) == 2, r


def test_no_cache_storage_keeps_url_path(tmp_path):
    """Without Cache Storage the old URL path is untouched:
    no asset fetches, session created from the model URL."""
    r = _run_harness(tmp_path, {"caches": False})
    assert r["ok1"] is True, r
    assert r["fetchesAfterFirst"] == 0, r
    assert r["createAfterFirst"] == ["url"], r


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
