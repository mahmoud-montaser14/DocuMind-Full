// Website tiny-voca TTS — in-browser Egyptian voice for DocuMind.
// Orchestrator only: it wires together the pieces the assets worker
// ships under /tts/ (ONNX Runtime Web, the compiled Dart frontend,
// espeak WASM data) and the server's /agent/diacritize endpoint.
// It never speaks by itself: the page (web/index.html) calls it from
// the audio surfaces, and any failure here must surface as a plain
// rejection so the caller can fall back to the server audio path
// (Orpheus -> gTTS) — never silence, never a crash.
//
// Pipeline (Mahmoud's spec, WEBSITE_TTS_PLAN.md; F15 latency
// round 2026-12-11 — "الصوت بيوصل متاخر قوي"):
//   raw text -> splitText() (SMALL first chunk, <=80 chars,
//   so first audio needs only a short diacritize+synthesize;
//   the rest in <=300-char chunks) -> POST /agent/diacritize
//   for EVERY chunk in PARALLEL -> synthesize in order while
//   earlier audio plays -> WAV Blobs queued in order.
//   onFirstAudio fires when chunk 1's audio is ready;
//   onChunk(blob, i) fires per chunk so the caller queues
//   gaplessly. Per-stage timings land on
//   window.__tinyVocaTimings (diacritize ms, synthesize ms,
//   time-to-first-audio) — his phone test reports numbers,
//   not impressions.
//
// Contracts (grounded in the Flutter demo's verified reports,
// ~/workspace/flutter-tiny-voca/docs/PHASE_B_REPORT.md and
// PHASE_E_REPORT.md, and app/lib/frontend/INPUT_CONTRACT.md):
//   - ONNX graph: inputs tokens int64 [1,N], stress int64 [1,N],
//     voice int64 [1], speed float32 [1]; outputs audio float32
//     [1, T] at 24000 Hz and durations int64 [1,N]; max 512 tokens.
//   - Voice index: 0 = arzcs_male, 1 = arzcs_female (read from
//     the checkpoint speakers=('arzcs_male','arzcs_female')).
//   - The frontend contract gives token ids AND real stress:
//     textToTokenIds(text, voice) -> Promise<{ids, stress,
//     symbols, voiceIndex, unknown}> — ids are the ONNX
//     `tokens`, stress is the frontend's real per-token stress
//     (Egyptian 1/2, English 0/1/2), voiceIndex is the ONNX
//     `voice` (0 = arzcs_male, 1 = arzcs_female). All three
//     are fed to the session as returned; a bare number[]
//     return is still accepted defensively (stress zeros).
//   - If the frontend also exposes synthesize(text, voice), it is
//     preferred over the token-id path (the assets worker owns
//     that choice); its return is normalised to a WAV Blob.
//   - Model file: Hugging Face Hub (see MODEL_URL below).
//     ort: jsDelivr pinned to commit cf283637da47513cf5841260ce0208c06bb5216d
//     (F13: the @tts-assets branch ref intermittently 403s — see
//     JSDELIVR_BASE below); gunzip.js loads before frontend.js (required).
//     espeak data: jsDelivr (same pinned commit), except arz_dict from
//     raw.githubusercontent.com (see web/tts/espeak.js).
//
// Chunking: sentence boundaries first; the FIRST chunk is
// capped small (FIRST_CHUNK_MAX_CHARS) for time-to-first-
// audio, the rest at REST_CHUNK_MAX_CHARS (F15 — a 600-char
// chunk made a <=200-char live-voice reply ONE chunk, so no
// sound came out until the whole reply was diacritized AND
// synthesized on the phone). A sentence over its cap cuts
// at an Arabic-comma clause when one sits in range, else at
// a word boundary — never mid-word, except a single word
// longer than the cap. Every chunk stays well under the
// /agent/diacritize 800-char input cap; the server chunker
// (problem1_rag/diacritize.py split_diacritize_chunks,
// <=600) remains the contract for server-side callers.
(function (global) {
  "use strict";

  // Hybrid asset hosts (2026-12-08 asset move — the in-repo tree made
  // the Vercel function bundle exceed 500 MB; see web/tts/README.md):
  //   - ONNX model: Hugging Face Hub (byte-identical, CORS *).
  //   - ORT + frontend tables + espeak data (except arz_dict):
  //     jsDelivr serving the orphan branch `tts-assets`, PINNED to
  //     the branch's commit cf283637da47513cf5841260ce0208c06bb5216d.
  //     F13 (2026-12-11): the branch ref `@tts-assets` intermittently
  //     403s on jsDelivr for ort.min.js (403 three times ~06:10 EET,
  //     200 minutes later, same URL) — the branch-name lookup is
  //     unreliable, so every jsDelivr asset URL pins the full commit
  //     hash, verified live 2026-12-11 (all assets 200/206 under the
  //     hash; the hash URL also returned 200 when the branch URL 403d).
  //     The assets are immutable, so pinning is correct — but if the
  //     assets ever change, update this hash to the new commit.
  //   - arz_dict (41 MB, over jsDelivr's 20 MB/file cap):
  //     raw.githubusercontent.com on the same branch (CORS *).
  // The small loader scripts (gunzip/espeak/frontend) stay in-repo.
  var JSDELIVR_BASE = "https://cdn.jsdelivr.net/gh/mahmoud-montaser14/DocuMind-Full@cf283637da47513cf5841260ce0208c06bb5216d";
  var MODEL_URL = "https://huggingface.co/oddadmix/tiny-voca-neural-egyptian-code-switching/resolve/main/tiny-voca-neural-egyptian-fp32.onnx";
  var ORT_SCRIPT_URL = "https://cdn.jsdelivr.net/gh/mahmoud-montaser14/DocuMind-Full@cf283637da47513cf5841260ce0208c06bb5216d/ort/ort.min.js";
  var ORT_WASM_PATH = JSDELIVR_BASE + "/ort/";
  var GUNZIP_SCRIPT_URL = "/tts/gunzip.js";
  var ESPEAK_SCRIPT_URL = "/tts/espeak.js";
  var FRONTEND_SCRIPT_URL = "/tts/frontend.js";
  var SAMPLE_RATE = 24000;
  var MAX_CHUNK_CHARS = 600;
  // F15 latency: the first chunk is small so first audio
  // waits on a short diacritize+synthesize only; the rest
  // stay large so a long overview does not explode into
  // dozens of diacritize calls against the LLM quota.
  var FIRST_CHUNK_MAX_CHARS = 80;
  var REST_CHUNK_MAX_CHARS = 300;
  var MAX_TOKENS = 512;
  var DEFAULT_VOICE = "arzcs_female";
  var VOICE_INDEX = { arzcs_male: 0, arzcs_female: 1 };
  // Token ids from the shared 84-symbol inventory
  // (INPUT_CONTRACT.md): <sp> separates words, 5-11 are pause
  // punctuation — the only safe cut points inside a token stream.
  var TOKEN_SP = 3;
  var TOKEN_PUNCT_MIN = 5;
  var TOKEN_PUNCT_MAX = 11;
  var LOAD_TIMEOUT_MS = 20000;
  // F16: session creation from cached bytes is fast; the old
  // 60 s cap covered the 23 MB model DOWNLOAD too, which at
  // the observed ~71 KB/s phone connection needs ~5-6 min —
  // it hard-failed with "تعذّر تحميل نموذج الصوت" every time.
  // Downloads now run through the asset cache below with
  // progress + stall detection; this timeout only bounds
  // ORT session creation itself (URL fallback path included).
  var SESSION_TIMEOUT_MS = 600000;
  var ORT_WASM_FILE = "ort-wasm-simd.wasm";
  var ASSET_CACHE_NAME = "documind-tinyvoca-v1";
  // A download that moves no bytes for this long is stalled,
  // however slow-but-alive it was before (71 KB/s is alive).
  var DOWNLOAD_STALL_MS = 60000;

  // §106 step tags: every pipeline failure carries a `step` so the
  // caller (and the console) can say WHICH stage failed instead of a
  // bare {ok:false}. The last failure is also kept on
  // TinyVoca.lastError = {step, message} for bug reports. _tag never
  // overwrites a step an inner stage already set (innermost wins).
  var _lastError = null;
  function _tag(step, err) {
    var e = err instanceof Error ? err : new Error(String(err));
    if (!e.step) e.step = step;
    _lastError = { step: e.step, message: e.message };
    return e;
  }

  // espeak failures surface through the Dart frontend as rejections
  // whose messages come from espeak.js ('espeak init failed: …',
  // 'espeak phonemize failed: …', 'espeak WASM aborted: …',
  // 'failed to fetch espeak data …', 'failed to load /tts/espeak_wasm.js').
  // Classify on those exact owned strings, not on user text.
  function _classifyFrontendError(e) {
    var m = (e && e.message) ? String(e.message) : "";
    return /espeak/i.test(m) ? "espeak" : "frontend-tokens";
  }

  var _scriptCache = {};
  var _supportedCache = null; // null = unchecked, else boolean
  var _sessionPromise = null;
  var _diacritizeCache = new Map();
  var _progressListener = null;

  function _isFn(v) { return typeof v === "function"; }

  // F16 asset persistence (phone screenshot 2026-12-11): the
  // model (23 MB, Hugging Face), the ORT wasm and the espeak
  // data (41 MB arz_dict) relied on the HTTP cache — the HF
  // resolve 302 to a signed CDN URL is cache-unfriendly, so
  // slow connections re-downloaded and timed out. Assets now
  // fetch ONCE through Cache Storage and serve from disk
  // after, with download progress reported to the page
  // (init(onProgress) / setProgressListener) instead of a
  // silent wait ending in a hard failure. No Cache Storage
  // (old browser, node harness) → null, and callers keep
  // their previous URL/fetch path unchanged.
  function setProgressListener(fn) {
    _progressListener = _isFn(fn) ? fn : null;
  }
  function _reportProgress(label, loaded, total, cached) {
    if (!_progressListener) return;
    try {
      _progressListener({
        phase: cached ? "cached" : "download",
        label: label,
        loaded: loaded,
        total: total || 0,
        fraction: total ? Math.min(1, loaded / total) : 0,
      });
    } catch (e) { /* a listener must never fail a download */ }
  }
  function _assetCacheAvailable() {
    return typeof caches !== "undefined" && caches &&
      _isFn(caches.open) && typeof fetch === "function";
  }
  async function _fetchWithProgress(url, label) {
    var ctrl = (typeof AbortController !== "undefined")
      ? new AbortController() : null;
    var stallTimer = null;
    var armStall = function () {
      if (!ctrl) return;
      if (stallTimer) clearTimeout(stallTimer);
      stallTimer = setTimeout(function () { ctrl.abort(); },
        DOWNLOAD_STALL_MS);
    };
    try {
      armStall();
      var res = await fetch(url, ctrl ? { signal: ctrl.signal } : undefined);
      if (!res.ok) throw new Error("HTTP " + res.status + " for " + url);
      var total = parseInt(
        (res.headers && res.headers.get &&
          res.headers.get("content-length")) || "0", 10) || 0;
      if (!res.body || !_isFn(res.body.getReader)) {
        var buf0 = await res.arrayBuffer();
        _reportProgress(label, buf0.byteLength, total || buf0.byteLength);
        return buf0;
      }
      var reader = res.body.getReader();
      var chunks = [];
      var loaded = 0;
      for (;;) {
        var part = await reader.read();
        if (part.done) break;
        armStall(); // bytes moved — slow is alive, stalled is not
        chunks.push(part.value);
        loaded += part.value.byteLength;
        _reportProgress(label, loaded, total);
      }
      var out = new Uint8Array(loaded);
      var off = 0;
      for (var i = 0; i < chunks.length; i++) {
        out.set(chunks[i], off);
        off += chunks[i].byteLength;
      }
      return out.buffer;
    } finally {
      if (stallTimer) clearTimeout(stallTimer);
    }
  }
  // Bytes for an immutable asset URL, Cache Storage first.
  // One retry on a failed download (transient network), then
  // null so the caller falls back to its old path — a cache
  // problem must never break the voice outright.
  async function _fetchCachedBytes(url, label) {
    if (!_assetCacheAvailable()) return null;
    var cache = null;
    try {
      cache = await caches.open(ASSET_CACHE_NAME);
      var hit = await cache.match(url);
      if (hit) {
        var hitBuf = await hit.arrayBuffer();
        _reportProgress(label, hitBuf.byteLength, hitBuf.byteLength, true);
        return hitBuf;
      }
    } catch (e) { cache = null; }
    var lastErr = null;
    for (var attempt = 0; attempt < 2; attempt++) {
      try {
        var buf = await _fetchWithProgress(url, label);
        if (cache) {
          try {
            await cache.put(url, new Response(buf.slice(0)));
          } catch (e) { /* quota: serve uncached this time */ }
        }
        return buf;
      } catch (e) { lastErr = e; }
    }
    try {
      if (typeof console !== "undefined" && console.error) {
        console.error("[tiny-voca] asset download failed " + url +
          ": " + ((lastErr && lastErr.message) || lastErr));
      }
    } catch (e) {}
    return null;
  }

  function _loadScript(url) {
    if (_scriptCache[url]) return _scriptCache[url];
    var p = new Promise(function (resolve, reject) {
      if (typeof document === "undefined" || !document.createElement) {
        reject(new Error("tiny-voca: no document to load " + url));
        return;
      }
      var s = document.createElement("script");
      var done = false;
      var timer = setTimeout(function () {
        if (!done) { done = true; reject(new Error("tiny-voca: timed out loading " + url)); }
      }, LOAD_TIMEOUT_MS);
      s.onload = function () { if (!done) { done = true; clearTimeout(timer); resolve(); } };
      s.onerror = function () { if (!done) { done = true; clearTimeout(timer); reject(new Error("tiny-voca: failed to load " + url)); } };
      s.src = url;
      s.async = true;
      (document.head || document.documentElement).appendChild(s);
    });
    // A rejected load must not poison the cache: a later retry
    // (e.g. after the network recovers) gets a fresh attempt.
    p.catch(function () { delete _scriptCache[url]; });
    _scriptCache[url] = p;
    return p;
  }

  function _withTimeout(promise, ms, message) {
    return Promise.race([
      promise,
      new Promise(function (_, reject) {
        setTimeout(function () { reject(new Error(message)); }, ms);
      }),
    ]);
  }

  // Cut ONE over-cap string into [head, tail]: head <= cap,
  // cut after an Arabic comma when one sits in [30, cap]
  // (a clause pause sounds natural and starts fast), else
  // at the last word boundary within the cap. A single word
  // longer than the cap is hard-cut (the only mid-word cut).
  function _cutPiece(str, cap) {
    if (str.length <= cap) return [str, ""];
    var window = str.slice(0, cap + 1);
    var comma = window.lastIndexOf("،");
    if (comma >= 30) {
      return [str.slice(0, comma + 1).trim(),
              str.slice(comma + 1).trim()];
    }
    var space = window.lastIndexOf(" ");
    if (space > 0) {
      return [str.slice(0, space).trim(),
              str.slice(space + 1).trim()];
    }
    return [str.slice(0, cap), str.slice(cap).trim()];
  }

  // Split raw text into synthesis chunks (F15): the FIRST
  // chunk packs whole sentences up to FIRST_CHUNK_MAX_CHARS
  // (a longer first sentence is clause/word-cut), the rest
  // pack up to REST_CHUNK_MAX_CHARS. Sentence boundaries
  // first (Arabic + Latin terminators); never mid-word
  // except a single word over the cap. Chunks joined with
  // single spaces reconstruct the normalised text.
  function splitText(text) {
    var s = String(text == null ? "" : text).replace(/\s+/g, " ").trim();
    if (!s) return [];
    // Sentences keep their terminator; a trailing fragment
    // without one is a sentence too.
    var sentences = s.match(/[^.!?؟۔…]+[.!?؟۔…]*/g) || [s];
    var chunks = [];
    var cur = "";
    var cap = FIRST_CHUNK_MAX_CHARS;
    function flush() {
      var t = cur.trim();
      if (t) {
        chunks.push(t);
        cap = REST_CHUNK_MAX_CHARS;
      }
      cur = "";
    }
    for (var i = 0; i < sentences.length; i++) {
      var sentence = sentences[i].trim();
      if (!sentence) continue;
      while (sentence.length > cap) {
        if (cur) {
          // Fill the current chunk with the head of this
          // sentence instead of flushing a tiny chunk alone
          // ("تمام." + a long sentence must not make chunk 1
          // four chars of audio and then a gap).
          var room = cap - cur.length - 1;
          if (room >= 30) {
            var fill = _cutPiece(sentence, room);
            cur = cur + " " + fill[0];
            sentence = fill[1];
            flush();
          } else {
            flush();
          }
          continue;
        }
        var cut = _cutPiece(sentence, cap);
        chunks.push(cut[0]);
        cap = REST_CHUNK_MAX_CHARS;
        sentence = cut[1];
      }
      if (!sentence) continue;
      if (cur && (cur + " " + sentence).length > cap) flush();
      cur = cur ? cur + " " + sentence : sentence;
    }
    flush();
    return chunks;
  }

  async function _ensureOrt() {
    if (global.ort && global.ort.InferenceSession) return global.ort;
    await _loadScript(ORT_SCRIPT_URL);
    if (!global.ort || !global.ort.InferenceSession) {
      throw new Error("tiny-voca: ONNX Runtime Web did not load");
    }
    try {
      if (global.ort.env && global.ort.env.wasm) {
        global.ort.env.wasm.wasmPaths = ORT_WASM_PATH;
        // §106: pin 1 thread. onnxruntime-web 1.18.0 ships a real
        // single-threaded build (ort-wasm-simd.wasm); with
        // numThreads=1 the loader picks it, so no SharedArrayBuffer,
        // no proxy worker and no COOP/COEP are needed. The 1.31.1
        // threaded-only build cannot even instantiate on a page
        // that is not cross-origin isolated.
        global.ort.env.wasm.numThreads = 1;
      }
    } catch (e) { /* wasm path hint is best-effort */ }
    return global.ort;
  }

  async function _ensureFrontend() {
    if (global.TinyVocaFrontend) return global.TinyVocaFrontend;
    // Load order (web/tts/README.md §5): gunzip.js -> espeak.js
    // -> frontend.js -> ort.min.js. espeak.js installs
    // window.__tinyVocaEspeak, which the compiled frontend's
    // WasmEspeakBridge calls during textToTokenIds — it must
    // load before the first textToTokenIds call. (Coordinator
    // assembly fix: no code loaded espeak.js at all, so the
    // Egyptian option would have stayed hidden at runtime.)
    await _loadScript(GUNZIP_SCRIPT_URL);
    await _loadScript(ESPEAK_SCRIPT_URL);
    await _loadScript(FRONTEND_SCRIPT_URL);
    if (!global.TinyVocaFrontend) {
      throw new Error("tiny-voca: frontend bridge did not load");
    }
    return global.TinyVocaFrontend;
  }

  // Feature-detect EVERY piece. Any failure -> false, never
  // throw: the page hides the Egyptian voice option instead.
  // Checked lazily on the first audio action; the result is
  // cached (the page also caches it).
  async function supported() {
    if (_supportedCache !== null) return _supportedCache;
    var ok = false;
    try {
      if (typeof WebAssembly === "undefined") throw _tag("ort-script", new Error("no WebAssembly"));
      try {
        await _ensureOrt();
      } catch (e) { throw _tag("ort-script", e); }
      var fe;
      try {
        fe = await _ensureFrontend();
      } catch (e) { throw _tag("frontend-script", e); }
      if (!_isFn(fe.textToTokenIds) && !_isFn(fe.synthesize)) {
        throw _tag("frontend-api", new Error("frontend exposes neither textToTokenIds nor synthesize"));
      }
      if (_isFn(fe.supported)) {
        var r;
        try {
          r = fe.supported();
          if (r && _isFn(r.then)) r = await r;
        } catch (e) { throw _tag("frontend-supported", e); }
        if (r === false) throw _tag("frontend-supported", new Error("frontend reports unsupported"));
      }
      ok = true;
    } catch (e) {
      // _tag never overwrites a step an inner stage already set
      // (innermost wins); an untagged error here is the
      // no-WebAssembly case, which is an ort-script failure.
      _tag(e.step || "ort-script", e);
      ok = false;
    }
    _supportedCache = ok;
    return ok;
  }

  function _resetCache() {
    _supportedCache = null;
    _sessionPromise = null;
    _diacritizeCache = new Map();
    _lastError = null;
  }

  // Warm espeak (module load + 41 MB arz_dict fetch + init)
  // without speaking. Idempotent — espeak.js caches its
  // ready promise, so a warm-up and the first real
  // synthesize share one load. Failures tag step "espeak".
  async function _warmEspeak() {
    var es = global.__tinyVocaEspeak;
    if (es && _isFn(es.verifyArzVoice)) {
      try {
        // F16: 41 MB arz_dict at ~71 KB/s needs ~10 min on
        // first download (cached after); the old 180 s cap
        // failed slow connections that were still alive.
        // Stall detection inside the fetch is the real guard.
        await _withTimeout(es.verifyArzVoice(), 900000,
          "tiny-voca: timed out verifying the espeak voice");
      } catch (e) { throw _tag("espeak", e); }
    }
  }

  // Warm EVERYTHING synthesis needs (scripts + espeak data
  // + model session) without speaking. Returns true when
  // synthesis is ready, false otherwise (the failing step
  // is on TinyVoca.lastError). F15: espeak used to load
  // lazily on the first synthesize of a page load — the
  // 41 MB dict fetch landed mid-voice-turn; warming it here
  // (opt-in: Egyptian toggle ON) moves that cost to the
  // toggle tap, in parallel with the model session.
  async function init(onProgress) {
    if (_isFn(onProgress)) setProgressListener(onProgress);
    try {
      if (!(await supported())) return false;
      await Promise.all([_ensureSession(), _warmEspeak()]);
      return true;
    } catch (e) {
      return false;
    }
  }

  // Diagnose the full chain without speaking: scripts + espeak voice
  // (module load + 41 MB arz_dict fetch + init) + ORT session.
  // Returns {ok:true} or {ok:false, step, message}. Use from the
  // console (TinyVoca.diagnose()) when the voice fails, instead of
  // guessing which stage broke. The espeak probe is here, NOT in
  // supported(), so the support gate stays fast.
  async function diagnose() {
    try {
      if (!(await supported())) {
        return { ok: false, step: (_lastError && _lastError.step) || "unknown", message: (_lastError && _lastError.message) || "" };
      }
      await _warmEspeak();
      await _ensureSession();
      return { ok: true };
    } catch (e) {
      if (!e.step) _tag("unknown", e);
      return { ok: false, step: e.step || "unknown", message: e.message || "" };
    }
  }

  function _ensureSession() {
    if (_sessionPromise) return _sessionPromise;
    _sessionPromise = (async function () {
      var ort = await _ensureOrt();
      // F16: model + ORT wasm through the asset cache
      // (progress + disk persistence), in parallel. Either
      // coming back null (no Cache Storage / download
      // failed) keeps the previous URL path for that piece.
      var fetched = await Promise.all([
        _fetchCachedBytes(MODEL_URL, "model"),
        _fetchCachedBytes(ORT_WASM_PATH + ORT_WASM_FILE, "ort-wasm"),
      ]);
      var modelBytes = fetched[0];
      var wasmBytes = fetched[1];
      if (wasmBytes && ort.env && ort.env.wasm &&
          typeof URL !== "undefined" && _isFn(URL.createObjectURL)) {
        try {
          var wasmUrl = URL.createObjectURL(
            new Blob([wasmBytes], { type: "application/wasm" }));
          var paths = {};
          paths[ORT_WASM_FILE] = wasmUrl;
          ort.env.wasm.wasmPaths = paths;
        } catch (e) { /* string path hint stays */ }
      }
      var create = function () {
        return _withTimeout(
          ort.InferenceSession.create(
            modelBytes || MODEL_URL, { executionProviders: ["wasm"] }),
          SESSION_TIMEOUT_MS,
          "tiny-voca: timed out loading the model"
        );
      };
      try {
        return await create();
      } catch (firstErr) {
        // F16 session-creation retry: one fresh attempt
        // (transient wasm compile / memory pressure on the
        // phone) before the failure surfaces as ort-session.
        try {
          return await create();
        } catch (e) { throw _tag("ort-session", e); }
      }
    })();
    _sessionPromise.catch(function () { _sessionPromise = null; });
    return _sessionPromise;
  }

  // POST /agent/diacritize for one chunk. The server worker
  // owns the endpoint; the response shape is read defensively
  // (diacritized_text wins, then diacritized / text / result).
  // A failure rejects — the caller falls back to server audio
  // rather than synthesising undiacritized text (the phone
  // test proved diacritized text sounds much better). Results
  // are cached per chunk text (repeated overviews re-use them).
  async function _diacritizeChunk(text) {
    var key = String(text);
    if (_diacritizeCache.has(key)) return _diacritizeCache.get(key);
    var body = { text: key };
    var d;
    try {
      if (global.api && _isFn(global.api)) {
        d = await global.api("/agent/diacritize", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
      } else {
        var res = await fetch("/agent/diacritize", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        if (!res.ok) throw new Error("tiny-voca: diacritize failed (" + res.status + ")");
        d = await res.json();
      }
      var out = d && (d.diacritized_text || d.diacritized || d.text || d.result);
      if (typeof out !== "string" || !out.trim()) {
        throw new Error("tiny-voca: diacritize returned no text");
      }
    } catch (e) { throw _tag("diacritize", e); }
    _diacritizeCache.set(key, out);
    return out;
  }

  function _floatToWav(samples, sampleRate) {
    var n = samples.length;
    // Peak-normalise to 0.99 when the utterance clips (the
    // ONNX contract's rule); otherwise write as-is.
    var peak = 0;
    for (var k = 0; k < n; k++) {
      var a = samples[k] < 0 ? -samples[k] : samples[k];
      if (a > peak) peak = a;
    }
    var gain = peak > 1 ? 0.99 / peak : 1;
    var buf = new ArrayBuffer(44 + n * 2);
    var v = new DataView(buf);
    function wstr(off, s) { for (var i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i)); }
    wstr(0, "RIFF");
    v.setUint32(4, 36 + n * 2, true);
    wstr(8, "WAVE");
    wstr(12, "fmt ");
    v.setUint32(16, 16, true);
    v.setUint16(20, 1, true); // PCM
    v.setUint16(22, 1, true); // mono
    v.setUint32(24, sampleRate, true);
    v.setUint32(28, sampleRate * 2, true);
    v.setUint16(32, 2, true);
    v.setUint16(34, 16, true);
    wstr(36, "data");
    v.setUint32(40, n * 2, true);
    for (var i = 0; i < n; i++) {
      var x = samples[i] * gain;
      if (x > 1) x = 1;
      else if (x < -1) x = -1;
      v.setInt16(44 + i * 2, x < 0 ? x * 0x8000 : x * 0x7fff, true);
    }
    return new Blob([buf], { type: "audio/wav" });
  }

  // Cut a token stream into <=MAX_TOKENS pieces at word
  // boundaries (<sp> / pause punctuation). A 600-char chunk
  // can exceed the graph's 512-token cap in dense Arabic;
  // cutting mid-word would corrupt the phonemes, so the cut
  // falls back to the last word boundary seen, else the cap.
  function _splitTokens(ids) {
    var pieces = [];
    var start = 0;
    while (start < ids.length) {
      if (ids.length - start <= MAX_TOKENS) { pieces.push(ids.slice(start)); break; }
      var end = start + MAX_TOKENS;
      var cut = -1;
      for (var i = end - 1; i > start; i--) {
        if (ids[i] === TOKEN_SP || (ids[i] >= TOKEN_PUNCT_MIN && ids[i] <= TOKEN_PUNCT_MAX)) { cut = i + 1; break; }
      }
      if (cut <= start) cut = end;
      pieces.push(ids.slice(start, cut));
      start = cut;
    }
    return pieces;
  }

  async function _synthesizeTokens(tokenIds, voice, stressIn, voiceIndexIn) {
    var ort = await _ensureOrt();
    var session = await _ensureSession();
    var voiceIdx = (typeof voiceIndexIn === "number")
      ? voiceIndexIn
      : (VOICE_INDEX[voice] !== undefined ? VOICE_INDEX[voice] : VOICE_INDEX[DEFAULT_VOICE]);
    var waves = [];
    var pieces = _splitTokens(tokenIds);
    for (var p = 0; p < pieces.length; p++) {
      var ids = pieces[p];
      var n = ids.length;
      // Stress comes from the frontend when it gave one of
      // matching length; otherwise zeros (unstressed) — the
      // token stream is cut at word boundaries, so the stress
      // slice stays aligned with its tokens.
      var stressVals;
      if (Array.isArray(stressIn) && stressIn.length === tokenIds.length) {
        var off = 0;
        for (var q = 0; q < p; q++) off += pieces[q].length;
        stressVals = stressIn.slice(off, off + n);
      } else {
        stressVals = new Array(n).fill(0);
      }
      var feeds = {
        tokens: new ort.Tensor("int64", new BigInt64Array(ids.map(function (x) { return BigInt(x); })), [1, n]),
        stress: new ort.Tensor("int64", new BigInt64Array(stressVals.map(function (x) { return BigInt(x); })), [1, n]),
        voice: new ort.Tensor("int64", new BigInt64Array([BigInt(voiceIdx)]), [1]),
        speed: new ort.Tensor("float32", new Float32Array([1.0]), [1]),
      };
      var results = await session.run(feeds);
      var out = results.audio || results[Object.keys(results)[0]];
      if (!out || !out.data) throw new Error("tiny-voca: model returned no audio");
      waves.push(out.data);
    }
    var total = 0;
    for (var i = 0; i < waves.length; i++) total += waves[i].length;
    var all = new Float32Array(total);
    var off = 0;
    for (var j = 0; j < waves.length; j++) { all.set(waves[j], off); off += waves[j].length; }
    return _floatToWav(all, SAMPLE_RATE);
  }

  // Synthesize already-diacritized text -> WAV Blob.
  // Prefer the frontend's own synthesize() when it exists;
  // otherwise token ids + the ONNX session (see header).
  async function synthesize(diacritizedText, voice) {
    var text = String(diacritizedText == null ? "" : diacritizedText).trim();
    if (!text) throw new Error("tiny-voca: nothing to synthesize");
    var v = voice || DEFAULT_VOICE;
    var fe = await _ensureFrontend();
    if (_isFn(fe.synthesize)) {
      var r;
      try {
        r = await fe.synthesize(text, v);
      } catch (e) { throw _tag(_classifyFrontendError(e), e); }
      if (r instanceof Blob) return r;
      if (r instanceof ArrayBuffer) return new Blob([r], { type: "audio/wav" });
      if (r && r.data instanceof Float32Array) return _floatToWav(r.data, SAMPLE_RATE);
      if (r instanceof Float32Array) return _floatToWav(r, SAMPLE_RATE);
      throw _tag("frontend-tokens", new Error("tiny-voca: frontend synthesize returned an unknown type"));
    }
    if (!_isFn(fe.textToTokenIds)) throw _tag("frontend-tokens", new Error("tiny-voca: frontend has no textToTokenIds"));
    var res;
    try {
      res = await fe.textToTokenIds(text, v);
    } catch (e) { throw _tag(_classifyFrontendError(e), e); }
    // As built, the frontend resolves {ids, stress, symbols,
    // voiceIndex, unknown}; a bare number[] is still accepted.
    var ids = Array.isArray(res) ? res : (res && res.ids);
    var stress = (res && !Array.isArray(res)) ? res.stress : null;
    var voiceIndex = (res && !Array.isArray(res)) ? res.voiceIndex : null;
    if (!Array.isArray(ids) || !ids.length) throw _tag("frontend-tokens", new Error("tiny-voca: frontend returned no tokens"));
    try {
      return await _synthesizeTokens(ids, v, stress, voiceIndex);
    } catch (e) { throw _tag("ort-run", e); }
  }

  function _nowMs() {
    return (typeof performance !== "undefined" && performance.now)
      ? performance.now() : Date.now();
  }

  // Full pipeline for raw text (F15 latency): fire EVERY
  // chunk's diacritize POST in parallel up front, then
  // synthesize in order — chunk 1 (small, see splitText)
  // plays via onFirstAudio as soon as it exists while the
  // rest are still diacritizing/synthesising, and onChunk
  // hands each later blob to the caller the moment it is
  // ready so playback queues gaplessly. Resolves to all
  // blobs in order. Rejects on the FIRST failure in chunk
  // order (diacritize or synthesis) — blobs already handed
  // to onFirstAudio/onChunk keep playing (partial); a
  // first-chunk failure rejects with nothing played.
  // Per-stage timings are recorded on
  // window.__tinyVocaTimings and logged, success or failure.
  async function synthesizeChunks(chunks, voice, onFirstAudio, onChunk) {
    var list = Array.isArray(chunks) ? chunks.slice() : splitText(chunks);
    if (!list.length) throw new Error("tiny-voca: nothing to synthesize");
    var v = voice || DEFAULT_VOICE;
    var t0 = _nowMs();
    var timings = {
      startedAt: Date.now(),
      chunks: list.map(function (c) {
        return { chars: c.length, diacritizeMs: null, synthesizeMs: null };
      }),
      timeToFirstAudioMs: null,
      totalMs: null,
    };
    // Parallel diacritize: chunk N's LLM call no longer waits
    // for chunk N-1's synthesis. The no-op catch marks each
    // promise handled; awaiting it below still throws in
    // chunk order, so failure semantics are unchanged.
    var diaPromises = list.map(function (chunk, i) {
      var started = _nowMs();
      var p = _diacritizeChunk(chunk).then(function (dia) {
        timings.chunks[i].diacritizeMs = Math.round(_nowMs() - started);
        return dia;
      });
      p.catch(function () {});
      return p;
    });
    var blobs = [];
    try {
      for (var i = 0; i < list.length; i++) {
        var dia = await diaPromises[i];
        var synthStart = _nowMs();
        var blob = await synthesize(dia, v);
        timings.chunks[i].synthesizeMs = Math.round(_nowMs() - synthStart);
        blobs.push(blob);
        if (i === 0) {
          timings.timeToFirstAudioMs = Math.round(_nowMs() - t0);
          if (_isFn(onFirstAudio)) {
            try { onFirstAudio(blob); } catch (e) { /* a listener must never fail synthesis */ }
          }
        }
        if (_isFn(onChunk)) {
          try { onChunk(blob, i); } catch (e) { /* a listener must never fail synthesis */ }
        }
      }
      return blobs;
    } finally {
      timings.totalMs = Math.round(_nowMs() - t0);
      try { global.__tinyVocaTimings = timings; } catch (e) {}
      try {
        if (typeof console !== "undefined" && console.info) {
          console.info("[tiny-voca] timings " + JSON.stringify(timings));
        }
      } catch (e) {}
    }
  }

  global.TinyVoca = {
    supported: supported,
    init: init,
    diagnose: diagnose,
    get lastError() { return _lastError; },
    synthesize: synthesize,
    synthesizeChunks: synthesizeChunks,
    splitText: splitText,
    _diacritizeChunk: _diacritizeChunk,
    _fetchCachedBytes: _fetchCachedBytes,
    setProgressListener: setProgressListener,
    _resetCache: _resetCache,
    MODEL_URL: MODEL_URL,
    JSDELIVR_BASE: JSDELIVR_BASE,
    ORT_SCRIPT_URL: ORT_SCRIPT_URL,
    GUNZIP_SCRIPT_URL: GUNZIP_SCRIPT_URL,
    ESPEAK_SCRIPT_URL: ESPEAK_SCRIPT_URL,
    FRONTEND_SCRIPT_URL: FRONTEND_SCRIPT_URL,
    SAMPLE_RATE: SAMPLE_RATE,
    MAX_CHUNK_CHARS: MAX_CHUNK_CHARS,
    FIRST_CHUNK_MAX_CHARS: FIRST_CHUNK_MAX_CHARS,
    REST_CHUNK_MAX_CHARS: REST_CHUNK_MAX_CHARS,
    MAX_TOKENS: MAX_TOKENS,
    DEFAULT_VOICE: DEFAULT_VOICE,
    VOICES: ["arzcs_female", "arzcs_male"],
  };
})(typeof window !== "undefined" ? window : this);
