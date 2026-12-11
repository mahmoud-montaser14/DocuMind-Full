// window.__tinyVocaEspeak — glue between the espeak-ng fork (WASM) and the
// Dart frontend (web/tts/frontend.js, WasmEspeakBridge).
//
// What it does, in order:
//   1. Loads the Emscripten module (web/tts/espeak_wasm.js + espeak_wasm.wasm).
//   2. Fetches the fork voice data — the 5 small files from jsDelivr
//      (@tts-assets branch), arz_dict (41 MB, over jsDelivr's 20 MB/file
//      cap) from raw.githubusercontent.com — and writes it into the
//      module's MEMFS at /espeak-ng-data/ (single copy of the data —
//      the fetched files are the ONLY copy; nothing is preloaded into
//      the build).
//   3. Calls tv_espeak_init('/espeak-ng-data'), which selects the fork's
//      `arz` voice (SetVoiceByName("arz")). Init FAILS on a stock espeak-ng
//      data dir (no `arz` voice), so a successful init IS the fork check —
//      there is no silent fallback to a wrong voice.
//
// Contract (see web/tts/README.md §3.3; consumed by frontend.js):
//   window.__tinyVocaEspeak = {
//     phonemizeWords: (words: string[]) => Promise<string[]>,
//     verifyArzVoice: () => Promise<void>,
//   }
// phonemizeWords returns IPA strings aligned 1:1 with `words` ("" for empty
// inputs) — exactly the `--ipa` output of `espeak-ng -xq --ipa -v arz`.
// verifyArzVoice resolves only if the fork's `arz` voice came up.
//
// Timing: the object is installed synchronously when this script runs, so
// TinyVocaFrontend.supported() turns true as soon as espeak.js loads. The
// module load + data fetch + init happen lazily on the FIRST method call and
// are shared afterwards (one `ready` promise). If the .wasm fails to load
// or init fails, the methods reject with the underlying error — supported()
// stays true in that corner, the rejection is the signal. Load order on the
// page: gunzip.js -> espeak.js -> frontend.js (see README §3).
//
// The module is the Emscripten MAIN_MODULE build of the Phase C wrapper
// (native/src/tinyvoca_espeak.c, tv_espeak_* API) around the fork's
// libespeak-ng, built with -s FORCE_FILESYSTEM=1 and FS exported
// (see web/tts/wasm-build/CMakeLists.txt). No threads: the wrapper's mutex
// is a single-threaded no-op under Emscripten, and the build does not use
// -pthread, so no SharedArrayBuffer / COOP-COEP headers are needed.
(function () {
  'use strict';

  // Hybrid hosts (2026-12-08 asset move): the 5 small files come from
  // jsDelivr pinned to commit cf283637da47513cf5841260ce0208c06bb5216d
  // (F13: the @tts-assets branch ref intermittently 403s on jsDelivr);
  // arz_dict (41 MB) exceeds jsDelivr's 20 MB/file cap and comes from
  // raw.githubusercontent.com instead.
  var DATA_BASE = 'https://cdn.jsdelivr.net/gh/mahmoud-montaser14/DocuMind-Full@cf283637da47513cf5841260ce0208c06bb5216d/assets/espeak';
  var DATA_URLS = {
    'arz_dict': 'https://raw.githubusercontent.com/mahmoud-montaser14/DocuMind-Full/tts-assets/assets/espeak/arz_dict',
  };
  var DATA_DIR = '/espeak-ng-data';
  var DATA_FILES = [
    'arz_dict',
    'intonations',
    'phondata',
    'phonindex',
    'phontab',
    'lang/sem/arz',
  ];
  var MODULE_URL = '/tts/espeak_wasm.js';

  var ready = null; // Promise<Module> — module loaded + data staged + init done

  function loadModuleScript() {
    return new Promise(function (resolve, reject) {
      var s = document.createElement('script');
      s.src = MODULE_URL;
      s.onload = function () { resolve(); };
      s.onerror = function () {
        reject(new Error('failed to load ' + MODULE_URL));
      };
      document.head.appendChild(s);
    });
  }

  // Per-file fetch guard: the 41 MB arz_dict on a mobile
  // network must fail loudly instead of hanging first
  // synthesis forever (script loads have a 20 s timeout;
  // data fetches had none). F16: this is a STALL timeout
  // (no bytes for this long), not a total cap — at the
  // observed ~71 KB/s the dict legitimately needs ~10 min
  // on first download, and Cache Storage (via
  // TinyVoca._fetchCachedBytes, when present) makes it a
  // one-time cost with progress reported to the page.
  var DATA_STALL_MS = 60000;

  async function fetchDataFile(name, url) {
    var tv = window.TinyVoca;
    if (tv && typeof tv._fetchCachedBytes === 'function') {
      var cached = await tv._fetchCachedBytes(url, 'espeak:' + name);
      if (cached) return new Uint8Array(cached);
      // null = no Cache Storage or download failed after
      // retry — fall through to the direct fetch below.
    }
    var ctrl = (typeof AbortController !== 'undefined') ? new AbortController() : null;
    var timer = null;
    var armStall = function () {
      if (!ctrl) return;
      if (timer) clearTimeout(timer);
      timer = setTimeout(function () { ctrl.abort(); }, DATA_STALL_MS);
    };
    try {
      armStall();
      var res = await fetch(url, ctrl ? { signal: ctrl.signal } : undefined);
      if (!res.ok) {
        throw new Error('failed to fetch espeak data ' + name + ': HTTP ' + res.status);
      }
      if (!res.body || typeof res.body.getReader !== 'function') {
        return new Uint8Array(await res.arrayBuffer());
      }
      var reader = res.body.getReader();
      var chunks = [];
      var loaded = 0;
      for (;;) {
        var part = await reader.read();
        if (part.done) break;
        armStall();
        chunks.push(part.value);
        loaded += part.value.byteLength;
      }
      var out = new Uint8Array(loaded);
      var off = 0;
      for (var i = 0; i < chunks.length; i++) {
        out.set(chunks[i], off);
        off += chunks[i].byteLength;
      }
      return out;
    } catch (e) {
      if (e && /^failed to fetch espeak data/.test(e.message || '')) throw e;
      throw new Error('failed to fetch espeak data ' + name + ': ' +
        ((e && e.name === 'AbortError')
          ? ('stalled (no bytes for ' + DATA_STALL_MS + ' ms)')
          : ((e && e.message) || e)));
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  async function stageData(Module) {
    Module.FS.mkdir(DATA_DIR);
    Module.FS.mkdir(DATA_DIR + '/lang');
    Module.FS.mkdir(DATA_DIR + '/lang/sem');
    for (var i = 0; i < DATA_FILES.length; i++) {
      var name = DATA_FILES[i];
      var url = DATA_URLS[name] || (DATA_BASE + '/' + name);
      var buf = await fetchDataFile(name, url);
      Module.FS.writeFile(DATA_DIR + '/' + name, buf);
    }
  }

  function initEngine(Module) {
    var rc = Module.ccall('tv_espeak_init', 'number', ['string'], [DATA_DIR]);
    if (rc !== 0) {
      var err = Module.ccall('tv_espeak_last_error', 'string', [], []);
      throw new Error('espeak init failed: ' + (err || ('rc=' + rc)));
    }
  }

  function ensureReady() {
    if (ready) return ready;
    ready = (async function () {
      // Pre-seed the Emscripten Module object BEFORE the script runs: the
      // generated script picks up a pre-existing global `Module`.
      var Module = window.Module || {};
      var runtimeReady = new Promise(function (resolve, reject) {
        Module.onRuntimeInitialized = function () { resolve(Module); };
        Module.onAbort = function (what) {
          reject(new Error('espeak WASM aborted: ' + what));
        };
      });
      window.Module = Module;
      await loadModuleScript();
      var M = await runtimeReady;
      await stageData(M);
      initEngine(M);
      return M;
    })();
    // If setup fails, allow a later call to retry from scratch.
    ready.catch(function () { ready = null; });
    return ready;
  }

  function phonemizeOne(Module, word) {
    if (word.trim() === '') return '';
    var ptr = Module.ccall('tv_espeak_phonemize', 'number', ['string'], [word]);
    if (!ptr) {
      var err = Module.ccall('tv_espeak_last_error', 'string', [], []);
      throw new Error('espeak phonemize failed: ' + (err || 'null result'));
    }
    try {
      return Module.UTF8ToString(ptr);
    } finally {
      Module.ccall('tv_espeak_free', null, ['number'], [ptr]);
    }
  }

  window.__tinyVocaEspeak = {
    phonemizeWords: async function (words) {
      var Module = await ensureReady();
      var out = [];
      for (var i = 0; i < words.length; i++) {
        out.push(phonemizeOne(Module, words[i]));
      }
      return out;
    },
    verifyArzVoice: async function () {
      await ensureReady();
    },
  };
})();
