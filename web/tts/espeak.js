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

  // Per-file fetch timeout: the 41 MB arz_dict on a mobile network
  // must fail loudly instead of hanging first synthesis forever
  // (script loads have a 20 s timeout; data fetches had none).
  var DATA_TIMEOUT_MS = 120000;

  async function stageData(Module) {
    Module.FS.mkdir(DATA_DIR);
    Module.FS.mkdir(DATA_DIR + '/lang');
    Module.FS.mkdir(DATA_DIR + '/lang/sem');
    for (var i = 0; i < DATA_FILES.length; i++) {
      var name = DATA_FILES[i];
      var url = DATA_URLS[name] || (DATA_BASE + '/' + name);
      var ctrl = (typeof AbortController !== 'undefined') ? new AbortController() : null;
      var timer = null;
      if (ctrl) timer = setTimeout(function () { ctrl.abort(); }, DATA_TIMEOUT_MS);
      var res;
      try {
        res = await fetch(url, ctrl ? { signal: ctrl.signal } : undefined);
      } catch (e) {
        throw new Error('failed to fetch espeak data ' + name + ': ' +
          ((e && e.name === 'AbortError') ? ('timed out after ' + DATA_TIMEOUT_MS + ' ms') : ((e && e.message) || e)));
      } finally {
        if (timer) clearTimeout(timer);
      }
      if (!res.ok) {
        throw new Error('failed to fetch espeak data ' + name + ': HTTP ' + res.status);
      }
      var buf = new Uint8Array(await res.arrayBuffer());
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
