# §106 worker A — tiny-voca diagnosis + exact fix specs

Base: `c1734b2` (?v=105 live). Working tree read-only for this worker;
no tree file was edited. Deliverables: this spec + the new test file
`problem1_rag/tests/test_fix106_tinyvoca.py` (14 tests; currently RED on
the unfixed tree by design — see §6).

Read: `web/tts/README.md`, `docs/decisions.md` (TTS asset-move §2/§3),
`~/workspace/custom-skills/documind-workflow/SKILL.md`,
`web/tts/tiny-voca.js`, `web/tts/espeak.js`, `web/index.html`
(tiny-voca regions), `main.py` (CSP), `vercel.json`.

## 1. Diagnosis — the failure is stacked, not single

Live symptom (both surfaces, phone + cloud browser): the Egyptian option
is offered, then every speak fails and falls back to the server voice
with "الصوت المصري غير متاح الآن — يتم التشغيل بصوت الخادم بدلاً منه"
(live-voice view: "تعذّر تشغيل الرد صوتيًا"). Diacritize works live
(`POST /agent/diacritize` → 200, LLM 550 ms). Node E2E passed before;
Node evidence is not sufficient and is not used below — every claim is
grounded in the shipped code + `curl` headers + the shipped ORT sources.

### 1.1 Blocker 1 (first hit in a real browser): the app's own CSP blocks every cross-origin fetch tiny-voca needs

`main.py:113-124` sets this on EVERY response (middleware, `main.py:273-280`;
confirmed live — the header is present on `/` and on `/tts/tiny-voca.js`):

```
Content-Security-Policy: default-src 'self';
  script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net;
  style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://fonts.googleapis.com;
  font-src 'self' https://fonts.gstatic.com;
  img-src 'self' data: blob:; media-src 'self' blob: data:;
  connect-src 'self' https://*.supabase.co;
  object-src 'none'; base-uri 'self'; frame-ancestors 'self'; form-action 'self'
```

`connect-src 'self' https://*.supabase.co` allows **no** tiny-voca host.
`fetch()`/XHR are governed by `connect-src`, not `script-src` — so the
`<script>` loads succeed while every data fetch fails. The hosts
themselves are CORS-clean (verified 2026-12-08, all `access-control-allow-origin: *`
on the final responses), so this is purely the page's own policy:

| Fetch the pipeline needs | Code | Host | Live CORS | CSP verdict |
|---|---|---|---|---|
| Frontend lexicon tables (~10.8 MB, XHR) | `web/tts/frontend-dart/assets.dart:31-43` (`HttpRequest`, XHR) via `frontend.js`, base jsDelivr (`frontend-dart/web_entry.dart` `_frontendBase`) | `cdn.jsdelivr.net` | `ACAO: *` | **BLOCKED by connect-src** |
| espeak data (5 small files) | `web/tts/espeak.js:75-90` `stageData()` `fetch(url)` | `cdn.jsdelivr.net` | `ACAO: *` | **BLOCKED by connect-src** |
| espeak `arz_dict` (41 MB) | `web/tts/espeak.js:46-48` `DATA_URLS` override | `raw.githubusercontent.com` | `ACAO: *` | **BLOCKED by connect-src** |
| ORT wasm binary (~15 MB) | `web/tts/tiny-voca.js:180` `wasmPaths` + ORT loader `fetch` | `cdn.jsdelivr.net` | `ACAO: *` | **BLOCKED by connect-src** |
| ONNX model (27 MB) | `web/tts/tiny-voca.js:253` `InferenceSession.create(MODEL_URL, …)` | `huggingface.co` → 302 → `us.aws.cdn.hf.co` | final 200 `ACAO: *` | **BLOCKED by connect-src** (both hosts) |

First failure in the speak path: `synthesize()` → `fe.textToTokenIds()`
(`tiny-voca.js:400-431`) → Dart frontend fetches its tables → CSP
violation → rejection → `tinyVocaSpeak` `.catch` → `{ok:false}` → server
fallback. The diacritize step before it succeeds (same-origin), which is
why the live report shows diacritize 200 and still no voice.

Why the option is offered at all (false-positive gate): `supported()`
(`tiny-voca.js:207-226`) only loads **scripts** — `ort.min.js`,
`gunzip.js`, `espeak.js`, `frontend.js` — and `script-src` DOES allow
`cdn.jsdelivr.net`, so all four load. `fe.supported()` (`frontend.js`)
is true iff `window.__tinyVocaEspeak` exists, and `espeak.js` installs
that object synchronously at load. No fetch, no WASM, no session is ever
attempted by the gate. So `supported() === true` proves "the scripts
loaded", not "synthesis works".

### 1.2 Blocker 2: script-src has no `wasm-unsafe-eval`, so no WASM can compile on Chrome

`script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net` — no
`'wasm-unsafe-eval'`, no `'unsafe-eval'`. Per the CSP spec, `WebAssembly.compile`,
`.instantiate`, `.instantiateStreaming` and `new WebAssembly.Module` all
require `'wasm-unsafe-eval'` (or the broader `'unsafe-eval'`) in
`script-src`; without it Chrome/Firefox reject with
`CompileError: … Refused to compile or instantiate WebAssembly module
because 'unsafe-eval' is not an allowed source…`. This blocks BOTH wasm
modules — the ORT binary AND the same-origin `espeak_wasm.wasm`
(Emscripten `instantiateStreaming` with ArrayBuffer fallback; both paths
compile). Safari does not enforce CSP for wasm, which is consistent with
"works nowhere yet" rather than a Safari-only pass. Fix: add the narrow
`'wasm-unsafe-eval'` keyword, NOT `'unsafe-eval'` (which would re-enable
JS `eval`/`new Function`).

### 1.3 Blocker 3 (the prime suspect, now confirmed): ORT 1.31.1 ships ONLY a threaded build, which cannot instantiate without cross-origin isolation

Verified from the shipped npm tarball `onnxruntime-web@1.31.1`
(`npm pack`, file list of `package/dist/`):

```
ort-wasm-simd-threaded.wasm / .mjs / .asyncify.* / .jspi.* / .jsep.*
— there is NO ort-wasm-simd.wasm, NO non-threaded build at all.
```

And in the shipped glue `ort-wasm-simd-threaded.mjs`, the main thread
unconditionally creates shared memory at module init:

```js
n||(x=new WebAssembly.Memory({initial:256,maximum:65536,shared:!0}),qa());
```

(`n` = "running inside a proxy worker"; falsy on the main thread.)
`new WebAssembly.Memory({shared:true})` throws unless `SharedArrayBuffer`
exists, and `SharedArrayBuffer` exists only on a cross-origin-isolated
page. ORT's own fallback (`ort.min.js`: `if(typeof self<"u"&&!self.crossOriginIsolated) re.wasm.numThreads=1`)
only caps the thread count — it does NOT change which binary loads, so
it cannot save the 1.31.1 build. Live headers confirm the page is NOT
isolated: `curl -I https://docu-mind-full.vercel.app/` returns NO
`Cross-Origin-Opener-Policy` and NO `Cross-Origin-Embedder-Policy`.

So even with blockers 1–2 fixed, `InferenceSession.create` would throw
at wasm init on 1.31.1. There are exactly two ways out; only one is safe
(see §2).

### 1.4 Latent blockers (not hit today, must not be reintroduced)

- `worker-src` is absent → falls back to `default-src 'self'`. ORT's
  proxy worker is `new Worker(<wasmPaths>/ort-wasm-simd-threaded.mjs,
  {type:"classic"})` (`ort.min.js`). Classic workers must be
  same-origin, so a cross-origin (jsDelivr) proxy worker is blocked by
  the browser regardless of CSP. Only matters if `numThreads > 1`;
  the fix pins `numThreads = 1`, so no worker is ever created.
- The espeak data fetch (`espeak.js:75-90`) and the Dart table fetch
  have NO timeout: a stalled 41 MB `arz_dict` download on a mobile
  network hangs first synthesis indefinitely (script loads have a 20 s
  timeout, session create 60 s — data fetches have none). This is a
  plausible contributor to the phone failure, distinct from the CSP
  block. Fixed by §4 edit 4.
- `vercel.json` exists (contrary to the skill note saying it doesn't)
  and contains ONLY `{"functions":{"main.py":{"maxDuration":60}},
  "headers":[{"headers":[{"key":"Cache-Control","value":"public, max-age=3600"}],
  "source":"/index.html"}]}` — no CSP, no COOP/COEP there. The CSP
  lives only in `main.py`; that is the single place to fix it.

### 1.5 What is NOT the cause (checked, ruled out)

- Asset hosts / CORS: jsDelivr `ort.min.js` 200 `ACAO: *`;
  jsDelivr espeak `phondata` 200 `ACAO: *`; HF model 302 → final 200
  `ACAO: *`, 27,285,164 B; raw.githubusercontent `arz_dict` 200
  `ACAO: *`. All fine — the page's CSP is the wall, not the hosts.
- ORT script name: `tiny-voca.js:67` uses `/ort/ort.min.js` (correct
  for 1.31.x; README §7 flag 1 already fixed).
- Stress array: `tiny-voca.js` feeds the frontend's real `stress`
  (README §7 flag 2 already fixed).
- jsep/WebGPU: never enabled (`executionProviders: ["wasm"]` only);
  the jsep pair is already deleted.
- Google sign-in: `web/index.html:3394-3396` uses a full-page
  redirect (`location.href = supabase_url/auth/v1/authorize?...`),
  NOT a popup — so COOP would not break sign-in. (Still not
  recommended, §2.)

## 2. Root-cause fix — ORT 1.18.0 single-threaded + CSP widening (NOT COOP/COEP)

**Decision: downgrade ORT to 1.18.0 (last version shipping a
single-threaded build) and fix the CSP. Do NOT add COOP/COEP.**

Evidence for 1.18.0 (verified from the `onnxruntime-web@1.18.0` tarball):

- `package/dist/` contains `ort.min.js` (540,716 B, self-contained
  browser bundle — it does NOT reference `ort.wasm.min.js`, so only
  three files are needed), `ort-wasm-simd.wasm` (10,595,041 B),
  `ort-wasm-simd-threaded.wasm`. (1.19.0 was also checked: threaded-only,
  no `ort-wasm-simd.wasm` — 1.18.0 is the newest single-threaded release.)
- The 1.18.0 loader picks the binary by thread count:
  `fg=(a,t)=>a?t?"ort-wasm-simd-threaded.wasm":"ort-wasm-simd.wasm":…`
  — with `numThreads = 1` it loads `ort-wasm-simd.wasm`.
- The 1.18.0 single-threaded glue creates plain memory
  (`WebAssembly.Memory({initial:S,maximum:S})`, no `shared`) — no
  `SharedArrayBuffer`, no proxy worker, no COOP/COEP needed.
- Model compatibility: the model is opset 17 / IR 8 / producer
  `pytorch 2.15.0` (read from the local copy
  `~/workspace/flutter-tiny-voca/app/assets/models/tiny-voca-neural-egyptian.onnx`
  with `onnx`); ORT 1.18 supports opset 17. Single-thread inference
  of this small model is still fast (the Python tiny-voca test measured
  up to 26.7× real-time single-threaded) — the latency requirement
  (time-to-first-audio) is dominated by diacritize + first synthesis,
  not by thread count.

Evidence AGAINST COOP/COEP (do not add blindly):

- Unnecessary once the single-threaded build is used (no SAB, no worker).
- `COEP: require-corp` would BLOCK the ONNX model fetch: the HF CDN
  final 200 response carries NO `cross-origin-resource-policy` header
  (verified with `curl -sIL`; only the 302 carries headers). jsDelivr
  (`cross-origin-resource-policy: cross-origin`) and
  raw.githubusercontent (`Cross-Origin-Resource-Policy: cross-origin`)
  would pass, HF would not — so COEP would trade one broken fetch for
  another unless the model host also changes.
- No benefit to offset that risk. Google sign-in would survive COOP
  (redirect flow, §1.5), but there is no reason to take the dependency.

### Edit 1 — `main.py`, CSP_VALUE (~lines 113-124)

Old text:

```python
CSP_VALUE = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net "
    "https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob: data:; "
    "connect-src 'self' https://*.supabase.co; "
    "object-src 'none'; base-uri 'self'; "
    "frame-ancestors 'self'; form-action 'self'"
)
```

New text (two lines change; everything else byte-identical):

```python
CSP_VALUE = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net "
    "https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob: data:; "
    "connect-src 'self' https://*.supabase.co https://cdn.jsdelivr.net https://huggingface.co https://*.hf.co https://raw.githubusercontent.com; "
    "object-src 'none'; base-uri 'self'; "
    "frame-ancestors 'self'; form-action 'self'"
)
```

Why each addition (keep the allowlist minimal — no `*`, no `https:` blanket):

- `'wasm-unsafe-eval'` in `script-src`: allows WASM compile/instantiate
  only; JS `eval` stays blocked (§1.2).
- `https://cdn.jsdelivr.net` in `connect-src`: frontend tables (XHR),
  espeak data, ORT wasm binary.
- `https://huggingface.co` in `connect-src`: the model `resolve` URL
  (the 302 itself is a `fetch` redirect hop).
- `https://*.hf.co` in `connect-src`: the redirect target
  (`us.aws.cdn.hf.co`, region varies; also covers `cas-server.xethub.hf.co`
  if HF ever routes there). Without this the model fetch fails AFTER the
  302 even though the `huggingface.co` hop is allowed.
- `https://raw.githubusercontent.com` in `connect-src`: `arz_dict`.
- NOT added: `worker-src` (no worker is created at `numThreads = 1`),
  COOP/COEP (see above), `'unsafe-eval'` (must stay out).

Also update the comment block above `CSP_VALUE` (`main.py:99-112`) —
append after the line ending `…stays the XSS defence for rendered content.`:

```python
# §106 (tiny-voca): connect-src also allows the three asset hosts the
# in-browser Egyptian voice fetches from (jsDelivr tables/espeak/ORT
# wasm, Hugging Face Hub model + its *.hf.co CDN redirect target,
# raw.githubusercontent arz_dict), and script-src carries
# 'wasm-unsafe-eval' so the ORT + espeak wasm modules may compile
# without re-enabling JS eval. Deliberately NO COOP/COEP: ORT 1.18.0
# runs single-threaded (no SharedArrayBuffer, no proxy worker), and
# COEP: require-corp would block the HF model fetch (its CDN response
# carries no cross-origin-resource-policy header).
```

### Edit 2 — `web/tts/tiny-voca.js`, pin single-threaded ORT

Anchor: `_ensureOrt`, lines 173-184. Old text:

```js
  async function _ensureOrt() {
    if (global.ort && global.ort.InferenceSession) return global.ort;
    await _loadScript(ORT_SCRIPT_URL);
    if (!global.ort || !global.ort.InferenceSession) {
      throw new Error("tiny-voca: ONNX Runtime Web did not load");
    }
    try {
      if (global.ort.env && global.ort.env.wasm) global.ort.env.wasm.wasmPaths = ORT_WASM_PATH;
    } catch (e) { /* wasm path hint is best-effort */ }
    return global.ort;
  }
```

New text (only the `try` block changes):

```js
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
```

### Edit 3 — `tts-assets` branch: replace the ORT files with 1.18.0 (coordinator step, NOT a tree edit)

The loader URLs stay identical (`ORT_SCRIPT_URL` /
`ORT_WASM_PATH` = jsDelivr `@tts-assets/ort/`), so no tree change and
harness check 481 (pins those URLs) still passes. On the orphan branch
`tts-assets`, replace `ort/` with the 1.18.0 dist files:

```sh
cd /tmp && npm pack onnxruntime-web@1.18.0
tar xzf onnxruntime-web-1.18.0.tgz package/dist/ort.min.js \
  package/dist/ort-wasm-simd.wasm package/dist/ort-wasm-simd-threaded.wasm
# in a work clone of the tts-assets branch: delete the 1.31.1 ort/* files,
# copy in the three 1.18.0 files, commit as mahmoud-montaser14, push.
# (Do NOT re-add the jsep pair — WebGPU is never enabled. Do NOT add
# ort.wasm.min.js — 1.18.0's ort.min.js is self-contained.)
```

Verify after the push (curl only):

```sh
curl -sI "https://cdn.jsdelivr.net/gh/mahmoud-montaser14/DocuMind-Full@tts-assets/ort/ort-wasm-simd.wasm" # 200
curl -s "https://cdn.jsdelivr.net/gh/mahmoud-montaser14/DocuMind-Full@tts-assets/ort/ort.min.js" | grep -c "ort-wasm-simd.wasm" # >= 1
curl -sI "https://cdn.jsdelivr.net/gh/mahmoud-montaser14/DocuMind-Full@tts-assets/ort/ort-wasm-simd-threaded.mjs" # 404 (must be gone)
```

Note the jsDelivr GH endpoint caches by commit; if the branch tip moves,
allow a few minutes / use the `@<commit-sha>` URL to verify the new files
before relying on `@tts-assets`.

## 3. Diagnosability fix — step-tagged failures end to end

Today `speakTinyVocaAwait` (`web/index.html:8291-8300`) resolves
`{ok:false}` with no reason, and `tinyVocaSpeak` (`web/index.html:8199-8281`)
`.catch(() => { … })` discards the error. The live report ("cause
UNCONFIRMED") is the direct result. Fix: every pipeline failure carries
a `step` from this closed set, recorded on the error object AND on
`TinyVoca.lastError`, logged to the console, and appended to the
user-visible fallback note.

Step vocabulary (closed — do not invent new steps without updating the
test file):

| Step | Meaning | Produced by |
|---|---|---|
| `ort-script` | `ort.min.js` failed to load / `ort` global missing / no WebAssembly | `supported()` |
| `frontend-script` | `gunzip.js` / `espeak.js` / `frontend.js` failed to load | `supported()` |
| `frontend-api` | frontend exposes neither `textToTokenIds` nor `synthesize` | `supported()` |
| `frontend-supported` | `fe.supported()` returned false | `supported()` |
| `diacritize` | `POST /agent/diacritize` failed or returned no text | `_diacritizeChunk` |
| `frontend-tokens` | `textToTokenIds`/`synthesize` rejected for a non-espeak reason (e.g. table fetch blocked/failed) | `synthesize()` |
| `espeak` | espeak WASM / data / init failed (message from `espeak.js`, or `verifyArzVoice` rejected) | `synthesize()` classifier, `diagnose()` |
| `ort-session` | `InferenceSession.create` failed / timed out (model or wasm fetch, wasm init) | `_ensureSession` |
| `ort-run` | `session.run` failed | `synthesize()` |
| `no-audio` | synthesis resolved but no chunk ever reached playback | `tinyVocaSpeak` (index.html) |
| `unavailable` | orchestrator missing or empty text | `tinyVocaSpeak` (index.html) |

### Edit 4 — `web/tts/tiny-voca.js`, step-tag helper + tagging (anchor: after line 81 `var SESSION_TIMEOUT_MS = 60000;`)

Insert after that line:

```js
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
```

### Edit 5 — `web/tts/tiny-voca.js`, `supported()` records the failing step (lines 207-226)

Old text:

```js
  async function supported() {
    if (_supportedCache !== null) return _supportedCache;
    var ok = false;
    try {
      if (typeof WebAssembly === "undefined") throw new Error("no WebAssembly");
      await _ensureOrt();
      var fe = await _ensureFrontend();
      if (!_isFn(fe.textToTokenIds) && !_isFn(fe.synthesize)) {
        throw new Error("frontend exposes neither textToTokenIds nor synthesize");
      }
      if (_isFn(fe.supported)) {
        var r = fe.supported();
        if (r && _isFn(r.then)) r = await r;
        if (r === false) throw new Error("frontend reports unsupported");
      }
      ok = true;
    } catch (e) {
      ok = false;
    }
    _supportedCache = ok;
    return ok;
  }
```

New text:

```js
  async function supported() {
    if (_supportedCache !== null) return _supportedCache;
    var ok = false;
    var step = "ort-script";
    try {
      if (typeof WebAssembly === "undefined") throw new Error("no WebAssembly");
      await _ensureOrt();
      step = "frontend-script";
      var fe = await _ensureFrontend();
      step = "frontend-api";
      if (!_isFn(fe.textToTokenIds) && !_isFn(fe.synthesize)) {
        throw new Error("frontend exposes neither textToTokenIds nor synthesize");
      }
      step = "frontend-supported";
      if (_isFn(fe.supported)) {
        var r = fe.supported();
        if (r && _isFn(r.then)) r = await r;
        if (r === false) throw new Error("frontend reports unsupported");
      }
      ok = true;
    } catch (e) {
      _tag(step, e);
      ok = false;
    }
    _supportedCache = ok;
    return ok;
  }
```

Also add to `_resetCache` (lines ~229-233) — old text:

```js
  function _resetCache() {
    _supportedCache = null;
    _sessionPromise = null;
    _diacritizeCache = new Map();
  }
```

New text:

```js
  function _resetCache() {
    _supportedCache = null;
    _sessionPromise = null;
    _diacritizeCache = new Map();
    _lastError = null;
  }
```

### Edit 6 — `web/tts/tiny-voca.js`, new `diagnose()` + export (anchor: after `init()`, lines ~237-246)

`init()` is not called from `web/index.html` anywhere (verified by grep);
its boolean contract is kept. Add after it:

```js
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
      var es = global.__tinyVocaEspeak;
      if (es && _isFn(es.verifyArzVoice)) {
        try {
          await _withTimeout(es.verifyArzVoice(), 180000, "tiny-voca: timed out verifying the espeak voice");
        } catch (e) { throw _tag("espeak", e); }
      }
      await _ensureSession();
      return { ok: true };
    } catch (e) {
      if (!e.step) _tag("unknown", e);
      return { ok: false, step: e.step || "unknown", message: e.message || "" };
    }
  }
```

Export block (lines 450-466) — add two entries. Old text:

```js
  global.TinyVoca = {
    supported: supported,
    init: init,
    synthesize: synthesize,
```

New text:

```js
  global.TinyVoca = {
    supported: supported,
    init: init,
    diagnose: diagnose,
    get lastError() { return _lastError; },
    synthesize: synthesize,
```

### Edit 7 — `web/tts/tiny-voca.js`, tag `_diacritizeChunk` (lines 270-299)

Wrap the fetch/`api()` section so any failure is tagged `diacritize`.
Old text:

```js
    var body = { text: key };
    var d;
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
```

New text (same body inside `try`, plus a `catch`):

```js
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
```

(Note: the `var out` moves inside the `try`; the two lines after it —
`_diacritizeCache.set(key, out); return out;` — stay as-is.)

### Edit 8 — `web/tts/tiny-voca.js`, tag `_ensureSession` (lines 248-262)

Old text:

```js
    _sessionPromise = (async function () {
      var ort = await _ensureOrt();
      var session = await _withTimeout(
        ort.InferenceSession.create(MODEL_URL, { executionProviders: ["wasm"] }),
        SESSION_TIMEOUT_MS,
        "tiny-voca: timed out loading the model"
      );
      return session;
    })();
```

New text:

```js
    _sessionPromise = (async function () {
      var ort = await _ensureOrt();
      var session;
      try {
        session = await _withTimeout(
          ort.InferenceSession.create(MODEL_URL, { executionProviders: ["wasm"] }),
          SESSION_TIMEOUT_MS,
          "tiny-voca: timed out loading the model"
        );
      } catch (e) { throw _tag("ort-session", e); }
      return session;
    })();
```

### Edit 9 — `web/tts/tiny-voca.js`, tag `synthesize()` (lines 400-432)

Old text:

```js
    var fe = await _ensureFrontend();
    if (_isFn(fe.synthesize)) {
      var r = await fe.synthesize(text, v);
      if (r instanceof Blob) return r;
      if (r instanceof ArrayBuffer) return new Blob([r], { type: "audio/wav" });
      if (r && r.data instanceof Float32Array) return _floatToWav(r.data, SAMPLE_RATE);
      if (r instanceof Float32Array) return _floatToWav(r, SAMPLE_RATE);
      throw new Error("tiny-voca: frontend synthesize returned an unknown type");
    }
    if (!_isFn(fe.textToTokenIds)) throw new Error("tiny-voca: frontend has no textToTokenIds");
    var res = await fe.textToTokenIds(text, v);
```

New text:

```js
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
```

and the tail of `synthesize()` — old text:

```js
    if (!Array.isArray(ids) || !ids.length) throw new Error("tiny-voca: frontend returned no tokens");
    return _synthesizeTokens(ids, v, stress, voiceIndex);
  }
```

New text:

```js
    if (!Array.isArray(ids) || !ids.length) throw _tag("frontend-tokens", new Error("tiny-voca: frontend returned no tokens"));
    try {
      return await _synthesizeTokens(ids, v, stress, voiceIndex);
    } catch (e) { throw _tag("ort-run", e); }
  }
```

(`_tag` never overwrites an inner `ort-session` step from
`_ensureSession` inside `_synthesizeTokens`, so a session failure keeps
its step.)

Classifier helper — insert next to `_tag` (edit 4), after the `_tag`
definition:

```js
  // espeak failures surface through the Dart frontend as rejections
  // whose messages come from espeak.js ('espeak init failed: …',
  // 'espeak phonemize failed: …', 'espeak WASM aborted: …',
  // 'failed to fetch espeak data …', 'failed to load /tts/espeak_wasm.js').
  // Classify on those exact owned strings, not on user text.
  function _classifyFrontendError(e) {
    var m = (e && e.message) ? String(e.message) : "";
    return /espeak/i.test(m) ? "espeak" : "frontend-tokens";
  }
```

### Edit 10 — `web/index.html`, `tinyVocaSpeak` keeps the reason (lines 8199-8281)

(a) Early return, line 8215. Old text:

```js
  if (!tv || typeof tv.synthesizeChunks !== "function" || !clean) {
    return Promise.resolve(finish({ ok: false, partial: false }));
  }
```

New text:

```js
  if (!tv || typeof tv.synthesizeChunks !== "function" || !clean) {
    return Promise.resolve(finish({ ok: false, partial: false, step: "unavailable", message: "" }));
  }
```

(b) Resolve-without-playback, line 8268. Old text:

```js
    synthDone = true;
    if (!started) return finish({ ok: false, partial: false });
    pump();
    return { ok: true, partial: false };
```

New text:

```js
    synthDone = true;
    if (!started) return finish({ ok: false, partial: false, step: "no-audio", message: "" });
    pump();
    return { ok: true, partial: false };
```

(c) The swallowing catch, lines 8271-8280. Old text:

```js
  }).catch(() => {
    synthDone = true;
    if (!started) return finish({ ok: false, partial: false });
    // Playback already started: let the queued chunks finish
    // (pump drains them and fires onDone), and report the
    // partial failure so the caller can show the honest note.
    failedAfterStart = true;
    pump();
    return { ok: true, partial: true };
  });
```

New text:

```js
  }).catch((err) => {
    synthDone = true;
    const step = (err && err.step) || "unknown";
    const message = (err && err.message) || "";
    try { console.error("[tiny-voca] failed at step=" + step + ": " + message); } catch (e2) {}
    try { window.__tinyVocaLastError = { step, message }; } catch (e2) {}
    if (!started) return finish({ ok: false, partial: false, step, message });
    // Playback already started: let the queued chunks finish
    // (pump drains them and fires onDone), and report the
    // partial failure so the caller can show the honest note.
    failedAfterStart = true;
    pump();
    return { ok: true, partial: true, step, message };
  });
```

### Edit 11 — `web/index.html`, `speakTinyVocaAwait` passes the reason through (lines 8291-8300)

Old text:

```js
function speakTinyVocaAwait(text, lang, onEngine) {
  return new Promise((resolve) => {
    tinyVocaSpeak(text, lang, {
      onEngine,
      onDone: (r) => resolve(r.ok
        ? { ok: true, via: "tiny-voca", engine: "tiny-voca", voice: TINY_VOCA_VOICE, partial: !!r.partial }
        : { ok: false, via: null, engine: null, voice: null, partial: false }),
    });
  });
}
```

New text:

```js
function speakTinyVocaAwait(text, lang, onEngine) {
  return new Promise((resolve) => {
    tinyVocaSpeak(text, lang, {
      onEngine,
      onDone: (r) => resolve(r.ok
        ? { ok: true, via: "tiny-voca", engine: "tiny-voca", voice: TINY_VOCA_VOICE, partial: !!r.partial, step: r.step || null, message: r.message || "" }
        : { ok: false, via: null, engine: null, voice: null, partial: false, step: r.step || "unknown", message: r.message || "" }),
    });
  });
}
```

### Edit 12 — `web/index.html`, live-voice note names the step (lines 8563-8596)

Old text:

```js
  let spoken;
  let tvFallback = false;
  if (voiceLiveTinyVoca && isArabicText(ex.excerpt)) {
    spoken = await speakTinyVocaAwait(ex.excerpt, lang, () => {
      if (!voiceLive.active || session !== voiceLiveSession) return;
      const lbl = $("voice-voice-label");
      if (lbl) lbl.textContent = tinyVocaLabel(TINY_VOCA_VOICE);
    });
    if (!voiceLive.active || session !== voiceLiveSession) return;
    if (!spoken.ok) {
      tvFallback = true;
      spoken = await speakReplyAwait(ex.excerpt, lang, (eng) => {
```

New text (capture the step before `spoken` is reassigned to the server result):

```js
  let spoken;
  let tvFallback = false;
  let tvFailStep = "";
  if (voiceLiveTinyVoca && isArabicText(ex.excerpt)) {
    spoken = await speakTinyVocaAwait(ex.excerpt, lang, () => {
      if (!voiceLive.active || session !== voiceLiveSession) return;
      const lbl = $("voice-voice-label");
      if (lbl) lbl.textContent = tinyVocaLabel(TINY_VOCA_VOICE);
    });
    if (!voiceLive.active || session !== voiceLiveSession) return;
    if (!spoken.ok) {
      tvFallback = true;
      tvFailStep = spoken.step || "unknown";
      spoken = await speakReplyAwait(ex.excerpt, lang, (eng) => {
```

Old text (line ~8593):

```js
    voiceLiveNote((tvFallback ? t("audio_tinyvoca_fallback") : "") +
```

New text:

```js
    voiceLiveNote((tvFallback ? (t("audio_tinyvoca_fallback") + (tvFailStep ? " (" + tvFailStep + ")" : "")) : "") +
```

### Edit 13 — `web/index.html`, audio-overview notes name the step (lines 9143-9152, 9215-9232)

(a) `tvNote` definition, lines ~9143-9150. Old text:

```js
      const tvNote = () => {
        if (div.querySelector(".tinyvoca-note")) return;
        const note = document.createElement("div");
        note.className = "audio-note tinyvoca-note";
        note.textContent = t("audio_tinyvoca_fallback");
        div.appendChild(note);
      };
```

New text:

```js
      const tvNote = (step) => {
        if (div.querySelector(".tinyvoca-note")) return;
        const note = document.createElement("div");
        note.className = "audio-note tinyvoca-note";
        note.textContent = t("audio_tinyvoca_fallback") + (step ? " (" + step + ")" : "");
        div.appendChild(note);
      };
```

Call sites in the same handler — old text:

```js
        if (!r.ok) {
          // Fall back to the server player in this same
          // message, with the honest note — never silence.
          tvNote();
          const player = div.querySelector("audio");
          if (player) { try { await player.play(); } catch (e) {} }
        } else if (r.partial) {
          tvNote();
        }
```

New text:

```js
        if (!r.ok) {
          // Fall back to the server player in this same
          // message, with the honest note — never silence.
          tvNote(r.step);
          const player = div.querySelector("audio");
          if (player) { try { await player.play(); } catch (e) {} }
        } else if (r.partial) {
          tvNote(r.step);
        }
```

(b) The Listen-button handler, lines ~9215-9232. Old text:

```js
        if (useTinyVoca) {
          const r = await playTinyVocaText(text, m.lang, null);
          if (r.ok) {
            if (r.partial && !div.querySelector(".tinyvoca-note")) {
              const note = document.createElement("div");
              note.className = "audio-note tinyvoca-note";
              note.textContent = t("audio_tinyvoca_fallback");
              div.appendChild(note);
            }
            return;
          }
          if (!div.querySelector(".tinyvoca-note")) {
            const note = document.createElement("div");
            note.className = "audio-note tinyvoca-note";
            note.textContent = t("audio_tinyvoca_fallback");
            div.appendChild(note);
          }
        }
```

New text (both note sites append the step):

```js
        if (useTinyVoca) {
          const r = await playTinyVocaText(text, m.lang, null);
          if (r.ok) {
            if (r.partial && !div.querySelector(".tinyvoca-note")) {
              const note = document.createElement("div");
              note.className = "audio-note tinyvoca-note";
              note.textContent = t("audio_tinyvoca_fallback") + (r.step ? " (" + r.step + ")" : "");
              div.appendChild(note);
            }
            return;
          }
          if (!div.querySelector(".tinyvoca-note")) {
            const note = document.createElement("div");
            note.className = "audio-note tinyvoca-note";
            note.textContent = t("audio_tinyvoca_fallback") + (r.step ? " (" + r.step + ")" : "");
            div.appendChild(note);
          }
        }
```

(`playTinyVocaText` returns `tinyVocaSpeak`'s result, which now carries
`step`/`message` — no change needed to it. No new i18n keys: the step
code is appended to the existing `audio_tinyvoca_fallback` string in
both languages.)

### Edit 14 — `web/tts/espeak.js`, timeout on data fetches (lines 75-90)

The 41 MB `arz_dict` fetch has no timeout. Old text:

```js
  async function stageData(Module) {
    Module.FS.mkdir(DATA_DIR);
    Module.FS.mkdir(DATA_DIR + '/lang');
    Module.FS.mkdir(DATA_DIR + '/lang/sem');
    for (var i = 0; i < DATA_FILES.length; i++) {
      var name = DATA_FILES[i];
      var url = DATA_URLS[name] || (DATA_BASE + '/' + name);
      var res = await fetch(url);
      if (!res.ok) {
        throw new Error('failed to fetch espeak data ' + name + ': HTTP ' + res.status);
      }
      var buf = new Uint8Array(await res.arrayBuffer());
      Module.FS.writeFile(DATA_DIR + '/' + name, buf);
    }
  }
```

New text:

```js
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
```

(The `DATA_TIMEOUT_MS` declaration goes with the other `var` declarations
at the top of the IIFE, next to `DATA_DIR` — put it directly above
`stageData` as shown if the coordinator prefers a local declaration;
either placement is fine as long as it is one declaration.)

### What is deliberately NOT changed

- `vercel.json`: no change. CSP lives in `main.py`; no COOP/COEP.
- `MODEL_URL`, `ORT_SCRIPT_URL`, `ORT_WASM_PATH`, `JSDELIVR_BASE`:
  unchanged (same hosts, same branch) — harness check 481 still passes.
- `frontend.js` / Dart frontend: no recompile. Its table fetch is fixed
  by the CSP change, not by code. (Its fetch has no timeout either, but
  fixing that needs a Dart change + recompile — out of scope; note as a
  follow-up, not a blocker: a stalled table fetch now fails fast on CSP
  in the other direction, i.e. it fails loudly instead of hanging only
  if the network itself errors; a slow-but-alive download can still take
  a while on first use.)
- `supported()` stays a fast gate (scripts only). The expensive probe is
  the new `diagnose()`, so the option still appears quickly and a real
  failure is now diagnosable instead of silent.

## 4. Expected behaviour after the fix (per surface)

- Audio overview "اسمع الملخص" (Arabic text): button appears
  (`supported()` true) → tap → diacritize (same-origin, works) →
  `textToTokenIds` fetches tables from jsDelivr (now allowed) →
  espeak `arz_dict` from raw.githubusercontent (now allowed) →
  ORT 1.18.0 single-threaded wasm from jsDelivr (now allowed, compiles
  under `'wasm-unsafe-eval'`, instantiates without SAB) → model from HF
  (now allowed incl. the `*.hf.co` redirect) → first chunk plays.
- Live voice view: same chain; a failure before playback falls back to
  `/tts` with the note `… بدلاً منه. (ort-session)` (or whichever step),
  and the console carries `[tiny-voca] failed at step=…: …`.
- Any remaining failure is attributable in one look:
  `TinyVoca.lastError` / `window.__tinyVocaLastError` / the note's
  parenthesised step / `await TinyVoca.diagnose()` in the console.

## 5. What this worker could NOT verify from code alone

- Whether the 1.18.0 single-threaded wasm actually instantiates and
  runs the model in Chrome/Safari on the real page (needs the browser;
  the loader-selection code was read, not executed).
- Whether the CSP edit unblocks the fetches in practice (needs the
  browser console: zero CSP violations on a speak, and
  `crossOriginIsolated` stays `false` — expected and fine).
- First-synthesis latency / time-to-first-audio on the phone (the
  41 MB `arz_dict` + ~10 MB tables + 27 MB model + 10.6 MB wasm on a
  mobile network; warm-up behaviour unchanged).
- Whether `verifyArzVoice` + `diagnose()` behave in the real browser
  (Node harness fakes them).

## 6. Test file

`problem1_rag/tests/test_fix106_tinyvoca.py` — 14 tests (see the file
header). 4 static tests pin the tree artifacts (CSP string, ORT loader
config, step-tag wiring, no COOP/COEP in `main.py`/`vercel.json`); 10
Node-harness tests drive the real `web/tts/tiny-voca.js` in `node`
with a stubbed browser/ORT layer (fake `document` script loader,
fake `fetch`, fake `ort` + fake `TinyVocaFrontend`) and assert the
step attribution + fallback behaviour on UNLISTED Arabic strings
(none are the live-report examples). Expected state on the unfixed
tree (verified by running it: 11 failed, 3 passed in 1.99 s): the 3
passes are the no-COOP/COEP pin, the happy path, and the session
retry — the 11 failures are the spec not applied yet (missing
`.step` / missing `diagnose` / missing CSP hosts / missing
`numThreads` pin), not harness breakage. All 14 must pass after edits 1–14 +
the branch step are applied. Run:
`HF_HUB_OFFLINE=1 ~/aspirant-venv/bin/python -m pytest problem1_rag/tests/test_fix106_tinyvoca.py -q -p no:cacheprovider`
