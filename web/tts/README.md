# Website tiny-voca TTS — in-browser synthesis artifacts

**Scope:** DocuMind WEBSITE only (per Mahmoud's correction 2026-12-07:
"انا عايز الكلام دا كله ل docu-mind مش التطبيق التاني"). The Flutter demo
app (`~/workspace/flutter-tiny-voca/`) was copied from, never modified.

**Status 2026-12-08 ~02:30 EET (assets worker):** ALL pieces are built,
staged, and verified end-to-end in Node (see §8) — including the espeak
WASM module, which the first attempt expected to be blocked but which
built and passed its golden checks. What remains is a real BROWSER run
(phonemize + ONNX inference) and the client worker's `web/index.html`
wiring; nothing in this round is left unbuilt.

**Status 2026-12-11 (F13 asset fix):** the jsDelivr URLs in the loader
now pin the `tts-assets` branch's commit
`cf283637da47513cf5841260ce0208c06bb5216d` instead of the branch name
(`@tts-assets`). The branch ref intermittently 403s on jsDelivr for
`ort/ort.min.js` (403 three times 2026-12-11 ~06:10 EET, 200 minutes
later, same URL) — so the branch-name lookup is unreliable and the
ORT engine sometimes never loads, which is why browser tiny-voca
failed on every phone/cloud test while Python/Flutter worked. All
asset URLs verified live 2026-12-11 under the pinned hash (200/206).
The assets are immutable, so pinning is correct — if they ever change,
update the hash in `web/tts/tiny-voca.js`, `web/tts/espeak.js`,
`web/tts/frontend.js` AND `web/tts/frontend-dart/web_entry.dart` together.

**Status 2026-12-08 ~06:00 EET (asset move, attempt 3 — hybrid):** the
in-repo verdict in §1 below is SUPERSEDED — the first push carrying
`web/tts/` FAILED to deploy on Vercel with `[LAMBDA_SIZE_EXCEEDED]
573.48 MB vs 500 MB` (requirements.txt unchanged; the bundle grew by
the new repo content). `web/tts/assets/` + `web/tts/ort/` were DELETED
from the repo and the loader now fetches the hybrid hosts: ONNX model
from Hugging Face Hub, the other 45 files from jsDelivr serving the
orphan branch `tts-assets`, `arz_dict` from raw.githubusercontent.com,
jsep pair deleted (unused). See `docs/decisions.md` "TTS asset-move §3".
The §1 table below is kept as the record of the (wrong) reasoning that
led to the in-repo staging — do not re-stage assets in-repo.

**Pipeline (Mahmoud's spec, `WEBSITE_TTS_PLAN.md`):** raw text → LLM
diacritization (`/agent/diacritize`, server side — not this round) →
`TinyVocaFrontend.textToTokenIds(diacritized, voice)` → ONNX Runtime Web
session (`tokens`/`stress`/`voice`/`speed` → `audio` @ 24 kHz) → WAV Blob,
played in order. First load ≈ 80 MB of assets, then cached in the browser.

---

## 1. Limits verdict — SHIP IN-REPO (`web/tts/assets/`)

**Decision: stage in the repo, served by Vercel.** The assets below are
staged under `web/tts/assets/` as decided. Reasoning, with evidence:

| Check | Number | Limit | Result |
|---|---|---|---|
| Largest single file (`arz_dict`) | 40,952,486 B (39.06 MiB) | GitHub per-file hard limit 100 MB | ✅ PASS (also under GitHub's 50 MB warning threshold) |
| Largest single file | 39.06 MiB | Vercel "100 MB per file" (community-reported; official docs list the 100 MB figure under static-file uploads) | ✅ PASS |
| Total staged this round (`web/tts/`, all files) | 127,520,242 B (~121.6 MiB) | — | — |
| Total repo after this round (mirror excl. `.git` 44,444,689 B + `web/tts/` 127,520,242 B) | ≈ 171,964,931 B (~164.0 MiB) | Vercel community-reported total-deployment figure "500 MB total" (Vercel community forum reply; NOT in the official docs) | ✅ under, with ~3× headroom |
| Source-file count | repo total far below the limit | Vercel 15,000 source files per deployment (official limits page) | ✅ PASS |
| ONNX model | 27,285,164 B | GitHub 100 MB / Vercel 100 MB per file | ✅ PASS |

**The one ambiguous limit, read carefully.** The official Vercel limits
page (`https://vercel.com/docs/limits/overview`, `last_updated:
2026-09-16`, read 2026-12-08 00:10 UTC) lists "Static File uploads:
100 MB — Hobby" and its section text scopes it explicitly to CLI
deploys: *"When using the CLI to deploy, the maximum size of the source
files that can be uploaded is limited to 100 MB for Hobby."* DocuMind
deploys via the **GitHub integration, not the CLI**, so that 100 MB
*total* does not clearly apply to this project. The same page states no
total-size limit for git deployments. The only total figure found anywhere
is a Vercel community-forum reply ("100MB per file, 500MB total"), which
we are well under at ~164 MiB. **Residual risk:** if Vercel ever enforces
a 100 MB total on git deploys, the first push containing `web/tts/` would
fail at deploy time. Mitigation: the push coordinator must watch that
first deploy; rollback is deleting `web/tts/assets/` (and `ort/`) and
switching to the external host below — the code paths are already
URL-based (`/tts/assets/...`, `wasmPaths`), so the swap is a config
change, not a rewrite.

**Caveats that are NOT blockers but need a decision before heavy use:**
- **Bandwidth (Hobby: 100 GB Fast Data Transfer / mo).** A full first load
  is ~80 MB of assets (+ ~15 MB ORT wasm on first inference). That is
  ≈ 1,250 full first-loads per month before the allowance is exhausted.
  Browser caching of these immutable assets is therefore essential; the
  client worker must confirm the cache headers Vercel serves for
  `web/tts/assets/*` (long-lived, immutable) before launch.
- **Deployment storage (Hobby: 10 GB).** Each deployment now carries
  ~127 MB under `web/tts/`; roughly 75 retained deployments fit. Old
  deployments must be pruned; do not let retention grow unbounded.
- **GitHub repo size.** ~164 MiB total is far under GitHub's 1 GB
  "recommended" repo size. `git clone` of the repo now downloads ~164 MiB;
  that is the real cost, and it is acceptable.

**Best alternative if in-repo ever becomes unworkable (NOT built):**
host the three big blobs outside the repo and fetch them by URL —
1. **GitHub Release assets on the same repo + jsDelivr CDN** (free, no
   card): upload `tiny-voca-neural-egyptian.onnx` (26.0 MiB),
   `arz_dict` (39.1 MiB), and the ORT wasm files as release assets;
   serve via `https://cdn.jsdelivr.net/gh/mahmoud-montaser14/DocuMind-Full@<tag>/…`
   — jsDelivr's GitHub endpoint caps files at 50 MB, and every file here
   fits (largest 39.1 MB). The frontend base URL, ORT `wasmPaths`, and
   model URL are already single constants, so the swap is config-only.
2. **Hugging Face Hub, direct** (also free, no card): the same files are
   already hosted at `huggingface.co/oddadmix/tiny-voca-neural-egyptian-code-switching`
   (ONNX + `espeak-ng-arz.tar.gz`); needs a CORS check before use.
   R2/S3-style object storage was NOT chosen: it needs a card for signup,
   which Mahmoud does not have.

---

## 2. File list + exact sizes

All paths under `web/tts/` in the working tree
(`~/workspace/goals/aspirant-league-generative-ai-intern-assessment/files/aspirant-genai-assessment/`).
Total: **127,520,242 B** (121.6 MiB), **94 files**.

### 2.1 `assets/` — staged model + voice + frontend data (79,772,175 B)

Copied byte-for-byte from `~/workspace/flutter-tiny-voca/app/assets/`
(the Flutter demo's proven assets). No file was modified.

| Path | Bytes | Source / note |
|---|---|---|
| `assets/tiny-voca-neural-egyptian.onnx` | 27,285,164 | `app/assets/models/tiny-voca-neural-egyptian.onnx`; sha256 `f3099dc042bfb9c66d0f61802c23e11c0f601102c618a751deb3dee4e8716a64` (matches PHASE_B_REPORT.md exactly) |
| `assets/espeak/arz_dict` | 40,952,486 | fork voice dictionary (the 41 MB file; `dictsource/arz_list` is 1,828,478 lines) |
| `assets/espeak/intonations` | 2,584 | |
| `assets/espeak/lang/sem/arz` | 91 | empty marker file (present in the Flutter bundle; kept for path fidelity) |
| `assets/espeak/phondata` | 600,104 | |
| `assets/espeak/phonindex` | 49,154 | |
| `assets/espeak/phontab` | 64,268 | |
| `assets/frontend/arz/*` (16 files) | 4,553,676 | Egyptian lexicon tables; 5 files gzipped (see §4) |
| `assets/frontend/dizione/*` (19 files) | 6,264,632 | English (dizione/CMUdict) tables + 3 LICENSE files |
| **assets total** | **79,772,175** | |

### 2.2 `ort/` — ONNX Runtime Web 1.31.1 (44,867,417 B)

Vendored from npm `onnxruntime-web@1.31.1` (see §5). **Note the rename:**
upstream retired the old `ort.web.min.js` name — in 1.31.x the browser
bundle is **`ort.min.js`**. The client orchestrator (`tiny-voca.js`,
client worker's file) currently references `/tts/ort/ort.web.min.js`,
which does NOT exist — see §7 flags.

| Path | Bytes | Role |
|---|---|---|
| `ort/ort.min.js` | 371,810 | browser bundle (API + wasm backend loader); `<script src="/tts/ort/ort.min.js">` exposes global `ort` |
| `ort/ort.wasm.min.js` | 53,796 | wasm-backend-only bundle (kept for the client worker; the full `ort.min.js` is the default) |
| `ort/ort-wasm-simd-threaded.wasm` | 14,848,852 | SIMD+threads wasm binary loaded on first inference |
| `ort/ort-wasm-simd-threaded.mjs` | 24,738 | threaded proxy-worker script loaded alongside the wasm |
| `ort/ort-wasm-simd-threaded.jsep.wasm` | 29,520,971 | JSEP (WebGPU execution provider) binary — lazy-loaded ONLY if the client enables the WebGPU EP |
| `ort/ort-wasm-simd-threaded.jsep.mjs` | 47,250 | JSEP proxy-worker script |
| **ort total** | **44,867,417** | |

The `.jsep.*` pair (29,568,221 B) can be deleted to save ~29.5 MB if the
client worker confirms WebGPU will never be used; the wasm-CPU path does
not touch them.

### 2.3 `frontend.js` + `gunzip.js` — compiled Dart frontend (1,953,789 B)

| Path | Bytes | Role |
|---|---|---|
| `frontend.js` | 1,436,386 | Dart frontend compiled to JS (dart2js, SDK 3.14.2); installs `window.TinyVocaFrontend` |
| `frontend.js.map` | 500,539 | source map emitted by `dart compile js` |
| `frontend.js.deps` | 15,780 | dart2js dependency list (build artifact) |
| `gunzip.js` | 1,084 | `window.__tinyVocaGunzip` via `DecompressionStream('gzip')`; MUST load before `frontend.js` |

### 2.4 `frontend-dart/` — Dart source (web copy, ~480 KB)

COPY (never moved) of `~/workspace/flutter-tiny-voca/app/lib/frontend/`
(35 files: 33 `.dart` + `INPUT_CONTRACT.md` + `MISMATCHES.md`), with the
three `dart:io` seams replaced for dart2js (see §4) plus two new files:

| File | Change vs the Flutter original |
|---|---|
| `assets.dart` | `FileAssetLoader` (dart:io) REMOVED; added `FetchAssetLoader` (dart:html XHR/fetch). `AssetLoader` interface unchanged. |
| `espeak_bridge.dart` | `ProcessEspeakBridge` (dart:io) REMOVED; `EspeakBridge` interface unchanged. |
| `arz/gzip_io.dart` | `dart:io` gzip REMOVED; `GzipDecoder` is now `Future<String> Function(Uint8List)`; `jsGunzipDecode` calls `window.__tinyVocaGunzip` (`gunzip.js`). |
| `arz/lexicon.dart` | ONE line: `gz()` now `await`s the async decoder; default decoder is `jsGunzipDecode`. |
| `wasm_bridge.dart` | NEW: `WasmEspeakBridge implements EspeakBridge` via `window.__tinyVocaEspeak` (see §6). |
| `web_entry.dart` | NEW: `main()` installs `window.TinyVocaFrontend`. |
| `pubspec.yaml` | NEW: package `tiny_voca_frontend_web`, SDK `^3.14.0`, zero dependencies. |
| everything else (`text_frontend.dart`, `symbols.dart`, `arz/*`, `dizione/*`) | byte-identical to the Flutter copy. Verified: `grep -r "dart:io"` over the copy finds only mentions inside comments. |

A `.dart_tool/` directory (from `dart pub get`) sits inside
`frontend-dart/`; it is generated build state, not source.

### 2.5 NOT mine — `tiny-voca.js` (18,628 B at last check)

Written by the parallel client worker (first seen 2026-12-08 00:14 UTC;
still being edited by them — size grew 16,579 → 18,628 B during this
round). It is the page-side orchestrator that wires ORT + `frontend.js` +
the `/agent/diacritize` endpoint. The assets worker did not write or
modify it; it is listed here only so the inventory is complete. Two of
its assumptions are wrong as built — see §7 flags.

### 2.6 `espeak.js` + `espeak_wasm.js` + `espeak_wasm.wasm` — espeak WASM (396,390 B)

Built this round from the Phase C wrapper + the fork (see §6). The
module was verified in Node against the staged voice data (see §8).

| Path | Bytes | Role |
|---|---|---|
| `espeak.js` | 5,368 | glue: loads the module, fetches `/tts/assets/espeak/*` into MEMFS, inits the `arz` voice, installs `window.__tinyVocaEspeak` |
| `espeak_wasm.js` | 62,089 | Emscripten MAIN_MODULE JS (emcc 7.0.3); loads `espeak_wasm.wasm` from the same directory |
| `espeak_wasm.wasm` | 328,933 | the fork's libespeak-ng + Phase C wrapper, single-threaded (no `-pthread`, so no SharedArrayBuffer / COOP-COEP headers needed) |
| `wasm-build/CMakeLists.txt` | 2,679 | the exact CMake used to build the module (scratch dir was `/tmp/wasm-espeak/`) |
| `wasm-build/e2e_node_test.cjs` | 5,444 | Node end-to-end test: glue + `frontend.js` with disk-backed fetch/XHR shims (see §8) |
| `wasm-build/wasm_verify_node.cjs` | 2,424 | Node test of the raw module: MEMFS staging + init + golden IPA checks |
| **espeak total** | **396,390** | |

---

## 3. JS API surface (as built)

Load order on the page (the client worker owns `web/index.html`):

```
1. web/tts/gunzip.js        — window.__tinyVocaGunzip (REQUIRED, before frontend.js)
2. web/tts/espeak.js        — window.__tinyVocaEspeak (loads espeak_wasm.js itself;
                            do NOT add a separate <script> for espeak_wasm.js)
3. web/tts/frontend.js      — window.TinyVocaFrontend (this round)
4. web/tts/ort/ort.min.js   — global `ort` (order vs frontend.js does not matter)
```

### 3.1 `window.TinyVocaFrontend` (from `frontend.js`)

```js
TinyVocaFrontend.supported(): boolean
// true iff the espeak WASM glue installed window.__tinyVocaEspeak.
// False until the WASM module is built. Check this before offering the
// website voice in the UI; when false, fall back to Orpheus/gTTS.

TinyVocaFrontend.textToTokenIds(text, voice?): Promise<{
  ids: number[],       // ONNX `tokens` — 84-symbol ids, <bos> … <eos>
  stress: number[],    // ONNX `stress` — parallel per-token stress
  symbols: string[],   // the phoneme symbols (debug/display)
  voiceIndex: number,  // ONNX `voice`: 0 = arzcs_male, 1 = arzcs_female
  unknown: string[]    // phones that fell back to <unk> (usually [])
}>
// text: string (diacritized Egyptian / code-switched English).
// voice: 'arzcs_female' (default) or 'arzcs_male'; anything else rejects.
//   Token ids and stress do NOT depend on the voice; voiceIndex is returned
//   so the caller can feed the ONNX session directly.
// First call fetches the frontend tables (~10.8 MB) and verifies the espeak
// voice, then caches the loaded frontend for the page lifetime.
// Rejects on: empty / unpronounceable text; missing espeak WASM module;
// any failed table fetch; unknown voice name.
```

ONNX session contract (PHASE_B_REPORT.md §5, unchanged): inputs
`tokens` int64 `[1, N]`, `stress` int64 `[1, N]`, `voice` int64 `[1]`,
`speed` float32 `[1]` (1.0 = normal); outputs `audio` float32 `[1, T]`
@ 24 kHz (T = frames × 256; scale the whole utterance to 0.99 if it peaks
above 1.0) and `durations` int64 `[1, N]`; `max_tokens` = 512 phonemes per
utterance — split long texts into sentences exactly like
`tiny_voca/infer.py::sentences` + `finished` (the Dart statics
`TextFrontend.sentences` / `finished` / `shorter` exist in the compiled
bundle but are NOT exposed on `window.TinyVocaFrontend`; the orchestrator
must do its own sentence splitting or ask for an export).

### 3.2 `window.__tinyVocaGunzip` (from `gunzip.js`)

```js
__tinyVocaGunzip(bytes: Uint8Array): Promise<string>
// Decompresses gzip bytes to UTF-8 text via DecompressionStream('gzip').
// Used by the Dart frontend to read the gzipped lexicon tables.
// Requires DecompressionStream (Chrome/Edge/Firefox; Safari ≥ 16.4).
// Smoke-tested in Node 24 (see §8).
```

### 3.3 `window.__tinyVocaEspeak` (from `espeak.js` — §6)

```js
__tinyVocaEspeak = {
  phonemizeWords: (words: string[]) => Promise<string[]>,
  // IPA strings aligned 1:1 with `words` ("" for empty inputs) — exactly
  // the `--ipa` output of `espeak-ng -xq --ipa -v arz` per word.
  verifyArzVoice: () => Promise<void>,
  // Resolves only if the fork's `arz` voice is listed; MUST reject for a
  // stock espeak-ng build (Cairene stress lives in the fork's dictionary.c).
}
```

---

## 4. Build recipe — Dart frontend → `frontend.js`

Toolchain: Dart SDK 3.14.2 at
`~/workspace/flutter-tiny-voca/tooling/dart-sdk/bin/dart` (the same SDK
Phase D used). No network needed: the web package has zero dependencies.

```sh
WT=~/workspace/goals/aspirant-league-generative-ai-intern-assessment/files/aspirant-genai-assessment/web/tts
# 1. Copy (never move) the Flutter frontend into the working tree:
cp -r ~/workspace/flutter-tiny-voca/app/lib/frontend "$WT/frontend-dart"
# 2. Replace the three dart:io seams in the COPY only (never the original):
#    - frontend-dart/assets.dart      -> FetchAssetLoader (dart:html XHR)
#    - frontend-dart/espeak_bridge.dart -> drop ProcessEspeakBridge
#    - frontend-dart/arz/gzip_io.dart -> async decoder via __tinyVocaGunzip
#    - frontend-dart/arz/lexicon.dart -> one line: await the async decoder
#    - add frontend-dart/wasm_bridge.dart, web_entry.dart, pubspec.yaml
# 3. Resolve (zero deps) + check + compile:
cd "$WT/frontend-dart"
~/workspace/flutter-tiny-voca/tooling/dart-sdk/bin/dart pub get --offline
~/workspace/flutter-tiny-voca/tooling/dart-sdk/bin/dart analyze web_entry.dart
~/workspace/flutter-tiny-voca/tooling/dart-sdk/bin/dart compile js -o ../frontend.js web_entry.dart
#    -> ../frontend.js (1,436,386 B) + ../frontend.js.map + ../frontend.js.deps
node --check ../frontend.js ../gunzip.js
```

**Known quirk — `dart:html` is deprecated in SDK 3.14** (analyzer info
`deprecated_member_use`: "Use package:web and dart:js_interop instead").
`dart:html` still compiles and works in dart2js 3.14; switching to
`package:web` would add a pub dependency (network fetch) for no behavior
gain, so the deprecation is deliberately left in place. Revisit if a
future SDK removes `dart:html`.

**Dart 3.14 interop notes (found by `dart analyze` while building):**
- `JSObject.hasProperty()` returns `JSBoolean`, not `bool` — use `.toDart`.
- `JSPromise` has a `.toDart` getter returning `Future<T>`; there is no
  top-level `promiseToFuture` in `dart:js_interop` in 3.14.
- `List<int>.toJS` / `int.toJS` etc. need SDK `^3.14.0` (pubspec states it).

---

## 5. Build recipe — ONNX Runtime Web (`ort/`)

```sh
WT=~/workspace/goals/aspirant-league-generative-ai-intern-assessment/files/aspirant-genai-assessment/web/tts
mkdir -p "$WT/ort" && cd "$WT/ort"
npm pack onnxruntime-web          # -> onnxruntime-web-1.31.1.tgz (34,586,352 B)
tar xzf onnxruntime-web-1.31.1.tgz -C x package/dist/ort.min.js \
  package/dist/ort.wasm.min.js \
  package/dist/ort-wasm-simd-threaded.wasm \
  package/dist/ort-wasm-simd-threaded.mjs \
  package/dist/ort-wasm-simd-threaded.jsep.wasm \
  package/dist/ort-wasm-simd-threaded.jsep.mjs
mv x/package/dist/* . && rm -rf x onnxruntime-web-1.31.1.tgz
```

- Source: npm registry, `onnxruntime-web@1.31.1`
  (`https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.31.1.tgz`),
  package.json `version: 1.31.1`, license MIT.
- The tarball is deleted after extraction; re-run the recipe to reproduce.
- The client sets `ort.env.wasm.wasmPaths = '/tts/ort/'` so the wasm
  binaries load from the same directory as `ort.min.js`.
- To upgrade: `npm pack onnxruntime-web@<version>` and re-extract the
  same six files; note the bundle name — 1.31.x calls it `ort.min.js`
  (older versions called it `ort.web.min.js`).

---

## 6. espeak WASM — BUILT AND VERIFIED (2026-12-08 ~02:20 EET)

**Status: BUILT.** `web/tts/espeak.js` (glue) + `web/tts/espeak_wasm.js` /
`espeak_wasm.wasm` (Emscripten 7.0.3 build of the fork) are staged, and the
module phonemizes the golden words correctly against the staged voice
data (see §8). `TinyVocaFrontend.supported()` is `true` once `espeak.js`
loads. The piece this round expected to be blocked is the piece that
landed.

### 6.1 How it was built

Toolchain install (sandbox quirk found and worked around):
1. Verified emsdk is NOT installed: no `~/emsdk`, no `emcc`/`wasm-ld`.
2. `git clone --depth 1 https://github.com/emscripten-core/emsdk.git
   ~/emsdk` — SUCCEEDED (network works; the egress proxy passes git/curl).
3. `./emsdk install latest` — FAILED on unpacking its own Node download:
   `tar: ... Cannot change ownership to uid 1000, gid 1000: Operation not
   permitted` / `['tar', '-xf', '.../node-v24.19.0-linux-x64.tar.xz',
   '--strip', '1'] failed with error code 2` / `error: installation
   failed!` Root cause: this sandbox blocks `chown` (same quirk that
   makes `cp -a` fail). emsdk invokes GNU tar, which — running as root —
   defaults to preserving the archive's recorded owner (uid 1000).
4. Retry with `TAR_OPTIONS='--no-same-owner'` (GNU tar honors this env
   var) after `rm -rf node/24.19.0_64bit` — **SUCCEEDED**:
   `node-24.19.0-64bit` + `releases-2762556ab2453559dda8ae47fd0649e65afcf424-64bit`
   installed; `Done installing SDK
   'sdk-releases-2762556ab2453559dda8ae47fd0649e65afcf424-64bit'`, exit 0.
   `./emsdk activate latest` + `emcc --version` → **emcc 7.0.3
   (6503d1c639b451875dddf2391902505bc7a1f3ce)**. The toolchain lives at
   `~/emsdk/` and is reusable for rebuilds.

WASM build (scratch dir `/tmp/wasm-espeak/`; fork source + Phase C
wrapper read-only, never modified; the CMakeLists is staged at
`web/tts/wasm-build/CMakeLists.txt`):
- `emcmake cmake -B /tmp/wasm-espeak/build -S /tmp/wasm-espeak
  -DCMAKE_BUILD_TYPE=Release` — **configure SUCCEEDED** (12.7 s):
  `shared: OFF, mbrola: OFF, libsonic: OFF, libpcaudio: OFF, klatt: ON,
  speech-player: OFF, async: OFF`. `COMPILE_INTONATIONS=OFF` (the data
  is already staged; no `NativeBuild_DIR` dance needed).
- `cmake --build /tmp/wasm-espeak/build -j2 --target espeak_wasm` —
  **BUILD_EXIT=0** (~14 s). Outputs: `espeak_wasm.js` (62,089 B) +
  `espeak_wasm.wasm` (328,933 B). Only warning: `emcc: warning:
  unexpected binaryen version: 134 (expected 133) [-Wversion-check]` —
  non-fatal, version skew inside the emsdk release.
- The target is a MAIN_MODULE executable exporting the Phase C
  `tv_espeak_*` API (`tv_espeak_init/shutdown/is_initialized/phonemize/
  free/last_error/version`) plus `ccall/cwrap/UTF8ToString/stringToUTF8/
  lengthBytesUTF8` and `FS`, with `-s ALLOW_MEMORY_GROWTH=1
  -s INITIAL_MEMORY=134217728` (128 MB; `arz_dict` alone is 41 MB).
  No `-pthread`: the wrapper's mutex is a single-threaded no-op under
  Emscripten, so no SharedArrayBuffer / COOP-COEP headers are needed.
- The voice data is deliberately NOT preloaded into the build: the glue
  fetches the staged files from `/tts/assets/espeak/` into MEMFS at
  runtime (single copy of the data, browser-cached).

Two build gotchas (Emscripten 7.0.3 — both found by the Node verify
failing, both fixed by a re-link, not a source change):
1. `Module.FS` was `undefined` at runtime even with
   `-s FORCE_FILESYSTEM=1` — in Emscripten 7, `FS` must ALSO be listed in
   `-s EXPORTED_RUNTIME_METHODS` (…`lengthBytesUTF8,FS`). Without it the
   filesystem code is present but not attached to `Module`.
2. `FORCE_FILESYSTEM=1` itself is still required: without it the FS
   implementation is dead-code-eliminated from the build.

### 6.2 The glue (`web/tts/espeak.js`)

Installs `window.__tinyVocaEspeak` per §3.3. Behavior:
- The object is installed synchronously when the script runs, so
  `supported()` turns true as soon as `espeak.js` loads.
- Module load + data fetch + init happen lazily on the FIRST method call
  and are shared afterwards (one `ready` promise; a failed setup clears
  it so a later call retries).
- Data staging fetches the 6 staged files (`arz_dict`, `intonations`,
  `phondata`, `phonindex`, `phontab`, `lang/sem/arz`) from
  `/tts/assets/espeak/` into MEMFS at `/espeak-ng-data/`, then calls
  `tv_espeak_init('/espeak-ng-data')`. Init selects the fork's `arz`
  voice (`SetVoiceByName("arz")`) and FAILS on a stock espeak-ng data dir
  — a successful init IS the fork check; there is no silent fallback.
- `phonemizeWords` short-circuits empty/whitespace words to `""` without
  a call (matches the Dart bridge's contract); non-empty words go
  one-by-one through `tv_espeak_phonemize` + `tv_espeak_free`.
- Load rule: `espeak.js` loads `espeak_wasm.js` itself (dynamic
  `<script>`). Do NOT add a separate `<script>` for `espeak_wasm.js` on
  the page — double execution of the Emscripten script is untested and
  unnecessary.

### 6.3 Rebuilding

```sh
source ~/emsdk/emsdk_env.sh
# If ~/emsdk is gone: git clone --depth 1 https://github.com/emscripten-core/emsdk.git ~/emsdk
#   && cd ~/emsdk && TAR_OPTIONS='--no-same-owner' ./emsdk install latest && ./emsdk activate latest
emcmake cmake -B /tmp/wasm-espeak/build -S web/tts/wasm-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/wasm-espeak/build -j2 --target espeak_wasm
cp /tmp/wasm-espeak/build/espeak_wasm.js /tmp/wasm-espeak/build/espeak_wasm.wasm web/tts/
node --check web/tts/espeak_wasm.js
node web/tts/wasm-build/wasm_verify_node.cjs   # golden IPA checks (see §8)
node web/tts/wasm-build/e2e_node_test.cjs      # glue + frontend end-to-end
```

**What a rebuild must NOT do:** ship a stock-espeak WASM build.
`verifyArzVoice` must reject anything without the fork's `arz` voice —
the Cairene stress rule lives in the fork's `dictionary.c`
(`STRESSPOSN_CAIRENE`), and stock output would be silently worse.

---

## 7. Flags for the client worker (read before wiring `web/index.html`)

1. **ORT script name is `ort.min.js`, not `ort.web.min.js`.**
   `tiny-voca.js` line 47 sets `ORT_SCRIPT_URL = "/tts/ort/ort.web.min.js"`.
   That file does not exist in onnxruntime-web 1.31.1 (upstream renamed the
   browser bundle). Use `/tts/ort/ort.min.js`. Do NOT paper over it with a
   duplicate copy under the old name — the rename is a version fact, and a
   duplicate would silently go stale on the next upgrade.
2. **`textToTokenIds` returns real `stress`, not zeros.** The comment in
   `tiny-voca.js` ("The frontend contract gives token ids only, no stress,
   so stress is all zeros") is wrong as built: the promise resolves with
   `{ids, stress, symbols, voiceIndex, unknown}` where `stress` is the
   frontend's real per-token stress (Egyptian 1/2, English 0/1/2). Feed
   the returned `stress` array to the ONNX session; do not zero it.
3. **Load order: `gunzip.js` → `espeak.js` → `frontend.js`.** `gunzip.js`
   must load before `frontend.js` (the Dart code calls
   `window.__tinyVocaGunzip` during the first `textToTokenIds`).
   `espeak.js` loads `espeak_wasm.js` itself — do NOT add a separate
   `<script>` for `espeak_wasm.js`. `supported()` reads
   `window.__tinyVocaEspeak` at call time, so `espeak.js` only needs to
   be present before the first `textToTokenIds` call, not necessarily
   before `frontend.js` loads.
4. **Do not call `textToTokenIds` with raw (non-diacritized) text in
   production.** The diacritization step is a validated requirement
   (Mahmoud's phone test 2026-12-07: diacritized text "اشتغل افضل بكتير").
   The server endpoint `/agent/diacritize` is the client worker's / server
   worker's piece, not this round's.
5. **First-call latency is fetch-bound.** The first `textToTokenIds` call
   fetches ~10.8 MB of frontend tables (gzipped lexicons are decompressed
   in-browser) and verifies the espeak voice. Warm up early (call once
   with a trivial string after page load) rather than on the first user
   tap, and surface a loading state — do not block the first tap on it.

---

## 8. Verification done this round (and NOT done)

**Done (2026-12-08 ~02:10–02:35 EET):**
- `dart analyze web_entry.dart` — **No issues found.**
- `dart compile js` — compiled 11,319,415 input bytes to 1,436,386
  characters of JS in 4.95 s (SDK 3.14.2).
- `node --check frontend.js gunzip.js espeak.js espeak_wasm.js` — all
  **syntax OK**.
- `node` load smoke of `frontend.js` WITHOUT espeak (window shim, no
  DOM): `TinyVocaFrontend` present; `supported()` → `false`;
  `textToTokenIds('أهلا', 'arzcs_female')` **rejects with the designed
  StateError** ("espeak WASM module not loaded…").
- `gunzip.js` round-trip smoke in Node 24 (gzip of Arabic text →
  `__tinyVocaGunzip` → identical string) — **PASS**.
- `grep -r "dart:io"` over `frontend-dart/` — only comment mentions; no
  `dart:io` import remains in the web build's import graph.
- ONNX copy sha256 matches PHASE_B exactly
  (`f3099dc0…a64`); staged sizes re-measured after copy (§2).
- **espeak WASM module build** (emcc 7.0.3, `BUILD_EXIT=0`; only a
  non-fatal binaryen version warning) — see §6.1.
- **WASM module Node verify** (`wasm-build/wasm_verify_node.cjs`):
  version `1.53.0`; `tv_espeak_init('/espeak-ng-data')` rc `0`;
  `is_initialized` 1; `أهلا` → `ʔˈahlan` **PASS**,
  `بيك` → `bˈiːk` **PASS** (Phase E goldens),
  `أهلا بيك` → `ʔˈahlan bˈiːk` — **ALL PASS**.
- **Glue + frontend end-to-end in Node** (`wasm-build/e2e_node_test.cjs`,
  disk-backed fetch/XHR shims, no browser): `supported()` → `true`;
  `verifyArzVoice()` resolves; `phonemizeWords(['أهلا','بيك',''])` →
  `["ʔˈahlan","bˈiːk",""]` **PASS**;
  `textToTokenIds('أهلا بيك', 'arzcs_female')` →
  `ids [1,18,44,30,33,44,32,3,12,47,15,2]`,
  `symbols ["<bos>","ʔ","a","h","l","a","n","<sp>","b","iː","k","<eos>"]`,
  `stress [0,0,1,0,0,0,0,0,0,1,0,0]`, `voiceIndex 1`, `unknown []`;
  code-switched `textToTokenIds('أهلا بيك يا team', 'arzcs_male')` →
  `ids [1,18,44,30,33,44,32,3,12,47,15,3,36,44,3,13,47,31,2]`,
  `voiceIndex 0`, `unknown []` — **ALL PASS** (bos=1, eos=2, parallel
  arrays, ids in 0..83). Note: this exercises the real Dart frontend +
  the real WASM module against the real staged tables; the shims stand in
  for the browser's fetch/XHR/DOM only.
- No full test suite, no harness run, no push, no live SQL (per Mahmoud's
  testing rule for tonight). No API keys anywhere in this tree.

**NOT done / owed:**
- A real BROWSER run of `textToTokenIds` + ONNX Runtime Web inference
  (the Node E2E proves the code paths, not the browser: real fetch,
  `DecompressionStream`, and ORT wasm loading in Chrome/Safari, then
  compare ids against the Dart goldens in `frontend-dart/` /
  `~/workspace/flutter-tiny-voca/app/test/` and `audio` output vs the
  Phase B WAVs).
- Cache headers for `web/tts/assets/*` on Vercel (see §1 caveats).
- First-push watch: the push coordinator must confirm the deploy carrying
  `web/tts/` succeeds (see §1 residual risk).

---

## 9. Reproduce everything (one block)

```sh
WT=~/workspace/goals/aspirant-league-generative-ai-intern-assessment/files/aspirant-genai-assessment/web/tts
DART=~/workspace/flutter-tiny-voca/tooling/dart-sdk/bin/dart
# Dart frontend (§4): copy, patch the 3 seams, pub get, analyze, compile
# ORT (§5): npm pack onnxruntime-web@1.31.1, extract the 6 dist files
# Assets (§2.1): cp the ONNX model + espeak-ng-data/ + frontend/ from
#   ~/workspace/flutter-tiny-voca/app/assets/ (verify the ONNX sha256)
# espeak WASM (§6): source ~/emsdk/emsdk_env.sh (TAR_OPTIONS workaround on
#   first install), emcmake configure + build wasm-build/CMakeLists.txt,
#   stage espeak_wasm.js/.wasm, verify with wasm-build/*.cjs
```

**Sources consulted:** `~/workspace/flutter-tiny-voca/docs/WEBSITE_TTS_PLAN.md`,
`PHASE_B_REPORT.md` (ONNX contract + sha256), `PHASE_C_REPORT.md` (fork
source, `USE_SPEECHPLAYER=OFF`, cross-compile notes), `PHASE_D_REPORT.md`
(frontend port + asset sizes), `PHASE_E_REPORT.md` (app orchestration),
`app/lib/frontend/INPUT_CONTRACT.md`; Vercel limits page
(`https://vercel.com/docs/limits/overview`, last_updated 2026-09-16,
read 2026-12-08 00:10 UTC).
