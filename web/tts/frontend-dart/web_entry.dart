/// Web entry point: compiles to `web/tts/frontend.js` and installs
/// `window.TinyVocaFrontend` (see `web/tts/README.md` for the API).
///
/// Load order on the page (the client worker owns `web/index.html`):
///   1. `web/tts/gunzip.js`        — `window.__tinyVocaGunzip`
///   2. `web/tts/espeak.js`        — `window.__tinyVocaEspeak` (NOT built yet)
///   3. `web/tts/frontend.js`      — this file; installs `TinyVocaFrontend`
///   4. `web/tts/ort/ort.min.js`   — ONNX Runtime Web (client wires the session)
///
/// The frontend tables are fetched lazily on the first `textToTokenIds`
/// call and cached for the page lifetime. The espeak WASM module is
/// required: without it `supported()` is false and `textToTokenIds`
/// rejects (the Egyptian side cannot phonemize without the fork's `arz`
/// voice — there is no silent fallback).
library;

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'assets.dart';
import 'text_frontend.dart';
import 'wasm_bridge.dart';

/// Base URL of the frontend tables — jsDelivr serving the orphan branch
/// `tts-assets` (2026-12-08 asset move; the in-repo tables made the Vercel
/// function bundle exceed 500 MB). F13 (2026-12-11): pinned to the
/// branch's commit — the `@tts-assets` branch ref intermittently 403s on
/// jsDelivr, so the compiled frontend.js must carry this same hash.
const String _frontendBase = 'https://cdn.jsdelivr.net/gh/mahmoud-montaser14/DocuMind-Full@cf283637da47513cf5841260ce0208c06bb5216d/assets/frontend';

/// Voice name -> ONNX voice index (PHASE_B_REPORT.md §5):
/// 0 = `arzcs_male`, 1 = `arzcs_female`. Token ids / stress do NOT depend
/// on the voice; the index is returned so the caller can feed the ONNX
/// session directly (inputs: `tokens`, `stress`, `voice`, `speed`).
const Map<String, int> _voiceIndex = {
  'arzcs_male': 0,
  'arzcs_female': 1,
};

Future<TextFrontend>? _loading;

/// Loads the frontend tables once (fetch) and caches the instance.
/// Throws if the espeak WASM module is absent (`verifyArzVoice`) or any
/// staged table fails to fetch.
Future<TextFrontend> _ensureLoaded() {
  _loading ??= TextFrontend.load(
    FetchAssetLoader(_frontendBase),
    WasmEspeakBridge(),
  );
  return _loading!;
}

String _asString(JSAny? value, String fallback) {
  if (value == null) return fallback;
  if (value is JSString) return value.toDart;
  return fallback;
}

void main() {
  final api = JSObject();

  /// `supported(): boolean` — true iff the espeak WASM glue installed
  /// `window.__tinyVocaEspeak`. False until the WASM module is built.
  api['supported'] = (() => WasmEspeakBridge.isAvailable).toJS;

  /// `textToTokenIds(text, voice?): Promise<{ids, stress, symbols,
  /// voiceIndex, unknown}>` — phonemizes `text` (Egyptian + code-switched
  /// English) and returns the ONNX token ids + parallel stress values.
  /// `voice` is `'arzcs_female'` (default) or `'arzcs_male'`; anything else
  /// rejects. Rejects on empty / unpronounceable text, on a missing espeak
  /// WASM module, and on any failed table fetch.
  Future<JSObject> textToTokenIds(JSAny? textArg, JSAny? voiceArg) async {
    final text = _asString(textArg, '');
    final voice = _asString(voiceArg, 'arzcs_female');
    final index = _voiceIndex[voice];
    if (index == null) {
      throw ArgumentError.value(
          voice, 'voice', 'expected arzcs_female or arzcs_male');
    }
    final fe = await _ensureLoaded();
    final ph = await fe.phonemize(text);
    final out = JSObject();
    out['ids'] = ph.ids.toJS;
    out['stress'] = ph.stress.toJS;
    out['symbols'] = ph.symbols.toJS;
    out['voiceIndex'] = index.toJS;
    out['unknown'] = ph.unknown.toJS;
    return out;
  }

  api['textToTokenIds'] = textToTokenIds.toJS;

  globalContext['TinyVocaFrontend'] = api;
}
