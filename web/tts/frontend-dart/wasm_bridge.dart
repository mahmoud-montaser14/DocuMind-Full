/// [EspeakBridge] backed by the espeak-ng fork compiled to WebAssembly.
///
/// The WASM glue (built separately — see `web/tts/README.md`; the module is
/// NOT built yet) must install this global BEFORE `frontend.js` runs:
///
/// ```js
/// window.__tinyVocaEspeak = {
///   // IPA strings aligned 1:1 with `words` ("" for empty inputs), exactly
///   // the `--ipa` output of `espeak-ng -xq --ipa -v arz` per word.
///   phonemizeWords: (words) => Promise<string[]>,
///   // Resolves only if the fork's `arz` voice is listed; rejects otherwise.
///   // A stock espeak-ng build MUST reject: the Cairene stress rule lives
///   // in the fork's `dictionary.c`, so stock output would be silently worse.
///   verifyArzVoice: () => Promise<void>,
/// };
/// ```
///
/// The glue itself wraps the Emscripten module (e.g. `ccall('espeak_ng_…')`
/// or a small C entry point compiled with `-s EXPORTED_FUNCTIONS`), and must
/// point the module at the staged voice data
/// (`/tts/assets/espeak/arz_dict`, …) via `FS`/`ESPEAK_DATA_PATH` — the
/// exact mechanism is the glue author's choice; this bridge only defines
/// the JS surface it calls.
///
/// If the global is absent, [WasmEspeakBridge.isAvailable] is false and
/// every call throws a [StateError] naming the missing module — the
/// frontend never silently falls back to a wrong voice.
library;

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'espeak_bridge.dart';

class WasmEspeakBridge implements EspeakBridge {
  /// True iff the espeak WASM glue installed `window.__tinyVocaEspeak`.
  static bool get isAvailable =>
      globalContext.hasProperty('__tinyVocaEspeak'.toJS).toDart;

  JSObject get _module {
    if (!isAvailable) {
      throw StateError('espeak WASM module not loaded: '
          'window.__tinyVocaEspeak is missing. '
          'See web/tts/README.md § "espeak WASM".');
    }
    return globalContext['__tinyVocaEspeak'] as JSObject;
  }

  JSFunction _fn(String name) {
    final module = _module;
    if (!module.hasProperty(name.toJS).toDart) {
      throw StateError(
          'window.__tinyVocaEspeak.$name is missing from the espeak WASM glue.');
    }
    return module[name] as JSFunction;
  }

  @override
  Future<void> verifyArzVoice() async {
    final promise = _fn('verifyArzVoice').callAsFunction(_module)
        as JSPromise<JSAny?>;
    await promise.toDart;
  }

  @override
  Future<List<String>> phonemizeWords(List<String> words) async {
    final promise = _fn('phonemizeWords')
            .callAsFunction(_module, words.toJS)
        as JSPromise<JSArray<JSString>>;
    final arr = await promise.toDart;
    return [for (var i = 0; i < arr.length; i++) arr[i].toDart];
  }
}
