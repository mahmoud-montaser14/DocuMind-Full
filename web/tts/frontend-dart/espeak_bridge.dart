/// The espeak-ng fork boundary — WEB copy.
///
/// This file is the web variant of `app/lib/frontend/espeak_bridge.dart`
/// from the Flutter demo (`~/workspace/flutter-tiny-voca/`). The
/// [EspeakBridge] interface is unchanged. The original's
/// [ProcessEspeakBridge] shells out to a fork binary via `dart:io`, which
/// does not exist in dart2js, so it is dropped here; the web implementation
/// is [WasmEspeakBridge] in `wasm_bridge.dart`, backed by the espeak-ng
/// fork compiled to WebAssembly (see `web/tts/README.md` — the WASM module
/// is NOT built yet).
///
/// Semantics (from the original file doc, unchanged):
///
/// * `phonemizeWords(words)` sends each word as ONE record; the result
///   aligns 1:1 with the input: `result[i]` is the `--ipa` output of
///   `espeak-ng -xq --ipa -v arz` for `words[i]`, `""` for an empty input.
///   Newlines inside one record's output are collapsed to spaces. Records
///   are pre-normalized (`normalize.dart`); the binary is never fed raw
///   clause punctuation.
/// * `verifyArzVoice()` throws unless a voice with language `arz` is
///   listed. A stock espeak-ng install MUST be rejected: the Cairene stress
///   rule lives in the fork's `dictionary.c`, so stock output would be
///   silently worse.
library;

/// One record per word through the fork's `arz` voice.
abstract class EspeakBridge {
  /// IPA strings aligned 1:1 with [words] (`""` for empty inputs).
  Future<List<String>> phonemizeWords(List<String> words);

  /// Throws unless the `arz` voice is present in this fork build.
  Future<void> verifyArzVoice();
}
