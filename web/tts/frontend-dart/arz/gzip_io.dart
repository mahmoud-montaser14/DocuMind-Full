/// Gzip decoding for the bundled lexicon tables — WEB copy.
///
/// This file is the web variant of `app/lib/frontend/arz/gzip_io.dart`
/// from the Flutter demo (`~/workspace/flutter-tiny-voca/`). The lexicon
/// assets ship gzipped (`readings.tsv.gz` etc.) to keep the staged size
/// small. Browsers have no synchronous gzip API, and `dart:io`'s gzip codec
/// does not exist in dart2js, so the web decoder is ASYNC: the [GzipDecoder]
/// typedef here returns a [Future], and [Lexicon.load] awaits it (see the
/// one-line change in `lexicon.dart`).
///
/// The decode itself runs in plain JS: [jsGunzipDecode] calls
/// `window.__tinyVocaGunzip` (defined in `web/tts/gunzip.js`, loaded BEFORE
/// `frontend.js`), which pipes the bytes through the browser's
/// `DecompressionStream('gzip')`. No decompressed copies are staged.
library;

import 'dart:js_interop';
import 'dart:js_interop_unsafe';
import 'dart:typed_data';

/// Decodes gzip bytes to a UTF-8 string. Async on web: the browser's
/// `DecompressionStream` API is promise-based.
typedef GzipDecoder = Future<String> Function(Uint8List bytes);

/// The web gzip decoder: delegates to `window.__tinyVocaGunzip`
/// (`web/tts/gunzip.js` — must load before `frontend.js`).
Future<String> jsGunzipDecode(Uint8List bytes) async {
  if (!globalContext.hasProperty('__tinyVocaGunzip'.toJS).toDart) {
    throw StateError('window.__tinyVocaGunzip is missing — '
        'load web/tts/gunzip.js before web/tts/frontend.js');
  }
  final fn = globalContext['__tinyVocaGunzip'] as JSFunction;
  final promise =
      fn.callAsFunction(globalContext, bytes.toJS) as JSPromise<JSString>;
  return (await promise.toDart).toDart;
}
