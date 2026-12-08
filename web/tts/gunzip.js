// window.__tinyVocaGunzip — gzip decoder for the web frontend build.
//
// Uses the browser's DecompressionStream('gzip'). Loaded BEFORE
// web/tts/frontend.js (the Dart code calls it during Lexicon.load).
//
//   __tinyVocaGunzip(bytes: Uint8Array): Promise<string>
//     bytes    — gzip-compressed bytes (the staged *.tsv.gz / *.txt.gz tables)
//     resolves — the decompressed UTF-8 text
//     rejects  — if DecompressionStream is unavailable (Safari < 16.4 and
//                very old browsers) or the bytes are not valid gzip.
//
// This file is plain JS (no build step). It is also smoke-testable in Node
// 18+ (`node --check` for syntax; DecompressionStream is a Node global).
(function () {
  'use strict';
  window.__tinyVocaGunzip = async function (bytes) {
    if (typeof DecompressionStream === 'undefined') {
      throw new Error('DecompressionStream is not available in this browser');
    }
    var stream = new Blob([bytes])
      .stream()
      .pipeThrough(new DecompressionStream('gzip'));
    return await new Response(stream).text();
  };
})();
