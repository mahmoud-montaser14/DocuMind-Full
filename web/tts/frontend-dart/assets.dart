/// Asset loading abstraction — WEB copy.
///
/// This file is the web variant of `app/lib/frontend/assets.dart` from the
/// Flutter demo (`~/workspace/flutter-tiny-voca/`). The original's
/// `FileAssetLoader` uses `dart:io`, which does not exist in dart2js, so the
/// web build replaces it with [FetchAssetLoader] (fetch/XHR over HTTP).
/// The [AssetLoader] interface itself is unchanged, so the rest of the
/// frontend code is byte-identical to the Flutter copy.
///
/// Staged tables live under `web/tts/assets/frontend/` on the DocuMind site
/// and are fetched relative to the page (see `web/tts/README.md`).
library;

import 'dart:convert';
import 'dart:html' show HttpRequest;
import 'dart:typed_data';

abstract class AssetLoader {
  Future<String> readText(String relativePath);
  Future<Uint8List> readBytes(String relativePath);

  Future<Map<String, dynamic>> readJson(String relativePath) async =>
      jsonDecode(await readText(relativePath)) as Map<String, dynamic>;
}

/// Loads assets over HTTP from [baseUrl] (e.g. `/tts/assets/frontend`).
///
/// `readText` uses `HttpRequest.getString` (XHR); `readBytes` requests an
/// `arraybuffer`. A missing file rejects the future (XHR error / non-2xx),
/// so a failed first load surfaces loudly instead of silently degrading.
class FetchAssetLoader extends AssetLoader {
  FetchAssetLoader(this.baseUrl);
  final String baseUrl;

  String _url(String relativePath) => '$baseUrl/$relativePath';

  @override
  Future<String> readText(String relativePath) =>
      HttpRequest.getString(_url(relativePath));

  @override
  Future<Uint8List> readBytes(String relativePath) async {
    final req = await HttpRequest.request(_url(relativePath),
        responseType: 'arraybuffer');
    return (req.response as ByteBuffer).asUint8List();
  }
}
