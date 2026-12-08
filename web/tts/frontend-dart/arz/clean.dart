/// Phoneme cleaning: espeak-ng `arz` IPA -> Kokoro token stream.
/// Direct port of `code/arz_frontend/clean.py`.
library;

import 'vocab.dart';

final RegExp _langMark = RegExp(r'\((?:en|arz)\)');

const Map<String, String> _phonemeFixups = {
  'ˤ': '', '.': '', '̪': '', '[': '', ']': '', '{': '', '}': '',
};

final RegExp _digit = RegExp(r'[0-9\u0660-\u0669]');
final RegExp _ws = RegExp(r'\s+');

/// Clean raw espeak `arz` IPA into the final Kokoro token string.
/// Raises [ArgumentError] if a digit survived G2P or a symbol is out of vocab.
String cleanPhonemes(String ipa, [String source = '']) {
  var ph = ipa.replaceAll(_langMark, '');
  for (final entry in _phonemeFixups.entries) {
    ph = ph.replaceAll(entry.key, entry.value);
  }
  ph = ph.replaceAll(_ws, ' ').trim();
  final m = _digit.firstMatch(ph);
  if (m != null) {
    throw ArgumentError(
      "digit '${m.group(0)}' survived G2P (from input ${source.length > 80 ? source.substring(0, 80) : source}): $ph",
    );
  }
  validateVocab(ph, source);
  return ph;
}
