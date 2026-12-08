/// Vocabulary for the Egyptian Arabic TTS front-end.
/// Direct port of `code/arz_frontend/vocab.py`.
library;

/// Kokoro's 178-token table as shipped in oddadmix/Nabra-82M-v0.1 config.json
/// (114 populated symbols), PLUS the two free slots Nabra claimed.
const Set<String> kokoroBaseSymbols = {
  ' ', '!', '"', '(', ')', ',', '.', ':', ';', '?', 'A', 'I', 'O', 'Q', 'S', 'T',
  'W', 'Y', 'a', 'b', 'c', 'd', 'e', 'f', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o',
  'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', 'æ', 'ç', 'ð', 'ø', 'ŋ',
  'œ', 'ɐ', 'ɑ', 'ɒ', 'ɔ', 'ɕ', 'ɖ', 'ə', 'ɚ', 'ɛ', 'ɜ', 'ɟ', 'ɡ', 'ɣ', 'ɤ', 'ɥ',
  'ɨ', 'ɪ', 'ɯ', 'ɰ', 'ɲ', 'ɳ', 'ɴ', 'ɸ', 'ɹ', 'ɻ', 'ɽ', 'ɾ', 'ʁ', 'ʂ', 'ʃ', 'ʈ',
  'ʊ', 'ʋ', 'ʌ', 'ʎ', 'ʒ', 'ʔ', 'ʝ', 'ʣ', 'ʤ', 'ʥ', 'ʦ', 'ʧ', 'ʨ', 'ʰ', 'ʲ', 'ˈ',
  'ˌ', 'ː', '̃', 'β', 'θ', 'χ', 'ᵊ', 'ᵝ', 'ᵻ', '—', '“', '”', '…', '→', '↓', '↗',
  '↘', 'ꭧ',
};

/// Indices 7 & 8 are confirmed free in Kokoro-82M config.json (Nabra's slots).
const Map<String, int> extraSymbols = {
  '\u0295': 7, // voiced pharyngeal fricative
  '\u0127': 8, // voiceless pharyngeal fricative
};

final Set<String> knownVocab = {...kokoroBaseSymbols, ...extraSymbols.keys};

/// Raises [ArgumentError] if any character of [text] is outside [knownVocab].
void validateVocab(String text, [String source = '']) {
  final bad = {...text.split('')}..removeAll(knownVocab);
  if (bad.isNotEmpty) {
    final excerpt = source.length > 80 ? '${source.substring(0, 80)}…' : source;
    throw ArgumentError(
      'symbols outside Kokoro vocab ${bad.toList()} in phonemes $text '
      '(from input $excerpt)',
    );
  }
}

/// Strict TTS token set (tiny_voca `text.py`).
const List<String> ttsConsonants = [
  'b', 't', 'd', 'k', 'ɡ', 'q', 'ʔ', 'f', 'v', 'p', 's', 'z', 'ʃ', 'ʒ',
  'x', 'ɣ', 'ħ', 'ʕ', 'h', 'm', 'n', 'l', 'r', 'w', 'j',
];
const List<String> ttsVowels = [
  'a', 'aː', 'i', 'iː', 'u', 'uː', 'e', 'eː', 'o', 'oː', 'ɑ', 'ɑː',
];
const List<String> ttsStress = ['ˈ', 'ˌ'];
final Set<String> ttsTokens = {...ttsConsonants, ...ttsVowels, ...ttsStress};
const Set<String> _ttsVowelChars = {'a', 'i', 'u', 'e', 'o', 'ɑ'};
final Set<String> _ttsConsonantChars = ttsConsonants.toSet();
final Set<String> ttsChars = {...ttsTokens.join().split(''), ' '};

/// Split [ipa] into TTS tokens (ː joins its vowel; space is a word boundary).
/// Raises [ArgumentError] on anything else.
List<String> ttsTokensOf(String ipa) {
  final out = <String>[];
  for (final word in ipa.split(' ')) {
    if (word.isEmpty) continue;
    var i = 0;
    final n = word.length;
    while (i < n) {
      final ch = word[i];
      if (ttsStress.contains(ch)) {
        if (i + 1 >= n || !_ttsVowelChars.contains(word[i + 1])) {
          throw ArgumentError('stress mark not before a vowel in $word');
        }
        out.add(ch);
        i += 1;
      } else if (_ttsVowelChars.contains(ch)) {
        if (i + 1 < n && word[i + 1] == 'ː') {
          out.add(ch + 'ː');
          i += 2;
        } else {
          out.add(ch);
          i += 1;
        }
      } else if (_ttsConsonantChars.contains(ch)) {
        if (i + 1 < n && word[i + 1] == 'ː') {
          throw ArgumentError('length mark after a consonant in $word');
        }
        out.add(ch);
        i += 1;
      } else {
        throw ArgumentError("symbol '$ch' is not a TTS token (in $word)");
      }
    }
  }
  return out;
}

/// Raises [ArgumentError] unless [text] is made only of TTS tokens and spaces.
void validateTtsTokens(String text, [String source = '']) {
  try {
    ttsTokensOf(text);
  } on ArgumentError catch (e) {
    final excerpt = source.length > 80 ? '${source.substring(0, 80)}…' : source;
    throw ArgumentError('$e -- phonemes $text (from input $excerpt)');
  }
  if (text.contains('  ') || text != text.trim()) {
    throw ArgumentError('irregular spacing in phonemes $text');
  }
}
