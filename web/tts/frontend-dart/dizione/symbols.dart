/// The phone inventory and the token sequence built from it.
/// Port of `code/dizione/symbols.py`.
///
/// 59 phones of American English, 12 punctuation marks and 5 special tokens.
/// Lexical stress is a parallel feature (0 none, 1 primary, 2 secondary),
/// not a symbol. The order is append-only: models trained on these ids
/// depend on it.
///
/// Note: this is the dizione-local inventory (76 symbols). The 84-symbol
/// ONNX inventory lives in `../symbols.dart`; `text_frontend.dart` maps
/// dizione output onto it (the phone strings are the same).
library;

const String dPad = '<pad>';
const String dBos = '<bos>';
const String dEos = '<eos>';
const String dSp = '<sp>';
const String dUnk = '<unk>';

const List<String> dSpecials = [dPad, dBos, dEos, dSp, dUnk];
const List<String> dPunctuation = [
  ',', '.', '?', '!', ';', ':', '"', "'", '(', ')', '—', '…',
];
const List<String> dConsonants = [
  'p', 'b', 't', 'd', 'k', 'ɡ', 'f', 'v', 'θ', 'ð', 's', 'z', 'ʃ', 'ʒ',
  'h', 'm', 'n', 'ŋ', 'l', 'ɹ', 'j', 'w', 'tʃ', 'dʒ', 'ɾ', 'ʔ',
];
const List<String> dVowels = [
  'ə', 'ɐ', 'ɚ', 'ᵻ', 'ɪ', 'i', 'iː', 'ɛ', 'æ', 'ʌ', 'ɑː', 'ɔ', 'ɔː',
  'ʊ', 'uː', 'ɜː', 'eɪ', 'aɪ', 'ɔɪ', 'oʊ', 'aʊ', 'iə', 'oː', 'ɑːɹ',
  'ɔːɹ', 'oːɹ', 'ɪɹ', 'ɛɹ', 'ʊɹ', 'aɪɚ', 'aɪə', 'əl', 'n̩',
];
const List<String> dPhones = [...dConsonants, ...dVowels];
const List<String> dSymbols = [...dSpecials, ...dPunctuation, ...dPhones];

final Map<String, int> dSymbolToId = {
  for (var i = 0; i < dSymbols.length; i++) dSymbols[i]: i,
};

final Set<String> dPhoneSet = dPhones.toSet();
final Set<String> dVowelSet = dVowels.toSet();
const Map<int, String> dStressMarks = {1: 'ˈ', 2: 'ˌ'};

/// A phonemized utterance: parallel symbol / id / stress sequences.
class DPhonemized {
  const DPhonemized({
    required this.symbols,
    required this.ids,
    required this.stress,
    required this.unknown,
  });

  final List<String> symbols;
  final List<int> ids;
  final List<int> stress;
  final List<String> unknown;

  int get length => ids.length;

  @override
  String toString() => [
        for (var i = 0; i < symbols.length; i++)
          '${dStressMarks[stress[i]] ?? ''}${symbols[i]}'
      ].join(' ');
}

/// Build the token sequence from `(isPunctuation, value)` pieces, where a
/// text piece's value is a list of words and a word is a list of
/// `(phone, stress)`. Words are separated by `<sp>`; repeated punctuation
/// is collapsed.
DPhonemized dTokenize(List<(bool, Object)> pieces) {
  final symbols = <String>[dBos];
  final stress = <int>[0];
  final unknown = <String>[];
  for (final (punctuation, value) in pieces) {
    if (punctuation) {
      final mark = value as String;
      if (symbols.last != mark) {
        symbols.add(mark);
        stress.add(0);
      }
      continue;
    }
    for (final word in value as List<List<(String, int)>>) {
      if (dPhoneSet.contains(symbols.last) || symbols.last == dUnk) {
        symbols.add(dSp);
        stress.add(0);
      }
      for (final (phone, level) in word) {
        if (dPhoneSet.contains(phone)) {
          symbols.add(phone);
          stress.add(level);
        } else {
          unknown.add(phone);
          symbols.add(dUnk);
          stress.add(0);
        }
      }
    }
  }
  symbols.add(dEos);
  stress.add(0);
  if (!symbols.any((s) => dPhoneSet.contains(s) || s == dUnk)) {
    throw StateError('the text has nothing to pronounce');
  }
  return DPhonemized(
    symbols: symbols,
    ids: [for (final s in symbols) dSymbolToId[s]!],
    stress: stress,
    unknown: unknown,
  );
}
