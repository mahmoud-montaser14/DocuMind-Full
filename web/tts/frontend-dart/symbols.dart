/// The 84-symbol inventory of tiny-voca-neural-egyptian-code-switching.
/// Port of `tiny_voca/text.py`: SYMBOLS / SYMBOL_TO_ID / PHONE_SET.
///
/// Order is append-only: changing it invalidates checkpoints.
///   SPECIALS (5) + PUNCTUATION (7) + CONSONANTS + VOWELS = 84.
library;

const String padSymbol = '<pad>';
const String bosSymbol = '<bos>';
const String eosSymbol = '<eos>';
const String spSymbol = '<sp>';
const String unkSymbol = '<unk>';

const List<String> specialSymbols = [padSymbol, bosSymbol, eosSymbol, spSymbol, unkSymbol];
const List<String> punctuationSymbols = [',', '.', '?', '!', ';', ':', '…'];

/// Egyptian consonants, then the English-only consonants (shared IPA counted once).
const List<String> arConsonants = [
  'b', 't', 'd', 'k', 'ɡ', 'q', 'ʔ', 'f', 'v', 'p', 's', 'z', 'ʃ', 'ʒ', 'x', 'ɣ', 'ħ', 'ʕ', 'h',
  'm', 'n', 'l', 'r', 'w', 'j',
];
const List<String> arVowels = ['a', 'aː', 'i', 'iː', 'u', 'uː', 'e', 'eː', 'o', 'oː', 'ɑ', 'ɑː'];
const List<String> enConsonants = [
  'p', 'b', 't', 'd', 'k', 'ɡ', 'f', 'v', 'θ', 'ð', 's', 'z', 'ʃ', 'ʒ', 'h',
  'm', 'n', 'ŋ', 'l', 'ɹ', 'j', 'w', 'tʃ', 'dʒ', 'ɾ', 'ʔ',
];
const List<String> enVowels = [
  'ə', 'ɐ', 'ɚ', 'ᵻ', 'ɪ', 'i', 'iː', 'ɛ', 'æ', 'ʌ', 'ɑː', 'ɔ', 'ɔː', 'ʊ', 'uː', 'ɜː',
  'eɪ', 'aɪ', 'ɔɪ', 'oʊ', 'aʊ', 'iə', 'oː', 'ɑːɹ', 'ɔːɹ', 'oːɹ', 'ɪɹ', 'ɛɹ', 'ʊɹ',
  'aɪɚ', 'aɪə', 'əl', 'n̩',
];

List<String> _uniq(List<String> seq) {
  final seen = <String>{};
  return [for (final s in seq) if (seen.add(s)) s];
}

final List<String> consonants = _uniq([...arConsonants, ...enConsonants]);
final List<String> vowels =
    _uniq([...arVowels, ...enVowels].where((p) => !consonants.contains(p)).toList());
final List<String> phones = [...consonants, ...vowels];

/// The full inventory, index = token id.
final List<String> symbols = [...specialSymbols, ...punctuationSymbols, ...phones];

final Map<String, int> symbolToId = {
  for (var i = 0; i < symbols.length; i++) symbols[i]: i,
};

final Set<String> phoneSet = phones.toSet();
final Set<int> phoneIds = {
  for (final p in phones) symbolToId[p]!,
  symbolToId[unkSymbol]!,
};
final Set<String> vowelSet = vowels.toSet();

/// Egyptian stress marks from the arz voice: ˈ = 1, ˌ = 2.
const Map<String, int> stressMarks = {'ˈ': 1, 'ˌ': 2};

/// English onsets the article الـ assimilates to (not dʒ: Cairene ج is g).
const Set<String> sunEn = {'t', 'd', 's', 'z', 'n', 'l', 'ɹ', 'ʃ', 'θ', 'ð'};

/// A phonemized utterance: parallel symbol / id / stress sequences.
class Phonemized {
  const Phonemized({
    required this.symbols,
    required this.ids,
    required this.stress,
    required this.unknown,
    this.optional = const [],
    this.diacritized = const [],
  });

  final List<String> symbols;
  final List<int> ids;
  final List<int> stress;
  final List<String> unknown;

  /// 1 where the token is optional (article vowel / hamzat al-wasl):
  /// the aligner keeps it only when the recording has it; inference says it.
  final List<int> optional;

  /// The IPA of the Arabic runs and the English runs, for inspection.
  final List<String> diacritized;

  int get length => ids.length;

  @override
  String toString() => symbols.join(' ');
}

/// Thrown when a text has nothing pronounceable (other script, emoji only).
class NothingToPronounce implements Exception {
  NothingToPronounce(this.message);
  final String message;
  @override
  String toString() => 'NothingToPronounce: $message';
}
