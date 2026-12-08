/// One word: CMUdict pronunciation -> phones of the inventory.
/// Port of `code/dizione/convert.py`.
///
/// CMUdict writes a broad phonemic transcription (39 phonemes, stress digits
/// on the vowels). The TTS model was trained on a narrower one: flaps, a
/// glottal stop before syllabic n, r-coloured vowels as single phones,
/// syllabic l, several reduced vowels. This module adds what CMUdict lacks,
/// by rule.
///
/// Many of the rules depend on how the vowel is written (the reduced vowel
/// of "cabin" is not that of "sofa"; "more" and "for" differ), so they work
/// on the pronunciation aligned to the spelling (`align.Aligner`). Without
/// an alignment the spelling-dependent rules fall back to their default.
///
/// The result is the citation form of the word. What depends on neighbouring
/// words (linking r, a flap at the end of "it" before a vowel, weak forms) is
/// in `sentence.dart`.
library;

import 'align.dart' show base;
import 'symbols.dart';

const Set<String> arpaVowels = {
  'AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'EH', 'ER', 'EY', 'IH', 'IY', 'OW',
  'OY', 'UH', 'UW',
};
const Map<String, String> arpaConsonants = {
  'B': 'b', 'CH': 'tʃ', 'D': 'd', 'DH': 'ð', 'F': 'f', 'G': 'ɡ', 'HH': 'h',
  'JH': 'dʒ', 'K': 'k', 'L': 'l', 'M': 'm', 'N': 'n', 'NG': 'ŋ', 'P': 'p',
  'R': 'ɹ', 'S': 's', 'SH': 'ʃ', 'T': 't', 'TH': 'θ', 'V': 'v', 'W': 'w',
  'Y': 'j', 'Z': 'z', 'ZH': 'ʒ',
};
const Map<String, String> fullVowels = {
  'AA': 'ɑː', 'AE': 'æ', 'AH': 'ʌ', 'AO': 'ɔː', 'AW': 'aʊ', 'AY': 'aɪ',
  'EH': 'ɛ', 'ER': 'ɜː', 'EY': 'eɪ', 'IH': 'ɪ', 'IY': 'iː', 'OW': 'oʊ',
  'OY': 'ɔɪ', 'UH': 'ʊ', 'UW': 'uː',
};
final Set<String> arpabet = {
  ...arpaConsonants.keys,
  for (final v in arpaVowels) for (final d in ['0', '1', '2']) '$v$d',
};
const Set<String> _sibilants = {'S', 'Z', 'SH', 'ZH', 'CH', 'JH'};
const Map<int, String> _stressMarks = {1: 'ˈ', 2: 'ˌ'};
const Set<String> _vowelLetters = {'a', 'e', 'i', 'o', 'u', 'y'};
// Words of the FORCE set written "or" before a consonant (Wells's lexical sets):
// they keep the closer vowel that "more" and "four" have.
const List<String> _forceSpellings = [
  'forc', 'ford', 'sword', 'worn', 'torn', 'sworn', 'borne', 'shorn',
  'pork', 'divorc',
];
const List<String> _prefixes = [
  'dis', 'mis', 'un', 'in', 're', 'non', 'over', 'pre',
];
const List<String> _weakPrefixes = ['be', 'de', 're', 'pre'];
const List<String> _ireEndings = [
  'ing', 'ings', 'ingly', 'able', 'y', 'er', 'ers', 'est',
];

bool isArpabet(List<String> symbols) =>
    symbols.isNotEmpty && symbols.every((s) => arpabet.contains(s));

String vowelLetters(String run) =>
    run.split('').where((c) => _vowelLetters.contains(c)).join();

/// `[(phone, stress), ...]` -> `"h ə l ˈoʊ"`.
String toText(List<(String, int)> phones) => [
      for (final (phone, stress) in phones)
        '${_stressMarks[stress] ?? ''}$phone'
    ].join(' ');

/// `"h ə l ˈoʊ"` -> `((phone, stress), ...)`; raises on a symbol outside the inventory.
List<(String, int)> fromText(String text) {
  final phones = <(String, int)>[];
  for (final unit in text.split(' ')) {
    if (unit.isEmpty) continue;
    final stress = unit[0] == 'ˈ'
        ? 1
        : unit[0] == 'ˌ'
            ? 2
            : 0;
    final phone = stress != 0 ? unit.substring(1) : unit;
    if (!dPhoneSet.contains(phone)) {
      throw ArgumentError("'$phone' is not a phone of the inventory");
    }
    if (stress != 0 && !dVowelSet.contains(phone)) {
      throw ArgumentError('stress mark on the consonant $phone');
    }
    phones.add((phone, stress));
  }
  return phones;
}

/// The aligned pronunciation of one word and the questions the rules ask of it.
class _Word {
  _Word(String word, List<String> arpabet, List<String>? runs)
      : word = word,
        bases = [for (final s in arpabet) base(s)],
        stress = [
          for (final s in arpabet)
            '012'.contains(s[s.length - 1]) ? int.parse(s[s.length - 1]) : null
        ],
        aligned = runs != null,
        runs = runs != null ? List.of(runs) : List.filled(arpabet.length, '') {
    for (var i = 0; i < arpabet.length; i++) {
      final name = bases[i];
      if (!arpaConsonants.containsKey(name) && !arpaVowels.contains(name)) {
        throw ArgumentError("'${arpabet[i]}' is not an ARPABET symbol");
      }
    }
    var position = 0;
    for (final run in this.runs) {
      starts.add(position);
      position += run.length;
    }
    count = bases.length;
  }

  final String word;
  final List<String> bases;
  final List<int?> stress;
  final bool aligned;
  final List<String> runs;
  final List<int> starts = [];
  late final int count;

  String? baseAt(int i) => 0 <= i && i < count ? bases[i] : null;
  bool vowel(int i) => 0 <= i && i < count && arpaVowels.contains(bases[i]);
  bool unstressed(int i) => vowel(i) && stress[i] == 0;
  String letters(int i) => vowelLetters(runs[i]);

  /// Spelling that precedes the letters of segment [i].
  String before(int i) => aligned ? word.substring(0, starts[i]) : '';

  /// Spelling that follows the letters of segment [i].
  String after(int i) =>
      aligned ? word.substring(starts[i] + runs[i].length) : '';

  /// True when exactly [symbols] follow segment [i] to the end of the word.
  bool endsWith(int i, List<String> symbols) {
    final tail = bases.sublist(i + 1);
    if (tail.length != symbols.length) return false;
    for (var k = 0; k < tail.length; k++) {
      if (tail[k] != symbols[k]) return false;
    }
    return true;
  }

  bool firstVowel(int i) =>
      !bases.sublist(0, i).any((b) => arpaVowels.contains(b));

  int? nextVowelStress(int i) {
    for (var j = i + 1; j < count; j++) {
      if (arpaVowels.contains(bases[j])) return stress[j];
    }
    return null;
  }

  /// Segment [i] is the "e" of an unstressed be-, de-, re- or pre-.
  bool weakPrefix(int i) =>
      aligned &&
      firstVowel(i) &&
      letters(i) == 'e' &&
      _weakPrefixes.any((p) => word.startsWith(p)) &&
      ['b', 'd', 'r', 'pr'].contains(before(i));
}

String _northOrForce(_Word w, int i, bool beforeVowel) {
  /// AO + R: `"oː"` for the FORCE set (more, four, door, port, story),
  /// `"ɔː"` for NORTH (for, short, war). General American merges them; the
  /// model has both tokens, so the choice follows the spelling.
  if (!w.aligned) return 'ɔː';
  final spelled = w.letters(i);
  if (spelled == 'oa' || spelled == 'oo' || spelled == 'ou') return 'oː';
  if (spelled != 'o') return 'ɔː';
  final run = w.runs[i];
  final oPos = run.indexOf('o');
  final tail = run.substring(oPos + 1) + w.after(i); // the letters after the "o", normally starting with "r"
  final rest = tail.substring(1);
  if (!beforeVowel) {
    if (rest.startsWith('e')) return 'oː'; // more, store, before, ignored
    if (w.before(i).endsWith('p') && rest.startsWith('t')) {
      return 'oː'; // port, support, important
    }
    return _forceSpellings.any((s) => w.word.contains(s)) ? 'oː' : 'ɔː';
  }
  if (rest.startsWith('r')) return 'ɔː'; // horror, torrent
  if (rest == 'y' ||
      rest == 'ies' ||
      rest == 'ied' ||
      rest == 'a' ||
      rest == 'as' ||
      rest == 'ah' ||
      rest == 'er' ||
      rest == 'ers' ||
      rest.startsWith('ia') ||
      rest.startsWith('io') ||
      rest.startsWith('iu') ||
      rest.startsWith('ing') ||
      rest.startsWith('age')) {
    return 'oː'; // story, flora, memorial, boring, storage
  }
  return 'ɔː';
}

String _weakI(_Word w, int i) {
  /// A reduced vowel written "i": the barred i of "possible", "quality" and
  /// "terrify", the happy vowel of "beautiful", otherwise ɪ.
  final nxt = w.baseAt(i + 1);
  final nxt2 = w.baseAt(i + 2);
  if (nxt == 'F' && nxt2 == 'AH' && w.baseAt(i + 3) == 'L') return 'i';
  if ((nxt == 'T' && nxt2 == 'IY') ||
      (nxt == 'B' && (nxt2 == 'AH' || nxt2 == 'L')) ||
      (nxt == 'F' && nxt2 == 'AY')) {
    return 'ᵻ';
  }
  if (nxt == 'T' &&
      w.endsWith(i, ['T']) &&
      (w.baseAt(i - 1) == 'R' || w.baseAt(i - 1) == 'ER') &&
      w.word.endsWith('ite')) {
    return 'ᵻ'; // favorite
  }
  return 'ɪ';
}

String _weakE(_Word w, int i) {
  /// A reduced vowel written "e" outside a weak prefix.
  final nxt = w.baseAt(i + 1);
  final prev = w.baseAt(i - 1);
  if (nxt == 'T' && (w.endsWith(i, ['T']) || w.endsWith(i, ['T', 'S']))) {
    return prev == 'L'
        ? 'ə'
        : prev == 'R'
            ? 'ᵻ'
            : 'ɪ'; // bracelet; secret; pocket, basket
  }
  if (nxt == 'S' &&
      (w.endsWith(i, ['S', 'T']) ||
          w.endsWith(i, ['S', 'T', 'L', 'IY']))) {
    return 'ɪ'; // nearest, honest, honestly
  }
  if (nxt == 'JH') return 'ɪ'; // college, knowledge
  if (nxt == 'K' && w.baseAt(i + 2) == 'T') return 'ɛ'; // perfect, subject
  if (nxt == 'D' && w.endsWith(i, ['D'])) return 'ɪ'; // naked, wicked
  return 'ə';
}

bool _inflection(_Word w, int i) {
  /// The vowel of "-ed" after t/d and of "-es" after a sibilant.
  if (i + 1 >= w.count ||
      (w.aligned && !'${w.runs[i]}${w.runs[i + 1]}'.contains('e'))) {
    return false;
  }
  final nxt = w.baseAt(i + 1);
  final prev = w.baseAt(i - 1);
  if (nxt == 'D' &&
      (prev == 'T' || prev == 'D') &&
      (w.endsWith(i, ['D']) || w.endsWith(i, ['D', 'L', 'IY']))) {
    return true;
  }
  return nxt == 'Z' &&
      prev != null &&
      _sibilants.contains(prev) &&
      w.endsWith(i, ['Z']);
}

String? _firstSyllable(_Word w, int i) {
  /// An unstressed first vowel right before the stressed syllable: the weak
  /// prefixes of "before", "return", "expect", "enjoy". Null if no rule applies.
  if (!w.aligned || !w.firstVowel(i) || w.nextVowelStress(i) == 0) {
    return null;
  }
  final word = w.word;
  if (i == 0 && word.startsWith('e')) {
    if (word.startsWith('ex')) return 'ɛ';
    if ((word[1] == 'n' || word[1] == 'm' || word[1] == 's') &&
        word.length > 2 &&
        !_vowelLetters.contains(word[2]) &&
        word[2] != word[1]) {
      return 'ɛ'; // enjoy, embrace, escape
    }
    return 'ɪ'; // eleven, effect, enough
  }
  if (w.weakPrefix(i)) {
    if (word.startsWith('pre') ||
        (word.startsWith('be') &&
            word.length > 2 &&
            (word[2] == 'c' || word[2] == 'g'))) {
      return 'ɪ'; // prevent; because, began
    }
    return 'ᵻ'; // before, return, decide
  }
  if (w.letters(i) == 'i' &&
      word.startsWith('di') &&
      word.length > 3 &&
      !_vowelLetters.contains(word[2]) &&
      word[2] != 's' &&
      _vowelLetters.contains(word[3])) {
    return 'ᵻ'; // divide, direct
  }
  return null;
}

String _reduced(_Word w, int i) {
  /// Quality of an unstressed AH or IH.
  final name = w.bases[i];
  final spelled = w.letters(i);
  final nxt = w.baseAt(i + 1);
  final prev = w.baseAt(i - 1);
  if (name == 'IH' && nxt == 'NG') return 'ɪ';
  if (_inflection(w, i)) return 'ᵻ';
  if (name == 'AH') {
    if (prev == 'Y' && '${w.runs[i - 1]}${w.runs[i]}'.contains('u')) {
      return 'ʊ'; // popular, document
    }
    if (i == 0 && w.word.startsWith('a')) return 'ɐ'; // about, again
    if (i == 0 && nxt == 'N' && w.word.startsWith('un')) return 'ʌ'; // until, unhappy
    if (spelled == 'a' &&
        _prefixes.contains(w.before(i)) &&
        w.runs[i].startsWith('a')) {
      return 'ɐ'; // disappoint, inability
    }
  }
  final prefix = _firstSyllable(w, i);
  if (prefix != null) return prefix;
  if (spelled == 'e' &&
      (nxt == 'K' || nxt == 'G') &&
      w.runs[i + 1].startsWith('x') &&
      w.nextVowelStress(i) != null) {
    return 'ɛ'; // unexpected, inexperienced
  }
  if (spelled == 'i' || spelled == 'ai' || spelled == 'ui' || spelled == 'y') {
    return _weakI(w, i);
  }
  if (spelled == 'e') return _weakE(w, i);
  if (spelled == 'a') {
    if (nxt == 'JH' || (nxt == 'N' && w.baseAt(i + 2) == 'JH')) {
      return 'ɪ'; // village, orange
    }
    if (nxt == 'S' && w.endsWith(i, ['S']) && w.word.endsWith('ace')) {
      return 'ɪ'; // palace, surface
    }
    if (name == 'IH' && !(nxt == 'T' && w.endsWith(i, ['T']))) {
      return 'ɪ'; // character; but private
    }
    return 'ə';
  }
  if (name == 'AH' &&
      nxt == 'M' &&
      w.endsWith(i, ['M']) &&
      w.word.endsWith('ome')) {
    return 'ʌ'; // handsome, welcome
  }
  return name == 'IH' && spelled != 'o' && spelled != 'u' && spelled != 'ou'
      ? 'ɪ'
      : 'ə';
}

(String, int) _unstressedIy(_Word w, int i) {
  final nxt = w.baseAt(i + 1);
  if (nxt == null || w.endsWith(i, ['Z']) || w.endsWith(i, ['D'])) {
    return ('i', 0); // happy, stories, married
  }
  if (w.vowel(i + 1)) {
    return (
      (nxt == 'IH' && w.baseAt(i + 2) == 'NG') ? 'i' : 'ɪ',
      0
    ); // carrying; video, earlier
  }
  if (w.weakPrefix(i)) {
    return w.nextVowelStress(i) == 1 ? ('ᵻ', 0) : ('iː', 2); // remind; reconsider
  }
  return ('ɪ', 0); // anything, happiness
}

/// Citation form of [word] as `((phone, stress), ...)`.
///
/// [arpabet] is a CMUdict pronunciation (symbols with stress digits) and
/// [runs] the letters aligned to each symbol, or null.
List<(String, int)> convert(String word, List<String> arpabet,
    [List<String>? runs]) {
  final w = _Word(word, List.of(arpabet), runs);
  final out = <(String, int)>[]; // [phone, stress]
  void emit(String phone, [int stress = 0]) => out.add((phone, stress));
  var i = 0;
  while (i < w.count) {
    final name = w.bases[i];
    final stress = w.stress[i] ?? 0;
    final nxt = w.baseAt(i + 1);
    if (!arpaVowels.contains(name)) {
      if (name == 'Y' &&
          nxt == 'AH' &&
          w.unstressed(i + 1) &&
          (w.baseAt(i - 1) == 'N' || w.baseAt(i - 1) == 'L') &&
          w.baseAt(i + 2) != 'L' &&
          (!w.aligned || '${w.runs[i]}${w.runs[i + 1]}'.contains('i'))) {
        emit('iə'); // opinion, million, brilliant
        i += 2;
        continue;
      }
      emit(arpaConsonants[name]!);
      i += 1;
      continue;
    }
    final beforeVowel = w.vowel(i + 2); // only meaningful when the next segment is R
    if (name == 'ER') {
      emit(stress != 0 ? 'ɜː' : 'ɚ', stress);
      if (nxt == 'R') i += 1;
      if (w.vowel(i + 1)) emit('ɹ'); // around, history
    } else if (nxt == 'R' && name == 'AW') {
      emit('aʊ', stress); // hour, flour
      emit('ɚ');
      if (beforeVowel) emit('ɹ');
      i += 1;
    } else if (nxt == 'R' &&
        ['AA', 'AO', 'IH', 'IY', 'EH', 'UH', 'UW', 'AY'].contains(name)) {
      String quality;
      String single;
      if (name == 'AA') {
        quality = 'ɑː';
        single = 'ɑːɹ';
      } else if (name == 'AO') {
        quality = _northOrForce(w, i, beforeVowel);
        single = '$qualityɹ';
      } else if (name == 'IH' || name == 'IY') {
        quality = (stress != 0 && (w.letters(i) == 'e' || w.letters(i) == 'eo'))
            ? 'iə'
            : 'ɪ'; // zero, period; hearing, spirit
        single = 'ɪɹ';
      } else if (name == 'EH') {
        final doubled = (w.runs[i + 1] + w.after(i + 1)).startsWith('rr') ||
            (w.runs[i].endsWith('r') && w.runs[i + 1].startsWith('r'));
        quality = (w.letters(i) == 'a' && doubled) ? 'æ' : 'ɛ';
        single = 'ɛɹ'; // marry; very
      } else if (name == 'UH' || name == 'UW') {
        quality = single = 'ʊɹ'; // "during" keeps the r-coloured vowel and adds ɹ
      } else {
        quality = (!w.aligned || _ireEndings.contains(w.after(i + 1)))
            ? 'aɪɚ'
            : 'aɪ';
        single = 'aɪɚ'; // hiring; pirate
      }
      if (beforeVowel) {
        emit(quality, stress);
        emit('ɹ');
      } else {
        emit(single, stress);
      }
      i += 1;
    } else if (name == 'AY' &&
        nxt == 'ER' &&
        w.unstressed(i + 1) &&
        w.runs[i + 1] == 'er' &&
        w.runs[i] != 'i') {
      emit('aɪ', stress); // higher, buyer, flyer: a word plus "-er"
    } else if (name == 'AY' && nxt == 'ER' && w.unstressed(i + 1)) {
      emit('aɪɚ', stress); // fire, tired, iron
      i += 1;
      if (w.vowel(i + 1)) emit('ɹ');
    } else if (name == 'AY' && nxt == 'AH' && w.unstressed(i + 1)) {
      emit('aɪə', stress); // quiet, society
      i += 1;
    } else if (name == 'IY' &&
        nxt == 'AH' &&
        w.unstressed(i + 1) &&
        !w.weakPrefix(i)) {
      final after = w.baseAt(i + 2);
      if (stress != 1 &&
          (after == 'L' ||
              after == 'D' ||
              after == 'T' ||
              (after == 'N' && w.baseAt(i + 3) == 'S'))) {
        emit('ɪ'); // material, period, immediate, experience
      } else {
        emit('iə', stress); // idea, various, museum
        i += 1;
      }
    } else if (stress == 0 &&
        name == 'AH' &&
        nxt == 'N' &&
        w.baseAt(i - 1) == 'T' &&
        w.baseAt(i + 2) != 'T' &&
        out.length >= 2 &&
        out[out.length - 1].$1 == 't' &&
        dVowelSet.contains(out[out.length - 2].$1) &&
        out[out.length - 2].$2 != 0) {
      out[out.length - 1] = ('ʔ', out[out.length - 1].$2); // button, certain, frightened
      emit('n̩');
      i += 1;
    } else if (stress == 0 &&
        name == 'AH' &&
        nxt == 'W' &&
        w.baseAt(i + 2) == 'AH' &&
        w.unstressed(i + 2) &&
        '${w.runs[i]}${w.runs[i + 1]}'.contains('u')) {
      emit('uː'); // usual, individual: the "u" of "-ual"
      i += 1;
    } else if (stress == 0 &&
        name == 'AH' &&
        nxt == 'L' &&
        i > 0 &&
        !(w.vowel(i + 2) && w.stress[i + 2] != 0)) {
      if (w.letters(i) == 'i' && w.vowel(i + 2)) {
        emit('ɪ'); // family, easily
      } else if (w.baseAt(i - 1) == 'Y' &&
          '${w.runs[i - 1]}${w.runs[i]}'.contains('u')) {
        emit('ʊ'); // popular, regular
      } else {
        emit('əl'); // little, finally
        i += 1;
      }
    } else if (stress == 0 && (name == 'AH' || name == 'IH')) {
      emit(_reduced(w, i));
    } else if (name == 'IY' &&
        (stress == 0 || (stress == 2 && nxt == null))) {
      final (phone, s) = _unstressedIy(w, i);
      emit(phone, s);
    } else if (stress == 0 &&
        name == 'AE' &&
        i == 0 &&
        (w.word.startsWith('ad') || w.word.startsWith('acc')) &&
        (nxt == 'D' || nxt == 'K')) {
      emit('ɐ'); // advice, accept
    } else if (stress == 0 && name == 'ER') {
      emit('ɚ');
    } else if ((name == 'AA' || name == 'AO') &&
        w.letters(i) == 'a' &&
        (w.before(i).endsWith('w') || w.before(i).endsWith('qu')) &&
        nxt == 'N') {
      emit('ɔ', stress); // want, quantity
    } else if (name == 'AO' && w.letters(i) == 'o') {
      emit('ɔ', stress); // long, off, lost
    } else {
      emit(fullVowels[name]!, stress);
    }
    i += 1;
  }
  _flap(out);
  for (var k = 0; k + 1 < out.length; k++) {
    if (out[k].$1 == 'n' && (out[k + 1].$1 == 'k' || out[k + 1].$1 == 'ɡ')) {
      out[k] = ('ŋ', out[k].$2); // income, engaged
    }
  }
  _settleStress(out);
  return out;
}

void _flap(List<(String, int)> out) {
  /// t between a vowel (or r) and an unstressed vowel: water, city, party.
  for (var k = 1; k + 1 < out.length; k++) {
    if (out[k].$1 != 't') continue;
    final before = out[k - 1].$1;
    final (after, stress) = out[k + 1];
    if ((!(dVowelSet.contains(before) || before == 'ɹ')) ||
        before == 'n̩' ||
        before == 'əl' ||
        !dVowelSet.contains(after) ||
        after == 'n̩') {
      continue;
    }
    // A word-final "o" is weak whatever stress digit CMUdict gives it: potato, photo.
    final finalO = after == 'oʊ' &&
        (k + 2 == out.length ||
            (k + 3 == out.length && out[k + 2].$1 == 'z'));
    if (stress != 0 && !finalO) continue;
    if ((after == 'ə' || after == 'ɚ') &&
        k + 2 < out.length &&
        out[k + 2].$1 == 'n') {
      continue; // skeleton, important, pattern
    }
    out[k] = ('ɾ', out[k].$2);
  }
}

/// `_settleStress` for a finished pronunciation (compounds, prefixed words).
List<(String, int)> settleStress(List<(String, int)> phones) {
  final out = List<(String, int)>.of(phones);
  _settleStress(out);
  return out;
}

void _settleStress(List<(String, int)> out) {
  /// One primary stress per word, and no secondary stress on a syllable next
  /// to the primary one (weekend, notebook, important).
  final vowels = [
    for (var k = 0; k < out.length; k++)
      if (dVowelSet.contains(out[k].$1)) k
  ];
  final primaries = [for (final k in vowels) if (out[k].$2 == 1) k];
  for (final k in primaries.sublist(0, primaries.length - 1)) {
    out[k] = (out[k].$1, 2);
  }
  for (var position = 0; position < vowels.length; position++) {
    final k = vowels[position];
    if (out[k].$2 != 2) continue;
    final neighbours = [
      for (final p in [position - 1, position + 1])
        if (0 <= p && p < vowels.length) vowels[p]
    ];
    if (neighbours.any((n) => out[n].$2 == 1)) {
      out[k] = (out[k].$1, 0);
    }
  }
}
