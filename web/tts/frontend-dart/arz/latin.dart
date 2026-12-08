/// Latin script -> Egyptian-phoneme IPA, inside the TTS token set.
/// Port of `code/arz_frontend/latin.py`; tables load from `assets/arz/latin.json`.
library;

import '../assets.dart';
import 'numbers.dart' as numbers;

/// Holds the latin tables (LOANS, ARABIC_LOANS, LETTER_NAMES, DIGIT_NAMES).
class LatinTables {
  LatinTables._(this.loans, this.arabicLoans, this.letterNames, this.digitNames);

  final Map<String, String> loans;
  final Map<String, String> arabicLoans;
  final Map<String, String> letterNames;
  final Map<String, String> digitNames;

  static Future<LatinTables> load(AssetLoader assets) async {
    final data = await assets.readJson('arz/latin.json');
    Map<String, String> strMap(Map m) =>
        {for (final e in m.entries) e.key as String: e.value as String};
    return LatinTables._(
      strMap(data['loans'] as Map),
      strMap(data['arabic_loans'] as Map),
      strMap(data['letter_names'] as Map),
      strMap(data['digit_names'] as Map),
    );
  }
}

const String _vow = 'aeiouy';

const List<(String, String)> _graphemes = [
  ('tion', 'ʃin'), ('sion', 'ʒin'), ('ture', 'tʃar'), ('eigh', 'eː'),
  ('ough', 'of'), ('augh', 'oː'), ('igh', 'aj'), ('tch', 'tʃ'), ('dge', 'ʒ'),
  ('sch', 'sk'), ('sh', 'ʃ'), ('ch', 'tʃ'), ('th', 's'), ('ph', 'f'),
  ('gh', 'ɡ'), ('ck', 'k'), ('qu', 'kw'), ('wh', 'w'), ('wr', 'r'),
  ('oo', 'uː'), ('ee', 'iː'), ('ea', 'iː'), ('ie', 'iː'), ('ei', 'eː'),
  ('ai', 'eː'), ('ay', 'eː'), ('ey', 'eː'), ('oa', 'oː'), ('oe', 'oː'),
  ('oi', 'oj'), ('oy', 'oj'), ('au', 'oː'), ('aw', 'oː'), ('ou', 'aw'),
  ('ue', 'uː'), ('ui', 'uː'), ('ng', 'nɡ'), ('x', 'ks'),
];

const Map<String, String> _single = {
  'a': 'a', 'b': 'b', 'd': 'd', 'e': 'e', 'f': 'f', 'h': 'h', 'i': 'i',
  'j': 'ʒ', 'k': 'k', 'l': 'l', 'm': 'm', 'n': 'n', 'o': 'o', 'p': 'b',
  'q': 'k', 'r': 'r', 's': 's', 't': 't', 'u': 'u', 'v': 'f', 'w': 'w',
  'z': 'z',
};
const Set<String> _hardG = {
  'get', 'give', 'girl', 'gift', 'gear', 'geek', 'begin', 'target', 'tiger',
};

/// CVCe -> long vowel (code koːd, line laːjn, cute kjuːt, game ɡeːm).
(String, String, String)? _magicE(String w) {
  if (w.length >= 4 && w[w.length - 1] == 'e' && !_vow.contains(w[w.length - 2]) &&
      w[w.length - 2] != 'r' && 'aiou'.contains(w[w.length - 3]) &&
      !_vow.contains(w[w.length - 4])) {
    return (
      w.substring(0, w.length - 3),
      {'a': 'eː', 'i': 'aːj', 'o': 'oː', 'u': 'juː'}[w[w.length - 3]]!,
      w[w.length - 2],
    );
  }
  return null;
}

/// Best-effort English spelling -> Egyptian IPA (no stress).
String englishToIpa(String word) {
  var w = word.toLowerCase().replaceAll(RegExp(r'[^a-z]'), '');
  if (w.isEmpty) return '';
  w = w.replaceAllMapped(
    RegExp(r'([bcdfghjklmnpqrstvwxz])\1'),
    (m) => m[1]!,
  );
  var tail = '';
  final m = _magicE(w);
  if (m != null) {
    final (head, vowel, cons) = m;
    final consIpa = {
      'c': 's', 'g': 'ʒ', 's': 's', 'x': 'ks', 'v': 'f', 'p': 'b',
      'j': 'ʒ', 'q': 'k',
    }[cons] ?? _single[cons] ?? cons;
    w = head;
    tail = vowel + consIpa;
  } else if (w.length > 3 && w.endsWith('e') && !_vow.contains(w[w.length - 2])) {
    w = w.substring(0, w.length - 1);
  }
  if (w.endsWith('er') && w.length > 3) {
    w = w.substring(0, w.length - 2);
    tail = 'ar$tail';
  }
  if (w.endsWith('y') && w.length > 2 && !_vow.contains(w[w.length - 2])) {
    w = w.substring(0, w.length - 1);
    tail = 'i$tail';
  }
  if (w.endsWith('ow') && w.length > 2) {
    w = w.substring(0, w.length - 2);
    tail = 'oː$tail';
  }
  final out = StringBuffer();
  var i = 0;
  while (i < w.length) {
    var matched = false;
    for (final (src, dst) in _graphemes) {
      if (w.startsWith(src, i)) {
        out.write(dst);
        i += src.length;
        matched = true;
        break;
      }
    }
    if (matched) continue;
    final ch = w[i];
    final nxt = i + 1 < w.length ? w[i + 1] : '';
    if (ch == 'c') {
      out.write(nxt.isNotEmpty && 'eiy'.contains(nxt) ? 's' : 'k');
    } else if (ch == 'g') {
      out.write(nxt.isNotEmpty && 'eiy'.contains(nxt) && !_hardG.contains(w) ? 'ʒ' : 'ɡ');
    } else if (ch == 'y') {
      out.write(i == 0 || (nxt.isNotEmpty && _vow.contains(nxt)) ? 'j' : 'i');
    } else if (ch == 'u' && i == 0 && nxt.isNotEmpty && !_vow.contains(nxt)) {
      out.write('ʔa');
    } else if (ch == 'u' && i + 2 < w.length && !_vow.contains(w[i + 1]) && _vow.contains(w[i + 2])) {
      out.write(i == 0 ? 'juː' : 'u');
    } else if (ch == 'h' && nxt.isEmpty) {
      // silent final h (ah, oh)
    } else {
      out.write(_single[ch] ?? '');
    }
    i += 1;
  }
  var ipa = out.toString() + tail;
  ipa = ipa.replaceAllMapped(RegExp(r'([aeiouɑ])ː?\1ː?'), (mm) => '${mm[1]}ː');
  return ipa;
}

/// Letter by letter (VIP, PDF, CR7, 4G).
List<String> spellWord(String word, LatinTables tables) {
  final out = <String>[];
  for (final ch in word.split('')) {
    final lo = ch.toLowerCase();
    if (tables.letterNames.containsKey(lo)) {
      out.add(tables.letterNames[lo]!);
    } else if (tables.digitNames.containsKey(ch)) {
      out.add(tables.digitNames[ch]!);
    }
  }
  return out;
}

final RegExp _camel = RegExp(r'[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+');
final RegExp _stretched = RegExp(r'([a-z])\1{2,}');

String _unstretch(String word, LatinTables tables) {
  String once = word.replaceAllMapped(_stretched, (m) => m[1]!);
  String twice = word.replaceAllMapped(_stretched, (m) => '${m[1]}${m[1]}');
  if (!tables.loans.containsKey(once.toLowerCase()) &&
      tables.loans.containsKey(twice.toLowerCase())) {
    return twice;
  }
  return once;
}

/// One Latin token (letters, digits, ' & -) -> list of IPA words.
List<String> latinToIpa(String token, LatinTables tables) {
  var word = token.replaceAll("'", '').replaceAll('’', '');
  var key = word.toLowerCase();
  if (!tables.loans.containsKey(key) && _stretched.hasMatch(key) && key.split('').toSet().length > 1) {
    final isUpper = word.split('').any((c) => c.toLowerCase() != c) &&
        word == word.toUpperCase();
    final flat = _unstretch(isUpper ? key : word, tables);
    if (!isUpper || tables.loans.containsKey(flat.toLowerCase())) {
      word = flat;
      key = word.toLowerCase();
    }
  }
  if (tables.loans.containsKey(key)) return tables.loans[key]!.split(' ');
  if (!word.split('').any((c) => RegExp(r'[A-Za-z]').hasMatch(c))) {
    return spellWord(word, tables);
  }
  if (word.contains('-')) {
    final out = <String>[];
    for (final part in word.split('-')) {
      if (part.isEmpty) continue;
      if (RegExp(r'^\d+$').hasMatch(part) && part.length <= 4) {
        out.addAll(numbers.cardinal(int.parse(part)));
      } else {
        out.addAll(latinToIpa(part, tables));
      }
    }
    return out;
  }
  final letters = [for (final c in word.split('')) if (RegExp(r'[A-Za-z]').hasMatch(c)) c];
  final upper = letters.where((c) => c == c.toUpperCase() && c != c.toLowerCase()).length;
  final lower = letters.length - upper;
  final hasDigit = word.split('').any((c) => RegExp(r'\d').hasMatch(c));
  if (hasDigit) {
    final parts = RegExp(r'[A-Za-z]+|\d').allMatches(word).map((m) => m.group(0)!).toList();
    final out = <String>[];
    for (final p in parts) {
      if (RegExp(r'^\d$').hasMatch(p)) {
        out.add(tables.digitNames[p]!);
      } else if (tables.loans.containsKey(p.toLowerCase())) {
        out.addAll(tables.loans[p.toLowerCase()]!.split(' '));
      } else if (p.length <= 3 || p == p.toUpperCase()) {
        out.addAll(spellWord(p, tables));
      } else {
        out.add(englishToIpa(p));
      }
    }
    return out;
  }
  if (letters.length == 1) return spellWord(word, tables);
  if (lower == 0) {
    if (word.length >= 5 && RegExp(r'[AEIOU]').hasMatch(word) &&
        RegExp(r'[^AEIOU]{0,2}[AEIOU]').hasMatch(word.substring(1))) {
      return [englishToIpa(word)];
    }
    return spellWord(word, tables);
  }
  final firstLower = word.isNotEmpty && word[0] == word[0].toLowerCase();
  if ((upper >= 2 && lower >= 1 && !firstLower) || (firstLower && upper >= 1)) {
    final parts = _camel.allMatches(word).map((m) => m.group(0)!).toList();
    if (parts.length > 1) {
      final ipa = <String>[];
      for (final p in parts) {
        final k = p.toLowerCase();
        if (tables.loans.containsKey(k)) {
          ipa.add(tables.loans[k]!.replaceAll(' ', ''));
        } else if (p == p.toUpperCase() && p.length <= 3) {
          ipa.add(spellWord(p, tables).join());
        } else {
          ipa.add(englishToIpa(p));
        }
      }
      return [ipa.join()];
    }
  }
  final ipa = englishToIpa(word);
  if (!RegExp(r'[aeiouɑ]').hasMatch(ipa)) return spellWord(word, tables);
  return [ipa];
}
