/// Sentence rules: what a word's pronunciation owes to its neighbours.
/// Port of `code/dizione/sentence.py`.
///
/// Works on one clause (the words between two punctuation marks):
/// * sentence stress: function words lose their stress, or keep half of it,
///   unless they close the clause;
/// * "the" and "to" before a vowel;
/// * linking r: "for" + "all", "after" + "it";
/// * the flap at the end of "it" and "at" before a vowel.
library;

import 'symbols.dart';

const Map<String, String> _split = {
  'ɑːɹ': 'ɑː',
  'ɔːɹ': 'ɔː',
  'oːɹ': 'oː',
  'ɪɹ': 'ɪ',
  'ɛɹ': 'ɛ',
  'ʊɹ': 'ʊ',
};
const Set<String> _rhotic = {'ɚ', 'ɜː', 'aɪɚ'};
// A slight break precedes these, so nothing links or flaps into them.
const Set<String> _noLinkBefore = {'and', 'or', 'if'};
const Set<String> _flapBeforeVowel = {'it', 'at'};

/// One unit of a clause: a word (or phrase) with its pronunciation.
class SentenceUnit {
  SentenceUnit(
    this.word,
    this.phones, {
    this.kind = 'c',
    this.finalForm,
    this.attach = false,
    this.source = '',
  });

  /// Spelling in lower case; several words for a phrase.
  final String word;

  /// ((phone, stress), ...)
  List<(String, int)> phones;

  /// Stress class of function_words.txt; "c" = stress as given.
  final String kind;

  /// Form to use when the word is promoted.
  final List<(String, int)>? finalForm;

  /// No word boundary before this unit (hyphenated compound).
  final bool attach;

  /// Where the pronunciation came from (for reports).
  final String source;

  String get lastWord => word.split(' ').last;
  String get firstWord => word.split(' ').first;
}

List<(String, int)> unstress(List<(String, int)> phones) =>
    [for (final (p, _) in phones) (p, 0)];

/// Give the word a primary stress: on its marked vowel, else on the first vowel.
List<(String, int)> promote(List<(String, int)> phones) {
  final marks = [for (final (_, s) in phones) s];
  if (marks.contains(1)) return List.of(phones);
  int? target;
  if (marks.contains(2)) {
    target = marks.length - 1 - marks.reversed.toList().indexOf(2);
  } else {
    for (var i = 0; i < phones.length; i++) {
      if (dVowelSet.contains(phones[i].$1)) {
        target = i;
        break;
      }
    }
  }
  return [
    for (var i = 0; i < phones.length; i++)
      (phones[i].$1, i == target ? 1 : phones[i].$2)
  ];
}

/// Resolve the stress class of every unit of a clause, right to left.
void stressClause(List<SentenceUnit> units) {
  var primaryFollows = false;
  for (var index = units.length - 1; index >= 0; index--) {
    final unit = units[index];
    List<(String, int)> promoted() =>
        unit.finalForm ?? promote(unit.phones);
    List<(String, int)> phones;
    switch (unit.kind) {
      case 'u':
        phones = unstress(unit.phones);
      case 'uf':
        phones = index == units.length - 1
            ? promoted()
            : unstress(unit.phones);
      case 'ur':
        phones = primaryFollows ? unstress(unit.phones) : promoted();
      case 's':
        phones = primaryFollows ? unit.phones : promoted();
      case 'si':
        phones = !primaryFollows
            ? promoted()
            : index == 0
                ? unit.phones
                : unstress(unit.phones);
      case 'pf':
        phones = index == units.length - 1 ? promoted() : unit.phones;
      default: // "c", "p", "ss": as written
        phones = unit.phones;
    }
    unit.phones = List.of(phones);
    final marks = {for (final (_, s) in unit.phones) s};
    primaryFollows = primaryFollows || marks.contains(1);
  }
  if (units.isNotEmpty &&
      !units.any((u) => u.phones.any((e) => e.$2 != 0))) {
    for (final unit in units.reversed) {
      // a clause is never without any stress
      if (unit.phones.any((e) => dVowelSet.contains(e.$1))) {
        unit.phones = promote(unit.phones);
        break;
      }
    }
  }
}

/// Adjust the end of each word to the beginning of the next.
void joinClause(List<SentenceUnit> units) {
  for (var i = 0; i + 1 < units.length; i++) {
    final unit = units[i];
    final following = units[i + 1];
    if (unit.phones.isEmpty ||
        following.phones.isEmpty ||
        !dVowelSet.contains(following.phones[0].$1)) {
      continue;
    }
    final (last, stress) = unit.phones.last;
    if (unit.lastWord == 'the' && last == 'ə') {
      unit.phones = [...unit.phones.sublist(0, unit.phones.length - 1), ('ɪ', stress)];
    } else if (unit.lastWord == 'to' && last == 'ə') {
      unit.phones = [...unit.phones.sublist(0, unit.phones.length - 1), ('ʊ', stress)];
    } else if (_noLinkBefore.contains(following.firstWord)) {
      continue;
    } else if (_split.containsKey(last)) {
      unit.phones = [
        ...unit.phones.sublist(0, unit.phones.length - 1),
        (_split[last]!, stress),
        ('ɹ', 0),
      ];
    } else if (_rhotic.contains(last)) {
      unit.phones = [...unit.phones, ('ɹ', 0)];
    } else if (last == 't' &&
        _flapBeforeVowel.contains(unit.word) &&
        unit.phones.length > 1 &&
        dVowelSet.contains(unit.phones[unit.phones.length - 2].$1)) {
      unit.phones = [...unit.phones.sublist(0, unit.phones.length - 1), ('ɾ', 0)];
    }
  }
}

/// Units of a clause as spoken words: an attached unit continues the one before.
List<List<(String, int)>> groups(List<SentenceUnit> units) {
  final out = <List<(String, int)>>[];
  for (final unit in units) {
    if (unit.attach && out.isNotEmpty) {
      out[out.length - 1] = [...out.last, ...unit.phones];
    } else {
      out.add(List.of(unit.phones));
    }
  }
  return [for (final g in out) if (g.isNotEmpty) g];
}
