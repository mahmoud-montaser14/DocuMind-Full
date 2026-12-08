/// Hand-written tables that ship with the source (`data/*.txt`).
/// Port of `code/dizione/tables.py`.
///
/// Plain text, one entry per line, columns separated by tabs or by two or
/// more spaces, `#` starts a comment line. Pronunciations are either phones
/// of the TTS inventory with stress marks (`h ə l ˈoʊ`) or CMUdict notation
/// (`HH AH0 L OW1`); the reader tells them apart.
library;

import '../assets.dart';
import 'convert.dart';

final RegExp _columns = RegExp(r'\t+| {2,}');
const Set<String> stressClasses = {'u', 'uf', 'ur', 's', 'ss', 'si', 'pf', 'p'};

/// Rows of a table given as text: `(lineNumber, columns)`.
List<(int, List<String>)> tableRows(String text) {
  final out = <(int, List<String>)>[];
  final lines = text.split('\n');
  for (var number = 0; number < lines.length; number++) {
    final line = lines[number].trim();
    if (line.isNotEmpty && !line.startsWith('#')) {
      out.add((number + 1,
          [for (final c in line.split(_columns)) c.trim()]));
    }
  }
  return out;
}

/// word -> (class, form, final form or null).
Map<String, (String, List<(String, int)>, List<(String, int)>?)>
    functionWords(String text) {
  final table = <String, (String, List<(String, int)>, List<(String, int)>?)>{};
  for (final (number, columns) in tableRows(text)) {
    if ((columns.length != 3 && columns.length != 4) ||
        !stressClasses.contains(columns[1])) {
      throw StateError(
          'function_words.txt line $number: expected word, class, form[, final form]');
    }
    table[columns[0]] = (
      columns[1],
      fromText(columns[2]),
      columns.length == 4 ? fromText(columns[3]) : null,
    );
  }
  return table;
}

/// (word, word, ...) -> (class, forms, final form or null). `forms` has one
/// entry per spoken word of the group: a single one when the words are
/// joined, several when the form is written with `|` and the boundaries stay.
Map<String, (String, List<List<(String, int)>>, List<(String, int)>?)>
    phrases(String text) {
  // Keyed by the words joined with a space (words never contain one).
  final table = <String,
      (String, List<List<(String, int)>>, List<(String, int)>?)>{};
  for (final (number, columns) in tableRows(text)) {
    if ((columns.length != 3 && columns.length != 4) ||
        !stressClasses.contains(columns[1])) {
      throw StateError(
          'phrases.txt line $number: expected words, class, form[, final form]');
    }
    final forms = [
      for (final part in columns[2].split('|')) fromText(part)
    ];
    if (forms.length > 1 &&
        (columns[1] != 'p' || forms.length != columns[0].split(' ').length)) {
      throw StateError(
          'phrases.txt line $number: a form with boundaries needs class p and one part per word');
    }
    table[columns[0]] = (
      columns[1],
      forms,
      columns.length == 4 ? fromText(columns[3]) : null,
    );
  }
  return table;
}

List<(Object, List<String>)> _entries(Object source) {
  if (source is Map<String, String>) {
    return [
      for (final e in source.entries) (e.key, [e.key, e.value])
    ];
  }
  return tableRows(source as String);
}

(String, Object) _pronunciation(String text) {
  final symbols = text.split(' ');
  return isArpabet(symbols)
      ? ('arpabet', symbols)
      : ('phones', fromText(text));
}

/// word -> ("arpabet", [symbols]) or ("phones", ((phone, stress), ...)).
///
/// Used for the built-in exception list and for user override files. Rows
/// whose first column has several words are names: see [names].
Map<String, (String, Object)> pronunciations(Object source) {
  final table = <String, (String, Object)>{};
  for (final (_, columns) in _entries(source)) {
    if (columns.length != 2) {
      throw StateError(
          'expected a word and its pronunciation, separated by a tab or two spaces');
    }
    if (columns[0].split(' ').length == 1) {
      table[columns[0].toLowerCase()] = _pronunciation(columns[1]);
    }
  }
  return table;
}

/// (word, word, ...) -> one pronunciation per word, for a name of several
/// words whose rhythm matters. The pronunciations are separated by `|`; the
/// stress written is the stress spoken.
Map<String, List<(String, Object)>> names(Object source) {
  // Keyed by the words joined with a space (words never contain one).
  final table = <String, List<(String, Object)>>{};
  for (final (_, columns) in _entries(source)) {
    final words = columns[0].toLowerCase().split(' ');
    if (columns.length != 2 || words.length < 2) continue;
    final parts = [for (final part in columns[1].split('|')) part.trim()];
    if (parts.length != words.length) {
      throw StateError(
          "${columns[0]} has ${words.length} words and ${parts.length} pronunciations; "
          'write one per word, separated by |');
    }
    table[words.join(' ')] = [for (final part in parts) _pronunciation(part)];
  }
  return table;
}

/// Two-column table as a dictionary (second column may be empty).
Map<String, String> mapping(String text) => {
      for (final (_, columns) in tableRows(text))
        columns[0]: columns.length > 1 ? columns[1] : '',
    };

/// All dizione data tables, loaded from `assets/frontend/dizione/data/`.
class DizioneTables {
  DizioneTables._({
    required this.functionWordsTable,
    required this.phrasesTable,
    required this.exceptions,
    required this.namesTable,
    required this.letters,
    required this.abbreviations,
    required this.units,
    required this.exactUnits,
    required this.chat,
    required this.replies,
    required this.endings,
    required this.homographRules,
  });

  static Future<DizioneTables> load(AssetLoader assets) async {
    Future<String> txt(String name) =>
        assets.readText('dizione/data/$name');
    final abbreviations = <String, (String, String)>{};
    for (final (_, columns) in tableRows(await txt('abbreviations.txt'))) {
      abbreviations[columns[0]] = (columns[1], columns[2]);
    }
    final units = <String, (String, String)>{};
    final exactUnits = <String, (String, String)>{};
    for (final (_, columns) in tableRows(await txt('units.txt'))) {
      if (columns.length > 3 && columns[3] == 'exact') {
        exactUnits[columns[0]] = (columns[1], columns[2]);
      } else {
        units[columns[0].toLowerCase()] = (columns[1], columns[2]);
      }
    }
    final chat = <String, String>{};
    final replies = <String>{};
    for (final (number, columns) in tableRows(await txt('chat.txt'))) {
      if (columns.length > 2 &&
          !(columns.length == 3 && columns[2] == 'alone')) {
        throw StateError(
            'chat.txt line $number: after the words to say there can only be "alone"');
      }
      chat[columns[0]] = columns.length > 1 ? columns[1] : '-';
      if (columns.length > 2) replies.add(columns[0]);
    }
    return DizioneTables._(
      functionWordsTable: functionWords(await txt('function_words.txt')),
      phrasesTable: phrases(await txt('phrases.txt')),
      exceptions: pronunciations(await txt('exceptions.txt')),
      namesTable: names(await txt('exceptions.txt')),
      letters: mapping(await txt('letters.txt')),
      abbreviations: abbreviations,
      units: units,
      exactUnits: exactUnits,
      chat: chat,
      replies: replies,
      endings: mapping(await txt('endings.txt')),
      homographRules: await txt('homograph_rules.txt'),
    );
  }

  final Map<String, (String, List<(String, int)>, List<(String, int)>?)>
      functionWordsTable;
  final Map<String,
          (String, List<List<(String, int)>>, List<(String, int)>?)>
      phrasesTable;
  final Map<String, (String, Object)> exceptions;
  final Map<String, List<(String, Object)>> namesTable;
  final Map<String, String> letters;
  final Map<String, (String, String)> abbreviations;
  final Map<String, (String, String)> units;
  final Map<String, (String, String)> exactUnits;
  final Map<String, String> chat;
  final Set<String> replies;
  final Map<String, String> endings;

  /// Raw text of `homograph_rules.txt` (parsed by `dizione/homographs.dart`).
  final String homographRules;
}
