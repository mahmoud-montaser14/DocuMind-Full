/// Words spelled alike and pronounced differently: which reading is meant.
/// Port of `code/dizione/homographs.py`.
///
/// "I read it yesterday" / "to read", "a live show" / "they live here". For
/// each homograph of the Wikipedia Homograph Data a small linear classifier
/// looks at the neighbouring words. The weights are trained by
/// `scripts/train_homographs.py`; this module computes the same features at
/// run time and adds up the weights. No tagger, no network.
///
/// Two kinds of model:
///   * noun-or-verb homographs (record, present, use, ...) share one set of
///     weights on the grammatical class of the neighbours ("to" before, an
///     article before, ...), so a verb reading is found even for a word whose
///     verb sense never occurs in the training sentences; each word adds its
///     own weights and prior;
///   * the others (bass, bow, lead, read, ...) have weights of their own.
library;

import 'dart:convert';

import '../assets.dart';
import 'tables.dart' show tableRows;

const List<(String, String)> _classes = [
  ('TO', 'to'),
  ('DET', 'the a an this that these those every each no some any another such what which whose'),
  ('POSS', 'my your his her its our their'),
  ('SUBJ', 'i you he she it we they who'),
  ('OBJ', 'me him us them'),
  ('MODAL', "will would shall should can could may might must 'll 'd won't can't cannot couldn't shouldn't wouldn't let's please"),
  ('DO', "do does did don't doesn't didn't"),
  ('BE', "am is are was were be been being isn't aren't wasn't weren't i'm you're we're they're he's she's it's that's there's"),
  ('HAVE', "have has had having haven't hasn't hadn't i've you've we've they've"),
  ('NEG', 'not never'),
  ('PREP', 'of in on at by for from with into onto over under about after before between through during without within '
      'against among around across behind beside near upon toward towards as than like'),
  ('CONJ', 'and or but nor so yet if because although though while when where unless until since whether'),
  ('ADV', 'very too quite rather more most less least also just only even still always often sometimes usually again '
      'now then here there soon already almost'),
];

final Map<String, String> _tag = {
  for (final (name, words) in _classes)
    for (final w in words.split(' ')) w: name,
};

const Set<String> _sentenceEnd = {'.', '?', '!'};
const int _window = 6;

/// Coarse grammatical class of a neighbouring token, from closed lists and endings.
String tagToken(String token) {
  if (token == '<s>' || token == '</s>') return token;
  if (!RegExp(r'[A-Za-z]').hasMatch(token[0])) {
    return RegExp(r'\d').hasMatch(token[0]) ? 'NUM' : 'PUNCT';
  }
  final lower = token.toLowerCase();
  if (_tag.containsKey(lower)) return _tag[lower]!;
  for (final (ending, name) in [
    ("'s", 'POS'),
    ('ly', 'LY'),
    ('ing', 'ING'),
    ('ed', 'ED'),
  ]) {
    if (lower.endsWith(ending) && lower.length > ending.length + 1) {
      return name;
    }
  }
  if (lower.endsWith('s') && !lower.endsWith('ss') && lower.length > 3) {
    return 'S';
  }
  return token[0] == token[0].toUpperCase() &&
          token[0] != token[0].toLowerCase()
      ? 'CAP'
      : 'W';
}

/// Names of the features that are on for `tokens[index]`. `tokens` is one
/// sentence: words as written, punctuation marks as their own tokens.
List<String> features(List<String> tokens, int index) {
  String at(int offset) {
    final position = index + offset;
    if (0 <= position && position < tokens.length) return tokens[position];
    return offset < 0 ? '<s>' : '</s>';
  }

  final p2 = at(-2), p1 = at(-1), n1 = at(1), n2 = at(2);
  final tp2 = tagToken(p2), tp1 = tagToken(p1);
  final tn1 = tagToken(n1), tn2 = tagToken(n2);
  final out = <String>[
    'tp1=$tp1',
    'tp2=$tp2',
    'tn1=$tn1',
    'tn2=$tn2',
    'tp2p1=$tp2+$tp1',
    'tp1n1=$tp1+$tn1',
    'tn1n2=$tn1+$tn2',
  ];
  if (index == 0) {
    out.add('first');
  } else if (tokens[index][0] == tokens[index][0].toUpperCase() &&
      tokens[index][0] != tokens[index][0].toLowerCase()) {
    out.add('cap');
  }
  out.addAll(['p1=${p1.toLowerCase()}', 'p2=${p2.toLowerCase()}',
      'n1=${n1.toLowerCase()}', 'n2=${n2.toLowerCase()}']);
  final target = tokens[index].toLowerCase();
  final nearby = {
    for (var t = index - _window < 0 ? 0 : index - _window;
        t <= index + _window && t < tokens.length;
        t++)
      if (RegExp(r'[A-Za-z]').hasMatch(tokens[t][0])) tokens[t].toLowerCase()
  }..remove(target);
  out.addAll([for (final w in nearby.toList()..sort()) 'w=$w']);
  return out;
}

/// The features of the noun-or-verb model that all its words share.
List<String> shared(List<String> names) => [
      for (final name in names)
        if (name.startsWith('t') || name == 'first' || name == 'cap') name
    ];

/// The sentence around `tokens[index]` and the index inside it.
(List<String>, int) sentenceOf(List<String> tokens, int index) {
  var start = index;
  while (start > 0 && !_sentenceEnd.contains(tokens[start - 1])) {
    start--;
  }
  var end = index;
  while (end < tokens.length && !_sentenceEnd.contains(tokens[end])) {
    end++;
  }
  // Python slicing clamps; Dart sublist throws past the end.
  return (tokens.sublist(start, end + 1 > tokens.length ? tokens.length : end + 1), index - start);
}

const Set<String> _skipForBefore = {'ADV', 'NEG', 'LY'};
const Set<String> _skipForAux = {
  'ADV', 'NEG', 'LY', 'SUBJ', 'OBJ', 'DET', 'POSS',
};

String _left(List<String> tokens, int index, Set<String> skip) {
  /// The nearest token to the left that is not of a skipped class, in lower
  /// case, with "'ll" and "'ve" read as "will" and "have".
  for (var position = index - 1;
      position > index - 6 && position >= 0;
      position--) {
    final token = tokens[position];
    if (skip.contains(tagToken(token))) continue;
    final lower = token.toLowerCase();
    return lower.endsWith("'ll")
        ? 'will'
        : lower.endsWith("'ve")
            ? 'have'
            : lower;
  }
  return '<s>';
}

/// word -> [(sense id, [(condition, words)])] from the hand-written table.
Map<String, List<(String, List<(String, Set<String>)>)>> readRules(
    String text) {
  final rules = <String, List<(String, List<(String, Set<String>)>)>>{};
  for (final (number, columns) in tableRows(text)) {
    if (columns.length != 3) {
      throw StateError(
          'homograph_rules.txt line $number: expected word, sense, conditions');
    }
    final conditions = <(String, Set<String>)>[];
    for (final part in columns[2].split(';')) {
      final name = part.trim().split(':')[0].trim();
      final words = part.contains(':')
          ? part.substring(part.indexOf(':') + 1).trim()
          : '';
      if (!{'aux', 'before', 'next', 'near', 'first', 'joined'}
              .contains(name) ||
          (name == 'first') == words.isNotEmpty) {
        throw StateError(
            'homograph_rules.txt line $number: bad condition ${part.trim()}');
      }
      conditions.add((name, words.split(' ').where((w) => w.isNotEmpty).toSet()));
    }
    rules.putIfAbsent(columns[0], () => []).add((columns[1], conditions));
  }
  return rules;
}

bool _holds(String condition, Set<String> words, List<String> tokens,
    int index, bool joined) {
  if (condition == 'first') return index == 0;
  if (condition == 'joined') {
    return joined && index > 0 && words.contains(tokens[index - 1].toLowerCase());
  }
  if (condition == 'aux') return words.contains(_left(tokens, index, _skipForAux));
  if (condition == 'before') {
    return words.contains(_left(tokens, index, _skipForBefore));
  }
  if (condition == 'next') {
    return words.contains(
        index + 1 < tokens.length ? tokens[index + 1].toLowerCase() : '</s>');
  }
  return tokens
      .sublist(index - _window < 0 ? 0 : index - _window,
          index + _window + 1 > tokens.length ? tokens.length : index + _window + 1)
      .any((t) => words.contains(t.toLowerCase()));
}

class HomographSense {
  HomographSense(this.id, this.role, this.phones);
  final String id;
  final String role;
  final String phones;
}

class Homographs {
  Homographs._(this.words, this.pooledBias, this.pooledWeights,
      this.pluralBases, this.rules);

  static Future<Homographs> load(AssetLoader assets) async {
    final data = jsonDecode(await assets.readText('dizione/homographs.json'))
        as Map<String, dynamic>;
    final words = <String, ({
      List<HomographSense> senses,
      Map<String, dynamic> model,
    })>{};
    for (final e in (data['words'] as Map<String, dynamic>).entries) {
      final entry = e.value as Map<String, dynamic>;
      words[e.key] = (
        senses: [
          for (final s in (entry['senses'] as List))
            HomographSense(
                s['id'] as String, s['role'] as String, s['phones'] as String)
        ],
        model: entry['model'] as Map<String, dynamic>,
      );
    }
    final pooled = data['pooled'] as Map<String, dynamic>;
    final rulesText = await assets.readText('dizione/data/homograph_rules.txt');
    final rules = readRules(rulesText);
    for (final MapEntry(key: word, value: wordRules) in rules.entries) {
      final known = words.containsKey(word)
          ? {for (final s in words[word]!.senses) s.id}
          : <String>{};
      for (final (sense, _) in wordRules) {
        if (!known.contains(sense)) {
          throw StateError(
              "homograph rule for '$word' names the unknown sense '$sense'");
        }
      }
    }
    return Homographs._(
      words,
      (pooled['bias'] as num).toDouble(),
      {
        for (final e in (pooled['weights'] as Map<String, dynamic>).entries)
          e.key: (e.value as num).toDouble()
      },
      {...((data['plural_bases'] as List?)?.cast<String>() ?? <String>[])},
      rules,
    );
  }

  /// word -> {"senses": [...], "model": ...}
  final Map<String, ({List<HomographSense> senses, Map<String, dynamic> model})> words;

  /// {"bias": b, "weights": {feature: w}} for the verb reading (pooled model).
  final double pooledBias;
  final Map<String, double> pooledWeights;
  final Set<String> pluralBases;
  final Map<String, List<(String, List<(String, Set<String>)>)>> rules;

  bool contains(String word) => words.containsKey(word);

  /// True for a homograph and for the regular -s form of a noun-or-verb one.
  bool covers(String word) =>
      words.containsKey(word) ||
      (word.endsWith('s') && pluralBases.contains(word.substring(0, word.length - 1)));

  /// `(phones as text, needs the -s ending)` for `tokens[index]`.
  /// `joined` says a hyphen joins the word to the one before it.
  (String, bool) pronounce(
      String word, List<String> tokens, int index, bool joined) {
    if (words.containsKey(word)) {
      return (choose(word, tokens, index, joined).phones, false);
    }
    final entry = words[word.substring(0, word.length - 1)]!;
    final adjective = entry.senses
        .where((s) => s.role == 'n')
        .firstOrNull;
    if (adjective != null && adjective.id == 'adj') {
      // "separates" can only be the verb
      return (
        entry.senses.firstWhere((s) => s.role == 'v').phones,
        true
      );
    }
    return (
      choose(word.substring(0, word.length - 1), tokens, index, joined).phones,
      true
    );
  }

  /// Score of every sense of [word] (higher is more likely).
  List<double> scores(String word, List<String> tokens, int index) {
    final entry = words[word]!;
    final (sentence, position) = sentenceOf(tokens, index);
    final names = features(sentence, position);
    final model = entry.model;
    if (model['kind'] == 'noun-verb') {
      var verb = pooledBias +
          shared(names).fold<double>(
              0.0, (sum, name) => sum + (pooledWeights[name] ?? 0.0));
      verb += (model['bias'] as num).toDouble() +
          names.fold<double>(0.0, (sum, name) {
            final weights = model['weights'] as Map<String, dynamic>;
            return sum + ((weights[name] as num?)?.toDouble() ?? 0.0);
          });
      return [
        for (final sense in entry.senses)
          sense.role == 'v' ? verb : -verb
      ];
    }
    final biases = (model['bias'] as List).map((b) => (b as num).toDouble());
    final weightsList =
        (model['weights'] as List).cast<Map<String, dynamic>>();
    return [
      for (var i = 0; i < biases.length; i++)
        biases.elementAt(i) +
            names.fold<double>(
                0.0,
                (sum, name) =>
                    sum + ((weightsList[i][name] as num?)?.toDouble() ?? 0.0))
    ];
  }

  /// The sense meant by `tokens[index]`: hand rules first, then the classifier.
  HomographSense choose(
      String word, List<String> tokens, int index, bool joined) {
    final entry = words[word]!;
    final (sentence, position) = sentenceOf(tokens, index);
    final wordRules = rules[word] ?? [];
    for (final (sense, conditions) in wordRules) {
      if (conditions.every(
          (c) => _holds(c.$1, c.$2, sentence, position, joined))) {
        return entry.senses.firstWhere((s) => s.id == sense);
      }
    }
    final scoreList = scores(word, tokens, index);
    var best = 0;
    for (var i = 1; i < scoreList.length; i++) {
      if (scoreList[i] > scoreList[best]) best = i;
    }
    return entry.senses[best];
  }
}
