/// The phonemizer: text -> spoken words of phones, clause by clause.
///
/// Port of `dizione/engine.py`. Order of authority for one word:
///   1. pronunciation written inline in the text
///   2. the user's override list
///   3. the built-in exception list (`data/exceptions.txt`); a name of several
///      words listed there or by the user is spoken with the stress written
///   4. function words and function-word groups (sentence level)
///   5. the dictionary built from CMUdict
///   6. regular endings, prefixes and compounds of dictionary words
///   7. names in "-leigh" and words in "-virus", put together from their parts
///   8. the unknown-word model
library;

import 'dart:convert';

import '../assets.dart';
import 'align.dart';
import 'convert.dart';
import 'g2p.dart';
import 'homographs.dart';
import 'morphology.dart';
import 'normalize.dart';
import 'sentence.dart';
import 'tables.dart';

final RegExp _leigh = RegExp(r'(?<=[a-z]{2})leigh(?=s?$)');
const List<String> _virus = ['viruses', 'virus'];
const Map<String, String> _hyphenPrefixes = {
  're': 'ɹ ˌiː',
  'inter': 'ˌɪ n t ɚ',
};

class Phonemizer {
  Phonemizer._({
    required this.tables,
    required this.lexicon,
    required this.aligner,
    required this.model,
    required this.homographs,
    required this.joinPhrases,
  })  : functions = tables.functionWordsTable,
        phrases = joinPhrases ? tables.phrasesTable : {},
        exceptions = tables.exceptions,
        nameEntries = Map.of(tables.namesTable) {
    nameStarts = {for (final k in nameEntries.keys) k.split(' ').first};
    nameLength = nameEntries.keys.fold(
        1, (m, k) => k.split(' ').length > m ? k.split(' ').length : m);
    phraseLength = phrases.keys.fold(
        1, (m, k) => k.split(' ').length > m ? k.split(' ').length : m);
  }

  static Future<Phonemizer> load(AssetLoader assets,
      {Map<String, String>? overrides, bool joinPhrases = true}) async {
    final tables = await DizioneTables.load(assets);
    final lexicon = <String, String>{};
    for (final line
        in (await assets.readText('dizione/lexicon.tsv')).split('\n')) {
      if (line.isEmpty) continue;
      final tab = line.indexOf('\t');
      if (tab < 0) continue;
      lexicon[line.substring(0, tab)] = line.substring(tab + 1);
    }
    final alignData = jsonDecode(await assets.readText('dizione/align.json'))
        as Map<String, dynamic>;
    final aligner = Aligner({
      for (final e in alignData.entries)
        e.key: (e.value as Map).map(
            (k, v) => MapEntry(k as String, (v as num).toDouble())),
    });
    G2pModel? model;
    try {
      model = await G2pModel.load(assets);
    } catch (_) {
      model = null; // no model: unknown words are spelled out
    }
    Homographs? homographs;
    try {
      homographs = await Homographs.load(assets);
    } catch (_) {
      homographs = null;
    }
    final phonemizer = Phonemizer._(
      tables: tables,
      lexicon: lexicon,
      aligner: aligner,
      model: model,
      homographs: homographs,
      joinPhrases: joinPhrases,
    );
    // The normalizer needs this phonemizer's word test.
    phonemizer.normalizer = DizioneNormalizer(tables, phonemizer.isWord);
    if (overrides != null) phonemizer.addOverrides(overrides);
    return phonemizer;
  }

  final DizioneTables tables;

  /// word -> phones as text, from `lexicon.tsv` (CMUdict).
  final Map<String, String> lexicon;
  final Aligner aligner;
  final G2pModel? model;
  final Homographs? homographs;
  final bool joinPhrases;

  final Map<String, (String, List<(String, int)>, List<(String, int)>?)>
      functions;
  final Map<String,
      (String, List<List<(String, int)>>, List<(String, int)>?)> phrases;
  final Map<String, (String, Object)> exceptions;
  final Map<String, List<(String, Object)>> nameEntries;
  late final Set<String> nameStarts;
  late final int nameLength;
  late final int phraseLength;
  final Set<String> userNames = {};
  final Map<String, (String, Object)> overrides = {};
  late final DizioneNormalizer normalizer;
  final Map<String, (List<(String, int)>, String)> _cache = {};

  static Map<String, List<(String, int)>>? _letterNames;

  // ---- single words -------------------------------------------------

  /// Pronunciations that win over everything else. [source] is a dictionary
  /// `{word: pronunciation}` or the text of a table; a pronunciation is
  /// CMUdict notation or phones with stress marks. A name of several words
  /// takes one pronunciation per word, separated by `|`.
  void addOverrides(Object source) {
    overrides.addAll(pronunciations(source));
    final taught = names(source);
    nameEntries.addAll(taught);
    userNames.addAll(taught.keys);
    nameStarts = {for (final k in nameEntries.keys) k.split(' ').first};
    nameLength = nameEntries.keys.fold(
        1, (m, k) => k.split(' ').length > m ? k.split(' ').length : m);
    _cache.clear();
  }

  List<(String, int)> _entry(String word, (String, Object) entry) {
    final (kind, value) = entry;
    if (kind == 'phones') {
      return List.of(value as List<(String, int)>);
    }
    final symbols = value as List<String>;
    return convert(word, symbols, aligner.align(word, symbols));
  }

  /// Pronunciation from the override list, the exceptions or the dictionary.
  List<(String, int)>? known(String word) {
    if (overrides.containsKey(word)) {
      return _entry(word, overrides[word]!);
    }
    if (exceptions.containsKey(word)) {
      return _entry(word, exceptions[word]!);
    }
    final text = lexicon[word];
    return text != null ? fromText(text) : null;
  }

  /// Pronunciation of a dictionary word that may be half of a compound.
  /// CMUdict is full of surnames; a word that is also listed with a regular
  /// ending ("webs", "screens") is an ordinary one.
  List<(String, int)>? ordinary(String word) {
    if (word.length < 3 ||
        !['s', 'es', 'ed', 'ing']
            .any((ending) => lexicon.containsKey(word + ending))) {
      return null;
    }
    return known(word);
  }

  /// The unknown-word model, then the conversion rules, on one spelling.
  List<(String, int)> guess(String word) {
    final m = model;
    if (m == null) return spell(word);
    final spelling = m.spellable(word);
    final symbols = m.predict(spelling);
    // The model emits each phoneme on its own, and between two possible vowels
    // before an r it sometimes emits neither ("okafor" -> ... F R). An r with
    // no vowel beside it is a syllable: write it as one.
    for (var k = 0; k < symbols.length; k++) {
      if (symbols[k] == 'R' &&
          ![k - 1, k + 1].any((j) =>
              0 <= j &&
              j < symbols.length &&
              '012'.contains(symbols[j][symbols[j].length - 1]))) {
        symbols[k] = 'ER0';
      }
    }
    if (!symbols
        .any((symbol) => '012'.contains(symbol[symbol.length - 1]))) {
      return spell(word);
    }
    // Every word spoken alone has a main stress, even when the model marked none.
    return promote(convert(spelling, symbols, aligner.align(spelling, symbols)));
  }

  /// Letter names, joined: the last letter carries the main stress.
  List<(String, int)> spell(String letters) {
    _letterNames ??= {
      for (final e in tables.letters.entries) e.key: fromText(e.value),
    };
    final namesByLetter = _letterNames!;
    final possessive = letters.toLowerCase().endsWith("'s");
    final body = possessive
        ? letters.substring(0, letters.length - 2)
        : letters;
    final names = [
      for (final c in body.toLowerCase().split(''))
        if (namesByLetter.containsKey(c)) namesByLetter[c]!
    ];
    final out = <(String, int)>[];
    for (var index = 0; index < names.length; index++) {
      for (final (phone, stress) in names[index]) {
        out.add((phone,
            stress != 0 && index < names.length - 1 ? 2 : stress));
      }
    }
    return possessive && out.isNotEmpty ? plural(out) : out;
  }

  /// True for a spelling the tables or the dictionary know.
  bool isWord(String word) =>
      lexicon.containsKey(word) ||
      functions.containsKey(word) ||
      exceptions.containsKey(word) ||
      overrides.containsKey(word);

  /// `(phones, source)` for two kinds of new word the model reads badly,
  /// or null. A name in "-leigh" is said like the same name in "-ley"
  /// (Kayleigh, Ryleigh). A word in "-virus" is its first part, from the
  /// dictionary or the model, and then "virus" (coronavirus).
  (List<(String, int)>, String)? fromParts(String word) {
    if (word.endsWith("'s") && word.length > 3) {
      final found = fromParts(word.substring(0, word.length - 2));
      if (found == null) return null;
      return (plural(found.$1), found.$2);
    }
    if (_leigh.hasMatch(word)) {
      return this.word(word.replaceAll(_leigh, 'ley'));
    }
    for (final tail in _virus) {
      final second = word.endsWith(tail) && word.length - tail.length > 2
          ? known(tail)
          : null;
      if (second != null) {
        final (first, source) = this.word(word.substring(0, word.length - tail.length));
        final phones = promote(settleStress(compound(first, second)));
        return (phones, source == 'model' ? 'model' : 'ending');
      }
    }
    return null;
  }

  /// `(phones, source)` for one spelling in lower case.
  (List<(String, int)>, String) word(String word) {
    final cached = _cache[word];
    if (cached != null) return cached;
    List<(String, int)>? phones = known(word);
    var source = 'dictionary';
    if (phones == null) {
      phones = derive(word, known, ordinary);
      source = 'ending';
      if (phones != null) phones = settleStress(phones);
    }
    if (phones == null) {
      final found = fromParts(word);
      if (found != null) {
        phones = found.$1;
        source = found.$2;
      }
    }
    if (phones == null && word.endsWith("'s") && word.length > 3) {
      phones = plural(guess(word.substring(0, word.length - 2)));
      source = 'model';
    }
    if (phones == null) {
      phones = guess(word);
      source = 'model';
    }
    final result = (phones, source);
    _cache[word] = result;
    return result;
  }

  // ---- sentences ----------------------------------------------------

  List<SentenceUnit> _units(List<DWord> words,
      {List<int>? places, List<String>? written}) {
    final units = <SentenceUnit>[];
    var index = 0;
    while (index < words.length) {
      final token = words[index];
      if (token.phones != null) {
        units.add(SentenceUnit(token.text, List.of(token.phones!),
            kind: 'p', attach: token.attach, source: 'inline'));
      } else if (token.spell) {
        units.add(SentenceUnit(token.text, spell(token.text),
            kind: 'p', attach: token.attach, source: 'letters'));
      } else {
        var size = nameStarts.contains(token.text) ? _name(words, index) : 0;
        if (size != 0) {
          // a taught name: every word as written in the table
          final parts = words
              .sublist(index, index + size)
              .map((w) => w.text)
              .toList();
          final entries = nameEntries[parts.join(' ')]!;
          for (var position = 0; position < parts.length; position++) {
            units.add(SentenceUnit(
                parts[position], _entry(parts[position], entries[position]),
                kind: 'p',
                attach: token.attach && position == 0,
                source: 'name'));
          }
          index += size;
          continue;
        }
        size = _phrase(words, index);
        if (size != 0) {
          final key = words
              .sublist(index, index + size)
              .map((w) => w.text)
              .join(' ');
          final (kind, forms, finalForm) = phrases[key]!;
          if (forms.length == 1) {
            units.add(SentenceUnit(key, forms[0],
                kind: kind,
                finalForm: finalForm,
                attach: token.attach,
                source: 'phrase'));
          } else {
            // the boundaries stay, only the stress is fixed
            final parts = key.split(' ');
            for (var position = 0; position < parts.length; position++) {
              units.add(SentenceUnit(parts[position], forms[position],
                  kind: kind,
                  attach: token.attach && position == 0,
                  source: 'phrase'));
            }
          }
          index += size;
          continue;
        }
        if (overrides.containsKey(token.text)) {
          units.add(SentenceUnit(token.text, known(token.text)!,
              kind: 'c', attach: token.attach, source: 'override'));
        } else if (_hyphenPrefixes.containsKey(token.text) &&
            index + 1 < words.length &&
            words[index + 1].attach &&
            words[index + 1].phones == null &&
            !words[index + 1].spell) {
          // "re-run", "inter-city": the prefix, not the note "re" or the verb "inter"
          units.add(SentenceUnit(token.text,
              fromText(_hyphenPrefixes[token.text]!),
              kind: 'c', attach: token.attach, source: 'prefix'));
        } else if (homographs != null &&
            written != null &&
            homographs!.covers(token.text) &&
            !exceptions.containsKey(token.text)) {
          final (phonesText, ending) = homographs!.pronounce(
              token.text, written, places![index], token.attach);
          final phones =
              ending ? plural(fromText(phonesText)) : fromText(phonesText);
          units.add(SentenceUnit(token.text, phones,
              kind: 'c', attach: token.attach, source: 'homograph'));
        } else if (functions.containsKey(token.text)) {
          final (kind, form, finalForm) = functions[token.text]!;
          units.add(SentenceUnit(token.text, form,
              kind: kind,
              finalForm: finalForm,
              attach: token.attach,
              source: 'function'));
        } else {
          final (phones, source) = word(token.text);
          units.add(SentenceUnit(token.text, phones,
              kind: 'c', attach: token.attach, source: source));
        }
      }
      index += 1;
    }
    return units;
  }

  int _name(List<DWord> words, int index) {
    for (var size = nameLength < words.length - index
            ? nameLength
            : words.length - index;
        size > 1;
        size--) {
      final span = words.sublist(index, index + size);
      final key = span.map((w) => w.text).join(' ');
      if (nameEntries.containsKey(key) &&
          span.every((w) => w.phones == null && !w.spell) &&
          !span.sublist(1).any((w) => w.attach) &&
          (userNames.contains(key) ||
              !span.any((w) => overrides.containsKey(w.text)))) {
        return size; // the user's own word list wins over a built-in name
      }
    }
    return 0;
  }

  int _phrase(List<DWord> words, int index) {
    for (var size = phraseLength < words.length - index
            ? phraseLength
            : words.length - index;
        size > 1;
        size--) {
      final span = words.sublist(index, index + size);
      if (span.sublist(1).every(
              (w) => w.phones == null && !w.spell && !w.attach) &&
          span[0].phones == null &&
          !span[0].spell &&
          phrases.containsKey(span.map((w) => w.text).join(' ')) &&
          !span.any((w) => overrides.containsKey(w.text))) {
        return size;
      }
    }
    return 0;
  }

  /// Clauses and marks in order: `('punct', mark)` or `('clause', [Unit, ...])`.
  List<(String, Object)> analyse(String text) {
    final stream = normalizer.tokens(text);
    // The text as the homograph rules see it; a word given only as phones stands as "x".
    final written = <String>[];
    for (final token in stream) {
      if (token is DPunct) {
        written.add(token.mark);
      } else {
        final word = token as DWord;
        written.add(word.raw.isNotEmpty
            ? word.raw
            : (word.text.isNotEmpty ? word.text : 'x'));
      }
    }
    final out = <(String, Object)>[];
    final words = <DWord>[];
    final places = <int>[];

    void flush() {
      if (words.isNotEmpty) {
        final units = _units(words, places: places, written: written);
        stressClause(units);
        joinClause(units);
        out.add(('clause', units));
        words.clear();
        places.clear();
      }
    }

    for (var place = 0; place < stream.length; place++) {
      final token = stream[place];
      if (token is DPunct) {
        flush();
        out.add(('punct', token.mark));
      } else {
        words.add(token as DWord);
        places.add(place);
      }
    }
    flush();
    return out;
  }

  /// The structure `symbols.tokenize` takes: `(true, mark)` for punctuation,
  /// `(false, [[(phone, stress), ...], ...])` for a run of words.
  List<(bool, Object)> pieces(String text) => [
        for (final (kind, value) in analyse(text))
          kind == 'punct'
              ? (true, value)
              : (false, groups(value as List<SentenceUnit>)),
      ];
}
