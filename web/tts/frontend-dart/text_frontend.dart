/// Egyptian Arabic (Cairene) + English code-switching front end: text ->
/// phoneme tokens with a stress feature.
///
/// Port of `tiny_voca/text.py` (`normalize`, `split_phrases`, `runs`,
/// `_article`, `_english`, `tokenize_ipa`, `phonemize`, `drop`, `is_phone`)
/// plus `sentences`, `finished`, `shorter` from `tiny_voca/infer.py`.
///
/// Pipeline: text -> phrases (split at pause punctuation, kept as tokens;
/// number separators protected) -> runs of Arabic words and runs of
/// Latin-script words. Arabic runs go to [EgyptianG2P] (arz_frontend +
/// the espeak-ng fork, voice `arz`) in one call per sentence so they share
/// context (addressee gender, subject). English runs go to dizione
/// ([Phonemizer]). `الـ` before an English word is the Egyptian article `il`.
///
/// Known limitation: Dart has no Unicode NFC normalization, so the
/// `unicodedata.normalize("NFC", ...)` step of Python `normalize()` is
/// skipped. Text typed on a phone or pasted from the web is already NFC in
/// practice; decomposed input (a base letter followed by a combining mark)
/// may split a Latin token or an Arabic word differently from Python.
library;

import 'assets.dart';
import 'arz/gender.dart';
import 'arz/pipeline.dart';
import 'dizione/engine.dart';
import 'espeak_bridge.dart';
import 'symbols.dart';

/// Pause punctuation that splits phrases (Arabic + Latin marks).
const String pausePunct = '،,.؟?!:;؛…';

/// Arabic comma/period/question -> the Latin mark the model was trained with.
const Map<String, String> punctMap = {
  '،': ',',
  ',': ',',
  '.': '.',
  '؟': '?',
  '?': '?',
  '!': '!',
  '؛': ';',
  ';': ';',
  ':': ':',
  '…': '…',
};

/// One run of a phrase: kind `'ar'` or `'en'`, its text, and — for an
/// English run written with `الـ` — the article as `(prefix, al)`.
class TextRun {
  TextRun(this.kind, this.text, [this.article]);

  final String kind;
  final String text;

  /// `(prefix, al)`: e.g. `('ب', 'ال')` for `بالـ`, `('', 'لل')` for `للـ`,
  /// `('ب', '')` for a bare prefix `بـ`.
  final (String, String)? article;
}

const Map<String, List<String>> _conj = {
  'و': ['w', 'i'],
  'ف': ['f', 'a'],
};
const Map<String, List<String>> _prefix = {
  'و': ['w', 'i'],
  'ف': ['f', 'a'],
  'ب': ['b', 'i'],
  'ك': ['k', 'a'],
  'ع': ['ʕ', 'a'],
  'ل': ['l', 'i'],
};

/// Number separators (2.5, 1,500, 5:30) are protected with private-use
/// characters before the phrase split, then translated back in [runs].
const Map<String, String> _sepHold = {
  '.': '\uE0A1',
  ',': '\uE0A2',
  ':': '\uE0A3',
};
const Map<String, String> _sepBack = {
  '\uE0A1': '.',
  '\uE0A2': ',',
  '\uE0A3': ':',
};

final RegExp _numberSep = RegExp(r'(?<=\d)([.,:])(?=\d)');
final RegExp _arLetter = RegExp(r'[ء-يٱ]');
// The article written for an English word: (و|ف)? (ب|ك)? ال + tatweel,
// (و|ف)? لل + tatweel, or ع + ال + tatweel (عالـ = على الـ); also a bare
// prefix: بـ processor, لـ Ahmed.
final RegExp _article = RegExp(
    r'^(?<pre>[وف]?[بك]?|[وف]?ع)(?<al>ال|لل)ـ$|^(?<only>[وف]?[بكل])ـ$');
final RegExp _latinToken =
    RegExp(r"^[A-Za-z][A-Za-z0-9']*$|^[0-9]+[A-Za-z][A-Za-z0-9']*$");
final RegExp _digits =
    RegExp(r'^[0-9' + _sepHold.values.join() + r']+$');

const Set<String> _vowelChars = {'a', 'i', 'u', 'e', 'o', 'ɑ'};
const Set<String> _arConsonantChars = {
  'b', 't', 'd', 'k', 'ɡ', 'q', 'ʔ', 'f', 'v', 'p', 's', 'z', 'ʃ', 'ʒ',
  'x', 'ɣ', 'ħ', 'ʕ', 'h', 'm', 'n', 'l', 'r', 'w', 'j',
};

class TextFrontend {
  TextFrontend({required this.egyptian, required this.english});

  static Future<TextFrontend> load(
      AssetLoader assets, EspeakBridge bridge) async {
    final egyptian = await EgyptianG2P.load(assets, bridge);
    final english = await Phonemizer.load(assets);
    return TextFrontend(egyptian: egyptian, english: english);
  }

  final EgyptianG2P egyptian;
  final Phonemizer english;

  /// Cache of Arabic-run IPA by (runs, addressee, text); cleared past
  /// 1000 entries, like Python's `_ctx_cache` (cleared past 200 000).
  final Map<String, List<String>> _egyptianCache = {};

  // -- text shaping ---------------------------------------------------

  String normalize(String text) {
    // No NFC step: Dart has no Unicode normalization (see file doc).
    text = text.replaceAll('’', "'").replaceAll('‘', "'");
    text = text.replaceAllMapped(
        _numberSep, (m) => _sepHold[m.group(1)!]!);
    text = text.replaceAll(RegExp(r'ـ(?!\s*[A-Za-z0-9])'), '');
    // tatweel, except the article before Latin
    text = text.replaceAll(
        RegExp(r'(?<=[A-Za-z0-9])\+\+'), ' plus plus');
    text = text.replaceAll(
        RegExp(r'(?<=[A-Za-z0-9])\s*\+\s*(?=[A-Za-z0-9])'), ' plus ');
    text = text
        .replaceAll(RegExp(r'(?<=[A-Za-z])\s*&\s*(?=[A-Za-z])'), ' and ')
        .replaceAll('&', ' و ');
    text = text.replaceAll(RegExp(r'["«»“”()\[\]{}<>*_~`|/\\]'), ' ');
    text = text.replaceAll(
        RegExp(r'(?<=[A-Za-z0-9])-(?=[A-Za-z0-9])'), ' '); // check-in, USB-C, GPT-4
    text = text.replaceAll(RegExp(r'\s*-\s*'), ' ');
    text = text.replaceAll(
        RegExp(r'(?<=[A-Za-z])\.(?=[A-Za-z])'), ' dot '); // Node.js, Booking.com
    text = text.replaceAll(
        RegExp(r'(?<=[0-9])(?=[ء-ي])|(?<=[ء-ي])(?=[0-9])'), ' '); // 10دقايق
    text = text.replaceAll(RegExp(r'ـ\s*'), 'ـ ');
    return text.replaceAll(RegExp(r'\s+'), ' ').trim();
  }

  /// `[(phrase, punct)]` split at pause punctuation; punct is the closing
  /// mark or `''` at the end.
  List<(String, String)> splitPhrases(String text) {
    final normalized = normalize(text);
    final sep = RegExp('[${RegExp.escape(pausePunct)}]+');
    // Split keeping the separators, as Python's re.split with a group does.
    final parts = <String>[];
    var at = 0;
    for (final m in sep.allMatches(normalized)) {
      parts.add(normalized.substring(at, m.start));
      parts.add(m.group(0)!);
      at = m.end;
    }
    parts.add(normalized.substring(at));
    final out = <(String, String)>[];
    for (var i = 0; i < parts.length; i += 2) {
      final ph = parts[i].trim();
      final pu = i + 1 < parts.length ? parts[i + 1][0] : '';
      if (ph.isNotEmpty &&
          (_arLetter.hasMatch(ph) || RegExp(r'[A-Za-z0-9]').hasMatch(ph))) {
        out.add((ph, pu));
      } else if (pu.isNotEmpty && out.isNotEmpty) {
        out[out.length - 1] = (out.last.$1, out.last.$2.isNotEmpty ? out.last.$2 : pu);
      }
    }
    return out;
  }

  /// `[(kind, text, article)]`: kind `'ar'` or `'en'`; article = (prefix, al)
  /// of an English run written with `الـ`, else null. A number is English
  /// only right after an English word (iPhone 15, Windows 11, GPT 4);
  /// otherwise arz_frontend reads it.
  List<TextRun> runs(String phrase) {
    final out = <List<Object?>>[];
    for (final w0 in phrase.split(' ')) {
      var w = w0;
      final m = _article.firstMatch(w);
      if (m != null) {
        final reg = m; // firstMatch returns RegExpMatch?
        final pre = reg.namedGroup('al') != null
            ? reg.namedGroup('pre')
            : reg.namedGroup('only');
        out.add([
          'art',
          ((pre ?? ''), (reg.namedGroup('al') ?? '')),
          null,
        ]);
        continue;
      }
      String kind;
      if (_latinToken.hasMatch(w)) {
        kind = 'en';
      } else if (_digits.hasMatch(w)) {
        kind = (out.isNotEmpty && out.last[0] == 'en') ? 'en' : 'ar';
        final back = w.split('').map((c) => _sepBack[c] ?? c).join();
        w = kind == 'ar' ? back : back.replaceAll('.', ' point ');
      } else if (_arLetter.hasMatch(w)) {
        kind = 'ar';
      } else {
        continue;
      }
      if (out.isNotEmpty && out.last[0] == kind) {
        out.last[1] = '${out.last[1]} $w';
      } else {
        (String, String)? article;
        if (out.isNotEmpty && out.last[0] == 'art') {
          article = out.removeLast()[1] as (String, String)?;
          if (article != null && kind != 'en') {
            // الـ before an Arabic word or a number: just Arabic
            w = article.$1 + article.$2 + w;
            article = null; // (a bare prefix glues back on: بـ + كتاب)
          }
        } else {
          article = null;
        }
        out.add([kind, w, article]);
      }
    }
    return [
      for (final r in out)
        if (r[0] != 'art')
          TextRun(r[0] as String, r[1] as String,
              r[2] as (String, String)?),
    ];
  }

  /// The sentence without its Latin-script words: the context arz_frontend
  /// reads cues from.
  static String arabicText(String text) => text
      .replaceAll(RegExp(r"[A-Za-z][A-Za-z0-9'.]*|ـ"), ' ')
      .replaceAll(RegExp(r'\s+'), ' ')
      .trim();

  /// `'f'` / `'m'` / null: the addressee gender the sentence cues.
  String? sentenceAddressee(String text) =>
      detectAddressee(arabicText(text), egyptian.genderTables, egyptian.lex);

  /// The addressee gender the whole passage cues.
  String? passageAddressee(String text) => sentenceAddressee(text);

  Future<List<String>> _egyptian(List<String> runs_,
      {String? addressee, String? text}) async {
    if (runs_.isEmpty) return [];
    final key =
        '${runs_.join('\n')}\n$addressee\n$text';
    final hit = _egyptianCache[key];
    if (hit != null) return hit;
    final out = await egyptian.processPhrases(runs_,
        addressee: addressee != null && (addressee == 'm' || addressee == 'f')
            ? addressee
            : null,
        text: text != null ? arabicText(text) : null);
    if (_egyptianCache.length > 1000) _egyptianCache.clear();
    final phonemes = [for (final (_, ph) in out) ph];
    _egyptianCache[key] = phonemes;
    return phonemes;
  }

  /// Phones and optional flags of the article before an English word:
  /// Egyptian `il`.
  static (List<String>, List<int>) articlePhones(
      String pre, String al, String firstPhone, bool phraseInitial) {
    final ph = <String>[];
    final opt = <int>[];
    for (final ch in pre.split('')) {
      ph.addAll(_prefix[ch]!);
      opt.addAll([0, 0]);
    }
    if (al == 'لل') {
      // للـ = li + l
      ph.addAll(['l', 'i']);
      opt.addAll([0, 0]);
    } else if (al.isEmpty) {
      // a bare prefix (بـ processor): no article
      return (ph, opt);
    } else if (pre.isEmpty) {
      if (phraseInitial) {
        ph.addAll(['ʔ', 'i']);
        opt.addAll([1, 0]);
      } else {
        ph.add('i');
        opt.add(1);
      }
    }
    ph.add(sunEn.contains(firstPhone) ? firstPhone : 'l');
    opt.add(0);
    return (ph, opt);
  }

  /// dizione on one English run -> list of words, each `[(phone, stress)]`.
  List<List<(String, int)>> englishRun(String run) {
    final words = <List<(String, int)>>[];
    for (final (isPunct, value) in english.pieces(run)) {
      if (!isPunct) {
        words.addAll(value as List<List<(String, int)>>);
      }
    }
    return words;
  }

  /// arz IPA of one run -> list of words, each `[(phone, stress, optional)]`;
  /// `ː` after a consonant = geminate.
  static List<List<(String, int, int)>> tokenizeIpa(String ipa) {
    final words = <List<(String, int, int)>>[];
    for (final word in ipa.split(' ')) {
      final cur = <(String, int, int)>[];
      var pending = 0;
      var i = 0;
      while (i < word.length) {
        final ch = word[i];
        if (stressMarks.containsKey(ch)) {
          pending = stressMarks[ch]!;
          i += 1;
          continue;
        }
        final long = i + 1 < word.length && word[i + 1] == 'ː';
        if (_vowelChars.contains(ch)) {
          cur.add((long ? '$chː' : ch, pending, 0));
          pending = 0;
        } else if (_arConsonantChars.contains(ch)) {
          cur.add((ch, 0, 0));
          if (long) cur.add((ch, 0, 0));
        } else if (ch == 'ː') {
          // a length mark with nothing before it: dropped
        } else {
          cur.add((ch, 0, 0)); // unknown: becomes <unk>
        }
        i += long ? 2 : 1;
      }
      if (cur.isNotEmpty) words.add(cur);
    }
    return words;
  }

  /// `addressee`: `'f'` / `'m'` for the whole text (passage-level);
  /// null = the text's own cues.
  Future<Phonemized> phonemize(String text, {String? addressee}) async {
    if (text.trim().isEmpty) {
      throw ArgumentError('text must not be empty');
    }
    final parts = splitPhrases(text);
    if (parts.isEmpty) {
      throw NothingToPronounce('the text has nothing to pronounce');
    }
    final phraseRuns = [for (final (p, _) in parts) runs(p)];
    final ar = [
      for (final rs in phraseRuns)
        for (final r in rs)
          if (r.kind == 'ar') r.text,
    ];
    final forced =
        addressee != null && (addressee == 'm' || addressee == 'f')
            ? addressee
            : null;
    final ipa = (await _egyptian(ar, addressee: forced, text: text)).iterator;
    final symbols = <String>[bosSymbol];
    final stress = <int>[0];
    final optional = <int>[0];
    final shown = <String>[];
    final unknown = <String>[];

    void add(String sym, [int st = 0, int op = 0]) {
      symbols.add(sym);
      stress.add(st);
      optional.add(op);
    }

    bool afterStart() =>
        symbols.last != bosSymbol && !punctuationSymbols.contains(symbols.last);

    for (var pi = 0; pi < parts.length; pi++) {
      final (phrase, punct) = parts[pi];
      final rs = phraseRuns[pi];
      var first = true;
      for (final run in rs) {
        List<List<(String, int, int)>> words;
        if (run.kind == 'ar') {
          ipa.moveNext();
          final got = (ipa.current).trim();
          shown.add(got);
          words = tokenizeIpa(got);
          final firstWord = run.text.split(' ')[0];
          if (words.isNotEmpty && _conj.containsKey(firstWord)) {
            // و / ف standing before an English word: wi / fa
            words[0] = [
              for (final p in _conj[firstWord]!) (p, 0, 0),
            ];
          } else if (words.isNotEmpty &&
              !first &&
              firstWord.startsWith('ا') &&
              words[0].length > 1 &&
              words[0][0].$1 == 'ʔ') {
            // hamzat al-wasl inside a phrase: optional
            words[0][0] = (words[0][0].$1, words[0][0].$2, 1);
            words[0][1] = (words[0][1].$1, words[0][1].$2, 1);
          }
        } else {
          words = [
            for (final w in englishRun(run.text))
              [for (final (p, s) in w) (p, s, 0)],
          ];
          shown.add(run.text);
          if (words.isNotEmpty &&
              words[0].isNotEmpty &&
              run.article != null) {
            final (ph, op) = articlePhones(run.article!.$1,
                run.article!.$2, words[0][0].$1, first);
            words[0] = [
              for (var i = 0; i < ph.length; i++) (ph[i], 0, op[i]),
              ...words[0],
            ];
          }
        }
        for (final w in words) {
          if (w.isEmpty) continue;
          if (afterStart()) add(spSymbol);
          for (final (p, st, op) in w) {
            if (phoneSet.contains(p)) {
              add(p, st, op);
            } else {
              unknown.add(p);
              add(unkSymbol);
            }
          }
          first = false;
        }
      }
      if (punct.isNotEmpty && afterStart()) {
        add(punctMap[punct] ?? ',');
      }
    }
    add(eosSymbol);
    if (!symbols.any(phoneSet.contains)) {
      throw NothingToPronounce('the text has nothing to pronounce');
    }
    return Phonemized(
      symbols: symbols,
      ids: [for (final s in symbols) symbolToId[s]!],
      stress: stress,
      unknown: unknown,
      optional: optional,
      diacritized: shown,
    );
  }

  // -- sentence shaping (from tiny_voca/infer.py) ----------------------

  static final RegExp _space = RegExp(r'[\s' + '\uFEFF' + r']+');
  static final RegExp _sentenceEnd = RegExp(
      "(?:(?<=[.!?؟…])|(?<=[.!?؟…][\"')\\]»]))\\s+(?=\\S)");
  static final RegExp _notAnEnd = RegExp(
      r'(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|no|inc|ltd|co|e\.g|i\.e|a\.m|p\.m)|\b[A-Z])\.$',
      caseSensitive: false);
  static final RegExp _notAnEndArabic =
      RegExp(r'(?:^|[\s(])(?:[ء-ي]\.)+$');
  static final RegExp _clauseEnd = RegExp(r'(?<=[,;:—،؛])\s+');
  static final RegExp _textEnd = RegExp(r'[\s' + '\uFEFF' + r']+$');
  static const String _closing = '"\'”’)]»';

  static bool _hasAlnum(String text) => RegExp(
          r'[A-Za-z0-9\u0621-\u064A\u0660-\u0669\u06F0-\u06F9]')
      .hasMatch(text);

  /// The sentences of [text], without a break after a title or an initial
  /// or inside a number. The browser demo splits the same way; keep the
  /// two alike.
  static List<String> sentences(String text) {
    final parts = <String>[];
    var current = '';
    for (final piece in text.replaceAll(_space, ' ').trim().split(_sentenceEnd)) {
      current = current.isEmpty ? piece : '$current $piece';
      if (!_notAnEnd.hasMatch(current) &&
          !_notAnEndArabic.hasMatch(current)) {
        parts.add(current);
        current = '';
      }
    }
    if (current.isNotEmpty) parts.add(current);
    return [for (final part in parts) if (_hasAlnum(part)) part];
  }

  /// [text] with a full stop added when it ends without a mark. Before a
  /// final mark the voice lengthens the last syllable and lets the sound
  /// fall; without one the audio breaks off.
  static String finished(String text) {
    final body = text.replaceAll(_textEnd, '');
    if (body.isEmpty) return text;
    final last = body.split(_space).last;
    bool marked;
    if (_hasAlnum(last)) {
      final stripped =
          last.replaceAll(RegExp('[' + RegExp.escape(_closing) + r']+$'), '');
      marked = stripped.isNotEmpty && '.!?…,;:'.contains(stripped[stripped.length - 1]);
    } else {
      marked = last.split('').any('.!?…'.contains) || [',', ';', ':'].contains(last);
    }
    return marked ? text : '$body.';
  }

  /// [text] in smaller pieces: cut after commas and the like if it has any,
  /// else in two between words. `[]` for a single word.
  static List<String> shorter(String text) {
    final pieces = text.split(_clauseEnd);
    if (pieces.length > 1) return pieces;
    final words = text.split(' ');
    if (words.length < 2) return [];
    final half = (words.length + 1) ~/ 2;
    return [words.sublist(0, half).join(' '), words.sublist(half).join(' ')];
  }
}

/// Copy of [ph] without the token positions in [remove] (dropped optional
/// tokens).
Phonemized dropPhonemized(Phonemized ph, Iterable<int> remove) {
  final gone = remove.toSet();
  final keep = [
    for (var i = 0; i < ph.symbols.length; i++)
      if (!gone.contains(i)) i,
  ];
  List<T> pick<T>(List<T> seq) =>
      seq.isEmpty ? seq : [for (final i in keep) seq[i]];
  return Phonemized(
    symbols: pick(ph.symbols),
    ids: pick(ph.ids),
    stress: pick(ph.stress),
    unknown: ph.unknown,
    optional: pick(ph.optional),
    diacritized: ph.diacritized,
  );
}

/// Whether each token id is a phone (or `<unk>`).
List<bool> isPhone(List<int> tokenIds) =>
    [for (final i in tokenIds) phoneIds.contains(i)];
