/// What the espeak fork's paradigm lexicon knows about a spelling.
/// Direct port of `code/arz_frontend/lexicon.py` (queries only).
///
/// The Python original reads the lexicon from the espeak tree next to the
/// build and generates the paradigm dump on first use (~10 s). The Dart port
/// loads the same data pre-generated as app assets (`assets/arz/*.tsv.gz`,
/// produced by `tooling/gen_assets.py` from the same tree), so there is no
/// generator step at runtime.
library;

import '../assets.dart';
import 'gzip_io.dart';

/// Person / agreement tags of a spelling (a bitmask, true in EVERY reading).
const int p3fs = 1, p2fs = 2, p1s = 4, p3ms = 8;
const int adjf = 16, adjm = 32, adjp = 64, k2fs = 128;
const int p23 = 256, ppl = 512, nposs = 1024, nounTag = 2048, impms = 4096;

const String _voice = 'voice:';
final RegExp _tok = RegExp(r's\[|t\[|z\[|dH|gH|a\.|i\.|u\.|.');
const Set<String> _emph = {'s[', 't[', 'z[', 'dH'};
const Set<String> _skip = {':', "'", '|', ','};

/// The voice's emphasis spread on one reading: a word with s[ dH t[ z[
/// backs every a, and a short i/u next to the emphatic.
String spread(String mnem) {
  final t = _tok.allMatches(mnem).map((m) => m.group(0)!).toList();
  if (!_emph.intersection(t.toSet()).isNotEmpty) return mnem;
  final out = List<String>.of(t);
  for (var k = 0; k < t.length; k++) {
    final x = t[k];
    if (x == 'a') {
      out[k] = 'a.';
    } else if (x == 'i' || x == 'u') {
      var n = k + 1;
      while (n < t.length && _skip.contains(t[n])) n++;
      var p = k - 1;
      while (p >= 0 && _skip.contains(t[p])) p--;
      if ((n < t.length && _emph.contains(t[n])) ||
          (p >= 0 && _emph.contains(t[p]))) {
        out[k] = '$x.';
      }
    }
  }
  return out.join();
}

/// One parsed feature: `كتب:perf.3fs+obj.3ms` -> lemma كتب, tense perf,
/// person 3fs, clitics (obj.3ms,), wa false.
class Feature {
  Feature(this.raw) {
    final colon = raw.indexOf(':');
    lemma = colon >= 0 ? raw.substring(0, colon) : raw;
    final form = colon >= 0 ? raw.substring(colon + 1) : '';
    var parts = form.split('+');
    wa = parts.isNotEmpty && parts[0] == 'wa';
    if (wa) parts = parts.sublist(1);
    final head = parts.isNotEmpty ? parts[0] : '';
    clitics = [for (final p in parts.skip(1)) if (p != 'neg') p];
    neg = parts.skip(1).contains('neg');
    final bits = head.split('.');
    tense = bits[0];
    // Single assignment: `person` is `late final`, so the adj/ap/pp
    // cleanup must fold into the one write (the Python original
    // reassigns it; Dart throws LateInitializationError on the second
    // write — hit by the long-paragraph e2e case in Phase E).
    final rawPerson = bits.length > 1 ? bits.last : '';
    person = (tense == 'adj' || tense == 'ap' || tense == 'pp')
        ? rawPerson.replaceAll(RegExp(r'\(.*\)$'), '')
        : rawPerson;
  }

  final String raw;
  late final String lemma;
  late final String tense;
  late final String person;
  late final List<String> clitics;
  late final bool wa;
  late final bool neg;

  /// The feature string with the subject person / the 2nd-person clitic changed.
  String withPerson({String? person, String? addressee}) {
    final colon = raw.indexOf(':');
    final lemma = colon >= 0 ? raw.substring(0, colon) : raw;
    final form = colon >= 0 ? raw.substring(colon + 1) : '';
    final parts = form.split('+');
    final out = <String>[];
    for (final p in parts) {
      var q = p;
      if (person != null &&
          q.startsWith('perf.') &&
          (q.endsWith('.1s') || q.endsWith('.3fs') || q.endsWith('.2fs') || q.endsWith('.2ms'))) {
        q = '${q.substring(0, q.lastIndexOf('.'))}.$person';
      } else if (addressee != null &&
          RegExp(r'^(obj|dat|poss)\.2(ms|fs)$').hasMatch(q)) {
        q = '${q.substring(0, q.length - 2)}${addressee == 'f' ? 'fs' : 'ms'}';
      }
      out.add(q);
    }
    return '$lemma:${out.join('+')}';
  }
}

bool _sameClitics(Feature f, Feature g) =>
    f.clitics.join('\u0000') == g.clitics.join('\u0000') && f.neg == g.neg;

int _commonPrefix(String a, String b) {
  var n = 0;
  while (n < a.length && n < b.length && a[n] == b[n]) n++;
  return n;
}

/// Ambiguous readings + paradigm tags, loaded from the bundled assets.
class Lexicon {
  Lexicon._({
    required this.readings,
    required this.ambiguous,
    required this.shaddaOnly,
    required this.tags,
    required this.adjectives,
    required this.verbs,
    required this.kStem,
    required this.tNoun,
    required this.tVerb,
  });

  /// spelling -> "mnemonic\tfeat,feat\n..." (see [rows]).
  final Map<String, String> readings;
  final Set<String> ambiguous;
  final Set<String> shaddaOnly;
  final Map<String, int> tags;
  final Set<String> adjectives;
  final Set<String> verbs;
  final Set<String> kStem;
  final Set<String> tNoun;
  final Set<String> tVerb;

  static Future<Lexicon> load(AssetLoader assets,
      {GzipDecoder decodeGzip = jsGunzipDecode}) async {
    Future<String> gz(String path) async =>
        await decodeGzip(await assets.readBytes(path));
    final readings = <String, String>{};
    for (final line in (await gz('arz/readings.tsv.gz')).split('\n')) {
      if (line.isEmpty) continue;
      final parts = line.split('\t');
      if (parts.length < 3) continue;
      final row = '${parts[1]}\t${parts.sublist(2).join('\t')}';
      final old = readings[parts[0]];
      readings[parts[0]] = old == null ? row : '$old\n$row';
    }
    final ambiguous = (await gz('arz/ambiguous_spellings.txt.gz'))
        .split('\n')
        .where((s) => s.isNotEmpty)
        .toSet();
    final tags = <String, int>{};
    for (final line in (await gz('arz/paradigm_tags.tsv.gz')).split('\n')) {
      if (line.isEmpty) continue;
      final tab = line.indexOf('\t');
      if (tab < 0) continue;
      tags[line.substring(0, tab)] = int.parse(line.substring(tab + 1));
    }
    final adjectives = (await gz('arz/adjectives.txt.gz'))
        .split(RegExp(r'\s+'))
        .where((s) => s.isNotEmpty)
        .toSet();
    final shaddaOnly = <String>{};
    for (final line in (await gz('arz/shadda.tsv.gz')).split('\n')) {
      if (line.isEmpty) continue;
      final parts = line.split('\t');
      if (parts.length < 3) continue;
      final row = '${parts[1]}\t${parts[2]}';
      final old = readings[parts[0]];
      readings[parts[0]] = old == null ? row : '$old\n$row';
      shaddaOnly.add(parts[0]);
    }
    final verbs = <String>{};
    for (final line in (await assets.readText('arz/verbs.tsv')).split('\n')) {
      if (line.startsWith('#') || !line.contains('\t')) continue;
      verbs.add(line.split('\t')[0].trim());
    }
    final lexdata = await assets.readJson('arz/lexdata.json');
    Set<String> ls(String k) => {...(lexdata[k] as List).cast<String>()};
    return Lexicon._(
      readings: readings,
      ambiguous: ambiguous,
      shaddaOnly: shaddaOnly,
      tags: tags,
      adjectives: adjectives,
      verbs: verbs,
      kStem: ls('k_stem'),
      tNoun: ls('t_noun'),
      tVerb: ls('t_verb'),
    );
  }

  /// Tag bitmask of a spelling (0 when unknown); a و/ف-prefixed spelling
  /// falls back to its host.
  int tag(String spelling) {
    var m = tags[spelling] ?? 0;
    if (m == 0 &&
        (spelling.startsWith('و') || spelling.startsWith('ف')) &&
        spelling.length > 3) {
      m = tags[spelling.substring(1)] ?? 0;
    }
    return m;
  }

  /// [(mnemonic, "feat,feat"), ...] of an ambiguous spelling, the voice's first.
  List<(String, String)> rows(String spelling) {
    final r = readings[spelling];
    if (r == null) return [];
    return [
      for (final line in r.split('\n'))
        (() {
          final tab = line.indexOf('\t');
          return tab < 0
              ? (line, '')
              : (line.substring(0, tab), line.substring(tab + 1));
        })(),
    ];
  }

  bool isAmbiguous(String spelling) => ambiguous.contains(spelling);

  /// [(mnemonic, [Feature, ...])] of an ambiguous spelling.
  List<(String, List<Feature>)> formRows(String spelling) => [
        for (final (r, f) in rows(spelling))
          (
            r,
            [
              for (final x in f.split(','))
                if (x.contains(':') && !x.trim().startsWith(_voice))
                  Feature(x.trim()),
            ],
          ),
      ];

  /// (tense, person) of the voice's first reading; ("voice", "") when that
  /// reading is no paradigm form; null when unknown.
  (String, String)? defaultKind(String spelling) {
    final rs = formRows(spelling);
    if (rs.isEmpty) return null;
    if (rs[0].$2.isEmpty) {
      return rows(spelling)[0].$2.contains('voice:default')
          ? ('voice', '')
          : null;
    }
    final f = rs[0].$2[0];
    return (f.tense, f.person);
  }

  /// True when the voice's own reading of an ambiguous spelling is not one
  /// of its paradigm forms.
  bool voiceIsOther(String spelling) {
    final dk = defaultKind(spelling);
    return dk != null && dk.$1 == 'voice' && dk.$2 == '';
  }

  /// The mnemonic of a reading with tense [tense] and a person in [persons],
  /// with the same clitics as the default (or [base]) reading; null when
  /// there is none, or when the default already is one.
  String? alternativeForm(String spelling, String tense, Set<String> persons,
      {String? base}) {
    final rs = formRows(spelling);
    if (rs.isEmpty) return null;
    final row = base != null
        ? rs.firstWhere((r) => r.$1 == base, orElse: () => rs[0])
        : rs[0];
    late final Feature d;
    if (row.$2.isEmpty) {
      final first = rs.where((r) => r.$2.isNotEmpty).firstOrNull;
      if (first == null) return null;
      d = first.$2[0];
    } else {
      d = row.$2[0];
      if (row.$2.any((f) => f.tense == tense && persons.contains(f.person))) {
        return null;
      }
    }
    for (final (r, fl) in rs) {
      for (final f in fl) {
        if (f.tense == tense &&
            persons.contains(f.person) &&
            _sameClitics(f, d) &&
            r != row.$1) {
          return r;
        }
      }
    }
    return null;
  }

  /// 'formI': the reading of the Form I (#I) lemma with the tense and person
  /// of the voice's / the Form II reading; 'passive': the passive participle.
  String? classAlternative(String spelling, String kind) {
    final rs = formRows(spelling);
    if (rs.isEmpty) return null;
    if (kind == 'formI') {
      final refF = rs
          .where((r) => r.$2.isNotEmpty && !r.$2[0].lemma.endsWith('#I'))
          .map((r) => r.$2[0])
          .firstOrNull;
      for (final (r, fl) in rs) {
        for (final f in fl) {
          if (f.lemma.endsWith('#I') &&
              (refF == null ||
                  ((f.tense, f.person) == (refF.tense, refF.person) &&
                      _sameClitics(f, refF)))) {
            return r;
          }
        }
      }
      return null;
    }
    for (final (r, fl) in rs) {
      if (fl.any((f) => f.tense == 'pp')) return r;
    }
    return null;
  }

  /// The 1s/2ms perfect row of the lemma class [cls] ('#I').
  String? classBase(String spelling, String cls) {
    for (final (r, fl) in formRows(spelling)) {
      if (fl.any((f) =>
          f.lemma.endsWith(cls) &&
          f.tense == 'perf' &&
          (f.person == '1s' || f.person == '2ms'))) {
        return r;
      }
    }
    return null;
  }

  /// The mnemonics of the readings espeak may have said for an ambiguous
  /// spelling (the 1s/2ms perfect rows), the voice's first one first.
  List<String> bases(String spelling) {
    final out = <String>[];
    for (final (r, feats) in rows(spelling)) {
      for (final x in feats.split(',')) {
        final f = Feature(x.trim());
        if (f.tense == 'perf' &&
            (f.person == '1s' || f.person == '2ms') &&
            !out.contains(r)) {
          out.add(r);
        }
      }
    }
    return out;
  }

  /// The mnemonic of the reading of [spelling] with the subject person
  /// [person] (3fs / 2fs, for a 1s/2ms perfect) and / or the 2nd-person
  /// clitic of [addressee] ('f'), of the same lemma and form as the reading
  /// [base] (default: the voice's first reading).
  String? alternative(String spelling,
      {String? person, String? addressee, String? base}) {
    final rs = rows(spelling);
    if (rs.isEmpty) return null;
    final row = base != null
        ? rs.firstWhere((r) => r.$1 == base, orElse: () => rs[0])
        : rs[0];
    final def = [
      for (final x in row.$2.split(','))
        if (x.contains(':') && !x.trim().startsWith(_voice)) Feature(x.trim()),
    ];
    final wants = [
      for (final f in def)
        if (person == null ||
            (f.tense == 'perf' && (f.person == '1s' || f.person == '2ms')))
          f.withPerson(person: person, addressee: addressee),
    ];
    if (wants.isEmpty) return null;
    final hits = <String>[];
    for (final want in wants) {
      for (final (r, feats) in rs) {
        if (r != row.$1 &&
            feats.split(',').map((x) => x.trim()).contains(want)) {
          hits.add(r);
        }
      }
    }
    if (hits.isNotEmpty) {
      hits.sort((a, b) => _commonPrefix(b, row.$1) - _commonPrefix(a, row.$1));
      return hits[0];
    }
    if (person != null && addressee != null) {
      return alternative(spelling, person: person, base: base);
    }
    return null;
  }
}
