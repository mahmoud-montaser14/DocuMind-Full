/// Cross-word rules (within a clause; a pause stops every one of them).
/// Direct port of `code/arz_frontend/sandhi.py`.
library;

import '../assets.dart';
import 'normalize.dart';
import 'numbers.dart' as numbers;
import 'gender.dart';
import 'lexicon.dart';

/// The sandhi data sets (from `assets/arz/sandhi.json` + gender names).
class SandhiTables {
  SandhiTables._(this.sets, this.maps, this.numeral, this.collocations,
      this.femaleNames, this.maleNames, this.nameWords, this.mascAdj,
      this.evaluative);

  final Map<String, Set<String>> sets;
  final Map<String, Map<String, String>> maps;

  /// Written numeral words 3-10 -> the number (Python `_NUMERAL`).
  final Map<String, int> numeral;

  /// Collocation partners (Python `COLLOCATIONS`: word -> set of words).
  final Map<String, Set<String>> collocations;
  final Set<String> femaleNames;
  final Set<String> maleNames;
  final Set<String> nameWords;
  final Set<String> mascAdj;
  final Set<String> evaluative;

  Set<String> operator [](String key) => sets[key] ?? const {};

  static Future<SandhiTables> load(AssetLoader assets) async {
    final data = await assets.readJson('arz/sandhi.json');
    final gender = await assets.readJson('arz/gender_names.json');
    Set<String> s(Object? v) => {...(v as List).cast<String>()};
    final sets = <String, Set<String>>{};
    for (final e in data.entries) {
      if (e.value is List) sets[e.key] = s(e.value);
    }
    final maps = <String, Map<String, String>>{};
    final numeral = <String, int>{};
    final collocations = <String, Set<String>>{};
    for (final e in data.entries) {
      if (e.value is Map) {
        final entries = (e.value as Map).entries;
        if (e.key == 'numeral') {
          numeral.addAll({
            for (final m in entries) m.key as String: (m.value as num).toInt(),
          });
        } else if (e.key == 'collocations') {
          collocations.addAll({
            for (final m in entries)
              m.key as String: {...(m.value as List).cast<String>()},
          });
        } else {
          maps[e.key] = {
            for (final m in entries) m.key as String: m.value as String,
          };
        }
      }
    }
    return SandhiTables._(
      sets,
      maps,
      numeral,
      collocations,
      s(gender['female_names']),
      s(gender['male_names']),
      s(gender['name_words']),
      s(gender['masc_adj']),
      s(gender['_evaluative']),
    );
  }
}

const String _v = 'aeiouɑ';
final RegExp _vowelEnd = RegExp('[${_v}]ː?\$');
final RegExp _articleRe = RegExp('^ʔ?[ie](l|([^${_v}ː])\\2)(.*)\$');
final RegExp _harakat = RegExp('[ً-ْ]');
final RegExp _elative = RegExp(r'^(?:و|ف)?[أا][^\s]{3}$');
final RegExp _verbPrefix = RegExp(r'^(?:و|ف)?(?:ي|هي|بي|هت|بت|هن|بن|حي|حت|ما|م)');
final RegExp _wasl = RegExp('^[ie][^${_v}ːˈˌʔ][^${_v}ːˈˌ]');
final RegExp _finalCc = RegExp('[^${_v}ːˈˌ][^${_v}ːˈˌ]\$');
final RegExp _initialC = RegExp('^[^${_v}ːˈˌ]');

String _bareWord(String w) => w.replaceAll(_harakat, '');

bool _definite(String w) =>
    RegExp(r'^(?:و|ف)?(?:ب|ك|ل)?(?:ال|لل)').hasMatch(w);

/// A word that is an adjective / participle (the ة-noun before it is not in
/// construct: عربية حمرا, كمية كبيرة, مرة واحدة).
bool isAdjective(String n, SandhiTables tables, Lexicon? lex) {
  final n0 = n.length > 4 ? n.replaceFirst(RegExp(r'^(?:و|ف)'), '') : n;
  if (tables.evaluative.contains(n0) ||
      tables.mascAdj.contains(n0) ||
      tables['ordinal_adj'].contains(n0)) {
    return true;
  }
  if (lex != null &&
      (lex.tag(n0) & (adjf | adjm | adjp) != 0 ||
          lex.adjectives.contains(n0))) {
    return true;
  }
  if (RegExp(r'^(?:[^\s]{2,}ان[ةه]|م[^\s]{2,}[ةه]|[^\s]{2,}ين)$').hasMatch(n0) &&
      !(lex != null && lex.tag(n0) & (nounTag | nposs) != 0)) {
    return true;
  }
  return false;
}

const int _verbTags = 1 | 2 | 4 | 8 | 256 | 512 | 128;

/// n cannot be the genitive of a head.
bool _badPartner(String n, SandhiTables tables, Lexicon? lex) {
  if (tables['not_partner'].contains(n) || tables['elatives'].contains(n)) {
    return true;
  }
  if (RegExp(r'[ةه]$').hasMatch(n)) return false;
  if (lex != null && lex.isAmbiguous(n) && lex.voiceIsOther(n)) return false;
  if (lex != null && lex.tag(n) & (_verbTags & ~p3ms) != 0) return true;
  final vp = verbPerson(n, lex);
  return vp != null && vp != '3ms';
}

/// Rule 2 (ة construct state -it) on one clause, in place.
void constructState(List<Unit> units, SandhiTables tables, [Lexicon? lex]) {
  for (var i = 0; i < units.length - 1; i++) {
    final u = units[i];
    final nxt = units[i + 1];
    if (u.fixed || u.ipa.isEmpty || nxt.ipa.isEmpty) continue;
    final w = _bareWord(u.text);
    final adjCx = tables['adj_heads'].contains(w) &&
        i + 1 < units.length &&
        tables['adj_partners'].contains(_bareWord(units[i + 1].text));
    if (!RegExp(r'[ةه]$').hasMatch(w) ||
        w.length < 3 ||
        _definite(w) ||
        (tables['not_noun'].contains(w) && !adjCx) ||
        w.contains(' ')) {
      continue;
    }
    final last = u.ipa.last;
    final aah = RegExp(r'[aɑ]ːh$').hasMatch(last) && w.endsWith('ة');
    if (!aah &&
        (!RegExp(r'[aɑ]$').hasMatch(last) || RegExp(r'[aɑ]ː$').hasMatch(last))) {
      continue;
    }
    if (w.endsWith('ه') && (w.length <= 3 || _verbPrefix.hasMatch(w))) continue;
    final prev = i > 0 ? _bareWord(units[i - 1].text) : '';
    final elative = _elative.hasMatch(prev) &&
        !(lex != null && (lex.isAmbiguous(prev) || lex.tag(prev) != 0));
    if (tables['predicate_before'].contains(prev) ||
        tables['quant_before'].contains(prev) ||
        elative ||
        tables['idioms'].contains('$prev $w') ||
        prev == 'يا') {
      continue;
    }
    final n = _bareWord(nxt.text);
    if ((w == 'شوية' || w == 'شويه') &&
        prev.isNotEmpty &&
        (verbPerson(prev, lex) != null || tables['verbish'].contains(prev)) &&
        (nxt.fixed ||
            n.startsWith('ال') ||
            tables['function'].contains(n) ||
            isAdjective(n, tables, lex) ||
            verbPerson(n, lex) != null ||
            (lex != null && lex.isAmbiguous(n)))) {
      continue;
    }
    final w0 = (w.startsWith('و') || w.startsWith('ف')) && w.length > 4
        ? w.substring(1)
        : w;
    if (pronPerson(n, tables.sets) != null ||
        tables['function'].contains(n) ||
        (n.startsWith('و') && n.length > 2 && !tables['kin'].contains(n))) {
      continue;
    }
    final nn = i + 2 < units.length ? _bareWord(units[i + 2].text) : '';
    bool ok;
    if (nxt.fixed) {
      ok = (!nxt.numeric && (tables['partners'].contains(w0) || nxt.prefix == 'ال')) ||
          (nxt.numeric && nxt.prefix.isEmpty && tables['number_heads'].contains(w0));
    } else if ((n == 'الساعة' || n == 'الساعه') &&
        ((i + 2 < units.length && units[i + 2].numeric) ||
            tables['def_adverbs'].contains(nn))) {
      ok = false;
    } else if ((n == 'يوم' || n == 'ليلة' || n == 'ليله' || n == 'صباح' || n == 'بكرة' || n == 'بكره' || n == 'امبارح' || n == 'إمبارح') &&
        (nn.isEmpty ||
            tables['def_adverbs'].contains(nn) ||
            tables['day_names'].contains(nn) ||
            !(n == 'يوم' || n == 'ليلة' || n == 'ليله' || n == 'صباح'))) {
      ok = false;
    } else if (n.startsWith('ال') && !tables['def_adverbs'].contains(n)) {
      ok = !tables['not_noun'].contains(w0) ||
          (tables['adj_heads'].contains(w0) && tables['adj_partners'].contains(n));
    } else if (tables['places'].contains(n) ||
        ((tables.femaleNames.contains(n) || tables.maleNames.contains(n)) &&
            !tables.nameWords.contains(n))) {
      ok = true;
    } else if ((tables.collocations[w0]?.contains(n) ?? false) ||
        tables['kin'].contains(n)) {
      ok = true;
    } else if (lex != null &&
        lex.tag(n) & nposs != 0 &&
        !isAdjective(n, tables, lex)) {
      ok = true;
    } else if (tables['partners'].contains(w0)) {
      ok = !tables['function'].contains(n) &&
          n.length >= 2 &&
          !n.startsWith('و') &&
          !n.startsWith('ف') &&
          !isAdjective(n, tables, lex) &&
          !_badPartner(n, tables, lex);
    } else if (tables['type_heads'].contains(w0)) {
      var defaultKind0 = '';
      if (lex != null && lex.isAmbiguous(n) && !lex.voiceIsOther(n)) {
        final dk = lex.defaultKind(n);
        defaultKind0 = dk?.$1 ?? '';
      }
      ok = n.length >= 2 &&
          !n.startsWith('و') &&
          !n.startsWith('ف') &&
          !n.startsWith('ب') &&
          !n.startsWith('ل') &&
          (!isAdjective(n, tables, lex) ||
              (RegExp(r'ي$').hasMatch(n) && !RegExp(r'[ةه]$').hasMatch(n))) &&
          !RegExp(r'(?:ية|يه|ين)$').hasMatch(n) &&
          (verbPerson(n, lex) == null || verbPerson(n, lex) == '3ms') &&
          !(lex != null &&
              lex.isAmbiguous(n) &&
              !lex.voiceIsOther(n) &&
              (defaultKind0 == 'perf' || defaultKind0 == 'impf' || defaultKind0 == 'imp')) &&
          !tables['def_adverbs'].contains(n) &&
          !_badPartner(n, tables, lex);
    } else {
      ok = false;
    }
    if (ok && aah) {
      u.ipa[u.ipa.length - 1] = '${last.substring(0, last.length - 1)}t';
    } else if (ok) {
      final low = RegExp(r'[ħʕ][aɑ]$').hasMatch(last) ||
          RegExp(r'[صضطظ][ةه]$').hasMatch(w);
      u.ipa[u.ipa.length - 1] =
          '${last.substring(0, last.length - 1)}${low ? 'et' : 'it'}';
    }
  }
}

/// Written numerals on one clause, in place.
void numerals(List<Unit> units, SandhiTables tables) {
  for (var i = 0; i < units.length; i++) {
    final u = units[i];
    if (u.fixed || u.ipa.length != 1) continue;
    final w = _bareWord(u.text);
    final w0 = w.startsWith('و') && tables.maps['hundred_words']!.containsKey(w.substring(1))
        ? w.substring(1)
        : w;
    if (tables.maps['hundred_words']!.containsKey(w0)) {
      final conj = w0 != w ? RegExp(r'^w[iuo]').firstMatch(u.ipa[0]) : null;
      u.ipa = ['${conj?.group(0) ?? ''}${tables.maps['hundred_words']![w0]}'];
      continue;
    }
    if (!tables.numeral.containsKey(w) || i + 1 >= units.length) continue;
    final nxt = units[i + 1];
    if (nxt.fixed || nxt.ipa.length != 1) continue;
    final n = _bareWord(nxt.text);
    if (tables.maps['t_nouns']!.containsKey(n)) {
      u.ipa = [numbers.construct[tables.numeral[w]!]!];
      nxt.ipa = [tables.maps['t_nouns']![n]!];
    } else if (w == 'خمس' &&
        n.length >= 3 &&
        !n.startsWith('ال') &&
        !tables['function'].contains(n)) {
      u.ipa = [numbers.construct[5]!];
    }
  }
}

/// ولا on one clause, in place: walla unless it negates.
void walla(List<Unit> units, SandhiTables tables) {
  final words = [for (final u in units) _bareWord(u.text)];
  for (var i = 0; i < units.length; i++) {
    final u = units[i];
    if (u.fixed ||
        u.ipa.length != 1 ||
        (words[i] != 'ولا' && !tables['wala'].contains(_bareWord(u.text)))) {
      continue;
    }
    final nxt = i + 1 < words.length ? words[i + 1] : '';
    if (nxt == 'لأ' || nxt == 'لا' || nxt == 'لاء' || nxt == 'إيه' || nxt == 'ايه' || nxt == 'أيه') {
      u.ipa = ['walla'];
      continue;
    }
    final neg = tables['wala_next'].contains(nxt) ||
        words.sublist(0, i).any((w) =>
            tables['neg'].contains(w) ||
            (w.length >= 4 &&
                w.startsWith('م') &&
                w.endsWith('ش') &&
                !w.endsWith('يش') &&
                w != 'مش') ||
            (w.length >= 5 && w.startsWith('م') && w.endsWith('ش')));
    u.ipa = [neg ? 'wala' : 'walla'];
  }
}

/// Rule 1 (article elision) on one clause, in place.
void elideArticle(List<Unit> units, {String placement = 'host'}) {
  for (var i = 1; i < units.length; i++) {
    final u = units[i];
    final prev = units[i - 1];
    if (u.ipa.isEmpty || prev.ipa.isEmpty) continue;
    final w = _bareWord(u.text);
    if (!(w.startsWith('ال') || (u.fixed && u.prefix == 'ال'))) continue;
    if (!_vowelEnd.hasMatch(prev.ipa.last)) {
      if (placement != 'off' && RegExp(r'^ʔ[ie]').hasMatch(u.ipa[0])) {
        u.ipa[0] = u.ipa[0].substring(1);
      }
      continue;
    }
    final m = _articleRe.firstMatch(u.ipa[0]);
    if (m == null || m.group(3) == null || m.group(3)!.isEmpty) continue;
    final cons = m.group(2) ?? 'l';
    var rest = m.group(2) == null ? m.group(3)! : cons + m.group(3)!;
    if (RegExp('^[${_v}]').hasMatch(rest) && !_wasl.hasMatch(rest)) {
      rest = 'ʔ$rest'; // a vowel-initial host keeps its glottal
    }
    if (placement == 'previous') {
      prev.ipa[prev.ipa.length - 1] = prev.ipa.last + cons;
      u.ipa[0] = rest;
    } else {
      u.ipa[0] = cons + rest;
    }
  }
}

/// Rule 3 (CC#C epenthesis) on one clause, in place. Off by default.
void epenthesis(List<Unit> units) {
  for (var i = 0; i < units.length - 1; i++) {
    final u = units[i];
    final nxt = units[i + 1];
    if (u.ipa.isEmpty || nxt.ipa.isEmpty || u.hand) continue;
    if (_finalCc.hasMatch(u.ipa.last) &&
        _initialC.hasMatch(nxt.ipa[0]) &&
        RegExp('[${_v}]').hasMatch(u.ipa.last)) {
      u.ipa[u.ipa.length - 1] = '${u.ipa.last}i';
    }
  }
}
