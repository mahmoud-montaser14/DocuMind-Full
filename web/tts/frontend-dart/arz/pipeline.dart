/// End-to-end pipeline: Egyptian Arabic text -> TTS phonemes.
///
/// Port of `code/arz_frontend/pipeline.py`. No diacritizer: the `arz` voice
/// predicts Egyptian vowels itself.
///
///     raw text
///       │  ArzNormalize.analyse   numbers, times, dates, Latin, abbreviations,
///       │                          symbols, elongation, particles -> clauses of units
///       ▼
///     units ──► display text
///       │  EspeakBridge           espeak-ng -v arz, one record per word (cached)
///       ▼
///     raw IPA per word
///       │  postprocess.prepareWord  markup, ˤ, Cː->CC, glide, ɑɑ
///       │  gender.apply            -ak/-ik, -t/-ti/-it, ʔinta/ʔinti from context
///       │  postprocess.finishWord  one long vowel, VːCC, CCC, initial ʔ, ʔʔ
///       │  sandhi                  ة construct -it, article elision, (CC#C)
///       │  postprocess.caireneStress
///       ▼
///     phonemes  (strict: only TTS tokens -- validateTtsTokens -- or an exception)
///
/// Only `latin="translit"` is ported (see `normalize.dart`): Latin words are
/// transliterated into Egyptian phones. The `drop` and `espeak` modes are not
/// ported.
library;

import '../assets.dart';
import '../espeak_bridge.dart';
import 'gender.dart';
import 'homographs.dart';
import 'lexicon.dart';
import 'normalize.dart' show Analysis, ArzNormalize, Unit, bare;
import 'postprocess.dart';
import 'sandhi.dart' as sandhi;
import 'vocab.dart';

// A final haraka on the suffix ك / ت is a gender cue that espeak mangles
// (بحبكِ bˈaħbki, كتبتِ katbˈati): it is read by the gender pass and
// stripped from what espeak sees.
final RegExp _suffixHaraka = RegExp(r'(?<=[كت])[َُِْ]$');
// espeak's article rule reads ال + one letter as "the letter X" (الى
// ʔilʔalif mɑʔsˤuːrɑ, الا ʔilˈalif, الة ʔiltaːʔ mɑrbuːtˤɑ): a word is never
// spelled, it is re-read with the hamza / final ي it lost.
final RegExp _letterNameIpa =
    RegExp(r'(?:^|ʔ|l)ˈ?alif$|mɑʔsˤˈuːrɑ|mamdˈuːda|mɑrbˈuːtˤ?ɑ');
final RegExp _bareAlef = RegExp(r'^((?:و|ف|ب|ك|ل)?(?:ال|لل)?)ا');

List<String> _respellings(String word) {
  /// Spellings to try for a word espeak spelled out, most likely first.
  final out = <String>[];
  final m = _bareAlef.firstMatch(word);
  if (m != null) {
    for (final h in ['آ', 'إ', 'أ']) {
      out.add(word.substring(0, m.end - 1) + h + word.substring(m.end));
    }
  }
  if (word.endsWith('ى')) {
    out.add('${word.substring(0, word.length - 1)}ي');
  }
  if (word.endsWith('ة')) {
    out.addAll([for (final x in [word, ...out]) '${x.substring(0, x.length - 1)}ه']);
  }
  return out;
}

final RegExp _articleHamza = RegExp(r'^(?:و|ف|ب|ك)?(?:ال|لل)[أإآ]');
final RegExp _articleVowel =
    RegExp(r'^(ʔ?[ie]l|(?:w[iuo]|fi|fa|bi|ka|li)l)(?=[aeiouɑ])');
// After these a perfect-looking word is a noun (فيه قطع, من غير شغل).
const Set<String> _nounBefore = {
  'فيه', 'فى', 'في', 'من', 'على', 'علي', 'عن', 'بعد', 'قبل', 'بدون', 'غير',
  'زي', 'مفيش', 'مافيش', 'ولا', 'أي', 'اي',
};
// A pronoun clitic ending the word: the stem's long vowel loses the stress.
final RegExp _cliticEnd = RegExp(
    r'(?:ها|هم|كم|نا|ني|لي|له|لها|لك|لكم|لهم|لنا|تك|تي|ته|ية|يه|يات|يين)$');
// Words after which a perfect + object cannot stand, only a possessed noun.
const Set<String> _possBefore = {
  'في', 'فى', 'من', 'على', 'علي', 'عن', 'مع', 'زي', 'زى', 'بعد', 'قبل',
  'غير', 'بدون', 'لحد', 'جنب', 'ورا', 'قدام', 'تحت', 'فوق', 'جوه', 'بين',
  'يا', 'وفي', 'ومن', 'وعلى', 'ومع', 'وزي', 'بخصوص', 'حسب',
};
const Set<String> _possAfter = {'ده', 'دي', 'دا', 'دول', 'دى', 'فين'};
final RegExp _finalYa = RegExp(r'ي[ً-ْ]*$');
// What the arz voice emits for Arabic letters (0 other symbols in 61k corpus
// phrases); anything else is a fallback reading.
final Set<String> _espeakArzChars = {...ttsChars, 'ː', 'ˤ', '.'};
const String _verbatim = '\uE0FD'; // legacy latin="espeak": an English word, kept as espeak wrote it

// The MSA future سـ on an imperfect (سيتم, ستتوقف, سنعمل): espeak reads it as
// part of the stem (siːtam). It is sa- + the verb, read in the MSA register:
// the prefix vowel a (sajatimm, satatawaqqaf) and ق as q.
final RegExp _future = RegExp(r'^س[يتنأ][\u0621-\u064A]{2,}$');
const Set<String> _msaHosts = {
  'يتم', 'تتم', 'يكون', 'تكون', 'نكون', 'أكون', 'يقوم', 'تقوم', 'نقوم',
  'أقوم', 'يصبح', 'تصبح', 'يعقد', 'تعقد', 'يبدأ', 'تبدأ', 'نبدأ', 'يستمر',
  'تستمر', 'يصل', 'تصل', 'نصل', 'يعلن', 'تعلن', 'نعلن', 'يشارك', 'تشارك',
  'يحصل', 'تحصل', 'يتوقف', 'تتوقف', 'يتمكن', 'تتمكن', 'نعمل', 'يعمل',
  'تعمل', 'أعمل', 'يرى', 'ترى', 'نرى', 'أرى', 'يعود', 'تعود', 'نعود',
  'أعود', 'يتحدث', 'تتحدث', 'يتناول', 'تتناول', 'يتعين', 'يجري', 'تجري',
  'يتابع', 'تتابع', 'نتابع', 'يستقبل', 'تستقبل', 'يشهد', 'تشهد', 'يقدم',
  'تقدم', 'نقدم', 'يعرض', 'تعرض', 'يطلق', 'تطلق', 'يفتتح', 'تفتتح',
  'يواجه', 'تواجه', 'يلتقي', 'تلتقي', 'يزور', 'تزور', 'يبحث', 'تبحث',
  'يناقش', 'تناقش', 'يتخذ', 'تتخذ', 'يتطلب', 'يسمح', 'تسمح', 'يدخل',
  'تدخل', 'يرتفع', 'ترتفع', 'ينخفض', 'تنخفض', 'يتأثر', 'تتأثر', 'يحدد',
  'تحدد', 'يضم', 'تضم', 'يغادر', 'تغادر', 'يصدر', 'تصدر', 'يتلقى', 'تتلقى',
};

bool _msaFuture(String w, Lexicon? lex) {
  /// True when w is the MSA future سـ + an imperfect (not ستات, سيارة).
  if (!_future.hasMatch(w)) return false;
  final host = w.substring(1);
  if (_msaHosts.contains(host)) return true;
  return lex != null &&
      (lex.tag(host) & (p3ms | p23 | p1s | ppl)) != 0 &&
      lex.tag(w) == 0 &&
      !lex.isAmbiguous(w);
}

String _futureIpa(String text, String hostIpa) {
  /// sa + the host in the MSA register (jitimm -> sajatimm).
  var w = hostIpa.replaceFirstMapped(
      RegExp(r'^([jtn])[ie]'), (m) => '${m[1]}a');
  final nGlottal = RegExp(r'ʔ+').allMatches(w.substring(1)).length;
  if (text.contains('ق') &&
      !RegExp(r'[أإآؤئء]').hasMatch(text.substring(2)) &&
      'ق'.allMatches(text).length == nGlottal) {
    w = w[0] + w.substring(1).replaceAll('ʔ', 'q');
  }
  return 'sa$w';
}

/// difflib.SequenceMatcher ratio (gestalt pattern matching): 2*M/T where M
/// is the number of matched characters in the recursive longest-matching
/// blocks. Junk/autojunk handling is omitted: the pipeline only compares
/// short IPA strings, where difflib's autojunk never triggers (n < 200).
double sequenceRatio(String a, String b) {
  if (a.isEmpty && b.isEmpty) return 1.0;
  if (a.isEmpty || b.isEmpty) return 0.0;
  var matched = 0;
  void recurse(int alo, int ahi, int blo, int bhi) {
    // Longest contiguous match of a[alo:ahi] in b[blo:bhi].
    var bestI = alo, bestJ = blo, bestSize = 0;
    final dp = List<int>.filled(bhi - blo + 1, 0);
    for (var i = alo; i < ahi; i++) {
      var prev = 0;
      for (var j = blo; j < bhi; j++) {
        final tmp = dp[j - blo + 1];
        if (a[i] == b[j]) {
          dp[j - blo + 1] = prev + 1;
          if (dp[j - blo + 1] > bestSize) {
            bestSize = dp[j - blo + 1];
            bestI = i - bestSize + 1;
            bestJ = j - bestSize + 1;
          }
        } else {
          dp[j - blo + 1] = 0;
        }
        prev = tmp;
      }
    }
    if (bestSize == 0) return;
    matched += bestSize;
    recurse(alo, bestI, blo, bestJ);
    recurse(bestI + bestSize, ahi, bestJ + bestSize, bhi);
  }

  recurse(0, a.length, 0, b.length);
  return 2.0 * matched / (a.length + b.length);
}

/// One lexicon / person job the context pass asks the voice to resolve.
class _Job {
  _Job({
    required this.u,
    required this.w,
    required this.t,
    required this.k,
    this.mn,
    required this.addr,
    this.form = false,
    this.cls = false,
    this.kDone = false,
  });

  final Unit u;
  final String w;
  final Target t;
  final bool k;
  String? mn;
  String? host;
  final String addr;
  final bool form;
  final bool cls;
  bool kDone;
  List<(String, String?)> cands = [];
  bool known = false;
  String? first;
}

/// Text -> IPA phonemes for Cairene Egyptian Arabic.
///
/// Args mirror the Python constructor, except `espeak_root` is replaced by
/// an [EspeakBridge] (Phase C's FFI binding, or [ProcessEspeakBridge] for
/// tests) and `latin` is fixed to `"translit"` (the only mode ported).
class EgyptianG2P {
  EgyptianG2P._({
    required this.bridge,
    required this.normalize,
    required this.genderTables,
    required this.homographTables,
    required this.sandhiTables,
    required this.lex,
    this.addressee = 'auto',
    this.elision = 'host',
    this.construct = true,
    this.epenthesis = false,
    this.strict = true,
  }) {
    if (addressee != 'auto' && addressee != 'm' && addressee != 'f') {
      throw ArgumentError('addressee must be auto, m or f, not $addressee');
    }
    if (elision != 'host' && elision != 'previous' && elision != 'off') {
      throw ArgumentError('elision must be host, previous or off, not $elision');
    }
  }

  /// Load every table + the lexicon, and verify the bridge serves the `arz`
  /// voice. The lexicon's live word sets (k_stem / t_noun / t_verb) are
  /// already merged into [GenderTables.load] via `lexdata.json`, which is
  /// generated from the same `words.tsv` the Python `use_word_sets` reads.
  static Future<EgyptianG2P> load(
    AssetLoader assets,
    EspeakBridge bridge, {
    String addressee = 'auto',
    String elision = 'host',
    bool construct = true,
    bool epenthesis = false,
    bool? strict,
  }) async {
    await bridge.verifyArzVoice();
    final normalize = await ArzNormalize.load(assets);
    final genderTables = await GenderTables.load(assets);
    final homographTables = await HomographTables.load(assets);
    final sandhiTables = await sandhi.SandhiTables.load(assets);
    final lex = await Lexicon.load(assets);
    return EgyptianG2P._(
      bridge: bridge,
      normalize: normalize,
      genderTables: genderTables,
      homographTables: homographTables,
      sandhiTables: sandhiTables,
      lex: lex,
      addressee: addressee,
      elision: elision,
      construct: construct,
      epenthesis: epenthesis,
      strict: strict ?? true,
    );
  }

  final EspeakBridge bridge;
  final ArzNormalize normalize;
  final GenderTables genderTables;
  final HomographTables homographTables;
  final sandhi.SandhiTables sandhiTables;
  final Lexicon lex;
  final String addressee;
  final String elision;
  final bool construct;
  final bool epenthesis;
  final bool strict;

  int latinDropped = 0;
  int latinTransliterated = 0;
  int unknownDropped = 0;
  final Map<String, String> _cache = {};

  // ── espeak, one record per word, cached ─────────────────────────────────
  Future<List<String>> _raw(List<String> texts) async {
    if (_cache.length > 1000000) _cache.clear();
    final todo = <String>[];
    for (final t in texts) {
      if (!_cache.containsKey(t) && !todo.contains(t)) todo.add(t);
    }
    if (todo.isNotEmpty) {
      final results = await bridge.phonemizeWords(todo);
      for (var i = 0; i < todo.length; i++) {
        _cache[todo[i]] = results[i];
      }
    }
    return [for (final t in texts) _cache[t]!];
  }

  (List<String>, Set<int>) _wordsOf(String raw) {
    /// One espeak line -> (prepared IPA words, indices espeak left unstressed).
    final out = <String>[];
    final unstressed = <int>{};
    for (final w in raw.split(RegExp(r'\s+'))) {
      if (w.isEmpty) continue;
      // (Python has a latin="espeak" branch here that keeps espeak's English
      // phonemes verbatim; that mode is not ported -- latin is translit.)
      final p = prepareWord(w);
      if (p.isEmpty) continue;
      if (stripMarkup(w).split('').toSet().difference(_espeakArzChars).isNotEmpty ||
          !p.split('').toSet().difference(ttsChars).isEmpty) {
        // espeak's fallback for an unknown character ("lˈetə" + its
        // hex code) or a voice switch: never let it through
        unknownDropped += 1;
        continue;
      }
      if (!w.contains('ˈ') && !w.contains('ˌ')) {
        // rare (the "wi" of espeak's number readings): stays unstressed
        unstressed.add(out.length);
      }
      out.add(p);
    }
    return (out, unstressed);
  }

  void _prepare(Analysis analysis) {
    /// espeak output of every unit -> prepared IPA words (+ the word fixes).
    for (final units in analysis.clauses) {
      for (final u in units) {
        if (u.fixed) {
          u.ipa = [for (final w in u.ipa) if (w.isNotEmpty) prepareWord(w)];
          u.unstressed = {
            for (var i = 0; i < u.ipa.length; i++)
              if (u.numeric && (u.ipa[i] == 'wi' || u.ipa[i] == 'wu')) i
          };
        } else {
          final (ipa, unstressed) = _wordsOf(u.raw);
          u.ipa = ipa;
          u.unstressed = unstressed;
          if (u.future && u.ipa.length == 1) {
            u.ipa = [_futureIpa(bare(u.text), u.ipa[0])];
          }
        }
        // final ي is -i even after an emphatic, where espeak writes
        // its backed allophone e (فاضي fɑːde -> fɑːdi)
        if (!u.fixed && u.ipa.length == 1 && _finalYa.hasMatch(u.text)) {
          u.ipa[0] = u.ipa[0].replaceAll(RegExp(r'e$'), 'i');
        }
        // the article before a hamza-initial host keeps the host's
        // glottal: الأول ʔilʔawwil (espeak: ilawwil)
        if (!u.fixed && u.ipa.length == 1 && _articleHamza.hasMatch(u.text)) {
          u.ipa[0] =
              _articleVowel.firstMatch(u.ipa[0]) == null
                  ? u.ipa[0]
                  : u.ipa[0].replaceFirstMapped(
                      _articleVowel, (m) => '${m[1]}ʔ');
        }
      }
    }
  }

  List<_Job> _context(List<Analysis> group, String addressee) {
    /// Context gender over one sentence (a group of analyses): the plan,
    /// then the readings it asks for, from the voice's lexicon (one batched
    /// espeak call over the whole batch) or the shape rules.
    final lex = this.lex;
    final units = <Unit>[];
    final seq = <(String, String, String?, int)>[];
    var ci = 0;
    for (final a in group) {
      for (final cl in a.clauses) {
        for (final u in cl) {
          final ok = !u.fixed && u.ipa.length == 1;
          seq.add((bare(u.text), u.text, ok ? u.ipa[0] : null, ci));
          units.add(u);
        }
        ci += 1;
      }
    }
    final sensePasses = [
      (List<(String, String, String?, int)> s) =>
          wordSenses(s, genderTables, lex),
      (List<(String, String, String?, int)> s) =>
          senses(s, homographTables, genderTables, lex),
    ];
    for (var si = 0; si < sensePasses.length; si++) {
      // si == 0: gender word senses; si == 1: homograph senses.
      final isHomograph = si == 1;
      for (final MapEntry(key: k, value: newIpa)
          in sensePasses[si](seq).entries) {
        if (newIpa.isNotEmpty && newIpa != seq[k].$3) {
          units[k].ipa = [newIpa];
          // a homograph read from its cues: no later form switch
          units[k].sense = isHomograph;
          seq[k] = (seq[k].$1, seq[k].$2, newIpa, seq[k].$4);
        }
      }
    }
    // مالك is maːlak "what's with you" (espeak: the name / owner maːlik),
    // except as the head of a construct (مالك الشقة)
    for (var k = 0; k < seq.length; k++) {
      final (w, raw, ipa, c) = seq[k];
      if (ipa != null &&
          (w == 'مالك' || w == 'ومالك' || w == 'فمالك' || w == 'مالكش') &&
          RegExp(r'maːlik(ʃ?)$').hasMatch(ipa)) {
        final nxt = k + 1 < seq.length && seq[k + 1].$4 == c ? seq[k + 1].$1 : '';
        if (!nxt.startsWith('ال')) {
          final newIpa = ipa.replaceAllMapped(
              RegExp(r'maːlik(ʃ?)$'), (m) => 'maːlak${m[1] ?? ''}');
          units[k].ipa = [newIpa];
          seq[k] = (w, raw, newIpa, c);
        }
      }
    }
    // verb + لي spelled like a 2fs (تقولي, قولي, تشيلي): in a sentence for a
    // masculine (or unmarked) addressee it is the masculine + dative 1s,
    // tiʔul-li (espeak reads the 2fs tiʔuːli). Single words keep espeak's.
    if (addressee != 'f' && seq.where((x) => x.$3 != null).length > 1) {
      for (var k = 0; k < seq.length; k++) {
        final (w, raw, ipa, c) = seq[k];
        if (ipa != null &&
            dativeLiHost(w, genderTables, lex) &&
            RegExp(r'[uiaɑ]ːli$').hasMatch(ipa)) {
          units[k].liHost = w.substring(0, w.length - 1);
        }
      }
    }
    // a perfect-looking word after فيه / a preposition is the noun (فيه قطع
    // في السلك ʔatʕ): its reading is the voice's for ال + the word, less
    // the article
    for (var k = 0; k < seq.length; k++) {
      final (w, raw, ipa, c) = seq[k];
      if (ipa == null ||
          k == 0 ||
          seq[k - 1].$4 != c ||
          !_nounBefore.contains(seq[k - 1].$1) ||
          units[k].sense) {
        continue;
      }
      final kind = (lex.isAmbiguous(w) || lex.shaddaOnly.contains(w))
          ? lex.defaultKind(w)
          : null;
      if (kind != null && kind.$1 == 'perf' && kind.$2 == '3ms' && w.length >= 3) {
        units[k].nounOf = 'ال$w';
      }
    }
    final targets = plan(seq, addressee, genderTables, lex);
    final jobs = <_Job>[];
    // a possessed noun that the voice reads as a verb + object (صاحبتك
    // ṣaħbitak "your friend", not ṣaːħibtak "I befriended you"; هديتك,
    // لعبتك): after a preposition / يا, or before a demonstrative, فين or an
    // adjective, a verb cannot stand -- read the noun row
    for (var k = 0; k < seq.length; k++) {
      final (w, raw, ipa, c) = seq[k];
      final mn = ipa != null ? _possessedNoun(seq, k, addressee) : null;
      if (mn != null) {
        units[k].nounPoss = true;
        jobs.add(_Job(
            u: units[k],
            w: w,
            t: Target(),
            k: false,
            mn: mn,
            addr: addressee,
            form: true,
            cls: true,
            kDone: true));
      }
    }
    for (var i = 0; i < units.length; i++) {
      final u = units[i];
      final t = targets[i];
      final (w, raw, ipa, _) = seq[i];
      if (ipa == null || u.nounPoss) continue;
      final kF = (addressee == 'f' &&
                  !raw.endsWith('كَ') &&
                  !kGenderWritten(w, genderTables, lex) ||
              raw.endsWith('كِ')) &&
          isKSuffix(w, genderTables);
      final sense = u.sense; // (no form switch after a homograph cue)
      if ((t.form == 'formI' || t.form == 'passive') &&
          t.person == null &&
          !sense) {
        final mn = lex.classAlternative(w, t.form!);
        if (mn != null) {
          jobs.add(_Job(
              u: u, w: w, t: t, k: kF, mn: mn, addr: addressee,
              form: true, cls: true));
          continue;
        }
      }
      if (t.form != null &&
          t.form != 'formI' &&
          t.form != 'passive' &&
          t.person == null &&
          !sense) {
        final persons = addressee == 'f' ? {'fs'} : {'ms'};
        String? mn;
        String? tense;
        if (t.form == 'perf') {
          for (final (r, fl) in lex.formRows(w)) {
            if (fl.any((f) =>
                f.tense == 'perf' &&
                f.person == '3ms' &&
                f.clitics.isEmpty)) {
              mn = r;
              break;
            }
          }
          tense = null;
        } else {
          tense = t.form == 'imp' ? 'imp' : 'impf';
          mn = lex.alternativeForm(
              w, tense, t.form == 'imp' ? persons : {'1s'});
          if (mn == null && t.form == 'imp' && lex.shaddaOnly.contains(w)) {
            for (final (r, fl) in lex.formRows(w)) {
              if (fl.any((f) =>
                  f.tense == 'imp' && persons.contains(f.person))) {
                mn = r;
                break;
              }
            }
          }
        }
        if (mn == null && t.form == 'imp' && addressee == 'f') {
          mn = lex.alternativeForm(w, tense!, {'ms'});
          if (mn == null && lex.shaddaOnly.contains(w)) {
            for (final (r, fl) in lex.formRows(w)) {
              if (fl.any(
                  (f) => f.tense == 'imp' && f.person == 'ms')) {
                mn = r;
                break;
              }
            }
          }
        }
        if (mn != null) {
          jobs.add(_Job(
              u: u,
              w: w,
              t: t,
              k: kF,
              mn: mn,
              addr: addressee,
              form: true,
              kDone: kF && (mn.endsWith('ki') || mn.endsWith('ik'))));
          continue;
        }
      }
      if (t.person != null || kF || t.inti) {
        jobs.add(_Job(u: u, w: w, t: t, k: kF, addr: addressee));
      }
    }
    return jobs;
  }

  String? _possessedNoun(
      List<(String, String, String?, int)> seq, int k, String addressee) {
    /// The noun + possessive row of an ambiguous spelling whose voice
    /// reading is a perfect verb, when the context rules the verb out.
    final lex = this.lex;
    final w = seq[k].$1;
    final kind = lex.isAmbiguous(w) ? lex.defaultKind(w) : null;
    if (kind == null || kind.$1 != 'perf' || kind.$2 == '2fs') {
      return null; // (عرفتي حاجة: the 2fs verb, not "my knowledge")
    }
    final nouns = [
      for (final (r, fl) in lex.formRows(w))
        if (fl.any((f) =>
            f.tense == 'noun' &&
            f.clitics.any((c) => c.startsWith('poss.'))))
          r
    ];
    if (nouns.isEmpty) return null;
    final c = seq[k].$4;
    final prev = k > 0 && seq[k - 1].$4 == c ? seq[k - 1].$1 : '';
    final nxt = k + 1 < seq.length && seq[k + 1].$4 == c ? seq[k + 1].$1 : '';
    // inside a relative clause (اللي عملته ده, اللي أنا ضفته) or after a
    // subject pronoun (إحنا فكرنا, إنتِ سرقتي) it is the verb
    final back = [
      for (var j = k - 3 < 0 ? 0 : k - 3; j < k; j++)
        if (seq[j].$4 == c) seq[j].$1
    ];
    if (pronPerson(prev, genderTables.sets) != null ||
        back.any((x) => relPronouns.contains(x))) {
      return null;
    }
    if (!(prev.isNotEmpty && _possBefore.contains(prev) ||
        _possAfter.contains(nxt) ||
        (RegExp(r'[ةه]$').hasMatch(nxt) &&
            !nxt.startsWith('ال') &&
            sandhi.isAdjective(nxt, sandhiTables, lex) &&
            verbPerson(nxt, lex) == null &&
            (lex.tag(nxt) & (nounTag | nposs)) == 0 &&
            !sandhiTables['partners'].contains(nxt) &&
            nxt != 'حاجة' &&
            nxt != 'حاجه'))) {
      return null; // (فكرتك حلوة, سمعته مميزة: a feminine predicate)
    }
    if (w.endsWith('ك') || w.endsWith('كش')) {
      final want = addressee == 'f' ? 'poss.2fs' : 'poss.2ms';
      final pick = [
        for (final (r, fl) in lex.formRows(w))
          if (fl.any((f) => f.clitics.contains(want))) r
      ];
      return pick.isNotEmpty ? pick[0] : null;
    }
    return nouns[0];
  }

  Future<void> _resolve(List<_Job> jobs) async {
    /// For each job asking for another person: the lexicon reading, of the
    /// lemma whose default reading is the one espeak actually said.
    final lex = this.lex;
    final need = <String>[];
    for (final j in jobs) {
      if (j.t.person == null || j.form) continue;
      final w = j.w;
      final cands = <(String, String?)>[(w, null)];
      if ((w[0] == 'و' || w[0] == 'ف') && w.length > 3 && !lex.isAmbiguous(w)) {
        cands.add((w.substring(1), w.substring(1)));
      }
      j.cands = cands;
      j.known = cands.any((c) => lex.isAmbiguous(c.$1));
      for (final (c, host) in cands) {
        need.addAll([
          for (final b in lex.bases(c)) '[[${spread(b)}]]',
        ]);
        if (host != null) need.add(c);
      }
    }
    for (final j in jobs) {
      if (!j.form) continue;
      final rows = lex.rows(j.w);
      if (rows.isNotEmpty) {
        j.first = '[[${spread(rows[0].$1)}]]';
        need.addAll([for (final (r, _) in rows) '[[${spread(r)}]]']);
      }
      if (j.mn != null) need.add('[[${spread(j.mn!)}]]');
    }
    final said = <String, String>{};
    if (need.isNotEmpty) {
      final raws = await _raw(need);
      for (var i = 0; i < need.length; i++) {
        said[need[i]] = raws[i];
      }
    }

    String plain(String x) {
      final parts = x.trim().split(RegExp(r'\s+'));
      if (x.isEmpty || parts.isEmpty || parts[0].isEmpty) return '';
      return prepareWord(parts[0]);
    }

    bool close(String a, String b) => sequenceRatio(a, b) >= 0.75;

    for (final j in jobs) {
      // a homograph job: only when the voice's default reading is the
      // lexicon's first row (not a reading of another spelling)
      if (j.cls) {
        if (j.mn != null &&
            plain(said['[[${spread(j.mn!)}]]'] ?? '') == j.u.ipa[0]) {
          j.mn = null; // espeak already says that reading
          continue;
        }
      }
      if (j.form) {
        final rows = lex.rows(j.w);
        // (the voice's own row, "voice:default" alone, is no paradigm form)
        final near = [
          for (final (r, f) in rows)
            if (f.trim() != 'voice:default' &&
                close(plain(said['[[${spread(r)}]]'] ?? ''), j.u.ipa[0]))
              r
        ];
        if (j.t.form == 'perf') {
          // the noun -> verb switch only: espeak said none of the verb rows
          if (near.isNotEmpty) j.mn = null;
        } else if (!lex.shaddaOnly.contains(j.w) &&
            near.isNotEmpty &&
            !near.contains(rows[0].$1) &&
            !(lex.voiceIsOther(j.w) &&
                rows.length > 1 &&
                near.contains(rows[1].$1))) {
          j.mn = null; // espeak said another row's word
        } else if (!lex.shaddaOnly.contains(j.w) &&
            near.isEmpty &&
            !(j.t.form == 'imp' && j.w.endsWith('ني'))) {
          j.mn = null; // espeak said a noun: only a verb-only form (علمني) switches
        }
      }
    }
    for (final j in jobs) {
      if (j.cands.isEmpty) continue;
      final t = j.t;
      final kF = j.k;
      for (final (spelling, host) in j.cands) {
        if (!lex.isAmbiguous(spelling)) continue;
        var def = j.u.ipa[0];
        if (host != null) {
          final h = plain(said[host] ?? '');
          if (!(h.isNotEmpty && def.endsWith(h) && def.length > h.length)) {
            continue;
          }
          def = h;
        }
        final bs = lex.bases(spelling);
        if (bs.isEmpty) continue;
        // the reading espeak said, else the closest one (سلمت: espeak
        // sallamt, the rows silimt / sallimt); none close: the rows are
        // of another word (وصلت weselt vs the Form II وصّلت)
        String base = bs[0];
        var best = -1.0;
        for (final b in bs) {
          final r = sequenceRatio(
              plain(said['[[${spread(b)}]]'] ?? ''), def);
          if (r > best) {
            best = r;
            base = b;
          }
        }
        if (!close(plain(said['[[${spread(base)}]]'] ?? ''), def)) {
          j.known = false;
          continue;
        }
        if (t.form1) {
          // the intransitive Form I (الهدوم نشفت): its 1s row is the base
          base = lex.classBase(spelling, '#I') ?? base;
        }
        final mn = lex.alternative(spelling,
            person: t.person, addressee: kF ? 'f' : null, base: base);
        if (mn != null) {
          j.mn = mn;
          j.host = host;
          j.kDone = kF &&
              lex.alternative(spelling, person: t.person, base: base) != mn;
          break;
        }
      }
    }
  }

  Future<void> _nounsOf(List<List<Analysis>> groups) async {
    /// Units marked noun_of: the voice's reading of ال + the word, without
    /// the article (ʔilʔatʕ -> ʔatʕ, ʔiddars -> dars).
    final us = [
      for (final g in groups)
        for (final a in g)
          for (final cl in a.clauses)
            for (final u in cl)
              if (u.nounOf.isNotEmpty) u
    ];
    if (us.isEmpty) return;
    final raws = await _raw([for (final u in us) u.nounOf]);
    for (var i = 0; i < us.length; i++) {
      final u = us[i];
      final r = raws[i];
      final parts = r.trim().split(RegExp(r'\s+'));
      final h = parts.isNotEmpty && parts[0].isNotEmpty
          ? prepareWord(parts[0])
          : '';
      final m = RegExp(r"^ʔ?[ie](?:l(?=ʔ|[^aeiouɑ])|([^aeiouɑː])(?=\1))")
          .firstMatch(h);
      if (m != null && h.length > m.end + 1) {
        u.ipa = [h.substring(m.end)]; // ʔilʔatʕ -> ʔatʕ, ʔiʃʃuɣl -> ʃuɣl
      }
    }
  }

  Future<void> _dativeLi(List<List<Analysis>> groups) async {
    /// Units marked li_host: espeak's reading of the host + li.
    final us = [
      for (final g in groups)
        for (final a in g)
          for (final cl in a.clauses)
            for (final u in cl)
              if (u.liHost.isNotEmpty) u
    ];
    if (us.isEmpty) return;
    final raws = await _raw([for (final u in us) u.liHost]);
    for (var i = 0; i < us.length; i++) {
      final u = us[i];
      final r = raws[i];
      final parts = r.trim().split(RegExp(r'\s+'));
      final h = parts.isNotEmpty && parts[0].isNotEmpty
          ? prepareWord(parts[0])
          : '';
      if (h.isNotEmpty && h.endsWith('l')) {
        u.ipa = ['$h' 'li']; // tiʔuːl + li -> tiʔulli (VːCC shortens)
      }
    }
  }

  Future<void> _applyJobs(List<_Job> jobs) async {
    final keys = <String>[];
    for (final j in jobs) {
      if (j.mn != null) {
        keys.add('[[${spread(j.mn!)}]]');
        if (j.host != null) keys.add(j.host!);
      }
    }
    final raws = <String, String>{};
    if (keys.isNotEmpty) {
      final out = await _raw(keys);
      for (var i = 0; i < keys.length; i++) {
        raws[keys[i]] = out[i];
      }
    }
    for (final j in jobs) {
      final u = j.u;
      final w = j.w;
      final t = j.t;
      var ipa = u.ipa[0];
      var doneK = false;
      if (j.mn != null) {
        final rawAlt = raws['[[${spread(j.mn!)}]]'];
        var alt = '';
        if (rawAlt != null) {
          final parts = rawAlt.trim().split(RegExp(r'\s+'));
          if (parts.isNotEmpty && parts[0].isNotEmpty) {
            alt = prepareWord(parts[0]);
          }
        }
        if (alt.isNotEmpty && j.host != null) {
          final rawHost = raws[j.host!];
          var host = '';
          if (rawHost != null) {
            final parts = rawHost.trim().split(RegExp(r'\s+'));
            if (parts.isNotEmpty && parts[0].isNotEmpty) {
              host = prepareWord(parts[0]);
            }
          }
          final full = ipa;
          if (host.isNotEmpty &&
              full.endsWith(host) &&
              full.length > host.length) {
            alt = full.substring(0, full.length - host.length) + alt;
          } else {
            alt = '';
          }
        }
        if (alt.isNotEmpty) {
          ipa = alt;
          doneK = j.kDone;
        }
      } else if (t.person != null && !j.known) {
        // a spelling the lexicon does not list: the shape rules
        if (t.person == '3fs' &&
            (tPerfect(w, ipa, genderTables, third: true) ||
                !w.endsWith('ت'))) {
          ipa = thirdF(ipa);
        } else if (t.person == '2fs' &&
            w.endsWith('ت') &&
            tPerfect(w, ipa, genderTables)) {
          ipa = femT(ipa);
        }
      }
      if (t.inti) ipa = femInta(ipa);
      if (j.k && !doneK) {
        // an emphatic right before the ك lowers the i too (v4 spread)
        ipa = femK(ipa,
            lowered: RegExp(r'[صضطظ]كش?$').hasMatch(w));
      }
      u.ipa = [ipa];
    }
  }

  String _finish(Analysis analysis, String rawText) {
    final clauses = analysis.clauses;
    final out = <String>[];
    for (final units in clauses) {
      for (final u in units) {
        u.ipa = [
          for (final w in u.ipa)
            w.startsWith(_verbatim)
                ? w
                : finishWord(w,
                    repairClusters: !u.hand, keepVcc: u.loan)
        ];
      }
      final kept = [for (final u in units) if (u.ipa.isNotEmpty) u];
      sandhi.numerals(kept, sandhiTables);
      sandhi.walla(kept, sandhiTables);
      if (construct) sandhi.constructState(kept, sandhiTables, lex);
      if (elision != 'off') sandhi.elideArticle(kept, placement: elision);
      if (epenthesis) sandhi.epenthesis(kept);
      for (final u in kept) {
        for (var i = 0; i < u.ipa.length; i++) {
          final w = u.ipa[i];
          if (w.isEmpty) continue;
          if (w.startsWith(_verbatim)) {
            out.add(w.substring(1));
          } else if (u.unstressed.contains(i)) {
            out.add(w);
          } else {
            var st = w.contains('ˈ') ? w : caireneStress(w);
            if (!u.hand && _cliticEnd.hasMatch(bare(u.text))) {
              st = shortenUnstressed(st); // شافتها, قابلتهم: the stem's Vː
            }
            out.add(st);
          }
        }
      }
    }
    final ph = out.join(' ');
    if (strict) {
      validateTtsTokens(ph, rawText);
    } else {
      validateVocab(ph, rawText);
    }
    return ph;
  }

  Future<List<List<(String, String)>>> _run(List<List<String>> groups,
      String? addressee, [List<String>? texts]) async {
    /// groups: list of lists of raw texts; the texts of one group share
    /// their context (one sentence split into phrases).
    if (addressee != null &&
        addressee != 'auto' &&
        addressee != 'm' &&
        addressee != 'f') {
      throw ArgumentError('addressee must be auto, m or f, not $addressee');
    }
    groups = [
      for (final g in groups) [for (final t in g) t]
    ];
    final analyses = [
      for (final g in groups) [for (final t in g) normalize.analyse(t)]
    ];
    final keys = <String>[];
    for (final g in analyses) {
      for (final a in g) {
        latinDropped += a.stats['latin_dropped'] ?? 0;
        latinTransliterated += a.stats['latin_transliterated'] ?? 0;
        for (final units in a.clauses) {
          for (final u in units) {
            if (!u.fixed) {
              // a vowel on the suffix ك / ت is a gender / person cue
              // (read by the context pass); espeak gets the word
              // without its harakat (كتبْتُ would be katbit)
              u.raw = _suffixHaraka.hasMatch(u.text) ? bare(u.text) : u.text;
              u.future = _msaFuture(bare(u.raw), lex);
              if (u.future) u.raw = u.raw.substring(1); // espeak reads the host verb
              keys.add(u.raw);
            }
          }
        }
      }
    }
    var raws = await _raw(keys);
    final spelled = {
      for (var i = 0; i < keys.length; i++)
        if (keys[i].length > 1 &&
            raws[i]
                .split(RegExp(r'\s+'))
                .any((w) => _letterNameIpa.hasMatch(w)))
          keys[i]
    };
    if (spelled.isNotEmpty) {
      final fixed = <String, String>{};
      for (final k in spelled) {
        for (final alt in _respellings(k)) {
          final r = (await _raw([alt]))[0];
          if (!r
              .split(RegExp(r'\s+'))
              .any((w) => _letterNameIpa.hasMatch(w))) {
            fixed[k] = r;
            break;
          }
        }
      }
      raws = [for (var i = 0; i < keys.length; i++) fixed[keys[i]] ?? raws[i]];
    }
    var ri = 0;
    for (final g in analyses) {
      for (final a in g) {
        for (final units in a.clauses) {
          for (final u in units) {
            if (!u.fixed) u.raw = raws[ri++];
          }
        }
        _prepare(a);
      }
    }
    final jobs = <_Job>[];
    for (var gi = 0; gi < analyses.length; gi++) {
      final g = analyses[gi];
      final phrases = groups[gi];
      var addr = addressee ?? this.addressee;
      if (addr == 'auto') {
        final full = texts != null && texts[gi].isNotEmpty
            ? texts[gi]
            : phrases.join(' ، ');
        addr = detectAddressee(full, genderTables, lex) ?? 'm';
      }
      jobs.addAll(_context(g, addr));
    }
    await _dativeLi(analyses);
    await _nounsOf(analyses);
    await _resolve(jobs);
    await _applyJobs(jobs);
    return [
      for (var gi = 0; gi < analyses.length; gi++)
        [
          for (var i = 0; i < analyses[gi].length; i++)
            (analyses[gi][i].display, _finish(analyses[gi][i], groups[gi][i]))
        ]
    ];
  }

  /// Full pipeline for one text. Returns (display_text, phonemes).
  Future<(String, String)> process(String rawText,
      {String? addressee}) async {
    return (await processBatch([rawText], addressee: addressee))[0];
  }

  /// Full pipeline for many texts (one batched espeak call for all the
  /// words not seen before). Each text is its own context. [addressee]
  /// overrides the instance setting for this call: `"auto"`, `"m"` or `"f"`.
  Future<List<(String, String)>> processBatch(List<String> rawTexts,
      {String? addressee}) async {
    final out = await _run(
        [for (final t in rawTexts) [t]], addressee);
    return [for (final r in out) r[0]];
  }

  /// The phrases of ONE sentence (split at its pauses by the caller):
  /// each is phonemized on its own (sandhi stops at the pause), but they
  /// share their context -- the addressee and the subject of a verb carry
  /// over (يا مريم، نفسك ... / مامتي، لما رجعت ...). Returns
  /// [(display_text, phonemes)] per phrase. [text]: the sentence as
  /// written (its punctuation -- a ؟ -- weighs the addressee cues);
  /// default: the phrases joined with commas.
  Future<List<(String, String)>> processPhrases(List<String> phrases,
      {String? addressee, String? text}) async {
    if (phrases.isEmpty) return [];
    return (await _run([List.of(phrases)], addressee, [text ?? '']))[0];
  }

  /// Many sentences at once, each a list of phrases (processPhrases
  /// over a batch, one espeak call); [texts]: each sentence as written.
  Future<List<List<(String, String)>>> processSentences(
      List<List<String>> groups,
      {String? addressee,
      List<String>? texts}) async {
    return _run([for (final g in groups) List.of(g)], addressee, texts);
  }

  /// Convenience: return just the phonemes.
  Future<String> call(String rawText, {String? addressee}) async {
    return (await process(rawText, addressee: addressee)).$2;
  }

  String summary() => 'Latin: translit (transliterated $latinTransliterated, '
      'dropped $latinDropped) | unknown espeak words dropped: $unknownDropped | '
      'addressee: $addressee | diacritizer: off (arz voice predicts vowels)';
}

/// Convenience: normalize -> phonemize -> post-process for one text.
/// (Creates a fresh pipeline per call; prefer [EgyptianG2P.load] + reuse.)
Future<String> textToPhonemes(String text, AssetLoader assets,
    EspeakBridge bridge) async {
  final g2p = await EgyptianG2P.load(assets, bridge);
  return g2p(text);
}
