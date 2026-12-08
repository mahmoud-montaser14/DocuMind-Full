/// Word-level IPA post-processing: espeak `arz` output -> Cairene surface form.
/// Direct port of `code/arz_frontend/postprocess.py`.
library;

const String _v = 'aeiouɑ';
final Set<String> _vSet = _v.split('').toSet();
const Set<String> _marks = {'ˈ', 'ˌ', 'ː', 'ˤ'};

final RegExp _langMark = RegExp(r'\((?:en|arz|[a-z-]{2,8})\)');
const Map<String, String?> _strip = {
  'ˤ': null, '̪': null, '(': null, ')': null, '[': null, ']': null,
  '{': null, '}': null, '.': null, 'ˈ': null, 'ˌ': null, '˞': null,
  '̃': null, 'ʰ': null, 'ʲ': null, 'ʷ': null,
};

const Map<String, String> _stray = {
  'aɪ': 'aj', 'eɪ': 'eː', 'oʊ': 'oː', 'əʊ': 'oː', 'aʊ': 'aw', 'ɔɪ': 'oj', 'ɪə': 'ija',
  'ə': 'a', 'ɐ': 'a', 'æ': 'a', 'ʌ': 'a', 'ɜ': 'e', 'ɛ': 'e', 'ɪ': 'i',
  'ɨ': 'i', 'ʊ': 'u', 'ɔ': 'o', 'ɒ': 'o', 'ø': 'e', 'œ': 'e', 'y': 'i',
  'ɚ': 'ar', 'ᵻ': 'i', 'ᵊ': '', 'θ': 's', 'ð': 'z', 'ŋ': 'nɡ', 'ɹ': 'r',
  'ɾ': 'r', 'ɻ': 'r', 'ʁ': 'ɣ', 'χ': 'x', 'ɫ': 'l', 'ʤ': 'dʒ', 'ʧ': 'tʃ',
  'ç': 'ʃ', 'c': 'k', 'g': 'ɡ', 'ɟ': 'ɡ', 'ʝ': 'j', 'ɲ': 'nj', 'ʎ': 'lj',
  'ɕ': 'ʃ', 'ʂ': 'ʃ', 'ʐ': 'ʒ', 'ɖ': 'd', 'ʈ': 't', 'β': 'b', 'ɸ': 'f',
  'ʋ': 'w', 'ɥ': 'w', 'ɰ': 'w', 'ʦ': 'ts', 'ʣ': 'dz', 'ʨ': 'tʃ', 'ʥ': 'dʒ',
  'ɯ': 'u', 'ɤ': 'o', 'ʡ': 'ʔ', 'ɦ': 'h', 'ɧ': 'ʃ', 'ɱ': 'm', 'ɴ': 'n',
  'ɳ': 'n', 'ɽ': 'r', 'ʀ': 'r', 'ᵝ': '',
};
final RegExp _strayRe = RegExp(
  (_stray.keys.map(RegExp.escape).toList()..sort((a, b) => b.length - a.length)).join('|'),
);
final RegExp _geminate = RegExp('([^${_v}ː])ː');
final RegExp _triple = RegExp('([^${_v}ː])\\1\\1+');
final RegExp _procliticHiatus = RegExp('^([wblf]i|wu)(?=[${_v}])');
final RegExp _glide = RegExp('(?<=[^${_v}ːj])iː?(?=[${_v}])');
final RegExp _doubleVowel = RegExp('([${_v}])ː?\\1ː?');
final RegExp _backPair = RegExp('(?:ɑː?aː?|aː?ɑː?)');

final RegExp _long = RegExp('([${_v}])ː');
final RegExp _initialVowel = RegExp('^(?=[${_v}])');
final RegExp _procliticGlottal = RegExp(r'^((?:li|wi|wu|bi|fi|ha|ʕa|ka)ʔ)ʔ');

String _translate(String s, Map<String, String?> table) {
  final buf = StringBuffer();
  for (final ch in s.split('')) {
    if (table.containsKey(ch)) {
      final repl = table[ch];
      if (repl != null) buf.write(repl);
    } else {
      buf.write(ch);
    }
  }
  return buf.toString();
}

/// Step 1 on a whole espeak line (may contain spaces).
String stripMarkup(String ph) => _translate(ph.replaceAll(_langMark, ''), _strip);

/// Steps 1-6: one espeak word -> a canonical, inventory-only word.
String prepareWord(String w) {
  w = stripMarkup(w);
  w = w.replaceAllMapped(_geminate, (m) => '${m[1]}${m[1]}');
  w = w.replaceAllMapped(_strayRe, (m) => _stray[m.group(0)]!);
  w = w.replaceAllMapped(_geminate, (m) => '${m[1]}${m[1]}');
  w = w.replaceAll('ːː', 'ː');
  w = w.replaceAllMapped(_triple, (m) => '${m[1]}${m[1]}');
  w = w.replaceAllMapped(_procliticHiatus, (m) => '${m[1]}ʔ');
  w = w.replaceAllMapped(_glide, (_) => 'j');
  w = w.replaceAllMapped(_backPair, (_) => 'ɑː');
  w = w.replaceAllMapped(_doubleVowel, (m) => '${m[1]}ː');
  return w;
}

/// Step 7: keep only the last long vowel of a word; shorten the others.
String oneLongVowel(String w) {
  final longs = _long.allMatches(w).toList();
  if (longs.length < 2) return w;
  final out = StringBuffer();
  var last = 0;
  for (final m in longs.sublist(0, longs.length - 1)) {
    out.write(w.substring(last, m.start + 1));
    last = m.end;
  }
  out.write(w.substring(last));
  return out.toString();
}

bool _isCons(String ch) => !_vSet.contains(ch) && !_marks.contains(ch);

/// Step 8: a long vowel before two consonants shortens.
String shortenVcc(String w) {
  final out = StringBuffer();
  var i = 0;
  final n = w.length;
  while (i < n) {
    final ch = w[i];
    if (_vSet.contains(ch) && i + 1 < n && w[i + 1] == 'ː') {
      final rest = w.substring(i + 2);
      var j = 0;
      final cons = <String>[];
      while (j < rest.length && _isCons(rest[j])) {
        cons.add(rest[j]);
        j += 1;
      }
      if (cons.length >= 2) {
        if (j == rest.length && cons.length == 2 && cons[0] == cons[1]) {
          out.write(ch + 'ː' + cons[0]);
          i = n;
          continue;
        }
        if ((ch == 'e' || ch == 'o') && cons[0] != cons[1]) {
          out.write(ch + 'ː');
          i += 2;
          continue;
        }
        out.write(ch);
        i += 2;
        continue;
      }
    }
    out.write(ch);
    i += 1;
  }
  return out.toString();
}

/// Step 9: no CCC inside a word.
String breakCcc(String w) {
  final run = <int>[];
  for (var k = 0; k < w.length; k++) {
    final ch = w[k];
    if (_marks.contains(ch)) continue;
    if (_vSet.contains(ch)) {
      run.clear();
      continue;
    }
    run.add(k);
    if (run.length == 3) {
      final rest = w.substring(run[2]);
      final v = rest.startsWith('hu') || rest.startsWith('kum')
          ? 'u'
          : rest.startsWith('ha')
              ? 'a'
              : 'i';
      return breakCcc(w.substring(0, run[2]) + v + w.substring(run[2]));
    }
  }
  return w;
}

/// Step 10: every vowel-initial word carries a glottal onset.
String initialGlottal(String w) => w.replaceAllMapped(_initialVowel, (_) => 'ʔ');

/// Step 11: ب/ل/و/ف before a hamza-initial host keeps one glottal.
String procliticGlottal(String w) =>
    w.replaceAllMapped(_procliticGlottal, (m) => m[1]!);

/// Steps 7-11.
String finishWord(String w, {bool repairClusters = true, bool keepVcc = false}) {
  w = oneLongVowel(w);
  if (!keepVcc) w = shortenVcc(w);
  if (repairClusters) w = breakCcc(w);
  w = initialGlottal(w);
  w = procliticGlottal(w);
  return w;
}

/// A long vowel outside the stressed syllable is short in Cairene.
String shortenUnstressed(String w) {
  final out = StringBuffer();
  var stressed = false;
  var i = 0;
  while (i < w.length) {
    final ch = w[i];
    if (ch == 'ˈ') {
      stressed = true;
    } else if (_vSet.contains(ch)) {
      if (i + 1 < w.length && w[i + 1] == 'ː') {
        out.write(ch + (stressed ? 'ː' : ''));
        stressed = false;
        i += 2;
        continue;
      }
      stressed = false;
    }
    out.write(ch);
    i += 1;
  }
  return out.toString();
}

final RegExp _sylVowel = RegExp('[${_v}]ː?');

/// Place one primary stress by the Cairene rule (espeak's stressRule 16).
String caireneStress(String word) {
  final w = word.replaceAll('ˈ', '').replaceAll('ˌ', '');
  final nuclei = _sylVowel.allMatches(w).toList();
  final n = nuclei.length;
  if (n == 0) return w;

  int consAfter(int i) {
    final end = i + 1 < n ? nuclei[i + 1].start : w.length;
    var count = 0;
    for (var k = nuclei[i].end; k < end; k++) {
      if (!_marks.contains(w[k])) count++;
    }
    return count;
  }

  int weight(int i) {
    var wt = nuclei[i].group(0)!.endsWith('ː') ? 1 : 0;
    final c = consAfter(i);
    if (c >= 2 || (c == 1 && i == n - 1)) wt += 1;
    return wt;
  }

  final last = n - 1;
  int k;
  if (n == 1) {
    k = 0;
  } else if ((nuclei[last].group(0)!.endsWith('ː') && consAfter(last) >= 1) ||
      consAfter(last) >= 2) {
    k = last;
  } else if (weight(last - 1) >= 1) {
    k = last - 1;
  } else {
    var ref = -1;
    for (var i = last - 2; i >= 0; i--) {
      if (weight(i) >= 1) {
        ref = i;
        break;
      }
    }
    k = (last - 1 - ref - 1) % 2 == 0 ? last - 1 : last - 2;
  }
  final pos = nuclei[k].start;
  return w.substring(0, pos) + 'ˈ' + w.substring(pos);
}
