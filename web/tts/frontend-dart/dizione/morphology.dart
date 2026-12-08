/// Words the dictionary lacks but can be built from words it has.
/// Port of `code/dizione/morphology.py`.
///
/// Plurals, possessives, -ed, -ing, -ly and other regular endings, a few
/// prefixes, compounds of two dictionary words and British spellings. The
/// stem's pronunciation comes from the dictionary; the ending is added by
/// rule, with the adjustments English makes at the seam (the flap of
/// "waited", the r of "starring", the voicing of "dogs" against "cats").
library;

import 'symbols.dart';

final RegExp _shortStem =
    RegExp(r'(?:^|[^aeiou])[aeiou](?:[bcdfgklmnprstvz]|th)$');
const Set<String> _sibilant = {'s', 'z', 'ʃ', 'ʒ', 'tʃ', 'dʒ'};
const Set<String> _voiceless = {'p', 't', 'k', 'f', 'θ', 'ʔ'};
const Map<String, String> _split = {
  'ɑːɹ': 'ɑː',
  'ɔːɹ': 'ɔː',
  'oːɹ': 'oː',
  'ɪɹ': 'ɪ',
  'ɛɹ': 'ɛ',
};
const Set<String> _rhotic = {'ɚ', 'ɜː', 'aɪɚ', 'ʊɹ'};
final Set<String> _consonantLetters =
    'bcdfghjklmnpqrstvwxz'.split('').toSet();

List<(String, int)> _p(List<String> phones) =>
    [for (final p in phones) (p, 0)];

// Endings that leave the stem's stress alone: spelling, phones.
final List<(String, List<(String, int)>)> _endings = [
  ('fully', _p(['f', 'əl', 'i'])),
  ('lessly', _p(['l', 'ə', 's', 'l', 'i'])),
  ('ness', _p(['n', 'ə', 's'])),
  ('less', _p(['l', 'ə', 's'])),
  ('ments', _p(['m', 'ə', 'n', 't', 's'])),
  ('ment', _p(['m', 'ə', 'n', 't'])),
  ('ful', _p(['f', 'əl'])),
  ('ship', [('ʃ', 0), ('ɪ', 2), ('p', 0)]),
  ('hood', [('h', 0), ('ʊ', 2), ('d', 0)]),
  ('like', [('l', 0), ('aɪ', 2), ('k', 0)]),
  ('dom', _p(['d', 'ə', 'm'])),
  ('ish', _p(['ɪ', 'ʃ'])),
  ('able', _p(['ə', 'b', 'əl'])),
  ('ism', _p(['ɪ', 'z', 'ə', 'm'])),
  ('ist', _p(['ɪ', 's', 't'])),
  ('wards', _p(['w', 'ɚ', 'd', 'z'])),
  ('ward', _p(['w', 'ɚ', 'd'])),
  ('age', _p(['ɪ', 'dʒ'])),
  ('ers', _p(['ɚ', 'z'])),
  ('er', _p(['ɚ'])),
  ('est', _p(['ɪ', 's', 't'])),
  ('y', _p(['i'])),
];
// Prefix spelling -> (form before a stem stressed on its first syllable, form otherwise).
final List<(String, (List<(String, int)>, List<(String, int)>))> _prefixes = [
  ('under', (([('ʌ', 2), ('n', 0), ('d', 0), ('ɚ', 0)]), ([('ʌ', 2), ('n', 0), ('d', 0), ('ɚ', 0)]))),
  ('over', (([('oʊ', 2), ('v', 0), ('ɚ', 0)]), ([('oʊ', 2), ('v', 0), ('ɚ', 0)]))),
  ('anti', (([('æ', 2), ('n', 0), ('t', 0), ('i', 0)]), ([('æ', 2), ('n', 0), ('t', 0), ('i', 0)]))),
  ('semi', (([('s', 0), ('ɛ', 2), ('m', 0), ('i', 0)]), ([('s', 0), ('ɛ', 2), ('m', 0), ('i', 0)]))),
  ('non', (([('n', 0), ('ɑː', 2), ('n', 0)]), ([('n', 0), ('ɑː', 2), ('n', 0)]))),
  ('out', (([('aʊ', 2), ('t', 0)]), ([('aʊ', 2), ('t', 0)]))),
  ('dis', (_p(['d', 'ɪ', 's']), [('d', 0), ('ɪ', 2), ('s', 0)])),
  ('mis', (_p(['m', 'ɪ', 's']), [('m', 0), ('ɪ', 2), ('s', 0)])),
  ('un', (_p(['ʌ', 'n']), [('ʌ', 2), ('n', 0)])),
  ('in', (_p(['ɪ', 'n']), [('ɪ', 2), ('n', 0)])),
  ('re', (_p(['ɹ', 'ᵻ']), [('ɹ', 0), ('iː', 2)])),
  ('pre', (([('p', 0), ('ɹ', 0), ('iː', 2)]), ([('p', 0), ('ɹ', 0), ('iː', 2)]))),
];
const List<(String, String)> _british = [
  ('isation', 'ization'),
  ('ising', 'izing'),
  ('ised', 'ized'),
  ('ises', 'izes'),
  ('ise', 'ize'),
  ('yse', 'yze'),
  ('our', 'or'),
  ('ourable', 'orable'),
  ('ours', 'ors'),
  ('oured', 'ored'),
  ('ouring', 'oring'),
  ('tre', 'ter'),
  ('tres', 'ters'),
  ('bre', 'ber'),
  ('ence', 'ense'),
  ('ogue', 'og'),
  ('mme', 'm'),
  ('lled', 'led'),
  ('lling', 'ling'),
  ('ller', 'ler'),
  ('oul', 'ol'),
  ('ae', 'e'),
  ('enqui', 'inqui'),
];

/// Stem + ending, adjusted at the seam.
List<(String, int)> joinPhones(
    List<(String, int)> stem, List<(String, int)> ending) {
  stem = List.of(stem);
  if (stem.isEmpty || ending.isEmpty) return [...stem, ...ending];
  final (last, stress) = stem.last;
  final (first, firstStress) = ending[0];
  if (dVowelSet.contains(first)) {
    if (_split.containsKey(last)) {
      stem[stem.length - 1] = (_split[last]!, stress);
      stem.add(('ɹ', 0)); // star + ing
    } else if (_rhotic.contains(last)) {
      stem.add(('ɹ', 0)); // wander + ing, sure + er
    } else if (last == 't' &&
        stem.length > 1 &&
        (dVowelSet.contains(stem[stem.length - 2].$1) ||
            stem[stem.length - 2].$1 == 'ɹ') &&
        firstStress == 0 &&
        !(first == 'ə' && ending.length > 1 && ending[1].$1 == 'n')) {
      stem[stem.length - 1] = ('ɾ', 0); // wait + ed
    } else if (last == 'i') {
      stem[stem.length - 1] =
          first != 'ɪ' ? ('ɪ', stress) : ('i', stress); // storm·y + er; carry + ing
    }
  } else if (last == 'i' && ['n', 'l', 'f', 'm'].contains(first)) {
    stem[stem.length - 1] = ('ɪ', stress); // happi + ness, happi + ly
  } else if (last == 'n' && ['k', 'ɡ'].contains(first)) {
    stem[stem.length - 1] = ('ŋ', 0);
  }
  return [...stem, ...ending];
}

List<(String, int)> plural(List<(String, int)> stem) {
  final last = stem.last.$1;
  return joinPhones(
      stem,
      _sibilant.contains(last)
          ? _p(['ᵻ', 'z'])
          : _voiceless.contains(last)
              ? _p(['s'])
              : _p(['z']));
}

List<(String, int)> past(List<(String, int)> stem) {
  final last = stem.last.$1;
  if (last == 't' || last == 'd' || last == 'ɾ') {
    return joinPhones(stem, _p(['ᵻ', 'd']));
  }
  return joinPhones(
      stem,
      _voiceless.contains(last) || ['s', 'ʃ', 'tʃ'].contains(last)
          ? _p(['t'])
          : _p(['d']));
}

List<(String, int)> adverb(List<(String, int)> stem) {
  final last = stem.last.$1;
  return joinPhones(
      stem, ['əl', 'l'].contains(last) ? _p(['i']) : _p(['l', 'i']));
}

List<String> _stems(String body) {
  /// Spellings the stem may have had before an ending starting with a vowel.
  final out = <String>[body];
  if (body.length > 2 &&
      body[body.length - 1] == body[body.length - 2] &&
      _consonantLetters.contains(body[body.length - 1])) {
    out.add(body.substring(0, body.length - 1)); // stopp-ed
  }
  if (body.isNotEmpty &&
      (_consonantLetters.contains(body[body.length - 1]) ||
          body[body.length - 1] == 'u')) {
    // A short vowel before a single consonant would have doubled it ("hopped"),
    // so "hoped" and "clothed" come from "hope" and "clothe".
    final single = _shortStem.hasMatch(body);
    out.insert(single ? 0 : out.length, '$body' 'e'); // lov-ed, spong-ing
  }
  if (body.endsWith('i') && body.length > 2) {
    out.add('${body.substring(0, body.length - 1)}y'); // stormi-er
  }
  return out;
}

List<(String, int)> _secondary(List<(String, int)> phones) =>
    [for (final (p, s) in phones) (p, s == 1 ? 2 : s)];

/// Two words said as one: the second keeps only a lesser stress ("sandpiper").
List<(String, int)> compound(
        List<(String, int)> first, List<(String, int)> second) =>
    joinPhones(first, _secondary(second));

/// Pronunciation of [word] from a shorter dictionary word, or null.
///
/// [lookup] returns the dictionary pronunciation or null; [part] does the
/// same for a word that may be half of a compound (by default any dictionary
/// word).
List<(String, int)>? derive(String word,
    List<(String, int)>? Function(String) lookup,
    [List<(String, int)>? Function(String)? part,
    int depth = 0]) {
  part ??= lookup;

  List<(String, int)>? stem(String spelling) {
    if (spelling.length < 2) return null;
    return lookup(spelling) ??
        (depth < 2 ? derive(spelling, lookup, part, depth + 1) : null);
  }

  List<(String, int)>? first(
      List<String> candidates,
      List<(String, int)>? Function(List<(String, int)>) build) {
    for (final spelling in candidates) {
      final found = stem(spelling);
      if (found != null) return build(found);
    }
    return null;
  }

  if (word.endsWith("'s")) {
    return first([word.substring(0, word.length - 2)], plural);
  }
  if (word.endsWith("s'")) {
    return first([word.substring(0, word.length - 1)],
        (found) => found);
  }
  if (word.endsWith('ies') && word.length > 4) {
    final found = first(['${word.substring(0, word.length - 3)}y'], plural);
    if (found != null) return found;
  }
  if (word.endsWith('ves') && word.length > 4) {
    final found = first(
        ['${word.substring(0, word.length - 3)}f',
         '${word.substring(0, word.length - 3)}fe'],
        (f) => f.last.$1 == 'f'
            ? joinPhones(
                [...f.sublist(0, f.length - 1), ('v', 0)], _p(['z']))
            : null);
    if (found != null) return found;
  }
  if (word.endsWith('es') && word.length > 3) {
    final found = first(
        'sxzh'.contains(word[word.length - 3])
            ? [word.substring(0, word.length - 2)]
            : [],
        plural);
    if (found != null) return found;
  }
  if (word.endsWith('s') &&
      !word.endsWith('ss') &&
      !word.endsWith('us') &&
      !word.endsWith('is') &&
      word.length > 3) {
    final found = first([word.substring(0, word.length - 1)], plural);
    if (found != null) return found;
  }
  if (word.endsWith('ied') && word.length > 4) {
    final found = first(['${word.substring(0, word.length - 3)}y'], past);
    if (found != null) return found;
  }
  if (word.endsWith('ed') && word.length > 3) {
    final found = first(_stems(word.substring(0, word.length - 2)), past);
    if (found != null) return found;
  }
  if (word.endsWith('ing') && word.length > 4) {
    final found = first(_stems(word.substring(0, word.length - 3)),
        (f) => joinPhones(f, _p(['ɪ', 'ŋ'])));
    if (found != null) return found;
  }
  if (word.endsWith('ily') && word.length > 4) {
    final found = first(['${word.substring(0, word.length - 3)}y'], adverb);
    if (found != null) return found;
  }
  if (word.endsWith('ly') && word.length > 3) {
    final found = first(
        word.endsWith('bly') || word.endsWith('ply')
            ? [
                word.substring(0, word.length - 2),
                '${word.substring(0, word.length - 2)}le',
                '${word.substring(0, word.length - 1)}e',
              ]
            : [word.substring(0, word.length - 2)],
        adverb);
    if (found != null) return found;
  }
  for (final (spelling, phones) in _endings) {
    if (word.endsWith(spelling) && word.length - spelling.length > 2) {
      final body = word.substring(0, word.length - spelling.length);
      if (spelling == 'y' && !_consonantLetters.contains(body[body.length - 1])) {
        continue; // "copay" is not "copa" + y
      }
      final vowelFirst = dVowelSet.contains(phones[0].$1);
      final found = first(
          vowelFirst
              ? _stems(body)
              : body.endsWith('i')
                  ? ['${body.substring(0, body.length - 1)}y', body]
                  : [body],
          (f) => joinPhones(f, phones));
      if (found != null) return found;
    }
  }
  for (final (spelling, (plain, stressed)) in _prefixes) {
    if (word.startsWith(spelling) && word.length - spelling.length > 2) {
      final found = stem(word.substring(spelling.length));
      if (found != null) {
        final vowels = [
          for (final (phone, stress) in found)
            if (dVowelSet.contains(phone)) stress
        ];
        final head = vowels.isNotEmpty && vowels[0] == 1 ? plain : stressed;
        return joinPhones(head, found);
      }
    }
  }
  for (final (old, replacement) in _british) {
    if (word.contains(old)) {
      final found = stem(word.replaceFirst(old, replacement));
      if (found != null) return found;
    }
  }
  if (depth == 0) {
    // Two dictionary words of four letters or more: "sandpiper", "houseplant".
    // Shorter halves turn up by chance too often ("couplet" is not "coup" + "let").
    (int, List<(String, int)>, List<(String, int)>)? best;
    List<(String, int)>? tail(String spelling) {
      // The second half may carry a plural ending ("wagonways" = wagon + way + s).
      var found = part!(spelling);
      if (found == null &&
          spelling.endsWith('s') &&
          !spelling.endsWith('ss') &&
          !spelling.endsWith('us') &&
          !spelling.endsWith('is') &&
          spelling.length > 3) {
        final single = part(spelling.substring(0, spelling.length - 1));
        // The plural's own entry when the dictionary has one ("winds" W IH N D Z, not the verb).
        found = single != null ? (lookup(spelling) ?? plural(single)) : null;
      }
      return found;
    }

    for (var cut = 4; cut < word.length - 3; cut++) {
      final left = part(word.substring(0, cut));
      final right = tail(word.substring(cut));
      if (left != null && right != null) {
        final score = cut < word.length - cut ? cut : word.length - cut;
        if (best == null || score > best.$1) {
          best = (score, left, right);
        }
      }
    }
    if (best != null) return compound(best.$2, best.$3);
  }
  return null;
}
