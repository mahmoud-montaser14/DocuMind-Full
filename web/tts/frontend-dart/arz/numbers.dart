/// Egyptian number words, as IPA in the TTS inventory.
/// Direct port of `code/arz_frontend/numbers.py`.
library;

const List<String> ones = [
  'sefr', 'waːħid', 'itneːn', 'talaːta', 'ʔarbaʕa', 'xamsa', 'sitta',
  'sabʕa', 'tamanja', 'tisʕa', 'ʕaʃara',
];
const Map<int, String> teens = {
  11: 'ħidaːʃar', 12: 'itnaːʃar', 13: 'talattaːʃar', 14: 'ʔarbaʕtaːʃar',
  15: 'xamastaːʃar', 16: 'sittaːʃar', 17: 'sabaʕtaːʃar', 18: 'tamantaːʃar',
  19: 'tisaʕtaːʃar',
};
const Map<int, String> tens = {
  20: 'ʕiʃriːn', 30: 'talatiːn', 40: 'ʔarbiʕiːn', 50: 'xamsiːn', 60: 'sittiːn',
  70: 'sabʕiːn', 80: 'tamaniːn', 90: 'tisʕiːn',
};
const Map<int, String> hundreds = {
  1: 'mijja', 2: 'miteːn', 3: 'tultumijja', 4: 'rubʕumijja', 5: 'xumsumijja',
  6: 'suttumijja', 7: 'subʕumijja', 8: 'tumnumijja', 9: 'tusʕumijja',
};
const Map<int, String> construct = {
  3: 'talat', 4: 'ʔarbaʕ', 5: 'xamas', 6: 'sitt', 7: 'sabaʕ', 8: 'taman',
  9: 'tisaʕ', 10: 'ʕaʃar',
};
const Map<int, String> constructHundreds = {
  1: 'mit', 2: 'miteːn', 3: 'tultumiːt', 4: 'rubʕumiːt', 5: 'xumsumiːt',
  6: 'suttumiːt', 7: 'subʕumiːt', 8: 'tumnumiːt', 9: 'tusʕumiːt',
};
const List<String> digitsWords = [
  'sefr', 'waːħid', 'itneːn', 'talaːta', 'ʔarbaʕa', 'xamsa', 'sitta',
  'sabʕa', 'tamanja', 'tisʕa',
];

/// The conjunction و as the v4 voice says it.
const String wa = 'wu';

List<String> _below1000(int n) {
  assert(0 <= n && n < 1000);
  final out = <String>[];
  final h = n ~/ 100;
  final r = n % 100;
  if (h != 0) out.add(hundreds[h]!);
  if (r != 0) {
    if (out.isNotEmpty) out.add(wa);
    if (r <= 10) {
      out.add(ones[r]);
    } else if (r < 20) {
      out.add(teens[r]!);
    } else {
      final t = r ~/ 10, u = r % 10;
      if (u != 0) out.addAll([ones[u], wa]);
      out.add(tens[t * 10]!);
    }
  }
  return out;
}

List<String> _scale(int count, String one, String two, String plural) {
  if (count == 1) return [one];
  if (count == 2) return [two];
  if (count >= 3 && count <= 10) return [construct[count]!, plural];
  if (count < 1000 && count % 100 == 0) return [constructHundreds[count ~/ 100]!, one];
  return count < 1000 ? [..._below1000(count), one] : [...cardinal(count), one];
}

/// Non-negative integer -> IPA words (as espeak's arz voice reads it).
List<String> cardinal(int n) {
  if (n < 0) return ['naːʔes', ...cardinal(-n)];
  if (n == 0) return ['sefr'];
  final parts = <String>[];
  var rest = n;
  for (final (size, one, two, plural) in [
    (1000000000, 'maljaːr', 'maljareːn', 'miljaraːt'),
    (1000000, 'maljoːn', 'maljoneːn', 'malajiːn'),
    (1000, 'ʔalf', 'ʔalfeːn', 'talaːf'),
  ]) {
    if (rest >= size) {
      final c = rest ~/ size;
      rest = rest % size;
      if (parts.isNotEmpty) parts.add(wa);
      parts.addAll(_scale(c, one, two, plural));
    }
  }
  if (rest != 0) {
    if (parts.isNotEmpty) parts.add(wa);
    parts.addAll(_below1000(rest));
  }
  return parts;
}

/// Construct form before a counted noun, or null when it has none.
List<String>? constructForm(int n) {
  if (construct.containsKey(n)) return [construct[n]!];
  if (n % 100 == 0 && n >= 100 && n <= 900) return [constructHundreds[n ~/ 100]!];
  if (n % 1000 == 0 && n >= 3000 && n <= 10000) return cardinal(n);
  return null;
}

/// Digit by digit (phone numbers, IDs, codes).
List<String> digits(String s) =>
    [for (final c in s.runes) if (c >= 48 && c <= 57) digitsWords[c - 48]];

const Map<int, String> ordinals = {
  1: 'ʔawwil', 2: 'taːni', 3: 'taːlit', 4: 'raːbiʕ', 5: 'xaːmis',
  6: 'saːdis', 7: 'saːbiʕ', 8: 'taːmin', 9: 'taːsiʕ', 10: 'ʕaːʃir',
};
const Map<int, String> ordinalsF = {
  1: 'ʔula', 2: 'tanja', 3: 'talta', 4: 'rabʕa', 5: 'xamsa',
  6: 'sadsa', 7: 'sabʕa', 8: 'tamna', 9: 'tasʕa', 10: 'ʕaʃra',
};

const List<String> sunLetters = ['t', 'd', 's', 'z', 'ʃ', 'r', 'n', 'l'];

/// il- + host with sun-letter assimilation (ʔittaːlit, ʔilxaːmis).
String withArticle(String word, [String art = 'ʔil']) {
  final host = word.startsWith('ʔ') ? word.substring(1) : word;
  if (word.startsWith('ʔ')) return art + word;
  if (host.startsWith(RegExp('[${sunLetters.join()}]')) &&
      !host.startsWith('dʒ') && !host.startsWith('ts')) {
    return art.substring(0, art.length - 1) + host[0] + host;
  }
  return art + host;
}

const Map<int, String> hourWords = {
  1: 'waħda', 2: 'itneːn', 3: 'talaːta', 4: 'ʔarbaʕa', 5: 'xamsa', 6: 'sitta',
  7: 'sabʕa', 8: 'tamanja', 9: 'tisʕa', 10: 'ʕaʃara', 11: 'ħidaːʃar', 12: 'itnaːʃar',
};

List<String> _minutes(int m) {
  if (m == 1) return ['diʔiːʔa'];
  if (m == 2) return ['diʔiʔteːn'];
  if (m >= 3 && m <= 10) return [construct[m]!, 'daʔaːjiʔ'];
  return [...cardinal(m), 'diʔiːʔa'];
}

/// H:MM the Egyptian way: quarter, third, half and 'minus' readings.
List<String> clock(int h, int m) {
  final h12 = h % 12 == 0 ? 12 : h % 12;
  final nxt = h12 % 12 + 1;
  final hWord = hourWords[h12]!, nWord = hourWords[nxt]!;
  if (m == 0) return [hWord];
  switch (m) {
    case 5: return [hWord, wa, 'xamsa'];
    case 10: return [hWord, wa, 'ʕaʃara'];
    case 15: return [hWord, wa, 'rubʕ'];
    case 20: return [hWord, wa, 'tilt'];
    case 25: return [hWord, wa, 'noss', 'ʔilla', 'xamsa'];
    case 30: return [hWord, wa, 'noss'];
    case 35: return [hWord, wa, 'noss', wa, 'xamsa'];
    case 40: return [nWord, 'ʔilla', 'tilt'];
    case 45: return [nWord, 'ʔilla', 'rubʕ'];
    case 50: return [nWord, 'ʔilla', 'ʕaʃara'];
    case 55: return [nWord, 'ʔilla', 'xamsa'];
    default:
      return [hWord, wa, ..._minutes(m)];
  }
}

/// The part of the day an Egyptian names for ص / م (AM / PM).
List<String> meridiem(int h, bool pm) {
  final h12 = h % 12 == 0 ? 12 : h % 12;
  if (!pm) return (h12 >= 4 && h12 <= 11) ? ['ʔessobħ'] : ['billeːl'];
  if (h12 == 12 || h12 <= 2) return ['ʔeddɑhr'];
  if (h12 <= 5) return ['ʔilʕɑsr'];
  return ['billeːl'];
}

const Map<(int, int), List<String>> fractions = {
  (1, 2): ['noss'], (1, 3): ['tilt'], (2, 3): ['tilteːn'],
  (1, 4): ['rubʕ'], (3, 4): ['talat', 'tirbaːʕ'], (1, 8): ['tumn'],
  (1, 5): ['xums'], (1, 10): ['ʕuʃr'],
};
const Map<String, List<String>> decimalFraction = {
  '5': ['noss'], '50': ['noss'], '25': ['rubʕ'], '75': ['talat', 'tirbaːʕ'],
};

List<String> fraction(int a, int b) {
  if (fractions.containsKey((a, b))) return [...fractions[(a, b)]!];
  return [...cardinal(a), 'ʕala', ...cardinal(b)];
}

/// 2.5 -> itneːn wi noss; 0.5 -> noss; 3.14 -> talaːta fɑːsel ʔarbaʕtaːʃar;
/// 2.05 -> itneːn fɑːsel sefr xamsa.
List<String> decimal(String intPart, String frac) {
  var f = frac;
  final n = int.parse(intPart.isEmpty ? '0' : intPart);
  if (f.length > 2) {
    f = f.replaceAll(RegExp(r'0+$'), '');
    if (f.isEmpty) f = '0';
  }
  if (decimalFraction.containsKey(f)) {
    final fr = decimalFraction[f]!;
    if (n == 0) return [...fr];
    return [...cardinal(n), wa, ...fr];
  }
  if (f.replaceAll('0', '').isEmpty) return cardinal(n);
  final head = [...cardinal(n), 'fɑːsel'];
  if (f.startsWith('0') || f.length > 3) return [...head, ...digits(f)];
  return [...head, ...cardinal(int.parse(f))];
}
