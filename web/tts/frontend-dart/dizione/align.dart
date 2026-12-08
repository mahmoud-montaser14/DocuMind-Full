/// Which letters spell which phoneme.
/// Port of `code/dizione/align.py`.
///
/// Every phoneme of a pronunciation is given a run of zero to four letters
/// of the word, in order, so that the runs spell the word: "thought" TH AO T
/// becomes th|ough|t and "box" B AA K S becomes b|o|x|(nothing). The table
/// of how likely each (phoneme, letters) pair is comes from CMUdict alone,
/// by expectation-maximisation over all its entries. The same table aligns
/// dictionary entries when the lexicon is built and the output of the
/// unknown-word model at run time (`Aligner.align`).
library;

const int maxRun = 4;
const double _unseen = -14.0;

/// ARPABET symbol without its stress digit.
String base(String symbol) {
  var end = symbol.length;
  while (end > 0 && '012'.contains(symbol[end - 1])) {
    end--;
  }
  return symbol.substring(0, end);
}

class Aligner {
  Aligner(this.table);

  /// `{phoneme: {letters: log probability}}` from `align.json`.
  final Map<String, Map<String, double>> table;

  double score(String phone, String run) {
    final known = table[phone];
    final value = known == null ? null : known[run];
    return value ?? _unseen - 2.0 * (run.length - 1).abs();
  }

  /// Split [word] into one run of letters per phoneme. [phones] may carry
  /// stress digits. Returns null when the word is too long for the
  /// pronunciation (an abbreviation such as "dept").
  List<String>? align(String word, List<String> phones) {
    phones = [for (final p in phones) base(p)];
    final letters = word.length;
    final count = phones.length;
    if (count == 0 || letters > maxRun * count) return null;
    const low = -1e18;
    final best = List.generate(
        count + 1, (_) => List<double>.filled(letters + 1, low));
    final step = List.generate(
        count + 1, (_) => List<int>.filled(letters + 1, 0));
    best[0][0] = 0.0;
    for (var j = 1; j <= count; j++) {
      final phone = phones[j - 1];
      final previous = best[j - 1];
      final row = best[j];
      final trace = step[j];
      for (var i = 0; i <= letters; i++) {
        final maxK = i < maxRun ? i : maxRun;
        for (var k = 0; k <= maxK; k++) {
          if (previous[i - k] > low) {
            final value =
                previous[i - k] + score(phone, word.substring(i - k, i));
            if (value > row[i]) {
              row[i] = value;
              trace[i] = k;
            }
          }
        }
      }
    }
    if (best[count][letters] <= low) return null;
    final runs = <String>[];
    var i = letters;
    for (var j = count; j > 0; j--) {
      final k = step[j][i];
      runs.add(word.substring(i - k, i));
      i -= k;
    }
    return runs.reversed.toList();
  }
}
