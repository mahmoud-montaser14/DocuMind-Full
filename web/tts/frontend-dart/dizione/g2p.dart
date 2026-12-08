/// The unknown-word model at run time: letters -> CMUdict phonemes.
/// Port of `code/dizione/g2p.py`.
///
/// Pure Dart, one forward pass per word, no decoder loop. The network is the
/// one trained by `scripts/train_g2p.py`: letter embeddings (each letter
/// given `slots` positions), residual convolutions, a bidirectional GRU and a
/// CTC output layer read greedily. Weights load from
/// `assets/frontend/dizione/g2p_weights.json` (base64 float32 + shape).
/// The shipped model has `convs: 0`, so the convolution blocks are no-ops.
library;

import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import '../assets.dart';

double _sigmoid(double x) => 1.0 / (1.0 + math.exp(-x));

List<double> _layerNorm(
    List<double> x, List<double> weight, List<double> bias) {
  final mean = x.reduce((a, b) => a + b) / x.length;
  var variance = 0.0;
  for (final v in x) {
    variance += (v - mean) * (v - mean);
  }
  variance /= x.length;
  final denom = math.sqrt(variance + 1e-5);
  return [
    for (var i = 0; i < x.length; i++)
      (x[i] - mean) / denom * weight[i] + bias[i]
  ];
}

/// x: (frames, channels); weight: (out, in, kernel), zero padding.
List<List<double>> _conv(
    List<List<double>> x, List<List<List<double>>> weight, List<double> bias) {
  final kernel = weight[0][0].length;
  final pad = kernel ~/ 2;
  final frames = x.length;
  final outChannels = weight.length;
  final padded = <List<double>>[
    for (var i = 0; i < pad; i++) List.filled(x[0].length, 0.0),
    ...x,
    for (var i = 0; i < pad; i++) List.filled(x[0].length, 0.0),
  ];
  final out = List.generate(
      frames, (_) => List<double>.from(bias));
  for (var k = 0; k < kernel; k++) {
    for (var t = 0; t < frames; t++) {
      final row = padded[t + k];
      for (var o = 0; o < outChannels; o++) {
        var sum = 0.0;
        final wRow = weight[o];
        for (var c = 0; c < row.length; c++) {
          sum += row[c] * wRow[c][k];
        }
        out[t][o] += sum;
      }
    }
  }
  return out;
}

List<List<double>> _gru(List<List<double>> x, List<List<double>> wIh,
    List<List<double>> wHh, List<double> bIh, List<double> bHh, bool reverse) {
  final size = wHh[0].length;
  final frames = x.length;
  // inputs = x @ wIh.T + bIh
  final inputs = List.generate(frames, (t) {
    final row = List<double>.filled(3 * size, 0.0);
    for (var o = 0; o < 3 * size; o++) {
      var sum = bIh[o];
      final wRow = wIh[o];
      for (var c = 0; c < x[t].length; c++) {
        sum += x[t][c] * wRow[c];
      }
      row[o] = sum;
    }
    return row;
  });
  var state = List<double>.filled(size, 0.0);
  final out = List.generate(frames, (_) => List<double>.filled(size, 0.0));
  final order = reverse
      ? List<int>.generate(frames, (i) => frames - 1 - i)
      : List<int>.generate(frames, (i) => i);
  for (final t in order) {
    final recurrent = List<double>.filled(3 * size, 0.0);
    for (var o = 0; o < 3 * size; o++) {
      var sum = bHh[o];
      final wRow = wHh[o];
      for (var c = 0; c < size; c++) {
        sum += state[c] * wRow[c];
      }
      recurrent[o] = sum;
    }
    final next = List<double>.filled(size, 0.0);
    for (var i = 0; i < size; i++) {
      final reset = _sigmoid(inputs[t][i] + recurrent[i]);
      final update = _sigmoid(inputs[t][size + i] + recurrent[size + i]);
      final candidate = (inputs[t][2 * size + i] +
              reset * recurrent[2 * size + i])
          .tanh();
      next[i] = (1.0 - update) * candidate + update * state[i];
    }
    state = next;
    out[t] = List.of(state);
  }
  return out;
}

extension on double {
  double tanh() {
    final e = math.exp(2 * this);
    return (e - 1) / (e + 1);
  }
}

/// Accented Latin letters folded to their plain letter (Dart has no NFKD).
/// Only the Latin-1 letters the model could meet; anything else is dropped
/// by [G2pModel.spellable] anyway.
const Map<String, String> _accentFold = {
  'à': 'a', 'á': 'a', 'â': 'a', 'ã': 'a', 'ä': 'a', 'å': 'a', 'ā': 'a',
  'ă': 'a', 'ą': 'a', 'è': 'e', 'é': 'e', 'ê': 'e', 'ë': 'e', 'ē': 'e',
  'ĕ': 'e', 'ė': 'e', 'ę': 'e', 'ě': 'e', 'ì': 'i', 'í': 'i', 'î': 'i',
  'ï': 'i', 'ĩ': 'i', 'ī': 'i', 'ĭ': 'i', 'į': 'i', 'ı': 'i', 'ò': 'o',
  'ó': 'o', 'ô': 'o', 'õ': 'o', 'ö': 'o', 'ø': 'o', 'ō': 'o', 'ŏ': 'o',
  'ő': 'o', 'ù': 'u', 'ú': 'u', 'û': 'u', 'ü': 'u', 'ũ': 'u', 'ū': 'u',
  'ŭ': 'u', 'ů': 'u', 'ű': 'u', 'ų': 'u', 'ý': 'y', 'ÿ': 'y', 'ŷ': 'y',
  'ç': 'c', 'ć': 'c', 'ĉ': 'c', 'ċ': 'c', 'č': 'c', 'ñ': 'n', 'ń': 'n',
  'ņ': 'n', 'ň': 'n', 'ś': 's', 'ŝ': 's', 'ş': 's', 'š': 's', 'ź': 'z',
  'ż': 'z', 'ž': 'z', 'ĝ': 'g', 'ğ': 'g', 'ġ': 'g', 'ģ': 'g', 'ĥ': 'h',
  'ħ': 'h', 'ĵ': 'j', 'ķ': 'k', 'ĺ': 'l', 'ļ': 'l', 'ľ': 'l', 'ŀ': 'l',
  'ł': 'l', 'ŕ': 'r', 'ŗ': 'r', 'ř': 'r', 'ţ': 't', 'ť': 't', 'ŧ': 't',
  'ð': 'd', 'þ': 't',
};

class G2pModel {
  G2pModel._(this.settings, this.weights);

  static Future<G2pModel> load(AssetLoader assets) async {
    final data =
        jsonDecode(await assets.readText('dizione/g2p_weights.json'))
            as Map<String, dynamic>;
    final settings = data['settings'] as Map<String, dynamic>;
    final weights = <String, ({Float32List data, List<int> shape})>{};
    for (final e in (data['weights'] as Map<String, dynamic>).entries) {
      final entry = e.value as Map<String, dynamic>;
      final bytes = base64Decode(entry['data'] as String);
      final floats = Float32List.view(
          bytes.buffer, bytes.offsetInBytes, bytes.length ~/ 4);
      weights[e.key] = (
        data: floats,
        shape: (entry['shape'] as List).cast<int>(),
      );
    }
    return G2pModel._(settings, weights);
  }

  final Map<String, dynamic> settings;

  /// name -> (flat float32 data, shape).
  final Map<String, ({Float32List data, List<int> shape})> weights;

  late final Map<String, int> letters = {
    for (var i = 0; i < (settings['letters'] as String).length; i++)
      (settings['letters'] as String)[i]: i + 1,
  };
  late final List<String> symbols =
      (settings['symbols'] as List).cast<String>();

  int get parameters => (settings['parameters'] as num).toInt();

  final Map<String, List<double>> _vecCache = {};
  final Map<String, List<List<double>>> _matCache = {};
  final Map<String, List<List<List<double>>>> _mat3Cache = {};

  List<double> _vec(String name) => _vecCache.putIfAbsent(name, () {
        final w = weights[name]!;
        return [for (var i = 0; i < w.data.length; i++) w.data[i].toDouble()];
      });

  /// name -> rows of [shape[0]] x [shape[1]] (2-D weights).
  List<List<double>> _mat(String name) => _matCache.putIfAbsent(name, () {
        final w = weights[name]!;
        final rows = w.shape[0];
        final cols = w.shape[1];
        return List.generate(rows,
            (r) => [for (var c = 0; c < cols; c++) w.data[r * cols + c].toDouble()]);
      });

  /// name -> [out][in][kernel] (3-D conv weights).
  List<List<List<double>>> _mat3(String name) =>
      _mat3Cache.putIfAbsent(name, () {
        final w = weights[name]!;
        final o = w.shape[0], i = w.shape[1], k = w.shape[2];
        return List.generate(
            o,
            (a) => List.generate(
                i,
                (b) => [
                      for (var c = 0; c < k; c++)
                        w.data[(a * i + b) * k + c].toDouble()
                    ]));
      });

  /// The word reduced to the letters the model knows (accents removed).
  String spellable(String word) {
    final plain = word.toLowerCase().split('').map((c) {
      if (letters.containsKey(c)) return c;
      return _accentFold[c] ?? '';
    }).join();
    var out = '';
    for (final c in plain.split('')) {
      if (letters.containsKey(c)) out += c;
    }
    return out.trim().replaceAll(RegExp(r"^'+|'+$"), '');
  }

  List<List<double>> logProbabilities(String word) {
    final slots = (settings['slots'] as num).toInt();
    final embed = _mat('embed__weight');
    final slot = _mat('slot');
    final ids = [for (final c in word.split('')) letters[c]!];
    // x = (embed[ids][:, None, :] + slot[None, :, :]).reshape(len*slots, -1)
    var x = <List<double>>[];
    for (final id in ids) {
      for (var s = 0; s < slots; s++) {
        x.add([
          for (var c = 0; c < embed[id].length; c++)
            embed[id][c] + slot[s][c]
        ]);
      }
    }
    for (var block = 0; block < (settings['convs'] as num).toInt(); block++) {
      final normed = [
        for (final row in x)
          _layerNorm(row, _vec('norms__${block}__weight'),
              _vec('norms__${block}__bias'))
      ];
      final conved = _conv(normed, _mat3('convs__${block}__weight'),
          _vec('convs__${block}__bias'));
      x = [
        for (var t = 0; t < x.length; t++)
          [
            for (var c = 0; c < x[t].length; c++)
              x[t][c] + (conved[t][c] > 0 ? conved[t][c] : 0.0)
          ]
      ];
    }
    for (var layer = 0; layer < (settings['layers'] as num).toInt(); layer++) {
      final both = <List<List<double>>>[];
      for (final (suffix, reverse) in [('', false), ('_reverse', true)]) {
        both.add(_gru(
            x,
            _mat('gru__weight_ih_l$layer$suffix'),
            _mat('gru__weight_hh_l$layer$suffix'),
            _vec('gru__bias_ih_l$layer$suffix'),
            _vec('gru__bias_hh_l$layer$suffix'),
            reverse));
      }
      x = [
        for (var t = 0; t < x.length; t++) [...both[0][t], ...both[1][t]]
      ];
    }
    final outW = _mat('out__weight');
    final outB = _vec('out__bias');
    final logits = <List<double>>[];
    for (final row in x) {
      final out = List<double>.from(outB);
      for (var o = 0; o < outW.length; o++) {
        var sum = outB[o];
        for (var c = 0; c < row.length; c++) {
          sum += row[c] * outW[o][c];
        }
        out[o] = sum;
      }
      logits.add(out);
    }
    // log-softmax over the last axis
    return [
      for (final row in logits)
        () {
          final max = row.reduce(math.max);
          var sum = 0.0;
          for (final v in row) {
            sum += math.exp(v - max);
          }
          final logSum = max + math.log(sum);
          return [for (final v in row) v - logSum];
        }()
    ];
  }

  /// CMUdict symbols with stress digits for [word] (letters and apostrophes).
  List<String> predict(String word) {
    word = spellable(word);
    if (word.isEmpty) return [];
    final out = <String>[];
    var previous = 0;
    for (final row in logProbabilities(word)) {
      var label = 0;
      for (var i = 1; i < row.length; i++) {
        if (row[i] > row[label]) label = i;
      }
      if (label != previous && label != 0) {
        out.add(symbols[label - 1]);
      }
      previous = label;
    }
    return out;
  }
}
