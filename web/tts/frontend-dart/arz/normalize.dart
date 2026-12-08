/// Text normalization for the Egyptian Arabic TTS front-end.
/// Direct port of `code/arz_frontend/normalize.py`.
///
/// Two layers: [ArzNormalize.analyse] (what the pipeline uses: clauses of
/// [Unit]) and [ArzNormalize.normalizeText] (the display-text string view).
///
/// Only `latin="translit"` is ported (the pipeline's mode). The `drop` and
/// `espeak` Latin modes of the Python original are not ported.
library;

import '../assets.dart';
import 'latin.dart';
import 'numbers.dart' as numbers;

/// Arabic letters (incl. Persian/Urdu extras), as a regex character class body.
const String arClass = '\u0621-\u063A\u0641-\u064A\u067E\u0686\u0698\u06A4\u06AF';
const String harakatClass = '\u064B-\u0652';

const int _latSlot0 = 0xE100, _numSlot0 = 0xE800, _slotEnd = 0xF700;
const String slotClass = '\uE100-\uF6FF';
const String numSlotClass = '\uE800-\uF6FF';
const String clausePunct = '،؛؟?!.…:;,';
const String joiner = '\u2063';

class Slot {
  Slot(this.ipa, this.display, {this.numeric = false, this.hand = true});
  final List<String> ipa;
  final String display;
  final bool numeric;
  final bool hand;
}

class Slots {
  final List<Slot> items = [];

  String add(List<String> ipa, String display,
      {bool numeric = false, bool hand = true, bool pad = true}) {
    final idx = items.length;
    final base = numeric ? _numSlot0 : _latSlot0;
    final limit = numeric ? _slotEnd : _numSlot0;
    if (base + idx >= limit) {
      throw ArgumentError('too many number/Latin tokens in one text');
    }
    items.add(Slot(List.of(ipa), display, numeric: numeric, hand: hand));
    final ch = String.fromCharCode(base + idx);
    return pad ? ' $ch ' : ch;
  }

  Slot get(String ch) {
    final o = ch.codeUnitAt(0);
    return items[o - (o >= _numSlot0 ? _numSlot0 : _latSlot0)];
  }
}

/// One word of a clause.
class Unit {
  Unit(this.text,
      {this.fixed = false,
      List<String>? ipa,
      this.prefix = '',
      this.hand = false,
      this.numeric = false,
      this.display = '',
      this.raw = '',
      this.future = false,
      this.liHost = '',
      this.nounOf = '',
      this.loan = false,
      this.sense = false,
      this.nounPoss = false,
      Set<int>? unstressed})
      : ipa = ipa ?? [],
        unstressed = unstressed ?? {};

  String text;
  bool fixed;
  List<String> ipa;
  String prefix;
  bool hand;
  bool numeric;
  String display;
  String raw;
  bool future;
  String liHost;
  String nounOf;
  bool loan;

  /// Set by the pipeline when a homograph cue fixed this word's reading
  /// (no later form switch may override it).
  bool sense;

  /// Set by the pipeline when this word is a possessed noun, not a verb.
  bool nounPoss;
  Set<int> unstressed;
}

class Analysis {
  Analysis(this.clauses, this.display, this.stats);
  final List<List<Unit>> clauses;
  final String display;
  final Map<String, int> stats;
}

Map<String, int> _emptyStats() => {
      'latin_dropped': 0,
      'script_stripped': 0,
      'latin_transliterated': 0,
      'symbols_stripped': 0,
    };

String bare(String w) => w.replaceAll(RegExp('[$harakatClass]'), '');

// ── 1. unicode ──────────────────────────────────────────────────────────────
final RegExp _presentation = RegExp('[\uFB50-\uFDFF\uFE70-\uFEFF]');

/// Character fold table (port of `_FOLD` in normalize.py).
const Map<String, String?> _fold = {
  'ک': 'ك', 'ی': 'ي', 'ۀ': 'ة', 'ە': 'ه', 'ھ': 'ه', 'ے': 'ي', 'ۃ': 'ة',
  'ٹ': 'ت', 'ڈ': 'د', 'ڑ': 'ر', 'ں': 'ن', 'ٱ': 'ا', 'ڨ': 'گ', 'ٲ': 'أ',
  'ٳ': 'إ', 'ٵ': 'أ', 'ٶ': 'ؤ', 'ٸ': 'ئ', 'ڭ': 'گ', 'ګ': 'ك',
  '٠': '0', '١': '1', '٢': '2', '٣': '3', '٤': '4', '٥': '5', '٦': '6',
  '٧': '7', '٨': '8', '٩': '9', '۰': '0', '۱': '1', '۲': '2', '۳': '3',
  '۴': '4', '۵': '5', '۶': '6', '۷': '7', '۸': '8', '۹': '9',
  '٪': '%', '٬': ',', '\u066B': '\uE0F0',
  '½': ' 1/2', '¼': ' 1/4', '¾': ' 3/4', '⅓': ' 1/3', '⅔': ' 2/3',
  '⅛': ' 1/8', '⅕': ' 1/5',
  '\u00A0': ' ', '\u202F': ' ', '\u2007': ' ', '\u2009': ' ', '\u200A': ' ',
  '\u3000': ' ', '\u205F': ' ', '\t': ' ', '\n': ' ', '\r': ' ',
  '\u200B': null, '\u200C': ' ', '\u200D': null, '\u200E': null, '\u200F': null,
  '\u202A': null, '\u202B': null, '\u202C': null, '\u202D': null, '\u202E': null,
  '\u2066': null, '\u2067': null, '\u2068': null, '\u2069': null, '\uFEFF': null,
  '\u00AD': null, '\u061C': null, '\u0653': null, '\u0654': null, '\u0655': null,
  '\u0656': null, '\u0657': null, '\u0658': null, '\u065F': null,
};
const String _decimalMark = '\uE0F0';
final RegExp _daggerYa = RegExp('ى[$harakatClass]*\u0670');
final RegExp _dagger = RegExp('[$harakatClass]*\u0670');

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

String _unicode(String text, Map<String, String> nfkc) {
  text = text.replaceAllMapped(_presentation, (m) {
    final ch = m.group(0)!;
    return nfkc[ch] ?? ch;
  });
  text = _translate(text, _fold);
  text = text.replaceAllMapped(_daggerYa, (_) => 'ى');
  text = text.replaceAllMapped(_dagger, (_) => 'ا');
  return text.replaceAll('...', '…');
}

// ── 2. foreign scripts, citations, source tags ──────────────────────────────
final RegExp _citation = RegExp(r'\[[^\]]*\]');
const String _sourceTags =
    r'رويترز|أ\s?ف\s?ب|ا\s?ف\s?ب|فرانس\s?برس|أسوشيتد\s?برس|reuters|associated\s?press|ap|afp';
final RegExp _sourceTag = RegExp(
    '\\((?:$_sourceTags)\\.?\\)',
    caseSensitive: false,
);
// The astral range U+20000-U+2CEAF cannot sit in one character class:
// Dart strings are UTF-16, so its halves make the range run backwards.
// It is written as surrogate-pair alternatives instead (Python's
// \U00020000-\U0002CEAF, which is a valid escape in Python but not Dart).
final RegExp _nonArabicScript = RegExp(
  '(?:['
  '\u0370-\u03FF\u0400-\u052F\u0530-\u058F\u0590-\u05FF\u0900-\u0DFF'
  '\u0E00-\u0EFF\u0F00-\u0FFF\u1000-\u109F\u10A0-\u10FF\u1200-\u137F'
  '\u3040-\u30FF\u3100-\u312F\u3130-\u318F\u3400-\u4DBF\u4E00-\u9FFF'
  '\uAC00-\uD7AF\uFF00-\uFFEF'
  ']|[\uD840-\uD871][\uDC00-\uDFFF]|\uD872[\uDC00-\uDEAF])',
);
final RegExp _quotes = RegExp('["\u201c\u201d\u201e\u00ab\u00bb\u2039\u203a`\u2018\u201a\u201b]');
final RegExp _apostrophe = RegExp(r"(?<![A-Za-z])['\u2019]|['\u2019](?![A-Za-z])");

// ── 3-6. Latin ──────────────────────────────────────────────────────────────
final RegExp _emailUrl = RegExp(
    r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+|(?:https?://|www\.)[^\s\u0600-\u06FF]+",
    caseSensitive: false);
final RegExp _meridiemLatin = RegExp(
    r"(?<![\d:])(\d{1,2})(:\d{2})?\s*(?:([aA])|([pP]))\.?\s?[mM]\.?(?![A-Za-z])");
final RegExp _bareAm = RegExp(
    '(?<![\\d:.,])(\\d{1,2})\\s*(?:ص|صباحا|صباحاً|صباحًا)(?![$arClass$harakatClass])');
final RegExp _barePm = RegExp(
    '(?<![\\d:.,])(\\d{1,2})\\s*(?:م|مساء|مساءً|مساءا)(?![$arClass$harakatClass])');
final RegExp _timeContext = RegExp(
    r'\d\s*:\s*\d|ص(?![\u0621-\u064A])|الساعة|الساعه|صباح|مساء|بالليل|الصبح');
final RegExp _currencyBefore = RegExp(
    r"(?<![A-Za-z])(US\$|\$|USD|€|EUR|£|EGP|L\.E\.?|LE|SAR|AED|KWD|QAR)\s*(?=\d)",
    caseSensitive: false);
final RegExp _currencyGulf = RegExp(
    r"(?<=[\d\uE0F0])\s*(SAR|AED|KWD|QAR)(?![A-Za-z])",
    caseSensitive: false);
const Map<String, String> _gulfWord = {
  'sar': 'ريال', 'aed': 'درهم', 'kwd': 'دينار', 'qar': 'ريال',
};
final RegExp _currencyAfter = RegExp(
    "(?<=[\\d\uE0F0])\\s*(?:(US\\\$|\\\$|USD|dollars?)|(€|EUR|euros?)|(£|EGP|L\\.E\\.?|LE)"
    "|(ج\\s*\\.\\s*م\\s*\\.?|جم\\s*\\.|ج(?!["
    '$arClass$harakatClass])))(?![A-Za-z])',
    caseSensitive: false);
final RegExp _tatweelProclitic = RegExp(
    '(?<![${arClass}])(وبال|وال|بال|فال|عال|كال|لل|ال|وب|ول|ب|ل|ك|و|ف)\u0640+\\s*(?=[${arClass}A-Za-z\\d])');
final RegExp _latinToken = RegExp(r"[A-Za-z0-9]*[A-Za-z][A-Za-z0-9]*(?:['’&-][A-Za-z0-9]+)*&?");
final RegExp _emoticon = RegExp(
    r"(?<![A-Za-z0-9])(?:[:;=][-'^o]?[()DPpOo\]\[|*@$]+|[xX][Dd]+|</?3+|\^[_.-]?\^|"
    r"[-T>oO][_.][-T<oO]|:'\()(?![A-Za-z0-9])");
final RegExp _latinUnit = RegExp(
    r"(?<![A-Za-z])(\d+(?:[.,]\d+)?)\s*(km|kg|mg|cm|mm|ml|g|gb|GB|Gb|mb|MB|Mb|tb|TB|kb|KB|"
    r"mbps|Mbps|gbps|Gbps|ghz|GHz|mhz|MHz|mah|mAh|kwh|kWh|kw|kW)(?![A-Za-z])");
final RegExp _degreeLatin = RegExp(r'°\s*[CcFf](?![A-Za-z])');
final RegExp _kmh = RegExp(r'(?<=\d)\s*(?:km/h|kmh|kph|KM/H)(?![A-Za-z])');
final RegExp _kilo = RegExp(r"(?<![A-Za-z\d.,])(\d+(?:\.\d+)?)\s?([kKM])(?![A-Za-z])");
final RegExp _timesLatin = RegExp(r'(?<=\d)\s*[xX×]\s*(?=\d)');
final RegExp _versus = RegExp(r'(?<![A-Za-z])(?:vs|VS|Vs|v\.s)\.?(?![A-Za-z])');
final RegExp _latinTitle = RegExp(r'(?<![A-Za-z])(Dr|Mr|Mrs|Prof|Eng)\.');
final RegExp _phoneAbbrev = RegExp('(?<![${arClass}])ت\\s*[:/]\\s*(?=[+\\d])');
final RegExp _latinCue = RegExp(
    r"(?<![A-Za-z])((?:OTP|PIN|CVV|[Cc]ode|CODE|ID)(?:\s+(?:بتاعي|بتاعك|بتاعه|بتاعها|بتاعنا|هو))?\s*[:#]?\s*)"
    r"(\d{3,})(?![\d]|[.,:/]\d)");
final RegExp _latinOrdinal = RegExp(r'(?<![\w])(\d+)(?:st|nd|rd|th)(?![A-Za-z])', caseSensitive: false);
const Map<String, List<String>> _urlParts = {
  'com': ['kom'], 'net': ['net'], 'org': ['ʔorɡ'], 'eg': ['ʔiː', 'dʒiː'],
  'gov': ['ɡof'], 'edu': ['ʔedu'], 'io': ['ʔaj', 'ʔoː'], 'http': [], 'https': [],
};

/// Split keeping the separators (Dart's split drops them; Python's
/// `re.split` with a group keeps them).
List<String> _splitKeepSep(String s, RegExp sep) {
  final out = <String>[];
  var last = 0;
  for (final m in sep.allMatches(s)) {
    out.add(s.substring(last, m.start));
    out.add(m.group(0)!);
    last = m.end;
  }
  out.add(s.substring(last));
  return out;
}

List<String> _urlIpa(String s, LatinTables latin) {
  final out = <String>[];
  for (final part in _splitKeepSep(s, RegExp(r'([.@/:_-])'))) {
    if (part.isEmpty || '/:_-'.contains(part)) continue;
    final low = part.toLowerCase();
    if (part == '.') {
      out.add('dot');
    } else if (part == '@') {
      out.add('ʔat');
    } else if (low == 'www') {
      out.addAll(['dabliju', 'dabliju', 'dabliju']);
    } else if (_urlParts.containsKey(low)) {
      out.addAll(_urlParts[low]!);
    } else if (RegExp(r'^\d+$').hasMatch(part)) {
      out.addAll(numbers.digits(part));
    } else {
      out.addAll(latinToIpa(part, latin));
    }
  }
  return out;
}

// ── 7. numbers ──────────────────────────────────────────────────────────────
const Set<String> _noConstruct = {
  'مقابل', 'من', 'في', 'فى', 'على', 'علي', 'عن', 'مع', 'إلى', 'الى', 'لحد', 'لغاية',
  'أو', 'او', 'ولا', 'يعني', 'بس', 'كمان', 'برضه', 'برضو', 'كده', 'كدا', 'زي', 'بعد',
  'قبل', 'تحت', 'فوق', 'جوه', 'بره', 'برا', 'لكن', 'علشان', 'عشان', 'لما', 'و', 'ف',
  'إن', 'ان', 'اللي', 'الي', 'هو', 'هي', 'هما', 'احنا', 'إحنا', 'أنا', 'انا', 'يا',
  'دول', 'ده', 'دي', 'دا', 'كان', 'كانت', 'يبقى', 'هيبقى', 'ل', 'ب', 'كل', 'مش',
  'مليون', 'مليار', 'ألف', 'الف', 'آلاف', 'الاف', 'تقريبا',
  'تقريباً', 'بالظبط', 'بالضبط', 'فقط', 'حتى', 'لو', 'إلا', 'الا', 'وبس',
  'اللى', 'ولكن', 'بين', 'عند', 'عندي', 'عنده', 'حوالي', 'حوالى', 'بالمية', 'فالمية',
  'بالمائة', 'بالمئة', 'يونيو', 'يوليو', 'مايو', 'أبريل', 'ابريل', 'مارس',
  'فبراير', 'يناير', 'أغسطس', 'اغسطس', 'سبتمبر', 'أكتوبر', 'اكتوبر', 'نوفمبر',
  'ديسمبر', 'الصبح', 'بالليل', 'الضهر', 'العصر', 'المغرب', 'صباحا', 'صباحاً',
  'مساء', 'مساءً', 'نص', 'ونص', 'وربع', 'وتلت', 'ربع', 'تلت', 'ناقص', 'زائد',
  'ميلادي', 'هجري', 'ودقيقة', 'وثانية', 'درجة', 'درجه',
  'الفجر', 'العشا', 'العشاء', 'الظهر', 'المسا', 'المساء', 'بالنهار', 'الصبحية',
};
const Set<String> unitNouns = {
  'جنيه', 'جنية', 'جنيهاً', 'دولار', 'يورو', 'ريال', 'درهم', 'دينار', 'قرش', 'صاغ', 'سنت', 'كيلو', 'كيلومتر', 'كيلوجرام', 'متر', 'سنتي', 'سنتيمتر',
  'مللي', 'ملي', 'لتر', 'جرام', 'طن', 'بوصة', 'فدان', 'ميجا', 'جيجا', 'تيرا', 'وات', 'فولت', 'أمبير', 'امبير', 'حصان',
};
const Set<String> _scaleNouns = {'مليون', 'مليار'};
const Set<String> _dateBefore = {
  'يوم', 'اليوم', 'ويوم', 'ليوم', 'بيوم', 'تاريخ', 'بتاريخ', 'التاريخ', 'وتاريخ', 'الموافق', 'ميعاد', 'الميعاد', 'موعد', 'الموعد',
};
final RegExp _scoreContext = RegExp(
    '(?<![${arClass}])(?:ال|و|ف|ب)?(?:نتيجة|ماتش|مباراة|مباراه|ماتشات|شوط)(?![$arClass])'
    '|(?<![${arClass}])(?:كسب|خسر|غلب|اتغلب|فاز|اتعادل|تعادل)[${arClass}]*'
    '|(?<![${arClass}])(?:هدف|أهداف|اهداف|جون|أجوان|اجوان|جول)(?![$arClass])');
final RegExp _hoursContext = RegExp(
    '(?<![${arClass}])(?:ال)?(?:مواعيد|ساعة|ساعه|ساعات)(?![$arClass])');
final RegExp _hourWord = RegExp('(?:^|\\s)(?:ال|و|ف|ب|لل|وال|بال)?(?:ساعة|ساعه)\\s*\$');
const String _digitCues =
    r'كود|الكود|بالكود|رمز|الرمز|كلمة السر|الباسورد|باسورد|الرقم السري|رقم سري|'
    r'تليفون|التليفون|تلفون|موبايل|الموبايل|موبايلي|رقمي|رقمه|رقمها|رقمك|اتصل|اتصلوا|'
    r'اتصلي|كلمنا|كلموا|الخط الساخن|خط ساخن|هوت لاين|الهوت لاين|واتساب|الواتساب|'
    r'فاكس|الفاكس|رقم الطلب|رقم الأوردر|رقم الاوردر|الرقم القومي|رقم قومي|'
    r'رقم البطاقة|رقم الحساب|رقم العضوية|رقم|الرقم|برقم|ورقم';
final RegExp _cueNumber = RegExp(
    '((?<![${arClass}])(?:$_digitCues)(?:(?:\\s+[${arClass}]+)?\\s+ال[${arClass}]+)?'
    '(?:\\s+(?:على|علي|هو|هيكون|بتاعي|بتاعك|بتاعه|بتاعها|بتاعنا|بتاعكم)){0,2}\\s*[:：#]?\\s*)'
    r'(\d[\d -]{2,}\d)(?![\d])');
const String _callVerb =
    r'اتصل|اتصلي|اتصلوا|اتصلت|كلم|كلمي|كلموا|كلمني|كلمنا|كلمونا|ابعت|ابعتي|ابعتوا|ابعتلي|'
    r'ابعتلنا|ابعتيلي|ابعتولنا|ابعث|اطلب|اطلبي|اطلبوا';
final RegExp _callOn = RegExp(
    '((?<![${arClass}])(?:و|ف)?(?:$_callVerb)(?![${arClass}])(?:\\s+[${arClass}]+){0,3}'
    '\\s+(?:على|علي|ع)\\s*[:#]?\\s*)(\\d{3,})(?![\\d]|[.,:/\uE0F0]\\d)');
final RegExp _hotline = RegExp(r'(?<![\d.,:/\uE0F0+])(19\d{3})(?![\d]|[.,:/\uE0F0]\d)');
final RegExp _card = RegExp(r'(?<![\d.,])(\d{4}(?:[ -]\d{4}){3})(?![\d])');
final RegExp _plusPhone = RegExp(r'(?<![\d\w])\+\s?(\d[\d -]{6,}\d)(?![\d])');
final RegExp _phoneRun = RegExp(
    r'(?<![\d.,:/\-])(0\d{0,4}([ .\-])\d{1,8}(?:\2\d{1,8}){0,8})(?![\d]|[.,:/]\d)');
final RegExp _grouped = RegExp(r'(?<![\d.,:/\-])(0\d{1,4}(?:[ -]\d{2,8}){1,4})(?![\d]|[.,:/]\d)');
final RegExp _leadingZero = RegExp(r'(?<![\d.,:/\uE0F0])(0\d+)(?![\d]|[.,:/\uE0F0]\d)');
final RegExp _long = RegExp(r'(?<![\d.,:/\uE0F0])(\d{7,})(?![\d]|[.,:/\uE0F0]\d)');
const String _merAm = r'ص|صباحا|صباحاً|صباحًا|الصبح';
const String _merPm = r'م|مساء|مساءً|مساءا|مساءًا|بالليل';
final RegExp _time = RegExp(
    '(?<![\\d:.,])(\\d{1,2})\\s?:\\s?(\\d{2})(?::\\d{2})?(?![\\d:])'
    '(\\s*(?:($_merAm)|($_merPm))(?![${arClass}${harakatClass}]))?');
final RegExp _hourMeridiem = RegExp(
    '((?<![${arClass}])(?:ال|و|ف|ب|لل)?(?:ساعة|ساعه)\\s*)(\\d{1,2})(?![\\d:.,])'
    '(\\s*(?:($_merAm)|($_merPm))(?![${arClass}${harakatClass}]))?');
final RegExp _score = RegExp(r'(?<![\d:.,])(\d{1,3})\s?:\s?(\d{1,3})(?![\d:])');
final RegExp _date = RegExp(r'(?<![\d/.\-])(\d{1,2})([/.\-])(\d{1,2})\2(\d{4}|\d{2})(?![\d/.\-])');
final RegExp _dateIso = RegExp(r'(?<![\d/.\-])(\d{4})([/\-])(\d{1,2})\2(\d{1,2})(?![\d/.\-])');
final RegExp _mixedFraction = RegExp(r'(?<![\d/.,])(\d+)\s+(\d)/(\d{1,2})(?![\d/])');
final RegExp _fraction = RegExp(r'(?<![\d/.,])(\d{1,4})\s?/\s?(\d{1,4})(?![\d/])');
final RegExp _thousandsComma = RegExp(r'(?<![\d.,\uE0F0])(\d{1,3})((?:,\d{3})+)(?![\d]|[.,\uE0F0]\d)');
final RegExp _thousandsDot = RegExp(r'(?<![\d.,\uE0F0])(\d{1,3})((?:\.\d{3})+)(?![\d]|[.,\uE0F0]\d)');
final RegExp _thousandsDecimal = RegExp(r'(?<![\d.,\uE0F0])(\d{1,3}(?:,\d{3})+)(\.\d+)(?![\d]|[.,\uE0F0]\d)');
final RegExp _moneyDecimal = RegExp(
    '(?<![\\d.,\uE0F0])(\\d+)[.,\uE0F0](\\d\\d)\\s*(جنيه|جنية|دولار|يورو)(?![$arClass$harakatClass])');
const Map<String, String> _subunit = {'جنيه': 'قرش', 'جنية': 'قرش', 'دولار': 'سنت', 'يورو': 'سنت'};
final RegExp _decimal = RegExp(r'(?<![\d.,\uE0F0])(\d+)[.,\uE0F0](\d+)(?![\d]|[.,\uE0F0]\d)');
final RegExp _scaledDecimal = RegExp(
    '(?<![\\d.,\uE0F0])(\\d+)[.,\uE0F0](\\d+)\\s*(مليون|مليار|ألف|الف)(?![\u0621-\u064A])');
final RegExp _range = RegExp(r'(?<![\d.,:/\-–\uE0F0])(\d+)\s*[-–]\s*(\d+)(?![\d.,:/\-–\uE0F0])');
final RegExp _negative = RegExp('(?<![\\w\\d$slotClass])[-−]\\s*(?=\\d)');
final RegExp _degree = RegExp('(\\d+)\\s*°\\s*(?:[CcFf](?![A-Za-z])|[سم](?![$arClass]))?');
final List<(RegExp, String)> _operator = [
  (RegExp(r'(?<=\d)\s*\+\s*(?=\d)'), ' زائد '),
  (RegExp(r'(?<=\d)\s*[×xX*]\s*(?=\d)'), ' في '),
  (RegExp(r'(?<=\d)\s*÷\s*(?=\d)'), ' على '),
  (RegExp(r'(?<=\d)\s*=\s*(?=\d)'), ' يساوي '),
];
String get _numEnd => '(?:(?<=\\d)|(?<=[$numSlotClass]))';
final List<(RegExp, List<String>)> _unitRes = [
  for (final (pat, ipa) in [
    (r'كم\s*/\s*(?:س|ساعة)', ['kiːlo', 'fi', 'ssaːʕa']),
    (r'م\s*[²2]|متر مربع', ['mitr', 'murabbaʕ']),
    (r'كجم|كغ|كيلوجرام|كيلو جرام', ['kiːlo']),
    (r'كم', ['kiːlo']), (r'سم', ['santi']), (r'مم|ملم', ['milli']),
    (r'مل', ['milli']), (r'جم|غم|غ', ['ɡraːm']), (r'لتر', ['litr']),
    (r'م', ['mitr']),
  ])
    (RegExp('$_numEnd\\s*(?:$pat)(?![$arClass$harakatClass])'), ipa),
];
final RegExp _yearSuffix = RegExp(
    '(?:(?<![\\d.,])(1\\d{3}|20\\d\\d)|(?<=(?:سنة|عام|سنه)\\s)(\\d{1,4}))\\s*(م|هـ|ه)(?![$arClass$harakatClass²³23])');
final RegExp _defNumber = RegExp('(?<![${arClass}])(وبال|وال|بال|فال|لل|ال)\\s*(\\d+)(?![\\d])');
final RegExp _cliticNumber = RegExp(
    '(?<![${arClass}${harakatClass}])([بلوفك])[$harakatClass]?\\s*(\\d+)(?![\\d])');
final RegExp _thousandWord = RegExp('(?<![\\d.,])(\\d+)\\s+(?:آلاف|الاف|ألاف|ألف|الف)(?![$arClass])');
final RegExp _integer = RegExp(r'\d+');
final RegExp _nextWord = RegExp('\\s+([${arClass}]{2,})(?![$arClass$harakatClass\\d$slotClass])');
final RegExp _prevWord = RegExp('([${arClass}${harakatClass}]+)\\s*\$');
const Map<String, String> _tPlural = {'أيام': 'tijjaːm', 'ايام': 'tijjaːm', 'إيام': 'tijjaːm'};
const Map<String, String> articleIpa = {
  'ال': 'ʔil', 'بال': 'bil', 'لل': 'lil', 'وال': 'wul', 'فال': 'fil',
  'وبال': 'wubil', 'عال': 'ʕal', 'كال': 'kal',
};
const Map<String, String> cliticIpa = {
  'ب': 'bi', 'ل': 'li', 'و': 'wu', 'ف': 'fa', 'ك': 'ka', 'وب': 'wubi',
  'ول': 'wuli', 'ع': 'ʕa',
};

/// Glue a proclitic onto the first IPA word (the article assimilates to a
/// sun consonant: ʔil + talaːta -> ʔittalaːta).
List<String> glue(String prefixIpa, List<String> words) {
  if (words.isEmpty) return [prefixIpa];
  if (articleIpa.values.contains(prefixIpa)) {
    return [numbers.withArticle(words[0], prefixIpa), ...words.sublist(1)];
  }
  return [prefixIpa + words[0], ...words.sublist(1)];
}

const Set<String> _labelBefore = {
  'يوم', 'اليوم', 'ويوم', 'ليلة', 'رقم', 'الرقم', 'برقم', 'ورقم', 'صفحة', 'الصفحة', 'صفحه', 'الدور', 'دور', 'الفصل', 'فصل', 'الحلقة', 'حلقة',
  'سنة', 'السنة', 'سنه', 'الأوضة', 'أوضة', 'غرفة', 'الغرفة', 'شقة', 'الشقة', 'عمارة', 'العمارة', 'بوابة', 'البوابة', 'خط', 'الخط',
  'المادة', 'مادة', 'الخطوة', 'خطوة', 'نمرة', 'النمرة', 'كود', 'الكود', 'موديل', 'الموديل', 'اصدار', 'إصدار', 'نسخة', 'النسخة',
};

bool _constructOk(String word) => !_noConstruct.contains(word);

List<String>? _constructBefore(int n, String noun) {
  if (_scaleNouns.contains(noun)) {
    return (n % 100 == 0 && n >= 100 && n <= 900) ? numbers.constructForm(n) : null;
  }
  if (!_constructOk(noun) || (unitNouns.contains(noun) && numbers.construct.containsKey(n))) {
    return null;
  }
  return numbers.constructForm(n);
}

String _dateStr(Match m, String Function(List<String>, String) num, {bool iso = false}) {
  late final int d, mo;
  late final String y;
  if (iso) {
    y = m.group(1)!;
    mo = int.parse(m.group(3)!);
    d = int.parse(m.group(4)!);
  } else {
    d = int.parse(m.group(1)!);
    mo = int.parse(m.group(3)!);
    y = m.group(4)!;
  }
  if (!(d >= 1 && d <= 31 && mo >= 1 && mo <= 12)) return m.group(0)!;
  return num(
    [...numbers.cardinal(d), ...numbers.cardinal(mo), ...numbers.cardinal(int.parse(y))],
    m.group(0)!,
  );
}

String _numbers(String text, Slots slots) {
  String num(List<String> ipa, String disp, {bool pad = true}) =>
      slots.add(ipa, disp, numeric: true, pad: pad);

  for (final (pat, rep) in _operator) {
    text = text.replaceAllMapped(pat, (_) => rep);
  }
  text = text.replaceAllMapped(_dateIso, (m) => _dateStr(m, num, iso: true));
  text = text.replaceAllMapped(_date, (m) => _dateStr(m, num));
  text = text.replaceAllMapped(_plusPhone, (m) {
    final raw = m.group(1)!;
    return num(['zaːjid', ...numbers.digits(raw)], m.group(0)!);
  });
  text = text.replaceAllMapped(_phoneRun, (m) {
    final digitsOnly = m.group(1)!.replaceAll(RegExp(r'\D'), '');
    final groups = m.group(1)!.split(m.group(2)!);
    if (digitsOnly.length < 7 ||
        (m.group(2) == '.' && groups.length < 3) ||
        (groups[0] == '0' && groups.any((g) => g.length > 1))) {
      return m.group(0)!;
    }
    return num(numbers.digits(digitsOnly), m.group(1)!);
  });
  text = text.replaceAllMapped(_cueNumber, (m) {
    final need = (m.group(1)!.contains('كود') || m.group(1)!.contains('رمز')) ? 3 : 4;
    if (m.group(2)!.replaceAll(RegExp(r'\D'), '').length < need) return m.group(0)!;
    return m.group(1)! + num(numbers.digits(m.group(2)!), m.group(2)!);
  });
  text = text.replaceAllMapped(_callOn, (m) {
    final nxt = _nextWord.matchAsPrefix(text, m.end);
    if (nxt != null && _constructOk(nxt.group(1)!)) return m.group(0)!;
    return m.group(1)! + num(numbers.digits(m.group(2)!), m.group(2)!);
  });
  text = text.replaceAllMapped(_grouped, (m) {
    final raw = m.group(1)!.replaceAll(RegExp(r'\D'), '');
    return num(numbers.digits(raw), m.group(1)!);
  });
  text = text.replaceAllMapped(_card, (m) {
    final groups = m.group(1)!.split(RegExp(r'[ -]'));
    if (groups.toSet().length == 1 ||
        groups.every((g) {
          final v = int.tryParse(g);
          return v != null && v >= 1900 && v <= 2099;
        })) {
      return m.group(0)!;
    }
    return num(numbers.digits(m.group(1)!), m.group(1)!);
  });
  text = text.replaceAllMapped(_hotline, (m) {
    final nxt = _nextWord.matchAsPrefix(text, m.end);
    if (m.group(1)!.endsWith('00') ||
        (nxt != null && _constructOk(nxt.group(1)!))) {
      return m.group(0)!;
    }
    return num(numbers.digits(m.group(1)!), m.group(1)!);
  });
  text = text.replaceAllMapped(_bareAm, (m) {
    final h = int.parse(m.group(1)!);
    return (h >= 1 && h <= 12) ? '${m.group(1)}:00 ص' : m.group(0)!;
  });
  if (_timeContext.hasMatch(text)) {
    text = text.replaceAllMapped(_barePm, (m) {
      final h = int.parse(m.group(1)!);
      return (h >= 1 && h <= 12) ? '${m.group(1)}:00 م' : m.group(0)!;
    });
  }
  (List<String>, String) meridiem(Match m, int h) {
    final mer = (m.group(3) ?? '').trim();
    if (mer.isEmpty) return ([], '');
    if (mer == 'ص' || mer == 'م') {
      return (numbers.meridiem(h, mer == 'م'), '');
    }
    return ([], ' $mer');
  }

  text = text.replaceAllMapped(_time, (m) {
    final h = int.parse(m.group(1)!);
    final mi = int.parse(m.group(2)!);
    if (h > 24 || mi > 59) {
      return num([...numbers.cardinal(h), ...numbers.cardinal(mi)], m.group(0)!);
    }
    final (ipa, word) = meridiem(m, h);
    return num([...numbers.clock(h, mi), ...ipa], m.group(0)!) + word;
  });
  text = text.replaceAllMapped(_hourMeridiem, (m) {
    final h = int.parse(m.group(2)!);
    if (!(h >= 1 && h <= 24)) return m.group(0)!;
    final (ipa, word) = meridiem(m, h);
    return m.group(1)! +
        num([numbers.hourWords[h % 12 == 0 ? 12 : h % 12]!, ...ipa], m.group(2)!) +
        word;
  });
  text = text.replaceAllMapped(_score, (m) {
    final a = int.parse(m.group(1)!), b = int.parse(m.group(2)!);
    return num([...numbers.cardinal(a), ...numbers.cardinal(b)], m.group(0)!);
  });
  text = text.replaceAllMapped(_mixedFraction, (m) {
    final w = int.parse(m.group(1)!);
    final a = int.parse(m.group(2)!), b = int.parse(m.group(3)!);
    return num(
        [...numbers.cardinal(w), numbers.wa, ...numbers.fraction(a, b)], m.group(0)!);
  });
  text = text.replaceAllMapped(_fraction, (m) {
    final a = int.parse(m.group(1)!), b = int.parse(m.group(2)!);
    final prev = _prevWord.firstMatch(text.substring(0, m.start));
    if ((prev != null &&
            _dateBefore.contains(bare(prev.group(1)!)) &&
            a >= 1 && a <= 31 && b >= 1 && b <= 12) ||
        (a >= 1000 && b >= 1000)) {
      return num([...numbers.cardinal(a), ...numbers.cardinal(b)], m.group(0)!);
    }
    if (numbers.fractions.containsKey((a, b))) {
      return num(numbers.fraction(a, b), m.group(0)!);
    }
    if (b == 0 || (a >= 1 && a <= 31 && b >= 1 && b <= 12 && a > b)) {
      return num([...numbers.cardinal(a), ...numbers.cardinal(b)], m.group(0)!);
    }
    return num(numbers.fraction(a, b), m.group(0)!);
  });
  text = text.replaceAllMapped(_thousandsDecimal, (m) =>
      m.group(1)!.replaceAll(',', '') + m.group(2)!);
  text = text.replaceAllMapped(_thousandsComma, (m) {
    final v = int.parse(m.group(1)! + m.group(2)!.replaceAll(',', ''));
    return num(numbers.cardinal(v), m.group(0)!);
  });
  text = text.replaceAllMapped(_thousandsDot, (m) {
    final v = int.parse(m.group(1)! + m.group(2)!.replaceAll('.', ''));
    return num(numbers.cardinal(v), m.group(0)!);
  });
  text = text.replaceAllMapped(_scaledDecimal, (m) {
    final whole = m.group(1)!, frac = m.group(2)!, word = m.group(3)!;
    final scale = word.startsWith('مليون') || word.startsWith('ملايين')
        ? 1000000
        : word.startsWith('مليار')
            ? 1000000000
            : 1000;
    final x = double.parse('$whole.$frac') * scale;
    final half = numbers.decimalFraction[frac];
    if (half != null) {
      final head = int.parse(whole) != 0
          ? numbers.cardinal(int.parse(whole) * scale)
          : <String>[];
      return num(
          head.isNotEmpty
              ? [...head, numbers.wa, ...half]
              : [...half, ...numbers.cardinal(scale)],
          m.group(0)!);
    }
    final n = x.round();
    if (frac.length > 3 || (x - n).abs() > 1e-6 || (scale > 1000 && n % 1000 != 0)) {
      return m.group(0)!;
    }
    return num(numbers.cardinal(n), m.group(0)!);
  });
  text = text.replaceAllMapped(_moneyDecimal, (m) {
    final whole = int.parse(m.group(1)!);
    final cents = m.group(2)!;
    final cur = m.group(3)!;
    if (numbers.decimalFraction.containsKey(cents) || cents == '00') {
      return m.group(0)!;
    }
    final sub = num(numbers.cardinal(int.parse(cents)), cents) + ' ${_subunit[cur]}';
    if (whole == 0) return sub;
    return num(numbers.cardinal(whole), m.group(1)!) + ' $cur و$sub';
  });
  text = text.replaceAllMapped(_decimal, (m) =>
      num(numbers.decimal(m.group(1)!, m.group(2)!), m.group(0)!));
  text = text.replaceAllMapped(RegExp(r'%\s*(\d+)'), (m) => '${m.group(1)} %');
  text = text.replaceAllMapped(
      RegExp('$_numEnd\\s*%'), (_) => ' في المية ');
  text = text.replaceAll('%', ' ');
  text = text.replaceAllMapped(_degree, (m) {
    final n = int.parse(m.group(1)!);
    final c = (n >= 3 && n <= 10) ? numbers.construct[n] : null;
    return num(
        c != null ? [c, 'darɡaːt'] : [...numbers.cardinal(n), 'daraɡa'],
        m.group(0)!);
  });
  final score = _scoreContext.hasMatch(text);
  final hours = _hoursContext.hasMatch(text);
  text = text.replaceAllMapped(_range, (m) {
    final a = int.parse(m.group(1)!), b = int.parse(m.group(2)!);
    final isRange = !score && a > 0 && (b > a || (hours && b < a && a <= 12));
    final second = isRange ? glue('li', numbers.cardinal(b)) : numbers.cardinal(b);
    return num(numbers.cardinal(a), m.group(1)!) + num(second, m.group(2)!);
  });
  text = text.replaceAllMapped(_negative, (_) => ' ناقص ');
  text = text.replaceAllMapped(_leadingZero, (m) =>
      num(numbers.digits(m.group(1)!), m.group(1)!));
  text = text.replaceAllMapped(_long, (m) {
    final s = m.group(1)!;
    if (RegExp(r'^[1-9]0+$').hasMatch(s)) {
      return num(numbers.cardinal(int.parse(s)), s);
    }
    return num(numbers.digits(s), s);
  });
  text = text.replaceAllMapped(_yearSuffix, (m) {
    final yr = m.group(1) ?? m.group(2)!;
    final era = m.group(3)!;
    return yr +
        (era == 'م' ? ' ميلادي' : slots.add(['hiɡri'], 'هـ'));
  });
  for (final (pat, ipa) in _unitRes) {
    text = text.replaceAllMapped(
        pat, (m) => slots.add(ipa, m.group(0)!.trim()));
  }
  text = text.replaceAllMapped(_thousandWord, (m) {
    final n = int.parse(m.group(1)!);
    return n <= 999 ? '${n * 1000}' : m.group(0)!;
  });
  text = text.replaceAllMapped(_defNumber, (m) {
    final art = articleIpa[m.group(1)!]!;
    final n = int.parse(m.group(2)!);
    final nxt = _nextWord.matchAsPrefix(text, m.end);
    final prev = _prevWord.firstMatch(text.substring(0, m.start));
    List<String> words;
    final c = nxt != null ? _constructBefore(n, nxt.group(1)!) : null;
    if (c != null) {
      words = c;
    } else if (n >= 1 &&
        n <= 10 &&
        prev != null &&
        (prev.group(1)!.startsWith('ال') ||
            prev.group(1)!.startsWith('لل') ||
            prev.group(1)!.startsWith('بال'))) {
      words = [numbers.ordinals[n]!];
    } else {
      words = numbers.cardinal(n);
    }
    return num(glue(art, words), m.group(0)!);
  });
  text = text.replaceAllMapped(_cliticNumber, (m) {
    final n = int.parse(m.group(2)!);
    final nxt = _nextWord.matchAsPrefix(text, m.end);
    List<String>? words;
    if (nxt != null) words = _constructBefore(n, nxt.group(1)!);
    return num(
        glue(cliticIpa[m.group(1)!]!, words ?? numbers.cardinal(n)),
        m.group(0)!);
  });
  final out = StringBuffer();
  var pos = 0;
  for (final m in _integer.allMatches(text)) {
    if (m.start < pos) continue;
    out.write(text.substring(pos, m.start));
    final n = int.parse(m.group(0)!);
    List<String>? words;
    final hour = _hourWord.hasMatch(text.substring(0, m.start));
    final nxt = _nextWord.matchAsPrefix(text, m.end);
    final prev = _prevWord.firstMatch(text.substring(0, m.start));
    if (hour && n >= 1 && n <= 24) {
      words = [numbers.hourWords[n % 12 == 0 ? 12 : n % 12]!];
    } else if (prev != null && _labelBefore.contains(prev.group(1)!)) {
      words = null;
    } else if (nxt != null) {
      final c = _constructBefore(n, nxt.group(1)!);
      if (c != null) {
        words = c;
        if (nxt.group(1) != null &&
            _tPlural.containsKey(nxt.group(1)!) &&
            n <= 10) {
          out.write(num(words, m.group(0)!));
          out.write(slots.add([_tPlural[nxt.group(1)!]!], nxt.group(1)!));
          pos = nxt.end;
          continue;
        }
      }
    }
    out.write(num(words ?? numbers.cardinal(n), m.group(0)!));
    pos = m.end;
  }
  out.write(text.substring(pos));
  return out.toString().replaceAll(_decimalMark, ' ');
}

// ── 8. abbreviations ────────────────────────────────────────────────────────
final List<(RegExp, (String, String))> _title = [
  (RegExp('(?<![${arClass}])أ\\s*\\.\\s*د\\s*\\.?\\s*(?=[${arClass}])'),
      ('أستاذ دكتور', 'أستاذة دكتورة')),
  (RegExp('(?<![${arClass}])د\\s*[./]\\s*(?=[${arClass}])'), ('دكتور', 'دكتورة')),
  (RegExp('(?<![${arClass}])[أا]\\s*[./]\\s*(?=[${arClass}])'), ('أستاذ', 'أستاذة')),
  (RegExp('(?<![${arClass}])م\\s*[./]\\s*(?=[${arClass}])'), ('مهندس', 'مهندسة')),
  (RegExp('(?<![${arClass}])ك\\s*[./]\\s*(?=[${arClass}])'), ('كابتن', 'كابتن')),
];
final List<(RegExp, String)> _abbrev = [
  (RegExp('(?<![${arClass}])ق\\s*\\.\\s*م\\s*\\.?(?![$arClass])'), ' قبل الميلاد '),
  (RegExp('(?<![${arClass}])ص\\s*\\.\\s*ب\\s*\\.?(?![$arClass])'), ' صندوق بريد '),
  (RegExp('(?<![${arClass}])ج\\s*\\.\\s*م\\s*\\.\\s*ع\\s*\\.?(?![$arClass])'),
      ' جمهورية مصر العربية '),
  (RegExp('(?<![${arClass}])[اإ]لخ\\s*\\.?(?![$arClass])'), ' إلى آخره '),
  (RegExp('(?<![${arClass}])ش\\s*\\.\\s*(?=[${arClass}])'), 'شارع '),
];

String _fixedAbbreviations(String text) {
  for (final (pat, rep) in _abbrev) {
    text = text.replaceAllMapped(pat, (_) => rep);
  }
  return text;
}

String _abbreviations(String text, Set<String> femaleNames) {
  for (final (pat, (male, female)) in _title) {
    text = text.replaceAllMapped(pat, (m) {
      final nxt = RegExp('([${arClass}]+)').matchAsPrefix(text, m.end);
      return ((nxt != null && femaleNames.contains(nxt.group(1)!)) ? female : male) +
          ' ';
    });
  }
  return text;
}

// ── 9-11. symbols, elongation, particles ────────────────────────────────────
final RegExp _amp = RegExp(r'\s*&\s*');
final RegExp _dash = RegExp(
    "\\s*[\u2010-\u2015\u2212]+\\s*|\\s+-+\\s+|^\\s*-+\\s*|\\s*-+\\s*\$");
final RegExp _keep = RegExp(
    '[^${arClass}${harakatClass}${slotClass}\\s${RegExp.escape(clausePunct)}]+');
final RegExp _laugh = RegExp('(?<![${arClass}])(?:ه{3,}|(?:ها){2,}ه?)(?![$arClass])');
final RegExp _laughDrop = RegExp('(?<![${arClass}])(?:[هخ]{4,}|(?:هع){2,})(?![$arClass])');
final RegExp _stretchVowel = RegExp(r'([اويأإآى])\1{2,}');
final RegExp _stretchCons = RegExp('([${arClass}])\\1{2,}');
final RegExp _stretchMid = RegExp('(?<=[${arClass}])((?![لن])[${arClass}])\\1{2,}(?=[${arClass}])');
final RegExp _stretchLast =
    RegExp('(?<=[${arClass}][${arClass}])([${arClass}])\\1{2,}(?![$arClass$harakatClass])');
final RegExp _stretchFinal = RegExp(r'(?<=[\u0621-\u064A])اا+(?=\s|$)');
final RegExp _loneArticle = RegExp('(?<![${arClass}${harakatClass}])ال\\s+(?=[${arClass}])');
final RegExp _loneArticleEnd =
    RegExp('(?<![${arClass}${harakatClass}])ال(?![${arClass}${harakatClass}${slotClass}])');
final RegExp _particleSukun = RegExp('(?<![${arClass}])([بلفعوك])\u0652(?=\\s)');
final RegExp _bareParticle = RegExp(
    '(?<![${arClass}${harakatClass}${slotClass}])([بلفعوك])\\s+(?=[${arClass}][${arClass}${harakatClass}]|[${slotClass}])');
const Map<String, String> _particleMark = {
  'ب': '\u0650', 'ل': '\u0650', 'و': '\u0650', 'ف': '\u064e', 'ع': '\u064e', 'ك': '\u064e',
};
const Map<String, String> _letterName = {
  'ا': 'ألف', 'أ': 'ألف', 'إ': 'ألف', 'آ': 'ألف', 'ى': 'ألف',
  'ء': 'همزة', 'ؤ': 'همزة', 'ئ': 'همزة',
  'ب': 'باء', 'ت': 'تاء', 'ة': 'تاء', 'ث': 'ثاء', 'ج': 'جيم', 'ح': 'حاء',
  'خ': 'خاء', 'د': 'دال', 'ذ': 'ذال', 'ر': 'راء', 'ز': 'زاي', 'س': 'سين',
  'ش': 'شين', 'ص': 'صاد', 'ض': 'ضاد', 'ط': 'طاء', 'ظ': 'ظاء', 'ع': 'عين',
  'غ': 'غين', 'ف': 'فاء', 'ق': 'قاف', 'ك': 'كاف', 'ل': 'لام', 'م': 'ميم',
  'ن': 'نون', 'ه': 'هاء', 'و': 'واو', 'ي': 'ياء', 'پ': 'بيه', 'چ': 'تشيه',
  'ژ': 'جيه', 'ڤ': 'فيه', 'گ': 'جيه',
};
final RegExp _loneLetter = RegExp(
    '(?<![${arClass}${harakatClass}${slotClass}])([${arClass}])[$harakatClass]*(?![$arClass$harakatClass$slotClass])');
final RegExp _ws = RegExp(r'\s+');

const List<List<String>> phrases = [
  ['إن', 'شاء', 'الله'], ['ان', 'شاء', 'الله'], ['ما', 'شاء', 'الله'],
  ['الحمد', 'لله'], ['الله', 'أكبر'], ['والله', 'العظيم'], ['بسم', 'الله'],
  ['كل', 'سنة'], ['كتر', 'خيرك'],
];

final Map<String, List<List<String>>> _phraseFirst = {
  for (final p in phrases) p[0]: phrases.where((q) => q[0] == p[0]).toList(),
};

// ── _prepare ────────────────────────────────────────────────────────────────
(String, Slots, Map<String, int>) _prepare(
  String text,
  LatinTables latin,
  Map<String, String> nfkc,
  Set<String> femaleNames,
) {
  final stats = _emptyStats();
  final slots = Slots();
  text = _unicode(text, nfkc);
  final foreign = _nonArabicScript.allMatches(text).toList();
  if (foreign.isNotEmpty) {
    stats['script_stripped'] = foreign.length;
    text = text.replaceAllMapped(_nonArabicScript, (_) => ' ');
  }
  text = text.replaceAllMapped(_citation, (_) => ' ');
  text = text.replaceAllMapped(_sourceTag, (_) => ' ');
  text = text.replaceAllMapped(_quotes, (_) => ' ');
  text = text.replaceAllMapped(_apostrophe, (_) => ' ');
  text = text.replaceAllMapped(_emailUrl,
      (m) => slots.add(_urlIpa(m.group(0)!, latin), m.group(0)!));
  text = text.replaceAllMapped(_emoticon, (_) => ' ');
  text = text.replaceAllMapped(_degreeLatin, (_) => '°');
  text = text.replaceAllMapped(_kmh, (_) => ' كم/س');
  text = text.replaceAllMapped(_latinCue, (m) =>
      m.group(1)! +
      slots.add(numbers.digits(m.group(2)!), m.group(2)!, numeric: true));
  text = text.replaceAllMapped(_timesLatin, (_) => ' في ');
  text = text.replaceAllMapped(_versus, (_) => ' ضد ');
  text = text.replaceAllMapped(_latinTitle, (m) => '${m.group(1)} ');
  text = text.replaceAllMapped(_latinUnit, (m) {
    final n = m.group(1)!, u = m.group(2)!;
    if (u == 'g') {
      return (n == '2' || n == '3' || n == '4' || n == '5') ? m.group(0)! : '$n جم';
    }
    return '$n $u';
  });
  text = text.replaceAllMapped(_kilo, (m) {
    final n = m.group(1)!, k = m.group(2)!;
    if (k == 'K' && n.length == 1) return m.group(0)!;
    final x = double.parse(n) * (k == 'M' ? 1000000 : 1000);
    return x == x.truncateToDouble() ? x.toInt().toString() : m.group(0)!;
  });
  text = text.replaceAllMapped(_meridiemLatin, (m) =>
      '${m.group(1)}${m.group(2) ?? ':00'} ${m.group(3) != null ? 'ص' : 'م'}');
  text = text.replaceAllMapped(_phoneAbbrev, (_) => 'تليفون ');
  text = text.replaceAllMapped(
      _currencyBefore, (m) => '{${m.group(1)}}');
  text = text.replaceAllMapped(
      RegExp(r'\{([^}]*)\}\s*(\d[\d,.\uE0F0]*)'),
      (m) => ' ${m.group(2)}${m.group(1)} ');
  text = text.replaceAllMapped(_currencyAfter, (m) {
    final word = m.group(1) != null
        ? 'دولار'
        : m.group(2) != null
            ? 'يورو'
            : 'جنيه';
    return ' $word ';
  });
  text = text.replaceAllMapped(_currencyGulf,
      (m) => ' ${_gulfWord[m.group(1)!.toLowerCase()]} ');
  text = text.replaceAll('\$', ' ').replaceAll('€', ' ').replaceAll('£', ' ');
  text = text.replaceAllMapped(_latinOrdinal, (m) {
    final n = int.parse(m.group(1)!);
    final ipa = numbers.ordinals.containsKey(n)
        ? [numbers.ordinals[n]!]
        : numbers.cardinal(n);
    return slots.add(ipa, m.group(0)!, numeric: true);
  });
  text = text.replaceAllMapped(_tatweelProclitic, (m) => m.group(1)!);
  text = text.replaceAll('\u0640', '');
  text = text.replaceAllMapped(_latinToken, (m) {
    final tok = m.group(0)!;
    final ipa = latinToIpa(tok, latin);
    if (ipa.isEmpty) return ' ';
    stats['latin_transliterated'] = stats['latin_transliterated']! + 1;
    final glued = m.start > 0 &&
        RegExp('[$arClass$harakatClass]').hasMatch(text[m.start - 1]);
    return glued ? slots.add(ipa, tok, pad: false) + ' ' : slots.add(ipa, tok);
  });
  text = _fixedAbbreviations(text);
  text = _numbers(text, slots);
  text = _abbreviations(text, femaleNames);
  text = text.replaceAllMapped(_amp, (_) => ' و ');
  text = text.replaceAllMapped(_dash, (_) => ' , ');
  text = text.replaceAll('-', ' ');
  stats['symbols_stripped'] = _keep.allMatches(text).length;
  text = text.replaceAllMapped(_keep, (_) => ' ');
  text = text.replaceAllMapped(_laugh, (m) {
    final ipa = m.group(0)!.length >= 5 ? ['hahaha'] : ['haha'];
    return ' , ${slots.add(ipa, m.group(0)!)} , ';
  });
  text = text.replaceAllMapped(_laughDrop, (_) => ' ');
  text = text.replaceAllMapped(_stretchVowel, (m) => m.group(1)!);
  text = text.replaceAllMapped(_stretchLast, (m) => m.group(1)!);
  text = text.replaceAllMapped(_stretchMid, (m) => m.group(1)!);
  text = text.replaceAllMapped(_stretchCons, (m) => '${m.group(1)}${m.group(1)}');
  text = text.replaceAllMapped(_stretchFinal, (_) => 'ا');
  text = text.replaceAllMapped(_loneArticle, (_) => 'ال');
  text = text.replaceAllMapped(_loneArticleEnd, (_) => ' ');
  text = text.replaceAllMapped(_particleSukun, (m) => m.group(1)!);
  text = text.replaceAllMapped(
      _bareParticle, (m) => m.group(1)! + _particleMark[m.group(1)]! + ' ');
  text = text.replaceAllMapped(_loneLetter, (m) {
    final letter = m.group(1)!;
    if (_particleMark.containsKey(letter) &&
        m.group(0)!.contains(_particleMark[letter]!)) {
      return m.group(0)!;
    }
    return _letterName[letter] ?? letter;
  });
  return (text.replaceAll(_ws, ' ').trim(), slots, stats);
}

// ── clauses / units ─────────────────────────────────────────────────────────
final RegExp _clauseSplit = RegExp('[${RegExp.escape(clausePunct)}]+');
final RegExp _slotInWord = RegExp('[$slotClass]');
final RegExp _numSlotRe = RegExp('[$numSlotClass]');

const List<String> _loanPrefixes = [
  'وبال', 'وال', 'بال', 'فال', 'لل', 'كال', 'عال', 'ال', 'و', 'ب', 'ل', 'ف',
];

/// An Arabic-script loanword at words[i]: (words used, prefix, IPA words).
(int, String, List<String>)? _loan(
    List<String> words, int i, LatinTables latin) {
  final first = bare(words[i]);
  final nxt = i + 1 < words.length ? bare(words[i + 1]) : null;
  for (final prefix in ['', ..._loanPrefixes]) {
    if (prefix.isNotEmpty && !first.startsWith(prefix)) continue;
    final stem = first.substring(prefix.length);
    if (stem.isEmpty) continue;
    for (final (n, key) in [
      (2, nxt != null ? '$stem $nxt' : null),
      (1, stem),
    ]) {
      if (n == 1 && stem.length <= 3 && (prefix == 'ب' || prefix == 'ل' || prefix == 'ف')) {
        continue;
      }
      if (key != null && latin.arabicLoans.containsKey(key)) {
        var ipa = latin.arabicLoans[key]!.split(' ');
        if (prefix.isNotEmpty) {
          final pIpa = articleIpa[prefix] ?? cliticIpa[prefix];
          ipa = glue(pIpa!, ipa);
        }
        return (n, prefix, ipa);
      }
    }
  }
  return null;
}

List<Unit> _units(String clause, Slots slots, LatinTables latin,
    Map<String, String> variants) {
  final words = clause.split(' ');
  for (var j = words.length - 2; j >= 0; j--) {
    if (cliticIpa.containsKey(bare(words[j])) &&
        _numSlotRe.hasMatch(words[j + 1]) &&
        !RegExp('[$arClass]').hasMatch(slots.get(words[j + 1][0]).display)) {
      words[j] = bare(words[j]) + words[j + 1];
      words.removeAt(j + 1);
    }
  }
  final units = <Unit>[];
  var i = 0;
  while (i < words.length) {
    final w = words[i];
    final m = _slotInWord.firstMatch(w);
    if (m != null) {
      final s = slots.get(m.group(0)!);
      var prefix = bare(w.substring(0, m.start));
      var ipa = List<String>.of(s.ipa);
      if (articleIpa.containsKey(prefix)) {
        ipa = glue(articleIpa[prefix]!, ipa);
      } else if (cliticIpa.containsKey(prefix)) {
        ipa = glue(cliticIpa[prefix]!, ipa);
      } else if (prefix.isNotEmpty) {
        units.add(Unit(prefix, display: prefix));
        prefix = '';
      }
      if (ipa.isNotEmpty) {
        units.add(Unit(prefix + joiner,
            fixed: true,
            ipa: ipa,
            prefix: prefix,
            hand: s.hand,
            numeric: s.numeric,
            display: prefix + s.display));
      }
      final rest = w.substring(m.end);
      if (rest.isNotEmpty) words.insert(i + 1, rest);
      i += 1;
      continue;
    }
    final b = bare(w);
    final loan = _loan(words, i, latin);
    if (loan != null) {
      final (n, prefix, ipa) = loan;
      final txt = words.sublist(i, i + n).join(' ');
      units.add(Unit(prefix + joiner,
          fixed: true, ipa: ipa, prefix: prefix, hand: true, display: txt, loan: true));
      i += n;
      continue;
    }
    var matchedPhrase = false;
    for (final ph in _phraseFirst[b] ?? const <List<String>>[]) {
      if (i + ph.length <= words.length &&
          [for (var k = 0; k < ph.length; k++) bare(words[i + k])].join('\u0000') ==
              ph.join('\u0000')) {
        final txt = words.sublist(i, i + ph.length).join(' ');
        units.add(Unit(txt, display: txt));
        i += ph.length;
        matchedPhrase = true;
        break;
      }
    }
    if (matchedPhrase) continue;
    units.add(Unit(variants[w] ?? w, display: w));
    i += 1;
  }
  return units;
}

/// The normalizer: loads the asset tables once, then [analyse]s texts.
class ArzNormalize {
  ArzNormalize._(this.latin, this.nfkc, this.variants, this.femaleNames);

  final LatinTables latin;
  final Map<String, String> nfkc;
  final Map<String, String> variants;
  final Set<String> femaleNames;

  static Future<ArzNormalize> load(AssetLoader assets) async {
    final latin = await LatinTables.load(assets);
    final nfkcData = await assets.readJson('arz/nfkc_arabic.json');
    final variantsData = await assets.readJson('arz/variants.json');
    final namesData = await assets.readJson('arz/gender_names.json');
    return ArzNormalize._(
      latin,
      {for (final e in (nfkcData as Map).entries) e.key as String: e.value as String},
      {for (final e in (variantsData as Map).entries) e.key as String: e.value as String},
      {...(namesData['female_names'] as List).cast<String>()},
    );
  }

  /// Text -> clauses of units (the pipeline's entry point).
  Analysis analyse(String text) {
    if (text.trim().isEmpty) return Analysis([], '', _emptyStats());
    final (prepared, slots, stats) = _prepare(text, latin, nfkc, femaleNames);
    final clauses = <List<Unit>>[];
    for (final c in prepared.split(_clauseSplit)) {
      final us = _units(c, slots, latin, variants);
      if (us.isNotEmpty) clauses.add(us);
    }
    final display = clauses.expand((c) => c).map((u) => u.display).join(' ');
    return Analysis(clauses, display, stats);
  }

  /// The display-text view of [analyse] (what the user sees echoed back).
  (String, Map<String, int>) normalizeText(String text) {
    final a = analyse(text);
    return (a.display, a.stats);
  }
}
