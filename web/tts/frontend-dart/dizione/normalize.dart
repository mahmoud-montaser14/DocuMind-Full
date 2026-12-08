/// Text -> the words to say and the punctuation marks between them.
/// Port of `code/dizione/normalize.py`.
///
/// Everything that is not a plain word is turned into words here, by rule:
/// numbers, ordinals, money, dates, times, telephone numbers, units,
/// abbreviations, initialisms, symbols, chat spellings, version numbers,
/// codes and reference numbers, web addresses and file names.
/// Emoticons and emoji are dropped: they are neither read nor a pause.
/// A pronunciation can be given inline, `{HH AH0 L OW1}` or `{h ə l ˈoʊ}`,
/// alone or right after the word it replaces. Braces that hold anything else
/// are read as text.
///
/// The result is a list of [DWord] and [DPunct] tokens. Hand-written tables
/// in `data/` hold the abbreviations, units, chat spellings and file endings
/// (loaded via [DizioneTables]).
///
/// Notes on the port:
/// * Dart has no NFKC/NFKD: [_nfkcLatin] folds full-width ASCII and
///   ligatures; accents are folded by [_plainLetter].
/// * Python `re.fullmatch` is spelled `^(?:...)$` here.
/// * Dart RegExp supports the `(?-i:...)` used by the units pattern.
library;

import 'dart:math' as math;

import 'convert.dart';
import 'symbols.dart';
import 'tables.dart';

/// A word to say.
class DWord {
  DWord(this.text,
      {this.attach = false,
      this.raw = '',
      this.spell = false,
      this.phones});

  /// Letters and apostrophes, lower case.
  String text;

  /// Continues the previous word (hyphenated compound, parts of one token).
  bool attach;

  /// As written.
  String raw;

  /// Read letter by letter.
  bool spell;

  /// Pronunciation given inline by the user.
  List<(String, int)>? phones;

  DWord copyWith({
    String? text,
    bool? attach,
    String? raw,
    bool? spell,
    List<(String, int)>? phones,
  }) =>
      DWord(text ?? this.text,
          attach: attach ?? this.attach,
          raw: raw ?? this.raw,
          spell: spell ?? this.spell,
          phones: phones ?? this.phones);
}

/// A punctuation mark between words.
class DPunct {
  DPunct(this.mark);
  final String mark;
}

// Private-use characters that carry decisions through the rewriting of the text:
// letters to be named sit between _spell and _end, and an inline pronunciation
// is a single character (its number added to _inlineBase) between two _inline.
const String _spell = '\uE000';
const String _end = '\uE001';
const String _inlineMark = '\uE003';
const int _inlineBase = 0xE100;

const List<String> _ones = [
  'zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight',
  'nine', 'ten', 'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen',
  'sixteen', 'seventeen', 'eighteen', 'nineteen',
];
const List<String> _tens = [
  'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty',
  'ninety',
];
const List<String> _scales = [
  'thousand', 'million', 'billion', 'trillion', 'quadrillion', 'quintillion',
];
final Set<String> _numberWords = {..._ones, ..._tens, 'hundred'};
const Map<String, String> _ordinal = {
  'one': 'first',
  'two': 'second',
  'three': 'third',
  'five': 'fifth',
  'eight': 'eighth',
  'nine': 'ninth',
  'twelve': 'twelfth',
};
const List<String> _months = [
  'January', 'February', 'March', 'April', 'May', 'June', 'July', 'August',
  'September', 'October', 'November', 'December',
];
final Map<String, int> _monthNumber = {
  for (var i = 0; i < _months.length; i++) _months[i].toLowerCase().substring(0, 3): i + 1,
};
final String _monthPattern =
    '${_months.join('|')}|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec';
const Map<String, String> _dayNames = {
  'mon': 'Monday',
  'tue': 'Tuesday',
  'wed': 'Wednesday',
  'thu': 'Thursday',
  'fri': 'Friday',
  'sat': 'Saturday',
  'sun': 'Sunday',
};
const String _dayPattern =
    'Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|Thurs|Thur|Tues|Mon|Tue|Wed|Thu|Fri|Sat|Sun';
const Map<String, (String, String, String, String)> _currency = {
  r'$': ('dollar', 'dollars', 'cent', 'cents'),
  '£': ('pound', 'pounds', 'penny', 'pence'),
  '€': ('euro', 'euros', 'cent', 'cents'),
  '¥': ('yen', 'yen', '', ''),
  '₹': ('rupee', 'rupees', 'paisa', 'paise'),
  'USD': ('dollar', 'dollars', 'cent', 'cents'),
  'EUR': ('euro', 'euros', 'cent', 'cents'),
  'GBP': ('pound', 'pounds', 'penny', 'pence'),
  'JPY': ('yen', 'yen', '', ''),
  'INR': ('rupee', 'rupees', 'paisa', 'paise'),
  'CHF': ('Swiss franc', 'Swiss francs', 'centime', 'centimes'),
  'CAD': ('Canadian dollar', 'Canadian dollars', 'cent', 'cents'),
  'AUD': ('Australian dollar', 'Australian dollars', 'cent', 'cents'),
  'CNY': ('yuan', 'yuan', '', ''),
};
const String _currencyCodes = 'USD|EUR|GBP|JPY|INR|CHF|CAD|AUD|CNY';
const Map<String, String> _scaleLetter = {
  'k': 'thousand',
  'm': 'million',
  'b': 'billion',
  'bn': 'billion',
  't': 'trillion',
};
const Map<int, (String, String)> _fraction = {
  2: ('half', 'halves'),
  4: ('quarter', 'quarters'),
};
const Map<String, String> _symbolWords = {
  '&': 'and',
  '@': 'at',
  '+': 'plus',
  '=': 'equals',
  '%': 'percent',
  '×': 'times',
  '÷': 'divided by',
  '±': 'plus or minus',
  '©': 'copyright',
  '§': 'section',
  '°': 'degrees',
  '≥': 'greater than or equal to',
  '≤': 'less than or equal to',
  '≠': 'not equal to',
  '≈': 'approximately',
  '∞': 'infinity',
  '√': 'square root of',
  'π': 'pi',
};
const Map<String, String> _comparisons = {
  '>=': 'greater than or equal to',
  '<=': 'less than or equal to',
  '!=': 'not equal to',
};
// Capitals read letter by letter although they also spell a word.
const Set<String> _initialisms = {
  'US', 'IT', 'AI', 'ID', 'UN', 'EU', 'UK', 'LA', 'AD', 'BC', 'AM', 'PM',
  'OS', 'PE', 'PA', 'MA', 'LED', 'SAT', 'RIP', 'ER', 'RAF', 'SAS', 'UPS',
};
// Words after an amount that show it does not describe a noun: "the $500 will be returned".
const Set<String> _notANoun = {
  'will', 'would', 'is', 'was', 'are', 'were', 'has', 'had', 'have', 'can',
  'could', 'should', 'may', 'might', 'must', 'shall', 'did', 'does', 'do',
  'to', 'for', 'in', 'on', 'at', 'of', 'from', 'and', 'or', 'but', 'nor',
  'that', 'which', 'who', 'whom', 'whose', 'i', 'you', 'he', 'she', 'we',
  'they', 'it', 'me', 'him', 'them', 'us', 'back', 'each', 'a', 'an', 'the',
  'per', 'now', 'today', 'yesterday', 'tomorrow', 'already', 'more', 'less',
  'extra', 'plus', 'off', 'only', 'as', 'by', 'with', 'so', 'then', 'if',
  'when', 'every', 'monthly', 'weekly', 'yearly', 'annually', 'daily',
  'later', 'instead', 'too', 'again', 'upfront', 'up', 'down', 'out', 'over',
  'under', 'into', 'onto', 'than', 'before', 'after', 'since', 'until',
  'while', 'because', 'just', 'still', 'also', 'even', 'here', 'there',
  'this', 'these', 'those', 'what', 'where', 'how', 'why', 'worth', 'apiece',
  'total', 'altogether', 'being', 'been', 'not', 'no', 'cash',
};
const Set<String> _pageLike = {'p', 'pp', 'fig', 'vol', 'ch', 'sec'};
const Set<String> _capitalPairs = {
  'OK', 'OH', 'HI', 'YO', 'UH', 'UM', 'AH', 'HA', 'OW', 'OX', 'EH', 'OI',
  'HM', 'MM', 'SH', 'EX',
};
// Sounds written without a vowel. "Ss" among them, or alone, is a hiss ("Sh! Ss! Tsk!").
const Set<String> _sounds = {
  'sh', 'shh', 'ss', 'zz', 'hm', 'hmm', 'mm', 'tsk', 'psst', 'pfft', 'hmph',
  'psh', 'pssh',
};
// A comparison between two values is said with "is": "67 > 66" is "sixty seven
// is greater than sixty six", "see if b>a" is "see if B is greater than A".
const String _is = '\uE006';
final RegExp _comparedRe = RegExp(
    r'(?<gap>[ \t]?)(?<sign>>=|<=|!=|[<>≥≤≠])\k<gap>');
final RegExp _valueBefore =
    RegExp(r"(?:(?<![\w.,])\d[\d.,]*%?|(?<![\w'’.-])[A-Za-z]|[)\]])$");
final RegExp _valueAfter =
    RegExp(r"(?:[-+]?[$£€¥₹]?\d[\d.,]*%?(?!\w)|\.\d|[A-Za-z](?![\w'’])|[(\[])");
const Set<String> _clauseOpeners = {
  'if', 'elif', 'while', 'when', 'whenever', 'where', 'whether', 'that',
  'because', 'since', 'as', 'and', 'or', 'but', 'so', 'then', 'think',
  'thinks', 'thought', 'know', 'knows', 'say', 'says', 'said', 'suppose',
  'assume', 'means', 'implies', 'hence', 'thus', 'therefore', 'although',
  'though', 'unless', 'until', 'once', 'else', 'also', 'clearly',
  'obviously', 'indeed', 'here', 'now', 'again', 'first', 'next', 'finally',
  'similarly', 'otherwise', 'however', 'moreover',
};
// "A", "a" and the small letters chat writes for a word ("k", "u", "r") are read
// as words. Beside a sign or alone in brackets they stand for something and are
// named: "a=10", "b>a", "k = k + 1", "(a)". After "=" or a spaced sign the letter
// must not open a phrase ("mode = a set of notes").
const String _sign = r'[<>+*/^≤≥≠≈×÷±]';
const String _spacedSign = r' [<>+*≤≥≠≈×÷±] ';
const String _noPhrase =
    r"(?![\w'’-]|\s+(?!(?:and|or|then|if|when|where|while|for|is|are|was|but|so|in|to)\b)[A-Za-z])";
final List<RegExp> _letterPlaces = [
  RegExp(r"(?<![\w'’.-])(?<letter>[Aakur])(?=" + _is + r"?\s?[<>!=]?=)"),
  RegExp(r"[<>!=]?=\s?(?<letter>[Aakur])" + _noPhrase),
  RegExp(r"(?<![\w'’.-])(?<letter>[Aakur])(?=" +
      _is +
      r"?" +
      _sign +
      r"(?:[\w($]|\.\d))"),
  RegExp(r"(?<=[\w)" + _is + r"]" + _sign + r")(?<![Ww]/)(?<letter>[Aakur])(?![\w'’-])"),
  RegExp(r"(?<![\w'’.-])(?<letter>[Aakur])(?=" +
      _is +
      r"?" +
      _spacedSign +
      r"(?:[A-Za-z]|\d[\d.,]*)(?![\w'’]))"),
  RegExp(r"(?<![\w'’.])(?:[A-Za-z]|\d[\d.,]*)" +
      _is +
      r"?" +
      _spacedSign +
      r"(?<letter>[Aakur])" +
      _noPhrase),
  RegExp(r"(?<=\()(?<letter>[Aakur])(?=\)|, )"),
  RegExp(r"(?<=, )(?<letter>[Aakur])(?=\))"),
  RegExp(r"(?:(?<=\s)|^)(?<letter>[akur])(?=\)\s)"),
];
// "<b>", "</p>", "<your name>", "Vec<u64>", "map<int, int>": angle brackets that
// enclose something. The "<" and ">" that are left may compare two things.
final RegExp _angles = RegExp(r"(?<![\w)" +
    _end +
    _is +
    r"])<[A-Za-z0-9/!?][^<>(){}+*;|\n]*>"
    r"|(?<=[\w" +
    _end +
    _is +
    r"])<[^<>(){}+*;|\n]{1,80}>(?![\w$])"
    r"|</?[A-Za-z][\w-]+/?>");
const String _angleMark = '\uE005';

String _withoutAngles(String text) {
  /// `text` with the angle brackets that enclose something replaced by a
  /// mark, one for one, the inner ones first.
  while (text.contains('<') && text.contains('>')) {
    final marked = text.replaceAllMapped(
        _angles,
        (m) =>
            '$_angleMark${m.group(0)!.substring(1, m.group(0)!.length - 1)}$_angleMark');
    if (marked == text) break;
    text = marked;
  }
  return text;
}

// "<" or ">" with no space on either side: "b>a", "x<5", "p<.05". It is read as a
// comparison when a figure stands on one side, or a single letter or a bracket on
// both. "File>Open" and "M>Train" are not comparisons.
final RegExp _joinedComparison = RegExp(r"(?<=[\w)" +
    _end +
    _is +
    r"])[<>](?=[\w(" +
    _spell +
    r"]|\.\d| minus \d)");
final RegExp _figureBefore = RegExp(r"(?<![\w.,])\d[\d.,]*%?$");
final RegExp _figureAfter = RegExp(r"(?:\d[\d.,]*%?(?!\w)|\.\d| minus \d)");
final RegExp _letterBefore =
    RegExp(r"(?:(?<![\w'’.])[A-Za-z]|[)" + _end + r"])$");
final RegExp _letterAfter =
    RegExp(r"(?:[A-Za-z](?![\w'’])|[(" + _spell + r"])");
const Set<String> _sentenceStarters = {
  'the', 'he', 'she', 'it', 'i', 'we', 'they', 'this', 'that', 'there',
  'but', 'and', 'in', 'on', 'at', 'a', 'an', 'if', 'when', 'what', 'why',
  'how', 'who', 'my', 'our', 'you', 'then', 'so', 'now', 'after', 'before',
  'however',
};
const Set<String> _yearContext = {
  'in', 'since', 'by', 'from', 'until', 'till', 'before', 'after', 'during',
  'around', 'circa', 'of', 'year', 'early', 'late', 'mid', 'summer',
  'winter', 'spring', 'fall', 'autumn', 'class',
};
const Set<String> _cardinalAfter = {
  'war', 'chapter', 'part', 'book', 'volume', 'act', 'scene', 'section',
  'phase', 'type', 'class', 'level', 'stage', 'title', 'article',
  'appendix', 'world',
};
const Set<String> _labelled = {
  'plan', 'vitamin', 'grade', 'type', 'option', 'class', 'section', 'part',
  'team', 'group', 'exhibit', 'appendix', 'point', 'model', 'series',
  'hepatitis', 'level',
};
const Map<String, int> _roman = {
  'II': 2, 'III': 3, 'IV': 4, 'VI': 6, 'VII': 7, 'VIII': 8, 'IX': 9,
  'XI': 11, 'XII': 12, 'XIII': 13, 'XIV': 14, 'XV': 15, 'XVI': 16,
  'XVII': 17, 'XVIII': 18, 'XIX': 19, 'XX': 20, 'XXI': 21, 'XXII': 22,
  'XXIII': 23, 'XXIV': 24, 'XXV': 25,
};
const Set<String> _leadingApostrophe = {
  "'em", "'tis", "'twas", "'til", "'cause", "'bout", "'round", "'n",
};
/// Dart strings are UTF-16, so an astral-plane range such as U+1F000–U+1FAFF
/// cannot sit in one character class (its surrogate halves make the range
/// run backwards). The two astral ranges are written as surrogate pairs;
/// the BMP ranges stay as they are. Same set as Python `_EMOJI`.
final RegExp _emoji = RegExp(
    r'(?:\uD83C[\uDC00-\uDFFF]|\uD83D[\uDC00-\uDEFF]|\uD83C[\uDDE6-\uDDFF]|[☀-➿←-⇿⬀-⯿️‍⃣])+');
final RegExp _emoticon = RegExp(
    r"(?<![A-Za-z0-9])(?:[:;=]['^-]?[DPpOo3|/\\*\]\[}{><]+|[)(\]\[][-^']?[:;=]|<3+|</3|\^_?\^|-_-|[oO]_[oO]|>_<|T_T|\\o/|:'[()])(?![A-Za-z0-9])"
    r"|[:;]['^-]?[)(]+"
    r"|(?<![A-Za-z0-9)])=['^-]?[)(]+|=['^-]?[)(]+(?![A-Za-z0-9(.$-])"
    r"|(?<=[A-Za-z]{2})<3+(?![.,]?\d)");

// Words that say what the number after them is. A telephone number, a PIN or a
// reference is read digit by digit; an amount is not.
const Set<String> _phoneWords = {
  'call', 'dial', 'ring', 'phone', 'telephone', 'tel', 'mobile', 'cell',
  'fax', 'hotline', 'text', 'sms', 'whatsapp',
};
const Set<String> _phoneLinks = {
  'to', 'on', 'at', 'or', 'us', 'me', 'him', 'her', 'them', 'back',
};
const Set<String> _pinWords = {
  'code', 'pin', 'extension', 'ext', 'passcode', 'password', 'zip',
  'postcode', 'cvv', 'cvc', 'otp',
};
const Set<String> _strongWords = {
  'number', 'id', 'reference', 'ref', 'serial', 'account', 'tracking',
  'booking', 'confirmation',
};
const Set<String> _weakWords = {
  'order', 'ticket', 'invoice', 'case', 'claim', 'policy', 'receipt',
  'transaction', 'parcel', 'shipment', 'container', 'payment',
  'reservation', 'membership', 'customer', 'batch', 'lot', 'item', 'job',
  'issue', 'bug', 'request',
};
const Set<String> _linkWords = {
  'is', 'was', 'are', 'were', 'ends', 'ending', 'in', 'with', 'starts',
  'starting', 'begins', 'beginning',
};
const Set<String> _notCounted = {
  'is', 'was', 'has', 'does', 'goes', 'ships', 'arrives', 'departs',
  'leaves', 'shows', 'needs', 'blocks', 'remains', 'includes', 'contains',
  'says', 'reads', 'starts', 'ends', 'closes', 'opens', 'runs', 'takes',
  'comes', 'this', 'his', 'its', 'us', 'as', 'yes', 'plus', 'minus', 'less',
};
const Set<String> _numbered = {
  'ref', 'reference', 'serial', 'account', 'order', 'invoice', 'tracking',
  'part', 'model', 'phone', 'tel', 'fax', 'id', 'room', 'flight', 'case',
  'ticket', 'policy', 'licence', 'license', 'booking', 'customer', 'vat',
  'tax', 'reg', 'registration',
};
const Set<String> _dateBefore = {
  'on', 'dated', 'due', 'until', 'till', 'by', 'since', 'from', 'before',
  'after', 'for', 'shipped', 'delivered', 'arriving', 'arrives', 'arrive',
  'arrived', 'expires', 'expired', 'ends', 'ending', 'starts', 'starting',
  'begins', 'beginning', 'monday', 'tuesday', 'wednesday', 'thursday',
  'friday', 'saturday', 'sunday', 'mon', 'tue', 'tues', 'wed', 'thu',
  'thur', 'thurs', 'fri', 'sat', 'sun',
};
const Set<int> _classicFractions = {2, 3, 4, 5, 6, 8, 10, 16, 32, 64, 100};
const Set<String> _ratioWords = {
  'ratio', 'ratios', 'scale', 'odds', 'aspect', 'mix', 'split', 'proportion',
};
const Set<String> _durationWords = {
  'lasted', 'took', 'duration', 'runtime', 'recording', 'video', 'clip',
  'track', 'lap', 'pace', 'length', 'long',
};
const Set<String> _clockWords = {
  'window', 'slot', 'open', 'opens', 'opening', 'hours', 'shift', 'session',
  'served', 'service', 'available', 'booked', 'appointment', 'delivery',
  'arrive', 'arrives', 'arriving',
};
const Set<String> _capitalWords = {
  'IN', 'ON', 'AT', 'TO', 'OF', 'BY', 'OR', 'IS', 'AS', 'IF', 'NO', 'SO',
  'WE', 'HE', 'MY', 'ME', 'DO', 'GO', 'UP', 'AN', 'AM', 'PM', 'BE', 'IT',
  'US', 'THE', 'AND', 'FOR', 'BUT', 'NOT', 'ALL',
};
const Set<String> _shortWords = {
  'my', 'to', 'in', 'on', 'of', 'go', 'up', 'no', 'do', 'me', 'we', 'us',
  'it', 'is', 'at', 'by', 'be', 'so', 'or', 'an', 'as', 'if', 'he', 'hi',
  'ok',
};
const String _zones =
    'ET|CT|MT|PT|EST|EDT|CST|CDT|MST|MDT|PST|PDT|GMT|UTC|BST|CET|CEST|IST|AEST|AEDT|JST';
const String _sizes = 'XXXL|XXL|XXS|XL|XS|S|M|L';
const String _lengths =
    r'mm|cm|km|m|ft|in|inch|inches|feet|foot|metres?|meters?|yards?|yd|px|pixels?';
// Before a number these mean a version: its parts are read as whole numbers ("three point twelve").
const String _versioned =
    'version|ver|release|firmware|patch|kernel|build|python|node|nodejs|ios|ipados|macos|watchos|tvos|android|'
    'chrome|firefox|safari|java|php|ruby|rust|swift|kotlin|golang|django|rails|react|angular|vue|docker|'
    'kubernetes|ubuntu|debian|fedora|windows|linux|postgres|postgresql|mysql|redis|numpy|pytorch|tensorflow|cuda|'
    'xcode|gcc|clang|unity|minecraft|typescript|bluetooth|usb|hdmi|opengl|vulkan|directx|'
    'upgrade[ds]?|update[ds]?|downgrade[ds]?';
const Map<String, String> _separators = {
  '.': 'dot',
  '/': 'slash',
  '@': 'at',
  '-': 'dash',
  '_': 'underscore',
  ':': 'colon',
  '=': 'equals',
  '&': 'and',
  '+': 'plus',
};
const String _halfDayRe = r"(?:\s?([AaPp])\.[Mm]\.?|\s?([AaPp])[Mm]\b)";
const String _amount =
    r'(?<whole>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?<fraction>\d+))?';
final RegExp _moneyRe = RegExp(
    r"(?:(?<![\w.])(?<minus>-)\s?)?(?<symbol>[$£€¥₹]|(?<![A-Za-z])(?:" +
        _currencyCodes +
        r")(?![A-Za-z]))\s?"
        r"(?<inner>-)?" +
        _amount +
        r"(?:\s?(?<scale>thousand|million|billion|trillion|bn|[kKmMbB])(?![A-Za-z]))?");
// A currency written after the amount: "20 €", "20€", "12.50 EUR". Those who write
// it there often part the thousands with spaces: "750 000 $".
const String _signAfter =
    r"[$£€¥₹](?![\w$£€¥₹])|(?:" + _currencyCodes + r")(?![A-Za-z])";
final RegExp _moneyAfter = RegExp(
    r"(?:(?<![\w.])(?<minus>-)\s?)?(?<![\w.,^])"
    r"(?<whole>\d{1,3}(?:,\d{3})+|[1-9]\d{0,2}(?: \d{3})+|\d+)(?:\.(?<fraction>\d+))?"
    r"\s?(?<symbol>" +
        _signAfter +
        r")");
final RegExp _rangeBeforeSign = RegExp(
    r"(?<![\w.,-])(\d[\d,]*(?:\.\d+)?)-(?=\d[\d,]*(?:\.\d+)?\s?(?:" +
        _signAfter +
        r"))");
// Figures written the continental way: a point between the thousands and a comma
// before the decimals ("1.299,50"). Without the points a comma is a decimal
// comma only next to a currency or a percent sign ("€12,50", "0,99 €", "3,5%")
// or before a unit ("1,5 kg", see `_decimalComma`); "1,2 and 3" stays a list.
final RegExp _continentalRe =
    RegExp(r"(?<![\w.,])([1-9]\d{0,2}(?:\.\d{3})+),(\d{1,2})(?!\d|[.,]\d)");
final RegExp _commaAfterSign = RegExp(
    r"((?:[$£€¥₹]|(?<![A-Za-z])(?:" +
        _currencyCodes +
        r"))\s?-?\d+),(\d{1,2})(?!\d|[.,]\d)");
final RegExp _commaBeforeSign = RegExp(
    r"(?<![\w.,])(\d+),(\d{1,2})(?=\s?(?:%|" + _signAfter + r"))");
// "$x = 2$", "$3 + 5 = 8$": the sign after the last figure closes a formula, it is
// not a currency written after an amount. A formula opens with a sign before a
// letter, or before a figure or a space when a "=" or the like follows; "from $5
// to 30$" is two prices, and the sign in "5 $, 10 $" opens nothing. The closing
// sign becomes a mark no rule knows, so the rest is read as it was before.
const String _formulaSign = '\uE004';
final RegExp _formulaEnd = RegExp(
    r"(?<![\w$])(?<!\d\s)\$(?:(?=[^\s\d$.,;:!?)])[^$\n]{0,80}"
    r"|(?=\d)[^$\n]{0,80}[=^_\\{}+*/<>][^$\n]{0,80}"
    r"|(?=\s)[^$\n]{0,80}[=^_\\{}+*<>][^$\n]{0,80})\d\s?\$(?![\w$])");
final RegExp _vulgarRe = RegExp(
    r"(?<![\d.,/])(?:(\d+)\s?)?([½⅓⅔¼¾⅕⅖⅗⅘⅙⅚⅐⅛⅜⅝⅞⅑⅒])");
const Map<String, (int, int)> _vulgarValues = {
  '½': (1, 2), '⅓': (1, 3), '⅔': (2, 3), '¼': (1, 4), '¾': (3, 4),
  '⅕': (1, 5), '⅖': (2, 5), '⅗': (3, 5), '⅘': (4, 5), '⅙': (1, 6),
  '⅚': (5, 6), '⅐': (1, 7), '⅛': (1, 8), '⅜': (3, 8), '⅝': (5, 8),
  '⅞': (7, 8), '⅑': (1, 9), '⅒': (1, 10),
};
final RegExp _addressRe = RegExp(
    r'''(?<url>(?:https?://|www\.)[^\s<>"']+)'''
    r'''|(?<mail>[\w.+-]+@[\w-]+(?:\.[\w-]+)+)'''
    r'''|(?<file>(?<![\w@./-])(?<folder>/?(?:[\w~-]+/)+)?(?<stem>[\w-]+(?:\.[\w-]+)*)\.(?<ending>[A-Za-z][A-Za-z0-9]{0,9})'''
    r'''(?![\w-])(?<path>/[^\s<>"']*)?)''');
final RegExp _dayRangeRe = RegExp(r'\b(' +
    _dayPattern +
    '|' +
    _monthPattern +
    r')\b(\.?)\s?[-–]\s?(' +
    _dayPattern +
    '|' +
    _monthPattern +
    r')\b(\.?)');
final RegExp _ratioRe =
    RegExp(r"(?<![\d:.,])(\d{1,3}):(\d{1,3}(?:,\d{3})+|\d+)(?![\d:]|[.,]\d)");
final RegExp _codeRe =
    RegExp(r"(?<![\w.,/-])(#)?([A-Za-z0-9]+(?:-[A-Za-z0-9]+)+)(?![\w-]|[.,]\d)");
final RegExp _slashed =
    RegExp(r"(?<![\w.,/-])(\d+(?:/\d+){2,})(?![\w/]|[.,]\d)");
// Dart RegExp has no conditional groups, so Python's
// `(?(lead)(?: (?<trail>...)...)?)` is spelled out as two alternatives
// (with-lead / without-lead) with distinct group names.
final RegExp _groupedRe = RegExp(
    r"(?<![\w.,:/#+-])(?:(?<plusA>\+)?(?<lead>[A-Z]{2}) (?<coreA>[A-Z0-9]*\d[A-Z0-9]*(?: [A-Z0-9]*\d[A-Z0-9]*)+)(?: (?<trail>[A-Z]{2})(?![\w]))?"
    r"|(?<plusB>\+)?(?<coreB>[A-Z0-9]*\d[A-Z0-9]*(?: [A-Z0-9]*\d[A-Z0-9]*)+))"
    r"(?![\w]|[.,:/-]\d|\s?[%°])");
final RegExp _gluedRe = RegExp(
    r"(?<![\w'.])(?=[A-Za-z0-9]*[A-Za-z])(?=[A-Za-z0-9]*\d)[A-Za-z0-9]+(?![\w']|\.\d)");

// Words whose accent is the only sign of how they are read: without it "résumé" is "resume".
const Map<String, String> _accentDecides = {
  'résumé': 'R EH1 Z AH0 M EY2',
  'resumé': 'R EH1 Z AH0 M EY2',
  'exposé': 'EH2 K S P OW0 Z EY1',
  'rosé': 'R OW0 Z EY1',
  'pâté': 'P AA0 T EY1',
  'maté': 'M AA1 T EY2',
  'saké': 'S AA1 K EY2',
  'lamé': 'L AA0 M EY1',
};
final RegExp _accented = RegExp(
    r'\b(' + _accentDecides.keys.join('|') + r')(s?)\b',
    caseSensitive: false);
const Map<String, String> _letterForms = {
  'ß': 'ss', 'æ': 'ae', 'Æ': 'Ae', 'œ': 'oe', 'Œ': 'Oe', 'ø': 'o',
  'Ø': 'O', 'đ': 'd', 'ł': 'l', 'Ł': 'L',
};

/// An accented Latin letter without its accent ("café" is in the dictionary
/// as "cafe"). Other characters are left alone.
String _plainLetter(String char) {
  if (char.codeUnitAt(0) < 128 || !RegExp(r'[A-Za-z]').hasMatch(char)) {
    // ASCII, or not a letter at all (combining marks are dropped).
    if (char.codeUnitAt(0) >= 0x300 && char.codeUnitAt(0) <= 0x36F) return '';
    return char;
  }
  if (_letterForms.containsKey(char)) return _letterForms[char]!;
  return _accentFoldDart(char);
}

/// NFKD-style accent fold for the Latin-1 / Latin Extended-A letters the
/// normalizer can meet (Dart has no NFKD).
String _accentFoldDart(String char) {
  const fold = {
    'à': 'a', 'á': 'a', 'â': 'a', 'ã': 'a', 'ä': 'a', 'å': 'a', 'ā': 'a',
    'ă': 'a', 'ą': 'a', 'è': 'e', 'é': 'e', 'ê': 'e', 'ë': 'e', 'ē': 'e',
    'ĕ': 'e', 'ė': 'e', 'ę': 'e', 'ě': 'e', 'ì': 'i', 'í': 'i', 'î': 'i',
    'ï': 'i', 'ĩ': 'i', 'ī': 'i', 'ĭ': 'i', 'į': 'i', 'ı': 'i', 'ò': 'o',
    'ó': 'o', 'ô': 'o', 'õ': 'o', 'ö': 'o', 'ō': 'o', 'ŏ': 'o', 'ő': 'o',
    'ù': 'u', 'ú': 'u', 'û': 'u', 'ü': 'u', 'ũ': 'u', 'ū': 'u', 'ŭ': 'u',
    'ů': 'u', 'ű': 'u', 'ų': 'u', 'ý': 'y', 'ÿ': 'y', 'ŷ': 'y', 'ç': 'c',
    'ć': 'c', 'ĉ': 'c', 'ċ': 'c', 'č': 'c', 'ñ': 'n', 'ń': 'n', 'ņ': 'n',
    'ň': 'n', 'ś': 's', 'ŝ': 's', 'ş': 's', 'š': 's', 'ź': 'z', 'ż': 'z',
    'ž': 'z', 'ĝ': 'g', 'ğ': 'g', 'ġ': 'g', 'ģ': 'g', 'ĥ': 'h', 'ĵ': 'j',
    'ķ': 'k', 'ĺ': 'l', 'ļ': 'l', 'ľ': 'l', 'ŀ': 'l', 'ŕ': 'r', 'ŗ': 'r',
    'ř': 'r', 'ţ': 't', 'ť': 't', 'ŧ': 't', 'ð': 'd', 'þ': 't',
    'À': 'A', 'Á': 'A', 'Â': 'A', 'Ã': 'A', 'Ä': 'A', 'Å': 'A', 'Ā': 'A',
    'Ă': 'A', 'Ą': 'A', 'È': 'E', 'É': 'E', 'Ê': 'E', 'Ë': 'E', 'Ē': 'E',
    'Ĕ': 'E', 'Ė': 'E', 'Ę': 'E', 'Ě': 'E', 'Ì': 'I', 'Í': 'I', 'Î': 'I',
    'Ï': 'I', 'Ĩ': 'I', 'Ī': 'I', 'Ĭ': 'I', 'Į': 'I', 'Ò': 'O', 'Ó': 'O',
    'Ô': 'O', 'Õ': 'O', 'Ö': 'O', 'Ō': 'O', 'Ŏ': 'O', 'Ő': 'O', 'Ù': 'U',
    'Ú': 'U', 'Û': 'U', 'Ü': 'U', 'Ũ': 'U', 'Ū': 'U', 'Ŭ': 'U', 'Ů': 'U',
    'Ű': 'U', 'Ų': 'U', 'Ý': 'Y', 'Ŷ': 'Y', 'Ç': 'C', 'Ć': 'C', 'Ĉ': 'C',
    'Ċ': 'C', 'Č': 'C', 'Ñ': 'N', 'Ń': 'N', 'Ņ': 'N', 'Ň': 'N', 'Ś': 'S',
    'Ŝ': 'S', 'Ş': 'S', 'Š': 'S', 'Ź': 'Z', 'Ż': 'Z', 'Ž': 'Z', 'Ĝ': 'G',
    'Ğ': 'G', 'Ġ': 'G', 'Ģ': 'G', 'Ĥ': 'H', 'Ĵ': 'J', 'Ķ': 'K', 'Ĺ': 'L',
    'Ļ': 'L', 'Ľ': 'L', 'Ŀ': 'L', 'Ŕ': 'R', 'Ŗ': 'R', 'Ř': 'R', 'Ţ': 'T',
    'Ť': 'T', 'Ŧ': 'T', 'Ð': 'D', 'Þ': 'T',
  };
  return fold[char] ?? char;
}

/// NFKC for the compatibility characters the normalizer can meet: full-width
/// ASCII and ligatures (Dart has no NFKC).
String _nfkcLatin(String text) {
  const ligatures = {
    'ﬀ': 'ff', 'ﬁ': 'fi', 'ﬂ': 'fl', 'ﬃ': 'ffi', 'ﬄ': 'ffl', 'ﬅ': 'st',
    'ﬆ': 'st',
  };
  final buf = StringBuffer();
  for (final c in text.split('')) {
    final code = c.codeUnitAt(0);
    if (ligatures.containsKey(c)) {
      buf.write(ligatures[c]);
    } else if (code >= 0xFF01 && code <= 0xFF5E) {
      buf.writeCharCode(code - 0xFEE0); // full-width ASCII -> ASCII
    } else if (code == 0x3000) {
      buf.write(' ');
    } else {
      buf.write(c);
    }
  }
  return buf.toString();
}

/// Python `re.match`: anchored at the start of the string.
Match? _reMatch(RegExp pattern, String text) =>
    pattern.matchAsPrefix(text);

// ---- numbers as words ------------------------------------------------------

/// `1234` -> `"one thousand two hundred thirty four"`.
String cardinal(int number) {
  if (number < 0) return 'minus ${cardinal(-number)}';
  if (number < 20) return _ones[number];
  if (number < 100) {
    final tens = number ~/ 10;
    final ones = number % 10;
    return _tens[tens - 2] + (ones != 0 ? ' ${_ones[ones]}' : '');
  }
  if (number < 1000) {
    final hundreds = number ~/ 100;
    final rest = number % 100;
    return '${_ones[hundreds]} hundred${rest != 0 ? ' ${cardinal(rest)}' : ''}';
  }
  if (number >= math.pow(1000, _scales.length + 1)) return digits(number.toString());
  final parts = <String>[];
  var remaining = number;
  for (var power = _scales.length; power >= 1; power--) {
    final divisor = math.pow(1000, power).toInt();
    final count = remaining ~/ divisor;
    remaining = remaining % divisor;
    if (count != 0) parts.add('${cardinal(count)} ${_scales[power - 1]}');
  }
  if (remaining != 0) parts.add(cardinal(remaining));
  return parts.join(' ');
}

String ordinal(int number) {
  final words = cardinal(number).split(' ');
  final last = words.last;
  words[words.length - 1] = _ordinal[last] ??
      (last.endsWith('y')
          ? '${last.substring(0, last.length - 1)}ieth'
          : '${last}th');
  return words.join(' ');
}

String digits(String text, [String zero = 'zero']) => [
      for (final c in text.split(''))
        if (RegExp(r'\d').hasMatch(c))
          c == '0' ? zero : _ones[int.parse(c)]
    ].join(' ');

/// The way a year is said: 1984, 1905, 1900, 2005, 2026.
String year(int number) {
  if (number < 1000 || number > 2999) return cardinal(number);
  final high = number ~/ 100;
  final low = number % 100;
  if (low == 0) {
    return high % 10 == 0 ? cardinal(number) : '${cardinal(high)} hundred';
  }
  if (high == 20 && low < 10) return 'two thousand ${_ones[low]}';
  return cardinal(high) + (low < 10 ? ' oh ${_ones[low]}' : ' ${cardinal(low)}');
}

/// A number read two digits at a time, the way model numbers are: 4070
/// "forty seventy", 9001 "ninety oh one", 720 "seven twenty".
String pairs(int number) {
  final high = number ~/ 100;
  final low = number % 100;
  if (number < 100 || number > 9999 || (low == 0 && (high < 10 || high % 10 == 0))) {
    return cardinal(number);
  }
  if (low == 0) return '${cardinal(high)} hundred';
  return cardinal(high) + (low < 10 ? ' oh ${_ones[low]}' : ' ${cardinal(low)}');
}

/// An unsigned number as written: `1,234`, `3.14`, `007`.
String numberWords(String text) {
  final whole = text.replaceAll(',', '');
  final dot = whole.indexOf('.');
  final wholePart = dot >= 0 ? whole.substring(0, dot) : whole;
  final fraction = dot >= 0 ? whole.substring(dot + 1) : '';
  if (fraction.isNotEmpty) {
    return '${wholePart.isNotEmpty ? cardinal(int.parse(wholePart)) : ''} point ${digits(fraction)}'.trim();
  }
  if ((wholePart.length > 1 && wholePart.startsWith('0')) || wholePart.length > 18) {
    return digits(wholePart);
  }
  return cardinal(int.parse(wholePart));
}

/// `2:03:45` as a length of time: "two hours, three minutes and forty five seconds".
String duration(int hours, int minutes, int seconds) {
  final parts = <String>[];
  for (final (count, name) in [(hours, 'hour'), (minutes, 'minute'), (seconds, 'second')]) {
    if (count != 0) parts.add('${cardinal(count)} $name${count == 1 ? '' : 's'}');
  }
  if (parts.length < 2) return parts.isNotEmpty ? parts[0] : 'zero seconds';
  return '${parts.sublist(0, parts.length - 1).join(', ')} and ${parts.last}';
}

String _pluralOf(String words) {
  /// Plural of a spelled number, for decades: "nineteen nineties".
  final idx = words.lastIndexOf(' ');
  final head = idx >= 0 ? words.substring(0, idx) : '';
  var last = idx >= 0 ? words.substring(idx + 1) : words;
  last = last.endsWith('y')
      ? '${last.substring(0, last.length - 1)}ies'
      : '${last}s';
  return '${head.isNotEmpty ? '$head ' : ''}$last';
}

String _fractionWords(int top, int bottom, {bool article = false}) {
  /// "three quarters", "one half"; after a whole number "a half", "an eighth".
  final (one, many) = _fraction[bottom] ?? (ordinal(bottom), '${ordinal(bottom)}s');
  if (top != 1) return '${cardinal(top)} $many';
  return '${article ? ('aeiou'.contains(one[0]) ? 'an ' : 'a ') : 'one '}$one';
}

String _versionPart(String part) =>
    /// One part of a version number: "4" four, "12" twelve, "03" zero three, "129" one two nine.
    part.length > 2 ? digits(part) : numberWords(part);

String _minor(String part) =>
    /// The part after the point of a version: "12" twelve, "04" oh four.
    part.startsWith('0') ? digits(part, 'oh') : cardinal(int.parse(part));

bool _shortNumber(String text) {
  /// A number in a code that is said as a number: one or two digits, or a round one (B-12, KX-300).
  if (text.startsWith('0')) return false;
  return text.length <= 2 || text.substring(1).split('').toSet().length == 1 && text.substring(1).startsWith('0');
}

String _spelled(String letters) => '$_spell$letters$_end';

List<String> _before(String text, int position, [int count = 4]) {
  /// The words just before [position] in the same clause, in lower case.
  final start = position - 80 < 0 ? 0 : position - 80;
  final clause = text.substring(start, position).split(RegExp(r'[.!?;…]\s|[()"]')).last;
  final words = [for (final m in RegExp(r'[A-Za-z]+').allMatches(clause)) m.group(0)!.toLowerCase()];
  return words.length > count ? words.sublist(words.length - count) : words;
}

String? _identifier(String text, int position) {
  /// What the words before a number say it is: `"phone"`, `"pin"`,
  /// `"strong"` (a number, an ID, a reference), `"weak"` (an order, a
  /// ticket), `"enter"` or null.
  final words = _before(text, position);
  if (words.isEmpty) return null;
  if (_phoneWords.contains(words.last) ||
      (_phoneLinks.contains(words.last) &&
          words
              .sublist(words.length - 3 < 0 ? 0 : words.length - 3,
                  words.length - 1)
              .any(_phoneWords.contains))) {
    return 'phone';
  }
  var index = words.length - 1;
  while (index > 0 && _linkWords.contains(words[index])) {
    index--;
  }
  for (final (kind, group) in [
    ('phone', _phoneWords),
    ('pin', _pinWords),
    ('strong', _strongWords),
    ('weak', _weakWords),
  ]) {
    if (group.contains(words[index])) return kind;
  }
  return words.last == 'enter' ? 'enter' : null;
}

String _decimalComma(String text) =>
    /// "1,5" before a unit is one number: a comma with one or two digits after
    /// it does not part thousands. "1,250" is left as it is.
    RegExp(r'^\d+,\d{1,2}$').hasMatch(text) ? text.replaceAll(',', '.') : text;

String _addressDigits(String text) {
  /// Digits inside a file name or an address: 3, 2026, 0412.
  if (text.length <= 2 && !(text.length == 2 && text[0] == '0')) {
    return cardinal(int.parse(text));
  }
  if (text.length == 4) {
    final n = int.parse(text);
    if (n >= 1900 && n <= 2099) return year(n);
  }
  return digits(text);
}

// ---- rewriting -------------------------------------------------------------

class DizioneNormalizer {
  DizioneNormalizer(this.tables, [bool Function(String)? isWord])
      : isWord = isWord ?? ((_) => true) {
    final names = [
      ...tables.units.keys,
      ...tables.exactUnits.keys,
    ].map((u) => RegExp.escape(u)).toList()
      ..sort((a, b) =>
          b.length != a.length ? b.length - a.length : a.compareTo(b));
    _unitNames = names.join('|');
    _unit = RegExp(
        r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?:[-–](\d[\d,]*(?:\.\d+)?))?\s?(" +
            _unitNames +
            r")(?![A-Za-z])(\.(?=\s+(?-i:[a-z])))?",
        caseSensitive: false);
    _area = RegExp(
        r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s?(km|cm|mm|m|ft|mi|yd|in)([²³])");
    _areaPlain = RegExp(
        r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s?(km|cm|mm|m|ft)([23])(?![\w])");
  }

  final DizioneTables tables;

  /// `isWord(spelling)` tells whether the dictionary knows a spelling
  /// (used for capitals and chat forms).
  final bool Function(String) isWord;

  late final String _unitNames;
  late final RegExp _unit;
  late final RegExp _area;
  late final RegExp _areaPlain;
  List<(String, List<(String, int)>)> inline = [];
  bool dayFirst = false;
  bool dated = false;

  // -- pieces of the text that are not words --

  String _amount(String symbol, String whole, String? fraction,
      String? scale, {bool beforeNoun = false}) {
    final (one, many0, cent, cents0) = _currency[symbol]!;
    var many = many0;
    var cents = cents0;
    if (beforeNoun) {
      // "a $5 fee": five dollar fee
      many = one;
      cents = cent;
    }
    if (scale != null && scale.isNotEmpty) {
      final scaled = _scaleLetter[scale.toLowerCase()] ?? scale.toLowerCase();
      return '${numberWords(whole + (fraction != null ? '.$fraction' : ''))} $scaled $many';
    }
    if (fraction != null &&
        (fraction.length > 2 || cent.isEmpty)) {
      return '${numberWords('$whole.$fraction')} $many';
    }
    final amount = int.parse(whole);
    final change = int.parse((fraction ?? '0').padRight(2, '0'));
    final parts = <String>[];
    if (amount != 0 || change == 0) {
      parts.add('${cardinal(amount)} ${amount == 1 ? one : many}');
    }
    if (change != 0 && cent.isNotEmpty) {
      parts.add('${cardinal(change)} ${change == 1 ? cent : cents}');
    }
    return parts.join(' and ');
  }

  static String _continental(Match match) {
    /// "1.299,50" as "1,299.50". Four groups that could be an internet address are left alone.
    final groups = match.group(1)!.split('.');
    if (groups.length == 4 &&
        groups.every((g) => int.parse(g) <= 255)) {
      return match.group(0)!;
    }
    return '${groups.join(',')}.${match.group(2)!}';
  }

  bool _beforeNoun(Match match) {
    /// True when an amount describes the noun after it: "a $5 fee", "the $3 million
    /// deal", "an $8bn contract". "the $500 will be", "a $5 or $10 fee" are not.
    final before = RegExp(
            r"(?:^|[\s(])(a|an|the|this|that|your|my|our|their|his|her|its)\s+$",
            caseSensitive: false)
        .firstMatch(match.input.substring(0, match.start));
    final after = _reMatch(RegExp(r"\s+([a-z]+)\b(?!['’])"),
        match.input.substring(match.end));
    if (before == null || after == null || _notANoun.contains(after.group(1)!)) {
      return false;
    }
    if (before.group(1)!.toLowerCase() == 'a' ||
        before.group(1)!.toLowerCase() == 'an') {
      return !(after.group(1)!.endsWith('ed') ||
          after.group(1)!.endsWith('ly'));
    }
    final word = after.group(1)!; // "the $500 deposited", "your $50 remaining" are amounts
    return !(word.endsWith('ed') ||
            word.endsWith('ing') ||
            word.endsWith('ly')) &&
        (!word.endsWith('s') || word.endsWith('ss'));
  }

  String _money(Match match) {
    final reg = match as RegExpMatch;
    final whole =
        reg.namedGroup('whole')!.replaceAll(',', '').replaceAll(' ', '');
    final words = _amount(
        reg.namedGroup('symbol')!,
        whole,
        reg.namedGroup('fraction'),
        reg.namedGroup('scale'),
        beforeNoun: _beforeNoun(match));
    final minus = reg.namedGroup('minus') != null ||
        reg.namedGroup('inner') != null;
    return '${minus ? ' minus ' : ' '}$words ';
  }

  static String _halfDay(Match match, String? dotted, String? plain) {
    /// " A M" or " P M" as letters. A full stop that closes "p.m." is kept
    /// as a sentence end only when a new sentence follows.
    if (dotted == null && plain == null) return '';
    final following = match.input.substring(match.end).trimLeft();
    final first = _reMatch(RegExp(r"[A-Za-z']+"), following);
    final closes = dotted != null &&
        match.group(0)!.endsWith('.') &&
        (following.isEmpty ||
            (following[0] == following[0].toUpperCase() &&
                following[0] != following[0].toLowerCase() &&
                first != null &&
                _sentenceStarters.contains(first.group(0)!.toLowerCase())));
    return '${_spell}${(dotted ?? plain)!.toUpperCase()}M$_end${closes ? ' .' : ''} ';
  }

  String _time(Match match) {
    final hour = int.parse(match.group(1)!);
    final minute = int.parse(match.group(2)!);
    final second = match.group(3);
    final half = match.group(4) ?? match.group(5);
    final before = _before(match.input, match.start, 3);
    if (second != null && half == null && !(before.isNotEmpty && before.last == 'at')) {
      return ' ${duration(hour, minute, int.parse(second))} '; // 2:03:45 is a length of time
    }
    if (hour > 24 && second == null && half == null) {
      final after = _reMatch(
          RegExp(r'\s*([A-Za-z]+)'), match.input.substring(match.end));
      if (before.toSet().intersection(_durationWords).isNotEmpty ||
          (after != null && _durationWords.contains(after.group(1)!.toLowerCase()))) {
        return ' ${duration(0, hour, minute)} '; // 48:12 long
      }
      return ' ${cardinal(hour)} ${minute < 10 ? 'oh ' : ''}${cardinal(minute)} ';
    }
    if (hour > 24) return match.group(0)!;
    var words = cardinal(hour);
    if (minute == 0) {
      if (half != null) {
        // pass
      } else if (hour == 0) {
        words = 'midnight';
      } else if (hour > 12) {
        words += ' hundred'; // 20:00
      } else {
        words += " o'clock";
      }
    } else {
      words += '${minute < 10 ? ' oh ' : ' '}${cardinal(minute)}';
    }
    if (second != null) {
      words += ' and ${cardinal(int.parse(second))} ${int.parse(second) == 1 ? 'second' : 'seconds'}';
    }
    return ' $words ' + _halfDay(match, match.group(4), match.group(5));
  }

  String _dotTime(Match match) {
    /// "6.30" as a time of day where the words around say so: "at 7.15", "6.30 in
    /// the morning", "until 10.45 tonight". "at 6.25 percent", "at 7.15 each" stay figures.
    final hour = int.parse(match.group(1)!);
    final minute = int.parse(match.group(2)!);
    final following = match.input.substring(match.end);
    if (hour < 1 || hour > 23) return match.group(0)!;
    if (_reMatch(
            RegExp(
                r"\s?(?:in the (?:morning|afternoon|evening)|at night|tonight|this (?:morning|afternoon|evening)|o'clock)\b",
                caseSensitive: false),
            following) !=
        null) {
      return '$hour:${match.group(2)!}';
    }
    final before = _before(match.input, match.start, 1);
    if (before.isNotEmpty &&
        (before.last == 'at' || before.last == 'until' || before.last == 'till') &&
        minute % 5 == 0 &&
        _reMatch(
                RegExp(
                    r"\s*(?:$|[.,;:!?)—]|(?:and|or|to|on|in|the|we|i|you|he|she|they|it|tomorrow|today|tonight|sharp|every|when)\b)",
                    caseSensitive: false),
                following) !=
            null) {
      return '$hour:${match.group(2)!}';
    }
    return match.group(0)!;
  }

  static String _shortYears(Match match) {
    /// "1939-45" is nineteen thirty nine to forty five; "1984-12" (lower) is no range of years.
    final first = int.parse(match.group(1)!);
    final last = int.parse(match.group(2)!);
    if (last <= first % 100) {
      return ' ${numberWords(match.group(1)!)} to ${numberWords(match.group(2)!)} ';
    }
    return ' ${year(first)} to ${last < 10 ? 'oh ${_ones[last]}' : cardinal(last)} ';
  }

  String _dotTimes(Match match) {
    /// "9.30 to 11.30" where the words before say it is a time of day.
    final following = match.input.substring(match.end);
    if (int.parse(match.group(1)!) > 23 ||
        int.parse(match.group(4)!) > 23 ||
        _before(match.input, match.start).toSet().intersection(_clockWords).isEmpty ||
        _reMatch(
                RegExp(
                    r"\s?(?:%|percent|million|billion|" +
                        _unitNames +
                        r")(?![A-Za-z])",
                    caseSensitive: false),
                following) !=
            null) {
      return match.group(0)!;
    }
    return '${match.group(1)!}:${match.group(2)!}${match.group(3)!}${match.group(4)!}:${match.group(5)!}';
  }

  String _ratio(Match match) {
    /// 16:9, 3:1, 1:25,000. Two digits after the colon are a time unless the words say "ratio".
    final first = match.group(1)!;
    final second = match.group(2)!;
    if (first.length <= 2 && second.length == 2 && '012345'.contains(second[0])) {
      final after = _reMatch(
          RegExp(r'\s*([A-Za-z]+)'), match.input.substring(match.end));
      if (!(_before(match.input, match.start, 3).toSet().intersection(_ratioWords).isNotEmpty ||
          (after != null && _ratioWords.contains(after.group(1)!.toLowerCase())))) {
        return match.group(0)!;
      }
    }
    return ' ${numberWords(first)} to ${numberWords(second)} ';
  }

  String? _date(int month, int day,
      {String? yearText, bool the = false, bool plain = false}) {
    if (month < 1 || month > 12 || day < 1 || day > 31) return null;
    String words;
    if (plain) {
      // "March 20" as written: "March twenty" ("March 20th" and "March 20, 2026" read the ordinal)
      words = '${_months[month - 1]} ${cardinal(day)}';
    } else {
      words = the
          ? 'the ${ordinal(day)} of ${_months[month - 1]}'
          : '${_months[month - 1]} ${ordinal(day)}';
    }
    if (yearText != null) {
      final y = int.parse(yearText);
      words += ' ${yearText.length == 4 ? year(y) : '${y < 10 ? 'oh ' : ''}${cardinal(y)}'}';
    }
    return ' $words ';
  }

  String _slashDate(Match match) {
    var first = int.parse(match.group(1)!);
    var second = int.parse(match.group(2)!);
    if ((first > 12 && second <= 12) || (dayFirst && second <= 12)) {
      final tmp = first;
      first = second;
      second = tmp; // day first
    }
    return _date(first, second, yearText: match.group(3)) ??
        match.group(0)!;
  }

  String _dotDate(Match match) {
    /// 15.11.2026: dates written with full stops put the day first.
    var day = int.parse(match.group(1)!);
    var month = int.parse(match.group(2)!);
    if (month > 12 && day <= 12) {
      final tmp = day;
      day = month;
      month = tmp;
    }
    return _date(month, day, yearText: match.group(3)) ??
        match.group(0)!;
  }

  String _dayMonth(Match match) {
    /// "22 February", "5 Jan. 2026". The stop after a short month name is dropped; any other one ends the sentence.
    final month = match.group(2)!;
    final spoken = _date(_monthNumber[month.toLowerCase().substring(0, 3)]!,
        int.parse(match.group(1)!),
        yearText: match.group(4),
        the: true);
    if (spoken == null) return match.group(0)!;
    return '$spoken${match.group(3) != null && _months.contains(month) ? '. ' : ''}';
  }

  String _daysOfMonth(Match match) {
    /// "3-17 November" and "November 3-17".
    final monthFirst = RegExp(r'[A-Za-z]').hasMatch(match.group(1)![0]);
    final month = monthFirst ? match.group(1)! : match.group(3)!;
    final firstText = monthFirst ? match.group(2)! : match.group(1)!;
    final secondText = monthFirst ? match.group(3)! : match.group(2)!;
    final first = int.parse(firstText);
    final second = int.parse(secondText);
    if (first < 1 || first > 31 || second < 1 || second > 31) {
      return match.group(0)!;
    }
    final name = _months[_monthNumber[month.toLowerCase().substring(0, 3)]! - 1];
    final words = monthFirst
        ? '$name ${ordinal(first)} to ${ordinal(second)}'
        : 'the ${ordinal(first)} to the ${ordinal(second)} of $name';
    return ' $words${match.group(4) != null ? ' ${year(int.parse(match.group(4)!))}' : ''} ';
  }

  String _dayRange(Match match) {
    /// "Mon.-Fri.", "Jan-Mar": from one day or month to another.
    final names = <String>[];
    for (final name in [match.group(1)!, match.group(3)!]) {
      final key = name.toLowerCase();
      names.add(tables.abbreviations.containsKey(key)
          ? tables.abbreviations[key]!.$2
          : (_dayNames[key] ?? name));
    }
    final following = match.input.substring(match.end).trimLeft();
    final first = _reMatch(RegExp(r"[A-Za-z']+"), following);
    final ends = match.group(4) != null &&
        (following.isEmpty ||
            (following[0] == following[0].toUpperCase() &&
                following[0] != following[0].toLowerCase() &&
                first != null &&
                _sentenceStarters.contains(first.group(0)!.toLowerCase())));
    return '${names[0]} to ${names[1]}${ends ? ' .' : ''}';
  }

  String? _shortDate(Match match) {
    /// "14/03", "12/10" as a day of the year, or null when it is a fraction.
    final firstText = match.group(1)!;
    final secondText = match.group(2)!;
    if (firstText.length > 2 || secondText.length > 2) return null;
    var first = int.parse(firstText);
    var second = int.parse(secondText);
    final before = _before(match.input, match.start);
    if (first >= 1 && first <= 12 && second >= 20 && second <= 49 && before.contains('card')) {
      return ' ${_months[first - 1]} ${year(2000 + second)} '; // a card that expires 08/27
    }
    final last = before.isNotEmpty ? before.last : '';
    final classic = first < second && _classicFractions.contains(second); // 1/2, 3/4, 7/10
    final zero = (firstText.length == 2 && firstText[0] == '0') ||
        (secondText.length == 2 && secondText[0] == '0');
    if (!(zero ||
        (first > 12 && first <= 31 && second <= 12 && !(first == 24 && second == 7)) ||
        (_dateBefore.contains(last) && (!classic || last == 'on')) ||
        (dated && !classic && first != second))) {
      return null;
    }
    if (first > 12 || (dayFirst && second <= 12)) {
      final tmp = first;
      first = second;
      second = tmp; // day first
    }
    return _date(first, second);
  }

  String _fraction(Match match) {
    final spoken = _shortDate(match);
    if (spoken != null) return spoken;
    final top = int.parse(match.group(1)!);
    final bottom = int.parse(match.group(2)!);
    if ((top == 24 && bottom == 7) || top == bottom) {
      return ' ${cardinal(top)} ${cardinal(bottom)} '; // twenty four seven, fifty fifty
    }
    if (top <= 0 || top >= 100 || bottom <= 1 || bottom > 100) {
      return ' ${cardinal(top)} over ${cardinal(bottom)} ';
    }
    return ' ${_fractionWords(top, bottom)} ';
  }

  String _mixedFraction(Match match) {
    /// "2 1/2": two and a half.
    final top = int.parse(match.group(2)!);
    final bottom = int.parse(match.group(3)!);
    if (top <= 0 || top >= bottom) return match.group(0)!;
    return ' ${numberWords(match.group(1)!)} and ${_fractionWords(top, bottom, article: true)} ';
  }

  String _vulgar(Match match) {
    /// "½" and "1½". Runs before the text is normalised, which would turn "1½" into "11/2".
    final (top, bottom) = _vulgarValues[match.group(2)!]!;
    if (match.group(1) == null) {
      return ' $top/$bottom ';
    }
    return ' ${cardinal(int.parse(match.group(1)!))} and ${_fractionWords(top, bottom, article: true)} ';
  }

  String _phone(Match match) {
    final reg = match as RegExpMatch;
    final groups = [
      for (var i = 1; i <= reg.groupCount; i++) match.group(i)
    ].whereType<String>().toList();
    return ' ${groups.map((g) => g == '800' ? 'eight hundred' : digits(g, 'oh')).join(', ')} ';
  }

  String _measure(Match match) {
    final unit = match.group(3)!;
    final names = tables.exactUnits[unit] ??
        tables.units[unit.toLowerCase()];
    final afterUnit =
        match.end - (match.group(4) != null ? 1 : 0);
    final nextChar = afterUnit < match.input.length
        ? match.input[afterUnit]
        : '';
    if (names == null ||
        (unit.length == 1 && ['-', "'", '/'].contains(nextChar))) {
      return match.group(0)!;
    }
    final (one, many) = names;
    final value = _decimalComma(match.group(1)!);
    final upper = match.group(2) != null
        ? _decimalComma(match.group(2)!)
        : null;
    if (upper != null) {
      return ' ${numberWords(value)} to ${numberWords(upper)} $many ';
    }
    return ' ${numberWords(value)} ${value == '1' || value == '1.0' ? one : many} ';
  }

  String _square(Match match) {
    /// "120 m²", "3 m3": square and cubic measures.
    final unit = match.group(2)!;
    final (one, many) = unit == 'in'
        ? ('inch', 'inches')
        : tables.exactUnits[unit] ?? tables.units[unit]!;
    final kind = match.group(3) == '²' || match.group(3) == '2'
        ? 'square'
        : 'cubic';
    final value = _decimalComma(match.group(1)!);
    return ' ${numberWords(value)} $kind ${value == '1' || value == '1.0' ? one : many} ';
  }

  bool _counted(String text, int end) {
    /// True when a plural noun follows a number: it is then an amount, not a reference.
    final after =
        _reMatch(RegExp(r'\s*([A-Za-z]+)'), text.substring(end));
    if (after == null) return false;
    final word = after.group(1)!.toLowerCase();
    if (['people', 'men', 'women', 'children', 'feet', 'miles'].contains(word)) {
      return true;
    }
    return word.length > 3 &&
        word.endsWith('s') &&
        !word.endsWith('ss') &&
        !_notCounted.contains(word) &&
        isWord(word.substring(0, word.length - 1));
  }

  String _number(Match match, String text) {
    final value = match.group(0)!;
    final plain = value.replaceAll(',', '');
    if (!plain.contains('.') &&
        !value.contains(',') &&
        !plain.startsWith('0') &&
        plain.length > 2) {
      final kind = _identifier(text, match.start);
      final limit = {
        'phone': 3,
        'pin': 3,
        'strong': 4,
        'enter': 4,
        'weak': 5,
      }[kind] ?? 7;
      if (plain.length >= limit &&
          !(kind == null && plain.endsWith('000')) &&
          !(kind == 'enter' &&
              plain.length == 4 &&
              int.parse(plain) >= 1900 &&
              int.parse(plain) <= 2099) &&
          !((kind == null || kind == 'phone' || kind == 'weak') &&
              _counted(text, match.end))) {
        return ' ${digits(plain, kind == 'phone' ? 'oh' : 'zero')} '; // a reference, not an amount
      }
    }
    if (!plain.contains('.') &&
        !value.contains(',') &&
        plain.length == 4 &&
        !plain.startsWith('0')) {
      final number = int.parse(plain);
      final beforeStart = match.start - 24 < 0 ? 0 : match.start - 24;
      final before = RegExp(r'[A-Za-z]+')
          .allMatches(text.substring(beforeStart, match.start))
          .map((m) => m.group(0)!)
          .toList();
      final after =
          _reMatch(RegExp(r'\s*([A-Za-z]+)'), text.substring(match.end));
      final counted = after != null &&
          RegExp(r"(?:[^s]s|people|men|women|children|feet|miles)$")
              .hasMatch(after.group(1)!.toLowerCase());
      final datedFlag = before.isNotEmpty &&
          (_yearContext.contains(before.last.toLowerCase()) ||
              _monthNumber.containsKey(before.last.toLowerCase().substring(0, before.last.length < 3 ? before.last.length : 3)));
      final model = RegExp(r"(?<![A-Za-z])([A-Z]{2,5}) $")
          .firstMatch(text.substring(0, match.start));
      if (model != null &&
          !_capitalWords.contains(model.group(1)!) &&
          !counted) {
        return ' ${pairs(number)} '; // RTX 4070, ISO 9001
      }
      if ((number >= 1100 && number <= 1999) ||
          (number >= 2000 && number <= 2099 && (datedFlag || !counted)) ||
          (number > 1000 && number < 1100 && datedFlag && !counted)) {
        // "in 1066"
        return ' ${year(number)} ';
      }
    }
    return ' ${numberWords(value)} ';
  }

  // -- codes and reference numbers --

  bool _readsAsWord(String letters) {
    /// Letters inside a code that are a word to say, not letters to name: SAVE-20.
    final lower = letters.toLowerCase();
    if (lower.length < 3 || !isWord(lower)) return false;
    return lower.length > 3 ||
        ['s', 'es', 'ed', 'ing'].any((e) => isWord(lower + e));
  }

  static String _alnum(String group, [String zero = 'zero']) {
    /// A group that mixes letters and digits: the letters are named, the digits read one by one.
    return [
      for (final m in RegExp(r'[A-Za-z]+|\d+').allMatches(group))
        m.group(0)!.contains(RegExp(r'\d'))
            ? digits(m.group(0)!, zero)
            : _spelled(m.group(0)!)
    ].join(' ');
  }

  static String _digitGroups(List<String> groups, [String zero = 'zero']) {
    /// Groups of digits with a short break between them. Small numbers stay numbers: 9-1-1.
    if (groups.every((g) => _shortNumber(g) && g.length <= 2)) {
      return groups.map((g) => cardinal(int.parse(g))).join(' , ');
    }
    return groups.map((g) => digits(g, zero)).join(' , ');
  }

  String? _codeWords(List<String> groups, Match match) {
    final token = groups.join('-');
    if (!token.split('').any((c) => RegExp(r'\d').hasMatch(c))) {
      return null; // well-known, Wi-Fi
    }
    final kinds = [
      for (final g in groups)
        g.split('').every((c) => RegExp(r'\d').hasMatch(c))
            ? 'd'
            : g.split('').any((c) => RegExp(r'\d').hasMatch(c))
                ? 'm'
                : g == g.toUpperCase() && RegExp(r'[A-Z]').hasMatch(g)
                    ? 'u'
                    : 'l'
    ];
    if (kinds.every((k) => k == 'd')) {
      if (groups.length == 2) {
        final years = groups.every((g) =>
            g.length == 4 && int.parse(g) >= 1000 && int.parse(g) <= 2100);
        if (!(match.group(1) != null ||
            groups.any((g) => g.length > 1 && g[0] == '0') ||
            (groups.map((g) => g.length).reduce((a, b) => a < b ? a : b) >= 4 &&
                !years) ||
            ['strong', 'pin']
                .contains(_identifier(match.input, match.start)))) {
          return null; // 10-15 and 2019-2021 are ranges
        }
      }
      return _digitGroups(groups);
    }
    if (groups.length == 2 && kinds[1] == 'd' && (kinds[0] == 'u' || kinds[0] == 'l')) {
      final letters = groups[0];
      final number = groups[1];
      if ((kinds[0] == 'l' && letters.length > 1) || _readsAsWord(letters)) {
        return null; // pre-2020, COVID-19, SAVE-20
      }
      if (_shortNumber(number)) {
        return '${_spelled(letters)} ${cardinal(int.parse(number))}'; // B-12, KX-300
      }
      return '${_spelled(letters)} , ${digits(number)}';
    }
    if (groups.length == 2 &&
        kinds[0] == 'd' &&
        (kinds[1] == 'l' ||
            groups[1].length == 1 ||
            RegExp(r'^\d+[A-Za-z]+$').hasMatch(groups[1]))) {
      return null; // 5-year, 3-D, 5-10MB
    }
    if (kinds.asMap().entries.any((e) =>
        (e.value == 'l' && groups[e.key].length > 2) ||
        (e.value == 'm' &&
            RegExp(r'^\d+(?:s|st|nd|rd|th)$').hasMatch(groups[e.key])))) {
      return null; // 20-year-old, F-16s
    }
    if (!token.split('').any((c) => c == c.toUpperCase() && c != c.toLowerCase()) &&
        (kinds.contains('l') || kinds.contains('m'))) {
      return null; // 3-in-1, 50s-60s
    }
    final parts = <String>[];
    for (var i = 0; i < kinds.length; i++) {
      final kind = kinds[i];
      final group = groups[i];
      if (kind == 'd') {
        parts.add(digits(group));
      } else if (kind == 'm') {
        parts.add(_alnum(group));
      } else if (group.length > 3 && isWord(group.toLowerCase())) {
        parts.add(group);
      } else {
        parts.add(group.length <= 5 ? _spelled(group) : group);
      }
    }
    return parts.join(' , ');
  }

  String _code(Match match) {
    /// Codes written with hyphens: AB-4471-Z, 91-220-0017, #A7-4419.
    final words = _codeWords(match.group(2)!.split('-'), match);
    if (words == null) return match.group(0)!;
    return '${match.group(1) != null ? ' number ' : ' '}$words ';
  }

  String _grouped(Match match) {
    final reg = match as RegExpMatch;
    /// Digits written in groups with spaces: a telephone number, a card or
    /// tracking number, or a large number with spaces between the thousands.
    final text = match.input;
    final plus = reg.namedGroup('plusA') ?? reg.namedGroup('plusB');
    final lead = reg.namedGroup('lead');
    final trail = reg.namedGroup('trail');
    final core = (reg.namedGroup('coreA') ?? reg.namedGroup('coreB')!)
        .split(' ');
    var head = '';
    var tail = '';
    var leadValue = lead;
    var trailValue = trail;
    if (lead != null && _capitalWords.contains(lead)) {
      // "IN 2019 150 ..." in capitals
      head = '$lead ';
      tail = trail != null ? ' $trail' : '';
      leadValue = null;
      trailValue = null;
    }
    final kind = _identifier(text, match.start);
    final pure = core.every((part) => RegExp(r'^\d+$').hasMatch(part));
    if (pure && plus == null && leadValue == null) {
      final following = text.substring(match.end);
      final amount = _counted(text, match.end) ||
          _reMatch(
                  RegExp(r'\s?(?:' + _unitNames + r')(?![A-Za-z])',
                      caseSensitive: false),
                  following) !=
              null;
      if (kind == null &&
          core[0][0] != '0' &&
          core[0].length <= 3 &&
          core.sublist(1).every((part) => part.length == 3) &&
          (core.last == '000' || (amount && core.length > 2))) {
        return '$head${core.join(',')}$tail'; // 1 000 000: the number rules read it
      }
      if (!(kind != null ||
          (core[0].length > 1 && core[0][0] == '0') ||
          (core.length > 2 && core.any((part) => part.length > 2)))) {
        return match.group(0)!;
      }
    } else if (!pure && leadValue == null && plus == null && kind == null) {
      return match.group(0)!;
    }
    final zero = (plus != null ||
            kind == 'phone' ||
            (pure &&
                core[0][0] == '0' &&
                core.fold<int>(0, (s, p) => s + p.length) >= 10))
        ? 'oh'
        : 'zero';
    String spoken;
    if (pure) {
      spoken = _digitGroups(core, zero);
    } else {
      spoken = core
          .map((part) => RegExp(r'^\d+$').hasMatch(part)
              ? digits(part, zero)
              : _alnum(part, zero))
          .join(' , ');
    }
    if (leadValue != null) spoken = '${_spelled(leadValue)} , $spoken';
    if (trailValue != null) spoken = '$spoken , ${_spelled(trailValue)}';
    return '$head${plus != null ? ' plus ' : ' '}$spoken $tail';
  }

  String _glued(Match match) {
    /// Letters and digits written together: B12, 14C, X7K, PS5. A single
    /// letter is always named; it is never the article "a".
    final out = <String>[];
    for (final m in RegExp(r'[A-Za-z]+|\d+').allMatches(match.group(0)!)) {
      final run = m.group(0)!;
      if (RegExp(r'\d').hasMatch(run[0])) {
        out.add(_shortNumber(run) ? cardinal(int.parse(run)) : digits(run));
      } else if (run.length == 1 ||
          ((run == run.toUpperCase() || run.length <= 3) &&
              !_readsAsWord(run))) {
        out.add(_spelled(run));
      } else {
        out.add(run);
      }
    }
    return ' ${out.join(' ')} ';
  }

  // -- web addresses and file names --

  String _addressPart(String part) {
    /// One run of letters inside an address: a word, or letters to name.
    final lower = part.toLowerCase();
    if (part.length > 1 &&
        isWord(lower) &&
        (part.length > 2 || _shortWords.contains(lower))) {
      return part;
    }
    return part.length <= 3 ? _spelled(part) : part;
  }

  String _spokenAddress(String core) {
    final pieces = [
      for (final m in RegExp(r'[A-Za-z]+|\d+|.').allMatches(core)) m.group(0)!
    ];
    final mail = core.contains('@');
    var host = false;
    final out = <String>[];
    for (var index = 0; index < pieces.length; index++) {
      final piece = pieces[index];
      final following =
          index + 1 < pieces.length ? pieces[index + 1] : '';
      if (piece == '@') host = true;
      if (RegExp(r'^\d+$').hasMatch(piece)) {
        out.add(_addressDigits(piece));
      } else if (!RegExp(r'[A-Za-z]').hasMatch(piece)) {
        out.add(_separators[piece] ?? '');
      } else if (index > 0 &&
          pieces[index - 1] == '.' &&
          (host || !mail) &&
          (['', '/', ':', '?', '#'].contains(following) ||
              (piece.length <= 3 &&
                  (tables.endings.containsKey(piece.toLowerCase()) ||
                      !isWord(piece.toLowerCase()))))) {
        // the ending of a file name or an address: a word if the table says so, otherwise letters
        out.add(tables.endings[piece.toLowerCase()] == 'word'
            ? piece.toLowerCase()
            : _spelled(piece));
      } else {
        var letters = '';
        for (final part in RegExp(r'[A-Z]?[a-z]+|[A-Z]+(?![a-z])')
            .allMatches(piece)
            .map((m) => m.group(0)!)) {
          final spoken = _addressPart(part);
          if (spoken.startsWith(_spell)) {
            letters += part;
            continue;
          }
          if (letters.isNotEmpty) {
            out.add(_spelled(letters));
            letters = '';
          }
          out.add(spoken);
        }
        if (letters.isNotEmpty) out.add(_spelled(letters));
      }
    }
    return out.where((item) => item.isNotEmpty).join(' ');
  }

  String _address(Match match) {
    final reg = match as RegExpMatch;
    /// Web and mail addresses, file names and paths: the dots, slashes,
    /// underscores and @ are spoken. The ending is a word when
    /// `data/endings.txt` says so ("dot com") and letters otherwise ("dot
    /// P D F").
    final whole = match.group(0)!;
    final text = whole.replaceAll(RegExp(r'[.,;:!?)]+$'), '');
    final tail = whole.substring(text.length);
    if (reg.namedGroup('file') != null) {
      final ending = reg.namedGroup('ending')!;
      final known = tables.endings.containsKey(ending.toLowerCase());
      final marked = reg.namedGroup('folder') != null ||
          reg.namedGroup('path') != null ||
          reg.namedGroup('stem')!.contains('_');
      if (!(known ||
          (marked &&
              ending.length <= 5 &&
              (ending == ending.toLowerCase() ||
                  ending == ending.toUpperCase()) &&
              !isWord(ending.toLowerCase())))) {
        return whole; // "the end.Then": a missing space, not a file
      }
    }
    final core = text
        .replaceFirst(RegExp(r'^(?:https?://)?(?:www\.)?'), '')
        .replaceAll(RegExp(r'/+$'), '');
    return ' ${_spokenAddress(core)} $tail';
  }

  String _chatForm(Match match) {
    /// Chat spellings that contain a digit or a slash: gr8, b4, 2day.
    final said = tables.chat[match.group(0)!.toLowerCase()];
    if (said == null) return match.group(0)!;
    if (said == '-') return ' ';
    return ' ${said.split(' ').map((part) => part.startsWith('*') ? '${_spell}${part.substring(1)}$_end' : part).join(' ')} ';
  }

  String _inline(Match match) {
    /// `{...}`: a pronunciation written by the user. Braces that hold
    /// anything else are no error: they stay and are read like brackets
    /// ("{name}", "{1, 2, 3}", "\\frac{1}{2}"). So are single letters, which
    /// are phones only by chance ("x_{i}", "{n}").
    final symbols = match.group(2)!.split(' ');
    if (symbols.isEmpty ||
        symbols.every((s) => s.length == 1 && s.codeUnitAt(0) < 128)) {
      return match.group(0)!;
    }
    try {
      final phones =
          isArpabet(symbols) ? convert('', symbols) : fromText(symbols.join(' '));
      inline.add((match.group(1) ?? '', phones));
    } catch (_) {
      return match.group(0)!;
    }
    return ' $_inlineMark${String.fromCharCode(_inlineBase + inline.length - 1)}$_inlineMark ';
  }

  String _dotted(Match match, String text) {
    /// `U.S.`, `e.g.`, `p.m.`: letters with full stops.
    final letters = match.group(0)!.replaceAll('.', '');
    final key = letters.toLowerCase();
    final following = text.substring(match.end).trimLeft();
    String words;
    if (key == 'eg') {
      words = 'for example';
    } else if (key == 'ie') {
      words = 'that is';
    } else {
      words = '${_spell}${letters.toUpperCase()}$_end';
    }
    final first = _reMatch(RegExp(r"[A-Za-z']+"), following);
    final endsSentence = following.isEmpty ||
        (following[0] == following[0].toUpperCase() &&
            following[0] != following[0].toLowerCase() &&
            first != null &&
            _sentenceStarters.contains(first.group(0)!.toLowerCase()));
    return ' $words${endsSentence && match.group(0)!.endsWith('.') ? ' .' : ''} ';
  }

  String _initial(Match match, String text) {
    /// "George W. Bush", "J. R. R. Tolkien": the initial of a name is named and its
    /// full stop is no sentence end. "an A. Then", "Plan B. The" keep the stop.
    final before = RegExp(r"(?:([A-Za-z]+)|([A-Z])\.)\s+$")
        .firstMatch(text.substring(0, match.start));
    final after = _reMatch(
        RegExp(r"\s+(?:([A-Z])\.(?=\s)|([A-Z][a-z'’]+|[A-Z]{2,})\b)"),
        text.substring(match.end));
    if (after == null) return match.group(0)!;
    if (after.group(2) != null) {
      var word = after.group(2)!.toLowerCase();
      if (word.endsWith("'s") || word.endsWith('’s')) {
        word = word.substring(0, word.length - 2);
      }
      if (_sentenceStarters.contains(word) || _clauseOpeners.contains(word)) {
        return match.group(0)!;
      }
      if (isWord('${word}ing') ||
          (word.endsWith('e') && isWord('${word.substring(0, word.length - 1)}ing'))) {
        return match.group(0)!; // a verb opens a new sentence: "Meet the Zephyr X. Schedule a drive"
      }
    }
    if (before == null) {
      if (text.substring(0, match.start).trim().isNotEmpty &&
          !RegExp("[.!?;:\"'(]\\s*\$")
              .hasMatch(text.substring(0, match.start))) {
        return match.group(0)!; // after a small word or a figure: "an A. Then"
      }
      if (after.group(1) == null) {
        return match.group(0)!; // "A. Smith" alone at the start is too uncertain
      }
    } else if (before.group(1) != null && after.group(1) == null) {
      // "by T. R. Hale": a run of initials needs no name before
      final word = before.group(1)!;
      if (word[0] != word[0].toUpperCase() ||
          word[0] == word[0].toLowerCase() ||
          _labelled.contains(word.toLowerCase()) ||
          _cardinalAfter.contains(word.toLowerCase())) {
        return match.group(0)!;
      }
    }
    return ' ${_spell}${match.group(1)!}$_end ';
  }

  String _abbreviation(Match match, String text) {
    final token = match.group(1)!;
    final stop = match.group(2);
    final key = token.toLowerCase();
    final following = text.substring(match.end);
    final nextWord = _reMatch(RegExp(r'\s*([A-Za-z]+|\d)'), following);
    final capitalNext = nextWord != null &&
        nextWord.group(1)![0] == nextWord.group(1)![0].toUpperCase() &&
        nextWord.group(1)![0] != nextWord.group(1)![0].toLowerCase();
    final capitalBefore =
        RegExp(r'[A-Z][a-z]+\s+$').hasMatch(text.substring(0, match.start));
    if ((key == 'st' || key == 'dr') && token[0] == token[0].toUpperCase()) {
      if (capitalNext && (stop != null || key == 'dr' || !capitalBefore)) {
        return key == 'st' ? ' saint ' : ' doctor '; // "St. Mary's", "St Heliers"; "Main St" stays
      }
      if (capitalBefore && stop != null) {
        return '${key == 'st' ? ' street' : ' drive'}${following.trim().isEmpty ? ' .' : ' '}';
      }
      return match.group(0)!;
    }
    if (!tables.abbreviations.containsKey(key)) return match.group(0)!;
    final (whenKind, words) = tables.abbreviations[key]!;
    final numberNext = nextWord != null &&
        (RegExp(r'\d').hasMatch(nextWord.group(1)![0]) ||
            (_pageLike.contains(key) &&
                _numberWords.contains(nextWord.group(1)!.toLowerCase())));
    if (whenKind == 'title') {
      if (!(token[0] == token[0].toUpperCase() &&
          token[0] != token[0].toLowerCase() &&
          (capitalNext || stop != null))) {
        return match.group(0)!;
      }
    } else if (whenKind == 'number') {
      final previous = RegExp(r'([A-Za-z]+)\.?\s+$')
          .firstMatch(text.substring(0, match.start));
      if (!(stop != null &&
          (numberNext ||
              (key == 'no' &&
                  previous != null &&
                  _numbered.contains(previous.group(1)!.toLowerCase()))))) {
        return match.group(0)!;
      }
    } else if (stop == null || (whenKind == 'small' && token == token.toUpperCase())) {
      return match.group(0)!;
    } else if (['mar', 'sun', 'sat', 'jan', 'dec', 'max', 'min', 'est', 'no']
            .contains(key) &&
        token[0] != token[0].toUpperCase() &&
        !numberNext) {
      // also words; "max. load" and "est. time" are the abbreviation, "he sat." is not
      if (!(['max', 'min', 'est'].contains(key) &&
          nextWord != null &&
          nextWord.group(1)![0] == nextWord.group(1)![0].toLowerCase())) {
        return match.group(0)!;
      }
    }
    var spoken = words;
    if (key == 'est' && !numberNext) {
      spoken = 'estimated'; // "Est. arrival"; "est. 1885" is "established"
    }
    final endsSentence = whenKind != 'title' &&
        (following.trim().isEmpty ||
            (capitalNext &&
                _sentenceStarters.contains(nextWord.group(1)!.toLowerCase())));
    return ' $spoken${endsSentence ? ' .' : ''} ';
  }

  String rewrite(String text) {
    /// The text with every non-word written out, markers included.
    text = text.replaceAllMapped(_vulgarRe, _vulgar); // before "1½" becomes "11/2" and "m²" becomes "m2"
    text = text.replaceAllMapped(_area, _square);
    text = text.replaceAll('²', ' squared ').replaceAll('³', ' cubed ');
    text = _nfkcLatin(text).replaceAll('⁄', '/').replaceAll('−', ' minus ');
    if (!text.split('').every((c) => c.codeUnitAt(0) < 128)) {
      text = text.replaceAllMapped(_accented, (m) {
        final base = _accentDecides[m.group(1)!.toLowerCase()]!;
        return '{$base${m.group(2)!.isNotEmpty ? ' Z' : ''}}';
      });
      text = text.split('').map(_plainLetter).join();
    }
    text = text.replaceAllMapped(
        RegExp(r'(?<=\d)–(?=\d)'), (_) => '-'); // 10–15 is a range, not a pause
    text = text.replaceAllMapped(_dayRangeRe, _dayRange);
    for (final (old, replacement) in [
      ('‘', "'"), ('’', "'"), ('‚', "'"), ('‛', "'"), ('`', "'"),
      ('´', "'"), ('“', '"'), ('”', '"'), ('„', '"'), ('‟', '"'),
      ('«', '"'), ('»', '"'), ('–', '—'), ('―', '—'), ('[', '('),
      (']', ')'),
    ]) {
      text = text.replaceAll(old, replacement);
    }
    inline = [];
    text = text.replaceAllMapped(
        RegExp(r"([A-Za-z']+)?\{([^{}]*)\}"), _inline);
    text = text.replaceAll('{', '(').replaceAll('}', ')');
    text = text.replaceAllMapped(_addressRe, _address);
    text = text.replaceAll('→', ' to ');
    text = text.replaceAll(_emoji, ' ');
    text = text.replaceAll(_emoticon, ' ');
    text = text.replaceAll(RegExp(r'\.{3,}'), '…');
    text = text.replaceAllMapped(
        RegExp(r'(?<=\d)\s-\s(?=\d[\d.,]*\s?=)'), (_) => ' minus ');
    text = text.replaceAllMapped(
        RegExp(r"(?<![\d.,/-])(\d[\d.,]*)-(?=\d[\d.,]*=)"),
        (m) => '${m.group(1)!} minus '); // 10-3=7, not the date 2024-11-15=
    text = text.replaceAll(RegExp(r'-{2,}|\s-\s'), '—');
    text = text.replaceAll(
        RegExp(r'\bw/o\b', caseSensitive: false), ' without ');
    text = text.replaceAll(
        RegExp(r'\bw/(?=\s|$)', caseSensitive: false), ' with ');
    text = text.replaceAll(
        RegExp(r'\bn/a\b', caseSensitive: false), ' not applicable ');
    text = text.replaceAll("'n'", " 'n ");
    if (text.contains(RegExp(r'[<>≥≤≠]|!='))) {
      text = _markComparisons(text);
    }
    if (text.contains(RegExp(r'\d'))) {
      // most text has no digit and skips these passes
      text = _figures(text);
    }
    return _signs(text);
  }

  String _figures(String text) {
    /// The passes that need a digit: money, times, dates, telephone numbers,
    /// versions, codes, units, fractions, ranges.
    text = text.replaceAllMapped(_formulaEnd,
        (m) => '${m.group(0)!.substring(0, m.group(0)!.length - 1)}$_formulaSign');
    // a height: 6'2", 5' 11'', 5ft 6in
    text = text.replaceAllMapped(
        RegExp("(?<![\\w.'])([1-9])\\s?(?:'|′ )\\s?(\\d|1[01])\\s?(?:\"|''|″|′′)"),
        (m) =>
            ' ${cardinal(int.parse(m.group(1)!))} foot ${cardinal(int.parse(m.group(2)!))} ');
    text = text.replaceAllMapped(
        RegExp(r"(?<![\w.])([1-9])\s?ft\.?\s?(\d|1[01])\s?in\b\.?"),
        (m) =>
            ' ${cardinal(int.parse(m.group(1)!))} feet ${cardinal(int.parse(m.group(2)!))} inches ');
    // continental figures become American ones, so every rule below sees one notation
    text = text.replaceAllMapped(_continentalRe, _continental);
    text = text.replaceAllMapped(_commaAfterSign, (m) => '${m.group(1)!}.${m.group(2)!}');
    text = text.replaceAllMapped(_commaBeforeSign, (m) => '${m.group(1)!}.${m.group(2)!}');
    text = text.replaceAllMapped(_moneyRe, _money);
    text = text.replaceAllMapped(_rangeBeforeSign, (m) => '${m.group(1)!} to '); // 5-10 €
    text = text.replaceAllMapped(_moneyAfter, _money);
    text = text.replaceAllMapped(
        RegExp(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s?¢"),
        (m) =>
            ' ${numberWords(m.group(1)!)} ${m.group(1)! == '1' ? 'cent' : 'cents'} ');

    // times of day, lengths of time, ratios
    final clock =
        r"\d{1,2}:[0-5]\d(?:\s?[AaPp]\.?[Mm]\.?)?|\b\d{1,2}\s?[AaPp]\.?[Mm]\.?";
    text = text.replaceAllMapped(
        RegExp('($clock)\\s($_zones)\\b'),
        (m) => '${m.group(1)!} ${_spelled(m.group(2)!)}');
    text = text.replaceAllMapped(
        RegExp(r"(?<![\d.,:])(\d{1,2})\.([0-5]\d)(?=\s?[AaPp]\.?[Mm]\b)"),
        (m) => '${m.group(1)!}:${m.group(2)!}'); // 7.30 pm
    text = text.replaceAllMapped(
        RegExp(r"(?<![\d.,:])(\d{1,2})\.([0-5]\d)(?!\d|\.\d)"),
        _dotTime); // at 6.30, 6.30 in the morning
    text = text.replaceAllMapped(
        RegExp(r"(?<![\d.,:])(\d{1,2})\.(00|15|30|45)(\s?(?:to|until|till|and|[-—])\s?)(\d{1,2})\.(00|15|30|45)(?!\d|\.\d)"),
        _dotTimes);
    text = text.replaceAllMapped(
        RegExp('($clock)\\s?[-—]\\s?(?=\\d{1,2}(?::[0-5]\\d|\\s?[AaPp]\\.?[Mm]\\b))'),
        (m) => '${m.group(1)!} to ');
    text = text.replaceAllMapped(
        RegExp(r"(?<![\w.,:-])(\d{1,2})\s?[-—]\s?(?=\d{1,2}(?::[0-5]\d)?\s?[AaPp]\.?[Mm]\b)"),
        (m) => '${m.group(1)!} to '); // 3-4pm
    text = text.replaceAllMapped(_ratioRe, _ratio);
    text = text.replaceAllMapped(
        RegExp(r"(?<![\d:])(\d{1,2}):([0-5]\d)(?::([0-5]\d))?" + _halfDayRe + r"?(?![\d:])"),
        _time);
    text = text.replaceAllMapped(
        RegExp(r"(?<![\d.:,])(\d{1,2})" + _halfDayRe + r"(?![A-Za-z])"),
        (m) =>
            ' ${cardinal(int.parse(m.group(1)!))} ' +
            _halfDay(m, m.group(2), m.group(3)));

    // dates
    final seen = [
      for (final m in RegExp(r"(?<![\d/.])(\d{1,2})/(\d{1,2})(?:/(?:\d{4}|\d{2}))?(?![\d/])")
          .allMatches(text))
        (int.parse(m.group(1)!), int.parse(m.group(2)!))
    ].where((p) => p != (24, 7)).toList();
    dayFirst = seen.any((p) => p.$1 > 12 && p.$2 <= 12) &&
        !seen.any((p) => p.$2 > 12 && p.$1 <= 12);
    dated = RegExp(r"(?<![\d/])\d{1,2}/\d{1,2}/(?:\d{4}|\d{2})(?![\d/])")
        .hasMatch(text);
    text = text.replaceAllMapped(
        RegExp(r"(?<![\d-])(\d{4})-(\d{1,2})-(\d{1,2})(?![\d-])"),
        (m) =>
            _date(int.parse(m.group(2)!), int.parse(m.group(3)!),
                    yearText: m.group(1)) ??
                m.group(0)!);
    text = text.replaceAllMapped(
        RegExp(r"(?<![\d/])(\d{4})/(\d{1,2})/(\d{1,2})(?![\d/])"),
        (m) =>
            _date(int.parse(m.group(2)!), int.parse(m.group(3)!),
                    yearText: m.group(1)) ??
                m.group(0)!);
    text = text.replaceAllMapped(
        RegExp(r"(?<![\d.])(\d{1,2})\.(\d{1,2})\.(\d{4})(?!\d|\.\d)"),
        _dotDate);
    text = text.replaceAllMapped(
        RegExp(r"(?<![\d/])(\d{1,2})/(\d{1,2})/(\d{4}|\d{2})(?![\d/])"),
        _slashDate);
    text = text.replaceAllMapped(
        RegExp(r"\b(" +
            _monthPattern +
            r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?\s?[-—]\s?(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?(?![\d:])"),
        _daysOfMonth);
    text = text.replaceAllMapped(
        RegExp(r"(?<![\d.,/:-])(\d{1,2})(?:st|nd|rd|th)?\s?[-—]\s?(\d{1,2})(?:st|nd|rd|th)?\s+(" +
            _monthPattern +
            r")\b(?:,?\s+(\d{4}))?"),
        _daysOfMonth);
    text = text.replaceAllMapped(
        RegExp(r"\b(" +
            _monthPattern +
            r")\.?\s+(\d{1,2})(st|nd|rd|th)?(?:,?\s+(\d{4}))?(?![\d:])"),
        (m) =>
            _date(_monthNumber[m.group(1)!.toLowerCase().substring(0, 3)]!,
                    int.parse(m.group(2)!),
                    yearText: m.group(4),
                    plain: m.group(3) == null && m.group(4) == null) ??
                m.group(0)!); // with a year: "January twelfth, nineteen eighty five"
    text = text.replaceAllMapped(
        RegExp(r"(?<![\d.,/:-])(\d{1,2})(?:st|nd|rd|th)?\s+(" +
            _monthPattern +
            r")\b(\.(?=\s+[a-z\d]))?(?:,?\s+(\d{4}))?"),
        _dayMonth);

    // telephone numbers, versions, codes
    text = text.replaceAllMapped(
        RegExp(r"(?<![\d-])(?:\+?(1)[-.\s])?\(?(\d{3})\)?[-.\s](\d{3})[-.\s](\d{4})(?![\d-])"),
        _phone);
    text = text.replaceAllMapped(
        RegExp(r"(?<![\w.,-])(\d{3})-(\d{4})(?![\w-])"), _phone);
    text = text.replaceAllMapped(
        RegExp(r"(?<![\w.])([vV])?(\d+(?:\.\d+){2,})(?:-(\d+)(?![\w-]|\.\d))?(?![\w])"),
        (m) =>
            ' ${(m.group(1) != null ? '${_spelled(m.group(1)!)} ' : '')}'
            '${m.group(2)!.split('.').map(_versionPart).join(' point ')}'
            '${m.group(3) != null ? ' dash ${numberWords(m.group(3)!)}' : ''} ');
    text = text.replaceAllMapped(
        RegExp(r"(?<![\w.])([vV])(\d+)\.(\d{2,3})(?!\d|\.\d|\w)"),
        (m) =>
            ' ${_spelled(m.group(1)!)} ${cardinal(int.parse(m.group(2)!))} point ${_minor(m.group(3)!)} ');
    text = text.replaceAllMapped(
        RegExp(r"\b(" +
            _versioned +
            r")(\.?\s(?:(?:from|to)\s)?)(\d+)\.(\d{2,3})(?:(\s(?:to|or|and)\s)(\d+)\.(\d{2,3}))?(?!\d|\.\d|\s?%|\s(?:percent|million|billion)\b)",
            caseSensitive: false),
        (m) =>
            '${m.group(1)!}${m.group(2)!}${cardinal(int.parse(m.group(3)!))} point ${_minor(m.group(4)!)}'
            '${m.group(5) != null ? '${m.group(5)!}${cardinal(int.parse(m.group(6)!))} point ${_minor(m.group(7)!)}' : ''} ');
    text = text.replaceAllMapped(_codeRe, _code);
    text = text.replaceAllMapped(_slashed,
        (m) => ' ${_digitGroups(m.group(1)!.split('/'))} ');
    text = text.replaceAllMapped(_groupedRe, _grouped);

    text = text.replaceAllMapped(
        RegExp(r"(?<![\w.])-(?=\d)"), (_) => ' minus ');
    text = text.replaceAllMapped(
        RegExp(r"(?:(?<=\d)\s?[xX×]|×)\s?(?=\d[\d.,]*\s?(?:" +
            _lengths +
            r")\b)"),
        (_) => ' by '); // 3 × 4 metres
    text = text.replaceAllMapped(
        RegExp(r"(?<=\d)\s[xX×]\s(?=\d)"), (_) => ' times ');
    text = text.replaceAllMapped(
        RegExp(r"(?<![\w.,])(\d{1,4})[xX×](\d{1,4})(?![\w.,]|\.\d)"),
        (m) =>
            ' ${pairs(int.parse(m.group(1)!))} by ${pairs(int.parse(m.group(2)!))} '); // 4x4, 1920x1080
    text = text.replaceAllMapped(
        RegExp(r"(?<![\w/'])[A-Za-z0-9/]*[0-9/][A-Za-z0-9/]*(?![\w/'])"),
        _chatForm);
    text = text.replaceAllMapped(
        RegExp(r"(?<![\w.])'?(\d{2}|\d{4})'?s\b"),
        (m) =>
            ' ${_pluralOf(m.group(1)!.length == 4 ? year(int.parse(m.group(1)!)) : cardinal(int.parse(m.group(1)!)))} ');
    text = text.replaceAllMapped(
        RegExp(r"(?<![\w.])(\d+)(?:st|nd|rd|th)\b"),
        (m) => ' ${ordinal(int.parse(m.group(1)!))} ');
    text = text.replaceAllMapped(
        RegExp(r"(?<![\w.])(144|240|360|480|540|576|720|900|1080|1440|2160|4320)([pi])\b"),
        (m) =>
            ' ${pairs(int.parse(m.group(1)!))} ${_spelled(m.group(2)!)} '); // 1080p
    text = text.replaceAllMapped(
        RegExp(r"(?<![\w.,-])(\d+(?:\.\d+)?)[-–](?=\d+(?:\.\d+)?\s?%)"),
        (m) => '${m.group(1)!} to '); // 10-20%
    text = text.replaceAllMapped(
        RegExp(r"(\d[\d,]*(?:\.\d+)?)\s?%"),
        (m) => ' ${numberWords(m.group(1)!)} percent ');
    text = text.replaceAllMapped(_areaPlain, _square);
    text = text.replaceAllMapped(_unit, _measure);
    text = text.replaceAllMapped(
        RegExp(r"(?<![\d/.,-])(\d+) (\d)/(2|3|4|5|6|8|10|16)(?![\d/]|\.\d)"),
        _mixedFraction);
    text = text.replaceAllMapped(
        RegExp(r"(?<![\d/.])(\d+)/(\d+)(?![\d/]|\.\d)"), _fraction);
    text = text.replaceAllMapped(
        RegExp(r"(?<![\w.,-])(\d{4})[-–](\d{4})(?![\w.,-])"),
        (m) =>
            ' ${year(int.parse(m.group(1)!))} to ${year(int.parse(m.group(2)!))} ');
    text = text.replaceAllMapped(
        RegExp(r"(?<![\w.,-])(1[1-9]\d\d|20\d\d)[-–](\d\d)(?![\w-]|[.,]\d)"),
        _shortYears); // 1939-45, 2010-11
    text = text.replaceAllMapped(
        RegExp(r"(?<![\w.,-])(\d+(?:\.\d+)?)[-–](\d+(?:\.\d+)?)(?![\w-]|[.,]\d)"),
        (m) =>
            ' ${numberWords(m.group(1)!)}${m.group(1)! == m.group(2)! ? '' : ' to'} ${numberWords(m.group(2)!)} ');
    text = text.replaceAllMapped(
        RegExp(r"(?<![\w.])(\d+)x\b"),
        (m) => ' ${numberWords(m.group(1)!)} times ');
    text = text.replaceAllMapped(
        RegExp(r"(?<=\d)\^(?=\d)"), (_) => ' to the power of ');
    return text;
  }

  static String _namedLetters(String text) {
    /// Mark the letters that stand for something, to be named: "a=10", "b>a", "(k)".
    if (!['=', '<', '>', '+', '*', '/', '^', '(', ')', '≤', '≥', '≠', '≈', '×', '÷', '±']
        .any(text.contains)) {
      return text;
    }
    final plain = _withoutAngles(text);
    final places = <int>{
      for (final pattern in _letterPlaces)
        for (final m in pattern.allMatches(plain))
          m.end - 1 // the letter is always the last char of the match
    };
    if (places.isEmpty) return text;
    final buf = StringBuffer();
    for (var index = 0; index < text.length; index++) {
      if (places.contains(index)) {
        buf.write('$_spell${text[index].toUpperCase()}$_end');
      } else {
        buf.write(text[index]);
      }
    }
    return buf.toString();
  }

  static String _markComparisons(String text) {
    /// Put the mark for "is" after the first value of each comparison between
    /// two values: "67 > 66", "b>a", "f(x) >= 0". Not where a word that opens no
    /// clause stands before that value: "for n > 4", "any q > 0".
    final plain = _withoutAngles(text);

    String mark(Match match) {
      final reg = match as RegExpMatch;
      final before = plain.substring(0, match.start);
      final after = plain.substring(match.end);
      final value = _valueBefore.firstMatch(before);
      final signStart = match.start + (reg.namedGroup('gap')?.length ?? 0);
      if (plain[signStart] != reg.namedGroup('sign')![0] ||
          value == null ||
          _reMatch(_valueAfter, after) == null) {
        return match.group(0)!;
      }
      var start = value.start;
      if (value.group(0) == ')' || value.group(0) == ']') {
        // "f(x) > 0", "a[i] < b": the whole of it is the value
        var depth = 0;
        while (start >= 0) {
          depth += (before[start] == ')' || before[start] == ']' ? 1 : 0) -
              (before[start] == '(' || before[start] == '[' ? 1 : 0);
          if (depth == 0) break;
          start--;
        }
        while (start > 0 &&
            (RegExp(r'[A-Za-z0-9]').hasMatch(before[start - 1]) ||
                before[start - 1] == '_' ||
                before[start - 1] == '.')) {
          start--;
        }
      }
      final word = RegExp(r"[A-Za-z']+$")
          .firstMatch(before.substring(0, start < 0 ? 0 : start).trimRight());
      if (word != null && !_clauseOpeners.contains(word.group(0)!.toLowerCase())) {
        return match.group(0)!;
      }
      return '$_is${match.group(0)!}';
    }

    return text.replaceAllMapped(_comparedRe, mark);
  }

  static String _compared(Match match, String words) {
    /// `words` for a comparison sign, after "is" where the mark for it stands before the sign.
    final marked = match.group(0)!.startsWith(_is) ||
        match.input
            .substring(0, match.start)
            .replaceAll(RegExp(r' +$'), '')
            .endsWith(_is);
    return ' ${marked ? 'is ' : ''}$words ';
  }

  String _joinedComparisons(String text) {
    /// "b>a", "x<5", "p<.05": the words for "<" and ">" written with no spaces.
    final plain = _withoutAngles(text);

    String read(Match match) {
      final before = text.substring(0, match.start).replaceAll(RegExp('$_is\$'), '');
      final after = text.substring(match.end);
      if (plain[match.start] != match.group(0)) {
        // the bracket of a tag
        return match.group(0)!;
      }
      if (!(_figureBefore.hasMatch(before) ||
          _reMatch(_figureAfter, after) != null ||
          (_letterBefore.hasMatch(before) &&
              _reMatch(_letterAfter, after) != null))) {
        return match.group(0)!;
      }
      return _compared(match, match.group(0) == '<' ? 'less than' : 'greater than');
    }

    return text.replaceAllMapped(_joinedComparison, read);
  }

  String _signs(String text) {
    /// The passes that follow: signs, abbreviations, and the numbers that are left.
    text = _namedLetters(text);
    if (text.contains('<') || text.contains('>')) {
      text = _joinedComparisons(text);
    }
    text = text.replaceAllMapped(
        RegExp(r"(?<![\w-])(" + _sizes + r")-(" + _sizes + r")(?![\w-])"),
        (m) => ' ${_spelled(m.group(1)!)} to ${_spelled(m.group(2)!)} ');
    text = text.replaceAllMapped(RegExp(r'#(?=\d)'), (_) => ' number ');
    text = text.replaceAllMapped(
        RegExp(r'#(?=[A-Z]{1,4}-?\d)'), (_) => ' number '); // Order #A7
    text = text.replaceAllMapped(RegExp(r'#(?=[A-Za-z])'), (_) => ' hashtag ');
    text = text.replaceAllMapped(RegExp(r'~(?=\s?\d)'), (_) => ' about ');
    text = text.replaceAllMapped(
        RegExp(r"(?<=[\w\s" + _end + _is + r"])(>=|<=|!=)(?=[\w\s" + _spell + r"])"),
        (m) => _compared(m, _comparisons[m.group(1)!]!));
    text = text.replaceAllMapped(
        RegExp(r'(?<=\d) Ti\b'), (_) => ' ${_spelled('TI')}'); // RTX 4070 Ti
    text = text.replaceAllMapped(
        RegExp(r'\b([Rr])ef\.\s?[Nn]o\.(?=\s)'),
        (m) => '${m.group(1)!}eference number');
    text = text.replaceAllMapped(
        RegExp(r"(?<![\w.])c\.\s?(?=(?:1[0-9]|20)\d\d\b|\d{3}\b)"),
        (_) => ' circa '); // c. 1500
    if (text.contains('.')) {
      text = text.replaceAllMapped(
          RegExp(r"(?<![\w.'])([A-Z])\.(?=\s+[A-Z])"),
          (m) => _initial(m, text));
    }
    text = text.replaceAllMapped(
        RegExp(r'\b(he|she|him|her|his|hers)/(he|she|him|her|his|hers)\b',
            caseSensitive: false),
        (m) => '${m.group(1)!} or ${m.group(2)!}');
    if (text.contains('.')) {
      text = text.replaceAllMapped(
          RegExp(r'\b((?:[A-Za-z]\.){2,})'), (m) => _dotted(m, text));
    }
    text = text.replaceAllMapped(
        RegExp(r"\b([A-Za-z]{1,6})\b(\.?)(?![A-Za-z'’])"),
        (m) => _abbreviation(m, text));
    if (text.contains(RegExp(r'\d'))) {
      text = text.replaceAllMapped(_gluedRe, _glued);
      text = text.replaceAllMapped(
          RegExp(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|(?<![\w.])\.\d+"),
          (m) => _number(m, text));
    }
    text = text.replaceAllMapped(
        RegExp(r'(?<=[A-Za-z])/(?=[A-Za-z])'), (_) => ' ');
    text = text.replaceAllMapped(
        RegExp(r"(?<=\d)" + _is + r"?\s?[<>]\s?(?=\d)|(?<=\s)[<>](?=\s)"),
        (m) => _compared(
            m, m.group(0)!.contains('<') ? 'less than' : 'greater than'));
    text = text.replaceAllMapped(
        RegExp('[${RegExp.escape(_symbolWords.keys.join())}]'),
        (m) => _symbolWords[m.group(0)!] == null
            ? m.group(0)!
            : m.group(0) == '≥' || m.group(0) == '≤' || m.group(0) == '≠'
                ? _compared(m, _symbolWords[m.group(0)!]!)
                : ' ${_symbolWords[m.group(0)!]!} ');
    return text.replaceAll(_is, '');
  }

  // -- words --

  static List<String> _unstretched(String word) {
    /// Spellings a word stretched for emphasis may stand for. A letter typed
    /// three times or more is cut to one or to two: at the end of a word one is
    /// the usual spelling ("sooo", "heyyy") unless the letter is one that
    /// doubles there ("alll", "offf"); inside a word two ("goood", "cooool").
    /// "mmm" is tried with two first: it is the hum "mm", not the letter M.
    if (!RegExp(r'(.)\1\1').hasMatch(word)) return [];
    String cut(bool doubleInside, bool doubleFinal) {
      return word.replaceAllMapped(RegExp(r'(.)\1{2,}'), (m) {
        final fin = m.end == word.length;
        return m.group(1)! *
            ((fin ? doubleFinal : doubleInside) ? 2 : 1);
      });
    }

    final liked = RegExp(r'([lfsz])\1\1+$').hasMatch(word) ||
        word.split('').toSet().length == 1 && word.startsWith('m') ||
        word.replaceAllMapped(RegExp(r'(.)\1{2,}$'), (m) => m.group(1)!) ==
            'to';
    final ordered = [
      cut(true, liked),
      cut(true, !liked),
      cut(false, liked),
      cut(false, !liked),
    ];
    return ordered.toSet().toList();
  }

  static List<Object> _chatWords(String chat, String raw) {
    /// Tokens for one row of the chat table: words, letters to name, or nothing.
    if (chat == '-') return [];
    return [
      for (final part in chat.split(' '))
        part.startsWith('*')
            ? DWord(part.substring(1).toLowerCase(), raw: raw, spell: true)
            : DWord(part.toLowerCase(), raw: part)
    ];
  }

  static bool _reply(List<Object> out, int place) {
    /// True when the word at [place] is a clause by itself and can be a
    /// reply: "k", "k, thanks", "see you there, k?". Between two commas, or with
    /// a single letter next to it across a comma, it is one of a list: "i, j, k".
    final marks = <String>[];
    for (final step in [-1, 1]) {
      var index = place + step;
      while (index >= 0 &&
          index < out.length &&
          out[index] is DPunct &&
          ['"', "'", '(', ')'].contains((out[index] as DPunct).mark)) {
        index += step; // quotation marks and brackets part nothing
      }
      if (index < 0 || index >= out.length) {
        marks.add(''); // the text starts or ends here
      } else if (out[index] is DWord) {
        return false; // a word in the same clause: "the value of k"
      } else {
        marks.add((out[index] as DPunct).mark);
        final beyond =
            index + step >= 0 && index + step < out.length ? out[index + step] : null;
        if ((out[index] as DPunct).mark == ',' &&
            beyond is DWord &&
            beyond.text.length == 1 &&
            beyond.text != 'i') {
          return false;
        }
      }
    }
    return marks[0] != ',' || marks[1] != ',';
  }

  List<Object> _wordTokens(String raw, bool allCaps, String previous,
      {bool following = true, bool fresh = false}) {
    /// Tokens for one run of letters and apostrophes as written. [previous]
    /// is the word before it, [following] whether a word follows directly,
    /// [fresh] whether a new sentence starts here.
    final lower = raw.toLowerCase();
    final chat = tables.chat[lower];
    final name = raw[0] == raw[0].toUpperCase() &&
        raw[0] != raw[0].toLowerCase() &&
        raw.length > 1 &&
        raw.substring(1) == raw.substring(1).toLowerCase() &&
        !fresh; // "thank you, Ty", "Dr. Ehud Ur"
    if (chat != null &&
        (raw.length > 1 || raw == raw.toLowerCase()) &&
        !tables.replies.contains(lower) &&
        !name) {
      return _chatWords(chat, raw);
    }
    final roman = raw.endsWith("'s") ? raw.substring(0, raw.length - 2) : raw;
    final owner = raw.endsWith("'s") ? "'s" : '';
    if (_roman.containsKey(roman) &&
        previous.isNotEmpty &&
        previous[0] == previous[0].toUpperCase() &&
        previous[0] != previous[0].toLowerCase()) {
      final number = _roman[roman]!;
      final words = _cardinalAfter.contains(previous.toLowerCase())
          ? cardinal(number)
          : 'the ${ordinal(number)}';
      return [for (final word in ('$words$owner').split(' ')) DWord(word, raw: raw)]; // "Elizabeth II's"
    }
    if (raw == 'I' &&
        previous.isNotEmpty &&
        previous[0] == previous[0].toUpperCase() &&
        previous[0] != previous[0].toLowerCase() &&
        _cardinalAfter.contains(previous.toLowerCase()) &&
        previous.toLowerCase() != 'world') {
      return [DWord('one', raw: raw)]; // "World War I", "Type I"
    }
    final letters = raw.replaceAll("'", '');
    final possessive = lower.endsWith("'s");
    final stem = possessive ? raw.substring(0, raw.length - 2) : raw;
    if (stem.length == 1 && RegExp(r'[A-Za-z]').hasMatch(stem)) {
      // "A" is the article unless it labels something: "Plan A.", "vitamin A"
      final label = stem == 'A' &&
          previous.isNotEmpty &&
          (!following ||
              (!fresh && _labelled.contains(previous.toLowerCase())));
      if ((stem == 'a' || stem == 'A' || stem == 'I' || stem == 'i') &&
          !possessive &&
          !label) {
        return [DWord(stem.toLowerCase(), raw: raw)];
      }
      return [DWord(lower, raw: raw, spell: true)];
    }
    if (stem.length > 2 &&
        (stem[0] == 'S' || stem[0] == 's' || stem[0] == 'Z' || stem[0] == 'z') &&
        lower.split('').toSet().length == 1 &&
        (allCaps || stem != stem.toUpperCase())) {
      return [
        DWord(lower, raw: raw, phones: [(lower[0], 0)])
      ]; // "Sss", "Zzzz": a hiss, a snore
    }
    if (stem == stem.toUpperCase() &&
        RegExp(r'^[A-Za-z]+$').hasMatch(stem) &&
        stem.length >= 2 &&
        stem.length <= 5 &&
        (!allCaps || !isWord(stem.toLowerCase()))) {
      if (_initialisms.contains(stem) ||
          !isWord(stem.toLowerCase()) ||
          (stem.length == 2 &&
              !_capitalWords.contains(stem) &&
              !_capitalPairs.contains(stem))) {
        return [DWord(lower, raw: raw, spell: true)];
      }
    }
    if (!RegExp(r'^[A-Za-z]+$').hasMatch(letters)) return [];
    // iOS, macOS, eSIM: small letters, then capitals that are named. The dictionary's "ios" is another word.
    final capitals =
        RegExp(r"^[a-z]+(?:[A-Z][a-z]+)*[A-Z]{2,}(?:'s)?$").hasMatch(raw);
    if (capitals || !isWord(lower)) {
      if (!capitals) {
        for (final candidate in _unstretched(lower)) {
          // "soooo" -> "so", "goooood" -> "good"
          if (isWord(candidate)) return [DWord(candidate, raw: raw)];
        }
      }
      final parts = [
        for (final m in RegExp(r"[A-Z]?[a-z']+|[A-Z]+(?![a-z])").allMatches(raw))
          m.group(0)!
      ];
      if (parts.length > 1 && parts.join() == raw) {
        // iPhone, YouTube, JavaScript
        final out = <DWord>[];
        for (final part in parts) {
          final named =
              capitals && part == part.toUpperCase() && _initialisms.contains(part);
          final spelled = part.length == 1 ||
              named ||
              (part == part.toUpperCase() && !isWord(part.toLowerCase()));
          if (capitals &&
              out.isNotEmpty &&
              out.last.spell &&
              (spelled || part == "'s")) {
            out[out.length - 1] = out.last.copyWith(
                text: out.last.text + part.toLowerCase(),
                raw: out.last.raw + part); // i + OS
          } else {
            out.add(DWord(part.toLowerCase(),
                attach: out.isNotEmpty, raw: part, spell: spelled));
          }
        }
        return out;
      }
    }
    return [DWord(lower, raw: raw)];
  }

  List<Object> tokens(String text) {
    text = rewrite(text);
    final runs = [
      for (final m in RegExp(r'[A-Za-z]{2,}').allMatches(text)) m.group(0)!
    ];
    final allCaps = runs.length >= 3 &&
        runs.where((run) => run == run.toUpperCase()).length >=
            0.6 * runs.length;
    final out = <Object>[];
    final pattern = RegExp(_spell +
        r'([A-Za-z ]+)' +
        _end +
        r'|' +
        _inlineMark +
        r'(.)' +
        _inlineMark +
        r"|('?[A-Za-z]+(?:'[A-Za-z]+)*)|(\d+)|(-)|(\S)");
    var attach = false;
    var previous = '';
    var fresh = true; // a sentence starts here: "a plan. A dog" is the article
    final short = <int>[]; // where "Ss" or "Zz" stands apart: perhaps a hiss, a snore
    final replies = <int>[]; // where a chat spelling stands that is read only as a reply
    for (final match in pattern.allMatches(text)) {
      final spelled = match.group(1);
      final inlineChar = match.group(2);
      final word = match.group(3);
      final number = match.group(4);
      final hyphen = match.group(5);
      final other = match.group(6);
      final before = match.start > 0 ? text[match.start - 1] : ' ';
      if (hyphen != null) {
        attach = out.isNotEmpty &&
            out.last is DWord &&
            before != ' ' &&
            before != '\t' &&
            before != '\n' &&
            match.end < text.length &&
            RegExp(r'[A-Za-z0-9]').hasMatch(text[match.end]);
        continue;
      }
      var newTokens = <Object>[];
      if (spelled != null) {
        newTokens = [
          DWord(spelled.replaceAll(' ', '').toLowerCase(),
              raw: spelled, spell: true)
        ];
      } else if (inlineChar != null) {
        final (written, phones) =
            inline[inlineChar.codeUnitAt(0) - _inlineBase];
        newTokens = [
          DWord(written.toLowerCase(), raw: written, phones: phones)
        ];
      } else if (word != null) {
        var w = word;
        if (w.startsWith("'") && !_leadingApostrophe.contains(w.toLowerCase())) {
          out.add(DPunct("'"));
          w = w.substring(1);
        } else if (w.startsWith("'") && !isWord(w.toLowerCase())) {
          w = w.substring(1);
        }
        newTokens = _wordTokens(
            w,
            allCaps,
            previous,
            following: _reMatch(RegExp(r'\s*[A-Za-z]'),
                    text.substring(match.end)) !=
                null,
            fresh: fresh);
        previous = w;
        if ((w == 'Ss' || w == 'ss' || w == 'Zz' || w == 'zz') &&
            newTokens.length == 1 &&
            (before == ' ' || before == '"' || before == "'" || before == '(') &&
            _reMatch(RegExp("[.!?…,;:—\"')]*(?:\\s|\$)"),
                    text.substring(match.end)) !=
                null) {
          short.add(out.length);
        }
        // a reply stands free: not "(k)", "/k/", "[:k]", and not before a colon or a mid-text "!" ("k: king", "k! = mk")
        if (tables.replies.contains(w.toLowerCase()) &&
            (w.length > 1 || w == w.toLowerCase()) &&
            newTokens.length == 1 &&
            (before == ' ' || before == '"' || before == "'") &&
            _reMatch(
                    RegExp("(?:[.?…,;—]*[\"']?(?:\\s|\$)|!+[\"']?\\s*\$)"),
                    text.substring(match.end)) !=
                null) {
          replies.add(out.length);
        }
      } else if (number != null) {
        newTokens = [
          for (final part in numberWords(number).split(' '))
            DWord(part, raw: number)
        ];
      } else if (dPunctuation.contains(other)) {
        if (!(other == "'" &&
            RegExp(r'[A-Za-z0-9]').hasMatch(before) &&
            match.end < text.length &&
            RegExp(r'[A-Za-z0-9]').hasMatch(text[match.end]))) {
          out.add(DPunct(other!));
        }
        if (['.', '!', '?', ';', '…'].contains(other)) fresh = true;
        attach = false;
        continue;
      }
      if (newTokens.isNotEmpty && attach) {
        newTokens[0] = (newTokens[0] as DWord).copyWith(attach: true);
      }
      out.addAll(newTokens);
      attach = false;
      fresh = fresh && newTokens.isEmpty;
    }
    // "Ss!" and "Sh, ss, tsk" are a hiss. Beside an ordinary word the two letters
    // stay letters, as in "the ss", "mm:ss" and a variable named ss. Quotation
    // marks and brackets do not part them from that word: "written as 'ss'".
    for (final place in short) {
      var first = place;
      var last = place + 1;
      while (first > 0 &&
          (out[first - 1] is DWord ||
              (out[first - 1] is DPunct &&
                  ['"', "'", '(', ')']
                      .contains((out[first - 1] as DPunct).mark)))) {
        first--;
      }
      while (last < out.length &&
          (out[last] is DWord ||
              (out[last] is DPunct &&
                  ['"', "'", '(', ')']
                      .contains((out[last] as DPunct).mark)))) {
        last++;
      }
      if ([for (var i = first; i < last; i++) out[i]]
          .whereType<DWord>()
          .every((token) =>
              _sounds.contains(token.text) ||
              (token.phones != null &&
                  token.text.split('').toSet().length == 1))) {
        out[place] = (out[place] as DWord)
            .copyWith(phones: [((out[place] as DWord).text[0], 0)]);
      }
    }
    // "k" is "okay" as a reply by itself; beside a word or a figure it is the letter.
    for (final place in replies.reversed) {
      if (_reply(out, place)) {
        final raw = (out[place] as DWord).raw;
        out.replaceRange(
            place, place + 1, _chatWords(tables.chat[raw.toLowerCase()]!, raw));
      }
    }
    return out;
  }
}
