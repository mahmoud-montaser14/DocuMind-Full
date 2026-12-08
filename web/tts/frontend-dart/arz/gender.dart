/// Addressee gender (2ms vs 2fs) and the person of a ت-final perfect,
/// chosen from context. Direct port of `code/arz_frontend/gender.py`.
library;

import '../assets.dart';
import 'lexicon.dart';
import 'normalize.dart' show Unit, bare;

const String _v = 'aeiouɑ';

/// Cue lexicons (from `assets/arz/gender_names.json`) + word sets
/// (from `assets/arz/lexdata.json`, combined with the hardcoded bases
/// exactly as `gender.py` does).
class GenderTables {
  GenderTables._(this.sets, this.kStem, this.tNoun, this.tVerb, this.kStemLex);

  final Map<String, Set<String>> sets;
  final Set<String> kStem;
  final Set<String> tNoun;
  final Set<String> tVerb;

  /// The lexdata k_stem set alone (used by [isKSuffix]).
  final Set<String> kStemLex;

  Set<String> operator [](String key) => sets[key] ?? const {};

  static Future<GenderTables> load(AssetLoader assets) async {
    final data = await assets.readJson('arz/gender_names.json');
    final lexdata = await assets.readJson('arz/lexdata.json');
    Set<String> s(Object? v) => {...(v as List).cast<String>()};
    final sets = <String, Set<String>>{};
    for (final e in data.entries) {
      sets[e.key] = s(e.value);
    }
    final kStemLex = s(lexdata['k_stem']);
    final tNounLex = s(lexdata['t_noun']);
    final tVerbLex = s(lexdata['t_verb']);
    final kStemBase = {
      ..._kNouns,
      for (final r in _kRoots) for (final p in _kPrefixes) '$p$r',
      'بك', 'فك', 'شك',
    };
    return GenderTables._(
      sets,
      (kStemLex.union(kStemBase)).difference(_kNotStem),
      tNounLex.union(_tNounBase),
      tVerbLex,
      kStemLex,
    );
  }
}

const Set<String> _kNouns = {
  'شباك', 'سمك', 'ملك', 'ملاك', 'بنك', 'بنوك', 'سلك', 'شوك', 'سكك', 'شكوك',
  'معارك', 'زمالك', 'دنمارك', 'مكسيك', 'نيويورك', 'هناك', 'ذلك', 'كذلك',
  'هنالك', 'ديك', 'كحك', 'شبك', 'شريك', 'مبارك', 'مبروك', 'ماسك', 'ضاحك',
  'مشارك', 'مشترك', 'اشتراك', 'متحرك', 'مشتبك', 'اشتباك', 'ممسك', 'مستهلك',
  'استهلاك', 'سلوك', 'ملوك', 'مماليك', 'ترك', 'تراك', 'بارك', 'فيسبوك',
  'لايك', 'مارك', 'شيك', 'مايك', 'باك', 'كيك', 'هاتريك', 'تريك', 'دايك',
  'ريسك', 'ماك', 'تانك', 'بلوك', 'تيك', 'بريك', 'بلاستيك', 'فرانك', 'إريك',
  'اريك', 'أوتوماتيك', 'اوتوماتيك', 'أتلتيك', 'اتلتيك', 'دوك', 'لينك',
  'كلاسيك', 'كليك', 'ستيك', 'فريك', 'تيكتوك', 'بلاك', 'نك', 'ميكانيك',
  'ديسك', 'شاك',
};
const List<String> _kRoots = [
  'ضحك', 'مسك', 'حرك', 'شارك', 'شترك', 'بارك', 'شك', 'فك', 'ترك', 'درك',
  'ملك', 'هلك', 'سلك', 'فبرك', 'حك', 'دك', 'فرك', 'عرك', 'برك', 'تحرك',
];
const List<String> _kPrefixes = [
  '', 'ي', 'بي', 'هي', 'ت', 'بت', 'هت', 'ن', 'بن', 'هن', 'أ', 'ا', 'ب',
  'ه', 'ما', 'م', 'ات', 'يت', 'بيت', 'هيت', 'تت', 'بتت', 'هتت', 'نت',
  'بنت', 'هنت', 'أت', 'مت', 'ميت', 'مات', 'مبي', 'متت',
];
const Set<String> _kNotStem = {'يقلللك', 'أهلك', 'اهلك'};
const Set<String> _tNounBase = {
  'وقت', 'بنت', 'ست', 'أخت', 'اخت', 'تحت', 'سبت', 'تخت', 'بخت', 'صمت', 'كبت',
  'زفت', 'نت', 'انترنت', 'إنترنت', 'دلوقت', 'لوقت', 'زيت', 'بيت', 'جت',
  'الوقت', 'عفريت', 'كبريت', 'توقيت', 'صوت', 'موت', 'كويت', 'الكويت',
  'بيروت', 'تابوت', 'ياقوت', 'قوت', 'سكوت',
};

final RegExp _definite = RegExp(r'^(?:و|ف|ب|ك|ل)?(?:ال|لل)');
final RegExp femAdjRe = RegExp(
    r'^(?:و|ف|مش)?(?:'
    r'[^\s]{2,}انة|[^\s]{2,}انه'
    r'|م[^\s]{2,}ة'
    r'|[^\s]ا[^\s]{2}ة'
    r'|[^\s]{2,}ية|كويسة|كويسه|حلوة|حلوه|جميلة|جميله|شاطرة|شاطره|جاهزة|جاهزه'
    r'|سعيدة|سعيده|صغيرة|كبيرة|مرتاحة|فاضية|فاضيه|عايزة|عاوزة|ناوية'
    r')$');
final RegExp _stateRe = RegExp(r'^(?:[^\s]{2,}ان|[^\s]ا[^\s]{2}|م[^\s]{2,})[ةه]?$');
final RegExp _brokenPl = RegExp(
    r'^(?:[أا][\u0621-\u064A]{2}ا[\u0621-\u064A]'
    r'|[\u0621-\u064A]{2}و[\u0621-\u064A]'
    r'|[\u0621-\u064A]وا[\u0621-\u064A]ي?[\u0621-\u064A]'
    r'|م[\u0621-\u064A]ا[\u0621-\u064A]ي?[\u0621-\u064A])$');
final RegExp _possFem = RegExp(r'(?:تي|تك|تنا|ته|تها|تهم|تكم)$');
final RegExp _impf3ms = RegExp(r'^(?:و|ف)?(?:(?:ب|ه|ح)ي[ء-ي]{2,}|(?:م|ما)(?:ب|ه)?ي[ء-ي]{2,}ش)$');
final RegExp _impfT = RegExp(r'^(?:و|ف)?(?:(?:ب|ه|ح)ت[ء-ي]{2,}|(?:م|ما)(?:ب|ه)?ت[ء-ي]{2,}ش)$');
final RegExp _impf1p = RegExp(r'^(?:و|ف)?(?:ب|ه|ح)ن[ء-ي]{2,}$');
final RegExp _predVerb = RegExp(
    '^(?:و|ف)?(?:ما|م)?(?:ب|ه)?(?:شاف|شوف|شف|لقي|لاقي|لقا|لقت|ساب|سيب|سب|خلي|خلت|حس|سمع|'
    'يشوف|تشوف|يلاقي|تلاقي|نشوف|أشوف|اشوف|ألاقي|الاقي)[\u0621-\u064A]*ك\$');
final RegExp _femKi = RegExp(r'^[ء-ي]{2,}[^ي]كي(?:ش)?$');
final RegExp _kiNot = RegExp(
    r'(?:حكي|بكي|شكي|سكي|زكي|ذكي|مكي|تركي|ملكي|بنكي|فلكي|سلكي|حركي|شركي|'
    r'تيكي|نيكي|ريكي|ميكي|دكي|ركي|شتكي|روكي|انكي|وكي|لكي|تكي)(?:ش)?$');
final RegExp _femIki = RegExp(r'(?:لي|دي|في|بي|علي|ولي)كي(?:ش)?$');
final RegExp _kasraSuffix = RegExp('[كت]ِ(?![ء-ي])');
final RegExp _fathaSuffix = RegExp('[كت]َ(?![ء-ي])');
final RegExp _startVoc = RegExp(r'^\s*([ء-ي]+)\s*[،,!]');
final RegExp _endVoc = RegExp(r'[،,]\s*([ء-ي]+)\s*[؟?!.]*\s*$');
final RegExp _tShape = RegExp('[${_v}][^${_v}ː]t\$');
final RegExp _tLongShape = RegExp(r'[ei]ːt$');
final RegExp _syncope = RegExp('([${_v}]ː?)([^${_v}ː])[iue]([^${_v}ː])it');
final RegExp _cliticSpell = RegExp(r'ت(?:ه|ها|هم|ني|نا|كم|ك|لي|له|لها|لك|لنا|لهم|لكم)$');
final RegExp _cliticIpa = RegExp(
    '^(.*[${_v}]ː?[^${_v}ː])t(${[
      'ilhum', 'ilkum', 'uhum', 'ukum', 'ilha', 'ilak', 'ilik', 'ilna',
      'aha', 'ini', 'ina', 'ili', 'ilu', 'ak', 'ik', 'u',
    ].join('|')})\$');
const Map<String, String> _clitic3fs = {
  'u': 'u', 'aha': 'ha', 'uhum': 'hum', 'ini': 'ni', 'ina': 'na', 'ukum': 'kum',
  'ak': 'ak', 'ik': 'ik', 'ili': 'li', 'ilu': 'lu', 'ilha': 'laha', 'ilak': 'lak',
  'ilik': 'lik', 'ilna': 'lina', 'ilhum': 'luhum', 'ilkum': 'lukum',
};

const Set<String> _adverbs = {
  'كمان', 'برضه', 'برضو', 'بس', 'خلاص', 'لسه', 'لسة', 'أصلا', 'اصلا', 'أصلاً',
  'اصلاً', 'فعلا', 'فعلاً', 'قد', 'يدوب', 'امبارح', 'إمبارح', 'النهارده',
  'النهاردة', 'دلوقتي', 'ساعتها', 'وقتها', 'بعدها', 'قبلها', 'فجأة', 'فجأه',
  'أخيرا', 'اخيرا', 'أخيراً', 'اخيراً', 'بجد', 'طبعا', 'طبعاً', 'خالص',
  'تاني', 'بسرعة', 'بسرعه', 'الصبح', 'بالليل', 'ليلتها', 'يومها', 'ما', 'مش', 'لا',
};
const Set<String> _clauseOpen = {
  'و', 'ف', 'لما', 'لو', 'إن', 'ان', 'إنّ', 'أن', 'لأن', 'لان', 'عشان', 'علشان',
  'بس', 'لكن', 'لاكن', 'بعدين', 'وبعدين', 'ولما', 'ولو', 'وإن', 'وان', 'يعني',
  'حتى', 'حتي', 'كأن', 'كإن', 'ولكن', 'أما', 'اما', 'بينما', 'لحد', 'لغاية',
  'لغايه', 'ده', 'دي',
};
const Set<String> _rel = {'اللي', 'اللى', 'الي', 'إللي'};

/// Relative pronouns (public alias of [_rel], for the pipeline).
const Set<String> relPronouns = _rel;
const Set<String> _quantPron = {'كلها', 'كلهم', 'كله', 'كلنا', 'الاتنين', 'التلاتة'};
const Set<String> _defTime = {
  'النهارده', 'النهاردة', 'الصبح', 'الضهر', 'العصر', 'المغرب', 'الليلة',
  'الليله', 'السنة', 'السنه', 'الأسبوع', 'الاسبوع', 'الشهر', 'الأول', 'الاول',
  'التاني', 'الآخر', 'الاخر', 'الحمد', 'الآن', 'الان', 'البارح', 'امبارح',
  'البارحة', 'الأيام', 'الايام', 'الساعة', 'الساعه', 'البيت', 'الشغل',
  'المدرسة', 'الجامعة', 'الشارع', 'الحمام', 'المطبخ', 'هنا', 'اليوم', 'الوقت',
  'المرة', 'المره',
};
const Set<String> _me = {'بيا', 'ليا', 'عليا', 'معايا', 'فيا', 'مني', 'عندي', 'وراي'};
const Set<String> _god = {'الله', 'ربنا', 'والله', 'وربنا'};
const Set<String> _demonstrative = {'ده', 'دي', 'دا', 'دول', 'دى', 'ديه', 'دة'};
const Set<String> _femHeads = {
  'مرات', 'بنت', 'أم', 'ام', 'ست', 'أخت', 'اخت', 'مامت', 'خالة', 'خالت', 'عمة',
  'عمت', 'جدة', 'صاحبة', 'صاحبت', 'مرت', 'حماة', 'حمات', 'طنط',
};
const Set<String> _question = {
  'إيه', 'ايه', 'ليه', 'فين', 'إزاي', 'ازاي', 'امتى', 'إمتى', 'مين', 'كام', 'هل', 'أيه', 'اية',
};
const Set<String> _notSubject = {
  'الله', 'لله', 'والله', 'بالله', 'دلوقتي', 'لوقتي', 'ساعتها', 'وقتها',
  'ساعتي', 'ساعات', 'أوقات', 'اوقات', 'الساعة', 'الساعه',
};
const int _verbTags = 1 | 2 | 4 | 8 | 256 | 512 | 128;
const Set<String> _humanAt = {
  'البنات', 'الستات', 'السيدات', 'الطالبات', 'الأمهات', 'الامهات', 'الأخوات',
  'الاخوات', 'الزميلات',
};
const Set<String> changeVerbs = {
  'حصل', 'خلص', 'بدأ', 'ابتدى', 'زاد', 'قل', 'نقص', 'غلي', 'غلى', 'اتغير',
  'اتحسن', 'باظ', 'ضاع', 'وقع', 'مات', 'اتكسر', 'انكسر', 'اتقطع', 'اتقفل',
  'اتفتح', 'اتلغى', 'اتأجل', 'اتأخر', 'انتهى', 'اتنشر', 'اتسرق', 'اتحرق',
  'ولع', 'هدي', 'برد', 'سخن', 'نشف', 'اتملى', 'فضي', 'انتشر', 'تراجع',
  'ارتفع', 'انخفض', 'تزايد', 'تحسن', 'تدهور', 'استمر', 'توقف', 'تأخر',
  'انهار', 'اشتعل', 'اندلع', 'تصاعد', 'تراكم', 'تضاعف', 'تغير', 'تطور',
  'تقدم', 'تجدد', 'تكرر', 'عاد', 'ظهر', 'اختفى', 'تأجل', 'ألغي', 'انطلق',
  'تواصل', 'استقر', 'هبط',
};
const Set<String> newsVerbs = {
  'أصدر', 'اصدر', 'أعلن', 'اعلن', 'أكد', 'اكد', 'قرر', 'نفى', 'كشف', 'أشار',
  'اشار', 'أوضح', 'اوضح', 'طالب', 'رفض', 'وافق', 'نشر', 'شهد', 'سجل', 'حقق',
  'قدم', 'أطلق', 'اطلق', 'استضاف', 'نظم', 'واصل', 'أعربت', 'أعرب', 'اعرب',
  'أفاد', 'افاد', 'ذكر', 'قال', 'أضاف', 'اضاف', 'دعا', 'حذر', 'هدد', 'استقبل',
  'افتتح', 'ناقش', 'بحث', 'تابع', 'تلقى', 'أجرى', 'اجرى', 'اتخذ', 'أقر',
  'اقر', 'صرح', 'أبدى', 'ابدى', 'نجح', 'فاز', 'خسر',
};
const Set<String> _humanPl = {
  'الناس', 'الولاد', 'العيال', 'الرجالة', 'الشباب', 'الستات', 'البنات',
  'الطلبة', 'الأهالي', 'الاهالي', 'الجماعة',
};
const Set<String> _timeNouns = {
  'ساعة', 'ساعه', 'مدة', 'مده', 'فترة', 'فتره', 'سنة', 'سنه', 'مرة', 'مره',
  'ليلة', 'ليله', 'شوية', 'شويه', 'دقيقة', 'دقيقه', 'لحظة', 'لحظه', 'جمعة',
  'جمعه', 'حبة', 'حبه', 'طول',
};
const Set<String> intransitive = {
  'حصل', 'وصل', 'جه', 'جا', 'فضل', 'خلص', 'بدأ', 'ابتدى', 'وقع', 'ظهر',
  'اختفى', 'ضاع', 'باظ', 'اتكسر', 'انكسر', 'اتقطع', 'اتقفل', 'اتفتح', 'اتلغى',
  'اتأجل', 'اتأخر', 'عدى', 'فات', 'قام', 'مات', 'اتولد', 'غلي', 'غلى', 'نزل',
  'طلع', 'رجع', 'جرى', 'اتغير', 'اتحسن', 'زاد', 'قل', 'نقص', 'هدي', 'ولع',
  'اتحرق', 'اتسرق', 'انتهى', 'اتنشر', 'اتعمل', 'اتباع', 'اتصلح', 'اتشال',
  'وقف', 'اشتغل',
};
const Set<String> notImpf = {
  'بيت', 'بيتي', 'بيتك', 'بيته', 'بيتنا', 'بنت', 'بنتي', 'بنات', 'بنك', 'تحت',
  'تاني', 'تالت', 'تليفون', 'تلاجة', 'تمام', 'تقريبا', 'تقريباً', 'هيئة',
  'يعني', 'يوم', 'يومين', 'يمكن', 'يلا', 'يا', 'ميت', 'مية', 'ميه', 'ميتين',
  'بينهم', 'بينك', 'بينه', 'فيهم', 'فيها', 'فيه', 'فيك', 'فيكي', 'فينا',
  'فيكم', 'ليهم', 'ليها', 'ليه', 'ليك', 'ليكي', 'لينا', 'ليكم', 'عليهم',
  'عليها', 'عليه', 'عليك', 'عليكي', 'علينا', 'عليكم', 'منهم', 'منها', 'منه',
  'منك', 'منكم', 'بيهم', 'بيها', 'بيه', 'بيك', 'بيكي', 'بينا', 'بيكم',
  'معاهم', 'معاها', 'معاه', 'معاك', 'معانا', 'عندهم', 'عندها', 'عنده',
  'عندك', 'عندنا', 'عنهم', 'عنها', 'عنه',
};
const Set<String> _nameFunction = {
  'لما', 'هنا', 'على', 'علي', 'علا', 'مني', 'منى', 'هدي', 'هدى', 'لين', 'ست',
  'سما', 'حياة', 'عهد', 'فجر', 'صباح', 'ضحى', 'جنة', 'جنه',
};
const Set<String> _polite = {'سمحت', 'سمحتي', 'سمحتوا', 'فضلك', 'فضلكم', 'فضلكو'};
const Set<String> _intransLemmas = {
  'مر', 'فات', 'عدى', 'خلص', 'وقع', 'نزل', 'طلع', 'رجع', 'قام', 'نام', 'مات',
  'جه', 'جا',
};
const Set<String> _impersonal = {
  'تم', 'وتم', 'فتم', 'حصل', 'جه', 'جا', 'فات', 'عدى', 'بقى', 'كان', 'صار',
  'مر', 'ومر',
};
const Set<String> _impOpeners = {
  'و', 'ف', 'يلا', 'يللا', 'ياللا', 'يالا', 'طب', 'طيب', 'بس', 'خلاص',
  'وبعدين', 'بعدين', 'ثم', 'معلش', 'لو', 'سمحت', 'سمحتي', 'فضلك', 'فضلكم', 'بقى',
};
const Set<String> _oneSBefore = {
  'أنا', 'انا', 'لازم', 'عايز', 'عايزة', 'عاوز', 'عاوزة', 'ممكن', 'نفسي',
  'محتاج', 'محتاجة', 'عشان', 'علشان', 'لما', 'حاول', 'حاولت', 'قادر', 'قادرة',
  'مضطر', 'مضطرة', 'خليني', 'سيبني', 'اقدر', 'أقدر', 'مقدرش', 'هقدر', 'بحب',
  'بحاول', 'أحب', 'احب', 'كنت', 'بقيت', 'ورحت',
};
const Set<String> _noObjectAfter = {
  'في', 'فى', 'من', 'على', 'علي', 'عن', 'مع', 'ب', 'خلاص', 'خالص', 'تماما',
  'تماماً', 'بسرعة', 'بسرعه', 'أوي', 'اوي', 'كمان', 'برضه', 'لسه', 'بقى',
  'بقا', 'امبارح', 'النهارده', 'النهاردة', 'دلوقتي', 'بدري', 'متأخر',
  'بالليل', 'الصبح', 'عشان', 'علشان', 'لما', 'لو', 'و', 'ف', 'ومش', 'ومن',
  'وفي', 'الحمد', 'أخيرا', 'اخيرا', 'الحمد لله',
};
const Set<String> _exclam = {
  'جماعة', 'جماعه', 'حضرة', 'رجالة', 'خسارة', 'خساره', 'حلاوة', 'حلاوه',
  'فرحة', 'فرحتي', 'خيبة', 'خيبتي', 'حسرة', 'حسرتي', 'مصيبة', 'مصيبتي',
  'نهار', 'ليلة', 'ليلتي', 'داهية', 'داهيه', 'دهوتي', 'ريت', 'ريتني', 'سلام',
  'ساتر', 'رب', 'ربي', 'لهوي', 'لهوتي', 'سلامة', 'سلامه', 'بركة', 'بركه', 'شماتة',
};
const Set<String> _addrAdjBefore = {
  'إنت', 'انت', 'أنت', 'إنتي', 'انتي', 'مش', 'لسه', 'لسة', 'كمان', 'شكلك',
  'باينك', 'بانك', 'لو', 'ولا', 'يعني', 'بقيتي', 'بقيت', 'كنتي', 'ليه',
  'إزاي', 'ازاي', 'أكيد', 'اكيد', 'بجد', 'حضرتك', 'مانتي', 'مانت', 'طب',
  'طيب', 'إنتى', 'انتى',
};
const Set<String> _waterBefore = {
  'كوباية', 'كوبايه', 'كباية', 'كبايه', 'ازازة', 'إزازة', 'قزازة', 'زجاجة',
  'شوية', 'شويه', 'بق', 'جردل', 'حلة', 'كاس', 'اشرب', 'اشربي', 'اشربوا',
  'شرب', 'شربت', 'بشرب', 'هشرب', 'نشرب', 'تشرب', 'بتشرب', 'هتشرب', 'سخن',
  'سخني', 'غلي', 'اغلي', 'حط', 'حطي', 'ضيف', 'ضيفي', 'صب', 'صبي', 'قطرة', 'نقطة',
};
const Set<String> _waterAfter = {
  'ساقعة', 'ساقعه', 'سخنة', 'سخنه', 'معدنية', 'معدنيه', 'نضيفة', 'نضيفه',
  'فاترة', 'فاتره', 'باردة', 'بارده', 'مغلية', 'مغليه', 'ورد', 'الحنفية',
  'الحنفيه', 'البحر',
};
const Set<String> _counted = {
  'جنيه', 'جنية', 'دولار', 'ريال', 'يورو', 'سنة', 'سنه', 'مرة', 'مره', 'واحد',
  'واحدة', 'كيلو', 'متر', 'لتر', 'جرام', 'شخص', 'نفر', 'يوم', 'ألف', 'الف',
  'مليون', 'طالب', 'دقيقة', 'دقيقه', 'ساعة', 'ساعه', 'سؤال', 'صفحة', 'صفحه',
  'كتاب', 'فرد', 'عربية', 'واحده',
};
const Set<String> _heatCtx = {'الجو', 'الدنيا', 'الطقس', 'فيه', 'من', 'ده', 'موت'};
const Set<String> _heatAfter = {
  'أوي', 'اوي', 'جدا', 'جداً', 'نار', 'شديد', 'النهارده', 'النهاردة', 'موت',
};
const Set<String> _pigeonCtx = {
  'محشي', 'محشى', 'مشوي', 'مشوى', 'زغاليل', 'زغلول', 'جوز', 'زوج', 'برج',
  'طبق', 'صينية', 'فريك',
};
const Set<String> _eatAfter = {'يا', 'بسرعة', 'بسرعه', 'كويس', 'شوية', 'شويه', 'لقمة', 'لقمه'};
const Set<String> _noonBefore = {
  'بعد', 'قبل', 'صلاة', 'صلاه', 'لحد', 'لغاية', 'لغايه', 'من', 'وقت', 'أذان',
  'اذان', 'آذان', 'النهارده', 'النهاردة', 'بكرة', 'بكره', 'امبارح', 'إمبارح',
  'الساعة', 'الساعه', 'واحدة', 'واحده', 'اتنين', 'تلاتة', 'تلاته', 'أربعة',
  'اربعة', 'خمسة', 'اتناشر', 'حداشر',
};
const Set<String> _noonAfter = {'والعصر', 'والمغرب', 'كده', 'بالظبط'};
const Set<String> _numberWords = {
  'خمسين', 'عشرين', 'تلاتين', 'أربعين', 'اربعين', 'ستين', 'سبعين', 'تمانين',
  'تسعين', 'واحد', 'اتنين', 'تلاتة', 'أربعة', 'خمسة', 'ستة', 'سبعة',
  'تمانية', 'تسعة', 'عشرة',
};

String _stripClitic(String w) =>
    w.length > 3 ? w.replaceFirst(RegExp(r'^(?:و|ف)'), '') : w;

int _lexTag(Lexicon? lex, String w) => lex == null ? 0 : lex.tag(w);

/// True when the final ك (or ك + negation ش) is the 2nd-person pronoun.
bool isKSuffix(String word, GenderTables tables) {
  var w = word;
  if (w.endsWith('كش') && w.length > 3) w = w.substring(0, w.length - 1);
  if (!w.endsWith('ك') || w.length < 2) return false;
  if (w == 'لك') return true;
  final m = _definite.firstMatch(w);
  if (m != null &&
      !w.startsWith('لك') &&
      !w.startsWith('للك') &&
      w.length - m.end >= 2) {
    return false;
  }
  if (tables.kStem.contains(w) || tables.kStem.contains(_stripClitic(w))) {
    return false;
  }
  final cand = w.replaceFirst(RegExp(r'^(?:و|ف)?(?:ب|ل|ك)'), '');
  if (cand.length >= 3 && cand != w && (_kNouns.contains(cand) || tables.kStemLex.contains(cand))) {
    return false;
  }
  return w.length >= 3;
}

/// True when a ك after a long vowel is written for the masculine.
bool kGenderWritten(String word, GenderTables tables, [Lexicon? lex]) {
  var w = word.endsWith('كش') ? word.substring(0, word.length - 1) : word;
  if (w.endsWith('اك') && w.length > 4) {
    final stem = w.substring(0, w.length - 2);
    for (final host in [stem + 'ة', stem + 'ه']) {
      if ((_lexTag(lex, host) & adjf) != 0 ||
          femAdjRe.hasMatch(host) ||
          tables['_fem_states'].contains(host)) {
        return true;
      }
    }
  }
  if (w.endsWith('وك') && w.length > 4) {
    final host = w.substring(0, w.length - 1);
    if (RegExp(r'^(?:و|ف)?(?:ب|ه|ح|م|ما)?[يتن][\u0621-\u064A]{2,}و$').hasMatch(host)) {
      return true;
    }
    if (verbPerson('$hostا', lex) == 'pl' || (_lexTag(lex, '$hostا') & 1023) != 0) {
      return true;
    }
    if (lex != null && lex.isAmbiguous('$hostا')) return true;
    if (lex != null && lex.verbs.contains(host.substring(0, host.length - 1))) {
      return true;
    }
  }
  return false;
}

/// Shape rule: True when a ت-final word reads as a 1s/2ms perfect (-t)
/// that has a 2fs (-ti) and a 3fs (-it) twin.
bool tPerfect(String word, String ipa, GenderTables tables, {bool third = false}) {
  final w = word;
  if (!w.endsWith('ت') || _definite.hasMatch(w)) return false;
  if (tables.tNoun.contains(w) || tables.tNoun.contains(_stripClitic(w))) {
    return false;
  }
  final plain = ipa.replaceAll('ˈ', '').replaceAll('ˌ', '');
  var nucl = RegExp('[${_v}]').allMatches(plain).length;
  if (RegExp(r'^(?:و|ف)').hasMatch(w) &&
      RegExp(r'^(?:wi|wu|wo|w|fa|fi)').hasMatch(plain) &&
      w.length > 3 &&
      !tables.tVerb.contains(w)) {
    nucl -= 1;
  }
  if (_tShape.hasMatch(plain)) {
    return third ? nucl >= 2 : nucl >= 1;
  }
  if (!third && _tLongShape.hasMatch(plain) && nucl >= 2) return true;
  return false;
}

/// -ak -> -ik, -Vːk -> -Vːki, -akʃ -> -ikiːʃ (2fs object / possessive).
String femK(String ipa, {bool lowered = false}) {
  if (RegExp(r'[aɑ]kʃ$').hasMatch(ipa)) {
    return '${ipa.substring(0, ipa.length - 3)}ikiːʃ';
  }
  if (RegExp('[${_v}]ːkʃ\$').hasMatch(ipa)) {
    return '${ipa.substring(0, ipa.length - 1)}iːʃ';
  }
  if (RegExp('[${_v}]ːk\$').hasMatch(ipa)) {
    return '${ipa}i';
  }
  if (RegExp(r'[aɑe]k$').hasMatch(ipa)) {
    final low = lowered || RegExp(r'[ħʕ][aɑe]k$').hasMatch(ipa);
    return '${ipa.substring(0, ipa.length - 2)}${low ? 'ek' : 'ik'}';
  }
  if (RegExp('[^${_v}ː]k\$').hasMatch(ipa)) {
    return '${ipa}i';
  }
  return ipa;
}

/// 2ms perfect -t -> 2fs -ti.
String femT(String ipa) {
  if (ipa.endsWith('tʃ')) return '${ipa.substring(0, ipa.length - 1)}iːʃ';
  if (ipa.endsWith('tiʃ')) return '${ipa.substring(0, ipa.length - 1)}ːʃ';
  if (ipa.endsWith('t')) return '${ipa}i';
  return ipa;
}

/// 1s perfect -t -> 3fs -it, with Cairene syncope; with a clitic,
/// katabtu -> katabitu.
String thirdF(String ipa) {
  if (ipa.endsWith('t')) {
    var w = '${ipa.substring(0, ipa.length - 1)}it';
    w = w.replaceAllMapped(_syncope, (m) => '${m[1]}${m[2]}${m[3]}it');
    return w.replaceAllMapped(
        RegExp(r'([ħʕ])it$'), (m) => '${m[1]}et');
  }
  final m = _cliticIpa.firstMatch(ipa);
  if (m != null &&
      RegExp('[${_v}]').allMatches(m.group(1)!).length >= 2) {
    final w = '${m.group(1)}it${_clitic3fs[m.group(2)]}';
    return w.replaceAllMapped(_syncope, (mm) => '${mm[1]}${mm[2]}${mm[3]}it');
  }
  return ipa;
}

String femInta(String ipa) => ipa.replaceAll(RegExp(r'inta$'), 'inti');

bool _isFemAdj(String w, GenderTables tables, [Lexicon? lex]) {
  if (w.startsWith('ال')) return false;
  if ((_lexTag(lex, w) & adjf) != 0) return true;
  return femAdjRe.hasMatch(w);
}

bool _isMascAdj(String w, GenderTables tables, [Lexicon? lex]) {
  final w0 = w.length > 4 ? w.replaceFirst(RegExp(r'^(?:و|ف|مش)'), '') : w;
  if (tables['masc_adj'].contains(w) || tables['masc_adj'].contains(w0)) {
    return true;
  }
  return lex != null &&
      (lex.adjectives.contains(w) ||
          lex.adjectives.contains(w0) ||
          (_lexTag(lex, w) & adjm) != 0);
}

bool _isState(String w, GenderTables tables, Lexicon? lex, String g,
    {bool loose = false}) {
  final w0 = w.length > 4 ? w.replaceFirst(RegExp(r'^(?:و|ف)'), '') : w;
  if (g == 'm') {
    return tables['masc_adj'].contains(w0) && !tables['_evaluative'].contains(w0);
  }
  final tagged = (_lexTag(lex, w0) & adjf) != 0;
  if (loose) {
    return tagged || !w0.startsWith('م') || tables['_fem_states'].contains(w0);
  }
  if (tables['_evaluative'].contains(w0) || tables['_evaluative'].contains(w)) {
    return false;
  }
  if (w0.startsWith('م')) {
    return tagged || tables['_fem_states'].contains(w0);
  }
  return _stateRe.hasMatch(w0) && (tagged || femAdjRe.hasMatch(w0));
}

/// True when w is a verb in ـل + ي that also reads as the masculine +
/// the 1s dative لي.
bool dativeLiHost(String w, GenderTables tables, [Lexicon? lex]) {
  if (!w.endsWith('لي') || w.endsWith('يلي') || w.length < 4) return false;
  if (lex != null &&
      ((_lexTag(lex, w) & (nounTag | nposs | adjf | adjm | adjp)) != 0 ||
          lex.adjectives.contains(w))) {
    return false;
  }
  final host = w.substring(0, w.length - 1);
  if (lex != null && (_lexTag(lex, host) & (p23 | impms | p3ms)) != 0) {
    return true;
  }
  return RegExp(r'^(?:و|ف)?(?:ب|ه|م|ما)?ت[\u0621-\u064A]{2,}ل$').hasMatch(host) ||
      host == 'قول' ||
      host == 'شيل';
}

bool _impFsLike(String w, GenderTables tables, Lexicon? lex) {
  if (tables['fem_forms'].contains(w)) return true;
  if (lex == null ||
      !w.endsWith('ي') ||
      w.length < 3 ||
      (_lexTag(lex, w) & (nounTag | nposs | adjf | adjm | adjp)) != 0) {
    return false;
  }
  if (lex.isAmbiguous(w)) {
    final dk = lex.defaultKind(w);
    final dk0 = dk?.$1 ?? '';
    if (dk0 != 'imp' && dk0 != 'impf' && dk0 != 'perf') return false;
  }
  final h = w.substring(0, w.length - 1);
  return (_lexTag(lex, h) & impms) != 0 ||
      (lex.isAmbiguous(h) &&
          lex.formRows(h).any((row) => row.$2.any((f) =>
              f.tense == 'imp' && f.person == 'ms' && f.clitics.isEmpty)));
}

/// How surely w is an explicitly 2fs word: 1, 0.5, or 0.
double is2fsForm(String w, GenderTables tables, [Lexicon? lex]) {
  if (tables['fem_forms'].contains(w)) return 1;
  if (((_femKi.hasMatch(w) && !_kiNot.hasMatch(w)) || _femIki.hasMatch(w)) &&
      !w.startsWith('ال')) {
    return 1;
  }
  if (tables['_not_2fs'].contains(w) ||
      (w.length > 4 &&
          (w[0] == 'و' || w[0] == 'ف') &&
          tables['_not_2fs'].contains(w.substring(1)))) {
    return 0;
  }
  if (RegExp(r'^(?:م|ما)?ت[\u0621-\u064A]{2,}يش$').hasMatch(w)) {
    return w.endsWith('ليش') ? 0.5 : 1;
  }
  if (lex == null ||
      w.startsWith('ال') ||
      (lex.isAmbiguous(w) && lex.voiceIsOther(w))) {
    return 0;
  }
  final m = lex.tag(w);
  if ((m & k2fs) != 0 && !w.endsWith('ك') && !w.endsWith('كش')) return 1;
  if ((m & p2fs) == 0) return 0;
  if (w.endsWith('لي') && !w.endsWith('يلي')) return 0.5;
  final mm = RegExp(
          r'^(.*[^ي])ي((?:ه|ها|هم|نا|ني|لي|له|لها|لنا|لهم|ش|نيش|ليش|هاش|هوش|هومش)?)$')
      .firstMatch(w);
  if (mm != null && mm.group(1)!.length >= 2) {
    final stem = mm.group(1)!;
    final hosts = {
      stem + mm.group(2)!,
      stem,
      stem.replaceFirst(RegExp(r'^(?:م|ما)'), ''),
    };
    if (hosts.any((h) =>
        h.isNotEmpty &&
        (_lexTag(lex, h) != 0 || lex.isAmbiguous(h) || lex.verbs.contains(h)))) {
      return 1;
    }
  }
  return 1;
}

bool _isVerbK(String w, GenderTables tables) => _predVerb.hasMatch(w);

String? _vocTarget(List<String> words, int i, GenderTables tables) {
  final w = words[i];
  if (w == 'يا' && i + 1 < words.length) return words[i + 1];
  if (w.startsWith('يا') &&
      w.length > 3 &&
      (tables['female_names'].contains(w.substring(2)) ||
          tables['male_names'].contains(w.substring(2)) ||
          tables['fem_vocative'].contains(w.substring(2)) ||
          tables['masc_vocative'].contains(w.substring(2)))) {
    return w.substring(2);
  }
  return null;
}

/// (feminine score, masculine score) for one text (bare words, a pause is
/// [_pause]; [qmarks]: {index of a pause: true when it is a ؟}).
const String _pause = '\u2016';

(double, double) _addresseeCues(
    List<String> words, GenderTables tables, Lexicon? lex, Map<int, bool> qmarks) {
  double fem = 0, masc = 0;
  final n = words.length;
  final questions = List<bool>.filled(n, false);
  var k = 0;
  while (k < n) {
    var e = k;
    while (e < n && words[e] != _pause) e++;
    final q = words.sublist(k, e).any((x) => _question.contains(x)) ||
        (qmarks[e] ?? false);
    for (var m = k; m < e; m++) questions[m] = q;
    k = e + 1;
  }
  for (var i = 0; i < n; i++) {
    final w = words[i];
    if (w == _pause) continue;
    final prev = i > 0 && words[i - 1] != _pause ? words[i - 1] : '';
    final nxt = i + 1 < n && words[i + 1] != _pause ? words[i + 1] : '';
    final nxt2 = i + 2 < n && nxt.isNotEmpty && words[i + 2] != _pause
        ? words[i + 2]
        : '';
    if (tables['fem_pron'].contains(w)) {
      fem += 2;
    } else if ((tables['second_pron'].contains(w) ||
            tables['second_conj'].contains(w)) &&
        nxt.isNotEmpty) {
      if (nxt.startsWith('ال') &&
          RegExp(r'[ةه]$').hasMatch(nxt) &&
          nxt.length > 4 &&
          _isFemAdj(nxt.substring(2), tables, lex)) {
        fem += 2;
      } else if (_isFemAdj(nxt, tables, lex) ||
          (const {'مش', 'لسه', 'لسة', 'كمان', 'برضه'}.contains(nxt) &&
              _isFemAdj(nxt2, tables, lex))) {
        fem += 2;
      } else if (_isMascAdj(nxt, tables, lex) ||
          (const {'مش', 'لسه', 'لسة', 'كمان', 'برضه'}.contains(nxt) &&
              _isMascAdj(nxt2, tables, lex))) {
        masc += 2;
      }
    }
    final f2 = is2fsForm(w, tables, lex);
    if (prev.isEmpty &&
        nxt.isNotEmpty &&
        _impFsLike(w, tables, lex) &&
        _impFsLike(nxt, tables, lex)) {
      fem += 1;
    }
    if (f2 != 0) {
      fem += f2;
    } else if ((_addrAdjBefore.contains(prev) &&
                !tables['second_pron'].contains(prev) &&
                !tables['fem_pron'].contains(prev)) ||
            (prev.isEmpty &&
                !tables['third_f'].contains(nxt) &&
                !tables['first_person'].contains(nxt) &&
                !tables['third_m'].contains(nxt))) {
      final opening = prev.isEmpty;
      String? g;
      if (_isFemAdj(w, tables, lex) &&
          !tables['female_names'].contains(w) &&
          _isState(w, tables, lex, 'f', loose: !opening)) {
        g = 'f';
      } else if (_isMascAdj(w, tables, lex) &&
          (!opening || _isState(w, tables, lex, 'm'))) {
        g = 'm';
      }
      if (g != null) {
        final after = [
          for (var j = i + 1; j < i + 3 && j < n; j++)
            if (words[j] != _pause) verbPerson(words[j], lex),
        ];
        final prev2 = i > 1 && prev.isNotEmpty ? words[i - 2] : '';
        final w0 = w.replaceFirst(RegExp(r'^(?:و|ف|مش)'), '');
        double wt;
        if (after.isNotEmpty &&
            after[0] == '1s' &&
            tables['_complement_takers'].contains(
                w0.isNotEmpty ? w0.substring(0, w0.length - 1) : w0)) {
          wt = 0;
        } else if (questions[i] ||
            tables['_addr_strong'].contains(prev) ||
            tables['_addr_strong'].contains(prev2) ||
            after.any((a) => a == '2fs' || a == '23')) {
          wt = 1;
        } else {
          wt = 0.5;
        }
        if (g == 'f') {
          fem += wt;
        } else {
          masc += wt;
        }
      }
    }
    if (prev.isNotEmpty &&
        prev.endsWith('ك') &&
        isKSuffix(prev, tables) &&
        _isFemAdj(w, tables, lex) &&
        !tables['female_names'].contains(w) &&
        !w.startsWith('ال') &&
        _isVerbK(prev, tables)) {
      fem += 1;
    }
    final t = _vocTarget(words, i, tables);
    if (t != null) {
      final tb = t.replaceFirst(RegExp(r'^ال'), '');
      if (tables['female_names'].contains(t) ||
          tables['fem_vocative'].contains(tb) ||
          tables['fem_vocative'].contains(t)) {
        fem += 2;
      } else if (tables['male_names'].contains(t) ||
          tables['masc_vocative'].contains(tb) ||
          tables['masc_vocative'].contains(t)) {
        masc += 2;
      } else if (RegExp(r'[ة]$|تي$').hasMatch(t) && !_exclam.contains(t)) {
        fem += 1;
      }
    }
  }
  return (fem, masc);
}

/// 'f' when the text has a feminine-addressee cue that outweighs any
/// masculine one, 'm' when it has a masculine cue, else null.
String? detectAddressee(String text, GenderTables tables, [Lexicon? lex]) {
  final rawFem = _kasraSuffix.allMatches(text).length;
  final rawMasc = _fathaSuffix.allMatches(text).length;
  final toks = RegExp(r'[ء-يً-ْ]+|[،,.؟?!:;؛…]+')
      .allMatches(text)
      .map((m) => m.group(0)!)
      .toList();
  final words = [
    for (final w in toks)
      RegExp(r'[،,.؟?!:;؛…]').hasMatch(w) ? _pause : bare(w),
  ];
  final qmarks = <int, bool>{
    for (var i = 0; i < toks.length; i++)
      if (toks[i].contains('؟') || toks[i].contains('?')) i: true,
    toks.length: false,
  };
  var (fem, masc) = _addresseeCues(words, tables, lex, qmarks);
  final bt = bare(text);
  for (final m in [_startVoc.firstMatch(bt), _endVoc.firstMatch(bt)]) {
    if (m != null) {
      if (tables['female_names'].contains(m.group(1)!)) {
        fem += 2;
      } else if (tables['male_names'].contains(m.group(1)!)) {
        masc += 2;
      }
    }
  }
  fem += 2 * rawFem;
  masc += 2 * rawMasc;
  if (fem >= 1 && fem >= masc) return 'f';
  if (masc >= 1) return 'm';
  return null;
}

/// The person a pronoun word stands for, or null.
/// [sets] is the pronoun sets map (GenderTables.sets / SandhiTables.sets).
String? pronPerson(String w, Map<String, Set<String>> sets) {
  if (sets['fem_pron']?.contains(w) == true) return '2fs';
  if (sets['second_pron']?.contains(w) == true ||
      sets['second_conj']?.contains(w) == true) {
    return '2';
  }
  if (sets['first_person']?.contains(w) == true) return '1s';
  if (sets['third_f']?.contains(w) == true) return '3fs';
  if (sets['third_m']?.contains(w) == true) return '3ms';
  if (sets['plural_pron']?.contains(w) == true) return 'pl';
  return null;
}

bool _femCapable(String w, GenderTables tables) {
  final st = w.startsWith('ال') ? w.substring(2) : w;
  if (tables['fem_nouns'].contains(w) || RegExp(r'(?:[ةه]|ات)$').hasMatch(st)) {
    return true;
  }
  return _brokenPl.hasMatch(st) && !_humanPl.contains(w);
}

bool _isFemSubject(String w, GenderTables tables,
    [Lexicon? lex, bool strict = false, bool opening = false]) {
  if (w.contains(' ') || _notSubject.contains(w)) return false;
  final candidates = w.length > 3 && (w[0] == 'و' || w[0] == 'ف')
      ? [w, w.substring(1)]
      : [w];
  for (final w0 in candidates) {
    if (tables['third_f'].contains(w0) ||
        tables['fem_animate'].contains(w0) ||
        (tables['female_names'].contains(w0) && !tables['name_words'].contains(w0))) {
      return true;
    }
    if (!strict && tables['fem_nouns'].contains(w0)) return true;
  }
  if (strict) return false;
  var w0 = w.length > 3 && (w[0] == 'و' || w[0] == 'ف') && !w.startsWith('فا') && !w.startsWith('وا')
      ? w.substring(1)
      : w;
  if (w0.startsWith('ال') &&
      w0.length > 4 &&
      (w0.endsWith('ة') || (w0.endsWith('ه') && !w0.endsWith('اه') && !w0.endsWith('له')))) {
    return true;
  }
  if (w0.startsWith('ال') && w0.length > 5 && w0.endsWith('ات') && !_humanAt.contains(w0)) {
    return true;
  }
  if ((opening &&
          RegExp(r'[ة]$').hasMatch(w0) &&
          w0.length > 3 &&
          !_timeNouns.contains(w0) &&
          !_adverbs.contains(w0) &&
          !_isFemAdj(w0, tables, lex) &&
          !w0.endsWith('ية')) ||
      (opening && (w0 == 'حاجة' || w0 == 'حاجه'))) {
    return true;
  }
  if (_possFem.hasMatch(w0) &&
      w0.length >= 5 &&
      lex != null &&
      !lex.isAmbiguous(w0) &&
      (lex.tag(w0) & _verbTags) == 0) {
    return true;
  }
  return false;
}

bool _isMascSubject(String w, GenderTables tables) {
  final candidates = w.length > 3 && (w[0] == 'و' || w[0] == 'ف')
      ? [w, w.substring(1)]
      : [w];
  for (final w0 in candidates) {
    if (tables['third_m'].contains(w0) ||
        tables['masc_subj'].contains(w0) ||
        (tables['male_names'].contains(w0) && !tables['name_words'].contains(w0))) {
      return true;
    }
  }
  return false;
}

/// The person of a verb form that shows it unambiguously: '3fs' '2fs' '1s'
/// '3ms' '23' (بتـ: 2ms or 3fs) 'pl' or null.
String? verbPerson(String w, [Lexicon? lex]) {
  if (notImpf.contains(w) || w.startsWith('ال') || w.length < 3) return null;
  if (lex != null && lex.isAmbiguous(w)) return null;
  final m = _lexTag(lex, w);
  const persons = p3fs | p2fs | p1s | p3ms | p23 | ppl;
  for (final (bit, p) in [
    (p3fs, '3fs'), (p2fs, '2fs'), (p1s, '1s'), (p3ms, '3ms'), (p23, '23'), (ppl, 'pl'),
  ]) {
    if ((m & bit) != 0 && (m & persons & ~bit) == 0) return p;
  }
  if ((m & persons) != 0) return null;
  if (w.length < 4 || (m & (nounTag | nposs | adjf | adjm | adjp)) != 0) return null;
  if (_impf3ms.hasMatch(w)) {
    return w.endsWith('و') || w.endsWith('وا') ? 'pl' : '3ms';
  }
  if (_impfT.hasMatch(w) && !w.endsWith('ة')) {
    if (w.endsWith('و') || w.endsWith('وا')) return 'pl';
    return w.endsWith('ي') ? '2fs' : '23';
  }
  if (_impf1p.hasMatch(w)) return 'pl';
  return null;
}

/// What the context asks of one word.
class Target {
  String? person;
  bool inti = false;
  String? form;
  bool form1 = false;
}

/// True when the word is a 1s/2ms perfect that has 3fs / 2fs readings.
bool isTTarget(String w, String ipa, GenderTables tables, [Lexicon? lex]) {
  if (lex != null &&
      (lex.tag(w) & (nounTag | nposs)) != 0 &&
      (lex.tag(w) & _verbTags) == 0 &&
      !lex.isAmbiguous(w)) {
    return false;
  }
  if (lex != null) {
    for (final cand in [
      w,
      (w.isNotEmpty && (w[0] == 'و' || w[0] == 'ف') && w.length > 3)
          ? w.substring(1)
          : null,
    ]) {
      if (cand != null &&
          lex.isAmbiguous(cand) &&
          (lex.alternative(cand, person: '3fs') != null ||
              lex.alternative(cand, person: '2fs') != null)) {
        return true;
      }
    }
  }
  if (w.endsWith('ت')) {
    return tPerfect(w, ipa, tables) || tPerfect(w, ipa, tables, third: true);
  }
  if (_cliticSpell.hasMatch(w) && !_definite.hasMatch(w)) {
    return _cliticIpa.hasMatch(ipa.replaceAll('ˈ', '').replaceAll('ˌ', ''));
  }
  return false;
}

/// Decide the reading of every ambiguous word of one sentence.
///
/// [seq]: the sentence's words in order, as (bare text, raw text, IPA or
/// null, clause index). [addressee]: 'f' or 'm'. Returns one [Target] per word.
List<Target> plan(
    List<(String, String, String?, int)> seq, String? addressee,
    GenderTables tables, [Lexicon? lex]) {
  final words = [for (final s in seq) s.$1];
  final n = words.length;
  final out = [for (var i = 0; i < n; i++) Target()];
  final clauseOf = [for (final s in seq) s.$4];
  String? topic;
  final secondCtx = words.any((w) {
    final p = pronPerson(w, tables.sets);
    return p == '2' || p == '2fs';
  });
  final vocCtx = words.any((w) => w == 'يا');
  final firstCtx = words.any((w) => tables['first_person'].contains(w));

  bool sameClause(int j, int i) => j >= 0 && j < n && clauseOf[j] == clauseOf[i];

  int mods(int j, int i) {
    var k = j + 1;
    while (k < i &&
        (_quantPron.contains(words[k]) ||
            _demonstrative.contains(words[k]) ||
            (words[k].startsWith('ال') &&
                _isFemAdj(words[k].substring(2), tables, lex)))) {
      k++;
    }
    return k == i ? i - j - 1 : -99;
  }

  String? subjectBefore(int i) {
    var j = i - 1;
    var steps = 0;
    while (sameClause(j, i) && steps < 4) {
      final w = words[j];
      final p = pronPerson(w, tables.sets);
      if (p != null) return p;
      if (_adverbs.contains(w) || _rel.contains(w)) {
        if (_rel.contains(w) && sameClause(j - 1, i)) {
          final pw = words[j - 1];
          if (_isFemSubject(pw, tables, lex)) return '3fs';
          if (_isMascSubject(pw, tables)) return '3ms';
          return null;
        }
        j--;
        steps++;
        continue;
      }
      if (_demonstrative.contains(w)) {
        if (sameClause(j - 1, i) && !_clauseOpen.contains(words[j - 1])) {
          j--;
          steps++;
          continue;
        }
        return (w == 'دي' || w == 'دى' || w == 'ديه')
            ? '3fs'
            : (w == 'دول' ? 'pl' : '3ms');
      }
      final pw = sameClause(j - 1, i) ? words[j - 1] : '';
      final opens = pw.isEmpty ||
          _clauseOpen.contains(pw) ||
          _adverbs.contains(pw) ||
          (pw.length > 3 &&
              (pw[0] == 'و' || pw[0] == 'ف') &&
              _adverbs.contains(pw.substring(1)));
      if (sameClause(j - 1, i) &&
          (_femHeads.contains(words[j - 1]) == true ||
              (RegExp(r'[ة]$').hasMatch(words[j - 1]) &&
                  !words[j - 1].startsWith('ال') &&
                  words[j - 1].length > 3 &&
                  !_isFemAdj(words[j - 1], tables, lex) &&
                  !_timeNouns.contains(words[j - 1])))) {
        return '3fs';
      }
      if (sameClause(j - 1, i) &&
          w.startsWith('ال') &&
          !_humanPl.contains(words[j - 1]) &&
          _brokenPl.hasMatch(words[j - 1]) &&
          j == i - 1 &&
          (j - 1 == 0 ||
              !sameClause(j - 2, i) ||
              _clauseOpen.contains(words[j - 2]))) {
        return '3fs';
      }
      if (_isFemSubject(w, tables, lex, !opens, opens)) return '3fs';
      if (opens &&
          j == i - 1 &&
          tables['female_names'].contains(w) &&
          !w.startsWith('ال') &&
          !_clauseOpen.contains(w) &&
          !_nameFunction.contains(w)) {
        return '3fs';
      }
      if (_isMascSubject(w, tables)) return '3ms';
      if (opens &&
          j == i - 1 - mods(j, i) &&
          w.startsWith('ال') &&
          w.length > 4 &&
          words[i].endsWith('ت') &&
          !_defTime.contains(w) &&
          !_isFemAdj(w.substring(2), tables, lex) &&
          !_humanPl.contains(w)) {
        return '3fs';
      }
      if (verbPerson(w, lex) != null ||
          (seq[j].$3 != null && isTTarget(w, seq[j].$3!, tables, lex))) {
        return null;
      }
      if (_clauseOpen.contains(w)) return null;
      j--;
      steps++;
    }
    return null;
  }

  String? relativeHead(int i) {
    var j = i - 1;
    while (sameClause(j, i) && j >= i - 8) {
      final w = words[j];
      if (pronPerson(w, tables.sets) != null || _clauseOpen.contains(w)) return null;
      if (_rel.contains(w)) {
        if (!sameClause(j - 1, i)) return null;
        var k = j - 1;
        if (_demonstrative.contains(words[k]) && sameClause(k - 1, i)) k--;
        if (words[i].endsWith('ها') && i == j + 1) return null;
        if (_isFemSubject(words[k], tables, lex) ||
            (sameClause(k - 1, i) &&
                _femHeads.contains(words[k - 1]) == true)) {
          return '3fs';
        }
        if (words[k].startsWith('ال') &&
            _femCapable(words[k], tables) &&
            !_isMascSubject(words[k], tables)) {
          return '3fs';
        }
        if (_isMascSubject(words[k], tables)) return '3ms';
        return null;
      }
      j--;
    }
    return null;
  }

  String? lemma(String w) {
    if (lex == null) {
      return w.endsWith('ت') ? w.substring(0, w.length - 1) : null;
    }
    for (final c in [
      w,
      (w.isNotEmpty && (w[0] == 'و' || w[0] == 'ف') && w.length > 3)
          ? w.substring(1)
          : null,
    ]) {
      final rows = c != null ? lex.rows(c) : <(String, String)>[];
      for (final (_, feats) in rows) {
        for (final x in feats.split(',')) {
          final xx = x.trim();
          if (xx.contains(':') && !xx.startsWith('voice:')) {
            return xx.split(':')[0].split('#')[0];
          }
        }
      }
    }
    return w.endsWith('ت') ? w.substring(0, w.length - 1) : null;
  }

  String? subjectAfter(int i) {
    var j = i + 1;
    var steps = 0;
    final lm = lemma(words[i]);
    final intrans = intransitive.contains(lm) || changeVerbs.contains(lm);
    while (sameClause(j, i) && steps < 3) {
      final w = words[j];
      final p = pronPerson(w, tables.sets);
      if (p == '3fs' || p == '1s' || p == '2fs') return p;
      if (_isFemSubject(w, tables, lex, true)) return '3fs';
      if (intrans &&
          steps == 0 &&
          !w.startsWith('بال') &&
          !w.startsWith('لل') &&
          !w.startsWith('وال') &&
          (_isFemSubject(w, tables, lex) ||
              (RegExp(r'[ة]$').hasMatch(w) &&
                  !_isFemAdj(w, tables, lex) &&
                  !_adverbs.contains(w) &&
                  !_timeNouns.contains(w) &&
                  w.length > 2) ||
              (w.startsWith('ال') && w.endsWith('ات')) ||
              (changeVerbs.contains(lm) &&
                  w.startsWith('ال') &&
                  w.length > 4 &&
                  !_isMascSubject(w, tables) &&
                  !_humanPl.contains(w) &&
                  _femCapable(w, tables)))) {
        return '3fs';
      }
      if (steps == 0 &&
          newsVerbs.contains(lm) &&
          w.startsWith('ال') &&
          w.length > 4 &&
          (RegExp(r'[ةه]$').hasMatch(w) || w.endsWith('ات')) &&
          !_isFemAdj(w.substring(2), tables, lex)) {
        return '3fs';
      }
      final nx = sameClause(j + 1, i) ? words[j + 1] : '';
      if (steps == 0 &&
          changeVerbs.contains(lm) &&
          lm != null &&
          (lm.startsWith('ا') || lm.startsWith('ت') || lm.startsWith('إ')) &&
          !w.startsWith('ال') &&
          w.length >= 3 &&
          nx.startsWith('ال') &&
          !_timeNouns.contains(w) &&
          !_adverbs.contains(w) &&
          !_isMascSubject(w, tables) &&
          !_isFemAdj(w, tables, lex) &&
          pronPerson(w, tables.sets) == null) {
        return '3fs';
      }
      if (steps == 0 &&
          (newsVerbs.contains(lm) || changeVerbs.contains(lm)) &&
          !w.startsWith('ال') &&
          (RegExp(r'(?:[ةه]|ات)$').hasMatch(w) || _brokenPl.hasMatch(w)) &&
          w.length > 3 &&
          nx.startsWith('ال') &&
          !_isFemAdj(w, tables, lex) &&
          !_timeNouns.contains(w)) {
        return '3fs';
      }
      if (_isMascSubject(w, tables)) return '3ms';
      if (_adverbs.contains(w)) {
        j++;
        steps++;
        continue;
      }
      return null;
    }
    return null;
  }

  String? nextVerb(int i) {
    var j = i + 1;
    while (j < n && j <= i + 10) {
      final w = words[j];
      if (pronPerson(w, tables.sets) != null ||
          _isFemSubject(w, tables, lex, true) ||
          _isMascSubject(w, tables) ||
          _clauseOpen.contains(w)) {
        return null;
      }
      final p = verbPerson(w, lex);
      if (p != null &&
          ((sameClause(j, i) && j <= i + 4) ||
              ((w[0] == 'و' || w[0] == 'ف') &&
                  (p == '3fs' || p == '1s' || p == '2fs')))) {
        return p;
      }
      if (p != null ||
          (seq[j].$3 != null && isTTarget(w, seq[j].$3!, tables, lex))) {
        if (!sameClause(j, i)) return null;
      }
      j++;
    }
    return null;
  }

  bool obj1s(int i) {
    final w = words[i];
    if (RegExp(r'تني(?:ش)?$').hasMatch(w) || RegExp(r'تلي(?:ش)?$').hasMatch(w)) {
      return true;
    }
    final j = i + 1;
    return sameClause(j, i) && _me.contains(words[j]);
  }

  for (var i = 0; i < n; i++) {
    final (w, raw, ipa, _) = seq[i];
    final p = pronPerson(w, tables.sets);
    if (p != null) {
      topic = p == '2' ? (addressee == 'f' ? '2fs' : '2ms') : p;
      continue;
    }
    if (ipa == null) continue;
    if ((i == 0 || clauseOf[i - 1] != clauseOf[i] || _clauseOpen.contains(words[i - 1])) &&
        !isTTarget(w, ipa, tables, lex) &&
        verbPerson(w, lex) == null) {
      if (_isFemSubject(w, tables, lex)) {
        topic = '3fs';
        continue;
      }
      if (_isMascSubject(w, tables)) {
        topic = '3ms';
        continue;
      }
    }
    if (!isTTarget(w, ipa, tables, lex)) {
      final vp = verbPerson(w, lex);
      if (i > 0 && _god.contains(words[i - 1])) continue;
      if (vp == '3fs' || vp == '2fs' || vp == '1s' || vp == '3ms' || vp == 'pl') {
        topic = vp;
      } else if (vp == '23' &&
          topic != '3fs' &&
          topic != '2ms' &&
          topic != '2fs') {
        topic = secondCtx ? (addressee == 'f' ? '2fs' : '2ms') : '3fs';
      }
      continue;
    }
    String? person;
    if (raw.endsWith('تِ')) {
      person = '2fs';
    } else if (raw.endsWith('تْ')) {
      person = '3fs';
    } else if (raw.endsWith('تَ') || raw.endsWith('تُ')) {
      person = '1s';
    }
    if (person == null) {
      var sb = subjectBefore(i);
      sb ??= relativeHead(i);
      if (sb != null) {
        person = sb == '2' ? (addressee == 'f' ? '2fs' : '2ms') : sb;
      }
    }
    if (person == null) person = subjectAfter(i);
    if (person == null) {
      final nv = nextVerb(i);
      if (nv == '1s' || nv == '3fs' || nv == '2fs') {
        person = nv;
      } else if (nv == '23') {
        if (secondCtx) {
          person = addressee == 'f' ? '2fs' : '2ms';
        } else if (topic != '1s' && !firstCtx) {
          person = '3fs';
        }
      }
    }
    if (person == null && obj1s(i)) {
      if (secondCtx ||
          vocCtx ||
          words.asMap().entries.any((e) =>
              sameClause(e.key, i) && _question.contains(words[e.key]))) {
        person = addressee == 'f' ? '2fs' : '2ms';
      } else {
        person = '3fs';
      }
    }
    if (person == null &&
        (topic == '3fs' || topic == '2fs' || topic == '1s' || topic == '2ms')) {
      person = topic;
    }
    if (person == null && addressee == 'f' && (secondCtx || vocCtx) && !firstCtx) {
      person = '2fs';
    }
    if (person == null && !firstCtx && topic == null) {
      var j = i + 1;
      while (sameClause(j, i) && j <= i + 3) {
        final wj = words[j];
        if (_isFemAdj(wj, tables, lex) &&
            !tables['female_names'].contains(wj) &&
            !(words[j - 1].startsWith('ال') ||
                (j > i + 1 && words[j - 1].endsWith('ة')))) {
          person = '3fs';
          break;
        }
        if (_isMascAdj(wj, tables, lex)) break;
        j++;
      }
    }
    topic = person ?? '1s';
    if (person == '3fs' || person == '2fs') out[i].person = person;
  }
  if (addressee == 'f') {
    for (var i = 0; i < n; i++) {
      if (seq[i].$3 != null && tables['second_pron'].contains(words[i])) {
        out[i].inti = true;
      }
    }
  }
  if (lex != null) {
    _homographs(seq, words, clauseOf, out, tables, lex, secondCtx || vocCtx);
    _formCues(seq, words, clauseOf, out, tables, lex);
  }
  return out;
}

String? _subjectLike(String w, GenderTables tables, Lexicon? lex) {
  if (pronPerson(w, tables.sets) == '3ms' ||
      pronPerson(w, tables.sets) == '3fs' ||
      pronPerson(w, tables.sets) == 'pl') {
    return 'pron';
  }
  if (w.startsWith('ال') && w.length > 3 && !_defTime.contains(w) && !_humanPl.contains(w)) {
    return (_isFemSubject(w, tables, lex, true) || _isMascSubject(w, tables))
        ? 'human'
        : 'thing';
  }
  return null;
}

void _formCues(List<(String, String, String?, int)> seq, List<String> words,
    List<int> clauseOf, List<Target> out, GenderTables tables, Lexicon lex) {
  final n = words.length;
  for (var i = 0; i < n; i++) {
    final w = words[i];
    if (seq[i].$3 == null ||
        !lex.isAmbiguous(w) ||
        (lex.voiceIsOther(w) && lex.adjectives.contains(w))) {
      continue;
    }
    final prev = i > 0 && clauseOf[i - 1] == clauseOf[i] ? words[i - 1] : '';
    final nxt = i + 1 < n && clauseOf[i + 1] == clauseOf[i] ? words[i + 1] : '';
    final rows = lex.formRows(w);
    final feats = [for (final (_, fl) in rows) ...fl];
    final has1 = feats.any((f) => f.lemma.endsWith('#I'));
    final has2 = feats.any((f) => f.lemma.endsWith('#II'));
    var subj = _subjectLike(prev, tables, lex);
    if (subj != null &&
        lex.voiceIsOther(w) &&
        !w.endsWith('ت') &&
        !w.endsWith('و') &&
        !w.endsWith('وا') &&
        !(w.isNotEmpty && 'تينأابه'.contains(w[0])) &&
        (prev.endsWith('ة') || (prev.startsWith('ال') && prev.endsWith('ه'))) &&
        _femCapable(prev, tables)) {
      continue;
    }
    if (subj == null && out[i].person == '3fs') {
      var j = i - 1;
      while (j >= 0 && j >= i - 6 && clauseOf[j] == clauseOf[i]) {
        final wj = words[j];
        if (_clauseOpen.contains(wj) || verbPerson(wj, lex) != null) break;
        subj = _subjectLike(wj, tables, lex);
        if (subj != null) break;
        j--;
      }
    }
    if ((has1 && has2 && subj != null && subj != 'human' && (nxt.isEmpty || _noObjectAfter.contains(nxt))) ||
        (has1 && has2 && subj != null && subj == 'human' && subj == _subjectLike(prev, tables, lex) && (nxt.isEmpty || _noObjectAfter.contains(nxt)))) {
      out[i].form1 = true;
      if (out[i].person == null && out[i].form == null) out[i].form = 'formI';
      continue;
    }
    final part = [for (final f in feats) if (f.tense == 'ap' || f.tense == 'pp') f];
    if (part.length >= 2 && subj == 'thing' && !w.startsWith('ال') && out[i].form == null) {
      out[i].form = 'passive';
    }
  }
}

void _homographs(List<(String, String, String?, int)> seq, List<String> words,
    List<int> clauseOf, List<Target> out, GenderTables tables, Lexicon lex,
    bool addressed) {
  final n = words.length;
  final kWords = words.any((w) =>
      ((w.endsWith('ك') || w.endsWith('كي')) && isKSuffix(w, tables)) ||
      _polite.contains(w));
  for (var i = 0; i < n; i++) {
    final w = words[i];
    if (seq[i].$3 == null ||
        !(lex.isAmbiguous(w) || lex.shaddaOnly.contains(w)) ||
        out[i].person != null) {
      continue;
    }
    if (_impOpeners.contains(w)) continue;
    var kind = lex.defaultKind(w);
    if (kind == null) continue;
    final nounRead = kind.$1 == 'voice' && kind.$2 == '';
    if (nounRead) {
      (String, List<Feature>)? fr;
      try {
        fr = lex.formRows(w).firstWhere((row) => row.$2.isNotEmpty);
      } catch (_) {
        fr = null;
      }
      if (fr == null) continue;
      kind = (fr.$2[0].tense, fr.$2[0].person);
    }
    final prev = i > 0 && clauseOf[i - 1] == clauseOf[i] ? words[i - 1] : '';
    final nxt = i + 1 < n && clauseOf[i + 1] == clauseOf[i] ? words[i + 1] : '';
    if (kind.$1 == 'imp') {
      if (_oneSBefore.contains(prev) || tables['first_person'].contains(prev)) {
        out[i].form = '1s';
      }
      continue;
    }
    if (kind.$1 == 'perf' &&
        kind.$2 == '3ms' &&
        pronPerson(prev, tables.sets) == '3ms') {
      out[i].form = 'perf';
      continue;
    }
    if (lex.shaddaOnly.contains(w) || nounRead) {
      if ((prev.isEmpty || _impOpeners.contains(prev)) &&
          (addressed || kWords) &&
          nxt.isNotEmpty &&
          pronPerson(nxt, tables.sets) == null &&
          !_impersonal.contains(w)) {
        out[i].form = 'imp';
      }
      continue;
    }
    final opening = prev.isEmpty || _impOpeners.contains(prev);
    if (!opening ||
        pronPerson(nxt, tables.sets) != null ||
        _rel.contains(nxt) ||
        _impersonal.contains(w)) {
      continue;
    }
    if ((addressed || kWords) &&
        !(nxt.startsWith('ال') &&
            lex.defaultKind(w) != null &&
            _intransLemmas.contains(w))) {
      out[i].form = 'imp';
    }
  }
}

/// The shape rules only (no lexicon readings), on the units of [clauses]
/// in place; the pipeline uses [plan] + the lexicon.
void apply(List<List<Unit>> clauses, String? addressee, GenderTables tables,
    [Lexicon? lex]) {
  final seq = <(String, String, String?, int)>[];
  final units = <Unit>[];
  for (var ci = 0; ci < clauses.length; ci++) {
    for (final u in clauses[ci]) {
      final ok = !u.fixed && u.ipa.length == 1;
      seq.add((bare(u.text), u.text, ok ? u.ipa[0] : null, ci));
      units.add(u);
    }
  }
  final targets = plan(seq, addressee, tables, lex);
  for (var k = 0; k < units.length; k++) {
    final u = units[k];
    final t = targets[k];
    final (w, raw, ipa, _) = seq[k];
    if (ipa == null) continue;
    var newIpa = ipa;
    if (t.person == '3fs') {
      newIpa = thirdF(newIpa);
    } else if (t.person == '2fs' && w.endsWith('ت')) {
      newIpa = femT(newIpa);
    }
    if (t.inti) newIpa = femInta(newIpa);
    if (((addressee == 'f' && !raw.endsWith('كَ')) || raw.endsWith('كِ')) &&
        isKSuffix(w, tables)) {
      newIpa = femK(newIpa);
    }
    u.ipa = [newIpa];
  }
}

/// {index: ipa} for the words whose common reading the sentence decides.
Map<int, String> wordSenses(
    List<(String, String, String?, int)> seq, GenderTables tables,
    [Lexicon? lex]) {
  final words = [for (final x in seq) x.$1];
  final out = <int, String>{};
  final n = words.length;
  for (var i = 0; i < n; i++) {
    final (w, raw, ipa, c) = seq[i];
    if (ipa == null) continue;
    final prev = i > 0 && seq[i - 1].$4 == c ? words[i - 1] : '';
    final nxt = i + 1 < n && seq[i + 1].$4 == c ? words[i + 1] : '';
    final prevNum = i > 0 && seq[i - 1].$3 == null && seq[i - 1].$4 == c;
    final w0 = w.replaceFirst(RegExp(r'^(?:و|ف|ب|ل)?(?:ال|لل)?'), '');
    if ((w0 == 'مية' || w0 == 'ميه') && w.length - w0.length <= 3) {
      final hundred = prevNum ||
          _counted.contains(nxt) ||
          (nxt.startsWith('و') && _numberWords.contains(nxt.substring(1))) ||
          (w.startsWith('ال') && prev == 'في' && i > 1 && seq[i - 2].$3 == null);
      final water = _waterBefore.contains(prev) ||
          _waterAfter.contains(nxt) ||
          (w != w0 && !hundred);
      if (hundred) {
        out[i] = ipa.replaceAll(RegExp(r'm[ae]jja'), 'mijja');
      } else if (water) {
        out[i] = ipa.replaceAll(RegExp(r'm[ie]jja'), 'majja');
      }
    } else if (w0 == 'حمام' ||
        RegExp(r'^حمام(?:ي|ك|ه|ها|هم|نا|كم)$').hasMatch(w0)) {
      if (!(nxt.isNotEmpty && _pigeonCtx.contains(nxt)) &&
          !(prev.isNotEmpty && _pigeonCtx.contains(prev))) {
        out[i] = ipa.contains('ħamm')
            ? ipa
            : ipa.replaceFirstMapped(
                RegExp(r'ħ([aɑ])m([aɑ])'), (m) => 'ħ${m[1]}mm${m[2]}');
      }
    } else if (w0 == 'حر') {
      if (w != w0 || _heatCtx.contains(prev) || _heatAfter.contains(nxt)) {
        out[i] = ipa.replaceAll(RegExp(r'ħ[uo]rr'), 'ħarr');
      }
    } else if (w == 'كل' &&
        _eatAfter.contains(nxt) &&
        (prev.isEmpty || prev == 'يلا' || prev == 'طب' || prev == 'و' || prev == 'بس')) {
      out[i] = ipa.replaceAll(RegExp(r'kull$'), 'kul');
    } else if (w == 'برد' &&
        (pronPerson(prev, tables.sets) == '3ms' ||
            (prev.startsWith('ال') && (i < 2 || seq[i - 2].$4 != c)))) {
      out[i] = ipa.replaceAll(RegExp(r'bard$'), 'birid');
    } else if (w0 == 'ضهر' &&
        w != w0 &&
        w.length - w0.length <= 3 &&
        (_noonBefore.contains(prev) ||
            prevNum ||
            _noonAfter.contains(nxt) ||
            prev.startsWith('الساع') ||
            RegExp(r'صل[يى]').hasMatch(prev))) {
      out[i] = ipa.replaceAll(RegExp(r'd([ɑa])hr'), 'dohr');
    } else if ((w == 'حاجة' || w == 'حاجه') && prev == 'يا') {
      out[i] = ipa.replaceAll(RegExp(r'ħaːɡa$'), 'ħaɡɡa');
    } else if ((w == 'بيه' || w == 'وبيه') &&
        RegExp(r'biːh$').hasMatch(ipa) &&
        (prev == 'يا' ||
            prev == 'باشا' ||
            tables['male_names'].contains(prev) ||
            prev.startsWith('ال'))) {
      out[i] = ipa.replaceAll(RegExp(r'biːh$'), 'beːh');
    } else if (w == 'معلم' && prev == 'يا') {
      out[i] = ipa.replaceAll(RegExp(r'm[ou]ʕallim$'), 'meʕallim');
    } else if (RegExp(r'^[\u0621-\u064A]ا[\u0621-\u064A]{2}ه$').hasMatch(w) &&
        RegExp(r'[aɑ]$').hasMatch(ipa)) {
      var k = i - 1;
      while (k >= 0 &&
          seq[k].$4 == c &&
          (_rel.contains(words[k]) ||
              words[k] == 'مش' ||
              words[k] == 'كنت' ||
              words[k] == 'لسه')) {
        k--;
      }
      if (k >= 0 &&
          seq[k].$4 == c &&
          (tables['second_pron'].contains(words[k]) ||
              tables['third_m'].contains(words[k]) ||
              _isMascSubject(words[k], tables))) {
        out[i] = ipa.replaceAll(RegExp(r'[aɑ]$'), 'u');
      }
    }
  }
  return out;
}
