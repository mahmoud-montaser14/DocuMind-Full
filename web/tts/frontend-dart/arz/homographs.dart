/// Homographs: one undiacritized spelling, two common Cairene readings,
/// and only the sentence tells which one is meant.
/// Direct port of `code/arz_frontend/homographs.py`.
library;

import '../assets.dart';
import 'gender.dart';
import 'lexicon.dart';

/// The homograph cue sets + NOUN_VERB table (from `assets/arz/homographs.json`).
class HomographTables {
  HomographTables._(this.sets, this.nounVerb);

  final Map<String, Set<String>> sets;

  /// spelling -> (noun IPA, verb IPA, default, next-word verb cues on).
  final Map<String, (String, String, String, bool)> nounVerb;

  Set<String> operator [](String key) => sets[key] ?? const {};

  static Future<HomographTables> load(AssetLoader assets) async {
    final data = await assets.readJson('arz/homographs.json');
    final sets = <String, Set<String>>{};
    for (final e in data.entries) {
      if (e.value is List) {
        sets[e.key] = {...(e.value as List).cast<String>()};
      }
    }
    final nounVerb = <String, (String, String, String, bool)>{};
    for (final e in (data['noun_verb'] as Map).entries) {
      final v = (e.value as List);
      nounVerb[e.key as String] =
          (v[0] as String, v[1] as String, v[2] as String, v[3] as bool);
    }
    return HomographTables._(sets, nounVerb);
  }
}

final RegExp _haraka = RegExp('[\u064B-\u0652]');
final RegExp _nafs = RegExp(r'^(?:و|ف)?نفس(ي|ك|ه|ها|نا|كم|كو|هم)$');

const Set<String> _elative = {
  'أقوى', 'اقوى', 'أكبر', 'اكبر', 'أهم', 'اهم', 'أصعب', 'اصعب', 'أحسن', 'احسن',
  'أضعف', 'اضعف', 'أفضل', 'افضل', 'أغلب', 'اغلب', 'معظم', 'بعض', 'باقي',
  'أشهر', 'اشهر', 'أكتر', 'اكتر', 'أقل', 'اقل', 'أغنى', 'أعظم', 'كل',
};
const Set<String> _number = {
  'تلات', 'تلاتة', 'اتنين', 'أربع', 'اربع', 'أربعة', 'خمس', 'خمسة', 'ست',
  'ستة', 'سبع', 'سبعة', 'تمن', 'تمانية', 'تسع', 'تسعة', 'عشر', 'عشرة', 'كام',
  'عدة', 'تلاته', 'أربعه', 'خمسه', 'سته', 'سبعه',
};
const Set<String> _elativesNotImpf = {
  'أكتر', 'اكتر', 'أحسن', 'احسن', 'أكبر', 'اكبر', 'أقل', 'اقل', 'أصغر', 'اصغر',
  'أول', 'اول', 'أبدا', 'ابدا', 'أهم', 'اهم', 'أجمل', 'أسرع', 'أخيرا', 'أصلا',
  'أكيد', 'اكيد', 'أهو', 'اهو', 'أوي', 'اوي', 'أيوه', 'أبو', 'أخو', 'أمي',
  'أبويا', 'أهلا', 'أصل', 'إيه', 'ايه', 'إن', 'ان', 'إنه', 'إني', 'إنك',
  'إنها', 'يعني', 'يلا', 'يا', 'ياريت', 'تقريبا', 'تحت', 'تاني', 'تالت', 'تمام',
};
const Set<String> _be = {
  'يكون', 'تكون', 'أكون', 'اكون', 'نكون', 'يبقى', 'تبقى', 'أبقى', 'ابقى',
  'نبقى', 'يبقوا', 'يكونوا',
};
const Set<String> _take = {
  'خد', 'خدي', 'خدوا', 'آخد', 'اخد', 'ناخد', 'ياخد', 'تاخد', 'بياخد', 'باخد',
  'بتاخد', 'هاخد', 'هتاخد', 'نخد', 'واخد', 'واخدة', 'أخد', 'اخدت', 'أخدت',
};
const Set<String> _fih = {'فيه', 'فيها', 'فيهم', 'فيك', 'فيكي', 'فيكم'};
const Set<String> _omrPrev = {
  'طول', 'وطول', 'من', 'في', 'على', 'آخر', 'اخر', 'باقي', 'بقية', 'نص', 'قد', 'طوال',
};
const Set<String> _omrNext = {'ما', 'ماهو', 'الإنسان', 'الانسان', 'الواحد', 'طويل', 'مديد'};
const Set<String> _teamsNextNot = {
  'بين', 'بينك', 'بيني', 'بينه', 'بينها', 'بينهم', 'بيننا', 'بينكم', 'كبير', 'ده', 'دا',
};
const Set<String> _diffFemHeads = {
  'السرعة', 'القوة', 'الخبرة', 'الجودة', 'الإمكانيات', 'الامكانيات',
};
const Set<String> _minutePrev = {
  'آخر', 'اخر', 'أول', 'اول', 'كام', 'نص', 'ربع', 'كل', 'في', 'من', 'لحد',
  'بعد', 'قبل', 'خلال', 'حوالي', 'لمدة', 'مدة', 'استنى', 'استني', 'ثانية',
  'ثواني', 'دقيقة', 'ساعة',
};
const Set<String> _preciseNext = {'جدا', 'جداً', 'أوي', 'اوي', 'قوي', 'أكتر', 'اكتر', 'ومظبوطة'};
const Set<String> _precisePrev = {
  'بطريقة', 'بصورة', 'بصوره', 'بشكل', 'مش', 'مشكلة', 'معلومات', 'حسابات',
  'تفاصيل', 'أرقام', 'ارقام', 'بيانات', 'نتايج', 'نتائج', 'إجابة', 'إجابات',
  'عملية', 'عمليات', 'ملاحظة', 'ملاحظات', 'دقيقة',
};
const Set<String> _flourNot = {'بشكل', 'أكون', 'اكون', 'يكون', 'تكون', 'نكون', 'مش', 'جدا'};
const Set<String> _seriousNext = {
  'يا', 'ولا', 'قوي', 'أوي', 'اوي', 'جدا', 'علشان', 'عشان', 'بقى', 'خالص',
  'كده', 'وأنا', 'وانا',
};
const Set<String> _flagPrev = {
  'رفع', 'رفعوا', 'رافع', 'رافعين', 'شايل', 'شايلين', 'ألوان', 'الوان',
  'بألوان', 'بالوان', 'لون',
};
const Set<String> _flagNext = {
  'مصر', 'البلد', 'المغرب', 'ألمانيا', 'المانيا', 'فلسطين', 'السعودية',
  'الجزائر', 'تونس', 'العراق', 'سوريا', 'لبنان', 'الأردن', 'الاردن', 'قطر',
  'الإمارات', 'الامارات', 'فرنسا', 'إنجلترا', 'انجلترا', 'أمريكا', 'امريكا',
  'الدولة', 'النادي', 'الأهلي', 'الاهلي', 'الزمالك',
};
const Set<String> _life = {
  'حياتك', 'حياتها', 'حياته', 'حياتي', 'حياتكم', 'حياتنا', 'لحظتك', 'اللحظة', 'يومك',
};
const Set<String> _presenterNext = {
  'له', 'لها', 'ليه', 'ليها', 'ليك', 'ليكي', 'لنا', 'لينا', 'ليهم', 'لهم',
  'شكوى', 'عرض', 'طلب',
};
const Set<String> _husnNext = {
  'الحظ', 'النية', 'النيه', 'نية', 'نيته', 'نيتها', 'نيتك', 'الخلق', 'الظن',
  'التصرف', 'الاختيار', 'الاستماع', 'الجوار',
};
const Set<String> _refereeNext = {
  'الماتش', 'المباراة', 'الراية', 'الرايه', 'اللقاء', 'الفيديو', 'الساحة',
  'ساحة', 'مساعد', 'دولي', 'أجنبي', 'اجنبي', 'مصري', 'المقابلة',
};
const Set<String> _poetryPrev = {
  'بيت', 'بيوت', 'إلقاء', 'القاء', 'ديوان', 'دواوين', 'قصيدة', 'يكتب',
  'بيكتب', 'بيكتبوا', 'بتكتب', 'كتب', 'يقول', 'بيقول', 'شاعر', 'أبيات',
  'ابيات', 'درس',
};
const Set<String> _poetryNext = {'عامي', 'حر', 'عربي', 'جاهلي'};
const Set<String> _wokePrev = {'لما', 'ولما', 'هو', 'وهو', 'اللي', 'ما', 'أول', 'بعد'};
const Set<String> _satPrev = {'كل', 'يوم', 'لحد', 'من', 'للسبت'};
const Set<String> _satNext = {'الجاي', 'اللي', 'الصبح', 'بالليل'};
const Set<String> _pronAla = {
  'عليه', 'عليها', 'عليهم', 'علينا', 'عليا', 'عليك', 'عليكي', 'عليكم',
};
const Set<String> _commonAdj = {
  'شيك', 'رياضي', 'جديد', 'قديم', 'خفيف', 'تقيل', 'غالي', 'رخيص', 'بيتي',
  'صحي', 'عالي', 'واطي', 'طويل', 'قصير', 'نضيف', 'بسيط', 'هستيري', 'عامي',
};
const Set<String> _stateNext = {'من', 'على', 'عليا', 'عليه', 'قوي', 'أوي', 'اوي', 'جدا'};

String _stripWa(String w) =>
    w.length > 3 && (w[0] == 'و' || w[0] == 'ف') ? w.substring(1) : w;

/// A bare (subjunctive) imperfect: أسافر, يجي, تتجوز, نكسب.
bool bareImperfect(String w, [Lexicon? lex]) {
  if (_be.contains(w)) return true;
  if (!RegExp(r'^[أاينت][\u0621-\u064A]{2,}$').hasMatch(w) ||
      _elativesNotImpf.contains(w) ||
      (RegExp(r'(?:ة|ا|ية|ين|ات|يا)$').hasMatch(w) && !w.endsWith('وا'))) {
    return false;
  }
  if (notImpf.contains(w)) return false;
  if (lex != null) {
    if (lex.isAmbiguous(w)) {
      final kind = lex.defaultKind(w);
      return kind != null && kind.$1 == 'impf';
    }
    final m = lex.tag(w);
    if ((m & (nounTag | nposs | adjf | adjm | adjp)) != 0) return false;
    if (w[0] == 'ا') {
      return (m & p1s) != 0 && (m & p3ms) == 0;
    }
    if ((m & (p1s | p23 | ppl | p2fs)) != 0 ||
        ((m & p3ms) != 0 && w[0] == 'ي')) {
      return true;
    }
    if (m != 0) return false;
  }
  return 'ينتأ'.contains(w[0]) && w.length >= 3;
}

/// A verb (for the homograph cues).
bool _isVerb(String w, HomographTables tables, [Lexicon? lex]) {
  if (w.isEmpty ||
      tables['prep'].contains(w) ||
      tables['subj_pron'].contains(w)) {
    return false;
  }
  if (tables['refl_prev'].contains(w) || tables['refl_prev'].contains(_stripWa(w))) {
    return true;
  }
  if (verbPerson(w, lex) != null) return true;
  if (lex != null) {
    if (lex.isAmbiguous(w)) {
      final kind = lex.defaultKind(w);
      if (kind != null && (kind.$1 == 'perf' || kind.$1 == 'impf' || kind.$1 == 'imp')) {
        return true;
      }
    }
    final m = lex.tag(w);
    if ((m & (p1s | p3ms | p23 | ppl | p2fs | p3fs)) != 0 &&
        (m & (nounTag | nposs)) == 0) {
      return true;
    }
  }
  if (w.startsWith('ال') || w.startsWith('وال') || notImpf.contains(w) ||
      _elativesNotImpf.contains(w)) {
    return false;
  }
  if ((w.endsWith('يت') && w.length >= 4) ||
      bareImperfect(w, lex) ||
      bareImperfect(_stripWa(w), lex)) {
    return true;
  }
  return RegExp(r'^(?:و|ف)?(?:م|ما)?(?:ب|ه|ح)[يتنأ][\u0621-\u064A]{2,}$').hasMatch(w);
}

String? _sub(String ipa, String old, String new_) {
  final m = RegExp('($old)\$').firstMatch(ipa);
  if (m == null) return null;
  return ipa.substring(0, m.start) + new_;
}

bool _adjectiveAfter(String nxt, HomographTables tables, GenderTables gender,
    [Lexicon? lex]) {
  final nounNextAdjNot = tables['adverbs'].union({'زي', 'مع', 'في', 'من', 'على', 'عن'});
  if (nxt.isEmpty ||
      nounNextAdjNot.contains(nxt) ||
      nxt.startsWith('ال') ||
      nxt.startsWith('ب') ||
      nxt.startsWith('ل')) {
    return false;
  }
  if (gender['masc_adj'].contains(nxt) ||
      gender['_evaluative'].contains(nxt) ||
      _commonAdj.contains(nxt)) {
    return true;
  }
  return lex != null &&
      (lex.tag(nxt) & (adjf | adjm | adjp)) != 0 &&
      !_isVerb(nxt, tables, lex);
}

bool _verbCue(String w0, String prev, String nxt, HomographTables tables,
    GenderTables gender, Lexicon? lex, bool nextCues) {
  if (tables['verb_slot'].contains(prev) ||
      pronPerson(prev, gender.sets) == '3ms' ||
      gender['male_names'].contains(prev)) {
    return true;
  }
  if ((w0 == 'تعب' || w0 == 'زعل') && _stateNext.contains(nxt)) return true;
  return nextCues && tables['verb_next'].contains(nxt);
}

String? _nounVerb(String w, String ipa, String prev, String nxt,
    HomographTables tables, GenderTables gender, [Lexicon? lex]) {
  final w0 = tables.nounVerb.containsKey(_stripWa(w)) ? _stripWa(w) : w;
  final (noun, verb, def, nextCues) = tables.nounVerb[w0]!;
  final adj = _adjectiveAfter(nxt, tables, gender, lex) ||
      nxt == 'ده' || nxt == 'دي' || nxt == 'دا';
  bool nCue, vCue;
  if (tables['noun_slot'].contains(prev)) {
    nCue = true;
    vCue = false;
  } else if (def != 'v' && adj) {
    nCue = true;
    vCue = false;
  } else {
    vCue = _verbCue(w0, prev, nxt, tables, gender, lex, nextCues);
    nCue = !vCue && adj;
  }
  if (w0 == 'حب' &&
      !nCue &&
      bareImperfect(nxt, lex) &&
      !nxt.startsWith('أ')) {
    vCue = true;
  }
  String? want;
  if (nCue) {
    want = 'n';
  } else if (vCue) {
    want = 'v';
  } else if (def == 'N') {
    want = 'n';
  }
  if (want == null) return null;
  if (want == 'n') return _sub(ipa, verb, noun);
  return _sub(ipa, noun, verb);
}

String? _sense(int i, List<(String, String, String?, int)> seq,
    List<String> words, HomographTables tables, GenderTables gender,
    [Lexicon? lex]) {
  final (w, raw, ipa, c) = seq[i];
  if (ipa == null) return null;
  if (_haraka.hasMatch(raw)) return null;
  final n = seq.length;
  final prev = i > 0 && seq[i - 1].$4 == c ? words[i - 1] : '';
  final nxt = i + 1 < n && seq[i + 1].$4 == c ? words[i + 1] : '';
  final nxt2 = i + 2 < n && seq[i + 2].$4 == c ? words[i + 2] : '';
  final prevNum = i > 0 && seq[i - 1].$4 == c && seq[i - 1].$3 == null;
  final nxtNum = i + 1 < n && seq[i + 1].$4 == c && seq[i + 1].$3 == null;
  final w0 = _stripWa(w);

  final m = _nafs.firstMatch(w);
  if (m != null) {
    if (tables['prep'].contains(prev) ||
        (_isVerb(prev, tables, lex) && !tables['desire_prev'].contains(prev)) ||
        (RegExp(r'^(?:و|ف)?ال').hasMatch(prev) &&
            prev != 'اللي' && prev != 'الي' && prev != 'اللى' && prev != 'واللي')) {
      return null;
    }
    final desire = bareImperfect(nxt, lex) ||
        (_fih.contains(nxt) && !nxt2.startsWith('ال')) ||
        (nxt == 'في' &&
            (prev.isEmpty || tables['desire_prev'].contains(prev)) &&
            (nxt2 == 'إيه' || nxt2 == 'ايه' || nxt2 == 'حاجة' || nxt2 == 'حاجه' || nxt2.isEmpty)) ||
        (nxt == 'في' &&
            (prev == 'كان' || prev == 'كانت' || prev == 'كنت' || prev == 'رب'));
    if (desire && RegExp(r'nafs[a-zɑː]*$').hasMatch(ipa)) {
      return ipa.replaceAllMapped(
          RegExp(r'nafs([a-zɑː]*)$'), (mm) => 'nifs${mm[1]}');
    }
    return null;
  }
  if (w0 == 'نفس' &&
      _take.contains(prev) &&
      !nxt.startsWith('ال') &&
      !nxtNum) {
    return _sub(ipa, 'nafs', 'nafas');
  }
  if (w0 == 'عمر') {
    if (_omrNext.contains(nxt) || _omrPrev.contains(prev) || nxtNum) {
      return null;
    }
    return _sub(ipa, 'ʕomr', 'ʕomar');
  }
  if (w0 == 'فرق' ||
      w0 == 'الفرق' ||
      w0 == 'للفرق' ||
      w0 == 'بالفرق' ||
      w0 == 'فالفرق') {
    final definite = w0 != 'فرق';
    if (_teamsNextNot.contains(nxt) || nxt2 == 'بين' || nxt2 == 'بينهم') {
      return null;
    }
    final fem = RegExp(r'^[ء-ي]{2,}(?:ة|ه|ية|يه)$').hasMatch(nxt) &&
        nxt != 'فيه' &&
        nxt != 'عليه' &&
        nxt != 'منه' &&
        nxt != 'ليه' &&
        nxt != 'إنه' &&
        nxt != 'انه';
    bool teams;
    if (definite) {
      teams = (nxt.startsWith('ال') && fem && !_diffFemHeads.contains(nxt)) ||
          nxt == 'دي' ||
          nxt == 'دول' ||
          nxt == 'كلها' ||
          nxt == 'نفسها' ||
          nxt == 'بتاعتنا' ||
          RegExp(r'^(?:بت|هت|مابت)[ء-ي]{2,}$').hasMatch(nxt) ||
          (nxt == 'اللي' &&
              RegExp(r'^(?:بت|هت|ت)[ء-ي]{2,}$').hasMatch(nxt2)) ||
          _elative.contains(prev) ||
          prev == 'كل' ||
          prev == 'وكل' ||
          prev == 'باقي' ||
          prev == 'بقية';
    } else {
      teams = (fem &&
              !nxt.startsWith('ال') &&
              nxt != 'حاجة' &&
              nxt != 'حاجه' &&
              nxt != 'مرة') ||
          _number.contains(prev) ||
          prevNum ||
          _elative.contains(prev) ||
          prev == 'ضد' ||
          prev == 'قدام';
    }
    if (teams) return _sub(ipa, 'farʔ', 'firaʔ');
    return null;
  }
  if (w0 == 'دقيقة' ||
      w0 == 'دقيقه' ||
      w0 == 'الدقيقة' ||
      w0 == 'الدقيقه' ||
      w0 == 'بالدقيقة') {
    final precise = _preciseNext.contains(nxt) ||
        (_precisePrev.contains(prev) && prev != 'دقيقة') ||
        (!w0.startsWith('ال') &&
            !w0.startsWith('بال') &&
            RegExp(r'(?:ات|ة)$').hasMatch(prev) &&
            !_minutePrev.contains(prev) &&
            !prevNum &&
            !prev.startsWith('ال')) ||
        (w0.startsWith('ال') &&
            RegExp(r'^ال[ء-ي]+(?:ات|ة)$').hasMatch(prev));
    if (precise) return null;
    return _sub(ipa, 'daʔiːʔa', 'diʔiːʔa');
  }
  if (w0 == 'دقيق' || w0 == 'الدقيق') {
    if (_flourNot.contains(prev) ||
        _preciseNext.contains(nxt) ||
        (w0 == 'دقيق' && prev.startsWith('ال'))) {
      return null;
    }
    return _sub(ipa, 'daʔiːʔ', 'diʔiːʔ');
  }
  if (w == 'جد' && (nxt.isEmpty || _seriousNext.contains(nxt)) && prev != 'يا') {
    return _sub(ipa, 'ɡidd', 'ɡadd');
  }
  if (w0 == 'حس' &&
      prev != 'عنده' &&
      prev != 'عندي' &&
      prev != 'عندها' &&
      prev != 'عندك' &&
      prev != 'عندهم' &&
      prev != 'ال' &&
      prev != 'بنفس' &&
      prev != 'نفس' &&
      prev != 'صوت') {
    if ((RegExp(r'^(?:إن|ان|أن|كإن|كأن|كان)').hasMatch(nxt) &&
            nxt != 'انت' &&
            nxt != 'إنت' &&
            nxt != 'انتي' &&
            nxt != 'إنتي') ||
        (RegExp(r'^ب(?:ال|[ء-ي]{3,})').hasMatch(nxt) &&
            !_isVerb(nxt, tables, lex)) ||
        (tables['verb_slot'].contains(prev) && !nxt.startsWith('ال'))) {
      return _sub(ipa, 'ħess', 'ħass');
    }
    return null;
  }
  if (w0 == 'قدر' && nxt == 'الله') {
    return _sub(ipa, 'ʔidir', 'ʔaddar');
  }
  if (w0 == 'علم' &&
      (_flagNext.contains(nxt) || _flagPrev.contains(prev))) {
    return _sub(ipa, 'ʕelm', 'ʕalam');
  }
  if (w0 == 'عيش' && _life.contains(nxt)) {
    return _sub(ipa, 'ʕeːʃ', 'ʕiːʃ');
  }
  if (w0 == 'مقدم' && (nxt.startsWith('ال') || _presenterNext.contains(nxt))) {
    return _sub(ipa, 'muʔaddam', 'muʔaddim');
  }
  if (w0 == 'منظم' && nxt.startsWith('ال')) {
    return _sub(ipa, 'munɑzzɑm', 'munɑzzim');
  }
  if (w0 == 'حسن' && _husnNext.contains(nxt)) {
    return _sub(ipa, 'ħasan', 'ħosn');
  }
  if (w0 == 'الحكم' &&
      (nxt == 'على' ||
          nxt == 'علي' ||
          nxt == 'عليه' ||
          nxt == 'عليها' ||
          nxt == 'عليهم' ||
          nxt == 'بالإعدام' ||
          nxt == 'بالاعدام' ||
          nxt == 'بالسجن' ||
          prev == 'نظام' ||
          prev == 'صدر')) {
    return _sub(ipa, 'ħakam', 'ħokm');
  }
  if (w0 == 'حكم' && _refereeNext.contains(nxt)) {
    return _sub(ipa, 'ħokm', 'ħakam');
  }
  if ((w0 == 'شعر' || w0 == 'الشعر') &&
      (_poetryPrev.contains(prev) || _poetryNext.contains(nxt))) {
    return _sub(ipa, 'ʃaʕr', 'ʃeʕr');
  }
  if (w0 == 'صحي' &&
      ((_wokePrev.contains(prev) &&
              !_preciseNext.contains(nxt) &&
              !_adjectiveAfter(nxt, tables, gender, lex)) ||
          (nxt == 'من' && nxt2 == 'النوم'))) {
    return _sub(ipa, 'seħħi', 'seħi');
  }
  if (w0 == 'سبت' && (_satPrev.contains(prev) || _satNext.contains(nxt))) {
    return _sub(ipa, 'sibt', 'sabt');
  }
  if (w == 'مني' && prev == 'يا') {
    return _sub(ipa, 'minni', 'muna');
  }
  if (w0 == 'بص' &&
      ((tables['verb_slot'].contains(prev) && prev != 'ما') ||
          prev == 'وبعدين' ||
          prev == 'فـ')) {
    return _sub(ipa, 'boss', 'bɑss');
  }
  if (w0 == 'قلب' && _pronAla.contains(nxt)) {
    return _sub(ipa, 'ʔalb', 'ʔalab');
  }
  if (tables.nounVerb.containsKey(w0) || tables.nounVerb.containsKey(w)) {
    return _nounVerb(w, ipa, prev, nxt, tables, gender, lex);
  }
  return null;
}

/// {index: ipa} for the homographs of one sentence.
Map<int, String> senses(List<(String, String, String?, int)> seq,
    HomographTables tables, GenderTables gender, [Lexicon? lex]) {
  final words = [for (final x in seq) x.$1];
  final out = <int, String>{};
  for (var i = 0; i < seq.length; i++) {
    final ipa = seq[i].$3;
    if (ipa == null) continue;
    final newIpa = _sense(i, seq, words, tables, gender, lex);
    if (newIpa != null && newIpa != ipa) out[i] = newIpa;
  }
  return out;
}

