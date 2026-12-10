"""Pool-routing fix (Stage F, 2026-12-09) — cross-pool attribution,
passage-context topic gate, and structural-numbering rejection.

Stage E left ONE acceptance gap: the genuine Hanbali 14 sat in the
evidence (المسبوك p.36) while the Hanbali facet read "partial",
and the Hanafi facet read "partial" although the genuine Hanafi 8
sat at L1 (p.7440). Two defects, both in how a passage's lists
are read:

* a passage can carry lists for SEVERAL facets, but the assembly
  kept only the single best enum per passage — the Hanbali 14
  (second enum in p.36) and the Hanafi 8 (second enum in p.7440)
  were never surfaced;
* the strict topic gate dropped a sequential school list whose
  head does not re-name the topic (the p.36 Maliki 14 — "وعند
  المالكية: الفرائض: أربعة عشر فرضًا:" — the topic "أركان
  الصلاة" is named once, by the passage's Shafi'i list).

Plus the new Stage E false positive: الموسوعة الكويتية p.49,
paragraph numbers ٤٧–٤٩ read as a complete list.

Fixtures: P36_REAL is the real المسبوك p.36 passage from the
Stage E live run (General, L14), truncated after "١٤ - التسليم.";
P49_REAL is the real الموسوعة الكويتية p.49 passage (Stage E
live run, Hajj, L3). Mocked, no network.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.libraries.facets import (
    _enum_info, _facet_variants_for, assemble_facet_evidence,
    facet_list_status, facets_needing_lists,
)
from problem1_rag.libraries.lists import detect_enumerations
from problem1_rag.libraries.ranking import RankedResult, rank_candidates
from tests.problem1_rag.test_libraries_compare import _zero_embed
from tests.problem1_rag.test_libraries_fix_stage_a import _result

TOPIC = "اركان الصلاه حسب كل مذهب"
HAJJ_TOPIC = "اركان الحج عند المذاهب الاربعه"
FACETS = ["الشافعية", "الأحناف", "المالكية", "الحنابلة"]

P36_REAL = 'وأركانها ستة: منحة السلوك وفائدة الخلاف: تظهر في جواز بناء النفل على تحريمة الفرض. فعندنا: يجوز، وعنده: لا يجوز. وفيما إذا كبَّر مقارنًا لزوال الشمس. فعندنا: يجوز، وعنده: لا يجوز (^١). [أركان الصلاة] قوله: وأركانها. أي: أركان الصلاة ستة أشياء أيضًا (^٢) _________ (^١) تحفة الفقهاء ١/ ٩٦، الهداية ١/ ٤٩، الاختيار ١/ ٤٥، تبيين الحقائق ١/ ١٠٣، العناية ١/ ٢٧٤، شرح شرح فتح القدير ١/ ٢٧٤. (^٢) وهي على سبيل الإجمال ما يلي: ١ - القيام. ٢ - القراءة. ٣ - الركوع. ٤ - السجود. ٥ - الانتقال من ركن إلى ركن. ٦ - القعدة الأخيرة. وعند المالكية: الفرائض: أربعة عشر فرضًا: ١ - النية للصلاة المخصوصة. ٢ - تكبيرة الإحرام. ٣ - القيام في الفرائض. ٤ - الفاتحة. ٥ - القيام للفاتحة في الفرض. ٦ - الركوع من قيام. ٧ - الرفع منه. ٨ - السجود على الجبهة. ٩ - الجلوس بين السجدتين. ١٠ - السلام. ١١ - الجلوس للسلام. ١٢ - الطمأنينة. ١٣ - الاعتدال بعد الركوع والسجود وحال السلام وتكبيرة الإحرام. ١٤ - الترتيب. ويزيد بعضهم نية اقتداء المأموم بإمامه. وعند الشافعية: أركان الصلاة: ثمانية عشر ركنًا: ١ - النية. ٢ - تكبيرة الإحرام. ٣ - القيام. ٤ - قراءة الفاتحة. ٥ - الركوع. ٦ - الطمأنينة فيه. ٧ - الاعتدال. ٨ - الطمأنينة فيه. ٩ - السجود. ١٠ - الطمأنينة فيه. ١١ - الجلوس بين السجدتين. ١٢ - الطمأنينة فيه. ١٣ - الجلوس في آخر الصلاة. ١٤ - التشهد فيه. ١٥ - الصلاة على النبي -ﷺ-. ١٦ - التسليمة الأولى. ١٧ - نية الخروج. ١٨ - الترتيب بين أركان الصلاة. وعند الحنابلة: أركانها: أربعة عشر ركنًا: ١ - القيام. ٢ - التحريمة. ٣ - الفاتحة. ٤ - الركوع. ٥ - الاعتدال منه. ٦ - السجود =\nالقيام، والقراءة، والركوع، والسجود، والانتقال من ركن إلى ركن، منحة السلوك الأول: القيام (^١)؛ لقوله تعالى: ﴿وَقُومُوا لِلَّهِ قَانِتِينَ﴾ [البقرة: ٢٣٨]. والثاني: القراءة (^٢)؛ لقوله تعالى: ﴿فَاقْرَءُوا مَا تَيَسَّرَ مِنَ الْقُرْآنِ﴾ [المزمل: ٢٠]. والثالث: الركوع (^٣)؛ لقوله تعالى: ﴿وَارْكَعُوا﴾ [البقرة: ٤٣]. والرابع: السجود (^٤)؛ لقوله تعالى: ﴿وَاسْجُدُوا﴾ [الحج: ٧٧]. والخامس: الانتقال من ركن إلى ركن، وذلك مثل أن ينتقل من القيام إلى الركوع، ومن الركوع إلى السجود، ومن السجود إلى القعدة. والصلاة لا توجد إلا بذلك فكان فرضًا (^٥). _________ = على الأعضاء السبعة. ٧ - الاعتدال منه. ٨ - الجلوس بين السجدتين. ٩ - الطمأنينة. ١٠ - التشهد الأخير. ١١ - جلسته. ١٢ - الصلاة على النبي -ﷺ- فيه. ١٣ - الترتيب. ١٤ - التسليم.'

P49_REAL = 'أَرْكَانُ الْحَجِّ:\n٤٧ - أَرْكَانُ الْحَجِّ فِيمَا اتَّجَهَ إِلَيْهِ جُمْهُورُ الْفُقَهَاءِ أَرْبَعَةٌ:\nالإِْحْرَامُ. وَالْوُقُوفُ بِعَرَفَةَ. وَالطَّوَافُ وَهُوَ طَوَافُ الزِّيَارَةِ. وَالسَّعْيُ. وَأَرْكَانُ الْحَجِّ عِنْدَ الْحَنَفِيَّةِ رُكْنَانِ: الْوُقُوفُ بِعَرَفَةَ، وَطَوَافُ الزِّيَارَةِ.\nوَعِنْدَ الشَّافِعِيَّةِ سِتٌّ: الأَْرْبَعُ الْمَذْكُورَةُ عِنْدَ الْجُمْهُورِ وَالْحَلْقُ أَوِ التَّقْصِيرُ، وَالتَّرْتِيبُ بَيْنَ مُعْظَمِ الأَْرْكَانِ.\n\nالرُّكْنُ الأَْوَّل: الإِْحْرَامُ:\n٤٨ - الإِْحْرَامُ فِي اللُّغَةِ: الدُّخُول فِي الْحُرْمَةِ.\nوَفِي الاِصْطِلاَحِ: الإِْحْرَامُ بِالْحَجِّ: نِيَّةُ الْحَجِّ عِنْدَ الْجُمْهُورِ. وَالنِّيَّةُ مَعَ التَّلْبِيَةِ وَهِيَ قَوْل: لَبَّيْكَ اللَّهُمَّ - عِنْدَ الْحَنَفِيَّةِ.\nوَالإِْحْرَامُ رُكْنٌ مِنْ أَرْكَانِ الْحَجِّ عِنْدَ الْجُمْهُورِ، وَشَرْطٌ مِنْ شُرُوطِ صِحَّتِهِ عِنْدَ الْحَنَفِيَّةِ. وَهُوَ عِنْدَهُمْ شَرْطٌ مِنْ وَجْهٍ رُكْنٌ مِنْ وَجْهٍ.\nوَتَفْصِيل ذَلِكَ فِي مُصْطَلَحِ: (إِحْرَامٌ) .\n\nالرُّكْنُ الثَّانِي: الْوُقُوفُ بِعَرَفَةَ:\n٤٩ - الْمُرَادُ مِنْ الْوُقُوفِ بِعَرَفَةَ: وُجُودُ الْحَاجِّ فِي أَرْضِ (عَرَفَةَ (١)) ، بِالشُّرُوطِ وَالأَْحْكَامِ الْمُقَرَّرَةِ.'

# Compact reconstruction of the p.7440 shape: one passage, two
# numbered lists — Shafi'i first, Hanafi second.
P7440_SHAPE = (
    "فأركان الصلاة عند الشافعية هي كالتالي:\n\n"
    "١- النية.\n\n٢- القيام.\n\n٣- تكبيرة الإحرام.\n\n٤- قراءة الفاتحة.\n\n"
    "وعند الأحناف أركان الصلاة كالتالي:\n\n"
    "١- القيام.\n\n٢- الركوع.\n\n٣- السجود.")


def _info_for(text, facet, topic=TOPIC, retrieved_by="الشافعية"):
    """_enum_info for one facet on a synthetic ranked item.
    `retrieved_by` mirrors the real provenance: p.36 / p.7440
    sit in the Shafi'i pool (and the base pool), so a facet
    that did not retrieve them can only claim them through an
    explicit in-head attribution (A1/A2), never through A3."""
    item = RankedResult(result=SimpleNamespace(text=text),
                        fusion_score=0.9, provider_rank=1)
    return _enum_info(item, topic, facet=facet,
                      retrieved_by_facet=retrieved_by,
                      facet_variants=_facet_variants_for(FACETS),
                      cache={})


def _ranked(texts, topic=TOPIC):
    return rank_candidates(
        [_result("shamela", f"b{i}", t) for i, t in enumerate(texts)],
        topic, embed_fn=_zero_embed)


# -- p.36: four school lists in one passage ------------------------------

def test_p36_all_three_school_lists_detected():
    enums = detect_enumerations(P36_REAL, topic=TOPIC)
    shapes = [(e.markers, e.declared_count, len(e.items))
              for e in enums]
    # Maliki 14, Shafi'i 18, Hanbali 14 — all complete.
    assert ("L2", 14, 14) in shapes
    assert ("L2", 18, 18) in shapes
    assert shapes.count(("L2", 14, 14)) == 2
    assert all(e.completeness == "complete"
               for e in enums if e.markers == "L2")
    # The commentary ordinal run ("منحة السلوك الأول: القيام
    # ...") is NOT an enumeration: it names neither a count
    # nor a school, and must not displace the Hanbali 14 in
    # the collapse.
    assert all(e.markers != "L1" for e in enums)
    assert not any("(^1" in item for e in enums for item in e.items)


def test_p36_each_facet_gets_its_own_list():
    info = _info_for(P36_REAL, "الشافعية")
    assert info.enum is not None
    assert len(info.enum.items) == 18
    assert info.facet == "الشافعية"
    assert info.attribution == "confirmed"
    info = _info_for(P36_REAL, "المالكية")
    assert info.enum is not None
    assert len(info.enum.items) == 14
    assert info.facet == "المالكية"
    assert info.attribution == "confirmed"
    info = _info_for(P36_REAL, "الحنابلة")
    assert info.enum is not None
    assert len(info.enum.items) == 14
    assert info.facet == "الحنابلة"
    assert info.attribution == "confirmed"
    # Hanafi has no list in this passage (its 6 is a footnote
    # headed citation list, and the mangled L3 attributes to
    # the retrieving facet, not to Hanafi) — its list lives in
    # p.7440.
    assert _info_for(P36_REAL, "الأحناف").enum is None


def test_p7440_shape_both_lists_claimable():
    info = _info_for(P7440_SHAPE, "الشافعية")
    assert info.enum is not None
    assert len(info.enum.items) == 4
    assert info.facet == "الشافعية"
    assert info.attribution == "confirmed"
    info = _info_for(P7440_SHAPE, "الأحناف")
    assert info.enum is not None
    assert len(info.enum.items) == 3
    assert info.facet == "الأحناف"
    assert info.attribution == "confirmed"
    assert _info_for(P7440_SHAPE, "المالكية").enum is None
    assert _info_for(P7440_SHAPE, "الحنابلة").enum is None


def test_assembly_routes_shared_passages_to_their_facets():
    # Stage E pool shape: both shared passages sit in the base
    # pool and the Shafi'i pool ONLY — Maliki / Hanafi /
    # Hanbali never saw them in their own pools.
    p7440 = _ranked([P7440_SHAPE])
    p36 = _ranked([P36_REAL])
    pools = {
        None: p7440 + p36,
        "الشافعية": p7440 + p36,
        "الأحناف": [],
        "المالكية": [],
        "الحنابلة": [],
    }
    evidence, by_facet = assemble_facet_evidence(
        pools, topic=TOPIC, max_evidence=15)
    assert len(evidence) == 2
    assert facets_needing_lists(
        by_facet, facets=FACETS, topic=TOPIC) == []
    status = facet_list_status(
        by_facet["الشافعية"], facet="الشافعية", topic=TOPIC)
    assert status.list_status == "complete"
    assert status.attribution == "confirmed"
    assert status.item_count in (4, 18)
    status = facet_list_status(
        by_facet["الأحناف"], facet="الأحناف", topic=TOPIC)
    assert status.list_status == "complete"
    assert status.attribution == "confirmed"
    assert status.item_count == 3
    status = facet_list_status(
        by_facet["المالكية"], facet="المالكية", topic=TOPIC)
    assert status.list_status == "complete"
    assert status.attribution == "confirmed"
    assert status.item_count == 14
    status = facet_list_status(
        by_facet["الحنابلة"], facet="الحنابلة", topic=TOPIC)
    assert status.list_status == "complete"
    assert status.attribution == "confirmed"
    assert status.item_count == 14


# -- p.49: paragraph numbers are structural, not a list ------------------

def test_p49_paragraph_numbers_are_not_a_list():
    # Minimal shape: a heading + paragraphs 47-49. The
    # numbered run is structural numbering, never an L2 list.
    text = ("أركان الحج:\n"
            "٤٧ - أول الفقرة. ٤٨ - ثاني الفقرة. ٤٩ - ثالث الفقرة.")
    enums = detect_enumerations(text, topic=HAJJ_TOPIC)
    assert all(e.markers != "L2" for e in enums)
    assert all(e.completeness != "complete" for e in enums)


def test_p49_real_passage_yields_genuine_jumhur_four():
    # The real passage: the ٤٧–٤٩ run is gone, and the genuine
    # jumhur 4 (period-separated, declared "أربعة") is
    # recovered as a complete L3 instead.
    # Phase 7: a SECOND genuine list is now recovered too —
    # the Hanafi 2 ("وعند الحنفية ركنان: الوقوف بعرفة،
    # وطواف الزيارة"), certified by the dual declaration
    # ("ركنان" = 2). The old detector could not see it: the
    # ≥3 floor forbade 2-item lists AND no declaration
    # pattern matched the dual. Both lists are genuine, so
    # the passage yields 2 enums, not 1.
    enums = detect_enumerations(P49_REAL, topic=HAJJ_TOPIC)
    assert len(enums) == 2
    enum = enums[0]
    assert enum.markers == "L3"
    assert enum.declared_count == 4
    assert enum.completeness == "complete"
    assert enum.items == ["الاحرام", "الوقوف بعرفه",
                          "الطواف وهو طواف الزياره", "السعي"]
    hanafi = enums[1]
    assert hanafi.markers == "L3"
    assert hanafi.declared_count == 2
    assert hanafi.completeness == "complete"
    assert hanafi.items == ["الوقوف بعرفه", "طواف الزياره"]
    paragraph_items = [
        "اركان الحج فيما اتجه اليه جمهور الفقهاء اربعه: الاحرام",
        "الاحرام في اللغه: الدخول في الحرمه",
        "المراد من الوقوف بعرفه: وجود الحاج في ارض (عرفه (1",
    ]
    assert not any(item in paragraph_items
                   for e in enums for item in e.items)


def test_numbered_continuation_above_one_still_detected():
    # The ≤20 bound kills structural numbering, not genuine
    # continuations: a list resuming at ٧ is still a list.
    text = ("أركان الصلاة: ٧ - السجود. ٨ - الرفع منه. "
            "٩ - الجلوس بين السجدتين.")
    enums = detect_enumerations(text, topic=TOPIC)
    assert len(enums) == 1
    assert enums[0].markers == "L2"
    assert enums[0].completeness == "complete"
    assert len(enums[0].items) == 3


def test_wudu_list_in_prayer_passage_stays_rejected_with_context():
    # The relaxed gate must not resurrect a list governing a
    # different subject as a COMPLETE list: the passage holds
    # a genuine prayer list (the context), but the وضوء list's
    # head governs الوضوء. (Its head window reaches back into
    # the prayer list, so the bare colon shape still detects
    # as a partial L4 — partial can never cover a facet; what
    # must never happen is a complete وضوء list certifying
    # for the prayer topic.)
    text = ("أركان الصلاة عند الشافعية: الأول: النية، والثاني: "
            "القيام، والثالث: الركوع. فرائض الوضوء: غسل الوجه، "
            "واليدين، والرجلين، ومسح الرأس.")
    enums = detect_enumerations(text, topic=TOPIC)
    complete = [e for e in enums if e.completeness == "complete"]
    assert len(complete) == 1
    assert "النيه" in complete[0].items[0]
    assert not any("الوجه" in item or "الرجلين" in item
                   for e in complete for item in e.items)


# -- citation preference: confirmed beats provisional -------------

from tests.problem1_rag.test_libraries_lists_facets import (
    P246, ZUHAYLI_813, _ranked_lists,
)


def _ordered(items, first_text, second_text):
    """The ranked items in a chosen order, by contained text."""
    by_text = {it.result.text: it for it in items}
    return [by_text[first_text], by_text[second_text]]


def test_confirmed_school_list_beats_provisional_general():
    # The Research Maliki case, live 2026-12-09: the general
    # 9-run (p.246, provisional to whichever facet evaluates
    # it) ranked ABOVE the genuine Maliki 14 (p.813,
    # confirmed), so the facet cited the general enumeration
    # although the school-specific list was in evidence. A
    # confirmed complete names its school in its own head; a
    # provisional one is attributed by context only — the
    # citation must be the confirmed list.
    items = _ranked_lists([P246, ZUHAYLI_813], topic=TOPIC)
    ordered = _ordered(items, P246, ZUHAYLI_813)
    status = facet_list_status(
        ordered, facet="المالكية", topic=TOPIC)
    assert status.list_status == "complete"
    assert status.attribution == "confirmed"
    assert status.item_count == 14
    assert status.evidence_id == ordered[1].evidence_id


def test_provisional_alone_still_covers():
    # The Compare case: no confirmed school list in evidence,
    # only the general run — it still covers, provisionally.
    # The preference must not demote a provisional complete
    # to partial/absent.
    items = _ranked_lists([P246], topic=TOPIC)
    status = facet_list_status(
        items, facet="الحنابلة", topic=TOPIC)
    assert status.list_status == "complete"
    assert status.attribution == "provisional"
    assert status.item_count == 6
