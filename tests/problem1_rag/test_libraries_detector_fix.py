"""Enumeration-detector strictness fix (Stage E, 2026-12-09).

One test per strict rule, plus the three stage-3 false positives
as regression cases and unlisted variants. Mocked, no network —
except that three fixtures ARE real live passages, fetched
2026-12-09 and embedded verbatim:

* ``P366_REAL`` — الزحيلي، الفقه الإسلامي وأدلته، p.366: the
  وضوء list the old detector certified as a complete Maliki
  prayer list (its 10-item L3 overshoots the declared 4, and
  the old gate passed on the generic noun "أركان" in a trailing
  fragment).
* ``P246_REAL`` / ``P247_REAL`` — موسوعة أحكام الصلوات الخمس
  pp.246–247: the 16-item general enumeration whose p.246 cut
  the old ``ends_mid_list`` missed (116 chars of footnote tail).

The other two stage-3 false positives (الزحيلي p.206 hadith
narration, tayammum fatwa p.11303) could not be re-fetched by
their distinctive phrases in the probe pass, so they are
faithful reconstructions of the described shapes — each one
verified to reproduce the old detector's false certification
(complete + confirmed) on the pre-fix code before the fix
landed.
"""
import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.libraries.facets import (
    _MADHHAB_NORM_VARIANTS, assemble_facet_evidence, detect_grouping,
    facets_needing_lists, fetch_continuations,
)
from problem1_rag.libraries.lists import (
    _topic_chain, attribute_enumeration, detect_enumerations,
    ends_mid_list, list_score,
)
from problem1_rag.libraries.providers import ProviderSearchResult
from problem1_rag.libraries.rag import answer_from_libraries
from problem1_rag.libraries.research import (
    compare_from_libraries, research_from_libraries,
)
from tests.problem1_rag.test_libraries_compare import (
    _chat_disagreement, _run, _zero_embed,
)
from tests.problem1_rag.test_libraries_fix_stage_a import (
    _research_chat, _result,
)
from tests.problem1_rag.test_libraries_quality_fix import (
    QueryFakeProvider,
)
from tests.problem1_rag.test_libraries_service import (
    FakeProvider, _service, _settings,
)

TOPIC = "اركان الصلاه"
FACETS = ["الشافعية", "الأحناف", "المالكية", "الحنابلة"]


def _attributed(text, topic=TOPIC, facets=None, retrieved_by=None):
    """(enum, ) for the first detected enum, attributed."""
    enums = detect_enumerations(text, topic=topic)
    assert enums, text
    enum = enums[0]
    attribute_enumeration(
        enum, facet_names=facets or FACETS,
        facet_variants=_MADHHAB_NORM_VARIANTS, passage_text=text,
        retrieved_by_facet=retrieved_by)
    return enum


def _needing(text, facet, topic=TOPIC):
    """Facets still needing lists when `text` is the facet's
    only evidence (ranked, as the assembly sees it)."""
    from problem1_rag.libraries.ranking import rank_candidates
    ranked = rank_candidates(
        [_result("shamela", "x", text)], topic, embed_fn=_zero_embed)
    return facets_needing_lists({facet: ranked}, facets=[facet],
                                topic=topic)


# -- stage-3 false positives ---------------------------------------------

# Reconstruction of الزحيلي p.206: a hadith narration chopped at
# every comma, with "عند المالكية والحنابلة" in the head — the
# old detector certified it complete + confirmed for BOTH
# schools.
P206 = (
    "وأما صلاة الليل عند المالكية والحنابلة ففيها حديث ابن عباس: "
    "بت عند خالتي ميمونة، فقام رسول الله، فتوضأ وضوءا خفيفا، "
    "ثم قام يصلي، فقمت عن يساره، فأخذ بأذني، فأدارني عن يمينه، "
    "فصلى ركعتين، ثم ركعتين، ثم أوتر، ثم اضطجع حتى أذن المؤذن")

# Reconstruction of the tayammum fatwa p.11303: a fatwa whose
# question names the prayer pillars for the Hanbalis, then a
# colon introduces a hadith narration split on commas — the
# old detector certified it a complete Hanbali prayer list.
P11303 = (
    "السؤال: هل تصح صلاة من تيمم؟ وما أركان الصلاة عند الحنابلة؟ "
    "الجواب: أما التيمم فجائز عند الحنابلة، وقد روي في حديث عمار: "
    "تيمم رسول الله، فضرب بكفيه الأرض، ثم مسح وجهه، ثم مسح كفيه، "
    "ثم صلى ركعتين، ثم قال: إنما كان يكفيك هكذا")

P366_REAL = 'المطلب الثاني - فرائض الوضوء:\nنص القرآن الكريم على أركان أو فرائض أربعة للوضوء: وهي غسل الوجه، واليدين، والرجلين، ومسح الرأس، في قوله تعالى: ﴿يا آيها الذين آمنوا إذا قمتم إلى الصلاة فاغسلوا وجوهكم، وأيديكم إلى المرافق، وامسحوا برؤوسكم، وأرجلَكم إلى الكعبين﴾ [المائدة:٦/ ٥].\nوأضاف جمهور الفقهاء غير الحنفية بأدلة من السنة فرائض أخرى، اتفقوا فيها على النية، وأوجب المالكية والحنابلة الموالاة، كما أوجب الشافعية والحنابلة الترتيب، وأوجب المالكية أيضاً الدلك.\nفتكون أركان الوضوء أربعة عند الحنفية هي المنصوص عليها، وسبعة عند المالكية بإضافة النية والدلك والموالاة، وستة عند الشافعية بإضافة النية والترتيب.\nوسبعة عند الحنابلة والشيعة الإمامية بإضافة النية والترتيب والموالاة.\n\nوبه يتبين أن أركان أو الفرائض نوعان: متفق عليها، ومختلف فيها.\nالنَّوعُ الأوَّل - فرائِضُ الوضوء المتَّفق عليها: هي أربعة منصوص عليها في القرآن العظيم وهي:\nأولاً - غسل الوجه: لقوله تعالى: ﴿فاغسلوا وجوهكم﴾ [المائدة:٦/ ٥]، أي غسل ظاهر وجميع الوجه مرة (١)، وللإجماع (٢).'

P246_REAL = 'كذلك النية مع رفع السجود ترتيب تأديتها بلا جحود والناظم مالكي لم يراع ترتيب الأركان بسبب ضرورة النظم، وقد رتبتها بحسب ترتيبها من الصلاة. وقد ذكر النية من الفروض المتفق عليها، وفيها خلاف أهي معدودة من الأركان أم من الشروط. وفات الناظم ذكر قراءة القرآن وهو من الفروض المتفق عليها، وإنما اختلفوا في تعين الفاتحة، وما عداها من الأركان فمختلف فيها على ما سبق بيانه في صفة الصلاة، وسأشير إلى الخلاف بإيجاز. إذا علم ذلك نأتي على ذكر أركان الصلاة: الأول: النية ركن عند المالكية، والمشهور عند الشافعية، ورواية عن أحمد. وعند الحنفية والحنابلة، وبعض الشافعية شرط، وهو الراجح. وقيل: النية قبل الصلاة شرط، وفيها ركن، وهو قول في مذهب الحنابلة. الثاني: تكبيرة الإحرام ركن عند الجمهور، وشرط عند الحنفية، وهو وجه للشافعية. قال في بدائع الصنائع: «أما التحريمة فليست بركن عند المحققين من أصحابنا، بل هي شرط» (^١). وقال الزيلعي: إنما ذكرت التحريمة مع الأركان لاتصالها بها (^٢). والفرض عند الجمهور: الله أكبر، وقال الحنفية: كل ذكر على وجه التعظيم. الثالث: القيام في الفرض ركن بالاتفاق، وفي قدره خلاف يراجع في صفة الصلاة. الرابع: قراءة القرآن في الصلاة فرض بالاتفاق، والجمهور على أن الركن منها قراءة الفاتحة للإمام والمنفرد. وقال الحنفية: لا يتعين الفرض في الفاتحة، وقراءتها واجبة على غير المأموم. الخامس: الركوع ركن بالاتفاق. السادس: الرفع من الركوع ركن، وهو رواية عن أبي حنيفة، والمشهور من مذهب _________ (^١) بدائع الصنائع (١/ ١١٤). (^٢) انظر: تبيين الحقائق (١/ ١٠٣).'

P247_REAL = 'مالك، وقيل: سنة، وهو الأصح في مذهب الحنفية، وقول في مذهب المالكية. وقيل: الرفع من الركوع واجب، وإذا تركه سهوًا جبره بسجود السهو، وهو أحد الأقوال في مذهب الحنفية، ورجحه ابن الهمام وابن نجيم. وأدخله كثير من الشافعية والحنابلة في الاعتدال؛ لاستلزامه له، راجع الكلام عليه في صفة الصلاة لزامًا. السابع: الاعتدال من الركوع فرض، وبه قال أبو يوسف من الحنفية، واختاره أشهب، واللخمي وابن الجلاب وخليل، وابن عبد البر من المالكية، وهو مذهب الشافعية والحنابلة. وقيل: سنة، وهو المشهور من مذهب الحنفية، وأحد القولين في مذهب المالكية، ورجحه ابن القاسم وابن رشد. وقيل: الاعتدال واجب، وعليه المتأخرون من الحنفية، فإن تركه سهوًا صحت صلاته، وجبر بسجود السهو. الثامن: السجود، وهو ركن بالاتفاق. التاسع: الرفع من السجود ركن؛ وهو مذهب الجمهور، ورواية عن أبي حنيفة؛ لأنه لا يتصور أن يقوم بسجدتين دون أن يرفع من الأولى. قال ابن رشد في البيان والتحصيل: «وأما الرفع من السجود فلا اختلاف أنه فرض؛ إذ لا يتم السجود إلا به، وما لا يتم الواجب إلا به فهو واجب» (^١). وقال ابن ناجي: «اعلم أن الرفع من السجود فرض بلا خلاف» (^٢). والفرض منه عند الحنفية قولان: أحدهما: الرفع إلى قرب القعود في الأصح عند أبي حنيفة، وأما إتمامه إلى القعود فسنة (^٣). وقيل: يكفي القدر الذي يتحقق به الفصل بين السجدتين. _________ (^١) البيان والتحصيل (٢/ ٥٥). (^٢) شرح ابن ناجي على الرسالة (١/ ١٤٧). (^٣) نور الإيضاح (ص: ٥١)، مراقي الفلاح (ص: ١٠٠)، حاشية الطحطاوي على مراقي الفلاح (ص: ٢٦٨)، درر الحكام شرح غرر الأحكام (١/ ٧٣).'

# -- rule 1: "complete" only for ordinal / numbered /
# declared-count lists; a bare comma-split is never complete --

def test_bare_colon_list_with_six_items_is_still_partial():
    text = ("شروط البيع: العقل، والبلوغ، والرضا، والتمييز، "
            "والاختيار، وعدم الإكراه.")
    enums = detect_enumerations(text, topic="شروط صحه البيع")
    assert len(enums) == 1
    assert enums[0].markers == "L4"
    assert len(enums[0].items) == 6
    assert enums[0].completeness == "partial"


def test_ordinal_run_is_complete():
    text = ("أركان الصلاة عند الشافعية: أولها النية، وثانيها "
            "تكبيرة الإحرام، وثالثها القيام.")
    enums = detect_enumerations(text, topic=TOPIC)
    assert len(enums) == 1
    assert enums[0].markers == "L1"
    assert enums[0].completeness == "complete"


def test_numbered_run_is_complete():
    text = ("شروط البيع ثلاثة: 1- العقل، 2- البلوغ، 3- الرضا.")
    enums = detect_enumerations(text, topic="شروط صحه البيع")
    assert len(enums) == 1
    assert enums[0].markers == "L2"
    assert enums[0].completeness == "complete"


def test_declared_count_exact_match_is_complete():
    text = ("فرائض الوضوء أربعة: غسل الوجه، واليدين، "
            "والرجلين، ومسح الرأس.")
    enums = detect_enumerations(text, topic="فرائض الوضوء")
    assert len(enums) == 1
    assert enums[0].markers == "L3"
    assert enums[0].declared_count == 4
    assert len(enums[0].items) == 4
    assert enums[0].completeness == "complete"


def test_declared_count_overshoot_is_trimmed_to_declared():
    # Rule 4 + the F6 over-count trim (Stage E live hardening):
    # a split that OVERSHOOTS the source's own number chopped
    # something that is not an item — the وضوء verse shape
    # (10 comma-fragments against a declared 4). The trim
    # keeps the FIRST `declared` fragments, which are the
    # genuine items in every measured case (the verse and the
    # جمهور paragraph fall after them), so the list reads
    # complete with exactly the 4 genuine items — the verse
    # fragments never become items. (This test used to assert
    # partial with >4 items; the trim design replaced that
    # expectation — see the F6 comment in lists.py.)
    text = (
        "نص القرآن الكريم على أركان أو فرائض أربعة للوضوء: وهي "
        "غسل الوجه، واليدين، والرجلين، ومسح الرأس، في قوله "
        "تعالى: يا أيها الذين آمنوا إذا قمتم إلى الصلاة "
        "فاغسلوا وجوهكم، وأيديكم إلى المرافق، وامسحوا برؤوسكم، "
        "وأرجلكم إلى الكعبين.")
    enums = detect_enumerations(text, topic="فرائض الوضوء")
    assert len(enums) == 1
    assert enums[0].declared_count == 4
    assert enums[0].items == [
        "غسل الوجه", "اليدين", "الرجلين", "مسح الراس"]
    assert enums[0].completeness == "complete"


def test_declared_count_undershoot_is_partial():
    text = ("أركان الصلاة عند الحنابلة ثمانية: تكبيرة الإحرام، "
            "وقراءة الفاتحة، والركوع.")
    enums = detect_enumerations(text, topic=TOPIC)
    assert len(enums) == 1
    assert enums[0].declared_count == 8
    assert len(enums[0].items) == 3
    assert enums[0].completeness == "partial"


# -- rule 2: topic gate on the most-specific head token --------

def test_p366_real_wudu_list_rejected_for_prayer_topic():
    # The anchor regression case, real text: the old detector
    # certified this complete (L3, 10 items >= declared 4) and
    # the old gate passed on the generic noun "أركان" in the
    # trailing fragment "فتكون أركان الوضوء أربعة". The strict
    # gate rejects it outright — the head's count-noun run
    # governs الوضوء, not الصلاة — so no enum, no score, and
    # both schools still need lists.
    assert detect_enumerations(P366_REAL, topic=TOPIC) == []
    assert list_score(P366_REAL, topic=TOPIC) == 0.0
    assert _needing(P366_REAL, "المالكية") == ["المالكية"]
    assert _needing(P366_REAL, "الحنابلة") == ["الحنابلة"]


def test_p366_real_wudu_list_passes_gate_for_wudu_topic():
    # The gate is topic-relative, not anti-wudu: for the وضوء
    # topic the same passage IS the genuine وضوء enumeration
    # — the F6 trim + the verse span-strip give exactly the
    # 4 genuine items (the verse fragments never become
    # items), so it reads complete. (This test used to assert
    # partial with >4 items; the trim design replaced that
    # expectation — see the F6 comment in lists.py.)
    enums = detect_enumerations(P366_REAL, topic="فرائض الوضوء")
    assert enums, "the wudu list must still be detected"
    assert enums[0].markers == "L3"
    assert enums[0].declared_count == 4
    assert enums[0].items == [
        "غسل الوجه", "اليدين", "الرجلين", "مسح الراس"]
    assert enums[0].completeness == "complete"
    assert list_score(P366_REAL, topic="فرائض الوضوء") == 1.0


def test_hajj_list_rejected_for_prayer_topic():
    text = ("أركان الحج عند الشافعية: أولها الإحرام، وثانيها "
            "الطواف، وثالثها السعي.")
    assert detect_enumerations(text, topic=TOPIC) == []
    assert list_score(text, topic=TOPIC) == 0.0


def test_synonym_enum_noun_still_passes():
    # "فرائض" is a synonym of the topic's "أركان" — the
    # GOVERNED noun decides, not the enum noun: the Maliki
    # list at الزحيلي p.813 is headed "فرائض الصلاة".
    text = ("قال المالكية: فرائض الصلاة ثلاث: النية، والقيام، "
            "والركوع.")
    enums = detect_enumerations(text, topic=TOPIC)
    assert len(enums) == 1
    assert enums[0].completeness == "complete"
    enum = _attributed(text)
    assert enum.facet == "المالكية"
    assert enum.attribution == "confirmed"


def test_generic_noun_alone_does_not_pass():
    # Sharing only the generic enumeration noun is not
    # topicality: a وضوء head that names "أركان" but governs
    # الوضوء is rejected for the prayer topic.
    text = ("أركان الوضوء أربعة: غسل الوجه، واليدين، والرجلين، "
            "ومسح الرأس.")
    assert detect_enumerations(text, topic=TOPIC) == []
    assert list_score(text, topic=TOPIC) == 0.0


def test_count_matching_wrong_subject_list_rejected():
    # Even a list whose split matches its declared count is
    # rejected when its subject is different: the count rule
    # (rule 4) is not a substitute for the topic gate.
    text = ("فرائض الوضوء أربعة: غسل الوجه، واليدين، "
            "والرجلين، ومسح الرأس.")
    assert detect_enumerations(text, topic=TOPIC) == []
    assert list_score(text, topic=TOPIC) == 0.0


def test_pronoun_head_with_specific_token_in_items_passes():
    # A pronoun-headed list ("أركانها") names no subject in
    # its own head — the old item-token fallback (which let
    # the most-specific token in the ITEMS pass it) was
    # REMOVED by the F7 gate rewrite: the reasons and tawaf
    # lists passed ONLY through their items mentioning
    # prayer. So the bare minimal form is rejected outright,
    # while the same list passes when the subject is named
    # in the preceding sentence — the L3 head carries a
    # 150-char lookback, so "أركان الصلاة ... وأركانها
    # ثلاثة:" passes on the head itself.
    assert detect_enumerations(
        "أركانها ثلاثة: النية، والقيام، والصلاة على النبي.",
        topic=TOPIC) == []
    text = ("أركان الصلاة كثيرة، وأركانها ثلاثة: النية، "
            "والقيام، والصلاة على النبي.")
    enums = detect_enumerations(text, topic=TOPIC)
    assert len(enums) == 1
    assert enums[0].completeness == "complete"


def test_chain_stops_at_facet_names():
    # The Compare topic keeps the facet names after عند — the
    # chain must stop there, so the most-specific token is
    # الصلاة, not الحنابلة.
    assert _topic_chain("اركان الصلاه عند المالكيه والحنابله") == [
        "ارك", "صلا"]
    assert _topic_chain("فرائض الوضوء عند المذاهب الاربعه") == [
        "فرايض", "وضوء"]
    assert _topic_chain("شروط صحه البيع") == [
        "شروط", "صحه", "يع"]
    assert _topic_chain("مذهب الشافعي في اركان الصلاه") == [
        "ارك", "صلا"]


def test_verse_chopped_at_commas_never_complete():
    # Unlisted shape: a Quranic verse chopped at its commas.
    # The gate may pass it (the verse names الصلاة) — but the
    # bare comma-split is partial, never a list of pillars.
    text = ("قال تعالى: يا أيها الذين آمنوا، إذا قمتم إلى "
            "الصلاة، فاغسلوا وجوهكم، وأيديكم إلى المرافق، "
            "وامسحوا برؤوسكم، وأرجلكم إلى الكعبين.")
    enums = detect_enumerations(text, topic=TOPIC)
    assert all(e.completeness != "complete" for e in enums)
    assert _needing(text, "المالكية") == ["المالكية"]


def test_prose_with_ind_nearby_but_no_enumeration():
    # Unlisted shape: prose that names the topic and a school
    # after عند, but enumerates nothing — no colon, no
    # ordinals, no count.
    text = ("أركان الصلاة عند المالكية كثيرة، وقد ذكرها الفقهاء "
            "في كتبهم، وهي مبينة في مواضعها.")
    assert detect_enumerations(text, topic=TOPIC) == []
    assert list_score(text, topic=TOPIC) == 0.0


# -- the three stage-3 false positives as regression cases -----

def test_p206_hadith_narration_is_not_a_list():
    # The strict gate rejects the hadith narration outright —
    # it is not detected as an enumeration at all now (it
    # used to survive as a partial L4). Neither school is
    # covered by a hadith narration.
    assert detect_enumerations(P206, topic=TOPIC) == []
    assert list_score(P206, topic=TOPIC) == 0.0
    assert _needing(P206, "المالكية") == ["المالكية"]
    assert _needing(P206, "الحنابلة") == ["الحنابلة"]


def test_p11303_tayammum_fatwa_is_not_a_hanbali_list():
    enums = detect_enumerations(P11303, topic=TOPIC)
    assert len(enums) == 1
    assert enums[0].markers == "L4"
    assert enums[0].completeness == "partial"
    assert _needing(P11303, "الحنابلة") == ["الحنابلة"]


# -- rule 3: A1 attribution window = the list's own head ------

def test_attribution_before_head_does_not_confirm():
    # "عند المالكية" sits in the prose ~200 chars before the
    # list head — the old 300-char lookback confirmed the list
    # for Maliki; the head-only window must not.
    filler = ("وقد اختلف الفقهاء في هذه المسألة اختلافا كثيرا، "
              "فذهب بعضهم إلى قول، وذهب آخرون إلى قول آخر، "
              "وتفصيل ذلك مبين في كتب الفقه المطولة. ")
    text = ("قال المالكية في موضع آخر من الكتاب: " + filler +
            "أركان الصلاة: الأول: النية، والثاني: القيام، "
            "والثالث: الركوع.")
    enum = _attributed(text)
    assert enum.markers == "L1"
    assert enum.completeness == "complete"
    assert enum.attribution == "none"
    assert enum.facet is None


def test_attribution_inside_head_still_confirms():
    text = ("أركان الصلاة عند الحنابلة: الأول: النية، والثاني: "
            "تكبيرة الإحرام، والثالث: القيام.")
    enum = _attributed(text)
    assert enum.attribution == "confirmed"
    assert enum.facet == "الحنابلة"


def test_per_item_school_note_does_not_attribute():
    # The real موسوعة p.246 list: item 1 carries "ركن عند
    # المالكية" — a per-item note, not an attribution of the
    # whole list.
    enums = detect_enumerations(P246_REAL, topic=TOPIC)
    assert len(enums) == 1
    enum = enums[0]
    attribute_enumeration(
        enum, facet_names=FACETS,
        facet_variants=_MADHHAB_NORM_VARIANTS,
        passage_text=P246_REAL)
    assert enum.attribution == "none"
    assert enum.facet is None


# -- rule 5: ends_mid_list catches the p.246 cut --------------

def test_p246_real_tail_is_cut():
    enums = detect_enumerations(P246_REAL, topic=TOPIC)
    assert len(enums) == 1
    assert len(enums[0].items) == 6
    assert ends_mid_list(enums[0], P246_REAL) is True


def test_list_followed_by_complete_sentence_is_not_cut():
    text = ("أركان الصلاة: الأول: النية، والثاني: القيام، "
            "والثالث: الركوع. وهذه هي الأركان.")
    enums = detect_enumerations(text, topic=TOPIC)
    assert len(enums) == 1
    assert ends_mid_list(enums[0], text) is False


def test_unterminated_tail_after_list_is_cut():
    text = ("أركان الصلاة: الأول: النية، والثاني: القيام، "
            "والثالث: الركوع، وهو ركن باتفاق الفقهاء، والمشهور "
            "من مذهب")
    enums = detect_enumerations(text, topic=TOPIC)
    assert len(enums) == 1
    assert ends_mid_list(enums[0], text) is True


def test_footnote_only_tail_after_closed_item_is_not_cut():
    text = ("أركان الصلاة: الأول: النية، والثاني: القيام، "
            "والثالث: الركوع. (1) انظر: المغني (1/ 123).")
    enums = detect_enumerations(text, topic=TOPIC)
    assert len(enums) == 1
    assert ends_mid_list(enums[0], text) is False


def test_continuation_merge_real_p246_p247():
    item = _result(
        "shamela", "30064", P246_REAL,
        book_title="موسوعة أحكام الصلوات الخمس",
        page=246, printed_page=246, digital_page_id=5833)
    from problem1_rag.libraries.ranking import rank_candidates
    ranked = rank_candidates([item], TOPIC, embed_fn=_zero_embed)
    pages = {5834: SimpleNamespace(
        text=P247_REAL, page=247, digital_page_id=5834)}

    class _Pages:
        async def read(self, library, book_id, page_id=None, **kw):
            return pages.get(page_id)

    _run(fetch_continuations(
        ranked, service=_Pages(), topic=TOPIC))
    assert ranked[0].result.page_range == "246–247"
    merged = detect_enumerations(ranked[0].result.text, topic=TOPIC)
    assert len(merged) == 1
    # The real p.247 holds items 7–9 (السابع، الثامن، التاسع),
    # so the merged unit has 9 of the 16 — the mock serves only
    # p.247, and the merged text is still cut (p.248 not
    # fetched), which is honest: the unit stays partial.
    assert len(merged[0].items) == 9


# -- rule 6a: evidence_chars is computed from the evidence ----

def _stub_service():
    shamela = QueryFakeProvider("shamela", _settings(), [
        ("", [_result(
            "shamela", "s1",
            "أركان الصلاة عند الشافعية: أولها النية، وثانيها "
            "تكبيرة الإحرام، وثالثها القيام.",
            book_title="كتاب الصلاة", page=5)]),
    ])
    turath = QueryFakeProvider("turath", _settings(), [("", [])])
    return _service(shamela=shamela, turath=turath)


def test_research_stub_path_reports_evidence_chars():
    out = _run(research_from_libraries(
        topic="أركان الصلاة",
        chat=None, chat_available=False,
        service=_stub_service(), embed_fn=_zero_embed))
    assert out["evidence_chars"] > 0
    assert len(out["retrieved"]) == 1


def test_research_insufficient_path_reports_evidence_chars():
    vague = QueryFakeProvider("shamela", _settings(), [
        ("", [_result(
            "shamela", "v1",
            "كلام عام في الفقه والعبادات لا علاقة له بالموضوع.",
            book_title="كتاب عام", page=1)]),
    ])
    service = _service(shamela=vague,
                       turath=QueryFakeProvider(
                           "turath", _settings(), [("", [])]))
    out = _run(research_from_libraries(
        topic="أركان الصلاة",
        chat=None, chat_available=False,
        service=service, embed_fn=_zero_embed))
    assert out["insufficient_evidence"] is True
    assert out["evidence_chars"] > 0


def test_compare_insufficient_path_reports_evidence_chars():
    vague = QueryFakeProvider("shamela", _settings(), [
        ("", [_result(
            "shamela", "v1",
            "كلام عام في الفقه والعبادات لا علاقة له بالموضوع.",
            book_title="كتاب عام", page=1)]),
    ])
    service = _service(shamela=vague,
                       turath=QueryFakeProvider(
                           "turath", _settings(), [("", [])]))
    out = _run(compare_from_libraries(
        question="قارن بين أركان الصلاة عند المالكية والحنابلة",
        chat=None, chat_available=False,
        service=service, embed_fn=_zero_embed))
    assert out["insufficient_evidence"] is True
    assert out["evidence_chars"] > 0


# -- rule 6b: a facet name is a school/grouping, never the -----
# topic word itself

def test_compare_question_has_no_arakan_facet():
    dec = detect_grouping(
        "قارن بين أركان الصلاة عند المالكية والحنابلة")
    assert dec.group_kind == "named"
    assert dec.facets == ["المالكيه", "الحنابله"]
    assert "اركان" not in dec.facets


@pytest.mark.parametrize("word", [
    "شروط", "فرائض", "مسائل", "واجبات", "سنن", "أحكام",
])
def test_topic_word_never_a_facet(word):
    dec = detect_grouping(
        f"قارن بين {word} الصلاة عند المالكية والحنابلة")
    assert word not in dec.facets
    assert "المالكيه" in dec.facets
    assert "الحنابله" in dec.facets


# -- rule 7: provisional attribution only for genuine enums ----

def test_bogus_enum_provisional_does_not_cover():
    # D4: A3 satisfies coverage ONLY when the enum itself is
    # genuine. A bogus L4 retrieved by the facet's own query
    # is partial, so the facet still needs lists — the rescue
    # paths must fire.
    for text, facet in ((P206, "المالكية"), (P206, "الحنابلة"),
                        (P11303, "الحنابلة")):
        ranked = [_result("shamela", "x", text)]
        from problem1_rag.libraries.ranking import rank_candidates
        ranked = rank_candidates(ranked, TOPIC, embed_fn=_zero_embed)
        pools = {None: ranked, facet: ranked}
        _, by_facet = assemble_facet_evidence(
            pools, topic=TOPIC, max_evidence=15)
        assert facet in facets_needing_lists(
            by_facet, facets=[facet], topic=TOPIC)


def test_genuine_enum_provisional_still_covers():
    unattributed = [_result(
        "shamela", "x",
        "أركان الصلاة: أولها النية، وثانيها تكبيرة الإحرام، "
        "وثالثها القيام.")]
    from problem1_rag.libraries.ranking import rank_candidates
    ranked = rank_candidates(unattributed, TOPIC,
                             embed_fn=_zero_embed)
    pools = {None: ranked, "المالكية": ranked}
    _, by_facet = assemble_facet_evidence(
        pools, topic=TOPIC, max_evidence=15)
    assert "المالكية" not in facets_needing_lists(
        by_facet, facets=["المالكية"], topic=TOPIC)


# -- mocked integration: a bogus enum must not suppress the ----
# scoped fallback (all three paths)

class _ScopedFakeProvider(QueryFakeProvider):
    """QueryFakeProvider plus a scoped search: the "الاول
    الثاني" scoped follow-up returns the genuine Hanbali list,
    everything else returns nothing."""

    def __init__(self, name, settings, by_query, scoped_rows):
        super().__init__(name, settings, by_query)
        self.scoped_rows = scoped_rows

    async def search_scoped(self, query, *, book_ids=None,
                            book_names=None, category_ids=None,
                            limit=10, difficulty="easy", cursor=None,
                            deadline=None):
        self.calls.append({"scoped": True, "query": query,
                           "book_ids": book_ids})
        if "الاول الثاني" in query:
            return ProviderSearchResult(results=list(self.scoped_rows))
        return ProviderSearchResult(results=[])


_GENUINE = {
    "الشافعية": _result(
        "shamela", "shafii-1",
        "أركان الصلاة عند الشافعية: أولها النية، وثانيها "
        "تكبيرة الإحرام، وثالثها القيام.",
        book_title="كتاب الصلاة", page=5),
    "الأحناف": _result(
        "shamela", "hanafi-1",
        "أركان الصلاة عند الأحناف: أولها النية، وثانيها "
        "تكبيرة الإحرام، وثالثها القيام.",
        book_title="كتاب الصلاة", page=9),
    "المالكية": _result(
        "shamela", "maliki-1",
        "أركان الصلاة عند المالكية: أولها النية، وثانيها "
        "تكبيرة الإحرام، وثالثها القيام.",
        book_title="كتاب الصلاة", page=12),
}
_GENUINE_HANBALI = _result(
    "shamela", "hanbali-genuine",
    "أركان الصلاة عند الحنابلة: أولها النية، وثانيها تكبيرة "
    "الإحرام، وثالثها القيام.",
    book_title="شرح الزركشي", page=3)
_BOGUS_HANBALI = _result(
    "shamela", "fatwa-11303", P11303,
    book_title="فتاوى الشبكة الإسلامية", page=11303)


def _prayer_service():
    # The Hanbali facet pool holds ONLY the bogus tayammum
    # fatwa; the scoped follow-up is the only way the genuine
    # Hanbali list can enter the evidence.
    shamela = _ScopedFakeProvider("shamela", _settings(), [
        ("مالكي", [_GENUINE["المالكية"]]),
        ("حنابل", [_BOGUS_HANBALI]),
        ("شافعي", [_GENUINE["الشافعية"]]),
        ("احناف", [_GENUINE["الأحناف"]]),
        ("", [_GENUINE["الشافعية"], _GENUINE["الأحناف"]]),
    ], scoped_rows=[_GENUINE_HANBALI])
    turath = QueryFakeProvider("turath", _settings(), [("", [])])
    return _service(shamela=shamela, turath=turath)


def _statuses(out):
    return {f["name"]: f["list_status"] for f in out["facets"]}


def test_general_bogus_hanbali_triggers_scoped_fallback():
    out = _run(answer_from_libraries(
        question="ما هي أركان الصلاة حسب كل مذهب؟",
        chat=None, chat_available=False,
        service=_prayer_service(), embed_fn=_zero_embed))
    assert out["abstained"] is False
    statuses = _statuses(out)
    assert statuses["الحنابلة"] == "complete"
    assert statuses["المالكية"] == "complete"
    assert statuses["الشافعية"] == "complete"
    assert statuses["الأحناف"] == "complete"
    # The scoped fallback actually ran (not a silent cover by
    # the bogus enum), and the covering passage is the genuine
    # Hanbali list, not the fatwa.
    assert any("[scoped]" in q for q in out["queries_used"])
    hanbali = next(f for f in out["facets"]
                   if f["name"] == "الحنابلة")
    assert hanbali["item_count"] == 3
    covering = next(
        r for r in out["retrieved"]
        if r["evidence_id"] == hanbali["evidence_id"])
    assert covering["book_id"] == "hanbali-genuine"


def test_compare_bogus_hanbali_triggers_scoped_fallback():
    out = _run(compare_from_libraries(
        question="قارن بين أركان الصلاة عند المالكية والحنابلة",
        chat=None, chat_available=False,
        service=_prayer_service(), embed_fn=_zero_embed))
    statuses = _statuses(out)
    # Facet names are NORMALISED (ة -> ه), like search topics.
    assert "اركان" not in statuses
    assert statuses["المالكيه"] == "complete"
    assert statuses["الحنابله"] == "complete"
    assert any("[scoped]" in q for q in out["queries_used"])
    assert out["evidence_chars"] > 0


def test_research_bogus_hanbali_triggers_scoped_fallback():
    out = _run(research_from_libraries(
        topic="ما هي أركان الصلاة حسب كل مذهب؟",
        chat=None, chat_available=False,
        service=_prayer_service(), embed_fn=_zero_embed))
    statuses = _statuses(out)
    assert statuses["الحنابلة"] == "complete"
    assert statuses["المالكية"] == "complete"
    assert any("[scoped]" in q for q in out["queries_used"])
    assert out["evidence_chars"] > 0


# -- fresh live pass (2026-12-09 ~18:20 EET): gate fixes and the
# four last edits. Each fixture is a faithful reconstruction of
# the live passage's shape, verified to reproduce the false
# certification on the pre-fix code before the fix landed.

# -- the live tayammum false positive (General L10) -------------

# Reconstruction of the الموسوعة الكويتية p.112 shape: the
# head's "نية استباحة الصلاة" sits in the PREVIOUS sentence —
# the sentence-bound most-specific fallback rejects the
# Hanbali tayammum 4 as a prayer-pillars list.
TAYAMMUM_PREV_SENTENCE = (
    "ونية استباحة الصلاة شرط لصحة التيمم عند الشافعية. "
    "وقال الحنابلة: أركانه أربعة: مسح جميع الوجه، ومسح اليدين، "
    "والترتيب، والنية.")


def test_tayammum_previous_sentence_does_not_pass_gate():
    assert detect_enumerations(
        TAYAMMUM_PREV_SENTENCE, topic=TOPIC) == []
    assert list_score(TAYAMMUM_PREV_SENTENCE, topic=TOPIC) == 0.0


def test_tayammum_same_sentence_passes_for_tayammum_topic():
    # The gate is sentence-bound, not anti-tayammum: for the
    # tayammum topic the same list IS the genuine enumeration.
    enums = detect_enumerations(
        TAYAMMUM_PREV_SENTENCE, topic="اركان التيمم")
    assert len(enums) == 1
    assert enums[0].completeness == "complete"


# -- the section-number phantom (General L10's "٨ -") ------------

def test_section_number_after_dash_is_not_a_declaration():
    # "ج - أركان الصلاة: ٨ - اختلف الفقهاء..." matched "٨" as a
    # declared count of 8, so the jumhur prayer list certified
    # as "complete 8, confirmed Hanbali". A number followed at
    # once by a dash is a section/item number, not a count.
    text = ("ج - أركان الصلاة: ٨ - اختلف الفقهاء في أركان "
            "الصلاة، فالنية ركن عند المالكية، والقيام ركن "
            "بالاتفاق، والركوع ركن، والسجود ركن، والسلام ركن.")
    enums = detect_enumerations(text, topic=TOPIC)
    assert all(e.declared_count is None for e in enums)


# -- the funeral subtype (Research L10 / Compare L6) -------------

# Reconstruction of the فتاوى p.12447 shape: the passage's
# opening names صلاة الجنازة (the subtype sits further back
# than the head's 150-char lookback, so the head alone cannot
# see it — the passage opening must reject it).
FUNERAL_OPENING = (
    "صفة صلاة الجنازة في المذاهب الأربعة [السؤال] سؤالي هو عن "
    "كيفية صلاة الجنازة وعن أركانها عند الفقهاء. فصلاة الجنازة "
    "لا تصح عند المالكية إلا بخمسة أمور وهي: النية، والقيام فيها "
    "إلا لعذر، وأربع تكبيرات، والدعاء بعد كل تكبيرة حتى بعد "
    "الرابعة عند الإمام اللخمي، والتسليم مرة واحدة. وعند الحنابلة "
    "أركانها ستة، قال المرداوي في الإنصاف: وأقل ما يجزئ في "
    "الصلاة ستة أركان: النية، والتكبيرات الأربع، والفاتحة بعد "
    "الأولى، والدعاء للميت بعد الثالثة، والتسليم.")


def test_funeral_prayer_six_is_not_a_prayer_pillars_list():
    # The Hanbali 6 is a genuine enumeration — of the WRONG
    # prayer. The passage opening names the subtype, so no
    # enum in it certifies for the obligatory-prayer topic.
    enums = detect_enumerations(FUNERAL_OPENING, topic=TOPIC)
    assert all(e.completeness != "complete" for e in enums)
    assert _needing(FUNERAL_OPENING, "الحنابلة") == ["الحنابلة"]


def test_funeral_list_passes_for_funeral_topic():
    # The gate is topic-relative: for the funeral topic the
    # passage is NOT rejected outright — the Maliki 5 is
    # detected (a bare colon list, partial by rule 1 — "خمسة
    # أمور" names no count noun, so it is never an L3).
    # The Hanbali 6 stays out: its head names الصلاة, not
    # الجنازة, so the sentence-bound fallback refuses it.
    enums = detect_enumerations(
        FUNERAL_OPENING, topic="اركان صلاه الجنازه")
    assert len(enums) == 1
    assert enums[0].markers == "L4"
    assert enums[0].completeness == "partial"


def test_f_prefixed_subtype_still_rejected():
    # "فصلاة الجنازة" carries a ف — the stemmer keeps the
    # prefix ("فصلاه" -> "فصلا"), so the subtype guard must
    # match on the BARE stem, not the raw stem.
    text = ("أما الصلاة فأركانها كثيرة، وفصلاة الجنازة أركانها "
            "ستة: النية، والتكبيرات الأربع، والفاتحة بعد الأولى، "
            "والدعاء للميت بعد الثالثة، والتسليم، والترتيب.")
    assert detect_enumerations(text, topic=TOPIC) == []


def test_basmala_conjunction_is_not_a_subtype():
    # "والصلاة والسلام" — the word after الصلاة starts with و,
    # so it is a conjoined phrase, not a subtype: the list
    # must still pass.
    text = ("بسم الله، والصلاة والسلام على رسول الله. أركان "
            "الصلاة ثلاثة: النية، والقيام، والركوع.")
    enums = detect_enumerations(text, topic=TOPIC)
    assert len(enums) == 1
    assert enums[0].completeness == "complete"


# -- the bibliography footnotes (Research L4, p.402) --------------

FOOTNOTE_BIBLIOGRAPHY = (
    "أركان الصلاة عند الأحناف: وفي هامش الصفحة: (١) الفقه "
    "الإسلامي وأدلته للزحيلي، (٢) بدائع الصنائع، (٣) تبيين "
    "الحقائق، (٤) مراقي الفلاح، (٥) درر الحكام، (٦) البحر "
    "الرائق، (٧) رد المحتار، (٨) الهداية، (٩) العناية، "
    "(١٠) فتح القدير.")


def test_footnote_bibliography_is_not_a_list():
    # Numbered footnote bodies whose "items" are book
    # citations — the head contains هامش, so the gate rejects
    # the numbered run outright and the block never certifies
    # complete (the live p.402 false Hanafi complete). The
    # surviving L4 is partial: citation fragments, never a
    # list of pillars, and partial never satisfies coverage.
    enums = detect_enumerations(FOOTNOTE_BIBLIOGRAPHY, topic=TOPIC)
    assert all(e.completeness != "complete" for e in enums)
    assert _needing(FOOTNOTE_BIBLIOGRAPHY, "الأحناف") == ["الأحناف"]


# -- the hajj prose back-reference (Hajj L1) ---------------------

def test_hajj_prose_back_reference_is_not_a_list():
    # "الأربعة التي ذكرناها إضافة إلى الحلق أو التقصير،
    # والترتيب بين الأركان" — the 4 are referred back
    # anaphorically, not enumerated. A fragment holding a
    # relative pronoun is a clause, never an item.
    text = ("أركان الحج عند الشافعية ستة: الأربعة التي ذكرناها "
            "إضافة إلى الحلق أو التقصير، والترتيب بين الأركان، "
            "والإحرام، والوقوف بعرفة، وطواف الإفاضة، والسعي.")
    enums = detect_enumerations(text, topic="اركان الحج")
    assert len(enums) == 1
    assert enums[0].completeness == "partial"


# -- the ابن تيمية opinions (Hajj L4/L5) -------------------------

def test_opinions_introduced_by_qil_are_not_items():
    # "قيل: الإحرام شرط، وقيل: هو ركن، وقيل: هو واجب" — three
    # OPINIONS about الإحرام, not three pillars. A fragment
    # opening with "قيل:" (the colon rides on the word) is
    # prose, so the split yields no complete list.
    text = ("أركان الحج عند الحنفية ثلاثة: قيل: الإحرام شرط، "
            "وقيل: هو ركن، وقيل: هو واجب على ما بيناه.")
    assert detect_enumerations(text, topic="اركان الحج") == []
    assert list_score(text, topic="اركان الحج") == 0.0


# -- the واجبات obligations (Hajj L11, الزحيلي p.2244) -----------

def test_obligations_are_not_pillars():
    # "واجبات الحج ستة" — a genuine enumeration of the WRONG
    # enumeration noun. The last sentence names واجبات, not
    # أركان, so the gate rejects it for the pillars topic
    # (even though a stray "أركان" sits in the lookback).
    text = ("وأعمال العمرة كلها أركان عندهم. وواجبات الحج ستة: "
            "الإحرام من الميقات، والوقوف بعرفة إلى الغروب، "
            "والمبيت بمزدلفة، والمبيت بمنى، ورمي الجمار، "
            "والحلق أو التقصير.")
    assert detect_enumerations(text, topic="اركان الحج") == []


def test_obligations_pass_for_obligations_topic():
    # Topic-relative again: for the واجبات topic the same list
    # IS the genuine enumeration.
    text = ("وأعمال العمرة كلها أركان عندهم. وواجبات الحج ستة: "
            "الإحرام من الميقات، والوقوف بعرفة إلى الغروب، "
            "والمبيت بمزدلفة، والمبيت بمنى، ورمي الجمار، "
            "والحلق أو التقصير.")
    enums = detect_enumerations(text, topic="واجبات الحج")
    assert len(enums) == 1
    assert enums[0].completeness == "complete"


# -- the duplicate-item rule (Research L11, p.15) ----------------

def test_repeated_single_word_item_is_partial():
    # The seven-bones discussion certified complete with
    # "طالب" twice — a genuine enumeration never lists the
    # same bare word twice.
    text = ("أركان الصلاة سبعة: النية، والقيام، وطالب، "
            "والركوع، والسجود، وطالب، والسلام.")
    enums = detect_enumerations(text, topic=TOPIC)
    assert len(enums) == 1
    assert enums[0].completeness == "partial"


def test_repeated_multiword_phrase_stays_complete():
    # The Shafi'i 18 and the Hanbali 14 in المسبوك genuinely
    # list "الطمأنينة فيه" after several pillars — a repeated
    # multi-word phrase is a legitimate repeated ruling, not
    # a split artifact.
    text = ("أركان الصلاة عند الشافعية ستة: النية، والركوع، "
            "والطمأنينة فيه، والسجود، والطمأنينة فيه، "
            "والاعتدال.")
    enums = detect_enumerations(text, topic=TOPIC)
    assert len(enums) == 1
    assert enums[0].completeness == "complete"


# -- the pronoun-suffixed count noun (fresh-pass gate fix) --------

def test_pronoun_suffixed_count_noun_passes_gate():
    # "أركانها ستة" — the count noun carries a pronoun suffix
    # (ها), so _head_runs must recognise it as a count noun;
    # the list is then governed by الصلاة in its own head.
    text = ("أركان الصلاة عند الحنابلة، وأركانها ستة: النية، "
            "والتكبيرات الأربع، والفاتحة بعد الأولى، والدعاء "
            "للميت بعد الثالثة، والتسليم، والترتيب.")
    enums = detect_enumerations(text, topic=TOPIC)
    assert len(enums) == 1
    assert enums[0].completeness == "complete"
    enum = _attributed(text)
    assert enum.facet == "الحنابلة"
    assert enum.attribution == "confirmed"


# -- the وضوء و-split phantom (Wudu L4, جواهر الدرر p.271) --------

def test_waw_of_waw_does_not_manufacture_items():
    # "تفتح واوه وتضم" is one verb phrase ("its waw is opened
    # and damma'd") — the و-split must not manufacture two
    # phantom items out of it and land the count exactly on
    # the declared 7. With the split blocked, the list holds
    # 5 items against a declared 7: partial.
    text = ("فرائض الوضوء سبعة أو ستة: الماء المطلق، وتفتح "
            "واوه وتضم، والفتح للماء، والضم للفعل، وحكي "
            "ضمهما.")
    enums = detect_enumerations(text, topic="فرائض الوضوء")
    assert len(enums) == 1
    assert enums[0].declared_count == 7
    assert enums[0].completeness == "partial"
