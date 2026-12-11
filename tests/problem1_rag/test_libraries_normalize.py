"""Libraries phase 4 — Arabic normalisation unit tests (no network).

Covers spec §5A: diacritics, tatweel, alef/hamza variants, alef
maqsura/ya, ta marbuta (configurable), digits, punctuation,
classical additions (NFKC presentation forms, Farsi letters,
Qur'anic marks) — and the hard rule that the original verbatim
text is never presented as normalised, and normalisation never
mutates its input.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.libraries.normalize import (
    extract_quoted_phrases, normalize_arabic, normalize_tokens, phrase_in,
)


def test_diacritics_and_tatweel_stripped():
    assert normalize_arabic("الشُّرُوطُ") == "الشروط"
    assert normalize_arabic("الـبـيـع") == "البيع"


def test_alef_variants_unified():
    # ؤ -> و, so "ٱمرؤ" normalises to "امرو".
    assert normalize_arabic("أحمد إبراهيم آمنة ٱمرؤ") == "احمد ابراهيم امنه امرو"


def test_hamza_seats_unified_but_standalone_hamza_kept():
    assert normalize_arabic("مؤمن قارئ") == "مومن قاري"
    assert normalize_arabic("قرء") == "قرء"


def test_alef_maqsura_and_ta_marbuta_default():
    assert normalize_arabic("موسى فتى") == "موسي فتي"
    assert normalize_arabic("صلاة زكاة") == "صلاه زكاه"


def test_ta_marbuta_preserve_option():
    assert normalize_arabic("صلاة", ta_marbuta="preserve") == "صلاة"
    assert normalize_arabic("صلاة") == "صلاه"


def test_arabic_indic_digits():
    # ة -> ه by default, so "صفحة" normalises to "صفحه".
    assert normalize_arabic("صفحة ٢٥ والجزء ۳") == "صفحه 25 والجزء 3"


def test_punctuation_unified_and_whitespace_collapsed():
    assert normalize_arabic("ما حكم البيع؟  ،  ؛") == "ما حكم البيع? , ;"
    assert normalize_arabic("  كتاب   الفقه  ") == "كتاب الفقه"


def test_farsi_letters_folded():
    # Farsi yeh U+06CC and kaf U+06A9, common in typed/OCR text.
    assert normalize_arabic("میزان کتاب") == "ميزان كتاب"


def test_presentation_forms_folded_via_nfkc():
    # Arabic presentation forms (e.g. ﺍ) fold to plain letters;
    # the Allah ligature folds to its letters.
    assert normalize_arabic("ﺍﻟﺒﻴﻊ") == "البيع"
    assert normalize_arabic("ﷲ") == "الله"


def test_quranic_marks_stripped():
    # U+06D6–U+06DC verse-end marks carry no lexical content.
    assert normalize_arabic("الحمد لله۞") == "الحمد لله"


def test_original_is_never_mutated_and_never_presented():
    original = "الشُّرُوطُ فِي البَيْعِ"
    normalised = normalize_arabic(original)
    assert original == "الشُّرُوطُ فِي البَيْعِ"  # input untouched
    assert normalised != original
    assert normalised == "الشروط في البيع"


def test_normalize_tokens_reuses_embeddings_tokenizer():
    # Stemmed + stopwords removed, same as the document index:
    # "ما هي" (question words) drop out; "شروط" stays a topic token.
    tokens = normalize_tokens("ما هي شروط صحة البيع؟")
    assert "شروط" in tokens
    assert "ما" not in tokens
    assert "هي" not in tokens


def test_quoted_phrase_extraction():
    assert extract_quoted_phrases('ما حكم "صحة البيع" عند الفقهاء؟') == [
        "صحة البيع"]
    assert extract_quoted_phrases("قال «البيعان بالخيار» في الحديث") == [
        "البيعان بالخيار"]
    assert extract_quoted_phrases("سؤال بلا اقتباس") == []


def test_phrase_in_matches_despite_diacritics():
    norm_text = normalize_arabic("شروطُ صحةِ البيعِ سبعةٌ عند الفقهاء")
    assert phrase_in("شروط صحة البيع", norm_text)
    assert phrase_in("صحة البيع", norm_text)
    assert not phrase_in("صحة النكاح", norm_text)
