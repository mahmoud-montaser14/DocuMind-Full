"""Libraries phase 4 — hybrid ranking unit tests (no network).

Covers spec §5B–§5E: lexical IDF ranking, semantic similarity via
the existing embedding abstraction (hash provider by default —
deterministic, no key, no download), RRF vs weighted fusion,
exact-phrase boost, title/author relevance, dedupe across
editions, derived relevance_score, embedding-failure fail-open,
and the reranker hook (no-op default).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.libraries import config as lib_config
from problem1_rag.libraries.ranking import (
    NoOpReranker, apply_reranker, is_answerable, rank_candidates,
    resolve_reranker,
)
from problem1_rag.libraries.schema import LibraryResult


def _settings(**overrides):
    base = {"shamela_enabled": True, "turath_enabled": True,
            "request_timeout": 5.0, "max_results": 10,
            "cache_ttl": 300.0, "max_retries": 0}
    base.update(overrides)
    return lib_config.LibrarySettings(**base)


def _result(library, book_id, text, **over):
    data = {"source_library": library, "book_id": book_id, "text": text,
            "book_title": "كتاب", "author": "مؤلف",
            "page": 1, "source_url": "https://example.test/x",
            "citation_status": "verified"}
    data.update(over)
    return LibraryResult(**data)


def _zero_embed(texts):
    """Deterministic semantic tie (all cosines 0) — isolates the
    lexical / phrase / title components."""
    return [np.zeros(4) for _ in texts]


def _ones_embed(texts):
    """Deterministic semantic tie at cosine 1.0 for all."""
    return [np.ones(4) for _ in texts]


QUERY = "ما هي شروط صحة البيع؟"


def test_lexical_prefers_exact_term_match():
    relevant = _result("shamela", "1", "شروط صحة البيع سبعة عند الفقهاء",
                       book_title="كتاب البيع")
    off_topic = _result("turath", "2", "حديث عن النجوم والكواكب البعيدة",
                        book_title="كتاب النجوم")
    ranked = rank_candidates([off_topic, relevant], QUERY,
                             settings=_settings(), embed_fn=_zero_embed)
    assert ranked[0].result.book_id == "1"
    assert ranked[0].lexical_score == pytest.approx(1.0)
    assert ranked[1].lexical_score == pytest.approx(0.0)
    assert ranked[0].fusion_score > ranked[1].fusion_score


def test_irrelevant_candidate_scores_below_answerability_bar():
    # Regression: the first RRF normalisation (divide by max RRF)
    # scored an off-topic passage 0.853 in a 2-candidate set, and
    # min–max RRF still gave it 0.44 — rank-only fusion cannot
    # see magnitude. The weighted default (magnitude-preserving)
    # must keep it ~0.
    off_topic = _result("turath", "2", "حديث عن النجوم والكواكب البعيدة",
                        book_title="كتاب النجوم")
    ranked = rank_candidates(
        [off_topic, _result("shamela", "1", "شروط صحة البيع سبعة",
                            book_title="كتاب البيع")],
        QUERY, settings=_settings(), embed_fn=_zero_embed)
    assert ranked[1].fusion_score < 0.10
    assert ranked[0].fusion_score > 0.4  # 0.5 base (lexical-only
    # signal, semantic pinned to 0) + title/metadata boosts


def test_single_unrelated_candidate_is_not_answerable():
    ranked = rank_candidates(
        [_result("turath", "2", "حديث عن النجوم والكواكب البعيدة",
                 book_title="كتاب النجوم")],
        QUERY, settings=_settings(), embed_fn=_zero_embed)
    assert ranked[0].fusion_score < 0.10
    assert not is_answerable(ranked)


def test_single_relevant_candidate_is_answerable():
    ranked = rank_candidates(
        [_result("shamela", "1", "شروط صحة البيع سبعة",
                 book_title="كتاب البيع")],
        QUERY, settings=_settings(), embed_fn=_zero_embed)
    assert ranked[0].fusion_score > 0.10
    assert is_answerable(ranked)


def test_exact_phrase_boost_breaks_lexical_tie():
    # Same token coverage (all three query tokens each — a
    # true lexical tie at 1.0), same semantic (tie) — the
    # verbatim quoted phrase must win.
    quoted = "ما حكم \"صحة البيع\"؟"
    verbatim = _result("shamela", "1", "صحة البيع شروط",
                       book_title="كتاب")
    scattered = _result("turath", "2", "شروط البيع والصحة",
                        book_title="كتاب")
    ranked = rank_candidates([scattered, verbatim], quoted,
                             settings=_settings(), embed_fn=_ones_embed)
    assert ranked[0].lexical_score == pytest.approx(
        ranked[1].lexical_score)
    # Both cover the same query tokens (حكم is the only query
    # token neither contains, so the tie sits below 1.0).
    assert ranked[0].lexical_score > 0
    assert ranked[0].phrase_score == pytest.approx(1.0)
    assert ranked[1].phrase_score == pytest.approx(0.0)
    assert ranked[0].result.book_id == "1"


def test_rrf_mode_orders_by_rank():
    # RRF is purely ordinal: it must order the relevant
    # passage first, but its scores carry no magnitude, so no
    # magnitude assertion here — the weighted default owns
    # the < 0.10 property (see
    # test_irrelevant_candidate_scores_below_answerability_bar).
    settings = _settings(rank_mode="rrf")
    ranked = rank_candidates(
        [_result("turath", "2", "حديث عن النجوم والكواكب البعيدة",
                 book_title="كتاب النجوم"),
         _result("shamela", "1", "شروط صحة البيع سبعة",
                 book_title="كتاب البيع")],
        QUERY, settings=settings, embed_fn=_zero_embed)
    assert ranked[0].result.book_id == "1"
    assert ranked[0].fusion_score > ranked[1].fusion_score
    assert is_answerable(ranked)


def test_title_relevance_is_scored():
    on_title = _result("shamela", "1", "نص عام عن الفقه",
                       book_title="كتاب شروط صحة البيع")
    off_title = _result("turath", "2", "نص عام عن الفقه",
                        book_title="كتاب النجوم")
    ranked = rank_candidates([off_title, on_title], QUERY,
                             settings=_settings(), embed_fn=_zero_embed)
    assert ranked[0].title_score > ranked[1].title_score
    assert ranked[0].result.book_id == "1"


def test_relevance_score_is_derived_from_rank():
    ranked = rank_candidates(
        [_result("shamela", "1", "شروط صحة البيع سبعة",
                 book_title="كتاب البيع")],
        QUERY, settings=_settings(), embed_fn=_zero_embed)
    assert ranked[0].result.relevance_score is not None
    assert ranked[0].result.relevance_score == pytest.approx(
        ranked[0].fusion_score, abs=1e-3)


def test_weighted_mode_ranks_relevant_first():
    settings = _settings(rank_mode="weighted",
                         rank_lexical_weight=0.7,
                         rank_semantic_weight=0.3)
    ranked = rank_candidates(
        [_result("turath", "2", "حديث عن النجوم والكواكب البعيدة",
                 book_title="كتاب النجوم"),
         _result("shamela", "1", "شروط صحة البيع سبعة",
                 book_title="كتاب البيع")],
        QUERY, settings=settings, embed_fn=_zero_embed)
    assert ranked[0].result.book_id == "1"
    assert ranked[1].fusion_score < 0.10


def test_weighted_mode_renormalises_zero_weights():
    settings = _settings(rank_mode="weighted",
                         rank_lexical_weight=0.0,
                         rank_semantic_weight=0.0)
    ranked = rank_candidates(
        [_result("shamela", "1", "شروط صحة البيع سبعة",
                 book_title="كتاب البيع")],
        QUERY, settings=settings, embed_fn=_zero_embed)
    assert ranked[0].fusion_score > 0.10


def test_dedupe_drops_identical_page_keeps_editions():
    dup_a = _result("shamela", "1", "شروط صحة البيع سبعة",
                    book_title="كتاب البيع", edition="طبعة أولى",
                    digital_page_id=1055)
    dup_b = _result("shamela", "1", "شروط صحة البيع سبعة",
                    book_title="كتاب البيع", edition="طبعة أولى",
                    digital_page_id=1055)
    other_edition = _result("shamela", "1", "شروط صحة البيع سبعة",
                            book_title="كتاب البيع",
                            edition="طبعة ثانية - ت العجمي",
                            digital_page_id=1055)
    other_page = _result("shamela", "1", "شروط صحة البيع سبعة",
                         book_title="كتاب البيع", edition="طبعة أولى",
                         digital_page_id=1056)
    ranked = rank_candidates(
        [dup_a, dup_b, other_edition, other_page], QUERY,
        settings=_settings(), embed_fn=_zero_embed)
    # Exact duplicate dropped; different edition and different
    # page both kept (never merged).
    assert len(ranked) == 3
    editions = sorted(r.edition or "" for r in
                      (it.result for it in ranked))
    assert editions.count("طبعة أولى") == 2  # dup_a + other_page
    assert "طبعة ثانية - ت العجمي" in editions


def test_empty_candidates_rank_to_empty():
    assert rank_candidates([], QUERY, settings=_settings()) == []
    assert not is_answerable([])


def test_semantic_failure_fails_open_to_lexical():
    def _boom(texts):
        raise RuntimeError("embedding provider down")

    ranked = rank_candidates(
        [_result("turath", "2", "حديث عن النجوم والكواكب البعيدة",
                 book_title="كتاب النجوم"),
         _result("shamela", "1", "شروط صحة البيع سبعة",
                 book_title="كتاب البيع")],
        QUERY, settings=_settings(), embed_fn=_boom)
    assert ranked[0].result.book_id == "1"
    assert ranked[0].semantic_available is False
    assert ranked[0].semantic_score == pytest.approx(0.0)


def test_hash_embeddings_give_real_semantic_signal():
    # No embed_fn: the default hash provider (no key, no network)
    # must still separate a matching passage from an unrelated one.
    ranked = rank_candidates(
        [_result("turath", "2", "حديث عن النجوم والكواكب البعيدة",
                 book_title="كتاب النجوم"),
         _result("shamela", "1", "شروط صحة البيع سبعة",
                 book_title="كتاب البيع")],
        QUERY, settings=_settings())
    assert ranked[0].result.book_id == "1"
    assert ranked[0].semantic_score > ranked[1].semantic_score
    assert ranked[0].semantic_available is True


def test_reranker_default_is_noop_and_unknown_vendor_warns(caplog):
    ranked = rank_candidates(
        [_result("shamela", "1", "شروط صحة البيع سبعة",
                 book_title="كتاب البيع")],
        QUERY, settings=_settings(), embed_fn=_zero_embed)
    assert isinstance(resolve_reranker(_settings()), NoOpReranker)
    out = apply_reranker(ranked, QUERY, settings=_settings())
    assert [it.result.book_id for it in out] == ["1"]
    assert out[0].rank == 1
    # A configured but unimplemented vendor warns and keeps the no-op.
    reranker = resolve_reranker(
        _settings(reranker_provider="some-vendor"))
    assert isinstance(reranker, NoOpReranker)
    assert "no reranker vendor is implemented" in caplog.text


def test_rank_top_k_caps_results():
    rows = [_result("shamela", str(i), "شروط صحة البيع",
                    book_title="كتاب البيع", digital_page_id=i)
            for i in range(5)]
    ranked = rank_candidates(rows, QUERY, settings=_settings(rank_top_k=2),
                             embed_fn=_zero_embed)
    assert len(ranked) == 2
    assert [it.rank for it in ranked] == [1, 2]


# -- retrieval fix (2026-12-08) -------------------------------------------
# Pins the reported failure mode at unit level: the same
# candidates ranked against the full imperative question score
# 0.0 phrase on every candidate, while the extracted topic
# phrase puts the on-topic passage first.

def test_ranking_topic_phrase_beats_full_question_phrase():
    on_topic = _result(
        "shamela", "1", "شروط صحة البيع سبعة عند الفقهاء.",
        book_title="كتاب البيع")
    off_topic = _result(
        "turath", "2", "صحة الإجماع في الشفعة عند العلماء.",
        book_title="موسوعة الإجماع")
    full_question = "قارن بين أقوال العلماء في شروط صحة البيع"
    topic = "شروط صحه البيع"
    ranked_topic = rank_candidates(
        [off_topic, on_topic], topic, settings=_settings(),
        embed_fn=_zero_embed)
    assert ranked_topic[0].result.book_id == "1"
    assert ranked_topic[0].phrase_score == pytest.approx(0.5)
    ranked_full = rank_candidates(
        [off_topic, on_topic], full_question, settings=_settings(),
        embed_fn=_zero_embed)
    assert all(r.phrase_score == pytest.approx(0.0)
               for r in ranked_full)
