"""Live Multi-Library Arabic RAG — hybrid retrieval over LIVE
candidates only (phase 4, spec §5).

Hard boundary: ranking runs over the candidate set the providers
just returned for THIS request. There is no corpus-wide dense
retrieval, no permanent index, no persistence — candidate
embeddings are computed in-memory inside one call and dropped
with it (never Supabase, never disk).

Components (all 0..1 unless noted):

* **Lexical** — IDF-weighted token overlap over the live
  candidate set. The IDF formula is the deep-research gate's
  (``problem1_rag/deep_research.py`` ``_idf``: ``ln((N+1)/(df+0.5))
  + 1``, N = candidates, df = candidates containing the token):
  rare topic tokens weigh more than background words. It is
  re-implemented here rather than imported — importing
  ``deep_research`` would be circular (it imports ``app``, which
  imports this package). Score = IDF mass of the query tokens the
  candidate contains / IDF mass of all query tokens.
* **Semantic** — cosine between the query embedding and each
  candidate embedding, via the EXISTING configurable embedding
  abstraction (``EMBEDDING_PROVIDER`` ``hash``/``openai`` in
  ``problem1_rag/embeddings.py``). No new vendor, no local model
  (sentence-transformers is 970 MB and undeployable on Vercel —
  the F-06 lesson). The global ``embed()`` cache is bypassed on
  purpose: ``_hash_embed`` / ``_openai_embed`` are called directly
  so candidate embeddings live only in this call's scope. An
  embedding failure degrades to semantic = 0 for every candidate
  (fail-open: lexical ranking still works).
* **Exact phrase** — 1.0 when a user-quoted phrase occurs verbatim
  (normalised) in the passage, 0.5 when the whole normalised query
  occurs as a phrase, else 0. Classical expressions and quoted
  phrases outrank loose token matches.
* **Title / author** — fraction of query tokens appearing in the
  normalised book title / author name.
* **Metadata quality** — fraction of citation fields actually
  present (title, author, volume/page, edition, publisher, URL).
* **Focus** — query-token DENSITY in the passage: the share
  of the passage's tokens that are query tokens. The lexical
  leg is binary per token (present / absent), so in a fiqh
  corpus a 4,000-token article that mentions «الصلاة» once
  scores the same lexical 1.0 as the fatwa that lists the
  pillars — the live failure behind «4 of 5 sources
  off-topic». Density separates them: the on-topic passage
  is ABOUT the query (1 in 9 tokens is a query token in the
  live L1 fatwa), the off-topic one merely mentions it
  (1 in 300). Focus is capped at a density of 0.05 (1 query
  token in 20) — above that a passage is fully focused, and
  longer on-topic passages are not punished for length.
* **Completeness** — passage length scaled to 400 chars (a
  one-line snippet scores low; a full passage scores 1).

Fusion (configurable via env, see ``config.LibrarySettings``):

* ``weighted`` (default) — ``w_lex * lexical + w_sem * semantic``
  with ``LIBRARY_RANK_LEXICAL_WEIGHT`` / ``LIBRARY_RANK_SEMANTIC_WEIGHT``
  (defaults 0.5/0.5, renormalised to sum 1). The default is
  magnitude-preserving ON PURPOSE: in a small live candidate set
  a rank-only fusion cannot see that one passage matches every
  query token and another matches none, so its normalised scores
  saturate near 1.0 for everything (verified while building
  this: under RRF an off-topic passage scored 0.44 in a
  2-candidate set, and an input-order tie-break outranked a
  title match). A threshold or a displayed relevance score must
  reflect magnitude, not just order.
* ``rrf`` — Reciprocal Rank Fusion over the lexical and semantic
  rankings: ``1/(k + rank)`` per ranker, ``k`` =
  ``LIBRARY_RANK_RRF_K`` (60), min–max normalised over its
  theoretical range for this candidate count (worst ``2/(k+N)``,
  best ``2/(k+1)``). Purely ordinal: use it when the ORDER is
  what matters and the scores are read as ranks, not as
  absolute relevance. (Normalising by the best RRF in the set
  instead would give every candidate in a small set ~0.98 —
  verified live while building this: an off-topic passage
  scored 0.853. Do not "simplify" it back.)

Either way the final score is::

    fusion = 0.60 * base + 0.15 * focus + 0.05 * phrase
             + 0.04 * title + 0.03 * author + 0.03 * metadata
             + 0.10 * list

so the small boosts can break ties and lift exact-phrase /
title matches but can never outrank a genuinely relevant
passage, while the focus leg (0.15) is large enough to demote
a long passage that merely mentions the query tokens once.
The list leg is computed by ``lists.list_score`` against the
search topic (and the facet, when the passage is scored
inside a facet pool): 1.0 for a complete enumeration
attributed to the facet, 0.7 for a complete unattributed or
provisional one, 0.4 for a partial one, 0.0 otherwise — and
0.0 for any enumeration failing the topic-head gate, so a
hajj-pillars list can never be boosted into a prayer answer.
``relevance_score`` on the ranked result IS this fusion
score, derived from rank — phases 2–3 left it ``None``
because neither provider exposes one; nothing here pretends
to be a provider score.

Deduplication: genuinely duplicated results are dropped by key
``(source_library, book_id, digital_page_id or page, edition)``
— plus identical normalised text under the same key. Different
books, authors, editions, or pages are NEVER merged (same title
+ different edition stays two results). One exception, added
2026-12-09 (Stage A item 2): the SAME passage served by BOTH
providers — the same fatwa on Shamela and Turath — collapses
to ONE result. The two copies form two "source groups"
otherwise (the grouping key includes the library), so a
comparison of one fatwa with itself looked like a comparison
of two sources. The collapse needs identical normalised text
AND a distinctive passage (40+ chars) AND the same book by
title or the same page locator — a short identical sentence
in two different books is a quotation, not a duplicate, and
never collapses. The collapsed copy's citation is recorded on
the survivor (``LibraryResult.merged_copies``), so the group
still names both libraries.

Reranker: a clean optional hook only (``LibraryReranker`` /
``NoOpReranker``). No reranker vendor is added in this phase;
the system works fully without one. A configured
``LIBRARY_RERANKER_PROVIDER`` with no implemented vendor logs a
warning and keeps the no-op — measured later, per the docs.
"""
from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field

from ..embeddings import _hash_embed, _openai_embed, cosine
from .config import LibrarySettings, get_settings
from .normalize import (
    extract_quoted_phrases, normalize_arabic, normalize_tokens,
    phrase_in,
)
from .schema import LibraryResult

logger = logging.getLogger("problem1_rag.libraries.ranking")

# Fusion blend: the base (RRF or weighted) dominates; the
# focus leg demotes long passages that merely mention the
# query; the small boosts break ties and reward exact
# phrases / title matches. The list leg (radical redesign
# §5.5, starting value 0.10) lifts complete enumerations: a
# complete list passage gains +0.10 over an otherwise
# identical non-list passage — enough to crack the top-15
# given the measured rank gaps, but not enough to outrank a
# genuinely more relevant passage on base+focus alone. The
# base weight is derived (1.00 minus the other legs) so the
# fusion always sums to 1.00 for any tuned list weight.
_BASE_WEIGHT = 0.60
_FOCUS_WEIGHT = 0.15
_PHRASE_WEIGHT = 0.05
_TITLE_WEIGHT = 0.04
_AUTHOR_WEIGHT = 0.03
_METADATA_WEIGHT = 0.03
_LIST_WEIGHT = 0.10
# Focus saturates at this query-token density (1 in 20 tokens).
_FOCUS_DENSITY_CAP = 0.05
# Completeness saturates at this many characters of passage text.
_COMPLETENESS_CHARS = 400
# Cross-provider dedupe (ranking._dedupe) only collapses a
# passage this long: a shorter identical string is a stock
# phrase or a quoted sentence that different books share.
_MIN_CROSS_PROVIDER_TEXT_LEN = 40
# Answerability bar for the RAG layer (see is_answerable): a top
# candidate must clear it AND carry real lexical or semantic
# signal — metadata boosts alone must never trigger generation.
MIN_FUSION_SCORE = 0.10
MIN_SEMANTIC_SCORE = 0.15
_METADATA_FIELDS = ("book_title", "author", "volume", "page",
                    "edition", "publisher", "source_url")


@dataclass
class RankedResult:
    """One candidate with its derived fusion score and the
    components that produced it (all 0..1). ``result`` keeps the
    provider's ORIGINAL verbatim text; ranking never rewrites
    it — ``relevance_score`` is set to the fusion score."""

    result: LibraryResult
    fusion_score: float = 0.0
    lexical_score: float = 0.0
    semantic_score: float = 0.0
    phrase_score: float = 0.0
    title_score: float = 0.0
    author_score: float = 0.0
    metadata_score: float = 0.0
    completeness_score: float = 0.0
    # Query-token density (0..1): the share of the passage's
    # tokens that are query tokens. A passage ABOUT the query
    # scores near 1; a long passage that merely mentions the
    # query tokens once scores near 0.
    focus_score: float = 0.0
    # List signal (§5.5): 1.0 complete attributed enumeration,
    # 0.7 complete unattributed/provisional, 0.4 partial, 0.0
    # none / off-topic / declining. A ranking signal only —
    # never an answerability signal.
    list_score: float = 0.0
    # Facet assembly (§2.3): which decomposed facet this item
    # was selected for (None = general evidence), how its list
    # is attributed ("confirmed" | "provisional" | "none"),
    # and its stable per-request evidence ID ("L<n>", set by
    # the assembly in final evidence order).
    facet: str | None = None
    attribution: str = "none"
    evidence_id: str | None = None
    # 1-based rank inside this candidate's own provider (the
    # provider's ranking, before fusion).
    provider_rank: int = 0
    # 1-based rank after fusion.
    rank: int = 0
    # True when the semantic side ran (False = embedding failed
    # or was skipped, lexical decided alone).
    semantic_available: bool = True

    def to_dict(self) -> dict:
        """API-shaped evidence record: the original result plus
        the derived score and its components."""
        data = self.result.model_dump()
        data["relevance_score"] = round(self.fusion_score, 4)
        data["facet"] = self.facet
        data["attribution"] = self.attribution
        if self.evidence_id is not None:
            data["evidence_id"] = self.evidence_id
        data["rank_scores"] = {
            "lexical": round(self.lexical_score, 4),
            "semantic": round(self.semantic_score, 4),
            "phrase": round(self.phrase_score, 4),
            "title": round(self.title_score, 4),
            "author": round(self.author_score, 4),
            "metadata": round(self.metadata_score, 4),
            "completeness": round(self.completeness_score, 4),
            "focus": round(self.focus_score, 4),
            "list": round(self.list_score, 4),
            "semantic_available": self.semantic_available,
        }
        return data


# -- lexical (IDF over the live candidate set) -------------------------

def _idf(token: str, doc_freq: dict[str, int], n_docs: int) -> float:
    """Smoothed IDF — the deep-research gate's formula
    (``deep_research._idf``), re-implemented here to avoid a
    circular import (deep_research imports app)."""
    df = doc_freq.get(token, 0)
    return math.log((n_docs + 1) / (df + 0.5)) + 1.0


def _lexical_scores(query_tokens: list[str],
                    candidate_tokens: list[set[str]]) -> list[float]:
    """IDF-weighted query-token coverage per candidate."""
    if not query_tokens:
        return [0.0] * len(candidate_tokens)
    n = len(candidate_tokens)
    doc_freq: dict[str, int] = {}
    for tokens in candidate_tokens:
        for tok in tokens:
            doc_freq[tok] = doc_freq.get(tok, 0) + 1
    total_mass = sum(_idf(t, doc_freq, n) for t in set(query_tokens))
    if total_mass <= 0:
        return [0.0] * len(candidate_tokens)
    out = []
    for tokens in candidate_tokens:
        hit_mass = sum(_idf(t, doc_freq, n)
                       for t in set(query_tokens) if t in tokens)
        out.append(hit_mass / total_mass)
    return out


# -- semantic (transient candidate embeddings) ------------------------

def _embed_texts(texts: list[str]):
    """Embeddings via the EXISTING provider abstraction only.
    Returns ``(query_vec, [vec, ...])`` or ``None`` on any
    failure (fail-open: the caller falls back to lexical).
    Candidate vectors live only in this call's scope."""
    try:
        provider = os.environ.get("EMBEDDING_PROVIDER", "hash").lower()
        fn = _openai_embed if provider == "openai" else _hash_embed
        return [fn(t) for t in texts]
    except Exception as exc:  # noqa: BLE001 - any embedding
        # failure degrades to lexical-only ranking, never a crash
        logger.warning("library semantic ranking unavailable: %r", exc)
        return None


def _semantic_scores(query: str, texts: list[str],
                     embed_fn=None) -> tuple[list[float], bool]:
    """Cosine(query, candidate) per candidate. `embed_fn`, when
    given (tests), replaces the provider call: it takes a list of
    texts and returns a list of vectors, or raises."""
    if not texts:
        return [], True
    try:
        vecs = (embed_fn([query] + texts) if embed_fn is not None
                else _embed_texts([query] + texts))
        if vecs is None:
            return [0.0] * len(texts), False
        q, rest = vecs[0], vecs[1:]
        return [max(0.0, cosine(q, v)) for v in rest], True
    except Exception as exc:  # noqa: BLE001 - fail-open
        logger.warning("library semantic ranking unavailable: %r", exc)
        return [0.0] * len(texts), False


# -- components ----------------------------------------------------------

def _overlap_score(query_tokens: list[str], field_text: str | None) -> float:
    """Fraction of query tokens appearing in a metadata field
    (title / author), on normalised stemmed tokens."""
    if not query_tokens or not field_text:
        return 0.0
    field_tokens = set(normalize_tokens(field_text))
    if not field_tokens:
        return 0.0
    return len(set(query_tokens) & field_tokens) / len(set(query_tokens))


def _metadata_score(result: LibraryResult) -> float:
    present = 0
    for f in _METADATA_FIELDS:
        val = getattr(result, f, None)
        if f in ("volume", "page"):
            if val is not None or result.volume_label:
                present += 1
        elif val:
            present += 1
    return present / len(_METADATA_FIELDS)


def _focus_score(query_tokens: list[str],
                 candidate_tokens: list[str]) -> float:
    """Query-token density: occurrences of query tokens /
    total passage tokens, capped at ``_FOCUS_DENSITY_CAP``.
    Binary lexical coverage cannot tell a passage ABOUT the
    query from a long passage that mentions its tokens once;
    density can. Empty passage -> 0."""
    if not query_tokens or not candidate_tokens:
        return 0.0
    wanted = set(query_tokens)
    hits = sum(1 for tok in candidate_tokens if tok in wanted)
    return min(1.0, (hits / len(candidate_tokens))
               / _FOCUS_DENSITY_CAP)


def _phrase_score(query: str, normalized_text: str) -> float:
    quoted = extract_quoted_phrases(query)
    for phrase in quoted:
        if phrase_in(phrase, normalized_text):
            return 1.0
    if quoted:
        return 0.0
    # No explicit quotes: the whole query as one phrase still
    # earns half when it occurs verbatim.
    return 0.5 if phrase_in(query, normalized_text) else 0.0


def _dedupe(results: list[LibraryResult]) -> list[LibraryResult]:
    """Drop genuine duplicates only. The key keeps provider,
    book, page locator AND edition apart — two editions of one
    title, or two pages of one book, never collapse. A second
    copy with identical normalised text under the same key is
    the only thing dropped — plus, across providers, the same
    passage served by both libraries: identical normalised
    text from a DIFFERENT provider collapses into the first
    copy, and the collapsed copy's citation is recorded on
    the survivor's ``merged_copies`` so provenance is not
    lost. The cross-provider collapse needs MORE than
    identical text: the same sentence occurs in different
    books (a quoted phrase, one position stated twice), and
    collapsing those would merge genuinely distinct sources
    — so it also requires a distinctive passage (40+ chars)
    AND the same book by title or the same page locator.
    Same-provider copies never collapse on text alone
    (different editions of one book share their text and must
    stay separate), and the survivor is replaced by a copy —
    the caller's result objects are never mutated, so shared
    fixtures stay clean across tests."""
    seen: dict[tuple, str] = {}
    text_owner: dict[str, tuple[int, str, object]] = {}
    kept: list[LibraryResult] = []
    for r in results:
        locator = (r.digital_page_id if r.digital_page_id is not None
                   else r.page)
        key = (r.source_library, r.book_id, locator, r.edition or "")
        norm_text = normalize_arabic(r.text or "")
        if key in seen and seen[key] == norm_text:
            continue
        seen.setdefault(key, norm_text)
        if len(norm_text) >= _MIN_CROSS_PROVIDER_TEXT_LEN:
            owner = text_owner.get(norm_text)
            if owner is not None:
                owner_idx, owner_title, owner_locator = owner
                survivor = kept[owner_idx]
                same_title = bool(
                    owner_title and normalize_arabic(
                        r.book_title or "") == owner_title)
                same_page = (owner_locator is not None
                             and locator is not None
                             and locator == owner_locator)
                if (survivor.source_library != r.source_library
                        and (same_title or same_page)):
                    kept[owner_idx] = survivor.model_copy(update={
                        "merged_copies": [
                            *survivor.merged_copies,
                            {"source_library": r.source_library,
                             "book_id": r.book_id,
                             "source_url": r.source_url}]})
                    continue
            else:
                text_owner[norm_text] = (
                    len(kept), normalize_arabic(r.book_title or ""),
                    locator)
        kept.append(r)
    return kept


def _ranks(scores: list[float]) -> list[float]:
    """1-based ranks, highest score first. Tied scores share
    their AVERAGE rank (both tied at 1.0 score rank 1.5, not
    1 and 2 by input order) — an input-order tie-break must
    never decide a fusion: it once outranked a title match
    while the tied scores were identical. Deterministic."""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) \
                and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + 1 + j + 1) / 2.0  # ranks i+1..j+1 averaged
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


# -- reranker hook (optional, no-op default) ---------------------------

class LibraryReranker:
    """Optional second-stage reranker. Implementations take the
    fused list and return a re-ordered (or re-scored) list. The
    no-op default returns its input unchanged."""

    def rerank(self, query: str,
               ranked: list[RankedResult]) -> list[RankedResult]:
        return ranked


class NoOpReranker(LibraryReranker):
    """The phase 4–5 default: no reranker vendor is configured."""


def resolve_reranker(settings: LibrarySettings | None = None,
                     ) -> LibraryReranker:
    """Return the configured reranker, or the no-op. No vendor
    is implemented in this phase: a non-empty
    ``LIBRARY_RERANKER_PROVIDER`` logs a warning and still
    returns the no-op, so the system works fully without one.
    (Measured-later option — see docs/libraries-phase4-5.md.)"""
    settings = settings or get_settings()
    provider = (settings.reranker_provider or "").strip()
    if provider:
        logger.warning(
            "library reranker provider %r is configured but no "
            "reranker vendor is implemented in this phase; "
            "continuing without reranking", provider)
    return NoOpReranker()


def apply_reranker(ranked: list[RankedResult], query: str,
                   settings: LibrarySettings | None = None,
                   reranker: LibraryReranker | None = None,
                   ) -> list[RankedResult]:
    """Second-stage rerank (no-op unless a reranker is supplied).
    Re-numbers ranks after reranking so ``rank`` always matches
    the returned order."""
    reranker = reranker or resolve_reranker(settings)
    out = list(reranker.rerank(query, ranked))
    for i, item in enumerate(out, start=1):
        item.rank = i
    return out


# -- the fusion ------------------------------------------------------------

def rank_candidates(results: list[LibraryResult], query: str, *,
                    settings: LibrarySettings | None = None,
                    embed_fn=None, facet: str | None = None,
                    topic: str | None = None,
                    facet_variants: dict | None = None,
                    ) -> list[RankedResult]:
    """Rank live candidates by hybrid fusion. Returns at most
    ``settings.rank_top_k`` items, best first, each carrying its
    derived ``fusion_score`` (written onto the result as
    ``relevance_score``). Empty input -> [].

    `query` MUST be the SEARCH TOPIC (post-extraction, see
    ``libraries.topic.extract_search_topic``), never the raw
    user question: every component scores against it — phrase
    included — and a raw imperative sentence scores 0.0 phrase
    on every candidate, which is exactly the retrieval failure
    this fix removes.

    `facet` scores the candidates inside one facet's pool: the
    list leg is computed against the topic + the facet, so a
    list attributed to F scores higher *inside F's pool*.
    `topic` overrides the topic the list leg is computed
    against (a facet query carries the facet name, which must
    not pollute the topic gate); it defaults to `query`.
    `facet_variants` supplies explicit spelling variants for
    the facet (the madhhab table in facets.py)."""
    settings = settings or get_settings()
    deduped = _dedupe(list(results))
    if not deduped:
        return []
    query_tokens = normalize_tokens(query)
    candidate_tokens = [set(normalize_tokens(r.text or ""))
                        for r in deduped]
    candidate_token_lists = [normalize_tokens(r.text or "")
                             for r in deduped]
    lexical = _lexical_scores(query_tokens, candidate_tokens)
    texts = [(r.text or "")[:2000] for r in deduped]
    semantic, semantic_ok = _semantic_scores(query, texts,
                                             embed_fn=embed_fn)
    norm_query = normalize_arabic(query)
    list_topic = topic or query
    from .lists import list_score as _list_score
    ranked: list[RankedResult] = []
    for i, r in enumerate(deduped):
        norm_text = normalize_arabic(r.text or "")
        ranked.append(RankedResult(
            result=r,
            lexical_score=lexical[i],
            semantic_score=semantic[i],
            phrase_score=_phrase_score(query, norm_text),
            title_score=_overlap_score(query_tokens, r.book_title),
            author_score=_overlap_score(query_tokens, r.author),
            metadata_score=_metadata_score(r),
            completeness_score=min(
                1.0, len(r.text or "") / _COMPLETENESS_CHARS),
            focus_score=_focus_score(query_tokens,
                                     candidate_token_lists[i]),
            list_score=_list_score(
                r.text or "", list_topic, facet=facet,
                facet_variants=facet_variants,
                retrieved_by_facet=facet),
            provider_rank=0,  # filled below, per provider
            semantic_available=semantic_ok,
        ))
    # Provider rank = position inside that provider's own
    # returned order (the provider's ranking, before fusion).
    per_provider: dict[str, int] = {}
    for item in ranked:
        name = item.result.source_library
        per_provider[name] = per_provider.get(name, 0) + 1
        item.provider_rank = per_provider[name]
    # Base score: the calibrated weighted blend (default —
    # magnitude-preserving, see the module docstring) or RRF
    # (purely ordinal) when LIBRARY_RANK_MODE=rrf.
    mode = (settings.rank_mode or "weighted").strip().lower()
    if mode == "rrf":
        # One candidate has no ranking to fuse — RRF is
        # degenerate (span 0) — so its base is its absolute
        # relevance instead: the mean of lexical + semantic.
        # A lone off-topic passage then scores ~0, not 1.0.
        if len(ranked) == 1:
            base = [0.5 * ranked[0].lexical_score
                    + 0.5 * ranked[0].semantic_score]
        else:
            k = max(1, settings.rank_rrf_k)
            lex_ranks = _ranks([it.lexical_score for it in ranked])
            sem_ranks = _ranks([it.semantic_score for it in ranked])
            raw = [1.0 / (k + lex_ranks[i]) + 1.0 / (k + sem_ranks[i])
                   for i in range(len(ranked))]
            # Min–max over the THEORETICAL RRF range for N
            # candidates (see the module docstring): a candidate
            # last in both rankings scores 0, first in both 1.
            n = len(ranked)
            rrf_min = 2.0 / (k + n)
            rrf_max = 2.0 / (k + 1)
            span = rrf_max - rrf_min
            base = [(v - rrf_min) / span if span > 0 else 1.0
                    for v in raw]
    else:
        w_lex = max(0.0, settings.rank_lexical_weight)
        w_sem = max(0.0, settings.rank_semantic_weight)
        total = w_lex + w_sem
        if total <= 0:
            w_lex, w_sem = 0.5, 0.5
            total = 1.0
        base = [w_lex / total * item.lexical_score
                + w_sem / total * item.semantic_score
                for item in ranked]
    for item, b in zip(ranked, base):
        # The fusion weights sum to 1.00 for any tuned list
        # weight: base = 1.00 - (focus + phrase + title +
        # author + metadata + list).
        list_w = min(0.30, max(0.0, settings.list_boost_weight))
        base_w = 1.0 - (_FOCUS_WEIGHT + _PHRASE_WEIGHT
                        + _TITLE_WEIGHT + _AUTHOR_WEIGHT
                        + _METADATA_WEIGHT + list_w)
        item.fusion_score = min(1.0, (
            base_w * b
            + _FOCUS_WEIGHT * item.focus_score
            + _PHRASE_WEIGHT * item.phrase_score
            + _TITLE_WEIGHT * item.title_score
            + _AUTHOR_WEIGHT * item.author_score
            + _METADATA_WEIGHT * item.metadata_score
            + list_w * item.list_score))
        item.result.relevance_score = round(item.fusion_score, 4)
    ranked.sort(key=lambda it: (-it.fusion_score, it.provider_rank))
    ranked = ranked[:max(1, settings.rank_top_k)]
    for i, item in enumerate(ranked, start=1):
        item.rank = i
    return ranked


def is_answerable(ranked: list[RankedResult]) -> bool:
    """True when the top candidate clears the fusion bar AND
    carries real lexical or semantic signal. Metadata boosts
    alone (a well-described but off-topic passage) never
    trigger generation — the RAG layer abstains instead."""
    if not ranked:
        return False
    top = ranked[0]
    return (top.fusion_score >= MIN_FUSION_SCORE
            and (top.lexical_score > 0
                 or top.semantic_score >= MIN_SEMANTIC_SCORE))
