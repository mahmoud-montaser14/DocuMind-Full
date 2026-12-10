"""Hybrid retrieval: dense embeddings + keyword overlap, reranked by a
combined score, with a similarity threshold that makes abstention possible.

Retrieval without a threshold cannot say "I don't know".
"""
from __future__ import annotations

from .chunking import Chunk
from .embeddings import VectorStore, tokenize

# Below this combined score, nothing was actually found -> abstain.
RELEVANCE_THRESHOLD = 0.12


def _keyword_score(query: str, text: str) -> float:
    # tokenize() is the shared tokeniser (embeddings.py): Arabic
    # letters, normalisation and Arabic + English stopwords, so the
    # keyword score sees exactly the tokens the embeddings saw.
    q_tokens = set(tokenize(query))
    if not q_tokens:
        return 0.0
    t_tokens = set(tokenize(text))
    return len(q_tokens & t_tokens) / len(q_tokens)


def retrieve(store: VectorStore, query: str, top_k: int = 5,
             doc_ids: set | None = None) -> list[dict]:
    """Return top-k chunks with combined dense + keyword scores.

    Decision 75: when `doc_ids` is given, only chunks whose
    doc_id is in the set are scored — a notebook-scoped ask
    sees exactly its own documents. An empty set scores
    nothing (the caller abstains). Decision 66-fix-2a: the
    scope filter lives in store.search, BEFORE the top-k cut —
    filtering afterwards dropped the scoped chunks whenever
    they ranked below the library's global top-10 dense hits."""
    dense = store.search(query, top_k=top_k * 2, doc_ids=doc_ids)
    for hit in dense:
        hit["keyword_score"] = _keyword_score(query, hit["text"])
        # Combined score: dense meaning + exact-term matching.
        hit["combined_score"] = 0.7 * hit["score"] + 0.3 * hit["keyword_score"]
    dense.sort(key=lambda r: r["combined_score"], reverse=True)
    return dense[:top_k]


def is_answerable(results: list[dict]) -> bool:
    return bool(results) and results[0]["combined_score"] >= RELEVANCE_THRESHOLD
