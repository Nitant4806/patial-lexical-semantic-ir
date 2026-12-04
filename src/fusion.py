"""
Rank fusion with Reciprocal Rank Fusion (RRF).

    RRF(d) = sum_r  weight_r / (k + rank_r(d))

Ranks start at 1.  ``k`` is configurable (default 60).  Ties are broken by the
best (smallest) rank observed for the document, then by document id, so the
output is deterministic and reproducible.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    k: int = 60,
    weights: Optional[Sequence[float]] = None,
    top_k: Optional[int] = None,
) -> List[str]:
    """
    Fuse several ranked id lists into one ranked list.

    Parameters
    ----------
    ranked_lists : list of ranked id lists (best first)
    k : RRF smoothing constant (default 60)
    weights : optional per-ranker weights (default equal weights)
    top_k : optional truncation of the fused list
    """
    if k < 0:
        raise ValueError("RRF k must be >= 0")
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("weights and ranked_lists must have the same length")

    scores: Dict[str, float] = defaultdict(float)
    best_rank: Dict[str, int] = {}
    for weight, ids in zip(weights, ranked_lists):
        for rank, doc_id in enumerate(ids, start=1):
            scores[doc_id] += float(weight) / (k + rank)
            if doc_id not in best_rank or rank < best_rank[doc_id]:
                best_rank[doc_id] = rank

    ordered = sorted(scores.keys(), key=lambda d: (-scores[d], best_rank[d], d))
    return ordered[:top_k] if top_k is not None else ordered


def weighted_rrf(
    ranked_lists: Sequence[Sequence[str]],
    weights: Sequence[float],
    k: int = 60,
    top_k: Optional[int] = None,
) -> List[str]:
    """Convenience wrapper for weighted RRF."""
    return reciprocal_rank_fusion(ranked_lists, k=k, weights=weights, top_k=top_k)


def rrf_scores(
    ranked_lists: Sequence[Sequence[str]],
    k: int = 60,
    weights: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """Return the RRF score of every document (useful for inspection)."""
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    scores: Dict[str, float] = defaultdict(float)
    for weight, ids in zip(weights, ranked_lists):
        for rank, doc_id in enumerate(ids, start=1):
            scores[doc_id] += float(weight) / (k + rank)
    return dict(scores)
