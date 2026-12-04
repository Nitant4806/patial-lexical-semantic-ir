"""
IR metrics and significance testing.

Metrics at cutoff 10: Precision@10, Recall@10, NDCG@10, MRR, MAP.
All are implemented directly (binary relevance) and unit-tested against a tiny
hand-computed example in ``tests/test_metrics.py``.

Queries with zero relevant documents are reported but excluded from the
macro-average of recall/NDCG/MRR/MAP (these metrics are undefined there);
precision is still stored as 0 for transparency.  The number of evaluable
queries is always reported.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from . import config


# ---------------------------------------------------------------------------
# Metric primitives
# ---------------------------------------------------------------------------
def _relevant_set(relevant) -> Set[str]:
    if isinstance(relevant, Mapping):
        return {str(k) for k, v in relevant.items() if float(v) > 0}
    return {str(x) for x in relevant}


def precision_at_k(relevant, ranked: Sequence[str], k: int = config.EVAL_CUTOFF) -> float:
    rel = _relevant_set(relevant)
    hits = sum(1 for doc in ranked[:k] if doc in rel)
    return hits / k if k > 0 else 0.0


def recall_at_k(relevant, ranked: Sequence[str], k: int = config.EVAL_CUTOFF) -> float:
    rel = _relevant_set(relevant)
    if not rel:
        return 0.0
    hits = sum(1 for doc in ranked[:k] if doc in rel)
    return hits / len(rel)


def _relevance_gains(relevant) -> Dict[str, float]:
    if isinstance(relevant, Mapping):
        return {str(k): float(v) for k, v in relevant.items() if float(v) > 0}
    return {str(x): 1.0 for x in relevant}


def dcg_at_k(relevant, ranked: Sequence[str], k: int = config.EVAL_CUTOFF) -> float:
    gains = _relevance_gains(relevant)
    dcg = 0.0
    for index, doc in enumerate(ranked[:k], start=1):
        gain = gains.get(doc, 0.0)
        if gain > 0:
            dcg += (2.0 ** gain - 1.0) / math.log2(index + 1)
    return dcg


def ndcg_at_k(relevant, ranked: Sequence[str], k: int = config.EVAL_CUTOFF) -> float:
    gains = _relevance_gains(relevant)
    if not gains:
        return 0.0
    ideal_gains = sorted(gains.values(), reverse=True)[:k]
    idcg = sum((2.0 ** g - 1.0) / math.log2(i + 1) for i, g in enumerate(ideal_gains, start=1))
    return dcg_at_k(gains, ranked, k) / idcg if idcg > 0 else 0.0


def mrr(relevant, ranked: Sequence[str]) -> float:
    rel = _relevant_set(relevant)
    for rank, doc in enumerate(ranked, start=1):
        if doc in rel:
            return 1.0 / rank
    return 0.0


def r_precision(relevant, ranked: Sequence[str]) -> float:
    """
    R-precision: precision at rank R, where R = number of relevant documents.

    Useful for queries whose answer set is much larger than the evaluation
    cutoff (e.g. Q001 has every POI relevant).  Recall@10 is then bounded by
    10/|R| and is not informative, whereas R-precision measures how well the
    top-|R| results are populated with relevant documents.
    """
    rel = _relevant_set(relevant)
    if not rel:
        return 0.0
    depth = len(rel)
    hits = sum(1 for doc in ranked[:depth] if doc in rel)
    return hits / depth


def average_precision(relevant, ranked: Sequence[str], k: Optional[int] = None) -> float:
    rel = _relevant_set(relevant)
    if not rel:
        return 0.0
    ranked = list(ranked[:k]) if k is not None else list(ranked)
    hits = 0
    precision_sum = 0.0
    for rank, doc in enumerate(ranked, start=1):
        if doc in rel:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / len(rel)


# ---------------------------------------------------------------------------
# Run-level evaluation
# ---------------------------------------------------------------------------
def evaluate_run(
    qrels: Mapping[str, Iterable[str]],
    run: Mapping[str, Sequence[str]],
    cutoff: int = config.EVAL_CUTOFF,
) -> dict:
    """Evaluate one system run against qrels; return per-query + macro metrics."""
    per_query: Dict[str, dict] = {}
    for qid, relevant in qrels.items():
        rel = _relevant_set(relevant)
        ranked = list(run.get(qid, []))
        per_query[qid] = {
            "precision@10": precision_at_k(rel, ranked, cutoff),
            "recall@10": recall_at_k(rel, ranked, cutoff),
            "ndcg@10": ndcg_at_k(rel, ranked, cutoff),
            "mrr": mrr(rel, ranked),
            "map": average_precision(rel, ranked),
            "r_precision": r_precision(rel, ranked),
            "num_relevant": len(rel),
            "num_retrieved": len(ranked),
            "evaluable": len(rel) > 0,
        }

    evaluable = [q for q, m in per_query.items() if m["evaluable"]]
    summary = {
        "n_queries": len(per_query),
        "n_evaluable": len(evaluable),
        "n_zero_relevant": len(per_query) - len(evaluable),
    }
    for metric in config.METRIC_NAMES:
        values = [per_query[q][metric] for q in evaluable]
        summary[metric] = float(np.mean(values)) if values else 0.0
    # Precision over all queries (including zero-relevant) for transparency.
    summary["precision@10_all_queries"] = float(
        np.mean([m["precision@10"] for m in per_query.values()])
    ) if per_query else 0.0
    return {"per_query": per_query, "summary": summary}


# ---------------------------------------------------------------------------
# Latency
# ---------------------------------------------------------------------------
def latency_stats(times_ms: Sequence[float]) -> dict:
    values = np.asarray([t for t in times_ms if t is not None], dtype=float)
    if values.size == 0:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0, "n": 0}
    return {
        "mean_ms": float(np.mean(values)),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "min_ms": float(np.min(values)),
        "max_ms": float(np.max(values)),
        "n": int(values.size),
    }


# ---------------------------------------------------------------------------
# Significance testing
# ---------------------------------------------------------------------------
def paired_t_test(a: Sequence[float], b: Sequence[float]) -> dict:
    """Paired t-test of a vs b (two-sided)."""
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    if a_arr.shape != b_arr.shape:
        raise ValueError("paired samples must have the same length")
    diffs = a_arr - b_arr
    n = int(diffs.size)
    if n < 2:
        return {"n": n, "mean_diff": float(diffs.mean()) if n else 0.0, "t": 0.0, "p_value": 1.0}
    if np.allclose(diffs, 0.0):
        return {"n": n, "mean_diff": 0.0, "t": 0.0, "p_value": 1.0}
    try:
        from scipy import stats

        result = stats.ttest_rel(a_arr, b_arr)
        t_stat = float(result.statistic) if np.isfinite(result.statistic) else 0.0
        p_value = float(result.pvalue) if np.isfinite(result.pvalue) else 1.0
    except Exception:
        t_stat, p_value = 0.0, 1.0
    return {"n": n, "mean_diff": float(diffs.mean()), "t": t_stat, "p_value": p_value}


def bootstrap_p_value(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 10000,
    seed: int = config.RANDOM_SEED,
) -> dict:
    """
    Paired bootstrap of mean(a - b).

    p = 2 * min(P(diff <= 0), P(diff >= 0)), clipped to [0, 1]; a percentile
    95% CI of the mean difference is also returned.
    """
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    if a_arr.shape != b_arr.shape:
        raise ValueError("paired samples must have the same length")
    diffs = a_arr - b_arr
    n = int(diffs.size)
    if n == 0:
        return {"n": 0, "mean_diff": 0.0, "p_value": 1.0, "ci95_low": 0.0, "ci95_high": 0.0}
    if np.allclose(diffs, 0.0):
        return {"n": n, "mean_diff": 0.0, "p_value": 1.0, "ci95_low": 0.0, "ci95_high": 0.0}
    rng = np.random.default_rng(seed)
    samples = rng.choice(diffs, size=(n_boot, n), replace=True)
    boot_means = samples.mean(axis=1)
    p_left = float(np.mean(boot_means <= 0.0))
    p_right = float(np.mean(boot_means >= 0.0))
    p_value = min(1.0, 2.0 * min(p_left, p_right))
    low, high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": n,
        "mean_diff": float(diffs.mean()),
        "p_value": float(p_value),
        "ci95_low": float(low),
        "ci95_high": float(high),
    }


def compare_systems(
    per_query_metrics: Mapping[str, Mapping[str, dict]],
    system_a: str,
    system_b: str,
    metric: str = "ndcg@10",
    qids: Optional[Sequence[str]] = None,
) -> dict:
    """Paired comparison of two systems on queries evaluable for both."""
    if system_a not in per_query_metrics or system_b not in per_query_metrics:
        raise KeyError("Unknown system in per_query_metrics")
    common = sorted(set(per_query_metrics[system_a]) & set(per_query_metrics[system_b]))
    if qids is not None:
        common = [q for q in common if q in set(qids)]
    common = [q for q in common if per_query_metrics[system_a][q]["evaluable"]]
    a = [per_query_metrics[system_a][q][metric] for q in common]
    b = [per_query_metrics[system_b][q][metric] for q in common]
    ttest = paired_t_test(a, b)
    boot = bootstrap_p_value(a, b)
    return {
        "system_a": system_a,
        "system_b": system_b,
        "metric": metric,
        "n": len(common),
        "mean_a": float(np.mean(a)) if a else 0.0,
        "mean_b": float(np.mean(b)) if b else 0.0,
        "mean_diff": float(np.mean(a) - np.mean(b)) if a else 0.0,
        "paired_ttest_p": ttest["p_value"],
        "bootstrap_p": boot["p_value"],
        "bootstrap_ci95_low": boot["ci95_low"],
        "bootstrap_ci95_high": boot["ci95_high"],
        "qids": common,
    }
