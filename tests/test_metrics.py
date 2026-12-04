import math

import pytest

from src.evaluate import (
    average_precision,
    bootstrap_p_value,
    evaluate_run,
    mrr,
    ndcg_at_k,
    paired_t_test,
    precision_at_k,
    recall_at_k,
)


def test_hand_computed_metrics_at_3():
    relevant = {"a", "c"}
    ranked = ["b", "a", "d", "c"]
    assert precision_at_k(relevant, ranked, 3) == pytest.approx(1 / 3)
    assert recall_at_k(relevant, ranked, 3) == pytest.approx(1 / 2)
    # DCG@3 = 1/log2(3); IDCG@3 = 1 + 1/log2(3)
    expected_ndcg = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(relevant, ranked, 3) == pytest.approx(expected_ndcg)
    assert mrr(relevant, ranked) == pytest.approx(1 / 2)
    # AP = (P@2 + P@4) / 2 = (0.5 + 0.5) / 2
    assert average_precision(relevant, ranked) == pytest.approx(0.5)


def test_ndcg_full_ranking():
    relevant = {"a", "c"}
    ranked = ["b", "a", "d", "c"]
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 + 1 / math.log2(3)
    assert ndcg_at_k(relevant, ranked, 10) == pytest.approx(dcg / idcg)


def test_zero_relevant_query_is_excluded_from_macro():
    qrels = {"q1": {"a", "c"}, "q2": set()}
    run = {"q1": ["b", "a", "d", "c"], "q2": ["x", "y"]}
    result = evaluate_run(qrels, run, cutoff=3)
    assert result["summary"]["n_queries"] == 2
    assert result["summary"]["n_evaluable"] == 1
    assert result["summary"]["n_zero_relevant"] == 1
    assert result["summary"]["precision@10"] == pytest.approx(1 / 3)
    assert result["per_query"]["q2"]["precision@10"] == 0.0


def test_significance_helpers():
    a = [1.0, 0.8, 0.6, 0.9]
    b = [0.5, 0.4, 0.3, 0.2]
    t = paired_t_test(a, b)
    assert t["mean_diff"] == pytest.approx(0.475)
    boot = bootstrap_p_value(a, b, n_boot=2000, seed=42)
    assert 0.0 <= boot["p_value"] <= 1.0
    assert boot["ci95_low"] <= boot["mean_diff"] <= boot["ci95_high"]
