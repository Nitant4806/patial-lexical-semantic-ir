import pytest

from src.fusion import reciprocal_rank_fusion, rrf_scores, weighted_rrf


def test_rrf_hand_computed():
    # Two rankers, k=60.
    # a: 1/61 + 1/62 ; b: 1/62 + 1/61 ; c: 1/63
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a"]], k=60)
    assert fused == ["a", "b", "c"]  # tie broken by id after equal best rank

    scores = rrf_scores([["a", "b", "c"], ["b", "a"]], k=60)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["c"] == pytest.approx(1 / 63)


def test_rrf_k_zero_and_top_k():
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "a"]], k=0, top_k=1)
    assert fused == ["a"]
    scores = rrf_scores([["a", "b"], ["b", "a"]], k=0)
    assert scores["a"] == pytest.approx(1.5)
    assert scores["b"] == pytest.approx(1.5)


def test_weighted_rrf_prefers_weighted_ranker():
    fused = weighted_rrf([["a", "b"], ["b", "a"]], weights=[1.0, 0.0], k=60)
    assert fused == ["a", "b"]


def test_rrf_deduplicates_documents():
    fused = reciprocal_rank_fusion([["a", "a", "b"]], k=60)
    assert fused.count("a") == 1
    assert fused[0] == "a"
