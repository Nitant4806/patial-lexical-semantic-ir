"""
Final test-split checks (subset=650, frozen split_manifest.json):
1. results/significance.csv (paired t-test + 95% bootstrap CI on NDCG@10, test split)
2. results/per_language_results_test.csv (test split only)
3. results/per_category_results_test.csv (test split only)
4. results/domain_stopword_test_eval.csv (test split evaluated once, no re-tuning)
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_experiments import (  # noqa: E402
    SubsetRunner,
    _load_eval_qrels,
    _load_queries,
    _summarize_with_latency,
    _write_csv,
)
from src import config, evaluate  # noqa: E402
from src.dense_retriever import get_dense_backend  # noqa: E402
from src.reranker import CrossEncoderReranker  # noqa: E402


def main() -> None:
    config.set_seed()
    subset = "650"
    queries = _load_queries()
    qrels = _load_eval_qrels(subset)
    manifest = json.loads((config.RESULTS_DIR / "split_manifest.json").read_text(encoding="utf-8"))
    test_bases = set(manifest["test_base_ids"])
    test_queries = [q for q in queries if q["base_id"] in test_bases]
    test_qids = [q["query_id"] for q in test_queries]

    dense_backend = get_dense_backend(config.DENSE_BACKEND, model_name=config.DENSE_MODEL_NAME)
    multi_backend = get_dense_backend("sentence_transformers", model_name=config.MULTILINGUAL_MODEL_NAME)
    reranker = CrossEncoderReranker(config.RERANKER_MODEL_NAME, allow_unavailable=True)
    runner = SubsetRunner(subset, dense_backend, multi_backend, reranker if reranker.available else None)

    systems = [
        "E2", "E3", "E4", "E5", "E6",
        "E5_es_trans", "E6_es_trans",
        "E4_multi", "E6_multi",
        "E5_domain_stop", "E6_domain_stop",
    ]
    if reranker.available:
        systems.append("E4_rerank")

    runs: Dict[str, Dict[str, List[str]]] = {}
    lats: Dict[str, Dict[str, float]] = {}
    per_q: Dict[str, dict] = {}

    for sys_name in systems:
        r, l = runner.run_system(sys_name, test_queries, rrf_k=config.RRF_K, rrf_weights=(0.5, 0.5))
        runs[sys_name] = r
        lats[sys_name] = l
        per_q[sys_name] = _summarize_with_latency(qrels, r, l, test_qids)["per_query"]

    # Dev-tuned E6 (k=10, w=(0.3, 0.7)) evaluated on test split
    r_t, l_t = runner.run_system("E6", test_queries, rrf_k=10, rrf_weights=(0.3, 0.7))
    runs["E6_tuned"] = r_t
    lats["E6_tuned"] = l_t
    per_q["E6_tuned"] = _summarize_with_latency(qrels, r_t, l_t, test_qids)["per_query"]

    # Also run E3 and E4 on all 20 tight-radius (1-3 km) queries
    tight_queries = [q for q in queries if q["radius_km"] <= 3.0]
    tight_qids = [q["query_id"] for q in tight_queries]
    tight_test_qids = [q["query_id"] for q in test_queries if q["radius_km"] <= 3.0]
    r_e3_tight, l_e3_tight = runner.run_system("E3", tight_queries)
    r_e4_tight, l_e4_tight = runner.run_system("E4", tight_queries)
    pq_e3_tight = _summarize_with_latency(qrels, r_e3_tight, l_e3_tight, tight_qids)["per_query"]
    pq_e4_tight = _summarize_with_latency(qrels, r_e4_tight, l_e4_tight, tight_qids)["per_query"]

    # 1. results/significance.csv
    sig_rows = []
    def _add_sig(comp: str, slice_name: str, qids: List[str], pq_a: dict, pq_b: dict):
        vals_a = [pq_a[qid]["ndcg@10"] for qid in qids if qrels.get(qid)]
        vals_b = [pq_b[qid]["ndcg@10"] for qid in qids if qrels.get(qid)]
        t_res = evaluate.paired_t_test(vals_a, vals_b)
        b_res = evaluate.bootstrap_p_value(vals_a, vals_b, n_boot=5000, seed=config.RANDOM_SEED)
        sig_rows.append({
            "comparison": comp,
            "subset": subset,
            "slice": slice_name,
            "metric": "ndcg@10",
            "n": t_res["n"],
            "mean_diff": round(t_res["mean_diff"], 4),
            "ci95_low": round(b_res["ci95_low"], 4),
            "ci95_high": round(b_res["ci95_high"], 4),
            "t_stat": round(t_res["t"], 4),
            "t_p_value": t_res["p_value"],
            "bootstrap_p_value": b_res["p_value"],
        })

    _add_sig("E6 vs E4", "test", test_qids, per_q["E6"], per_q["E4"])
    _add_sig("E6_tuned vs E4", "test", test_qids, per_q["E6_tuned"], per_q["E4"])
    _add_sig("E5_es_trans vs E5", "test", test_qids, per_q["E5_es_trans"], per_q["E5"])
    _add_sig("E4 vs E3", "spatial_1_3km_test", tight_test_qids, per_q["E4"], per_q["E3"])
    _add_sig("E4 vs E3", "spatial_1_3km_all", tight_qids, pq_e4_tight, pq_e3_tight)
    if "E4_rerank" in per_q:
        _add_sig("E4_rerank vs E4", "test", test_qids, per_q["E4_rerank"], per_q["E4"])
    _add_sig("E4_multi vs E4", "test_all", test_qids, per_q["E4_multi"], per_q["E4"])
    _add_sig("E4_multi vs E4", "test_en", [q["query_id"] for q in test_queries if q["lang"] == "en"], per_q["E4_multi"], per_q["E4"])
    _add_sig("E4_multi vs E4", "test_es", [q["query_id"] for q in test_queries if q["lang"] == "es"], per_q["E4_multi"], per_q["E4"])
    _write_csv(config.RESULTS_DIR / "significance.csv", sig_rows)

    # 2. per_language_results_test.csv
    report_systems = ["E2", "E3", "E4", "E5", "E6", "E5_es_trans", "E6_es_trans", "E4_multi", "E6_multi"]
    lang_rows = []
    for lang in ("en", "es"):
        qids = [q["query_id"] for q in test_queries if q["lang"] == lang]
        for sys_name in report_systems:
            s = _summarize_with_latency(qrels, runs[sys_name], lats[sys_name], qids)["summary"]
            lang_rows.append({"subset": subset, "split": "test", "lang": lang, "system": sys_name, **s})
    _write_csv(config.RESULTS_DIR / "per_language_results_test.csv", lang_rows)

    # 3. per_category_results_test.csv
    cat_rows = []
    for cat in sorted({q["category"] for q in test_queries}):
        qids = [q["query_id"] for q in test_queries if q["category"] == cat]
        for sys_name in report_systems:
            s = _summarize_with_latency(qrels, runs[sys_name], lats[sys_name], qids)["summary"]
            cat_rows.append({"subset": subset, "split": "test", "category": cat, "system": sys_name, **s})
    _write_csv(config.RESULTS_DIR / "per_category_results_test.csv", cat_rows)

    # 4. domain_stopword_test_eval.csv
    dom_rows = []
    for sys_name in ["E5", "E5_domain_stop", "E6", "E6_domain_stop"]:
        s = _summarize_with_latency(qrels, runs[sys_name], lats[sys_name], test_qids)["summary"]
        dom_rows.append({"subset": subset, "split": "test", "system": sys_name, **s})
    _write_csv(config.RESULTS_DIR / "domain_stopword_test_eval.csv", dom_rows)

    print("Saved significance.csv, per_language_results_test.csv, per_category_results_test.csv, domain_stopword_test_eval.csv")


if __name__ == "__main__":
    main()
