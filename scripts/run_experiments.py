"""
Step 4: run all retrieval experiments (E1-E6, EN->ES BM25 translation,
multilingual, reranker, ablations, dev-vs-test tuning, and provenance).

Run:
    python scripts/run_experiments.py [--subsets 10,100,650,1088] [--skip-rerank]
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config, data_loader, evaluate, spatial  # noqa: E402
from src.bm25_retriever import BM25Retriever, translate_en_to_es  # noqa: E402
from src.dense_retriever import DenseRetriever, get_dense_backend  # noqa: E402
from src.fusion import reciprocal_rank_fusion  # noqa: E402
from src.reranker import CrossEncoderReranker  # noqa: E402


def build_dev_test_split(
    queries: Sequence[dict], dev_frac: float = 0.3, seed: int = config.RANDOM_SEED
) -> Tuple[set, set]:
    """Split base_ids into dev (tuning) and test sets, stratified by category."""
    rng = random.Random(seed)
    by_cat: Dict[str, List[str]] = defaultdict(list)
    seen = set()
    for q in queries:
        bid = q["base_id"]
        if bid not in seen:
            seen.add(bid)
            by_cat[q["category"]].append(bid)

    dev_bases, test_bases = set(), set()
    for cat in sorted(by_cat):
        bids = sorted(by_cat[cat])
        rng.shuffle(bids)
        n_dev = max(1, int(round(len(bids) * dev_frac))) if len(bids) > 1 else 0
        dev_bases.update(bids[:n_dev])
        test_bases.update(bids[n_dev:])
    return dev_bases, test_bases


def _load_eval_qrels(subset: str) -> Dict[str, Dict[str, int]]:
    """Load graded qrels {query_id: {poi_id: relevance_int}}."""
    path = config.PROCESSED_DIR / f"qrels_eval_{subset}.tsv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run scripts/build_queries.py first.")
    qrels: Dict[str, Dict[str, int]] = defaultdict(dict)
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            rel = int(row["relevance"])
            if rel > 0:
                qrels[row["query_id"]][row["poi_id"]] = rel
    return dict(qrels)


def _load_queries() -> List[dict]:
    path = config.PROCESSED_DIR / "queries.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run scripts/build_queries.py first.")
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class SubsetRunner:
    """Holds prebuilt BM25 and dense indexes for one POI subset."""

    def __init__(
        self,
        subset: str,
        dense_backend,
        multi_backend=None,
        reranker: Optional[CrossEncoderReranker] = None,
    ):
        self.subset = subset
        self.pois = data_loader.load_pois(subset)
        self.poi_by_id = {p["poi_id"]: p for p in self.pois}

        self.bm25 = BM25Retriever(self.pois, use_domain_stopwords=False)
        self.bm25_domain_stop = BM25Retriever(self.pois, use_domain_stopwords=True)
        self.dense = DenseRetriever(self.pois, backend=dense_backend, corpus_tag=f"subset_{subset}")
        self.multi = (
            DenseRetriever(self.pois, backend=multi_backend, corpus_tag=f"subset_{subset}")
            if multi_backend is not None
            else None
        )
        self.reranker = reranker

    def run_system(
        self,
        system: str,
        queries: Sequence[dict],
        radius_override: Optional[float] = None,
        rrf_k: int = config.RRF_K,
        rrf_weights: Tuple[float, float] = (0.5, 0.5),
        cutoff: int = config.EVAL_CUTOFF,
    ) -> Tuple[Dict[str, List[str]], Dict[str, float]]:
        run: Dict[str, List[str]] = {}
        latencies_ms: Dict[str, float] = {}

        for q in queries:
            qid = q["query_id"]
            text = q["text"]
            bm25_text = translate_en_to_es(text) if (system.endswith("_es_trans") and q.get("lang") == "en") else text
            lat, lon = q["lat"], q["lon"]
            radius = radius_override if radius_override is not None else q["radius_km"]

            t0 = time.perf_counter()

            if system in ("E2", "E3"):
                eligible_ids = None
                eligible_pois = self.pois
            else:
                eligible_pois = spatial.filter_by_radius(self.pois, lat, lon, radius)
                eligible_ids = [p["poi_id"] for p in eligible_pois]

            if system == "E1":
                ranked = spatial.rank_by_distance(eligible_pois, lat, lon)[:cutoff]
            elif system == "E2":
                ranked = self.bm25.search(text, top_k=cutoff)
            elif system == "E3":
                ranked = self.dense.search(text, top_k=cutoff)
            elif system == "E4":
                ranked = self.dense.search(text, top_k=cutoff, eligible_ids=eligible_ids)
            elif system in ("E5", "E5_es_trans"):
                ranked = self.bm25.search(bm25_text, top_k=cutoff, eligible_ids=eligible_ids)
            elif system == "E5_domain_stop":
                ranked = self.bm25_domain_stop.search(text, top_k=cutoff, eligible_ids=eligible_ids)
            elif system in ("E6", "E6_es_trans"):
                bm25_list = self.bm25.search(bm25_text, top_k=None, eligible_ids=eligible_ids)
                dense_list = self.dense.search(text, top_k=None, eligible_ids=eligible_ids)
                ranked = reciprocal_rank_fusion(
                    [bm25_list, dense_list], k=rrf_k, weights=list(rrf_weights), top_k=cutoff
                )
            elif system == "E6_domain_stop":
                bm25_list = self.bm25_domain_stop.search(text, top_k=None, eligible_ids=eligible_ids)
                dense_list = self.dense.search(text, top_k=None, eligible_ids=eligible_ids)
                ranked = reciprocal_rank_fusion(
                    [bm25_list, dense_list], k=rrf_k, weights=list(rrf_weights), top_k=cutoff
                )
            elif system == "E4_multi":
                assert self.multi is not None
                ranked = self.multi.search(text, top_k=cutoff, eligible_ids=eligible_ids)
            elif system == "E6_multi":
                assert self.multi is not None
                bm25_list = self.bm25.search(text, top_k=None, eligible_ids=eligible_ids)
                dense_list = self.multi.search(text, top_k=None, eligible_ids=eligible_ids)
                ranked = reciprocal_rank_fusion(
                    [bm25_list, dense_list], k=rrf_k, weights=list(rrf_weights), top_k=cutoff
                )
            elif system == "E4_rerank":
                assert self.reranker is not None
                cand_ids = self.dense.search(text, top_k=config.PAPER_TOPK, eligible_ids=eligible_ids)
                cand_pois = [self.poi_by_id[pid] for pid in cand_ids]
                ranked = self.reranker.rerank(text, cand_pois, top_n=cutoff)
            elif system == "E6_rerank":
                assert self.reranker is not None
                bm25_list = self.bm25.search(text, top_k=None, eligible_ids=eligible_ids)
                dense_list = self.dense.search(text, top_k=None, eligible_ids=eligible_ids)
                cand_ids = reciprocal_rank_fusion(
                    [bm25_list, dense_list], k=rrf_k, weights=list(rrf_weights), top_k=config.PAPER_TOPK
                )
                cand_pois = [self.poi_by_id[pid] for pid in cand_ids]
                ranked = self.reranker.rerank(text, cand_pois, top_n=cutoff)
            else:
                raise ValueError(f"Unknown system: {system}")

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            run[qid] = ranked
            latencies_ms[qid] = elapsed_ms

        return run, latencies_ms


def _summarize_with_latency(
    qrels: Dict[str, Dict[str, int]],
    run: Dict[str, List[str]],
    latencies_ms: Dict[str, float],
    query_ids: Optional[Sequence[str]] = None,
) -> dict:
    if query_ids is not None:
        sub_qrels = {qid: qrels.get(qid, {}) for qid in query_ids}
        sub_run = {qid: run.get(qid, []) for qid in query_ids}
        lats = [latencies_ms[qid] for qid in query_ids if qid in latencies_ms]
    else:
        sub_qrels = qrels
        sub_run = run
        lats = list(latencies_ms.values())

    ev = evaluate.evaluate_run(sub_qrels, sub_run, cutoff=config.EVAL_CUTOFF)
    summary = dict(ev["summary"])
    summary["mean_latency_ms"] = float(np.mean(lats)) if lats else 0.0
    summary["p95_latency_ms"] = float(np.percentile(lats, 95)) if lats else 0.0
    return {"summary": summary, "per_query": ev["per_query"]}


def _write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subsets", default="10,100,650,1088")
    parser.add_argument("--skip-multi", action="store_true")
    parser.add_argument("--skip-rerank", action="store_true")
    args = parser.parse_args()

    config.set_seed()
    subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
    queries = _load_queries()
    all_qids = [q["query_id"] for q in queries]
    dev_bases, test_bases = build_dev_test_split(queries)
    dev_qids = [q["query_id"] for q in queries if q["base_id"] in dev_bases]
    test_qids = [q["query_id"] for q in queries if q["base_id"] in test_bases]
    dev_queries = [q for q in queries if q["base_id"] in dev_bases]
    test_queries = [q for q in queries if q["base_id"] in test_bases]

    split_manifest = {
        "seed": config.RANDOM_SEED,
        "dev_base_ids": sorted(dev_bases),
        "test_base_ids": sorted(test_bases),
        "n_dev_queries": len(dev_qids),
        "n_test_queries": len(test_qids),
    }
    (config.RESULTS_DIR / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2), encoding="utf-8"
    )

    print(f"Loaded {len(queries)} queries (dev={len(dev_qids)}, test={len(test_qids)})")
    dense_backend = get_dense_backend(config.DENSE_BACKEND, model_name=config.DENSE_MODEL_NAME)

    multi_backend = None
    if not args.skip_multi:
        try:
            multi_backend = get_dense_backend("sentence_transformers", model_name=config.MULTILINGUAL_MODEL_NAME)
        except Exception as exc:
            print(f"[warn] Multilingual backend unavailable ({exc}); skipping multilingual runs.")

    reranker = None
    if not args.skip_rerank:
        try:
            reranker = CrossEncoderReranker(config.RERANKER_MODEL_NAME, allow_unavailable=True)
            if not reranker.available:
                reranker = None
        except Exception:
            reranker = None

    labeling_report_path = config.RESULTS_DIR / "query_labeling_report.json"
    labeling_meta = json.loads(labeling_report_path.read_text(encoding="utf-8")) if labeling_report_path.exists() else {}

    provenance = {
        "dense_model": config.DENSE_MODEL_NAME,
        "dense_backend": dense_backend.name,
        "allow_fallback": config.ALLOW_FALLBACK,
        "fallback_used": bool(getattr(dense_backend, "is_fallback", False)),
        "multilingual_model": config.MULTILINGUAL_MODEL_NAME if multi_backend is not None else None,
        "reranker_model": config.RERANKER_MODEL_NAME if reranker is not None else None,
        "adjudicator": labeling_meta.get("adjudicator", "independent_lexicon"),
        "llm_assisted": bool(labeling_meta.get("llm_assisted", False)),
        "circular_dense_used": bool(labeling_meta.get("circular_dense_used", False)),
        "random_seed": config.RANDOM_SEED,
    }
    (config.RESULTS_DIR / "experiment_provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )

    # 1. Tune RRF k and weights ONLY on dev split of subset 650
    tune_subset = "650" if "650" in subsets else subsets[0]
    tune_runner = SubsetRunner(tune_subset, dense_backend, multi_backend, reranker)
    tune_qrels = _load_eval_qrels(tune_subset)

    print(f"\n--- Tuning RRF k & weights on dev split ({len(dev_qids)} queries, subset={tune_subset}) ---")
    k_ablation_rows = []
    best_k, best_k_ndcg = config.RRF_K, -1.0
    for k_val in config.RRF_K_GRID:
        for split_name, q_list, qid_list in [("dev", dev_queries, dev_qids), ("test", test_queries, test_qids), ("all", queries, all_qids)]:
            run, lats = tune_runner.run_system("E6", q_list, rrf_k=k_val, rrf_weights=(0.5, 0.5))
            res = _summarize_with_latency(tune_qrels, run, lats, qid_list)
            s = res["summary"]
            k_ablation_rows.append({"subset": tune_subset, "split": split_name, "rrf_k": k_val, **s})
            if split_name == "dev" and s["ndcg@10"] > best_k_ndcg:
                best_k_ndcg = s["ndcg@10"]
                best_k = k_val
    _write_csv(config.RESULTS_DIR / "ablations_rrf_k.csv", k_ablation_rows)

    w_ablation_rows = []
    best_w, best_w_ndcg = (0.5, 0.5), -1.0
    for w_bm25, w_dense in config.RRF_WEIGHT_GRID:
        for split_name, q_list, qid_list in [("dev", dev_queries, dev_qids), ("test", test_queries, test_qids), ("all", queries, all_qids)]:
            run, lats = tune_runner.run_system("E6", q_list, rrf_k=best_k, rrf_weights=(w_bm25, w_dense))
            res = _summarize_with_latency(tune_qrels, run, lats, qid_list)
            s = res["summary"]
            w_ablation_rows.append({
                "subset": tune_subset, "split": split_name, "rrf_k": best_k,
                "w_bm25": w_bm25, "w_dense": w_dense, **s,
            })
            if split_name == "dev" and s["ndcg@10"] > best_w_ndcg:
                best_w_ndcg = s["ndcg@10"]
                best_w = (w_bm25, w_dense)
    _write_csv(config.RESULTS_DIR / "ablations_rrf_weights.csv", w_ablation_rows)
    print(f"Dev-tuned E6: k={best_k}, weights={best_w} (dev NDCG@10={best_w_ndcg:.4f})")

    # Domain stopword ablation tested strictly on dev split
    dom_rows = []
    for sys_name in ["E5", "E5_domain_stop", "E6", "E6_domain_stop"]:
        run, lats = tune_runner.run_system(sys_name, dev_queries, rrf_k=config.RRF_K, rrf_weights=(0.5, 0.5))
        res = _summarize_with_latency(tune_qrels, run, lats, dev_qids)
        dom_rows.append({"subset": tune_subset, "split": "dev", "system": sys_name, **res["summary"]})
    _write_csv(config.RESULTS_DIR / "domain_stopword_dev_ablation.csv", dom_rows)

    # 2. Radius ablation on subset 650
    radius_rows = []
    for rad in config.RADIUS_GRID:
        for sys_name in ["E1", "E4", "E5", "E6"]:
            run, lats = tune_runner.run_system(sys_name, queries, radius_override=rad, rrf_k=config.RRF_K, rrf_weights=(0.5, 0.5))
            res = _summarize_with_latency(tune_qrels, run, lats, all_qids)
            radius_rows.append({"subset": tune_subset, "radius_km": rad, "system": sys_name, **res["summary"]})
    _write_csv(config.RESULTS_DIR / "ablations_radius.csv", radius_rows)

    # 3. Main runs across all subsets
    systems = ["E1", "E2", "E3", "E4", "E5", "E6", "E5_es_trans", "E6_es_trans"]
    if multi_backend is not None:
        systems += ["E4_multi", "E6_multi"]
    if reranker is not None:
        systems += ["E4_rerank", "E6_rerank"]

    main_rows = []
    dev_test_rows = []
    subset10_rows = []
    cat_rows = []
    lang_rows = []
    regime_rows = []
    paper12_rows = []
    sig_results = {}
    error_analysis = {}

    for subset in subsets:
        print(f"\n=== Running experiments on subset={subset} ===")
        runner = tune_runner if subset == tune_subset else SubsetRunner(subset, dense_backend, multi_backend, reranker)
        qrels = tune_qrels if subset == tune_subset else _load_eval_qrels(subset)

        runs_by_sys: Dict[str, Dict[str, List[str]]] = {}
        lats_by_sys: Dict[str, Dict[str, float]] = {}
        per_q_by_sys: Dict[str, dict] = {}

        for sys_name in systems:
            run, lats = runner.run_system(sys_name, queries, rrf_k=config.RRF_K, rrf_weights=(0.5, 0.5))
            runs_by_sys[sys_name] = run
            lats_by_sys[sys_name] = lats

            for split_name, qid_list in [("all", all_qids), ("test", test_qids), ("dev", dev_qids)]:
                res = _summarize_with_latency(qrels, run, lats, qid_list)
                if split_name == "all":
                    per_q_by_sys[sys_name] = res["per_query"]
                row = {
                    "subset": subset,
                    "split": split_name,
                    "system": sys_name,
                    "dense_model": config.MULTILINGUAL_MODEL_NAME if "multi" in sys_name else config.DENSE_MODEL_NAME,
                    "fallback_used": provenance["fallback_used"],
                    **res["summary"],
                }
                main_rows.append(row)
                if split_name in ("dev", "test") and sys_name in ("E4", "E5", "E6"):
                    dev_test_rows.append(row)
                if subset == "10" and split_name == "all":
                    subset10_rows.append({
                        "subset": "10",
                        "system": sys_name,
                        "n_evaluable": res["summary"]["n_evaluable"],
                        "ndcg@10": res["summary"]["ndcg@10"],
                        "mrr": res["summary"]["mrr"],
                        "map": res["summary"]["map"],
                        "mean_latency_ms": res["summary"]["mean_latency_ms"],
                        "p95_latency_ms": res["summary"]["p95_latency_ms"],
                    })
                if split_name == "all":
                    s = res["summary"]
                    print(
                        f"  {sys_name:<12} | P@10={s['precision@10']:.4f} R@10={s['recall@10']:.4f} "
                        f"NDCG@10={s['ndcg@10']:.4f} MRR={s['mrr']:.4f} MAP={s['map']:.4f} "
                        f"| lat={s['mean_latency_ms']:.2f}ms"
                    )

        # Tuned E6 (tuned on dev, evaluated on test & dev)
        run_t, lats_t = runner.run_system("E6", queries, rrf_k=best_k, rrf_weights=best_w)
        for split_name, qid_list in [("test", test_qids), ("dev", dev_qids)]:
            res_t = _summarize_with_latency(qrels, run_t, lats_t, qid_list)
            t_row = {
                "subset": subset,
                "split": split_name,
                "system": f"E6_tuned(k={best_k},w={best_w[0]}/{best_w[1]})",
                "dense_model": config.DENSE_MODEL_NAME,
                "fallback_used": provenance["fallback_used"],
                **res_t["summary"],
            }
            main_rows.append(t_row)
            dev_test_rows.append(t_row)

        if subset in ("100", "650", "1088"):
            # Per category
            for cat in sorted({q["category"] for q in queries}):
                cat_qids = [q["query_id"] for q in queries if q["category"] == cat]
                for sys_name in systems:
                    res = _summarize_with_latency(qrels, runs_by_sys[sys_name], lats_by_sys[sys_name], cat_qids)
                    cat_rows.append({"subset": subset, "category": cat, "system": sys_name, **res["summary"]})

            # Per language
            for lang in ("en", "es"):
                lang_qids = [q["query_id"] for q in queries if q["lang"] == lang]
                for sys_name in systems:
                    res = _summarize_with_latency(qrels, runs_by_sys[sys_name], lats_by_sys[sys_name], lang_qids)
                    lang_rows.append({"subset": subset, "lang": lang, "system": sys_name, **res["summary"]})

            # Spatial-constrained (1 & 3 km) vs Whole-region (10 km)
            tight_qids = [q["query_id"] for q in queries if q["radius_km"] <= 3.0]
            wide_qids = [q["query_id"] for q in queries if q["radius_km"] >= 10.0]
            for reg_name, reg_qids in [("spatial_constrained_1_3km", tight_qids), ("whole_region_10km", wide_qids)]:
                for sys_name in systems:
                    res = _summarize_with_latency(qrels, runs_by_sys[sys_name], lats_by_sys[sys_name], reg_qids)
                    regime_rows.append({"subset": subset, "regime": reg_name, "system": sys_name, **res["summary"]})

            # Paper12 separate report (including R-precision for large-answer queries)
            paper_qids = [q["query_id"] for q in queries if q["group"] == "paper12"]
            for sys_name in systems:
                res = _summarize_with_latency(qrels, runs_by_sys[sys_name], lats_by_sys[sys_name], paper_qids)
                paper12_rows.append({"subset": subset, "system": sys_name, **res["summary"]})

        # Significance tests (E6 vs E4, E6 vs E5)
        evaluable_qids = [qid for qid in all_qids if qrels.get(qid)]
        sig_results[subset] = {"provenance": provenance}
        for baseline in ("E4", "E5"):
            sig_results[subset][f"E6_vs_{baseline}"] = {}
            for metric in ("precision@10", "recall@10", "ndcg@10", "mrr", "map"):
                vals_e6 = [per_q_by_sys["E6"][qid][metric] for qid in evaluable_qids]
                vals_base = [per_q_by_sys[baseline][qid][metric] for qid in evaluable_qids]
                sig_results[subset][f"E6_vs_{baseline}"][metric] = {
                    "paired_t": evaluate.paired_t_test(vals_e6, vals_base),
                    "bootstrap": evaluate.bootstrap_p_value(vals_e6, vals_base, n_boot=5000, seed=config.RANDOM_SEED),
                }

        # Error analysis on subset 650 (explicitly include famous-art query X_PA01_en)
        if subset == tune_subset:
            diffs = []
            for q in queries:
                qid = q["query_id"]
                if not qrels.get(qid):
                    continue
                d_ndcg = per_q_by_sys["E6"][qid]["ndcg@10"] - per_q_by_sys["E4"][qid]["ndcg@10"]
                rel_map = qrels[qid]
                def _fmt(pid):
                    p = runner.poi_by_id.get(pid, {})
                    return {"poi_id": pid, "title": p.get("title", ""), "grade": rel_map.get(pid, 0)}
                entry = {
                    "query_id": qid,
                    "lang": q["lang"],
                    "category": q["category"],
                    "text": q["text"],
                    "ndcg_E4": per_q_by_sys["E4"][qid]["ndcg@10"],
                    "ndcg_E5": per_q_by_sys["E5"][qid]["ndcg@10"],
                    "ndcg_E6": per_q_by_sys["E6"][qid]["ndcg@10"],
                    "diff_ndcg": d_ndcg,
                    "E4_top5": [_fmt(pid) for pid in runs_by_sys["E4"][qid][:5]],
                    "E5_top5": [_fmt(pid) for pid in runs_by_sys["E5"][qid][:5]],
                    "E6_top5": [_fmt(pid) for pid in runs_by_sys["E6"][qid][:5]],
                }
                diffs.append(entry)

            wins = sorted([d for d in diffs if d["diff_ndcg"] > 1e-6], key=lambda x: -x["diff_ndcg"])[:10]
            losses = sorted([d for d in diffs if d["diff_ndcg"] < -1e-6], key=lambda x: x["diff_ndcg"])[:10]
            famous_art = next((d for d in diffs if d["query_id"] == "X_PA01_en"), None)
            if famous_art and all(x["query_id"] != "X_PA01_en" for x in losses):
                losses = [famous_art] + losses[:9]
            error_analysis = {
                "subset": subset,
                "provenance": provenance,
                "wins_E6_over_E4": wins,
                "losses_E6_vs_E4": losses,
            }

    _write_csv(config.RESULTS_DIR / "main_results.csv", main_rows)
    (config.RESULTS_DIR / "main_results.json").write_text(
        json.dumps({"provenance": provenance, "results": main_rows}, indent=2), encoding="utf-8"
    )
    _write_csv(config.RESULTS_DIR / "dev_vs_test_tuning.csv", dev_test_rows)
    _write_csv(config.RESULTS_DIR / "subset10_summary.csv", subset10_rows)
    _write_csv(config.RESULTS_DIR / "per_category_results.csv", cat_rows)
    _write_csv(config.RESULTS_DIR / "per_language_results.csv", lang_rows)
    _write_csv(config.RESULTS_DIR / "spatial_regime_results.csv", regime_rows)
    _write_csv(config.RESULTS_DIR / "paper12_results.csv", paper12_rows)
    (config.RESULTS_DIR / "significance_tests.json").write_text(json.dumps(sig_results, indent=2), encoding="utf-8")
    (config.RESULTS_DIR / "error_analysis.json").write_text(
        json.dumps(error_analysis, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nAll experiment results saved to {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
