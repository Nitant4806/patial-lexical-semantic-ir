"""
Interactive / CLI RAG demo for Hybrid Spatial-Lexical-Semantic Retrieval.

Run:
    python scripts/demo.py --query "museums near me" --lat 40.4167 --lon -3.7038 --radius 3.0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config, data_loader, spatial  # noqa: E402
from src.bm25_retriever import BM25Retriever  # noqa: E402
from src.dense_retriever import DenseRetriever, get_dense_backend  # noqa: E402
from src.fusion import reciprocal_rank_fusion  # noqa: E402
from src.rag import RAGGenerator, check_faithfulness  # noqa: E402


def run_demo(
    query: str,
    lat: float,
    lon: float,
    radius_km: float = config.DEFAULT_RADIUS_KM,
    subset: str = "650",
    top_n: int = 8,
    rrf_k: int = config.RRF_K,
    multilingual: bool = False,
) -> dict:
    pois = data_loader.load_pois(subset)
    poi_by_id = {p["poi_id"]: p for p in pois}

    # 1. Spatial filter FIRST
    eligible = spatial.filter_by_radius(pois, lat, lon, radius_km)
    eligible_ids = [p["poi_id"] for p in eligible]
    dist_map = {p["poi_id"]: p["distance_km"] for p in eligible}

    if not eligible:
        return {
            "query": query,
            "n_eligible": 0,
            "bm25": [],
            "dense": [],
            "fused": [],
            "rag": {"answer": "No POIs found within the requested radius.", "provider": "none", "used_fallback": True},
            "faithfulness": {"faithful": True, "n_hallucinated": 0},
        }

    # 2. BM25 and Dense over eligible POIs
    bm25 = BM25Retriever(pois)
    model_name = config.MULTILINGUAL_MODEL_NAME if multilingual else config.DENSE_MODEL_NAME
    backend = get_dense_backend(config.DENSE_BACKEND, model_name=model_name)
    dense = DenseRetriever(pois, backend=backend, corpus_tag=f"subset_{subset}")

    bm25_ids = bm25.search(query, top_k=None, eligible_ids=eligible_ids)
    dense_ids = dense.search(query, top_k=None, eligible_ids=eligible_ids)
    fused_ids = reciprocal_rank_fusion([bm25_ids, dense_ids], k=rrf_k, top_k=top_n)

    def _hydrate(ids):
        out = []
        for pid in ids[:top_n]:
            p = dict(poi_by_id[pid])
            p["distance_km"] = dist_map[pid]
            out.append(p)
        return out

    fused_pois = _hydrate(fused_ids)
    rag = RAGGenerator.from_env()
    rag_out = rag.generate(query, fused_pois, max_items=top_n)
    faith = check_faithfulness(rag_out["answer"], fused_pois, [p["title"] for p in pois])

    return {
        "query": query,
        "lat": lat,
        "lon": lon,
        "radius_km": radius_km,
        "n_eligible": len(eligible),
        "bm25": _hydrate(bm25_ids),
        "dense": _hydrate(dense_ids),
        "fused": fused_pois,
        "rag": rag_out,
        "faithfulness": faith,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default="Where can I see famous art in Madrid?")
    parser.add_argument("--lat", type=float, default=config.QUERY_LAT)
    parser.add_argument("--lon", type=float, default=config.QUERY_LON)
    parser.add_argument("--radius", type=float, default=config.DEFAULT_RADIUS_KM)
    parser.add_argument("--subset", default="650")
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--rrf-k", type=int, default=config.RRF_K)
    parser.add_argument("--multilingual", action="store_true")
    args = parser.parse_args()

    res = run_demo(
        query=args.query,
        lat=args.lat,
        lon=args.lon,
        radius_km=args.radius,
        subset=args.subset,
        top_n=args.top_n,
        rrf_k=args.rrf_k,
        multilingual=args.multilingual,
    )
    print(f"Query: {res['query']}")
    print(f"Location: ({args.lat:.5f}, {args.lon:.5f}) | radius={args.radius} km | eligible={res['n_eligible']} POIs\n")
    for label, key in [("BM25 (E5)", "bm25"), ("Dense (E4)", "dense"), ("RRF Fused (E6)", "fused")]:
        print(f"--- {label} ---")
        for i, p in enumerate(res[key], start=1):
            print(f"  {i}. {p['title']} ({p['distance_km']:.2f} km, rel={p['relevance']}, price={p['price']})")
        print()
    print(f"--- RAG Answer (provider={res['rag']['provider']}, fallback={res['rag']['used_fallback']}) ---")
    print(res["rag"]["answer"])
    print(f"\nFaithfulness check: faithful={res['faithfulness']['faithful']}, hallucinated={res['faithfulness']['n_hallucinated']}")


if __name__ == "__main__":
    main()
