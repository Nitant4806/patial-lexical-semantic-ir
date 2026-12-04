"""
Step 2: build (and cache) the BM25 and dense indexes.

Run:
    python scripts/build_indexes.py [--subsets 10,100,650,1088] [--radius 10] [--force]

Index building is a one-time cost.  It is reported separately from per-query
retrieval latency.  Dense embeddings are cached under data/processed/embeddings.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config, data_loader, spatial  # noqa: E402
from src.bm25_retriever import BM25Retriever  # noqa: E402
from src.dense_retriever import DenseRetriever, get_dense_backend  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subsets", default="10,100,650,1088")
    parser.add_argument("--radius", type=float, default=config.MAIN_RADIUS_KM)
    parser.add_argument("--force", action="store_true", help="rebuild dense caches")
    args = parser.parse_args()

    config.set_seed()
    subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
    location = data_loader.query_location()
    lat, lon = location["lat"], location["lon"]

    print(f"Loading dense backend: {config.DENSE_BACKEND}")
    backend = get_dense_backend(config.DENSE_BACKEND)
    print(f"Backend: {backend.name}")

    full_pois = data_loader.load_pois(config.FULL_NAME)

    # Full (non-spatial) indexes are shared by E2/E3 across all region subsets.
    start = time.perf_counter()
    bm25_full = BM25Retriever(full_pois)
    bm25_full_time = time.perf_counter() - start
    print(f"BM25 full ({len(full_pois)} docs): {bm25_full_time * 1000:.1f} ms")

    dense_full = DenseRetriever(
        full_pois,
        backend=backend,
        corpus_tag=f"full_{config.FULL_NAME}",
        force_rebuild=args.force,
    )
    print(
        f"Dense full ({len(full_pois)} docs): cache_hit={dense_full.cache_hit} "
        f"build={dense_full.build_time_s:.2f}s dim={dense_full.embeddings.shape[1]}"
    )

    report = {
        "dense_backend": backend.name,
        "dense_model": config.DENSE_MODEL_NAME,
        "radius_km": args.radius,
        "query_location": location,
        "full": {
            "n_docs": len(full_pois),
            "bm25_build_ms": bm25_full_time * 1000,
            "dense_cache_hit": dense_full.cache_hit,
            "dense_build_s": dense_full.build_time_s,
            "dense_dim": int(dense_full.embeddings.shape[1]),
        },
        "regions": {},
    }

    for subset in subsets:
        pois = data_loader.load_pois(subset)
        eligible = spatial.filter_by_radius(pois, lat, lon, args.radius)
        start = time.perf_counter()
        bm25_region = BM25Retriever(pois)
        bm25_time = time.perf_counter() - start
        dense_region = DenseRetriever(
            pois,
            backend=backend,
            corpus_tag=f"subset_{subset}",
            force_rebuild=args.force,
        )
        report["regions"][subset] = {
            "n_pois": len(pois),
            "n_eligible_at_radius": len(eligible),
            "bm25_build_ms": bm25_time * 1000,
            "dense_cache_hit": dense_region.cache_hit,
            "dense_build_s": dense_region.build_time_s,
            "dense_dim": int(dense_region.embeddings.shape[1]),
        }
        print(
            f"Region {subset}: corpus={len(pois)} eligible@r={len(eligible)} | "
            f"BM25 {bm25_time * 1000:.1f} ms | dense cache_hit={dense_region.cache_hit} "
            f"build={dense_region.build_time_s:.2f}s"
        )
        # Touch the indexes once so a broken cache is detected here, not mid-run.
        eligible_ids = [p["poi_id"] for p in eligible]
        assert bm25_region.search("Museo del Prado", top_k=1, eligible_ids=eligible_ids) or len(eligible) == 0
        assert dense_region.search("Museo del Prado", top_k=1, eligible_ids=eligible_ids) or len(eligible) == 0

    out = config.RESULTS_DIR / "index_build.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
