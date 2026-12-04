"""
Step 3: build the bilingual evaluation query set and its relevance labels.

Run:
    python scripts/build_queries.py --subsets 10,100,650,1088

Labels:
    * paper12        -> released official ground truth
    * attribute      -> exact field predicates (no pooling)
    * named entity   -> named POI / exact title variants
    * category/paraphrase/spatial -> pooled top-20 of E2-E6, judged by a local
      LLM when available, else a documented deterministic surrogate.

Outputs:
    data/processed/queries.jsonl
    data/processed/qrels.tsv                 (650 reference)
    data/processed/qrels_eval_<subset>.tsv
    data/processed/eval_query_locations.json
    data/processed/spotcheck_sample.csv       (20% manual-review sample)
    results/query_labeling_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.adjudicator import get_adjudicator  # noqa: E402
from src.query_builder import CONCEPTS, build_queries  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subsets", default="10,100,650,1088")
    parser.add_argument(
        "--adjudicator",
        default=config.ADJUDICATOR,
        choices=["auto", "ollama", "hf", "surrogate", "none"],
        help="Label judge. 'auto' tries Ollama then a local HF model.",
    )
    parser.add_argument("--top-n", type=int, default=10, help="Pooling depth per system")
    parser.add_argument(
        "--no-surrogate",
        action="store_true",
        help="Fail instead of using the deterministic surrogate when no LLM is available.",
    )
    args = parser.parse_args()

    subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
    config.set_seed()

    print(f"Adjudicator: {args.adjudicator} (surrogate allowed: {not args.no_surrogate})")
    adjudicator = get_adjudicator(
        args.adjudicator,
        concept_terms=CONCEPTS,
        allow_surrogate=not args.no_surrogate,
    )
    print(f"Using: {adjudicator.name} | llm_assisted={adjudicator.llm_assisted}")

    result = build_queries(
        subsets=subsets,
        adjudicator=adjudicator,
        top_n=args.top_n,
        write=True,
    )

    report = result["report"]
    print(
        f"\nBuilt {report['n_base_queries']} base queries -> "
        f"{report['n_evaluated_queries']} bilingual evaluation queries"
    )
    for subset, info in report["subsets"].items():
        print(
            f"  subset {subset:>4}: {info['n_queries']} queries | "
            f"relevant={info['n_relevant_total']} | zero-relevant={info['n_zero_relevant']} | "
            f"{info['label_source']}"
        )
    print(f"\nSaved queries/qrels under {config.PROCESSED_DIR}")
    print(f"Saved labelling report to {config.RESULTS_DIR / 'query_labeling_report.json'}")


if __name__ == "__main__":
    main()
