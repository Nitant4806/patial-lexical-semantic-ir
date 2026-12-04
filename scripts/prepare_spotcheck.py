"""
Prepare a 100-row random sample of pooled (query, POI) pairs for manual labeling,
and compute Cohen's kappa once `manual_grade` is filled.

Usage:
    python scripts/prepare_spotcheck.py --prepare
    python scripts/prepare_spotcheck.py --compute-kappa
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path
from typing import List

from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402


POOL_PATH = config.PROCESSED_DIR / "pooled_for_manual_labeling.csv"
SPOTCHECK_PATH = config.PROCESSED_DIR / "spotcheck_100.csv"


def prepare_sample(n: int = 100, seed: int = config.RANDOM_SEED) -> None:
    if not POOL_PATH.exists():
        raise FileNotFoundError(f"Missing {POOL_PATH}. Run scripts/build_queries.py first.")
    with POOL_PATH.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    rng = random.Random(seed)
    sample = rng.sample(rows, min(n, len(rows)))
    with SPOTCHECK_PATH.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(sample[0].keys()))
        writer.writeheader()
        writer.writerows(sample)
    print(f"Wrote {len(sample)} random pooled pairs to {SPOTCHECK_PATH}")


def compute_kappa() -> None:
    if not SPOTCHECK_PATH.exists():
        raise FileNotFoundError(f"Missing {SPOTCHECK_PATH}.")
    with SPOTCHECK_PATH.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    auto_vals: List[int] = []
    manual_vals: List[int] = []
    for r in rows:
        mg = (r.get("manual_grade") or "").strip()
        if mg == "":
            continue
        auto_vals.append(int(r["auto_grade"]))
        manual_vals.append(int(mg))

    if not manual_vals:
        print(f"No manual_grade entries filled yet in {SPOTCHECK_PATH} (0 / {len(rows)}).")
        return

    agree = sum(1 for a, m in zip(auto_vals, manual_vals) if a == m) / len(manual_vals)
    kappa_graded = cohen_kappa_score(auto_vals, manual_vals)
    auto_bin = [1 if x > 0 else 0 for x in auto_vals]
    manual_bin = [1 if x > 0 else 0 for x in manual_vals]
    agree_bin = sum(1 for a, m in zip(auto_bin, manual_bin) if a == m) / len(manual_bin)
    kappa_bin = cohen_kappa_score(auto_bin, manual_bin)

    print(f"Annotated rows: {len(manual_vals)} / {len(rows)}")
    print(f"Graded (0/1/2): agreement={agree:.4f}, Cohen's kappa={kappa_graded:.4f}")
    print(f"Binary (>0):    agreement={agree_bin:.4f}, Cohen's kappa={kappa_bin:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--compute-kappa", action="store_true")
    args = parser.parse_args()
    if args.prepare or (not args.prepare and not args.compute_kappa):
        prepare_sample()
    if args.compute_kappa:
        compute_kappa()


if __name__ == "__main__":
    main()
