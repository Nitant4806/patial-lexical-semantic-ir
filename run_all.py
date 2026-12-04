"""
Single-command end-to-end runner for the entire project pipeline.

Run:
    python run_all.py [--subsets 10,100,650,1088] [--skip-rerank]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _run(cmd: list[str], env: dict) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subsets", default="10,100,650,1088")
    parser.add_argument("--skip-multi", action="store_true")
    parser.add_argument("--skip-rerank", action="store_true")
    parser.add_argument("--offline", action="store_true", help="Set HF_HUB_OFFLINE=1")
    args = parser.parse_args()

    env = dict(os.environ)
    if args.offline:
        env["HF_HUB_OFFLINE"] = "1"

    py = sys.executable
    _run([py, "-m", "pytest", "-q"], env)
    _run([py, "scripts/inspect_data.py"], env)
    _run([py, "scripts/build_indexes.py", "--subsets", args.subsets], env)
    _run([py, "scripts/build_queries.py", "--subsets", args.subsets, "--adjudicator", "surrogate"], env)

    exp_cmd = [py, "scripts/run_experiments.py", "--subsets", args.subsets]
    if args.skip_multi:
        exp_cmd.append("--skip-multi")
    if args.skip_rerank:
        exp_cmd.append("--skip-rerank")
    _run(exp_cmd, env)

    _run([py, "scripts/make_figures.py"], env)
    _run([py, "scripts/demo.py", "--query", "Where can I see famous art in Madrid?"], env)
    print("\nPipeline finished successfully.")


if __name__ == "__main__":
    main()
