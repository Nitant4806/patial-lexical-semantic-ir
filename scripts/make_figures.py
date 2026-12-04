"""
Step 5: generate publication-ready PNG figures from results/*.csv.

Run:
    python scripts/make_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
})


def plot_systems_comparison(main_df: pd.DataFrame) -> None:
    df = main_df[(main_df["subset"].astype(str) == "650") & (main_df["split"] == "all")].copy()
    order = [s for s in ["E1", "E2", "E3", "E4", "E5", "E6", "E4_multi", "E6_multi"] if s in set(df["system"])]
    df = df.set_index("system").loc[order].reset_index()

    metrics = ["precision@10", "recall@10", "ndcg@10", "mrr", "map"]
    labels = ["P@10", "R@10", "NDCG@10", "MRR", "MAP"]

    x = np.arange(len(order))
    width = 0.15
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, (m, lbl) in enumerate(zip(metrics, labels)):
        ax.bar(x + (i - 2) * width, df[m], width, label=lbl)

    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Retrieval Quality Across Systems (Madrid POIs, n=650)")
    ax.legend(ncol=5, loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "systems_comparison_650.png")
    plt.close(fig)


def plot_per_category(cat_df: pd.DataFrame) -> None:
    df = cat_df[(cat_df["subset"].astype(str) == "650") & (cat_df["system"].isin(["E4", "E5", "E6", "E6_multi"]))].copy()
    cats = sorted(df["category"].unique())
    systems = [s for s in ["E4", "E5", "E6", "E6_multi"] if s in set(df["system"])]

    x = np.arange(len(cats))
    width = 0.19
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    for i, sys_name in enumerate(systems):
        sub = df[df["system"] == sys_name].set_index("category").reindex(cats)
        ax.bar(x + (i - (len(systems) - 1) / 2) * width, sub["ndcg@10"], width, label=sys_name)

    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("NDCG@10")
    ax.set_title("Per-Category NDCG@10 on Madrid POIs (n=650)")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "per_category_ndcg_650.png")
    plt.close(fig)


def plot_subset_scaling(main_df: pd.DataFrame) -> None:
    df = main_df[(main_df["split"] == "all") & (main_df["system"].isin(["E4", "E5", "E6", "E6_multi"]))].copy()
    df["subset_int"] = df["subset"].astype(int)
    df = df.sort_values("subset_int")
    subsets = sorted(df["subset_int"].unique())
    systems = [s for s in ["E4", "E5", "E6", "E6_multi"] if s in set(df["system"])]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharex=True)
    for sys_name in systems:
        sub = df[df["system"] == sys_name]
        axes[0].plot(sub["subset_int"].astype(str), sub["ndcg@10"], marker="o", label=sys_name)
        axes[1].plot(sub["subset_int"].astype(str), sub["recall@10"], marker="s", label=sys_name)

    axes[0].set_title("NDCG@10 vs Collection Size")
    axes[0].set_xlabel("Collection Size (# POIs)")
    axes[0].set_ylabel("NDCG@10")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(frameon=True)

    axes[1].set_title("Recall@10 vs Collection Size")
    axes[1].set_xlabel("Collection Size (# POIs)")
    axes[1].set_ylabel("Recall@10")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(frameon=True)

    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "subset_scaling.png")
    plt.close(fig)


def plot_ablations(k_df: pd.DataFrame, rad_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    for split_name, marker in [("dev", "o"), ("test", "s")]:
        sub = k_df[k_df["split"] == split_name].sort_values("rrf_k")
        axes[0].plot(sub["rrf_k"], sub["ndcg@10"], marker=marker, label=f"E6 ({split_name})")
    axes[0].set_title("RRF Sensitivity to k (n=650)")
    axes[0].set_xlabel("RRF constant k")
    axes[0].set_ylabel("NDCG@10")
    axes[0].set_xticks(sorted(k_df["rrf_k"].unique()))
    axes[0].legend(frameon=True)

    for sys_name in ["E1", "E4", "E5", "E6"]:
        sub = rad_df[rad_df["system"] == sys_name].sort_values("radius_km")
        axes[1].plot(sub["radius_km"], sub["ndcg@10"], marker="o", label=sys_name)
    axes[1].set_title("Effect of Spatial Radius (n=650)")
    axes[1].set_xlabel("Radius (km)")
    axes[1].set_ylabel("NDCG@10")
    axes[1].set_xticks(sorted(rad_df["radius_km"].unique()))
    axes[1].legend(frameon=True)

    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "ablations_rrf_and_radius.png")
    plt.close(fig)


def plot_quality_vs_latency(main_df: pd.DataFrame) -> None:
    df = main_df[(main_df["subset"].astype(str) == "650") & (main_df["split"] == "all")].copy()
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for _, row in df.iterrows():
        if str(row["system"]).startswith("E6_tuned"):
            continue
        ax.scatter(row["mean_latency_ms"], row["ndcg@10"], s=90)
        ax.annotate(
            row["system"],
            (row["mean_latency_ms"], row["ndcg@10"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8.5,
        )
    ax.set_xlabel("Mean Query Latency (ms)")
    ax.set_ylabel("NDCG@10")
    ax.set_title("Retrieval Quality vs Per-Query Latency (n=650)")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "quality_vs_latency.png")
    plt.close(fig)


def main() -> None:
    main_df = pd.read_csv(config.RESULTS_DIR / "main_results.csv")
    cat_df = pd.read_csv(config.RESULTS_DIR / "per_category_results.csv")
    k_df = pd.read_csv(config.RESULTS_DIR / "ablations_rrf_k.csv")
    rad_df = pd.read_csv(config.RESULTS_DIR / "ablations_radius.csv")

    plot_systems_comparison(main_df)
    plot_per_category(cat_df)
    plot_subset_scaling(main_df)
    plot_ablations(k_df, rad_df)
    plot_quality_vs_latency(main_df)
    print(f"Saved figures under {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()
