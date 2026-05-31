"""
Visualise the RAG scaling benchmark results.

Reads results/scaling_results.csv (written by benchmark.py) and produces:
  results/scaling_curves.png  -- 4-panel: Recall@1, Recall@10, MRR@10, latency vs corpus size
  results/fix_comparison.png  -- bar chart: brute_force vs hnsw vs hybrid at the largest size

Also prints a text summary and an automatic breaking-point analysis.

Run standalone after a benchmark run:
    .venv\\Scripts\\python src/plot.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

_DEFAULT_CSV = Path("results/scaling_results.csv")
OUT_DIR      = Path("results")

RETRIEVER_ORDER = ["brute_force", "hnsw", "hybrid", "reranker"]
RETRIEVER_LABELS = {
    "brute_force": "BruteForce (baseline)",
    "hnsw"       : "HNSW (latency fix)",
    "hybrid"     : "Hybrid BM25+dense (recall fix)",
    "reranker"   : "HNSW + Cross-encoder Reranker",
}
RETRIEVER_COLORS  = {"brute_force": "#e05c5c", "hnsw": "#5c8de0",
                     "hybrid": "#5cbe7a", "reranker": "#c79bff"}
RETRIEVER_MARKERS = {"brute_force": "o", "hnsw": "s", "hybrid": "^", "reranker": "D"}


def load(csv_path: Path):
    if not csv_path.exists():
        print(f"ERROR: {csv_path} not found. Run benchmark.py first.")
        sys.exit(1)
    df = pd.read_csv(csv_path)
    df["corpus_size"] = df["corpus_size"].astype(int)
    return df


def print_summary(df):
    print(f"\n{'='*90}")
    print(f"{'Size':>8}  {'Retriever':<30} {'R@1':>6} {'R@10':>6} {'MRR@10':>8} "
          f"{'p50ms':>7} {'p95ms':>7} {'p99ms':>7}")
    print("-" * 90)
    for _, r in df.sort_values(["corpus_size", "retriever"]).iterrows():
        label = RETRIEVER_LABELS.get(r["retriever"], r["retriever"])
        print(f"{int(r['corpus_size']):>8,}  {label:<30} {r['recall@1']:>6.2%} "
              f"{r['recall@10']:>6.2%} {r['mrr@10']:>8.4f} {r['p50_ms']:>7.1f} "
              f"{r['p95_ms']:>7.1f} {r['p99_ms']:>7.1f}")

    print("\n--- Breaking point analysis (brute_force recall@1 vs 1K baseline) ---")
    bf = df[df["retriever"] == "brute_force"].sort_values("corpus_size")
    if not bf.empty:
        baseline = bf.iloc[0]["recall@1"]
        for _, row in bf.iterrows():
            drop = baseline - row["recall@1"]
            flag = " <- BREAKING POINT" if drop >= 0.20 else ""
            print(f"  {int(row['corpus_size']):>8,}: recall@1={row['recall@1']:.2%}  "
                  f"drop={drop:+.2%}{flag}")


def plot_scaling_curves(df, out_stem="scaling_curves"):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("RAG Scaling Benchmark — Degradation Curves", fontsize=14, fontweight="bold")
    panels = [
        (axes[0, 0], "recall@1",  "Recall@1",  True),
        (axes[0, 1], "recall@10", "Recall@10", True),
        (axes[1, 0], "mrr@10",    "MRR@10",    True),
        (axes[1, 1], "p50_ms",    "Latency p50 (ms)", False),
    ]
    sizes = sorted(df["corpus_size"].unique())
    for ax, col, ylabel, is_quality in panels:
        for ret in df["retriever"].unique():
            sub = df[df["retriever"] == ret].sort_values("corpus_size")
            ax.plot(sub["corpus_size"], sub[col],
                    label=RETRIEVER_LABELS.get(ret, ret),
                    color=RETRIEVER_COLORS.get(ret, "gray"),
                    marker=RETRIEVER_MARKERS.get(ret, "o"), linewidth=2, markersize=7)
        ax.set_xlabel("Corpus size", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xscale("log")
        ax.set_xticks(sizes)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=8)
        if is_quality:
            ax.set_ylim(0, 1.05)
            ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        else:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:.0f}ms"))
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    fig.tight_layout()
    out = OUT_DIR / f"{out_stem}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")
    plt.close(fig)


def plot_fix_comparison(df, out_stem="fix_comparison"):
    largest = df["corpus_size"].max()
    sub = df[df["corpus_size"] == largest].set_index("retriever")
    metrics = ["recall@1", "recall@10", "mrr@10"]
    ret_order = [r for r in RETRIEVER_ORDER if r in sub.index]
    x = np.arange(len(metrics))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, ret in enumerate(ret_order):
        vals = [sub.loc[ret, m] for m in metrics]
        bars = ax.bar(x + i * width, vals, width,
                      label=RETRIEVER_LABELS.get(ret, ret),
                      color=RETRIEVER_COLORS.get(ret, "gray"), edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{v:.1%}", ha="center", va="bottom", fontsize=8)
    ax.set_title(f"Retriever Comparison at {largest:,} passages", fontsize=13, fontweight="bold")
    ax.set_xticks(x + width)
    ax.set_xticklabels(["Recall@1", "Recall@10", "MRR@10"], fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    out = OUT_DIR / f"{out_stem}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")
    plt.close(fig)


def main(csv_path: Path | None = None):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = Path(csv_path) if csv_path is not None else _DEFAULT_CSV
    # derive output stem from CSV filename: scaling_results_v2_fixed -> curves_v2_fixed
    version_suffix = csv_path.stem.replace("scaling_results", "")  # e.g. "_v2_fixed"
    curves_stem = f"scaling_curves{version_suffix}"
    compare_stem = f"fix_comparison{version_suffix}"
    df = load(csv_path)
    print(f"Loaded {len(df)} rows from {csv_path}")
    print_summary(df)
    plot_scaling_curves(df, out_stem=curves_stem)
    plot_fix_comparison(df, out_stem=compare_stem)
    print(f"\nDone. See results/{curves_stem}.png and results/{compare_stem}.png")


if __name__ == "__main__":
    main()