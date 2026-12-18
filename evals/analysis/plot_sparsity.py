"""
Plot sparsity-vs-length metrics from the CSV written by `sparsity.py --sparsity_length_test`.
Usage:
    python plot_sparsity.py sparsity_length_8k.csv
    python plot_sparsity.py sparsity_length_8k.csv --out sparsity.pdf
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

# ── Quantile columns and their fill colours ───────────────────────────────────
QUANTILE_BANDS = [
    ("matrix_q01", "matrix_q99", "#4c72b0", 0.15, "q1–q99"),
    ("matrix_q05", "matrix_q95", "#4c72b0", 0.25, "q5–q95"),
    ("matrix_q25", "matrix_q75", "#4c72b0", 0.45, "q25–q75 (IQR)"),
]


def load(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"model", "prefix_len", "mean_sparsity_percent",
                "matrix_min", "matrix_max", "matrix_mean"}
    missing = required - set(df.columns)
    if missing:
        sys.exit(f"CSV is missing columns: {missing}")
    return df


def plot(df: pd.DataFrame, out_path: str) -> None:
    models = df["model"].unique()
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    fig, axes = plt.subplots(3, 1, figsize=(10, 11), sharex=True)
    fig.subplots_adjust(hspace=0.35)

    ax_sparsity, ax_range, ax_quantile = axes

    # ── 1. Sparsity % ─────────────────────────────────────────────────────────
    for i, model in enumerate(models):
        g = df[df["model"] == model].sort_values("prefix_len")
        ax_sparsity.plot(
            g["prefix_len"], g["mean_sparsity_percent"],
            color=colors[i % len(colors)], linewidth=1.8,
            marker="o", markersize=3, label=model,
        )
    ax_sparsity.set_ylabel("Sparsity (%)")
    ax_sparsity.set_title("State-Matrix Sparsity vs Sequence Position")
    ax_sparsity.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax_sparsity.legend(fontsize=8, framealpha=0.7)
    ax_sparsity.grid(True, linestyle="--", alpha=0.4)

    # ── 2. Value range (min / max / mean) ─────────────────────────────────────
    for i, model in enumerate(models):
        g = df[df["model"] == model].sort_values("prefix_len")
        c = colors[i % len(colors)]
        ax_range.fill_between(
            g["prefix_len"], g["matrix_min"], g["matrix_max"],
            color=c, alpha=0.15, label=f"{model} min–max",
        )
        ax_range.plot(g["prefix_len"], g["matrix_mean"],
                      color=c, linewidth=1.5, label=f"{model} mean")
    ax_range.axhline(0, color="grey", linewidth=0.8, linestyle=":")
    ax_range.set_ylabel("Matrix Value")
    ax_range.set_title("Matrix Value Range (min / mean / max)")
    ax_range.legend(fontsize=8, framealpha=0.7)
    ax_range.grid(True, linestyle="--", alpha=0.4)

    # ── 3. Quantile fan ───────────────────────────────────────────────────────
    for i, model in enumerate(models):
        g = df[df["model"] == model].sort_values("prefix_len")
        for lo_col, hi_col, color, alpha, label in QUANTILE_BANDS:
            if lo_col not in g.columns or hi_col not in g.columns:
                continue
            ax_quantile.fill_between(
                g["prefix_len"], g[lo_col], g[hi_col],
                color=color, alpha=alpha,
                label=label if i == 0 else None,
            )
        if "matrix_q50" in g.columns:
            ax_quantile.plot(
                g["prefix_len"], g["matrix_q50"],
                color=colors[i % len(colors)], linewidth=1.5,
                linestyle="--", label=f"{model} median",
            )
    ax_quantile.axhline(0, color="grey", linewidth=0.8, linestyle=":")
    ax_quantile.set_ylabel("Matrix Value")
    ax_quantile.set_xlabel("Sequence Position (prefix length)")
    ax_quantile.set_title("Matrix Value Distribution (Quantile Bands)")
    ax_quantile.legend(fontsize=8, framealpha=0.7)
    ax_quantile.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle(
        f"Sparsity Analysis  ·  {Path(out_path).stem}",
        fontsize=13, fontweight="bold", y=0.995,
    )

    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    print(f"Saved: {out_path}")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Plot sparsity metrics from CSV.")
    parser.add_argument("csv", help="Path to the sparsity CSV file")
    parser.add_argument("--out", default=None,
                        help="Output file path (default: <csv_stem>.pdf)")
    args = parser.parse_args()

    out = args.out or str(Path(args.csv).with_suffix(".pdf"))
    df = load(args.csv)
    plot(df, out)


if __name__ == "__main__":
    main()
