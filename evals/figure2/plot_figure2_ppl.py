#!/usr/bin/env python3
"""Plot six-panel Figure 2 style PPL curves from collected CSV."""
from __future__ import annotations

import argparse
import csv
import math
import os
from collections import defaultdict


DATASET_ORDER = ["gov_report", "qmsum", "narrativeqa", "qasper", "codeparrot", "pg19"]
TITLES = {
    "gov_report": "GovReport",
    "qmsum": "QMSum",
    "narrativeqa": "NarrativeQA",
    "qasper": "Qasper",
    "codeparrot": "CodeParrot",
    "pg19": "PG19",
}


def _read_rows(path: str) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--output_png", required=True)
    parser.add_argument("--output_pdf", default=None)
    args = parser.parse_args()

    rows = _read_rows(args.input_csv)
    data: dict[str, dict[str, list[tuple[int, float]]]] = defaultdict(lambda: defaultdict(list))
    failures: list[str] = []
    for row in rows:
        dataset = row.get("dataset", "")
        model = row.get("model_tag", "")
        status = row.get("status", "")
        ppl_s = row.get("ppl", "")
        if status != "ok" or not ppl_s:
            failures.append(f"{model}/{dataset}/{row.get('context_length')}={status}")
            continue
        try:
            length = int(row["context_length"])
            ppl = float(ppl_s)
        except Exception:
            continue
        if math.isfinite(ppl):
            data[dataset][model].append((length, ppl))

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=False)
    axes = axes.ravel()
    for ax, dataset in zip(axes, DATASET_ORDER):
        series = data.get(dataset, {})
        for model, points in sorted(series.items()):
            points = sorted(points)
            if not points:
                continue
            xs = [p[0] // 1024 for p in points]
            ys = [p[1] for p in points]
            ax.plot(xs, ys, marker="o", linewidth=2, label=model)
        ax.set_title(TITLES.get(dataset, dataset))
        ax.set_xlabel("Token position (K)")
        ax.set_ylabel("Token PPL")
        ax.grid(True, alpha=0.25)
        if not series:
            ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", va="center")

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 3), frameon=False)
    fig.suptitle("Figure 2 Reproduction: Length Extrapolation PPL", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.93))

    os.makedirs(os.path.dirname(os.path.abspath(args.output_png)), exist_ok=True)
    fig.savefig(args.output_png, dpi=200)
    if args.output_pdf:
        fig.savefig(args.output_pdf)
    print(f"Wrote {args.output_png}")
    if failures:
        print("Skipped failed/missing runs:")
        for item in failures[:50]:
            print(f"  {item}")
        if len(failures) > 50:
            print(f"  ... {len(failures) - 50} more")


if __name__ == "__main__":
    main()
