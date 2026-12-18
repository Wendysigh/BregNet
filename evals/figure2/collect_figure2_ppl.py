#!/usr/bin/env python3
"""Collect Figure 2 lm-eval JSON files into one CSV."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Any


def _load_status(path: str | None) -> dict[tuple[str, str, int], dict[str, str]]:
    rows: dict[tuple[str, str, int], dict[str, str]] = {}
    if not path or not os.path.isfile(path):
        return rows
    with open(path, "r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                key = (row["model_tag"], row["dataset"], int(row["context_length"]))
            except Exception:
                continue
            rows[key] = row
    return rows


def _metric_value(metrics: dict[str, Any]) -> float | None:
    for key in ("token_perplexity", "token_perplexity,none"):
        value = metrics.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    for key, value in metrics.items():
        if key.startswith("token_perplexity") and isinstance(value, (int, float)):
            return float(value)
    return None


def _stderr(metrics: dict[str, Any]) -> float | None:
    for key, value in metrics.items():
        if key.startswith("token_perplexity") and key.endswith("_stderr") and isinstance(value, (int, float)):
            return float(value)
    return None


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return None


def _parse_name(path: Path) -> tuple[str, str, int] | None:
    stem = path.stem
    parts = stem.split("__")
    if len(parts) != 3:
        return None
    model_tag, dataset, length_s = parts
    try:
        length = int(length_s)
    except ValueError:
        return None
    return model_tag, dataset, length


def _base_row(
    model_tag: str,
    dataset: str,
    length: int,
    status: str,
    raw_path: str,
    st: dict[str, str],
) -> dict[str, Any]:
    return {
        "model_tag": model_tag,
        "model_path": st.get("model_path", ""),
        "dataset": dataset,
        "context_length": length,
        "status": status,
        "ppl": "",
        "stderr": "",
        "raw_path": raw_path,
        "log_path": st.get("log_path", ""),
    }


def collect(raw_dir: str, status_csv: str | None) -> list[dict[str, Any]]:
    status = _load_status(status_csv)
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()

    for path in sorted(Path(raw_dir).glob("*.json")):
        parsed = _parse_name(path)
        if parsed is None:
            continue
        model_tag, dataset, length = parsed
        seen.add(parsed)
        data = _read_json(path)
        st = status.get(parsed, {})
        status_value = st.get("status", "ok" if data else "bad_json")
        row = _base_row(model_tag, dataset, length, status_value, str(path), st)
        if data:
            results = data.get("results", {})
            task_key = f"figure2_ppl_{dataset}"
            metrics = results.get(task_key)
            if metrics is None and len(results) == 1:
                metrics = next(iter(results.values()))
            if isinstance(metrics, dict):
                position_ppls = metrics.get("position_perplexities")
                if isinstance(position_ppls, list):
                    for point in position_ppls:
                        try:
                            point_length = int(point["context_length"])
                            ppl = float(point["token_perplexity"])
                        except Exception:
                            continue
                        if not math.isfinite(ppl):
                            continue
                        point_row = _base_row(model_tag, dataset, point_length, status_value, str(path), st)
                        point_row["ppl"] = f"{ppl:.8g}"
                        rows.append(point_row)
                    continue
                ppl = _metric_value(metrics)
                stderr = _stderr(metrics)
                if ppl is not None and math.isfinite(ppl):
                    row["ppl"] = f"{ppl:.8g}"
                if stderr is not None and math.isfinite(stderr):
                    row["stderr"] = f"{stderr:.8g}"
        rows.append(row)

    for key, st in sorted(status.items()):
        if key in seen:
            continue
        model_tag, dataset, length = key
        rows.append(
            {
                "model_tag": model_tag,
                "model_path": st.get("model_path", ""),
                "dataset": dataset,
                "context_length": length,
                "status": st.get("status", "missing"),
                "ppl": "",
                "stderr": "",
                "raw_path": st.get("output_path", ""),
                "log_path": st.get("log_path", ""),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", required=True)
    parser.add_argument("--status_csv", default=None)
    parser.add_argument("--output_csv", required=True)
    args = parser.parse_args()

    rows = collect(args.raw_dir, args.status_csv)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)), exist_ok=True)
    fields = ["model_tag", "model_path", "dataset", "context_length", "status", "ppl", "stderr", "raw_path", "log_path"]
    with open(args.output_csv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output_csv}")


if __name__ == "__main__":
    main()
