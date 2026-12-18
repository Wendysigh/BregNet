import os
import json
import csv
import glob
import argparse

COLUMNS = [
    ("wiki ppl",     "wikitext",          "word_perplexity,none"),
    ("lmb ppl",      "lambada_standard",  "perplexity,none"),
    ("lmb acc",      "lambada_standard",  "acc,none"),
    ("piqa acc",     "piqa",              "acc,none"),
    ("hella acc_n",  "hellaswag",         "acc_norm,none"),
    ("wino acc",     "winogrande",        "acc,none"),
    ("arc_e acc",    "arc_easy",          "acc,none"),
    ("arc_c acc_n",  "arc_challenge",     "acc_norm,none"),
    ("SciQ acc",     "sciq",              "acc,none"),
    ("BoolQ acc",    "boolq",             "acc,none"),
    ("COPA acc",     "copa",              "acc,none"),
    ("FDA contains", "fda",              "contains,none"),
    ("SWDE contains","swde",             "contains,none"),
]

NIAH_COLUMNS = []
for task_label, task_key in [("S1", "niah_single_1"), ("S2", "niah_single_2"), ("S3", "niah_single_3")]:
    for length in ["1024", "2048", "4096", "8192"]:
        NIAH_COLUMNS.append((f"{task_label} {length}", task_key, f"{length},none"))


def _load_latest_results(model_path):
    json_files = glob.glob(os.path.join(model_path, "**/results_*.json"), recursive=True)
    if not json_files:
        return None
    json_file = sorted(json_files)[-1]
    with open(json_file) as f:
        return json.load(f).get("results", {})


def _format_value(col_name, val):
    if not isinstance(val, (int, float)):
        return val
    if "ppl" in col_name.lower():
        return f"{val:.1f}"
    return f"{val * 100:.1f}"


def _write_table(rows, columns, output_csv):
    headers = ["model"] + [c[0] for c in columns]
    table_rows = []
    for model_dir, results in rows:
        row = {"model": model_dir}
        for col_name, task, metric in columns:
            if task in results and metric in results[task]:
                row[col_name] = _format_value(col_name, results[task][metric])
        table_rows.append(row)

    if not table_rows:
        return

    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for row in table_rows:
            writer.writerow([row.get(h, "") for h in headers])

    col_widths = [max(len(h), max((len(str(r.get(h, ""))) for r in table_rows), default=0)) for h in headers]
    col_widths[0] = max(col_widths[0], 30)

    def fmt_row(vals):
        return " | ".join(str(v).ljust(w) for v, w in zip(vals, col_widths))

    sep = "-+-".join("-" * w for w in col_widths)
    print(fmt_row(headers))
    print(sep)
    for row in table_rows:
        print(fmt_row([row.get(h, "") for h in headers]))
    print(f"\nSaved {len(table_rows)} rows to {output_csv}\n")


def collect_results(eval_dir):
    common_rows = []
    niah_rows = []

    model_dirs = sorted({os.path.dirname(os.path.dirname(p)) if os.path.basename(os.path.dirname(p)).startswith("__") else os.path.dirname(p)
                         for p in glob.glob(os.path.join(eval_dir, "**/results_*.json"), recursive=True)})
    for model_path in model_dirs:
        model_dir = os.path.relpath(model_path, eval_dir)
        results = _load_latest_results(model_path)
        if results is None:
            continue
        if any(task.startswith("niah") for task in results):
            niah_rows.append((model_dir, results))
        else:
            common_rows.append((model_dir, results))

    if common_rows:
        print("=== Common Benchmarks ===")
        _write_table(common_rows, COLUMNS, os.path.join(eval_dir, "all_results.csv"))
    else:
        print(f"No common benchmark results found in {eval_dir}")

    if niah_rows:
        print("=== NIAH Results ===")
        _write_table(niah_rows, NIAH_COLUMNS, os.path.join(eval_dir, "niah.csv"))
    else:
        print(f"No NIAH results found in {eval_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_dir", default="eval_results",
                        help="Directory with lm_eval JSON outputs")
    args = parser.parse_args()

    collect_results(args.eval_dir)