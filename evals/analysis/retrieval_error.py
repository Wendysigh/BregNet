# -*- coding: utf-8 -*-
"""Retrieval error of recurrent vs. chunkwise states and chunk-size sensitivity (Table 10).

Measures, for a historical key/value pair (k_i, v_i) written into a linear-attention
model's recurrent state at step i, how well a *later* state S_t (t >= i) can still
recover it:

    e(i, t) = || S_t @ k_i - v_i ||_2

Three comparisons are run on the same captured tensors from real checkpoints:

  1. Gated BregNet vs. GDN            -> exp1_breg_vs_gdn.{csv,png}
  2. Gated BregNet, varying "chunk size" (Bregman soft-threshold period)
                                        -> exp2_chunk_size_sweep.{csv,png}
  3. Gated BregNet / GDN: real chunk-mode kernel vs. recurrent simulation
                                        -> exp3_chunk_vs_recurrent.{csv,png}, exp3_state_diff.{csv,png}

IMPORTANT: each model's `config.json` is never modified. Every checkpoint is loaded
and run exactly once per sequence with its own native settings, purely to capture the
real `(k, v, beta, g, lam)` tensors it computes internally (see `state_utils.CaptureOp`).
All variation across experiments happens afterwards, in `state_utils.py`, by calling
different (pure-function) simulators on those captured tensors.

Pass checkpoints (local paths or Hugging Face repo ids) with `--models`; the model family is
read from each checkpoint's `model_type`.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

import fla  # noqa: F401  (registers `gated_deltanet` with AutoModelForCausalLM)
import fla.layers.gated_deltanet as gdn_layer_mod
import gated_breg_delta_rule.layers.gated_breg_net as breg_layer_mod
import gated_breg_delta_rule.models.gated_breg_net  # noqa: F401  (registers `gated_breg_net`)

from state_utils import (
    CaptureOp,
    chunk_boundary_states_breg,
    chunk_boundary_states_gdn,
    default_anchors,
    dense_states_to_dict,
    log_spaced_lags,
    retrieval_error,
    simulate_state_trajectory,
    state_diff,
    state_sparsity_stats,
)

# Where each family's chunk op lives, so we know what to monkey-patch for capture.
FAMILY_CAPTURE_TARGET = {
    "gated_breg_net": (breg_layer_mod, "chunk_gated_breg_net"),
    "gated_deltanet": (gdn_layer_mod, "chunk_gated_delta_rule"),
}


# --------------------------------------------------------------------------------------
# Data / model loading
# --------------------------------------------------------------------------------------

def load_sequences(cache_dir: str, seq_len: int, num_seqs: int, seed: int) -> list[torch.Tensor]:
    """Load `num_seqs` real token sequences of length `seq_len` from the pre-tokenized
    SlimPajama cache used elsewhere in this repo (`evals/plot_post/test_sparsity.py`)."""
    print(f"Loading dataset from {cache_dir} ...")
    ds = load_from_disk(cache_dir)
    ds = ds.shuffle(seed=seed)
    seqs = []
    for i in range(num_seqs):
        ids = ds[i]["input_ids"][:seq_len]
        seqs.append(torch.tensor(ids, dtype=torch.long).unsqueeze(0))
    return seqs


def load_model_and_tokenizer(checkpoint: str, device: str):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, torch_dtype=torch.bfloat16, trust_remote_code=True,
    ).to(device).eval()
    return model, tokenizer


def resolve_layers(num_layers: int, layers_arg: list[str]) -> list[int]:
    if not layers_arg or layers_arg == ["auto"]:
        return sorted({num_layers // 4, num_layers // 2, (3 * num_layers) // 4})
    if layers_arg == ["all"]:
        return list(range(num_layers))
    return sorted({int(x) for x in layers_arg})


def capture_layer_tensors(model, family: str, input_ids: torch.Tensor, device: str) -> list[dict]:
    """Run one real forward pass and capture the (k, v, beta, g, lam) each layer's
    `.forward()` actually passes into its chunk op. Returns `calls[layer_idx] -> kwargs`."""
    module, fn_name = FAMILY_CAPTURE_TARGET[family]
    with CaptureOp(module, fn_name) as cap:
        with torch.no_grad():
            model(input_ids=input_ids.to(device), use_cache=False)
    return cap.calls


# --------------------------------------------------------------------------------------
# Experiment 1: Gated BregNet vs. GDN (each model's own native chunking behavior)
# --------------------------------------------------------------------------------------

def run_experiment1(model_name, family, k, v, beta, g, lam, native_period, max_lag, num_anchors, num_lags):
    T = k.shape[1]
    states = simulate_state_trajectory(k, v, beta, g, lam=lam, threshold_period=native_period)
    states_dict = dense_states_to_dict(states)
    anchors = default_anchors(T, max_lag, num_anchors)
    lags = log_spaced_lags(max_lag, num_lags)
    recs = retrieval_error(states_dict, k, v, anchors, lags)
    for r in recs:
        r["model"] = model_name
    del states, states_dict
    return recs


# --------------------------------------------------------------------------------------
# Experiment 2: Gated BregNet, sweeping the Bregman soft-threshold period ("chunk size")
# --------------------------------------------------------------------------------------

def run_experiment2(model_name, k, v, beta, g, lam, chunk_sizes, max_lag_chunks):
    """For each swept `period` ("chunk size"), use the *same* anchor/lag construction
    as `run_experiment3`: anchors are the last token of every `period`-sized chunk
    (the worst-case, just-before-threshold write), and lags are exact multiples of
    `period` up to `max_lag_chunks * period`. This makes each `(chunk_size, lag)` point
    here directly comparable to the matching `(chunk_size, lag)` point produced by
    `run_experiment3`'s `chunk_kernel`/`recurrent_sim` sources at the same chunk size.
    """
    T = k.shape[1]
    recs = []
    sparsity_recs = []
    for period in chunk_sizes:
        states = simulate_state_trajectory(k, v, beta, g, lam=lam, threshold_period=period)
        states_dict = dense_states_to_dict(states)

        # Sparsity of the state right after each Bregman soft-threshold application,
        # i.e. at every chunk boundary t = period, 2*period, ..., plus the final t = T
        # (thresholded unconditionally, see `simulate_state_trajectory`).
        boundaries = sorted(set(range(period, T + 1, period)) | {T})
        anchors = [b - 1 for b in boundaries if 0 <= b - 1 < T]
        max_lag = min(max_lag_chunks * period, boundaries[-1] if boundaries else 0)
        lags = list(range(0, max_lag + 1, period))

        for r in retrieval_error(states_dict, k, v, anchors, lags):
            r["model"] = model_name
            r["chunk_size"] = period
            recs.append(r)
        for t in boundaries:
            stats = state_sparsity_stats(states[t])
            sparsity_recs.append({
                "model": model_name,
                "chunk_size": period,
                "t": t,
                "zero_count": stats["zero_count"],
                "numel": stats["numel"],
                "sparsity": stats["sparsity"],
            })
        del states, states_dict
    return recs, sparsity_recs


# --------------------------------------------------------------------------------------
# Experiment 3: real chunk-mode kernel vs. recurrent-mode simulation
# --------------------------------------------------------------------------------------

def run_experiment3(model_name, family, k, v, beta, g, lam, chunk_size, max_lag_chunks):
    T = k.shape[1]

    if family == "gated_breg_net":
        chunk_states = chunk_boundary_states_breg(k, v, beta, g, lam, chunk_size=chunk_size)
    else:
        chunk_states = chunk_boundary_states_gdn(k, v, beta, g, chunk_size=chunk_size)

    rec_states = dense_states_to_dict(
        simulate_state_trajectory(k, v, beta, g, lam=lam, threshold_period=chunk_size),
    )

    boundaries = sorted(t for t in chunk_states if t < T)  # exclude t==T unless it's also a clean boundary
    if T not in boundaries and T in chunk_states:
        boundaries.append(T)
    anchors = [b - 1 for b in boundaries if 0 <= b - 1 < T]
    max_lag = min(max_lag_chunks * chunk_size, boundaries[-1] if boundaries else 0)
    lags = list(range(0, max_lag + 1, chunk_size))

    curve_recs = []
    for source_name, states in (("chunk_kernel", chunk_states), ("recurrent_sim", rec_states)):
        for r in retrieval_error(states, k, v, anchors, lags):
            r["model"] = model_name
            r["source"] = source_name
            curve_recs.append(r)

    diff_recs = []
    for t in boundaries:
        if t in rec_states:
            diff_recs.append({"model": model_name, "t": t, "diff": state_diff(chunk_states[t], rec_states[t])})

    del chunk_states, rec_states
    return curve_recs, diff_recs


# --------------------------------------------------------------------------------------
# Aggregation / CSV / plotting helpers
# --------------------------------------------------------------------------------------

def aggregate_mean(records: list[dict], group_keys: tuple[str, ...], value_key: str = "error") -> dict:
    buckets = defaultdict(list)
    for r in records:
        buckets[tuple(r[k] for k in group_keys)].append(r[value_key])
    return {key: sum(vals) / len(vals) for key, vals in buckets.items()}


def write_csv(records: list[dict], path: str, fieldnames: list[str]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k) for k in fieldnames})
    print(f"  wrote {path}  ({len(records)} rows)")


def plot_curves(series: dict[str, tuple[list[int], list[float]]], xlabel: str, ylabel: str, title: str, path: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for label, (xs, ys) in series.items():
        ax.plot(xs, ys, marker="o", markersize=3.5, linewidth=1.6, label=label)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Retrieval-error rebuttal experiments.")
    p.add_argument("--models", nargs="+", required=True,
                   help="Gated BregNet / Gated DeltaNet checkpoints (local paths or HF repo ids).")
    p.add_argument("--layers", nargs="+", default=["auto"], help="'auto', 'all', or explicit layer indices.")
    p.add_argument("--seq_len", type=int, default=1024)
    p.add_argument("--num_seqs", type=int, default=4)
    p.add_argument("--cache_dir", type=str, required=True, help="Tokenized SlimPajama from training/preprocess.py.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    # Experiment 1
    p.add_argument("--native_period", type=int, default=64, help="BregNet threshold period matching its trained chunk kernel.")
    p.add_argument("--max_lag", type=int, default=512)
    p.add_argument("--num_anchors", type=int, default=24)
    p.add_argument("--num_lags", type=int, default=14)
    # Experiment 2
    p.add_argument("--chunk_sizes", type=int, nargs="+", default=[16, 32, 64, 128, 256, 512])
    p.add_argument("--exp2_max_lag_chunks", type=int, default=8,
                    help="Same meaning as --exp3_max_lag_chunks, applied per swept chunk size "
                         "so exp2's (chunk_size, lag) grid lines up exactly with exp3's.")
    # Experiment 3
    p.add_argument("--exp3_chunk_size", type=int, default=64, choices=[16, 32, 64])
    p.add_argument("--exp3_max_lag_chunks", type=int, default=8)
    p.add_argument("--skip", type=int, nargs="+", default=[], choices=[1, 2, 3], help="Experiment numbers to skip.")
    p.add_argument("--out_dir", type=str, default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    seqs = load_sequences(args.cache_dir, args.seq_len, args.num_seqs, args.seed)
    print(f"Loaded {len(seqs)} sequences of length {args.seq_len}.")

    exp1_records, exp2_records, exp2_sparsity_records, exp3_curve_records, exp3_diff_records = [], [], [], [], []

    for model_name in args.models:
        checkpoint = model_name
        model_name = os.path.basename(checkpoint.rstrip("/"))
        model, _tok = load_model_and_tokenizer(checkpoint, args.device)
        family = model.config.model_type
        if family not in FAMILY_CAPTURE_TARGET:
            raise ValueError(f"{checkpoint}: unsupported model_type {family!r}; expected one of {list(FAMILY_CAPTURE_TARGET)}")
        print(f"\n{'#'*70}\n  MODEL: {model_name}  ({family})\n  {checkpoint}\n{'#'*70}")
        num_layers = model.config.num_hidden_layers
        layer_idxs = resolve_layers(num_layers, args.layers)
        print(f"  Probing layers: {layer_idxs}")

        for seq_idx, input_ids in enumerate(seqs):
            calls = capture_layer_tensors(model, family, input_ids, args.device)

            for layer_idx in layer_idxs:
                kw = calls[layer_idx]
                k, v, beta, g = kw["k"], kw["v"], kw["beta"], kw["g"]
                lam = kw.get("lam") if family == "gated_breg_net" else None

                if 1 not in args.skip:
                    recs = run_experiment1(
                        model_name, family, k, v, beta, g, lam,
                        native_period=args.native_period, max_lag=args.max_lag,
                        num_anchors=args.num_anchors, num_lags=args.num_lags,
                    )
                    for r in recs:
                        r["layer"] = layer_idx
                        r["seq"] = seq_idx
                    exp1_records.extend(recs)

                if 2 not in args.skip and family == "gated_breg_net":
                    recs, sparsity_recs = run_experiment2(
                        model_name, k, v, beta, g, lam, args.chunk_sizes,
                        max_lag_chunks=args.exp2_max_lag_chunks,
                    )
                    for r in recs:
                        r["layer"] = layer_idx
                        r["seq"] = seq_idx
                    exp2_records.extend(recs)
                    for r in sparsity_recs:
                        r["layer"] = layer_idx
                        r["seq"] = seq_idx
                    exp2_sparsity_records.extend(sparsity_recs)

                if 3 not in args.skip:
                    curve_recs, diff_recs = run_experiment3(
                        model_name, family, k, v, beta, g, lam,
                        chunk_size=args.exp3_chunk_size, max_lag_chunks=args.exp3_max_lag_chunks,
                    )
                    for r in curve_recs:
                        r["layer"] = layer_idx
                        r["seq"] = seq_idx
                    for r in diff_recs:
                        r["layer"] = layer_idx
                        r["seq"] = seq_idx
                    exp3_curve_records.extend(curve_recs)
                    exp3_diff_records.extend(diff_recs)

                print(f"  seq {seq_idx} layer {layer_idx}: done")

            del calls

        del model
        torch.cuda.empty_cache()

    # ---------------- Experiment 1: save + plot ----------------
    if exp1_records:
        write_csv(exp1_records, os.path.join(args.out_dir, "exp1_breg_vs_gdn.csv"),
                  ["model", "layer", "seq", "anchor", "lag", "t", "error"])
        by_model_lag = aggregate_mean(exp1_records, ("model", "lag"))
        series = defaultdict(lambda: ([], []))
        for (model_name, lag), err in sorted(by_model_lag.items(), key=lambda x: (x[0][0], x[0][1])):
            series[model_name][0].append(lag)
            series[model_name][1].append(err)
        plot_curves(series, "lag (tokens after write)", "mean retrieval error  ||S_t k_i - v_i||",
                    "Gated BregNet vs. GDN", os.path.join(args.out_dir, "exp1_breg_vs_gdn.png"))

    # ---------------- Experiment 2: save + plot ----------------
    if exp2_records:
        write_csv(exp2_records, os.path.join(args.out_dir, "exp2_chunk_size_sweep.csv"),
                  ["model", "layer", "seq", "chunk_size", "anchor", "lag", "t", "error"])
        by_size_lag = aggregate_mean(exp2_records, ("chunk_size", "lag"))
        series = defaultdict(lambda: ([], []))
        for (size, lag), err in sorted(by_size_lag.items(), key=lambda x: (x[0][0], x[0][1])):
            series[f"threshold_period={size}"][0].append(lag)
            series[f"threshold_period={size}"][1].append(err)
        plot_curves(series, "lag (tokens after write)", "mean retrieval error  ||S_t k_i - v_i||",
                    "Gated BregNet: chunk-size / threshold-period sweep",
                    os.path.join(args.out_dir, "exp2_chunk_size_sweep.png"))

    # ---------------- Experiment 2: state sparsity vs. chunk size ----------------
    if exp2_sparsity_records:
        write_csv(exp2_sparsity_records, os.path.join(args.out_dir, "exp2_chunk_size_sparsity.csv"),
                  ["model", "layer", "seq", "chunk_size", "t", "zero_count", "numel", "sparsity"])
        # Pool exact-zero counts (not averages of fractions) across records, matching
        # the `s_zero_count / s_numel` convention in `_compute_anchor_stats`.
        pooled = defaultdict(lambda: [0.0, 0.0])
        for r in exp2_sparsity_records:
            bucket = pooled[(r["model"], r["chunk_size"])]
            bucket[0] += r["zero_count"]
            bucket[1] += r["numel"]
        by_model_size = {key: zc / max(n, 1.0) for key, (zc, n) in pooled.items()}
        series = defaultdict(lambda: ([], []))
        for (model_name, size), sp in sorted(by_model_size.items(), key=lambda x: (x[0][0], x[0][1])):
            series[model_name][0].append(size)
            series[model_name][1].append(sp)
        plot_curves(series, "chunk size / threshold period", "state sparsity (exact-zero fraction)",
                    "Gated BregNet: state sparsity vs. chunk size",
                    os.path.join(args.out_dir, "exp2_chunk_size_sparsity.png"))
        print("\n  State sparsity (pooled exact-zero fraction) by (model, chunk_size):")
        for (model_name, size), sp in sorted(by_model_size.items(), key=lambda x: (x[0][0], x[0][1])):
            print(f"    {model_name:>28}  chunk_size={size:>4}: sparsity={sp:.1%}")

    # ---------------- Experiment 3: save + plot ----------------
    if exp3_curve_records:
        write_csv(exp3_curve_records, os.path.join(args.out_dir, "exp3_chunk_vs_recurrent.csv"),
                  ["model", "source", "layer", "seq", "anchor", "lag", "t", "error"])
        by_model_source_lag = aggregate_mean(exp3_curve_records, ("model", "source", "lag"))
        series = defaultdict(lambda: ([], []))
        for (model_name, source, lag), err in sorted(by_model_source_lag.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
            series[f"{model_name} [{source}]"][0].append(lag)
            series[f"{model_name} [{source}]"][1].append(err)
        plot_curves(series, "lag (tokens after write, multiples of chunk size)",
                    "mean retrieval error  ||S_t k_i - v_i||",
                    "Chunk-mode kernel vs. recurrent-mode simulation",
                    os.path.join(args.out_dir, "exp3_chunk_vs_recurrent.png"))

    if exp3_diff_records:
        write_csv(exp3_diff_records, os.path.join(args.out_dir, "exp3_state_diff.csv"),
                  ["model", "layer", "seq", "t", "diff"])
        by_model_t = aggregate_mean(exp3_diff_records, ("model", "t"), value_key="diff")
        series = defaultdict(lambda: ([], []))
        for (model_name, t), diff in sorted(by_model_t.items(), key=lambda x: (x[0][0], x[0][1])):
            series[model_name][0].append(t)
            series[model_name][1].append(diff)
        plot_curves(series, "token position t (chunk boundary)",
                    "relative state diff  ||S_chunk - S_recurrent|| / ||S_chunk||",
                    "Chunk-kernel vs. recurrent-simulation state agreement",
                    os.path.join(args.out_dir, "exp3_state_diff.png"))

    print(f"\nAll results saved under {args.out_dir}")


if __name__ == "__main__":
    main()
