"""Memory-state sparsity of BregNet / linear-attention checkpoints (Figure 3, Table 7).

Example:
    python evals/analysis/sparsity.py --model <ckpt_or_hf_id> [...] --cache_dir <tokenized SlimPajama> --no_initial
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import torch
import numpy as np
import matplotlib.pyplot as plt
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer

# Register custom model types so AutoModelForCausalLM can load them
import breg_delta_rule.models.breg_delta_net   # breg_delta_net
import breg_delta_rule.models.gated_breg_net_h2  # gated_breg_net_h2
import gated_breg_delta_rule.models.gated_breg_net
import fla.models.delta_net                    # delta_net
from fla.models.utils import Cache


NIAH_TEMPLATE = (
    "Some special magic {type_needle_v} are hidden within the following text. "
    "Make sure to memorize it. I will quiz you about the {type_needle_v} afterwards.\\n"
    "{context}\\n"
    "What are all the special magic {type_needle_v} for {query} mentioned in the provided text?"
)

MODEL_ZOO = {}  # filled from --model: tag -> {checkpoint, config}


def compute_sparsity_metrics(state_tensor, name=""):
    """Compute sparsity metrics for a state tensor [N, H, K, V]."""
    total = state_tensor.numel()

    num_zeros = (state_tensor == 0).sum().item()
    zero_ratio = num_zeros / total

    near_zero_ratios = {}
    for thresh in [1e-4, 0.005, 1e-3, 1e-2]:
        near_zero_ratios[thresh] = (state_tensor.abs() < thresh).sum().item() / total

    l1 = state_tensor.abs().mean().item()
    l2 = state_tensor.pow(2).mean().sqrt().item()
    max_abs = state_tensor.abs().max().item()

    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"  Shape: {list(state_tensor.shape)}, Total elements: {total:,}")
    print(f"  Exact zeros:  {num_zeros:,} ({zero_ratio*100:.2f}%)")
    for t, r in near_zero_ratios.items():
        print(f"  |x| < {t}:   {r*100:.2f}%")
    print(f"  Mean |x|: {l1:.6f},  RMS: {l2:.6f},  Max |x|: {max_abs:.6f}")
    print(f"{'='*60}")
    return {'zero_ratio': zero_ratio, 'near_zero_ratios': near_zero_ratios,
            'l1': l1, 'l2': l2, 'max_abs': max_abs}


def compute_per_head_sparsity(state_tensor, threshold=None):
    """Compute sparsity ratio per head. state_tensor: [N, H, K, V]. Returns list of H floats."""
    num_heads = state_tensor.shape[1]
    ratios = []
    for h in range(num_heads):
        head = state_tensor[:, h]
        total = head.numel()
        if threshold is not None:
            ratios.append((head.abs() < threshold).sum().item() / total)
        else:
            ratios.append((head == 0).sum().item() / total)
    return ratios


def compute_sparsity_ratio(state_tensor, threshold=None):
    """Compute a single sparsity ratio over all elements."""
    total = state_tensor.numel()
    if threshold is not None:
        return (state_tensor.abs() < threshold).sum().item() / total
    return (state_tensor == 0).sum().item() / total


def summarize_current_lambda(model, betas, q_len):
    """Return effective lambda statistics based on each layer's current settings."""
    values = []

    for layer_idx, layer in enumerate(model.model.layers):
        attn = getattr(layer, "attn", None)
        if attn is None or not hasattr(attn, "lam"):
            continue

        lam = attn.lam
        lam_arr = np.asarray(torch.as_tensor(lam).detach().float().cpu().numpy(), dtype=np.float64)
        mode = 'fused_recurrent' if q_len <= 64 else getattr(attn, 'mode', 'chunk')
        infer_chunk = int(getattr(attn, 'infer_chunk', 0))
        dynamic_lam = bool(getattr(attn, 'dynamic_lam', False))
        lam_per_head = bool(getattr(attn, 'lam_per_head', True))
        use_beta = bool(getattr(attn, 'use_beta', False))
        train_context_length = getattr(attn, 'train_context_length', None)

        if dynamic_lam and use_beta and layer_idx in betas:
            beta = betas[layer_idx]  # [B, T, H]
            if lam_per_head:
                layer_lam = lam_arr * beta.mean(dim=(0, 1)).numpy()
            else:
                layer_lam = lam_arr * float(beta.mean().item())
            if mode != 'chunk' and infer_chunk == 0:
                layer_lam = layer_lam / 64.0
        else:
            if mode == 'chunk' or infer_chunk > 0:
                layer_lam = lam_arr
            else:
                layer_lam = lam_arr / 64.0

        if train_context_length is not None and q_len > 1 and q_len > int(train_context_length):
            layer_lam = np.asarray(layer_lam, dtype=np.float64) * (2048.0 / float(q_len))

        layer_arr = np.asarray(layer_lam, dtype=np.float64).reshape(-1)
        values.extend(layer_arr.tolist())

    if not values:
        return None

    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
    }


def summarize_state_quantiles(states, max_samples=200000):
    """Estimate global quantiles over recurrent states across layers.

    Uses sampling to keep memory/runtime bounded on large tensors.
    """
    if not states:
        return {
            "q01": float("nan"),
            "q05": float("nan"),
            "q25": float("nan"),
            "q50": float("nan"),
            "q75": float("nan"),
            "q95": float("nan"),
            "q99": float("nan"),
        }

    flat_list = []
    total = 0
    for s in states.values():
        flat = s.reshape(-1)
        flat_list.append(flat)
        total += int(flat.numel())

    if total <= max_samples:
        merged = torch.cat(flat_list, dim=0).to(torch.float32)
    else:
        sampled = []
        remaining = max_samples
        for i, flat in enumerate(flat_list):
            slots_left = len(flat_list) - i
            take = min(int(flat.numel()), max(1, remaining // slots_left))
            if take >= int(flat.numel()):
                sampled.append(flat.to(torch.float32))
            else:
                idx = torch.randperm(int(flat.numel()))[:take]
                sampled.append(flat[idx].to(torch.float32))
            remaining -= take
        merged = torch.cat(sampled, dim=0)

    qs = torch.quantile(
        merged,
        torch.tensor([0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99], dtype=torch.float32),
    ).cpu().numpy()
    return {
        "q01": float(qs[0]),
        "q05": float(qs[1]),
        "q25": float(qs[2]),
        "q50": float(qs[3]),
        "q75": float(qs[4]),
        "q95": float(qs[5]),
        "q99": float(qs[6]),
    }


def extract_layer_states(model, input_ids, device):
    """Run forward pass and extract recurrent_state + beta from each layer.

    Returns:
        states: dict  layer_idx -> Tensor [N, H, K, V]
        betas:  dict  layer_idx -> Tensor [B, T, H]  (empty if model has no b_proj)
    """
    model.eval()
    betas = {}
    hooks = []

    def _make_beta_hook(layer_idx):
        def hook_fn(module, input, output):
            betas[layer_idx] = output.sigmoid().float().cpu()
        return hook_fn

    for layer_idx, layer in enumerate(model.model.layers):
        attn = layer.attn
        if hasattr(attn, 'b_proj'):
            h = attn.b_proj.register_forward_hook(_make_beta_hook(layer_idx))
            hooks.append(h)

    with torch.no_grad():
        past_key_values = Cache()
        outputs = model(
            input_ids=input_ids.to(device),
            use_cache=True,
            past_key_values=past_key_values,
        )

    for h in hooks:
        h.remove()

    # past_key_values[layer_idx]['recurrent_state'] -> [N, H, K, V]
    states = {}
    for layer_idx in range(model.config.num_hidden_layers):
        if len(past_key_values) > layer_idx:
            s = past_key_values[layer_idx].get('recurrent_state')
            if s is not None:
                states[layer_idx] = s.float().cpu()

    return states, betas


def collate_fn(examples):
    """Simple collator: stack input_ids into a batch tensor."""
    input_ids = []
    for ex in examples:
        ids = ex['input_ids']
        if isinstance(ids, list):
            ids = torch.tensor(ids, dtype=torch.long)
        elif isinstance(ids, np.ndarray):
            ids = torch.from_numpy(ids).long()
        input_ids.append(ids)
    return {'input_ids': torch.stack(input_ids, dim=0)}


def parse_args():
    parser = argparse.ArgumentParser(description="Test sparsity of memory state S in linear attention models.")
    parser.add_argument(
        "--model", type=str, nargs="+", default=[],
        help="Checkpoint path(s) or Hugging Face repo id(s). Pass several to compare in one plot.",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Custom checkpoint path (overrides --model for pretrained weights).",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Custom config path (overrides --model for initial weights).",
    )
    parser.add_argument(
        "--cache_dir", type=str,
        default=None,
        help="Path to the tokenized SlimPajama dataset (training/preprocess.py).",
    )
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for testing.")
    parser.add_argument("--num_batches", type=int, default=5, help="Number of batches to average over.")
    parser.add_argument("--no_initial", action="store_true", help="Skip testing the initial (random) model.")
    parser.add_argument("--save_fig", type=str, default="sparsity.pdf", help="Output path for sparsity plot.")
    parser.add_argument("--threshold", type=float, default=None,
                        help="If set, plot near-zero ratio (|x| < threshold) instead of exact zeros.")
    parser.add_argument("--per_head", action="store_true",
                        help="Enable per-head sparsity & beta analysis with heatmap plots.")
    parser.add_argument("--sparsity_length_test", action="store_true",
                        help="Enable 8k NIAH-3 sparsity-vs-length test (OFF by default).")
    parser.add_argument("--slt_seq_len", type=int, default=8192,
                        help="Target NIAH-3 sequence length for sparsity/length test (default: 8192).")
    parser.add_argument("--slt_prefix_step", type=int, default=1024,
                        help="Prefix step used inside the 8k test (e.g., 1024 => 1k,2k,...,8k).")
    parser.add_argument("--slt_prefix_points", type=str, default=None,
                        help="Optional comma-separated prefix lengths, e.g. '0,512,1024,2048,4096,8192'.")
    parser.add_argument("--slt_num_samples", type=int, default=4,
                        help="Number of synthetic NIAH-3 samples used in sparsity/length test.")
    parser.add_argument("--slt_save_fig", type=str, default="sparsity_length_8k.pdf",
                        help="Output figure path for sparsity/length curve.")
    parser.add_argument("--slt_save_csv", type=str, default="sparsity_length_8k.csv",
                        help="Output CSV path for sparsity/length values.")
    return parser.parse_args()


def build_niah3_input_ids(tokenizer, seq_len, num_samples):
    """Generate a NIAH-3 batch and return padded input_ids [B, T]."""
    from lm_eval.tasks.ruler.prepare_niah import generate_samples, get_haystack

    haystack = get_haystack(type_haystack="essay")
    samples = generate_samples(
        haystack,
        TOKENIZER=tokenizer,
        max_seq_length=seq_len,
        type_haystack="essay",
        type_needle_k="words",
        type_needle_v="uuids",
        template=NIAH_TEMPLATE,
        num_samples=num_samples,
    )

    encoded = []
    max_len = 0
    for s in samples:
        ids = tokenizer(s["input"], add_special_tokens=False).input_ids
        ids_t = torch.tensor(ids, dtype=torch.long)
        encoded.append(ids_t)
        max_len = max(max_len, ids_t.numel())

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0

    padded = []
    for ids_t in encoded:
        pad_len = max_len - ids_t.numel()
        if pad_len > 0:
            pad = torch.full((pad_len,), pad_id, dtype=torch.long)
            ids_t = torch.cat([ids_t, pad], dim=0)
        padded.append(ids_t)
    return torch.stack(padded, dim=0)


def test_niah3_sparsity_growth(
    model_name,
    checkpoint_path,
    device,
    seq_len,
    prefix_step,
    num_samples,
    threshold=None,
    prefix_points=None,
):
    """Test sparsity growth over prefixes of a single NIAH-3 run at target length (default 8k)."""
    print(f"\n{'#'*70}")
    print(f"  MODEL: {model_name}  |  NIAH-3 8K SPARSITY/LENGTH TEST")
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"  Target seq_len: {seq_len}")
    print(f"  Prefix step: {prefix_step}")
    print(f"{'#'*70}")

    model = AutoModelForCausalLM.from_pretrained(
        checkpoint_path, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path, trust_remote_code=True)

    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    per_length = {}

    print(f"\n  [NIAH-3] generating {num_samples} samples at target len={seq_len}")
    input_ids = build_niah3_input_ids(tokenizer, seq_len=seq_len, num_samples=num_samples)
    actual_max_len = int(input_ids.shape[1])
    print(f"  [NIAH-3] generated input_ids shape: {list(input_ids.shape)}")

    target_len = min(seq_len, actual_max_len)
    if target_len <= 0:
        raise ValueError("Generated NIAH-3 input has invalid length.")

    if prefix_points is not None:
        prefix_lengths = sorted({int(x) for x in prefix_points if int(x) >= 0})
        prefix_lengths = [x for x in prefix_lengths if x <= target_len]
        if target_len not in prefix_lengths:
            prefix_lengths.append(target_len)
    else:
        if prefix_step <= 0:
            raise ValueError("prefix_step must be > 0")
        prefix_lengths = list(range(prefix_step, target_len + 1, prefix_step))
        if not prefix_lengths:
            prefix_lengths = [target_len]
        elif prefix_lengths[-1] != target_len:
            prefix_lengths.append(target_len)

    for cur_len in prefix_lengths:
        print(f"\n  [NIAH-3] prefix_len={cur_len}")
        if cur_len == 0:
            lam_stats = summarize_current_lambda(model, betas={}, q_len=0)
            per_length[cur_len] = {
                "layer_ratios": {},
                "mean_ratio": float("nan"),
                "matrix_min": float("nan"),
                "matrix_max": float("nan"),
                "matrix_mean": float("nan"),
                "matrix_q01": float("nan"),
                "matrix_q05": float("nan"),
                "matrix_q25": float("nan"),
                "matrix_q50": float("nan"),
                "matrix_q75": float("nan"),
                "matrix_q95": float("nan"),
                "matrix_q99": float("nan"),
            }
            print("  [NIAH-3] mean sparsity: nan (no tokens at prefix_len=0)")
            print("  [NIAH-3] matrix stats: min=nan, max=nan, mean=nan")
            if lam_stats is not None:
                print(
                    "  [NIAH-3] current lambda: "
                    f"min={lam_stats['min']:.6f}, max={lam_stats['max']:.6f}, mean={lam_stats['mean']:.6f}"
                )
            continue

        states, betas = extract_layer_states(model, input_ids[:, :cur_len], device)
        if not states:
            print("  WARNING: No recurrent states found.")
            continue

        layer_ratios = {}
        global_min = float("inf")
        global_max = float("-inf")
        global_sum = 0.0
        global_count = 0
        for layer_idx, state in states.items():
            layer_ratios[layer_idx] = compute_sparsity_ratio(state, threshold=threshold)
            global_min = min(global_min, float(state.min().item()))
            global_max = max(global_max, float(state.max().item()))
            global_sum += float(state.sum().item())
            global_count += int(state.numel())

        mean_ratio = float(np.mean(list(layer_ratios.values())))
        matrix_mean = global_sum / global_count if global_count > 0 else 0.0
        quantiles = summarize_state_quantiles(states)
        per_length[cur_len] = {
            "layer_ratios": layer_ratios,
            "mean_ratio": mean_ratio,
            "matrix_min": global_min,
            "matrix_max": global_max,
            "matrix_mean": matrix_mean,
            "matrix_q01": quantiles["q01"],
            "matrix_q05": quantiles["q05"],
            "matrix_q25": quantiles["q25"],
            "matrix_q50": quantiles["q50"],
            "matrix_q75": quantiles["q75"],
            "matrix_q95": quantiles["q95"],
            "matrix_q99": quantiles["q99"],
        }
        label = f"|x|<{threshold}" if threshold is not None else "exact zeros"
        print(f"  [NIAH-3] mean sparsity ({label}): {mean_ratio * 100:.2f}%")
        print(
            "  [NIAH-3] matrix stats: "
            f"min={global_min:.6f}, max={global_max:.6f}, mean={matrix_mean:.6f}"
        )
        print(
            "  [NIAH-3] matrix quantiles: "
            f"q01={quantiles['q01']:.6f}, q05={quantiles['q05']:.6f}, "
            f"q25={quantiles['q25']:.6f}, q50={quantiles['q50']:.6f}, "
            f"q75={quantiles['q75']:.6f}, q95={quantiles['q95']:.6f}, q99={quantiles['q99']:.6f}"
        )
        lam_stats = summarize_current_lambda(model, betas, q_len=cur_len)
        if lam_stats is not None:
            print(
                "  [NIAH-3] current lambda: "
                f"min={lam_stats['min']:.6f}, max={lam_stats['max']:.6f}, mean={lam_stats['mean']:.6f}"
            )

    del model
    torch.cuda.empty_cache()

    return {
        "seq_lengths": sorted(per_length.keys()),
        "per_length": per_length,
    }


def test_model(model_name, checkpoint_path, config_path, dataloader, num_batches, device,
               test_initial=True, per_head=False, threshold=None):
    """Test sparsity for a single model (pretrained + optionally initial)."""
    print(f"\n{'#'*70}")
    print(f"  MODEL: {model_name}")
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"  Config:     {config_path}")
    print(f"{'#'*70}")

    # ---------- Load pretrained model ----------
    print(f"\nLoading pretrained model [{model_name}] ...")
    pretrained_model = AutoModelForCausalLM.from_pretrained(
        checkpoint_path, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)

    # ---------- Load randomly initialized model (epoch 0) ----------
    initial_model = None
    if test_initial and config_path:
        print(f"Loading initial (random) model [{model_name}] ...")
        config = AutoConfig.from_pretrained(config_path, trust_remote_code=True)
        initial_model = AutoModelForCausalLM.from_config(config).to(torch.bfloat16).to(device)

    # ---------- Run over multiple batches and accumulate ----------
    num_layers = pretrained_model.config.num_hidden_layers
    pretrained_all = {l: [] for l in range(num_layers)}
    initial_all = {l: [] for l in range(num_layers)}
    beta_all = {l: [] for l in range(num_layers)}

    for batch_idx, batch in enumerate(dataloader):
        if batch_idx >= num_batches:
            break
        input_ids = batch['input_ids']
        print(f"  Batch {batch_idx + 1}/{num_batches}  |  input_ids shape: {list(input_ids.shape)}")

        pre_states, pre_betas = extract_layer_states(pretrained_model, input_ids, device)
        for layer_idx in range(num_layers):
            if layer_idx in pre_states:
                pretrained_all[layer_idx].append(pre_states[layer_idx])
            if layer_idx in pre_betas:
                beta_all[layer_idx].append(pre_betas[layer_idx])

        if initial_model is not None:
            init_states, _ = extract_layer_states(initial_model, input_ids, device)
            for layer_idx in range(num_layers):
                if layer_idx in init_states:
                    initial_all[layer_idx].append(init_states[layer_idx])

    # ---------- Compare sparsity ----------
    print(f"\n{'='*70}")
    print(f"  [{model_name}] LAYER-BY-LAYER SPARSITY  (over {num_batches} batches)")
    print(f"{'='*70}")

    pretrained_metrics = {}
    initial_metrics = {}
    for layer_idx in range(num_layers):
        if pretrained_all[layer_idx]:
            s_pre = torch.cat(pretrained_all[layer_idx], dim=0)
            pretrained_metrics[layer_idx] = compute_sparsity_metrics(
                s_pre, f"Layer {layer_idx} - PRETRAINED [{model_name}]")
        if initial_all[layer_idx]:
            s_init = torch.cat(initial_all[layer_idx], dim=0)
            initial_metrics[layer_idx] = compute_sparsity_metrics(
                s_init, f"Layer {layer_idx} - INITIAL [{model_name}]")

    # ---------- Per-head analysis ----------
    per_head_sparsity = {}
    per_head_beta = {}
    if per_head:
        print(f"\n  [{model_name}] PER-HEAD ANALYSIS")
        for layer_idx in range(num_layers):
            if pretrained_all[layer_idx]:
                s = torch.cat(pretrained_all[layer_idx], dim=0)
                per_head_sparsity[layer_idx] = compute_per_head_sparsity(s, threshold)
            if beta_all[layer_idx]:
                b = torch.cat(beta_all[layer_idx], dim=0)  # [total_B, T, H]
                per_head_beta[layer_idx] = b.mean(dim=(0, 1)).tolist()
        if per_head_sparsity:
            layers = sorted(per_head_sparsity.keys())
            num_heads = len(per_head_sparsity[layers[0]])
            label = f"|x|<{threshold}" if threshold else "exact zeros"
            print(f"  Sparsity ({label}) per head  [layer x head]:")
            header = "  Layer " + " ".join(f"H{h:>2d}" for h in range(num_heads))
            print(header)
            for l in layers:
                vals = " ".join(f"{v*100:5.1f}" for v in per_head_sparsity[l])
                print(f"  {l:5d} {vals}")
        if per_head_beta:
            print(f"\n  Mean beta (sigmoid) per head:")
            for l in sorted(per_head_beta.keys()):
                vals = " ".join(f"{v:.3f}" for v in per_head_beta[l])
                print(f"  Layer {l:3d}: {vals}")

    del pretrained_model
    if initial_model is not None:
        del initial_model
    torch.cuda.empty_cache()

    return {
        "pretrained": pretrained_metrics,
        "initial": initial_metrics,
        "per_head_sparsity": per_head_sparsity,
        "per_head_beta": per_head_beta,
    }


def plot_sparsity(all_results, save_path="sparsity.pdf", threshold=None):
    """Plot per-layer sparsity for all models.
    If threshold is None, plot exact zero ratio; otherwise plot near-zero ratio at given threshold.
    """
    fig, ax = plt.subplots(figsize=(8, 4))

    for model_name, result in all_results.items():
        metrics = result["pretrained"]
        if not metrics:
            continue
        layers = sorted(metrics.keys())
        if threshold is not None:
            ratios = [metrics[l]["near_zero_ratios"][threshold] * 100 for l in layers]
        else:
            ratios = [metrics[l]["zero_ratio"] * 100 for l in layers]
        ax.plot(layers, ratios, marker="o", markersize=3, linewidth=1.5, label=model_name)

    ax.set_xlabel("Layer Index")
    ylabel = f"Sparsity % (|x| < {threshold})" if threshold else "Sparsity % (exact zeros)"
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    print(f"Sparsity plot saved to {save_path}")
    plt.close(fig)


def plot_per_head(all_results, save_path="per_head_sparsity.pdf", threshold=None):
    """Plot per-head sparsity heatmap, beta heatmap, and beta-vs-sparsity scatter for each model."""
    for model_name, result in all_results.items():
        ph_sparsity = result.get("per_head_sparsity", {})
        ph_beta = result.get("per_head_beta", {})
        if not ph_sparsity:
            continue

        layers = sorted(ph_sparsity.keys())
        num_heads = len(ph_sparsity[layers[0]])
        sparsity_mat = np.array([ph_sparsity[l] for l in layers]) * 100

        has_beta = bool(ph_beta)
        ncols = 3 if has_beta else 1
        fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, max(4, len(layers) * 0.25 + 1)))
        if ncols == 1:
            axes = [axes]

        label = f"|x|<{threshold}" if threshold else "exact zeros"

        im0 = axes[0].imshow(sparsity_mat, aspect='auto', cmap='viridis', interpolation='nearest')
        axes[0].set_xlabel("Head")
        axes[0].set_ylabel("Layer")
        axes[0].set_yticks(range(len(layers)))
        axes[0].set_yticklabels(layers)
        axes[0].set_title(f"Sparsity % ({label})")
        fig.colorbar(im0, ax=axes[0], shrink=0.8)

        if has_beta:
            beta_mat = np.array([ph_beta[l] for l in layers])

            im1 = axes[1].imshow(beta_mat, aspect='auto', cmap='magma', interpolation='nearest')
            axes[1].set_xlabel("Head")
            axes[1].set_ylabel("Layer")
            axes[1].set_yticks(range(len(layers)))
            axes[1].set_yticklabels(layers)
            axes[1].set_title("Mean β (sigmoid)")
            fig.colorbar(im1, ax=axes[1], shrink=0.8)

            for l in layers:
                axes[2].scatter(
                    ph_beta[l],
                    [s * 100 for s in ph_sparsity[l]],
                    s=12, alpha=0.6,
                    label=f"L{l}" if l % max(1, len(layers) // 6) == 0 else None,
                )
            axes[2].set_xlabel("Mean β")
            axes[2].set_ylabel(f"Sparsity % ({label})")
            axes[2].set_title("β vs Sparsity")
            axes[2].legend(fontsize=6, ncol=2, frameon=False)

        fig.suptitle(model_name, fontsize=12, fontweight='bold')
        fig.tight_layout()
        base, ext = os.path.splitext(save_path)
        out = f"{base}_{model_name}{ext}"
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        fig.savefig(out, dpi=200, bbox_inches="tight")
        print(f"Per-head plot saved to {out}")
        plt.close(fig)


def plot_niah3_growth(growth_results, save_path="niah3_sparsity_growth.pdf", threshold=None):
    """Plot NIAH-3 sparsity growth curve for each model."""
    fig, ax = plt.subplots(figsize=(8, 4))

    for model_name, result in growth_results.items():
        per_length = result.get("per_length", {})
        seq_lengths = sorted(per_length.keys())
        if not seq_lengths:
            continue
        ratios = [per_length[l]["mean_ratio"] * 100 for l in seq_lengths]
        ax.plot(seq_lengths, ratios, marker="o", markersize=4, linewidth=1.8, label=model_name)

    ax.set_xlabel("Input Sequence Length")
    ylabel = f"Mean Layer Sparsity % (|x| < {threshold})" if threshold is not None else "Mean Layer Sparsity % (exact zeros)"
    ax.set_ylabel(ylabel)
    ax.set_title("NIAH-3 Sparsity Growth")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    print(f"NIAH-3 growth plot saved to {save_path}")
    plt.close(fig)


def save_niah3_growth_csv(growth_results, save_path="sparsity_length_8k.csv"):
    """Save sparsity/length values as CSV for easy plotting and run-to-run comparison."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    with open(save_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "model",
            "prefix_len",
            "mean_sparsity",
            "mean_sparsity_percent",
            "matrix_min",
            "matrix_max",
            "matrix_mean",
            "matrix_q01",
            "matrix_q05",
            "matrix_q25",
            "matrix_q50",
            "matrix_q75",
            "matrix_q95",
            "matrix_q99",
        ])

        for model_name in sorted(growth_results.keys()):
            per_length = growth_results[model_name].get("per_length", {})
            for prefix_len in sorted(per_length.keys()):
                mean_ratio = float(per_length[prefix_len]["mean_ratio"])
                writer.writerow([
                    model_name,
                    int(prefix_len),
                    mean_ratio,
                    mean_ratio * 100.0,
                    float(per_length[prefix_len].get("matrix_min", 0.0)),
                    float(per_length[prefix_len].get("matrix_max", 0.0)),
                    float(per_length[prefix_len].get("matrix_mean", 0.0)),
                    float(per_length[prefix_len].get("matrix_q01", float("nan"))),
                    float(per_length[prefix_len].get("matrix_q05", float("nan"))),
                    float(per_length[prefix_len].get("matrix_q25", float("nan"))),
                    float(per_length[prefix_len].get("matrix_q50", float("nan"))),
                    float(per_length[prefix_len].get("matrix_q75", float("nan"))),
                    float(per_length[prefix_len].get("matrix_q95", float("nan"))),
                    float(per_length[prefix_len].get("matrix_q99", float("nan"))),
                ])

    print(f"NIAH-3 growth CSV saved to {save_path}")


def main():
    args = parse_args()
    for path in args.model:
        MODEL_ZOO[os.path.basename(path.rstrip("/"))] = {"checkpoint": path, "config": path}
    args.model = list(MODEL_ZOO)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if args.sparsity_length_test:
        prefix_points = None
        if args.slt_prefix_points:
            prefix_points = []
            for token in args.slt_prefix_points.split(','):
                token = token.strip()
                if not token:
                    continue
                try:
                    val = int(token)
                except ValueError as exc:
                    raise ValueError(f"Invalid value in --slt_prefix_points: {token}") from exc
                if val < 0:
                    raise ValueError("--slt_prefix_points values must be >= 0")
                prefix_points.append(val)

        growth_results = {}

        if args.checkpoint:
            growth_results["custom"] = test_niah3_sparsity_growth(
                model_name="custom",
                checkpoint_path=args.checkpoint,
                device=device,
                seq_len=args.slt_seq_len,
                prefix_step=args.slt_prefix_step,
                num_samples=args.slt_num_samples,
                threshold=args.threshold,
                prefix_points=prefix_points,
            )
        else:
            for model_name in args.model:
                if model_name not in MODEL_ZOO:
                    print(f"WARNING: Unknown model '{model_name}'. Available: {list(MODEL_ZOO.keys())}")
                    continue
                entry = MODEL_ZOO[model_name]
                growth_results[model_name] = test_niah3_sparsity_growth(
                    model_name=model_name,
                    checkpoint_path=entry["checkpoint"],
                    device=device,
                    seq_len=args.slt_seq_len,
                    prefix_step=args.slt_prefix_step,
                    num_samples=args.slt_num_samples,
                    threshold=args.threshold,
                    prefix_points=prefix_points,
                )

        if growth_results:
            plot_niah3_growth(growth_results, save_path=args.slt_save_fig, threshold=args.threshold)
            save_niah3_growth_csv(growth_results, save_path=args.slt_save_csv)
        return

    print(f"Loading dataset from {args.cache_dir} ...")
    dataset = load_from_disk(args.cache_dir)
    dataset = dataset.shuffle(seed=42)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate_fn)
    print(f"Dataset size: {len(dataset)} samples")

    all_results = {}

    if args.checkpoint:
        result = test_model(
            model_name="custom",
            checkpoint_path=args.checkpoint,
            config_path=args.config,
            dataloader=dataloader,
            num_batches=args.num_batches,
            device=device,
            test_initial=not args.no_initial and args.config is not None,
            per_head=args.per_head,
            threshold=args.threshold,
        )
        all_results["custom"] = result
    else:
        for model_name in args.model:
            if model_name not in MODEL_ZOO:
                print(f"WARNING: Unknown model '{model_name}'. Available: {list(MODEL_ZOO.keys())}")
                continue
            entry = MODEL_ZOO[model_name]
            result = test_model(
                model_name=model_name,
                checkpoint_path=entry["checkpoint"],
                config_path=entry["config"],
                dataloader=dataloader,
                num_batches=args.num_batches,
                device=device,
                test_initial=not args.no_initial,
                per_head=args.per_head,
                threshold=args.threshold,
            )
            all_results[model_name] = result

    if all_results:
        plot_sparsity(all_results, save_path=args.save_fig, threshold=args.threshold)
        if args.per_head:
            base, ext = os.path.splitext(args.save_fig)
            plot_per_head(all_results, save_path=f"{base}_per_head{ext}", threshold=args.threshold)


if __name__ == '__main__':
    main()