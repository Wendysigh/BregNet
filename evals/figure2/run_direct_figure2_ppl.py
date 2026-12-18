#!/usr/bin/env python3
"""Token-level perplexity vs. position on long documents (Figure 2)."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from contextlib import nullcontext
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import fla  # noqa: F401
import breg_delta_rule.models.breg_delta_net  # noqa: F401
import breg_delta_rule.models.breg_delta_net_h2  # noqa: F401
import breg_delta_rule.models.gated_breg_net_h2  # noqa: F401
import breg_delta_rule.models.gated_deltanet_h2  # noqa: F401
import gated_breg_delta_rule.models.gated_breg_net  # noqa: F401
import figure2_ppl_utils as data_utils


def _device_map() -> str | dict[str, str] | None:
    value = os.environ.get("FIGURE2_DEVICE_MAP", "").strip()
    if value:
        return value
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if "," in visible:
        return "auto"
    return None


def _load_model(model_path: str):
    dtype = torch.bfloat16
    device_map = _device_map()
    kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "torch_dtype": dtype,
    }
    if device_map is not None:
        kwargs["device_map"] = device_map
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs).eval()
    if device_map is None:
        device = os.environ.get("FIGURE2_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
    return model


def _model_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _ids_and_target_start(tokenizer, doc: dict[str, Any]) -> tuple[torch.Tensor, int] | None:
    if "input_ids" in doc and doc["input_ids"]:
        ids = torch.tensor(doc["input_ids"], dtype=torch.long)
    else:
        ids = tokenizer(doc["text"], add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    if ids.shape[-1] < 2:
        return None
    target_start = int(doc.get("target_start") or 1)
    target_start = max(1, min(target_start, ids.shape[-1] - 1))
    return ids, target_start


def _score_batch(
    model,
    ids: torch.Tensor,
    target_start: int,
    bucket_size: int,
    autocast,
) -> tuple[float, int, list[tuple[int, float, int]]]:
    ids = ids.to(_model_device(model))
    with torch.no_grad(), autocast:
        outputs = model(input_ids=ids, use_cache=False)
        logits = outputs.logits[:, target_start - 1:-1, :].float()
        labels = ids[:, target_start:]
        token_nlls = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            reduction="none",
        ).view_as(labels)
        loss = token_nlls.sum()
    token_count = int(labels.numel())
    loss_value = float(loss.detach().cpu())
    bucket_stats: list[tuple[int, float, int]] = []
    for start in range(0, token_nlls.shape[1], bucket_size):
        end = min(start + bucket_size, token_nlls.shape[1])
        actual_end_pos = target_start + end - 1
        bucket_end = ((actual_end_pos - 1) // bucket_size + 1) * bucket_size
        bucket_loss = float(token_nlls[:, start:end].sum().detach().cpu())
        bucket_tokens = int(labels[:, start:end].numel())
        bucket_stats.append((bucket_end, bucket_loss, bucket_tokens))
    del ids, outputs, logits, labels, token_nlls, loss
    return loss_value, token_count, bucket_stats


def _flush_batch(
    model,
    batch: list[torch.Tensor],
    target_start: int,
    bucket_size: int,
    autocast,
) -> tuple[float, int, list[tuple[int, float, int]]]:
    if not batch:
        return 0.0, 0, []
    ids = torch.stack(batch, dim=0)
    return _score_batch(model, ids, target_start, bucket_size, autocast)


def _evaluate(
    model,
    tokenizer,
    dataset,
    max_samples: int | None,
    batch_size: int,
    bucket_size: int,
) -> dict[str, Any]:
    total_nll = 0.0
    total_tokens = 0
    samples = 0
    bucket_nll: dict[int, float] = {}
    bucket_tokens: dict[int, int] = {}
    batch: list[torch.Tensor] = []
    batch_target_start: int | None = None
    batch_size = max(1, batch_size)
    bucket_size = max(1, bucket_size)
    autocast = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if torch.cuda.is_available()
        else nullcontext()
    )

    for doc in dataset:
        if max_samples is not None and samples >= max_samples:
            break
        item = _ids_and_target_start(tokenizer, doc)
        if item is None:
            continue
        ids, target_start = item

        should_flush = (
            bool(batch)
            and (
                batch_target_start != target_start
                or batch[0].shape[-1] != ids.shape[-1]
                or len(batch) >= batch_size
            )
        )
        if should_flush:
            loss_value, token_count, bucket_stats = _flush_batch(
                model, batch, int(batch_target_start), bucket_size, autocast
            )
            total_nll += loss_value
            total_tokens += token_count
            for bucket_end, loss, tokens in bucket_stats:
                bucket_nll[bucket_end] = bucket_nll.get(bucket_end, 0.0) + loss
                bucket_tokens[bucket_end] = bucket_tokens.get(bucket_end, 0) + tokens
            print(
                f"[figure2_ppl] samples={samples} scored_tokens={token_count} "
                f"context_tokens={batch[0].shape[-1]} target_start={batch_target_start} "
                f"running_ppl={math.exp(total_nll / max(total_tokens, 1)):.4f}",
                flush=True,
            )
            batch = []
            batch_target_start = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        batch.append(ids)
        batch_target_start = target_start
        samples += 1

    if batch:
        loss_value, token_count, bucket_stats = _flush_batch(
            model, batch, int(batch_target_start), bucket_size, autocast
        )
        total_nll += loss_value
        total_tokens += token_count
        for bucket_end, loss, tokens in bucket_stats:
            bucket_nll[bucket_end] = bucket_nll.get(bucket_end, 0.0) + loss
            bucket_tokens[bucket_end] = bucket_tokens.get(bucket_end, 0) + tokens
        print(
            f"[figure2_ppl] samples={samples} scored_tokens={token_count} "
            f"context_tokens={batch[0].shape[-1]} target_start={batch_target_start} "
            f"running_ppl={math.exp(total_nll / max(total_tokens, 1)):.4f}",
            flush=True,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if total_tokens <= 0:
        raise RuntimeError("No tokens evaluated.")
    position_perplexities = [
        {
            "context_length": bucket_end,
            "token_perplexity": math.exp(bucket_nll[bucket_end] / bucket_tokens[bucket_end]),
            "total_tokens": bucket_tokens[bucket_end],
        }
        for bucket_end in sorted(bucket_nll)
        if bucket_tokens.get(bucket_end, 0) > 0
    ]
    return {
        "token_perplexity": math.exp(total_nll / total_tokens),
        "position_perplexities": position_perplexities,
        "total_nll": total_nll,
        "total_tokens": total_tokens,
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--model_tag", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--context_length", type=int, required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=int(os.environ.get("FIGURE2_BATCH_SIZE", "1")))
    parser.add_argument("--bucket_size", type=int, default=int(os.environ.get("FIGURE2_BUCKET_SIZE", "1024")))
    args = parser.parse_args()

    os.environ.setdefault("FIGURE2_TOKENIZER", args.model_path)
    os.environ.setdefault("FIGURE2_DATASET", args.dataset)
    os.environ.setdefault("FIGURE2_CONTEXT_LENGTH", str(args.context_length))

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = _load_model(args.model_path)

    split = data_utils.build_figure2_split(
        figure2_dataset=args.dataset,
        context_length=args.context_length,
        max_blocks=int(os.environ.get("FIGURE2_MAX_BLOCKS", "128")),
    )["test"]
    metrics = _evaluate(model, tokenizer, split, args.max_samples, args.batch_size, args.bucket_size)
    task_name = f"figure2_ppl_{args.dataset}"
    output = {
        "results": {
            task_name: {
                "token_perplexity": metrics["token_perplexity"],
                "position_perplexities": metrics["position_perplexities"],
                "total_tokens": metrics["total_tokens"],
                "samples": metrics["samples"],
            }
        },
        "config": {
            "model_tag": args.model_tag,
            "model_path": args.model_path,
            "dataset": args.dataset,
            "context_length": args.context_length,
            "runner": "direct",
            "sampling_mode": os.environ.get("FIGURE2_SAMPLING_MODE", "stable"),
            "anchor_length": os.environ.get("FIGURE2_ANCHOR_LENGTH", "20480"),
            "target_tokens": os.environ.get("FIGURE2_TARGET_TOKENS", "2048"),
            "batch_size": args.batch_size,
            "bucket_size": args.bucket_size,
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    with open(args.output_path, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, sort_keys=True)
    print(f"Wrote {args.output_path}")


if __name__ == "__main__":
    main()
