"""Dataset helpers and token-level PPL aggregation for Figure 2 reproduction."""
from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Iterator
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset


LONGBENCH_KEYS = {
    "gov_report": "gov_report",
    "qmsum": "qmsum",
    "narrativeqa": "narrativeqa",
    "qasper": "qasper",
}

HF_DATASETS = {
    "pg19": {
        "path": "fla-hub/pg19",
        "split": "train",
        "columns": ("text",),
    },
    "codeparrot": {
        "path": "codeparrot/codeparrot-clean",
        "split": "train",
        "columns": ("content", "code", "text"),
    },
}

TEXT_COLUMNS = ("context", "article", "document", "text", "input")


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    return int(value)


def _data_dir() -> str:
    root = os.environ.get("LONGBENCH_DATA_ROOT", "").strip()
    if root:
        ap = os.path.abspath(root)
        return os.path.join(ap, "data") if os.path.isdir(os.path.join(ap, "data")) else ap
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "LongBench", "data")


def _tokenizer():
    from transformers import AutoTokenizer

    path = os.environ.get("FIGURE2_TOKENIZER", "").strip()
    if not path:
        raise RuntimeError("Set FIGURE2_TOKENIZER to the tokenizer/checkpoint directory.")
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    return tok


def _first_text(row: dict[str, Any], columns: Iterable[str]) -> str:
    for key in columns:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _iter_longbench_texts(dataset_name: str) -> Iterator[str]:
    key = LONGBENCH_KEYS[dataset_name]
    path = os.path.join(_data_dir(), f"{key}.jsonl")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing LongBench jsonl: {path}")

    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = _first_text(row, TEXT_COLUMNS)
            if text:
                yield text


def _iter_hf_texts(dataset_name: str) -> Iterator[str]:
    cfg = HF_DATASETS[dataset_name]
    path = os.environ.get(f"FIGURE2_{dataset_name.upper()}_PATH", cfg["path"]).strip()
    split = os.environ.get(f"FIGURE2_{dataset_name.upper()}_SPLIT", cfg["split"]).strip()
    streaming = os.environ.get("FIGURE2_HF_STREAMING", "1").strip().lower() not in {"0", "false", "no"}
    ds = load_dataset(path, split=split, streaming=streaming)

    for row in ds:
        text = _first_text(row, cfg["columns"])
        if text:
            yield text


def _iter_texts(dataset_name: str) -> Iterator[str]:
    if dataset_name in LONGBENCH_KEYS:
        yield from _iter_longbench_texts(dataset_name)
    elif dataset_name in HF_DATASETS:
        yield from _iter_hf_texts(dataset_name)
    else:
        known = sorted([*LONGBENCH_KEYS.keys(), *HF_DATASETS.keys()])
        raise ValueError(f"Unknown Figure 2 dataset {dataset_name!r}; expected one of {known}")


def _make_legacy_blocks(texts: Iterable[str], context_length: int, max_blocks: int) -> list[dict[str, Any]]:
    tok = _tokenizer()
    eos = tok.eos_token_id
    buffer: list[int] = []
    rows: list[dict[str, Any]] = []
    docs_seen = 0
    max_source_docs = _env_int("FIGURE2_MAX_SOURCE_DOCS", 0)

    for text in texts:
        docs_seen += 1
        ids = tok(text, add_special_tokens=False, truncation=False)["input_ids"]
        if ids:
            buffer.extend(ids)
            if eos is not None:
                buffer.append(eos)

        while len(buffer) >= context_length:
            block_ids = buffer[:context_length]
            buffer = buffer[context_length:]
            # Decode back to text because lm-eval rolling requests accept strings.
            block_text = tok.decode(block_ids, skip_special_tokens=True)
            rows.append(
                {
                    "text": block_text,
                    "source_docs": docs_seen,
                    "requested_tokens": context_length,
                    "token_count": len(tok(block_text, add_special_tokens=False)["input_ids"]),
                    "char_count": len(block_text),
                }
            )
            if max_blocks > 0 and len(rows) >= max_blocks:
                return rows

        if max_source_docs > 0 and docs_seen >= max_source_docs:
            break

    return rows


def _make_stable_blocks(texts: Iterable[str], context_length: int, max_blocks: int) -> list[dict[str, Any]]:
    tok = _tokenizer()
    eos = tok.eos_token_id
    anchor_length = _env_int("FIGURE2_ANCHOR_LENGTH", 20480)
    target_tokens = _env_int("FIGURE2_TARGET_TOKENS", 2048)
    if context_length > anchor_length:
        raise ValueError(
            f"FIGURE2_CONTEXT_LENGTH={context_length} exceeds FIGURE2_ANCHOR_LENGTH={anchor_length}."
        )
    if context_length < 2:
        raise ValueError("FIGURE2_CONTEXT_LENGTH must be at least 2 tokens.")
    if target_tokens <= 0:
        raise ValueError(
            f"FIGURE2_TARGET_TOKENS={target_tokens} must be positive."
        )

    buffer: list[int] = []
    rows: list[dict[str, Any]] = []
    docs_seen = 0
    anchor_idx = 0
    max_source_docs = _env_int("FIGURE2_MAX_SOURCE_DOCS", 0)

    for text in texts:
        docs_seen += 1
        ids = tok(text, add_special_tokens=False, truncation=False)["input_ids"]
        if ids:
            buffer.extend(ids)
            if eos is not None:
                buffer.append(eos)

        while len(buffer) >= anchor_length:
            anchor_ids = buffer[:anchor_length]
            buffer = buffer[anchor_length:]
            input_ids = anchor_ids[-context_length:]
            target_start = len(input_ids) - target_tokens
            if target_start < 1:
                target_start = 1
            block_text = tok.decode(input_ids, skip_special_tokens=True)
            rows.append(
                {
                    "text": block_text,
                    "input_ids": input_ids,
                    "source_docs": docs_seen,
                    "anchor_index": anchor_idx,
                    "anchor_length": anchor_length,
                    "requested_tokens": context_length,
                    "token_count": len(input_ids),
                    "target_start": target_start,
                    "target_tokens": len(input_ids) - target_start,
                    "target_token_tail": input_ids[target_start:],
                    "char_count": len(block_text),
                }
            )
            anchor_idx += 1
            if max_blocks > 0 and len(rows) >= max_blocks:
                return rows

        if max_source_docs > 0 and docs_seen >= max_source_docs:
            break

    return rows


def _make_blocks(texts: Iterable[str], context_length: int, max_blocks: int) -> list[dict[str, Any]]:
    mode = os.environ.get("FIGURE2_SAMPLING_MODE", "stable").strip().lower()
    if mode == "legacy":
        return _make_legacy_blocks(texts, context_length, max_blocks)
    if mode == "stable":
        return _make_stable_blocks(texts, context_length, max_blocks)
    raise ValueError("FIGURE2_SAMPLING_MODE must be 'stable' or 'legacy'.")


def build_figure2_split(**kwargs: Any) -> DatasetDict:
    dataset_name = (
        kwargs.get("figure2_dataset")
        or os.environ.get("FIGURE2_DATASET")
        or ""
    ).strip()
    context_length = int(
        kwargs.get("context_length")
        or os.environ.get("FIGURE2_CONTEXT_LENGTH")
        or 4096
    )
    max_blocks = int(
        kwargs.get("max_blocks")
        or os.environ.get("FIGURE2_MAX_BLOCKS")
        or 128
    )

    rows = _make_blocks(_iter_texts(dataset_name), context_length, max_blocks)
    if not rows:
        raise RuntimeError(
            f"No {context_length}-token blocks were built for dataset={dataset_name}. "
            "Check data availability or lower FIGURE2_CONTEXT_LENGTH."
        )

    total_tokens = sum(int(r["token_count"]) for r in rows)
    total_target_tokens = sum(int(r.get("target_tokens") or r["token_count"]) for r in rows)
    mode = os.environ.get("FIGURE2_SAMPLING_MODE", "stable").strip().lower()
    print(
        "[figure2_ppl] "
        f"dataset={dataset_name} context_length={context_length} "
        f"mode={mode} blocks={len(rows)} tokens={total_tokens} target_tokens={total_target_tokens} "
        f"avg_tokens={total_tokens / max(len(rows), 1):.1f}"
    )
    return DatasetDict({"test": Dataset.from_list(rows)})


def doc_to_target(doc: dict[str, Any]) -> str:
    return doc["text"]


def process_results(doc: dict[str, Any], results: list[float]) -> dict[str, tuple[float, int]]:
    (loglikelihood,) = results
    token_count = int(doc.get("token_count") or 0)
    if token_count <= 0:
        token_count = len(_tokenizer()(doc["text"], add_special_tokens=False)["input_ids"])
    return {"token_perplexity": (float(loglikelihood), token_count)}


def weighted_token_perplexity(items: list[tuple[float, int]]) -> float:
    total_loglikelihood = sum(float(ll) for ll, _ in items)
    total_tokens = sum(int(tokens) for _, tokens in items)
    if total_tokens <= 0:
        return float("nan")
    return math.exp(-total_loglikelihood / total_tokens)
