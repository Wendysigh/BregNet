import json
import os
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import breg_delta_rule.models.breg_delta_net  # noqa: F401
from breg_delta_rule.layers import breg_delta_net as breg_layer_mod


def _write_debug_log(debug_log_path: str | None, payload: dict) -> None:
    if not debug_log_path:
        return
    out_path = Path(debug_log_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _build_niah_like_prompt(tokenizer, target_tokens: int) -> str:
    base = (
        "Some special magic numbers are hidden in this text. "
        "One of the special magic numbers for alpha is: 314159. "
        "One of the special magic numbers for beta is: 271828. "
        "Remember these values and answer exactly when asked. "
    )
    out = []
    while True:
        out.append(base)
        text = "".join(out)
        n_tokens = len(tokenizer(text, add_special_tokens=False).input_ids)
        if n_tokens >= target_tokens:
            return text


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="This debug test needs CUDA for realistic NIAH-like 8k runs.")
def test_cached_generation_niah8k_uses_infer_chunk(monkeypatch):
    """
    Deep integration check: run real HF cached generation on a long prompt (8k by default)
    and verify fused recurrent calls preserve infer_chunk/start_step semantics.

    Required env var:
    - BREG_NIAH_MODEL_PATH: checkpoint path used in eval runs.

    Optional env vars:
    - BREG_NIAH_SEQ_LEN: default 8192
    - BREG_NIAH_MAX_NEW_TOKENS: default 32
    - BREG_NIAH_DTYPE: one of bf16/fp16/fp32 (default bf16)
    - BREG_NIAH_DEBUG_LOG: JSON output path for trace artifact
    - BREG_NIAH_BREAK_ON_DECODE: set to 1 to trigger breakpoint on first decode call
    """
    model_path = os.getenv("BREG_NIAH_MODEL_PATH")
    if not model_path:
        pytest.skip("Set BREG_NIAH_MODEL_PATH to run long-context cached-generation integration debug.")

    seq_len = int(os.getenv("BREG_NIAH_SEQ_LEN", "8192"))
    max_new_tokens = int(os.getenv("BREG_NIAH_MAX_NEW_TOKENS", "32"))
    dtype_name = os.getenv("BREG_NIAH_DTYPE", "bf16").lower()
    debug_log_path = os.getenv("BREG_NIAH_DEBUG_LOG")
    break_on_decode = os.getenv("BREG_NIAH_BREAK_ON_DECODE", "0") == "1"

    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    if dtype_name not in dtype_map:
        raise ValueError(f"Unsupported BREG_NIAH_DTYPE={dtype_name}. Use one of {sorted(dtype_map)}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        dtype=dtype_map[dtype_name],
    ).eval().cuda()

    prompt = _build_niah_like_prompt(tokenizer, target_tokens=seq_len)
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"][:, :seq_len].cuda()
    attention_mask = torch.ones_like(input_ids, device=input_ids.device)
    prefill_len = int(input_ids.shape[1])

    call_log = []
    hit_breakpoint = {"done": False}
    orig_impl = breg_layer_mod.fused_recurrent_breg_delta_rule

    def traced_fused_recurrent_breg_delta_rule(*args, **kwargs):
        q = kwargs.get("q")
        if q is None:
            if not args:
                raise ValueError("Expected `q` in kwargs or args for fused recurrent trace wrapper.")
            q = args[0]
        infer_chunk = int(kwargs.get("infer_chunk", 64))
        start_step = int(kwargs.get("start_step", 0))
        flush_at_end = bool(kwargs.get("flush_at_end", True))
        q_len = int(q.shape[1])

        call_log.append(
            {
                "infer_chunk": infer_chunk,
                "start_step": start_step,
                "flush_at_end": flush_at_end,
                "q_len": q_len,
            }
        )

        if break_on_decode and not hit_breakpoint["done"] and start_step > 0:
            hit_breakpoint["done"] = True
            breakpoint()

        return orig_impl(*args, **kwargs)

    monkeypatch.setattr(breg_layer_mod, "fused_recurrent_breg_delta_rule", traced_fused_recurrent_breg_delta_rule)

    configured_infer_chunk = int(getattr(model.config, "infer_chunk"))

    generation_error = None
    try:
        with torch.no_grad():
            _ = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True,
                do_sample=False,
                max_new_tokens=max_new_tokens,
            )
    except Exception as exc:
        generation_error = repr(exc)

    summary = {
        "model_path": model_path,
        "seq_len": prefill_len,
        "max_new_tokens": max_new_tokens,
        "configured_infer_chunk": configured_infer_chunk,
        "num_calls": len(call_log),
        "generation_error": generation_error,
        "first_12_calls": call_log[:12],
        "last_12_calls": call_log[-12:],
    }
    _write_debug_log(debug_log_path, summary)

    if generation_error is not None:
        pytest.fail(f"Generation failed before validation: {generation_error}")

    prefill_calls = [x for x in call_log if x["start_step"] == 0 and x["q_len"] > 1]
    decode_calls = [x for x in call_log if x["q_len"] == 1 and x["start_step"] > 0]
    decode_steps = [x["start_step"] for x in decode_calls]

    validation_error = None
    try:
        assert call_log, "Expected fused recurrent path to be executed during generation."
        assert {entry["infer_chunk"] for entry in call_log} == {configured_infer_chunk}
        assert all(not entry["flush_at_end"] for entry in call_log)
        assert prefill_calls, "Did not observe long-context prefill call."
        assert decode_calls, "Did not observe cached decode calls (q_len==1)."
        assert min(decode_steps) >= prefill_len
        assert decode_steps == sorted(decode_steps)
    except Exception as exc:
        validation_error = repr(exc)
        raise
    finally:
        summary.update(
            {
                "num_prefill_calls": len(prefill_calls),
                "num_decode_calls": len(decode_calls),
                "min_decode_start_step": min(decode_steps) if decode_steps else None,
                "max_decode_start_step": max(decode_steps) if decode_steps else None,
                "validation_error": validation_error,
            }
        )
        _write_debug_log(debug_log_path, summary)
