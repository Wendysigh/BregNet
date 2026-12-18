from __future__ import annotations

from typing import Any

STRATEGIES = ("fixed", "small_to_large", "large_to_small", "dynamic")


def _compute_lam(
    lam_base: float,
    lam_min: float,
    strategy: str,
    global_step: int,
    schedule_steps: int,
) -> float:
    """Linear lambda ramp between `lam_min` and `lam_base`."""
    p = min(global_step / schedule_steps, 1.0)
    if strategy == "small_to_large":
        return lam_min + (lam_base - lam_min) * p
    if strategy == "large_to_small":
        return lam_base - (lam_base - lam_min) * p
    return lam_base


def _collect_breg_layers(model) -> list:
    """Return all BregDeltaNet layer modules inside `model`."""
    from breg_delta_rule.layers.breg_delta_net import BregDeltaNet
    return [m for m in model.modules() if isinstance(m, BregDeltaNet)]


def _parse_optional_bool(value: bool | str | None) -> bool | None:
    if value is None or isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"", "none", "null"}:
        return None
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"Cannot parse boolean value: {value!r}")


def _strategy_step(schedule_position: float, schedule_steps: int) -> int:
    position = min(max(float(schedule_position), 0.0), 1.0)
    return int(round(position * max(1, int(schedule_steps))))


def _layer_state(layer: Any, index: int) -> dict[str, Any]:
    return {
        "index": index,
        "lam": float(layer.lam),
        "dynamic_lam": bool(getattr(layer, "dynamic_lam", False)),
        "lam_per_head": bool(getattr(layer, "lam_per_head", False)),
    }


def collect_breg_lam_state(model: Any, max_layers: int | None = None) -> dict[str, Any]:
    """Return lightweight lambda metadata for BregDeltaNet layers in a model."""
    layers = _collect_breg_layers(model)
    shown_layers = layers if max_layers is None else layers[:max(0, int(max_layers))]
    return {
        "num_breg_layers": len(layers),
        "layers": [_layer_state(layer, i) for i, layer in enumerate(shown_layers)],
    }


def apply_breg_lam_strategy(
    model: Any,
    strategy: str = "fixed",
    schedule_position: float = 1.0,
    min_ratio: float = 0.1,
    schedule_steps: int = 1000,
    dynamic_lam: bool | str | None = None,
    lam_per_head: bool | str | None = None,
) -> dict[str, Any]:
    """Apply an inference-time lambda strategy to all BregDeltaNet layers.

    The schedule math and layer discovery intentionally reuse the training
    scheduler so inference comparisons match the training-time definitions.
    """
    strategy = str(strategy).strip()
    if strategy not in STRATEGIES:
        raise ValueError(f"breg lambda strategy must be one of {STRATEGIES}, got {strategy!r}")
    if not 0.0 <= float(min_ratio) <= 1.0:
        raise ValueError(f"min_ratio must be in [0, 1], got {min_ratio}")

    layers = _collect_breg_layers(model)
    base_states = getattr(model, "_breg_lam_base_states", None)
    if base_states is None or len(base_states) != len(layers):
        base_states = [_layer_state(layer, i) for i, layer in enumerate(layers)]
        setattr(model, "_breg_lam_base_states", base_states)
    before = [_layer_state(layer, i) for i, layer in enumerate(layers[:4])]
    dynamic_override = _parse_optional_bool(dynamic_lam)
    per_head_override = _parse_optional_bool(lam_per_head)
    step = _strategy_step(schedule_position, schedule_steps)

    for layer, base_state in zip(layers, base_states):
        base_lam = float(base_state["lam"])
        if strategy == "fixed":
            layer.lam = base_lam
            layer.dynamic_lam = bool(dynamic_override) if dynamic_override is not None else False
        elif strategy in {"small_to_large", "large_to_small"}:
            layer.lam = _compute_lam(
                lam_base=base_lam,
                lam_min=base_lam * float(min_ratio),
                strategy=strategy,
                global_step=step,
                schedule_steps=max(1, int(schedule_steps)),
            )
            layer.dynamic_lam = bool(dynamic_override) if dynamic_override is not None else False
        else:
            layer.lam = base_lam
            layer.dynamic_lam = bool(dynamic_override) if dynamic_override is not None else True

        if per_head_override is not None:
            layer.lam_per_head = bool(per_head_override)
        else:
            layer.lam_per_head = bool(base_state["lam_per_head"])

    after = [_layer_state(layer, i) for i, layer in enumerate(layers[:4])]
    metadata = {
        "strategy": strategy,
        "schedule_position": float(schedule_position),
        "schedule_steps": int(schedule_steps),
        "schedule_step": step,
        "min_ratio": float(min_ratio),
        "dynamic_lam_override": dynamic_override,
        "lam_per_head_override": per_head_override,
        "num_breg_layers": len(layers),
        "before_first_layers": before,
        "after_first_layers": after,
    }
    setattr(model, "breg_lam_metadata", metadata)
    if hasattr(model, "config"):
        setattr(model.config, "breg_lam_metadata", metadata)
    return metadata
