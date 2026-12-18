# -*- coding: utf-8 -*-

"""
Step-based lambda schedule for BregDeltaNet layers.

Mutates `layer.lam` on each training step according to a linear ramp
between `lam_min` and `lam_base`.  Two strategies are available:
  - small_to_large: ramp from lam_min up to lam_base
  - large_to_small: ramp from lam_base down to lam_min

The callback is a no-op when strategy is "none" or schedule_steps <= 0,
so it is safe to register unconditionally.
"""

from __future__ import annotations

from transformers.trainer_callback import TrainerCallback, TrainerControl, TrainerState
from transformers.training_args import TrainingArguments

from breg_delta_rule.utils.lam_strategy import _collect_breg_layers, _compute_lam
from flame.logging import get_logger

logger = get_logger(__name__)

STRATEGIES = ("none", "small_to_large", "large_to_small")


class LamScheduleCallback(TrainerCallback):
    """Adjusts ``layer.lam`` on every optimiser step according to a linear schedule."""

    def __init__(
        self,
        strategy: str = "none",
        schedule_steps: int = 0,
        min_ratio: float = 0.1,
    ):
        if strategy not in STRATEGIES:
            raise ValueError(f"lam_schedule_strategy must be one of {STRATEGIES}, got '{strategy}'")
        if not 0.0 <= min_ratio <= 1.0:
            raise ValueError(f"lam_schedule_min_ratio must be in [0, 1], got {min_ratio}")

        self.strategy = strategy
        self.schedule_steps = schedule_steps
        self.min_ratio = min_ratio

        self._enabled = strategy != "none" and schedule_steps > 0
        self._layers: list | None = None
        self._lam_bases: list[float] | None = None
        self._logged_start = False
        self._logged_end = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    def _ensure_layers(self, model) -> bool:
        """Lazily discover BregDeltaNet layers. Returns True if any exist."""
        if self._layers is not None:
            return len(self._layers) > 0

        self._layers = _collect_breg_layers(model)
        if not self._layers:
            logger.warning(
                "LamScheduleCallback: no BregDeltaNet layers found — schedule is a no-op."
            )
            return False

        self._lam_bases = [layer.lam for layer in self._layers]
        return True

    def _apply(self, global_step: int) -> None:
        for layer, lam_base in zip(self._layers, self._lam_bases):
            lam_min = lam_base * self.min_ratio
            layer.lam = _compute_lam(lam_base, lam_min, self.strategy, global_step, self.schedule_steps)

    def on_step_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model=None,
        **kwargs,
    ):
        if not self._enabled:
            return

        if model is None:
            return
        if not self._ensure_layers(model):
            return

        self._apply(state.global_step)

        if not self._logged_start:
            logger.info(
                "LamScheduleCallback active: strategy=%s, schedule_steps=%d, "
                "min_ratio=%.4f, lam_bases=%s",
                self.strategy,
                self.schedule_steps,
                self.min_ratio,
                [round(b, 6) for b in self._lam_bases],
            )
            self._logged_start = True

        if not self._logged_end and state.global_step >= self.schedule_steps:
            logger.info(
                "LamScheduleCallback: schedule completed at step %d. "
                "Lambda values are now at their final level.",
                state.global_step,
            )
            self._logged_end = True
