# -*- coding: utf-8 -*-

from __future__ import annotations
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import fla  # noqa
import kda  # noqa: F401 - registers kimi_linear_h2 (KDA-H2 baseline)
import breg_delta_rule.models.breg_delta_net  # noqa: F401 - registers breg_delta_net
import gated_breg_delta_rule.models.gated_breg_net  # noqa: F401 - registers gated_breg_net
import breg_delta_rule.models.breg_delta_net_h2  # noqa: F401 - registers breg_delta_net_h2
import breg_delta_rule.models.gated_breg_net_h2  # noqa: F401 - registers gated_breg_net_h2
import breg_delta_rule.models.gated_deltanet_h2  # noqa: F401 - registers gated_deltanet_h2
from lm_eval.__main__ import cli_evaluate
from lm_eval.api.registry import register_model
from lm_eval.models.huggingface import HFLM

from breg_delta_rule.utils import apply_breg_lam_strategy


@register_model('fla')
class FlashLinearAttentionLMWrapper(HFLM):
    def __init__(self, **kwargs) -> FlashLinearAttentionLMWrapper:

        # TODO: provide options for doing inference with different kernels

        super().__init__(**kwargs)


@register_model('breg_hf')
class BregLambdaHFLMWrapper(HFLM):
    def __init__(
        self,
        breg_lam_strategy: str | None = None,
        breg_lam_schedule_position: float | str | None = None,
        breg_lam_min_ratio: float | str | None = None,
        breg_lam_schedule_steps: int | str | None = None,
        breg_dynamic_lam: bool | str | None = None,
        breg_lam_per_head: bool | str | None = None,
        **kwargs,
    ) -> BregLambdaHFLMWrapper:
        super().__init__(**kwargs)

        strategy = (breg_lam_strategy or os.environ.get("BREG_LAM_STRATEGY", "")).strip()
        if not strategy or strategy in {"none", "preserve"}:
            return

        metadata = apply_breg_lam_strategy(
            self.model,
            strategy=strategy,
            schedule_position=float(
                breg_lam_schedule_position
                if breg_lam_schedule_position is not None
                else os.environ.get("BREG_LAM_SCHEDULE_POSITION", "1.0")
            ),
            min_ratio=float(
                breg_lam_min_ratio
                if breg_lam_min_ratio is not None
                else os.environ.get("BREG_LAM_MIN_RATIO", "0.1")
            ),
            schedule_steps=int(
                breg_lam_schedule_steps
                if breg_lam_schedule_steps is not None
                else os.environ.get("BREG_LAM_SCHEDULE_STEPS", "1000")
            ),
            dynamic_lam=breg_dynamic_lam
            if breg_dynamic_lam is not None
            else os.environ.get("BREG_DYNAMIC_LAM", None),
            lam_per_head=breg_lam_per_head
            if breg_lam_per_head is not None
            else os.environ.get("BREG_LAM_PER_HEAD", None),
        )
        print(f"[breg_hf] applied lambda strategy: {json.dumps(metadata, sort_keys=True)}", file=sys.stderr)


if __name__ == "__main__":
    cli_evaluate()
