# -*- coding: utf-8 -*-

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from .configuration_kimi import KimiLinearConfig
from .modeling_kimi import (
    KimiLinearModel,
    KimiLinearForCausalLM,
    KimiDeltaAttention,
    KimiMLAAttention,
)
from .configuration_kimi_h2 import KimiLinearH2Config
from .modeling_kimi_h2 import (
    KimiLinearH2Model,
    KimiLinearH2ForCausalLM,
    KimiLinearH2Cache,
)

# Register kimi_linear with transformers
AutoConfig.register("kimi_linear", KimiLinearConfig)
AutoModel.register(KimiLinearConfig, KimiLinearModel)
AutoModelForCausalLM.register(KimiLinearConfig, KimiLinearForCausalLM)

# Register kimi_linear_h2 with transformers
AutoConfig.register("kimi_linear_h2", KimiLinearH2Config)
AutoModel.register(KimiLinearH2Config, KimiLinearH2Model)
AutoModelForCausalLM.register(KimiLinearH2Config, KimiLinearH2ForCausalLM)

__all__ = [
    "KimiLinearConfig",
    "KimiLinearModel",
    "KimiLinearForCausalLM",
    "KimiDeltaAttention",
    "KimiMLAAttention",
    "KimiLinearH2Config",
    "KimiLinearH2Model",
    "KimiLinearH2ForCausalLM",
    "KimiLinearH2Cache",
]

