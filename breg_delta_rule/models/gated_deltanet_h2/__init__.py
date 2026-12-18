from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from breg_delta_rule.models.gated_deltanet_h2.configuration_gated_deltanet_h2 import GatedDeltaNetH2Config
from breg_delta_rule.models.gated_deltanet_h2.modeling_gated_deltanet_h2 import (
    GatedDeltaNetH2ForCausalLM,
    GatedDeltaNetH2Model,
)

AutoConfig.register(GatedDeltaNetH2Config.model_type, GatedDeltaNetH2Config, exist_ok=True)
AutoModel.register(GatedDeltaNetH2Config, GatedDeltaNetH2Model, exist_ok=True)
AutoModelForCausalLM.register(GatedDeltaNetH2Config, GatedDeltaNetH2ForCausalLM, exist_ok=True)

__all__ = ['GatedDeltaNetH2Config', 'GatedDeltaNetH2ForCausalLM', 'GatedDeltaNetH2Model']
