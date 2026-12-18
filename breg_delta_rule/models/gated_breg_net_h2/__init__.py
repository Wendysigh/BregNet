from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from breg_delta_rule.models.gated_breg_net_h2.configuration_gated_breg_net_h2 import GatedBregNetH2Config
from breg_delta_rule.models.gated_breg_net_h2.modeling_gated_breg_net_h2 import (
    GatedBregNetH2ForCausalLM,
    GatedBregNetH2Model,
)

AutoConfig.register(GatedBregNetH2Config.model_type, GatedBregNetH2Config, exist_ok=True)
AutoModel.register(GatedBregNetH2Config, GatedBregNetH2Model, exist_ok=True)
AutoModelForCausalLM.register(GatedBregNetH2Config, GatedBregNetH2ForCausalLM, exist_ok=True)

__all__ = ['GatedBregNetH2Config', 'GatedBregNetH2ForCausalLM', 'GatedBregNetH2Model']
