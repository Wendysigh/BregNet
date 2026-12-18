
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from gated_breg_delta_rule.models.gated_breg_net.configuration_gated_breg_net import GatedBregNetConfig
from gated_breg_delta_rule.models.gated_breg_net.modeling_gated_breg_net import GatedBregNetForCausalLM, GatedBregNetModel

AutoConfig.register(GatedBregNetConfig.model_type, GatedBregNetConfig, exist_ok=True)
AutoModel.register(GatedBregNetConfig, GatedBregNetModel, exist_ok=True)
AutoModelForCausalLM.register(GatedBregNetConfig, GatedBregNetForCausalLM, exist_ok=True)

__all__ = ['GatedBregNetConfig', 'GatedBregNetForCausalLM', 'GatedBregNetModel']
