
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from breg_delta_rule.models.breg_delta_net.configuration_breg_delta_net import BregDeltaNetConfig
from breg_delta_rule.models.breg_delta_net.modeling_breg_delta_net import BregDeltaNetForCausalLM, BregDeltaNetModel

AutoConfig.register(BregDeltaNetConfig.model_type, BregDeltaNetConfig, exist_ok=True)
AutoModel.register(BregDeltaNetConfig, BregDeltaNetModel, exist_ok=True)
AutoModelForCausalLM.register(BregDeltaNetConfig, BregDeltaNetForCausalLM, exist_ok=True)

__all__ = ['BregDeltaNetConfig', 'BregDeltaNetForCausalLM', 'BregDeltaNetModel']
