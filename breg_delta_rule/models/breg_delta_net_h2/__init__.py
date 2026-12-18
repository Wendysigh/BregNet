from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from breg_delta_rule.models.breg_delta_net_h2.configuration_breg_delta_net_h2 import BregDeltaNetH2Config
from breg_delta_rule.models.breg_delta_net_h2.modeling_breg_delta_net_h2 import BregDeltaNetH2ForCausalLM, BregDeltaNetH2Model

AutoConfig.register(BregDeltaNetH2Config.model_type, BregDeltaNetH2Config, exist_ok=True)
AutoModel.register(BregDeltaNetH2Config, BregDeltaNetH2Model, exist_ok=True)
AutoModelForCausalLM.register(BregDeltaNetH2Config, BregDeltaNetH2ForCausalLM, exist_ok=True)

__all__ = ['BregDeltaNetH2Config', 'BregDeltaNetH2ForCausalLM', 'BregDeltaNetH2Model']
