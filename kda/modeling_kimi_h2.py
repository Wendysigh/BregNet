import math
from typing import TYPE_CHECKING, Any, Optional, Tuple, Union

import torch
import torch.nn as nn
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel

from .configuration_kimi_h2 import KimiLinearH2Config
from .modeling_kimi import KimiDeltaAttention, KimiMLP, KimiRMSNorm

try:
    from fla.models.utils import FLAGenerationMixin
    from fla.modules import FusedCrossEntropyLoss, FusedLinearCrossEntropyLoss
except ImportError:
    raise ImportError("Please run `pip install -U fla-core`")

from breg_delta_rule.models.breg_delta_net_h2.modeling_breg_delta_net_h2 import (
    NoRoPEMultiheadLatentAttention,
)

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack

try:
    from transformers.modeling_layers import GradientCheckpointingLayer
except ImportError:
    from fla.models.modeling_layers import GradientCheckpointingLayer


class KimiLinearH2Cache:
    """
    Unified cache for KDA h2 hybrid model.

    This is a standalone class (not inheriting from FLA Cache) to avoid version
    compatibility issues. It implements:
      - FLA-style update/get_seq_length interface for NoRoPEMultiheadLatentAttention
      - .conv_states / .recurrent_states lists for KimiDeltaAttention
    """

    def __init__(self, config: KimiLinearH2Config) -> None:
        n = config.num_hidden_layers
        # KDA (linear attention) per-layer state
        self.conv_states: list = [None] * n
        self.recurrent_states: list = [None] * n
        # MLA (full attention) per-layer KV state: layer_idx -> (k, v)
        self._mla_states: dict = {}
        self._mla_layers: set = set(config.mla_layers)
        self._num_hidden_layers: int = n
        self._seen_tokens: int = 0

    # ------------------------------------------------------------------ #
    # FLA Cache-compatible interface (used by NoRoPEMultiheadLatentAttention)
    # ------------------------------------------------------------------ #

    def update(
        self,
        attn_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        layer_idx: int = 0,
        offset: Optional[int] = 1,
        cache_kwargs: Optional[dict] = None,
        **_,
    ) -> dict:
        """Append or initialise MLA key/value cache for `layer_idx`."""
        if cache_kwargs is None:
            cache_kwargs = {}
        window_size = cache_kwargs.get("window_size")

        if attn_state is not None:
            if layer_idx not in self._mla_states or self._mla_states[layer_idx] is None:
                if window_size is not None and attn_state[0].shape[1] > window_size:
                    attn_state = tuple(x[:, -window_size:].contiguous() for x in attn_state)
                self._mla_states[layer_idx] = tuple(attn_state)
            else:
                old_k, old_v = self._mla_states[layer_idx]
                input_len = attn_state[0].shape[1]
                if window_size is not None and old_k.shape[1] >= window_size:
                    # Sliding window: roll left and overwrite tail
                    new_k = old_k.roll(-input_len, dims=1)
                    new_k[:, -input_len:] = attn_state[0]
                    new_v = old_v.roll(-input_len, dims=1)
                    new_v[:, -input_len:] = attn_state[1]
                    self._mla_states[layer_idx] = (new_k, new_v)
                else:
                    self._mla_states[layer_idx] = (
                        torch.cat([old_k, attn_state[0]], dim=1),
                        torch.cat([old_v, attn_state[1]], dim=1),
                    )

        if layer_idx == 0 and offset is not None:
            self._seen_tokens += offset

        kv = self._mla_states.get(layer_idx)
        return {"attn_state": kv}

    def get_seq_length(self, layer_idx: Optional[int] = None) -> int:
        """Return cached sequence length.

        If a specific MLA layer_idx is given, return that layer's KV length.
        Otherwise return the length of the first populated MLA layer.
        """
        if layer_idx is not None and layer_idx in self._mla_states:
            kv = self._mla_states[layer_idx]
            return kv[0].shape[1] if kv is not None else 0
        for i in sorted(self._mla_layers):
            kv = self._mla_states.get(i)
            if kv is not None:
                return kv[0].shape[1]
        return 0

    def __len__(self) -> int:
        return len(self._mla_states)

    # ------------------------------------------------------------------ #
    # Beam-search helpers
    # ------------------------------------------------------------------ #

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        for i, kv in self._mla_states.items():
            if kv is not None:
                k, v = kv
                self._mla_states[i] = (
                    k.index_select(0, beam_idx.to(k.device)),
                    v.index_select(0, beam_idx.to(v.device)),
                )
        for i in range(self._num_hidden_layers):
            if self.recurrent_states[i] is not None:
                r = self.recurrent_states[i]
                self.recurrent_states[i] = r.index_select(0, beam_idx.to(r.device))
            if self.conv_states[i] is not None:
                q, k, v = self.conv_states[i]
                d = q.device
                self.conv_states[i] = (
                    q.index_select(0, beam_idx.to(d)),
                    k.index_select(0, beam_idx.to(d)),
                    v.index_select(0, beam_idx.to(d)),
                )

    @property
    def has_previous_state(self) -> bool:
        return any(
            self.recurrent_states[i] is not None
            for i in range(self._num_hidden_layers)
            if i not in self._mla_layers
        )


class KimiLinearH2Block(GradientCheckpointingLayer):
    """Pre-LN block with either KimiDeltaAttention (KDA) or no-RoPE MLA + MLP."""

    def __init__(self, config: KimiLinearH2Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_mla_layer = config.is_mla_layer(layer_idx)

        self.input_layernorm = KimiRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        if self.is_mla_layer:
            self.self_attn = NoRoPEMultiheadLatentAttention(
                hidden_size=config.hidden_size,
                num_heads=config.mla_num_heads,
                q_lora_rank=config.mla_q_lora_rank,
                kv_lora_rank=config.mla_kv_lora_rank,
                qk_nope_head_dim=config.mla_qk_nope_head_dim,
                v_head_dim=config.mla_v_head_dim,
                window_size=config.mla_window_size,
                layer_idx=layer_idx,
            )
        else:
            self.self_attn = KimiDeltaAttention(config=config, layer_idx=layer_idx)

        self.post_attention_layernorm = KimiRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = KimiMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[KimiLinearH2Cache] = None,
        use_cache: Optional[bool] = False,
        output_attentions: Optional[bool] = False,
        **kwargs: "Unpack[dict]",
    ) -> Tuple[torch.FloatTensor, None, Optional[KimiLinearH2Cache]]:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        if self.is_mla_layer:
            # NoRoPEMultiheadLatentAttention uses FLA Cache interface
            hidden_states, _, past_key_values = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=use_cache,
                output_attentions=output_attentions,
                **kwargs,
            )
        else:
            # KimiDeltaAttention uses KimiDynamicCache-style interface (conv_states, recurrent_states)
            hidden_states = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                cache_params=past_key_values,
                **kwargs,
            )

        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states, None, past_key_values


class KimiLinearH2PreTrainedModel(PreTrainedModel):
    config_class = KimiLinearH2Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["KimiLinearH2Block"]
    _supports_cache_class = True
    # Prevents `generate()` from pre-populating `past_key_values` with a plain
    # `DynamicCache` (which lacks `.conv_states`/`.recurrent_states`) before forward
    # runs; mirrors `KimiPreTrainedModel._is_stateful` in modeling_kimi.py so the
    # model's own `KimiLinearH2Cache` gets instantiated instead.
    _is_stateful = True

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif hasattr(module, "reset_parameters"):
            module.reset_parameters()

        # Special init for KimiDeltaAttention sub-parameters
        if isinstance(module, KimiDeltaAttention):
            with torch.no_grad():
                if not getattr(module.A_log, "_is_hf_initialized", False):
                    nn.init.uniform_(module.A_log)
                    module.A_log.data = torch.log(module.A_log.data.abs().clamp(min=1) + 1)
                module.A_log._no_weight_decay = True
                if not getattr(module.dt_bias, "_is_hf_initialized", False):
                    nn.init.zeros_(module.dt_bias)
                module.dt_bias._no_weight_decay = True


class KimiLinearH2Model(KimiLinearH2PreTrainedModel):
    def __init__(self, config: KimiLinearH2Config) -> None:
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [KimiLinearH2Block(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = KimiRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.embed_tokens = value

    def _update_linear_attn_mask(
        self, attention_mask: Optional[torch.Tensor], cache_position: torch.Tensor
    ) -> Optional[torch.Tensor]:
        """
        For KDA layers: disable mask when there is already cached state or when
        all tokens are unmasked (no padding), to avoid unnecessary masking.
        """
        if cache_position[0] > 0:
            return None
        if attention_mask is not None and torch.all(attention_mask == 1):
            return None
        return attention_mask

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        past_key_values: Optional[KimiLinearH2Cache] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else (self.config.use_cache if not self.training else False)
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
        if input_ids is None and inputs_embeds is None:
            raise ValueError("You have to specify either input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = KimiLinearH2Cache(self.config)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens,
                past_seen_tokens + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )

        # The linear (KDA) mask disables padding masking when cached / no padding.
        linear_attn_mask = self._update_linear_attn_mask(attention_mask, cache_position)

        hidden_states = inputs_embeds
        all_hidden_states = () if output_hidden_states else None
        all_attns = () if output_attentions else None

        for layer in self.layers:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            # MLA layers receive the original padding mask; KDA layers receive linear_attn_mask
            layer_mask = attention_mask if layer.is_mla_layer else linear_attn_mask

            hidden_states, attentions, past_key_values = layer(
                hidden_states,
                attention_mask=layer_mask,
                past_key_values=past_key_values,
                use_cache=use_cache,
                output_attentions=output_attentions,
                **kwargs,
            )
            if output_attentions:
                all_attns += (attentions,)

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        if not return_dict:
            return tuple(x for x in [hidden_states, past_key_values, all_hidden_states, all_attns] if x is not None)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
            hidden_states=all_hidden_states,
            attentions=all_attns,
        )


class KimiLinearH2ForCausalLM(KimiLinearH2PreTrainedModel, FLAGenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: KimiLinearH2Config) -> None:
        super().__init__(config)
        self.model = KimiLinearH2Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.criterion = None
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Linear) -> None:
        self.lm_head = new_embeddings

    def set_decoder(self, decoder: KimiLinearH2Model) -> None:
        self.model = decoder

    def get_decoder(self) -> KimiLinearH2Model:
        return self.model

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        past_key_values: Optional[KimiLinearH2Cache] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs[0]
        fuse_linear_and_cross_entropy = self.config.fuse_cross_entropy and self.training

        loss, logits = None, None
        if labels is not None:
            if getattr(self, "criterion", None) is None:
                if fuse_linear_and_cross_entropy:
                    criterion = FusedLinearCrossEntropyLoss()
                elif self.config.fuse_cross_entropy:
                    criterion = FusedCrossEntropyLoss(inplace_backward=True)
                else:
                    criterion = nn.CrossEntropyLoss()
            else:
                criterion = self.criterion

            labels = labels.to(hidden_states.device)
            labels = torch.cat(
                (labels[..., 1:], torch.full_like(labels[:, :1], criterion.ignore_index)), dim=1
            )
            if fuse_linear_and_cross_entropy:
                loss = criterion(hidden_states, labels, self.lm_head.weight, self.lm_head.bias)
                logits = self.lm_head(hidden_states)
            else:
                logits = self.lm_head(hidden_states)
                loss = criterion(logits.view(labels.numel(), -1), labels.view(-1))
        else:
            logits = self.lm_head(hidden_states)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return ((loss,) + output) if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
