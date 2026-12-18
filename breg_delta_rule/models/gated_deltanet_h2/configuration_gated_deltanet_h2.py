from __future__ import annotations

from fla.models.gated_deltanet.configuration_gated_deltanet import GatedDeltaNetConfig


class GatedDeltaNetH2Config(GatedDeltaNetConfig):
    r"""Gated DeltaNet h2: inter-layer hybrid with GatedDeltaNet and no-RoPE MLA layers."""

    model_type = 'gated_deltanet_h2'
    architectures = ["GatedDeltaNetH2ForCausalLM"]

    def __init__(self, **kwargs):
        mla_layers = kwargs.pop('mla_layers', None)
        mla_ratio = int(kwargs.pop('mla_ratio', 4))
        mla_offset = int(kwargs.pop('mla_offset', 3))
        mla_num_heads = kwargs.pop('mla_num_heads', None)
        mla_q_lora_rank = kwargs.pop('mla_q_lora_rank', None)
        mla_kv_lora_rank = int(kwargs.pop('mla_kv_lora_rank', 512))
        mla_qk_nope_head_dim = int(kwargs.pop('mla_qk_nope_head_dim', 128))
        mla_v_head_dim = int(kwargs.pop('mla_v_head_dim', 128))
        mla_window_size = kwargs.pop('mla_window_size', None)
        mla_rope_enabled = bool(kwargs.pop('mla_rope_enabled', False))

        super().__init__(**kwargs)

        if mla_ratio <= 0:
            raise ValueError("`mla_ratio` must be positive")
        if not 0 <= mla_offset < mla_ratio:
            raise ValueError("`mla_offset` must be in [0, mla_ratio)")

        if mla_layers is None:
            mla_layers = [
                layer_idx
                for layer_idx in range(self.num_hidden_layers)
                if layer_idx % mla_ratio == mla_offset
            ]
        else:
            mla_layers = [int(layer_idx) for layer_idx in mla_layers]
            invalid_layers = [
                layer_idx
                for layer_idx in mla_layers
                if layer_idx < 0 or layer_idx >= self.num_hidden_layers
            ]
            if invalid_layers:
                raise ValueError(f"`mla_layers` contains out-of-range indices: {invalid_layers}")

        self.mla_layers = mla_layers
        self.mla_ratio = mla_ratio
        self.mla_offset = mla_offset
        self.mla_num_heads = int(mla_num_heads) if mla_num_heads is not None else int(self.num_heads)
        self.mla_q_lora_rank = None if mla_q_lora_rank is None else int(mla_q_lora_rank)
        self.mla_kv_lora_rank = mla_kv_lora_rank
        self.mla_qk_nope_head_dim = mla_qk_nope_head_dim
        self.mla_v_head_dim = mla_v_head_dim
        self.mla_window_size = mla_window_size
        self.mla_rope_enabled = mla_rope_enabled
        self.model_type = 'gated_deltanet_h2'
