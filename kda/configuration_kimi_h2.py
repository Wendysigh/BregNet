# coding=utf-8
from typing import Optional

from transformers.configuration_utils import PretrainedConfig


class KimiLinearH2Config(PretrainedConfig):
    r"""
    KDA h2: inter-layer hybrid with KimiDeltaAttention (KDA kernel) and no-RoPE MLA layers.

    Most layers use KimiDeltaAttention (flash linear attention with KDA kernel).
    Every `mla_ratio`-th layer (offset by `mla_offset`) uses NoRoPEMultiheadLatentAttention
    (full Flash Attention without positional embeddings).
    """

    model_type = "kimi_linear_h2"

    def __init__(
        self,
        vocab_size: int = 32000,
        hidden_size: int = 2048,
        intermediate_size: int = 5632,
        num_hidden_layers: int = 20,
        num_attention_heads: int = 16,
        hidden_act: str = "silu",
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-6,
        use_cache: bool = True,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = True,
        fuse_cross_entropy: bool = True,
        max_position_embeddings: int = 4096,
        # MLA (full attention) layer schedule
        mla_ratio: int = 4,
        mla_offset: int = 3,
        mla_layers: Optional[list] = None,
        mla_num_heads: Optional[int] = None,
        mla_q_lora_rank: Optional[int] = None,
        mla_kv_lora_rank: int = 512,
        mla_qk_nope_head_dim: int = 128,
        mla_v_head_dim: int = 128,
        mla_window_size: Optional[int] = None,
        # KDA (linear attention) layer config
        linear_attn_config: Optional[dict] = None,
        **kwargs,
    ):
        if mla_ratio <= 0:
            raise ValueError("`mla_ratio` must be positive")
        if not 0 <= mla_offset < mla_ratio:
            raise ValueError("`mla_offset` must be in [0, mla_ratio)")

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.fuse_cross_entropy = fuse_cross_entropy
        self.max_position_embeddings = max_position_embeddings

        # Compute MLA layer indices
        if mla_layers is None:
            mla_layers = [
                i for i in range(num_hidden_layers) if i % mla_ratio == mla_offset
            ]
        else:
            mla_layers = [int(i) for i in mla_layers]
            invalid = [i for i in mla_layers if i < 0 or i >= num_hidden_layers]
            if invalid:
                raise ValueError(f"`mla_layers` contains out-of-range indices: {invalid}")

        self.mla_ratio = mla_ratio
        self.mla_offset = mla_offset
        self.mla_layers = mla_layers
        self.mla_num_heads = mla_num_heads if mla_num_heads is not None else num_attention_heads
        self.mla_q_lora_rank = mla_q_lora_rank
        self.mla_kv_lora_rank = mla_kv_lora_rank
        self.mla_qk_nope_head_dim = mla_qk_nope_head_dim
        self.mla_v_head_dim = mla_v_head_dim
        self.mla_window_size = mla_window_size

        # KDA layer config (head_dim, num_heads, short_conv_kernel_size)
        if linear_attn_config is None:
            linear_attn_config = {
                "head_dim": hidden_size // num_attention_heads,
                "num_heads": num_attention_heads,
                "short_conv_kernel_size": 4,
            }
        self.linear_attn_config = linear_attn_config

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    def is_mla_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.mla_layers
