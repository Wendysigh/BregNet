"""Smoke tests for GatedBregNet ops and config."""

import pytest
import torch

from gated_breg_delta_rule.models.gated_breg_net import GatedBregNetConfig, GatedBregNetForCausalLM


def test_from_config_param_count():
    cfg = GatedBregNetConfig(
        vocab_size=320,
        hidden_size=128,
        num_hidden_layers=2,
        num_heads=4,
        head_dim=32,
        expand_v=1.0,
        lam=0.01,
    )
    m = GatedBregNetForCausalLM(cfg)
    n = sum(p.numel() for p in m.parameters())
    assert n > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_chunk_gated_breg_net_forward():
    from gated_breg_delta_rule.ops import chunk_gated_breg_net

    B, T, H, K, V = 2, 128, 4, 32, 32
    q = torch.randn(B, T, H, K, device="cuda", dtype=torch.bfloat16)
    k = torch.nn.functional.normalize(
        torch.randn(B, T, H, K, device="cuda", dtype=torch.bfloat16), p=2, dim=-1
    )
    v = torch.randn(B, T, H, V, device="cuda", dtype=torch.bfloat16)
    beta = torch.rand(B, T, H, device="cuda", dtype=torch.bfloat16).sigmoid()
    g = torch.nn.functional.logsigmoid(torch.rand(B, T, H, device="cuda", dtype=torch.bfloat16))
    h0 = torch.randn(B, H, K, V, device="cuda", dtype=torch.bfloat16)
    o, ht = chunk_gated_breg_net(
        q, k, v, g, beta, lam=0.01, initial_state=h0, output_final_state=True, use_qk_l2norm_in_kernel=True
    )
    assert o.shape == (B, T, H, V)
    assert ht.shape == (B, H, K, V)
