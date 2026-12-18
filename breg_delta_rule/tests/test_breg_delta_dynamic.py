

import pytest
import torch
import torch.nn.functional as F

from breg_delta_rule.ops import chunk_breg_delta_rule, fused_recurrent_breg_delta_rule
from fla.utils import assert_close, device, device_platform


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'lam', 'scale', 'use_qk_l2norm_in_kernel', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-lam{}-scale{}-{}".format(*test))
        for test in [
            (1, 63, 1, 64, 0.01, 1, False, torch.float16),
            (2, 100, 4, 60, 0.01, 0.1, False, torch.float16),
            (2, 1000, 3, 128, 0.05, 0.1, False, torch.float16),
            (2, 1024, 4, 128, 0.01, 1, True, torch.float16),
            (3, 2000, 4, 128, 0.1, 0.1, False, torch.float16),
            (4, 2048, 8, 64, 0.01, 0.1, False, torch.float16),
        ]
    ],
)
@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
def test_chunk(
    B: int,
    T: int,
    H: int,
    D: int,
    lam: float,
    scale: float,
    use_qk_l2norm_in_kernel: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype)
    k = torch.randn(B, T, H, D, dtype=dtype)
    v = torch.randn(B, T, H, D, dtype=dtype)
    beta = torch.randn(B, T, H, dtype=dtype).sigmoid()
    h0 = torch.randn(B, H, D, D, dtype=torch.float32)
    q, k, v, beta, h0 = map(lambda x: x.to(device), (q, k, v, beta, h0))

    tri, tri_ht = chunk_breg_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else q.clone(),
        k=F.normalize(k.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else k.clone(),
        v=v.clone(),
        beta=beta.clone(),
        lam=lam,
        scale=scale,
        output_final_state=True,
        initial_state=h0.clone(),
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )

    ref, ref_ht = fused_recurrent_breg_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else q.clone(),
        k=F.normalize(k.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else k.clone(),
        v=v.clone(),
        beta=beta.clone(),
        lam=lam,
        scale=scale,
        output_final_state=True,
        initial_state=h0.clone(),
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )

    assert_close('o', ref, tri, 0.006)
    assert_close('ht', ref_ht, tri_ht, 0.006)


@pytest.mark.parametrize(
    ('H', 'D', 'lam', 'cu_seqlens', 'dtype'),
    [
        pytest.param(*test, id="H{}-D{}-lam{}-cu_seqlens{}-{}".format(*test))
        for test in [
            (2, 64, 0.01, [0, 15], torch.float16),
            (3, 60, 0.05, [0, 111, 500], torch.float16),
            (3, 64, 0.01, [0, 256, 500, 900, 1000], torch.float16),
            (4, 100, 0.1, [0, 15, 100, 300, 1200, 1599, 1800, 2000], torch.float16),
        ]
    ],
)
@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
def test_chunk_varlen(
    H: int,
    D: int,
    lam: float,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1
    cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)

    # seq-first required for inputs with variable lengths
    q = torch.randn((1, T, H, D), dtype=dtype)
    k = F.normalize(torch.randn(1, T, H, D, dtype=torch.float32), p=2, dim=-1).to(dtype)
    v = torch.randn((1, T, H, D), dtype=dtype)
    beta = torch.randn(1, T, H, dtype=dtype).sigmoid()
    h0 = torch.randn(N, H, D, D, dtype=dtype)
    q, k, v, beta, h0 = map(lambda x: x.to(device), (q, k, v, beta, h0))

    ref, ref_ht = fused_recurrent_breg_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        beta=beta.clone(),
        lam=lam,
        output_final_state=True,
        initial_state=h0.clone(),
        cu_seqlens=cu_seqlens,
    )

    tri, tri_ht = chunk_breg_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        beta=beta.clone(),
        lam=lam,
        output_final_state=True,
        initial_state=h0.clone(),
        cu_seqlens=cu_seqlens,
    )

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'lam', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-lam{}-{}".format(*test))
        for test in [
            (2, 128, 4, 64, 0.01, torch.float16),
            (2, 256, 4, 128, 0.05, torch.float16),
        ]
    ],
)
@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
def test_per_head_lam_uniform(
    B: int,
    T: int,
    H: int,
    D: int,
    lam: float,
    dtype: torch.dtype,
):
    """Per-head lam tensor with identical entries must match scalar lam."""
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype)
    k = torch.randn(B, T, H, D, dtype=dtype)
    v = torch.randn(B, T, H, D, dtype=dtype)
    beta = torch.randn(B, T, H, dtype=dtype).sigmoid()
    h0 = torch.randn(B, H, D, D, dtype=torch.float32)
    q, k, v, beta, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, beta, h0))
    do = torch.rand_like(v)
    dht = torch.rand_like(h0)

    lam_tensor = torch.full((H,), lam, dtype=torch.float32, device=device)

    # Scalar lam (chunk)
    o_scalar, ht_scalar = chunk_breg_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        beta=beta.clone(),
        lam=lam,
        output_final_state=True,
        initial_state=h0.clone(),
    )
    ((o_scalar * do).sum() + (ht_scalar * dht).sum()).backward(retain_graph=True)
    dq_s, dk_s, dv_s, db_s, dh0_s = q.grad, k.grad, v.grad, beta.grad, h0.grad
    q.grad = k.grad = v.grad = beta.grad = h0.grad = None

    # Per-head tensor lam (chunk) -- same value for all heads
    o_tensor, ht_tensor = chunk_breg_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        beta=beta.clone(),
        lam=lam_tensor,
        output_final_state=True,
        initial_state=h0.clone(),
    )
    ((o_tensor * do).sum() + (ht_tensor * dht).sum()).backward(retain_graph=True)
    dq_t, dk_t, dv_t, db_t, dh0_t = q.grad, k.grad, v.grad, beta.grad, h0.grad
    q.grad = k.grad = v.grad = beta.grad = h0.grad = None

    assert_close('o', o_scalar, o_tensor, 0.005)
    assert_close('ht', ht_scalar, ht_tensor, 0.005)
    assert_close('dq', dq_s, dq_t, 0.005)
    assert_close('dk', dk_s, dk_t, 0.005)
    assert_close('dv', dv_s, dv_t, 0.005)
    assert_close('db', db_s, db_t, 0.005)
    assert_close('dh0', dh0_s, dh0_t, 0.005)

    # Also test fused_recurrent with per-head lam
    o_scalar_r, ht_scalar_r = fused_recurrent_breg_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        beta=beta.clone(),
        lam=lam,
        output_final_state=True,
        initial_state=h0.clone(),
    )
    ((o_scalar_r * do).sum() + (ht_scalar_r * dht).sum()).backward(retain_graph=True)
    dq_sr, dk_sr, dv_sr, db_sr, dh0_sr = q.grad, k.grad, v.grad, beta.grad, h0.grad
    q.grad = k.grad = v.grad = beta.grad = h0.grad = None

    o_tensor_r, ht_tensor_r = fused_recurrent_breg_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        beta=beta.clone(),
        lam=lam_tensor,
        output_final_state=True,
        initial_state=h0.clone(),
    )
    ((o_tensor_r * do).sum() + (ht_tensor_r * dht).sum()).backward(retain_graph=True)
    dq_tr, dk_tr, dv_tr, db_tr, dh0_tr = q.grad, k.grad, v.grad, beta.grad, h0.grad
    q.grad = k.grad = v.grad = beta.grad = h0.grad = None

    assert_close('o (recurrent)', o_scalar_r, o_tensor_r, 0.005)
    assert_close('ht (recurrent)', ht_scalar_r, ht_tensor_r, 0.005)
    assert_close('dq (recurrent)', dq_sr, dq_tr, 0.005)
    assert_close('dk (recurrent)', dk_sr, dk_tr, 0.005)
    assert_close('dv (recurrent)', dv_sr, dv_tr, 0.005)
    assert_close('db (recurrent)', db_sr, db_tr, 0.005)
    assert_close('dh0 (recurrent)', dh0_sr, dh0_tr, 0.005)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-{}".format(*test))
        for test in [
            (2, 128, 4, 64, torch.float16),
            (2, 256, 4, 128, torch.float16),
        ]
    ],
)
@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
def test_per_head_lam_varied(
    B: int,
    T: int,
    H: int,
    D: int,
    dtype: torch.dtype,
):
    """Per-head lam with different values: verify forward+backward runs and produces finite gradients."""
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype)
    k = torch.randn(B, T, H, D, dtype=dtype)
    v = torch.randn(B, T, H, D, dtype=dtype)
    beta = torch.randn(B, T, H, dtype=dtype).sigmoid()
    h0 = torch.randn(B, H, D, D, dtype=torch.float32)
    q, k, v, beta, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, beta, h0))
    do = torch.rand_like(v)
    dht = torch.rand_like(h0)

    lam_tensor = torch.linspace(0.005, 0.05, H, dtype=torch.float32, device=device)

    # Chunk mode with per-head varied lam
    tri, tri_ht = chunk_breg_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        beta=beta.clone(),
        lam=lam_tensor,
        output_final_state=True,
        initial_state=h0.clone(),
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    assert torch.isfinite(tri).all(), "chunk output contains non-finite values"
    assert torch.isfinite(tri_ht).all(), "chunk final state contains non-finite values"
    for name, g in [('dq', q.grad), ('dk', k.grad), ('dv', v.grad), ('db', beta.grad), ('dh0', h0.grad)]:
        assert g is not None and torch.isfinite(g).all(), f"chunk grad {name} is None or non-finite"
    q.grad = k.grad = v.grad = beta.grad = h0.grad = None

    # Fused recurrent mode with per-head varied lam
    ref, ref_ht = fused_recurrent_breg_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        beta=beta.clone(),
        lam=lam_tensor,
        output_final_state=True,
        initial_state=h0.clone(),
    )
    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    assert torch.isfinite(ref).all(), "recurrent output contains non-finite values"
    assert torch.isfinite(ref_ht).all(), "recurrent final state contains non-finite values"
    for name, g in [('dq', q.grad), ('dk', k.grad), ('dv', v.grad), ('db', beta.grad), ('dh0', h0.grad)]:
        assert g is not None and torch.isfinite(g).all(), f"recurrent grad {name} is None or non-finite"
