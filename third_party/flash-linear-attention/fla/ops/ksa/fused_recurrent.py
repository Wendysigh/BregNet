# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# Adapted for Koopman State Attention (KSA) with complex-valued spectral evolution

import torch
import triton
import triton.language as tl

from fla.ops.utils.op import exp
from fla.utils import input_guard


@triton.heuristics({
    'USE_INITIAL_STATE': lambda args: args['h0_real'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht_real'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def fused_recurrent_ksa_fwd_kernel(
    q,
    k,
    v,
    gk,        # Decay gate (real part of complex eigenvalue)
    gp,        # Phase gate (imaginary part of complex eigenvalue)
    o,
    h0_real,   # Initial state real part
    h0_imag,   # Initial state imaginary part
    ht_real,   # Final state real part
    ht_imag,   # Final state imaginary part
    cu_seqlens,
    scale,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """
    Forward kernel for fused recurrent KSA.

    Complex state evolution: h = h * exp(gk + i*gp) + k ⊗ v
    where exp(gk + i*gp) = exp(gk) * (cos(gp) + i*sin(gp))

    Using two real states (h_real, h_imag) to represent complex state.
    """
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H

    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T

    # Offset calculations - process all K at once (BK >= K), block only over V
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    # Pointer setup for q, k, gk, gp (all have shape [..., H, K])
    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_gk = gk + (bos * H + i_h) * K + o_k
    p_gp = gp + (bos * H + i_h) * K + o_k

    # Pointer setup for v, o (all have shape [..., H, V])
    p_v = v + (bos * H + i_h) * V + o_v
    p_o = o + (bos * H + i_h) * V + o_v

    # Masks
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    # Initialize TWO hidden states (real and imaginary parts of complex state)
    b_h_real = tl.zeros([BK, BV], dtype=tl.float32)
    b_h_imag = tl.zeros([BK, BV], dtype=tl.float32)

    if USE_INITIAL_STATE:
        p_h0_real = h0_real + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        p_h0_imag = h0_imag + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        b_h_real += tl.load(p_h0_real, mask=mask_h, other=0).to(tl.float32)
        b_h_imag += tl.load(p_h0_imag, mask=mask_h, other=0).to(tl.float32)

    for _ in range(0, T):
        # Load inputs
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32) * scale
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        b_gk = tl.load(p_gk, mask=mask_k, other=0).to(tl.float32)
        b_gp = tl.load(p_gp, mask=mask_k, other=0).to(tl.float32)

        # Compute complex exponential components
        # exp(gk + i*gp) = exp(gk) * (cos(gp) + i*sin(gp))
        b_mag = exp(b_gk)      # [BK] - magnitude/decay
        b_cos = tl.cos(b_gp)   # [BK] - real part of rotation
        b_sin = tl.sin(b_gp)   # [BK] - imaginary part of rotation

        # Complex multiplication: h_new = h * (mag * (cos + i*sin))
        # h_real_new = mag * (h_real * cos - h_imag * sin)
        # h_imag_new = mag * (h_real * sin + h_imag * cos)
        b_h_real_new = b_mag[:, None] * (b_h_real * b_cos[:, None] - b_h_imag * b_sin[:, None])
        b_h_imag_new = b_mag[:, None] * (b_h_real * b_sin[:, None] + b_h_imag * b_cos[:, None])

        # Add k⊗v update (k and v are real, so only affect real part)
        # In the naive impl: kv_i = k_i[..., None].to(complex) * v_i[..., None, :]
        # Since k, v are real, this adds to real part only
        b_kv = b_k[:, None] * b_v[None, :]
        b_h_real = b_h_real_new + b_kv
        b_h_imag = b_h_imag_new  # No imaginary component from real k, v

        # Output: take only real part (as in naive implementation)
        # o = real(q^T @ h_complex) = q^T @ h_real
        b_o = tl.sum(b_h_real * b_q[:, None], 0)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        # Advance pointers
        p_q += H * K
        p_k += H * K
        p_v += H * V
        p_gk += H * K
        p_gp += H * K
        p_o += H * V

    if STORE_FINAL_STATE:
        p_ht_real = ht_real + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        p_ht_imag = ht_imag + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        tl.store(p_ht_real, b_h_real.to(p_ht_real.dtype.element_ty), mask=mask_h)
        tl.store(p_ht_imag, b_h_imag.to(p_ht_imag.dtype.element_ty), mask=mask_h)


def fused_recurrent_ksa_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gk: torch.Tensor,
    gp: torch.Tensor,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Forward pass for fused recurrent KSA.

    Args:
        q: Query tensor [B, T, H, K]
        k: Key tensor [B, T, H, K]
        v: Value tensor [B, T, H, V]
        gk: Decay gate (real part) [B, T, H, K]
        gp: Phase gate (imaginary part) [B, T, H, K]
        scale: Scaling factor (default: 1/sqrt(K))
        initial_state: Initial hidden state [N, H, K, V] (complex64)
        output_final_state: Whether to return final state
        cu_seqlens: Cumulative sequence lengths for variable-length inputs

    Returns:
        o: Output tensor [B, T, H, V]
        final_state: Final hidden state [N, H, K, V] (complex64) or None
    """
    B, T, H, K = q.shape
    V = v.shape[-1]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1

    # Process all K at once (BK >= K), block only over V
    BK = triton.next_power_of_2(K)
    BV = triton.next_power_of_2(V)
    NV = triton.cdiv(V, BV)

    # Allocate output
    o = torch.empty_like(v)

    # Handle initial state (complex -> real, imag)
    if initial_state is not None:
        h0_real = initial_state.real.contiguous()
        h0_imag = initial_state.imag.contiguous()
    else:
        h0_real = None
        h0_imag = None

    # Allocate final state storage
    if output_final_state:
        ht_real = q.new_empty(N, H, K, V, dtype=torch.float32)
        ht_imag = q.new_empty(N, H, K, V, dtype=torch.float32)
    else:
        ht_real = None
        ht_imag = None

    grid = (NV, N * H)
    fused_recurrent_ksa_fwd_kernel[grid](
        q=q,
        k=k,
        v=v,
        gk=gk,
        gp=gp,
        o=o,
        h0_real=h0_real,
        h0_imag=h0_imag,
        ht_real=ht_real,
        ht_imag=ht_imag,
        cu_seqlens=cu_seqlens,
        scale=scale,
        T=T,
        B=B,
        H=H,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        num_warps=1,
        num_stages=1,
    )

    # Combine real and imag into complex final state
    if output_final_state:
        final_state = torch.complex(ht_real, ht_imag)
    else:
        final_state = None

    return o, final_state


class FusedRecurrentKSAFunction(torch.autograd.Function):
    """Autograd function for fused recurrent KSA."""

    @staticmethod
    @input_guard
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gk: torch.Tensor,
        gp: torch.Tensor,
        scale: float = None,
        initial_state: torch.Tensor = None,
        output_final_state: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
    ):
        o, final_state = fused_recurrent_ksa_fwd(
            q=q,
            k=k,
            v=v,
            gk=gk,
            gp=gp,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
        )
        return o, final_state

    @staticmethod
    @input_guard
    def backward(ctx, do, dht):
        raise NotImplementedError(
            "Backward pass for fused recurrent KSA is not implemented yet. "
            "Computing gradients through complex state evolution requires "
            "materializing intermediate states."
        )


def fused_recurrent_ksa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gk: torch.Tensor,
    gp: torch.Tensor,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""
    Fused recurrent Koopman State Attention (KSA) with complex spectral evolution.

    This implements linear attention with complex-valued Koopman states that capture
    spectral evolution through learned eigenvalues. The state evolves through rotation
    and decay in the complex plane:

        h_t = h_{t-1} * exp(gk + i*gp) + k_t ⊗ v_t
        o_t = real(q_t^T @ h_t)

    where exp(gk + i*gp) = exp(gk) * (cos(gp) + i*sin(gp)) represents:
    - gk: magnitude/decay (how fast information is forgotten)
    - gp: phase/rotation (learned periodic patterns)

    Args:
        q (torch.Tensor):
            Queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            Keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            Values of shape `[B, T, H, V]`.
        gk (torch.Tensor):
            Decay gates (real part of eigenvalues) of shape `[B, T, H, K]`.
            Controls exponential decay of hidden state.
        gp (torch.Tensor):
            Phase gates (imaginary part of eigenvalues) of shape `[B, T, H, K]`.
            Controls spectral rotation of hidden state.
        scale (Optional[float]):
            Scale factor for attention scores.
            If not provided, defaults to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[torch.Tensor]):
            Initial complex hidden state of shape `[N, H, K, V]` (dtype: complex64).
            For equal-length sequences, `N` equals batch size `B`.
            Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state of shape `[N, H, K, V]`. Default: `False`.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` for variable-length inputs,
            consistent with FlashAttention API.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, H, V]`.
        final_state (torch.Tensor):
            Final complex hidden state of shape `[N, H, K, V]` (dtype: complex64)
            if `output_final_state=True`, else `None`.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from fla.ops.ksa import fused_recurrent_ksa

        # Basic usage
        >>> B, T, H, K, V = 4, 2048, 4, 64, 64
        >>> q = torch.randn(B, T, H, K, device='cuda')
        >>> k = torch.randn(B, T, H, K, device='cuda')
        >>> v = torch.randn(B, T, H, V, device='cuda')
        >>> gk = F.logsigmoid(torch.randn(B, T, H, K, device='cuda'))  # Decay gates
        >>> gp = torch.randn(B, T, H, K, device='cuda')  # Phase gates
        >>> o, _ = fused_recurrent_ksa(q, k, v, gk, gp)

        # With initial state
        >>> h0 = torch.zeros(B, H, K, V, dtype=torch.complex64, device='cuda')
        >>> o, ht = fused_recurrent_ksa(
        ...     q, k, v, gk, gp,
        ...     initial_state=h0,
        ...     output_final_state=True
        ... )

        # Variable-length sequences
        >>> from einops import rearrange
        >>> q, k, v, gk, gp = map(lambda x: rearrange(x, 'b t ... -> 1 (b t) ...'), (q, k, v, gk, gp))
        >>> cu_seqlens = torch.tensor([0, 2048, 4096, 6144, 8192], dtype=torch.long, device='cuda')
        >>> h0 = torch.zeros(4, H, K, V, dtype=torch.complex64, device='cuda')
        >>> o, ht = fused_recurrent_ksa(
        ...     q, k, v, gk, gp,
        ...     initial_state=h0,
        ...     output_final_state=True,
        ...     cu_seqlens=cu_seqlens
        ... )
    """
    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`. "
                f"Please flatten variable-length inputs before processing."
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}."
            )

    if scale is None:
        scale = k.shape[-1] ** -0.5

    o, final_state = FusedRecurrentKSAFunction.apply(
        q,
        k,
        v,
        gk,
        gp,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens,
    )
    return o, final_state
