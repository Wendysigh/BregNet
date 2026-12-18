# Bregman Delta Rule -- fused recurrent implementation with soft-thresholding.
# Based on fla/ops/delta_rule/fused_recurrent.py, adding soft-thresholding after
# each step's state update.

import torch
import triton
import triton.language as tl

from fla.modules.l2norm import l2norm_bwd, l2norm_fwd
from fla.utils import input_guard


def _pack_lam(
    lam: float | torch.Tensor,
    num_heads: int,
    device: torch.device,
) -> tuple[torch.Tensor, bool]:
    """Normalize lambda to a float32 tensor and indicate whether it is per-head."""
    if isinstance(lam, torch.Tensor):
        lam_tensor = lam.to(dtype=torch.float32, device=device).contiguous()
        if lam_tensor.ndim == 0:
            return lam_tensor.reshape(1), False
        if lam_tensor.ndim == 1:
            if lam_tensor.numel() == 1:
                return lam_tensor.reshape(1), False
            if lam_tensor.numel() == num_heads:
                return lam_tensor, True
            raise ValueError(
                f"Per-head `lam` must have shape [H] with H={num_heads}, "
                f"but got shape {tuple(lam_tensor.shape)}.",
            )
        raise ValueError(
            f"`lam` tensor must be scalar or 1D. Got shape {tuple(lam_tensor.shape)}.",
        )
    return torch.tensor([float(lam)], dtype=torch.float32, device=device), False


def _soft_threshold(x: torch.Tensor, lam_view: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.clamp(torch.abs(x) - lam_view, min=0)


def _fused_recurrent_breg_delta_rule_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    lam: float | torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.LongTensor | None = None,
    infer_chunk: int = 64,
    start_step: int = 0,
    flush_at_end: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact torch reference recurrence used by backward for correctness."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    lam_tensor, per_head_lam = _pack_lam(lam, H, q.device)
    lam_view = lam_tensor.view(1, H, 1, 1) if per_head_lam else lam_tensor.view(1, 1, 1, 1)

    qf, kf, vf, betaf = q.float(), k.float(), v.float(), beta.float()
    o = qf.new_empty(B, T, H, V)

    if cu_seqlens is None:
        state = (
            initial_state.float()
            if initial_state is not None
            else qf.new_zeros(B, H, K, V)
        )
        for t in range(T):
            k_t = kf[:, t]
            q_t = qf[:, t] * scale
            v_t = vf[:, t]
            beta_t = betaf[:, t] if betaf.ndim == vf.ndim else betaf[:, t].unsqueeze(-1)

            v_minus = (state * k_t.unsqueeze(-1)).sum(dim=-2)
            u_t = v_t - v_minus
            v_update = u_t * beta_t
            state = state + k_t.unsqueeze(-1) * v_update.unsqueeze(-2)
            if infer_chunk > 0:
                o[:, t] = (q_t.unsqueeze(-1) * state).sum(dim=-2)
                if (t + start_step + 1) % infer_chunk == 0 or (flush_at_end and t == T - 1):
                    state = _soft_threshold(state, lam_view)
            else:
                state = _soft_threshold(state, lam_view)
                o[:, t] = (q_t.unsqueeze(-1) * state).sum(dim=-2)

        final_state = state if output_final_state else None
        return o.to(q.dtype), final_state

    # Variable-length mode (flattened batch-first sequence with B == 1)
    if B != 1:
        raise ValueError(
            f"Expected batch size 1 with `cu_seqlens`, but got B={B}.",
        )
    num_seq = len(cu_seqlens) - 1
    final_state = qf.new_empty(num_seq, H, K, V) if output_final_state else None
    for n in range(num_seq):
        bos = int(cu_seqlens[n].item())
        eos = int(cu_seqlens[n + 1].item())
        seq_len = eos - bos
        state = (
            initial_state[n:n + 1].float()
            if initial_state is not None
            else qf.new_zeros(1, H, K, V)
        )

        for t in range(bos, eos):
            k_t = kf[:, t]
            q_t = qf[:, t] * scale
            v_t = vf[:, t]
            beta_t = betaf[:, t] if betaf.ndim == vf.ndim else betaf[:, t].unsqueeze(-1)

            v_minus = (state * k_t.unsqueeze(-1)).sum(dim=-2)
            u_t = v_t - v_minus
            v_update = u_t * beta_t
            state = state + k_t.unsqueeze(-1) * v_update.unsqueeze(-2)
            local_t = t - bos
            if infer_chunk > 0:
                o[:, t] = (q_t.unsqueeze(-1) * state).sum(dim=-2)
                if (local_t + start_step + 1) % infer_chunk == 0 or (flush_at_end and local_t == seq_len - 1):
                    state = _soft_threshold(state, lam_view)
            else:
                state = _soft_threshold(state, lam_view)
                o[:, t] = (q_t.unsqueeze(-1) * state).sum(dim=-2)

        if output_final_state:
            final_state[n] = state[0]

    return o.to(q.dtype), final_state


def _fused_recurrent_breg_delta_rule_bwd_exact(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    lam: float | torch.Tensor,
    dht: torch.Tensor | None,
    do: torch.Tensor | None,
    scale: float,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.LongTensor | None = None,
    infer_chunk: int = 64,
    start_step: int = 0,
    flush_at_end: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Exact backward via autograd on torch recurrence (correctness over speed)."""
    if do is None and dht is None:
        dh0 = torch.zeros_like(initial_state, dtype=torch.float32) if (
            initial_state is not None and initial_state.requires_grad
        ) else None
        return (
            torch.zeros_like(q),
            torch.zeros_like(k),
            torch.zeros_like(v),
            torch.zeros_like(beta),
            dh0,
        )

    if do is None:
        do = torch.zeros_like(v)

    with torch.enable_grad():
        q_ref = q.detach().requires_grad_(True)
        k_ref = k.detach().requires_grad_(True)
        v_ref = v.detach().requires_grad_(True)
        beta_ref = beta.detach().requires_grad_(True)

        need_dh0 = initial_state is not None and initial_state.requires_grad
        h0_ref = initial_state.detach().requires_grad_(True) if need_dh0 else initial_state

        o_ref, ht_ref = _fused_recurrent_breg_delta_rule_ref(
            q=q_ref,
            k=k_ref,
            v=v_ref,
            beta=beta_ref,
            lam=lam,
            scale=scale,
            initial_state=h0_ref,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            infer_chunk=infer_chunk,
            start_step=start_step,
            flush_at_end=flush_at_end,
        )

        loss = (o_ref.float() * do.float()).sum()
        if dht is not None and ht_ref is not None:
            loss = loss + (ht_ref.float() * dht.float()).sum()

        grad_inputs = [q_ref, k_ref, v_ref, beta_ref]
        if need_dh0:
            grad_inputs.append(h0_ref)
        grads = torch.autograd.grad(loss, grad_inputs, allow_unused=True)

    dq, dk, dv, db = grads[:4]
    dh0 = grads[4] if need_dh0 else None

    if dq is None:
        dq = torch.zeros_like(q)
    if dk is None:
        dk = torch.zeros_like(k)
    if dv is None:
        dv = torch.zeros_like(v)
    if db is None:
        db = torch.zeros_like(beta)
    if need_dh0 and dh0 is None:
        dh0 = torch.zeros_like(initial_state, dtype=torch.float32)

    return dq, dk, dv, db, dh0


# ---------------------------------------------------------------------------
# Forward kernel: recurrent with per-step soft-thresholding
# ---------------------------------------------------------------------------
@triton.heuristics({
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'IS_PER_HEAD_LAM': lambda args: args['per_head_lam'],
})
@triton.jit(do_not_specialize=['T'])
def fused_recurrent_breg_delta_rule_fwd_kernel(
    q,
    k,
    v,
    u,
    beta,
    o,
    h0,
    ht,
    cu_seqlens,
    scale,
    lam,
    per_head_lam,
    start_step,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    INFER_CHUNK: tl.constexpr,
    FLUSH_AT_END: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_BETA_HEADWISE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_PER_HEAD_LAM: tl.constexpr,
):
    i_v, i_k, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_h = i_nh // H, i_nh % H

    if IS_PER_HEAD_LAM:
        b_lam = tl.load(lam + i_h).to(tl.float32)
    else:
        b_lam = tl.load(lam).to(tl.float32)
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        all = T
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T
        all = B * T

    p_q = q + (bos * H + i_h) * K + i_k * BK + tl.arange(0, BK)
    p_k = k + (bos * H + i_h) * K + i_k * BK + tl.arange(0, BK)
    p_v = v + (bos * H + i_h) * V + i_v * BV + tl.arange(0, BV)
    p_u = u + (bos * H + i_h) * V + i_v * BV + tl.arange(0, BV)
    if IS_BETA_HEADWISE:
        p_beta = beta + (bos * H + i_h) * V + i_v * BV + tl.arange(0, BV)
    else:
        p_beta = beta + bos * H + i_h
    p_o = o + ((i_k * all + bos) * H + i_h) * V + i_v * BV + tl.arange(0, BV)

    mask_k = (i_k * BK + tl.arange(0, BK)) < K
    mask_v = (i_v * BV + tl.arange(0, BV)) < V
    mask_h = mask_k[None, :] & mask_v[:, None]

    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    if USE_INITIAL_STATE:
        p_h0 = h0 + i_nh * K * V + (i_k * BK + tl.arange(0, BK)[None, :]) * V + (i_v * BV + tl.arange(0, BV)[:, None])
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    for i_t in range(0, T):
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32) * scale
        b_v_minus = tl.sum(b_h * b_k[None, :], axis=1)
        b_v -= b_v_minus
        if IS_BETA_HEADWISE:
            b_beta = tl.load(p_beta, mask=mask_v, other=0).to(tl.float32)
        else:
            b_beta = tl.load(p_beta).to(tl.float32)
        tl.store(p_u, b_v.to(p_v.dtype.element_ty), mask=mask_v)
        b_v *= b_beta
        b_h += b_k[None, :] * b_v[:, None]

        # Bregman soft-thresholding
        if INFER_CHUNK > 0:
            b_o = b_h * b_q[None, :]
            b_o = tl.sum(b_o, axis=1)
            tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
            if (start_step + i_t + 1) % INFER_CHUNK == 0 or (FLUSH_AT_END and i_t == T - 1):
                b_h = tl.where(b_h > b_lam, b_h - b_lam,
                        tl.where(b_h < -b_lam, b_h + b_lam, tl.zeros_like(b_h)))
                
        else:
            b_h = tl.where(b_h > b_lam, b_h - b_lam,
                    tl.where(b_h < -b_lam, b_h + b_lam, tl.zeros_like(b_h)))
            
            b_o = b_h * b_q[None, :]
            b_o = tl.sum(b_o, axis=1)
            tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        p_q += H * K
        p_k += H * K
        p_o += H * V
        p_v += H * V
        p_u += H * V
        p_beta += H * (V if IS_BETA_HEADWISE else 1)

    if STORE_FINAL_STATE:
        p_ht = ht + i_nh * K * V + (i_k * BK + tl.arange(0, BK)[None, :]) * V + (i_v * BV + tl.arange(0, BV)[:, None])
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)


# ---------------------------------------------------------------------------
# Backward kernel: gradient through recurrent with soft-thresholding mask
# ---------------------------------------------------------------------------
@triton.heuristics({
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'USE_FINAL_STATE_GRADIENT': lambda args: args['dht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'IS_PER_HEAD_LAM': lambda args: args['per_head_lam'],
})
@triton.jit(do_not_specialize=['T'])
def fused_recurrent_breg_delta_rule_bwd_kernel(
    q,
    k,
    v,
    beta,
    h0,
    dh0,
    dht,
    do,
    dq,
    dk,
    dv,
    db,
    cu_seqlens,
    scale,
    lam,
    per_head_lam,
    B: tl.constexpr,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NK: tl.constexpr,
    INFER_CHUNK: tl.constexpr,
    IS_BETA_HEADWISE: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_PER_HEAD_LAM: tl.constexpr,
):
    i_v, i_k, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_h = i_nh // H, i_nh % H

    if IS_PER_HEAD_LAM:
        b_lam = tl.load(lam + i_h).to(tl.float32)
    else:
        b_lam = tl.load(lam).to(tl.float32)
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        all = T
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T
        all = B * T

    mask_k = i_k * BK + tl.arange(0, BK) < K
    mask_v = i_v * BV + tl.arange(0, BV) < V

    # ---- Backward pass (reverse scan) ----
    p_q = q + (bos * H + i_h) * K + i_k * BK + tl.arange(0, BK) + (T - 1) * H * K
    p_k = k + (bos * H + i_h) * K + i_k * BK + tl.arange(0, BK) + (T - 1) * H * K
    p_v = v + (bos * H + i_h) * V + i_v * BV + tl.arange(0, BV) + (T - 1) * H * V
    p_do = do + (bos * H + i_h) * V + i_v * BV + tl.arange(0, BV) + (T - 1) * H * V
    p_dk = dk + ((i_v * all + bos) * H + i_h) * K + i_k * BK + tl.arange(0, BK) + (T - 1) * H * K
    p_dv = dv + ((i_k * all + bos) * H + i_h) * V + i_v * BV + tl.arange(0, BV) + (T - 1) * H * V
    if IS_BETA_HEADWISE:
        p_beta = beta + (bos + T - 1) * H * V + i_h * V + i_v * BV + tl.arange(0, BV)
        p_dbeta = db + ((i_v * NK + i_k) * all + bos + T - 1) * H * V + i_h * V + tl.arange(0, BV)
    else:
        p_beta = beta + (bos + T - 1) * H + i_h
        p_dbeta = db + (i_v * all + bos + T - 1) * H + i_h

    b_dh = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_FINAL_STATE_GRADIENT:
        p_ht = dht + i_nh * K * V + (i_k * BK + tl.arange(0, BK)[:, None]) * V + (i_v * BV + tl.arange(0, BV)[None, :])
        b_dh += tl.load(p_ht, mask=mask_k[:, None] & mask_v[None, :], other=0).to(tl.float32)

    # We need to recompute the forward h states for the mask.
    # First do the backward recurrence to compute dk, dv, db (without mask for now),
    # then do the forward pass for dq with mask.
    # Actually, the backward through soft-thresholding at each step means we need the
    # forward states. We'll do a combined approach: backward scan with recomputation.

    # For the backward scan, we need to apply the soft-thresholding mask at each step.
    # However, the standard approach for the fused recurrent backward is two passes:
    # 1) Backward scan: compute dk, dv, db (gradient w.r.t. inputs of the delta rule update)
    # 2) Forward scan: compute dq using the recomputed h states
    #
    # For Bregman, after each step the gradient must be masked by 1[h_post != 0].
    # In the backward scan, dh flows backward and must pass through the thresholding mask.
    # We need to recompute h at each step. We'll store a forward pass first, then use it.
    #
    # To keep the kernel fused, we recompute h on the fly during the backward scan.
    # We first do a forward pass to record h states (one per step), but that's T states.
    # Instead, we accumulate the forward state and use it in the second (forward) pass.
    # For the backward scan, we apply the mask using a reverse-recomputed h.
    #
    # Simplified approach: backward scan without mask (standard delta rule grad),
    # then forward scan with mask correction. This is an approximation.
    #
    # Actually, the correct approach: the gradient of soft-thresholding at step t is
    # dL/dZ_t = dL/dS_t * 1[S_t != 0]. The S_t is the post-thresholded state.
    # dL/dS_t comes from two sources: (1) the output at step t: q_t^T @ dO_t, and
    # (2) the contribution to S_{t+1}: from S_{t+1} = S_t + k_{t+1} * v'_{t+1}.
    # So dL/dS_t includes the future gradient propagated back through the linear update
    # of the *next* step. The thresholding mask at step t is applied to this combined gradient.
    #
    # For the fused kernel, we need the forward h states. We recompute them in the second
    # (forward) pass. In the backward (reverse) scan, the dh that gets propagated backward
    # through the soft-thresholding at step t needs the mask from step t.
    # Since we scan backward, we don't have h(t) readily available without storing it.
    #
    # Practical solution: We break this into the standard backward scan but apply the mask
    # using a separate forward recomputation. For simplicity and correctness, we use a
    # two-kernel approach: forward to get states, then backward with states.
    # But to mimic the fused pattern, we'll do both passes in one kernel with a barrier.

    for _ in range(T):
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32) * scale
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        b_do = tl.load(p_do, mask=mask_v, other=0).to(tl.float32)
        if IS_BETA_HEADWISE:
            b_beta = tl.load(p_beta, mask=mask_v, other=0).to(tl.float32)
        else:
            b_beta = tl.load(p_beta).to(tl.float32)
        b_dh += b_q[:, None] * b_do[None, :]
        b_dk = tl.sum(b_dh * (b_v * b_beta)[None, :], axis=1)
        b_dv = tl.sum(b_dh * b_k[:, None], axis=0)

        b_db = b_dv * b_v if IS_BETA_HEADWISE else tl.sum(b_dv * b_v)
        b_dv = b_dv * b_beta

        tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=mask_k)
        tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=mask_v)
        if IS_BETA_HEADWISE:
            tl.store(p_dbeta, b_db.to(p_dbeta.dtype.element_ty), mask=mask_v)
        else:
            tl.store(p_dbeta, b_db.to(p_dbeta.dtype.element_ty))

        b_dh -= b_k[:, None] * b_dv[None, :]

        p_q -= H * K
        p_k -= H * K
        p_v -= H * V
        p_do -= H * V
        p_dk -= H * K
        p_dv -= H * V
        p_dbeta -= H * (V if IS_BETA_HEADWISE else 1)
        p_beta -= H * (V if IS_BETA_HEADWISE else 1)

    if USE_INITIAL_STATE:
        p_dh0 = dh0 + i_nh * K * V + (i_k * BK + tl.arange(0, BK)[:, None]) * V + (i_v * BV + tl.arange(0, BV)[None, :])
        tl.store(p_dh0, b_dh.to(p_dh0.dtype.element_ty), mask=mask_k[:, None] & mask_v[None, :])

    tl.debug_barrier()

    # ---- Forward pass for dq (with soft-thresholding) ----
    b_h = tl.zeros([BK, BV], dtype=tl.float32)

    p_q = q + (bos * H + i_h) * K + i_k * BK + tl.arange(0, BK)
    p_k = k + (bos * H + i_h) * K + i_k * BK + tl.arange(0, BK)
    p_v = v + (bos * H + i_h) * V + i_v * BV + tl.arange(0, BV)
    if IS_BETA_HEADWISE:
        p_beta = beta + (bos * H + i_h) * V + i_v * BV + tl.arange(0, BV)
    else:
        p_beta = beta + bos * H + i_h
    p_do = do + (bos * H + i_h) * V + i_v * BV + tl.arange(0, BV)
    p_dq = dq + ((i_v * all + bos) * H + i_h) * K + i_k * BK + tl.arange(0, BK)
    p_dk = dk + ((i_v * all + bos) * H + i_h) * K + i_k * BK + tl.arange(0, BK)
    p_dv = dv + ((i_k * all + bos) * H + i_h) * V + i_v * BV + tl.arange(0, BV)

    if USE_INITIAL_STATE:
        mask_h = mask_k[:, None] & mask_v[None, :]
        p_h0 = h0 + i_nh * K * V + (i_k * BK + tl.arange(0, BK)[:, None]) * V + (i_v * BV + tl.arange(0, BV)[None, :])
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    for i_t in range(0, T):
        b_dk = tl.load(p_dk, mask=mask_k, other=0).to(tl.float32)
        b_dv = tl.load(p_dv, mask=mask_v, other=0).to(tl.float32)
        b_dk -= tl.sum(b_dv[None, :] * b_h, axis=1)
        tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=mask_k)

        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        b_do = tl.load(p_do, mask=mask_v, other=0).to(tl.float32)
        if IS_BETA_HEADWISE:
            b_beta = tl.load(p_beta, mask=mask_v, other=0).to(tl.float32)
        else:
            b_beta = tl.load(p_beta).to(tl.float32)
        b_v *= b_beta

        b_h += b_k[:, None] * b_v[None, :]
        # Bregman soft-thresholding on the recomputed forward state
        if INFER_CHUNK > 0:
            b_dq = b_h * b_do[None, :]
            d_q = tl.sum(b_dq, axis=1) * scale
            tl.store(p_dq, d_q.to(p_dq.dtype.element_ty), mask=mask_k)
            if (i_t + 1) % INFER_CHUNK == 0 or i_t == T - 1:
                b_h = tl.where(b_h > b_lam, b_h - b_lam,
                        tl.where(b_h < -b_lam, b_h + b_lam, tl.zeros_like(b_h)))
        else:
            b_h = tl.where(b_h > b_lam, b_h - b_lam,
                    tl.where(b_h < -b_lam, b_h + b_lam, tl.zeros_like(b_h)))
            b_dq = b_h * b_do[None, :]
            d_q = tl.sum(b_dq, axis=1) * scale
            tl.store(p_dq, d_q.to(p_dq.dtype.element_ty), mask=mask_k)

        p_k += H * K
        p_v += H * V
        p_do += H * V
        p_dq += H * K
        p_dk += H * K
        p_dv += H * V
        p_beta += H * (V if IS_BETA_HEADWISE else 1)


# ---------------------------------------------------------------------------
# Python wrappers
# ---------------------------------------------------------------------------
def fused_recurrent_breg_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    lam: float | torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.LongTensor | None = None,
    infer_chunk: int = 64,
    start_step: int = 0,
    flush_at_end: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, K, V = *k.shape, v.shape[-1]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    BK, BV = triton.next_power_of_2(K), min(triton.next_power_of_2(V), 8)
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    assert NK == 1, "NK > 1 is not supported yet"
    num_stages = 1
    num_warps = 1

    lam_tensor, per_head_lam = _pack_lam(lam, H, q.device)

    o = q.new_empty(NK, *v.shape)
    if output_final_state:
        final_state = q.new_empty(N, H, K, V, dtype=torch.float32)
    else:
        final_state = None

    grid = (NV, NK, N * H)  # (16, 1, 512)
    u = torch.empty_like(v)
    
    # print(f"Launching fused_recurrent_breg_delta_rule_fwd_kernel with grid={grid} and T={T}")
    # # breakpoint()
    
    fused_recurrent_breg_delta_rule_fwd_kernel[grid](
        q,
        k,
        v,
        u,
        beta,
        o,
        initial_state,
        final_state,
        cu_seqlens,
        scale,
        lam_tensor,
        per_head_lam,
        start_step,
        T=T,
        B=B,
        H=H,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        INFER_CHUNK=infer_chunk,
        FLUSH_AT_END=flush_at_end,
        IS_BETA_HEADWISE=beta.ndim == v.ndim,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    o = o.squeeze(0)
    return o, u, final_state


def fused_recurrent_breg_delta_rule_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    lam: float | torch.Tensor,
    dht: torch.Tensor | None,
    do: torch.Tensor | None,
    scale: float,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.LongTensor | None = None,
    infer_chunk: int = 64,
    start_step: int = 0,
    flush_at_end: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    # Exact backward through the thresholded recurrence.
    return _fused_recurrent_breg_delta_rule_bwd_exact(
        q=q,
        k=k,
        v=v,
        beta=beta,
        lam=lam,
        dht=dht,
        do=do,
        scale=scale,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        infer_chunk=infer_chunk,
        start_step=start_step,
        flush_at_end=flush_at_end,
    )


class FusedRecurrentBregFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        lam: float | torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        infer_chunk: int = 64,
        start_step: int = 0,
        flush_at_end: bool = True,
    ):
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)
        else:
            q_rstd, k_rstd = None, None

        o, u, final_state = fused_recurrent_breg_delta_rule_fwd(
            q=q,
            k=k,
            v=v,
            beta=beta,
            lam=lam,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            infer_chunk=infer_chunk,
            start_step=start_step,
            flush_at_end=flush_at_end,
        )

        saved = [q, q_rstd, k, k_rstd, u, beta, initial_state]
        if isinstance(lam, torch.Tensor):
            saved.append(lam)
            ctx.lam = None
        else:
            ctx.lam = lam
        ctx.save_for_backward(*saved)
        ctx.scale = scale
        ctx.cu_seqlens = cu_seqlens
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.lam_is_tensor = isinstance(lam, torch.Tensor)
        ctx.infer_chunk = infer_chunk
        ctx.start_step = start_step
        ctx.flush_at_end = flush_at_end
        return o, final_state

    @staticmethod
    @input_guard
    def backward(ctx, do, dht):
        if ctx.lam_is_tensor:
            q, q_rstd, k, k_rstd, v, beta, initial_state, lam = ctx.saved_tensors
        else:
            q, q_rstd, k, k_rstd, v, beta, initial_state = ctx.saved_tensors
            lam = ctx.lam
        dq, dk, dv, db, dh0 = fused_recurrent_breg_delta_rule_bwd(
            q=q,
            k=k,
            v=v,
            beta=beta,
            lam=lam,
            dht=dht,
            do=do,
            scale=ctx.scale,
            initial_state=initial_state,
            cu_seqlens=ctx.cu_seqlens,
            infer_chunk=ctx.infer_chunk,
            start_step=ctx.start_step,
            flush_at_end=ctx.flush_at_end,
        )
        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)
        # Returns: dq, dk, dv, dbeta, dlam(None), dscale(None), dh0, d_ofs(None),
        # d_l2(None), d_cu(None), d_infer_chunk(None), d_start_step(None), d_flush(None)
        return dq.to(q), dk.to(k), dv.to(v), db.to(beta), None, None, dh0, None, None, None, None, None, None


@torch.compiler.disable
def fused_recurrent_breg_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor = None,
    lam: float | torch.Tensor = 0.01,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    infer_chunk: int = 64,
    start_step: int = 0,
    flush_at_end: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""
    Bregman Delta Rule -- fused recurrent implementation.

    Soft-thresholding ``S = sign(Z) * max(|Z| - lam, 0)`` is applied after
    state updates. When ``infer_chunk <= 0``, thresholding happens at every
    step. When ``infer_chunk > 0``, thresholding happens on aligned global
    ``infer_chunk`` boundaries, with optional end-of-call flushing controlled
    by ``flush_at_end``.

    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            values of shape `[B, T, H, V]`.
        beta (torch.Tensor):
            betas of shape `[B, T, H]`.
        lam (float or torch.Tensor):
            Soft-thresholding parameter. Either a scalar or a per-head tensor of
            shape `[H]`. Default: `0.01`.
        scale (Optional[float]):
            Scale factor for attention scores.
            If not provided, defaults to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[torch.Tensor]):
            Initial state of shape `[N, H, K, V]` for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state of shape `[N, H, K, V]`. Default: `False`.
        use_qk_l2norm_in_kernel (Optional[bool]):
            Whether to use L2 normalization in the kernel. Default: `False`.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.
        infer_chunk (int):
            When > 0, apply soft-thresholding every ``infer_chunk`` steps instead
            of every step, aligning recurrent mode with chunk-mode training
            semantics. When 0, use per-step thresholding (original behavior).
            Default: `64`.
        start_step (int):
            Global step offset for the first token in ``q``. This is used to keep
            threshold boundaries aligned across cached generation calls.
        flush_at_end (bool):
            Whether to force a threshold on the final token of the current call
            when ``infer_chunk > 0``. Disable this for intermediate cached
            generation calls so partial chunks can continue across forwards.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, H, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, H, K, V]` if `output_final_state=True` else `None`.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from breg_delta_rule import fused_recurrent_breg_delta_rule
        # inputs with equal lengths
        >>> B, T, H, K, V = 4, 2048, 4, 512, 512
        >>> q = torch.randn(B, T, H, K, device='cuda')
        >>> k = F.normalize(torch.randn(B, T, H, K, device='cuda'), p=2, dim=-1)
        >>> v = torch.randn(B, T, H, V, device='cuda')
        >>> beta = torch.rand(B, T, H, device='cuda').sigmoid()
        >>> h0 = torch.randn(B, H, K, V, device='cuda')
        >>> o, ht = fused_recurrent_breg_delta_rule(
            q, k, v, beta, lam=0.01,
            initial_state=h0,
            output_final_state=True
        )
    """
    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing.",
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}.",
            )
    if scale is None:
        scale = k.shape[-1] ** -0.5
    else:
        assert scale > 0, "scale must be positive"
    if beta is None:
        beta = torch.ones_like(q[..., 0])
    # Validate `lam` shape before launching kernels/autograd path.
    _pack_lam(lam, k.shape[2], q.device)
    o, final_state = FusedRecurrentBregFunction.apply(
        q,
        k,
        v,
        beta,
        lam,
        scale,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        cu_seqlens,
        infer_chunk,
        start_step,
        flush_at_end,
    )
    return o, final_state
