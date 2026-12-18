# Gated BregNet -- recurrent reference forward + exact torch backward (inference path).

from __future__ import annotations

import torch

from fla.modules.l2norm import l2norm_bwd, l2norm_fwd
from fla.utils import input_guard


def _pack_lam(
    lam: float | torch.Tensor,
    num_heads: int,
    device: torch.device,
) -> tuple[torch.Tensor, bool]:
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
        raise ValueError(f"`lam` tensor must be scalar or 1D. Got shape {tuple(lam_tensor.shape)}.")
    return torch.tensor([float(lam)], dtype=torch.float32, device=device), False


def _soft_threshold(x: torch.Tensor, lam_view: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.clamp(torch.abs(x) - lam_view, min=0)


def _fused_recurrent_gated_breg_net_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None,
    gk: torch.Tensor | None,
    gv: torch.Tensor | None,
    beta: torch.Tensor,
    lam: float | torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.LongTensor | None,
    infer_chunk: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Torch reference: gated decay + Delta update + soft-threshold on ``infer_chunk`` boundaries."""
    B, T, HV, K = q.shape
    V = v.shape[-1]
    lam_tensor, per_head_lam = _pack_lam(lam, HV, q.device)
    lam_view = lam_tensor.view(1, HV, 1, 1) if per_head_lam else lam_tensor.view(1, 1, 1, 1)

    qf, kf, vf = q.float(), k.float(), v.float()
    betaf = beta.float()
    gf = g.float() if g is not None else None
    gkf = gk.float() if gk is not None else None
    gvf = gv.float() if gv is not None else None

    if cu_seqlens is None:
        state = initial_state.float() if initial_state is not None else qf.new_zeros(B, HV, K, V)
        o = qf.new_empty(B, T, HV, V)
        for t in range(T):
            if gf is not None:
                state = state * torch.exp(gf[:, t].view(B, HV, 1, 1))
            if gkf is not None:
                state = state * torch.exp(gkf[:, t, :, :].unsqueeze(-1))
            if gvf is not None:
                state = state * torch.exp(gvf[:, t, :, :].unsqueeze(-2))
            k_t = kf[:, t, :, :]
            q_t = qf[:, t, :, :] * scale
            v_t = vf[:, t, :, :]
            if betaf.ndim == vf.ndim:
                beta_t = betaf[:, t, :, :]
            else:
                beta_t = betaf[:, t, :, None]

            v_minus = (state * k_t.unsqueeze(-1)).sum(dim=-2)
            u_t = v_t - v_minus
            v_upd = u_t * beta_t
            state = state + k_t.unsqueeze(-1) * v_upd.unsqueeze(-2)
            if infer_chunk > 0:
                if (t + 1) % infer_chunk == 0 or t == T - 1:
                    state = _soft_threshold(state, lam_view)
                o[:, t] = (q_t.unsqueeze(-1) * state).sum(dim=-2)
            else:
                state = _soft_threshold(state, lam_view)
                o[:, t] = (q_t.unsqueeze(-1) * state).sum(dim=-2)

        final_state = state if output_final_state else None
        return o.to(q.dtype), final_state

    if B != 1:
        raise ValueError(f"Expected batch size 1 with `cu_seqlens`, got B={B}.")
    num_seq = len(cu_seqlens) - 1
    final_state = qf.new_empty(num_seq, HV, K, V, dtype=torch.float32) if output_final_state else None
    o = qf.new_empty(B, T, HV, V)
    for n in range(num_seq):
        bos = int(cu_seqlens[n].item())
        eos = int(cu_seqlens[n + 1].item())
        seq_len = eos - bos
        state = (
            initial_state[n : n + 1].float()
            if initial_state is not None
            else qf.new_zeros(1, HV, K, V)
        )
        for t in range(bos, eos):
            if gf is not None:
                state = state * torch.exp(gf[:, t].view(1, HV, 1, 1))
            if gkf is not None:
                state = state * torch.exp(gkf[:, t, :, :].unsqueeze(-1))
            if gvf is not None:
                state = state * torch.exp(gvf[:, t, :, :].unsqueeze(-2))
            k_t = kf[:, t, :, :]
            q_t = qf[:, t, :, :] * scale
            v_t = vf[:, t, :, :]
            if betaf.ndim == vf.ndim:
                beta_t = betaf[:, t, :, :]
            else:
                beta_t = betaf[:, t, :, None]
            v_minus = (state * k_t.unsqueeze(-1)).sum(dim=-2)
            u_t = v_t - v_minus
            v_upd = u_t * beta_t
            state = state + k_t.unsqueeze(-1) * v_upd.unsqueeze(-2)
            local_t = t - bos
            if infer_chunk > 0:
                o[:, t] = (q_t.unsqueeze(-1) * state).sum(dim=-2)
                if (local_t + 1) % infer_chunk == 0 or local_t == seq_len - 1:
                    state = _soft_threshold(state, lam_view)
            else:
                state = _soft_threshold(state, lam_view)
                o[:, t] = (q_t.unsqueeze(-1) * state).sum(dim=-2)
        if output_final_state:
            final_state[n] = state[0]
    return o.to(q.dtype), final_state


def _fused_recurrent_gated_breg_net_bwd_exact(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None,
    gk: torch.Tensor | None,
    gv: torch.Tensor | None,
    beta: torch.Tensor,
    lam: float | torch.Tensor,
    dht: torch.Tensor | None,
    do: torch.Tensor | None,
    scale: float,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.LongTensor | None,
    infer_chunk: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if do is None and dht is None:
        dh0 = (
            torch.zeros_like(initial_state, dtype=torch.float32)
            if initial_state is not None and initial_state.requires_grad
            else None
        )
        return (
            torch.zeros_like(q),
            torch.zeros_like(k),
            torch.zeros_like(v),
            torch.zeros_like(beta),
            None if g is None else torch.zeros_like(g),
            None if gk is None else torch.zeros_like(gk),
            None if gv is None else torch.zeros_like(gv),
            dh0,
        )

    if do is None:
        do = torch.zeros_like(v)

    with torch.enable_grad():
        q_ref = q.detach().requires_grad_(True)
        k_ref = k.detach().requires_grad_(True)
        v_ref = v.detach().requires_grad_(True)
        beta_ref = beta.detach().requires_grad_(True)
        g_ref = g.detach().requires_grad_(True) if g is not None else None
        gk_ref = gk.detach().requires_grad_(True) if gk is not None else None
        gv_ref = gv.detach().requires_grad_(True) if gv is not None else None

        need_dh0 = initial_state is not None and initial_state.requires_grad
        h0_ref = initial_state.detach().requires_grad_(True) if need_dh0 else initial_state

        o_ref, ht_ref = _fused_recurrent_gated_breg_net_ref(
            q=q_ref,
            k=k_ref,
            v=v_ref,
            g=g_ref,
            gk=gk_ref,
            gv=gv_ref,
            beta=beta_ref,
            lam=lam,
            scale=scale,
            initial_state=h0_ref,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            infer_chunk=infer_chunk,
        )

        loss = (o_ref.float() * do.float()).sum()
        if dht is not None and ht_ref is not None:
            loss = loss + (ht_ref.float() * dht.float()).sum()

        inputs = [q_ref, k_ref, v_ref, beta_ref]
        if g_ref is not None:
            inputs.append(g_ref)
        if gk_ref is not None:
            inputs.append(gk_ref)
        if gv_ref is not None:
            inputs.append(gv_ref)
        if need_dh0:
            inputs.append(h0_ref)
        grads = torch.autograd.grad(loss, inputs, allow_unused=True)

    idx = 0
    dq, dk, dv, db = grads[idx], grads[idx + 1], grads[idx + 2], grads[idx + 3]
    idx = 4
    dg = grads[idx] if g_ref is not None else None
    idx += 1 if g_ref is not None else 0
    dgk = grads[idx] if gk_ref is not None else None
    idx += 1 if gk_ref is not None else 0
    dgv = grads[idx] if gv_ref is not None else None
    idx += 1 if gv_ref is not None else 0
    dh0 = grads[idx] if need_dh0 else None

    def nz(t, like):
        return torch.zeros_like(like) if t is None else t

    dq, dk, dv, db = nz(dq, q), nz(dk, k), nz(dv, v), nz(db, beta)
    dg = None if g is None else nz(dg, g)
    dgk = None if gk is None else nz(dgk, gk)
    dgv = None if gv is None else nz(dgv, gv)
    if need_dh0 and dh0 is None:
        dh0 = torch.zeros_like(initial_state, dtype=torch.float32)
    return dq, dk, dv, db, dg, dgk, dgv, dh0


class FusedRecurrentGatedBregNetFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor | None,
        gk: torch.Tensor | None,
        gv: torch.Tensor | None,
        beta: torch.Tensor,
        lam: float | torch.Tensor,
        scale: float,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool,
        cu_seqlens: torch.LongTensor | None,
        infer_chunk: int,
    ):
        q_rstd, k_rstd = None, None
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)

        o, final_state = _fused_recurrent_gated_breg_net_ref(
            q=q,
            k=k,
            v=v,
            g=g,
            gk=gk,
            gv=gv,
            beta=beta,
            lam=lam,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            infer_chunk=infer_chunk,
        )
        to_save = [q, k, v, beta]
        if isinstance(lam, torch.Tensor):
            to_save.append(lam)
            ctx.lam = None
        else:
            ctx.lam = lam
        ctx.save_for_backward(*to_save)
        ctx.q_rstd = q_rstd
        ctx.k_rstd = k_rstd
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.lam_is_tensor = isinstance(lam, torch.Tensor)
        ctx.infer_chunk = infer_chunk
        ctx.scale = scale
        ctx.cu_seqlens = cu_seqlens
        ctx.g = g
        ctx.gk = gk
        ctx.gv = gv
        ctx.initial_state = initial_state
        return o.to(q.dtype), final_state

    @staticmethod
    @input_guard
    def backward(ctx, do, dht):
        if ctx.lam_is_tensor:
            q, k, v, beta, lam = ctx.saved_tensors
        else:
            q, k, v, beta = ctx.saved_tensors
            lam = ctx.lam

        g, gk, gv = ctx.g, ctx.gk, ctx.gv
        initial_state = ctx.initial_state

        dq, dk, dv, db, dg, dgk, dgv, dh0 = _fused_recurrent_gated_breg_net_bwd_exact(
            q=q,
            k=k,
            v=v,
            g=g,
            gk=gk,
            gv=gv,
            beta=beta,
            lam=lam,
            dht=dht,
            do=do,
            scale=ctx.scale,
            initial_state=initial_state,
            cu_seqlens=ctx.cu_seqlens,
            infer_chunk=ctx.infer_chunk,
        )
        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, ctx.q_rstd, dq)
            dk = l2norm_bwd(k, ctx.k_rstd, dk)
        return (
            dq.to(q),
            dk.to(k),
            dv.to(v),
            dg,
            dgk,
            dgv,
            db.to(beta),
            None,
            None,
            dh0,
            None,
            None,
            None,
            None,
        )


@torch.compiler.disable
def fused_recurrent_gated_breg_net(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    gv: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    lam: float | torch.Tensor = 0.01,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    infer_chunk: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`.",
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}.",
            )
    if scale is None:
        scale = k.shape[-1] ** -0.5
    if beta is None:
        beta = torch.ones_like(q[..., 0])

    o, final_state = FusedRecurrentGatedBregNetFunction.apply(
        q,
        k,
        v,
        g,
        gk,
        gv,
        beta,
        lam,
        scale,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        cu_seqlens,
        infer_chunk,
    )
    return o, final_state
