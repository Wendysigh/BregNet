# -*- coding: utf-8 -*-
"""Core, model-agnostic utilities for the retrieval-error rebuttal experiments.

All functions here operate on plain tensors captured from a *single*, unmodified
forward pass of a checkpoint (see `CaptureOp`). Nothing in this file ever touches
`model.config` - every experiment variant (different threshold/"chunk size", chunk vs.
recurrent) is obtained by calling these functions differently on the same captured
`(k, v, beta, g, lam)` tensors, never by re-configuring or re-loading the model.

Retrieval error definition
---------------------------
For a historical key/value pair (k_i, v_i) written into the recurrent state at step i,
and the state S_t at some later step t >= i:

    e(i, t) = || S_t @ k_i - v_i ||_2

`k_i` is always the L2-normalized key actually used by the state update (both the
chunk and recurrent kernels normalize q/k internally via `use_qk_l2norm_in_kernel=True`),
so we replicate that normalization here before using k as either a memory-write key or
a memory-read query.
"""

from __future__ import annotations

import torch

from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from fla.ops.common.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
from fla.ops.gated_delta_rule.wy_fast import recompute_w_u_fwd
from fla.ops.utils import chunk_local_cumsum, solve_tril

from gated_breg_delta_rule.ops.chunk_h_gated_breg_net import chunk_gated_breg_net_fwd_h


# --------------------------------------------------------------------------------------
# L2 normalization (matches `fla.modules.l2norm`: fp32 accumulate, cast back to input dtype)
# --------------------------------------------------------------------------------------

def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Row-wise L2 normalization along the last dim, matching the Triton kernels'
    `use_qk_l2norm_in_kernel=True` behavior (fp32 rstd, output cast back to `x.dtype`)."""
    x32 = x.float()
    rstd = torch.rsqrt(x32.pow(2).sum(dim=-1, keepdim=True) + eps)
    return (x32 * rstd).to(x.dtype)


# --------------------------------------------------------------------------------------
# Capturing the real (k, v, beta, g, lam) written by a checkpoint during one forward pass
# --------------------------------------------------------------------------------------

class CaptureOp:
    """Monkey-patches `getattr(module, fn_name)` to record every call's kwargs.

    Usage::

        import gated_breg_delta_rule.layers.gated_breg_net as breg_layer_mod
        with CaptureOp(breg_layer_mod, "chunk_gated_breg_net") as cap:
            with torch.no_grad():
                model(input_ids=input_ids, use_cache=False)
        # cap.calls[layer_idx] -> dict of kwargs passed by that layer's forward()

    Since a single forward pass calls the op exactly once per layer, in layer order,
    `cap.calls[i]` corresponds to `model.model.layers[i]`. This is purely a read of
    what the model *already* computes internally - it changes no weights, no config,
    and (aside from bookkeeping) no numerics: the original function is always called
    and its return value is passed through unchanged.
    """

    def __init__(self, module, fn_name: str):
        self.module = module
        self.fn_name = fn_name
        self.original = getattr(module, fn_name)
        self.calls: list[dict] = []

    def __enter__(self) -> "CaptureOp":
        original = self.original
        calls = self.calls

        def wrapper(*args, **kwargs):
            calls.append(dict(kwargs))
            return original(*args, **kwargs)

        setattr(self.module, self.fn_name, wrapper)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        setattr(self.module, self.fn_name, self.original)
        return False


# --------------------------------------------------------------------------------------
# Recurrent-mode state trajectory simulator (drives experiments 1 and 2)
# --------------------------------------------------------------------------------------

def simulate_state_trajectory(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    lam: float | torch.Tensor | None = None,
    threshold_period: int | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Replay the shared gated delta-rule recurrence token-by-token in float32.

    This is a direct, explicit re-implementation of the per-step update used by both
    the GatedBregNet torch reference (`_fused_recurrent_gated_breg_net_ref`) and the
    GDN Triton recurrent kernel (`fused_recurrent_gated_delta_rule_fwd_kernel`):

        S_t <- S_{t-1} * exp(g_t)
        u_t  = beta_t * (v_t - S_t^T k_t)
        S_t <- S_t + k_t (x) u_t
        [BregNet only] S_t <- soft_threshold(S_t, lam)   every `threshold_period` steps

    Args:
        k: [B, T, H, K] raw (not yet normalized) keys, as captured from the model.
        v: [B, T, H, V] values.
        beta: [B, T, H] (headwise) or [B, T, H, V] (elementwise) beta gate, post-sigmoid.
        g: [B, T, H] per-step log-decay (pre-cumsum; this is exactly what the layer
            passes into both the chunk and recurrent ops).
        lam: soft-threshold lambda. `None` => plain gated DeltaNet (GDN), no threshold.
            Float or `[H]` tensor => BregNet-style Bregman soft-threshold.
        threshold_period: apply the soft-threshold every N steps (and always at the
            final step). Ignored if `lam is None`. Defaults to 1 (threshold every
            step) if `lam` is given but `threshold_period` is not.
        eps: L2-norm epsilon.

    Returns:
        states: float32 tensor of shape [T + 1, B, H, K, V].
            `states[0]` is the zero initial state; `states[n]` is the state after
            processing the first `n` tokens (n = 1 .. T).
    """
    B, T, H, K = k.shape
    V = v.shape[-1]
    device = k.device

    kf = l2norm(k, eps=eps).float()
    vf = v.float()
    betaf = beta.float()
    gf = g.float()

    lam_view = None
    if lam is not None:
        lam_t = lam if isinstance(lam, torch.Tensor) else torch.tensor(float(lam))
        lam_t = lam_t.to(device=device, dtype=torch.float32)
        if lam_t.ndim == 0:
            lam_view = lam_t.view(1, 1, 1, 1)
        elif lam_t.ndim == 1:
            lam_view = lam_t.view(1, H, 1, 1)
        else:
            raise ValueError(f"`lam` must be scalar or 1D [H], got shape {tuple(lam_t.shape)}.")
        period = threshold_period if threshold_period and threshold_period > 0 else 1
    else:
        period = None

    state = torch.zeros(B, H, K, V, dtype=torch.float32, device=device)
    states = [state]
    beta_is_elementwise = betaf.ndim == vf.ndim
    for t in range(T):
        state = state * torch.exp(gf[:, t]).view(B, H, 1, 1)
        k_t = kf[:, t]  # [B, H, K]
        v_t = vf[:, t]  # [B, H, V]
        beta_t = betaf[:, t] if beta_is_elementwise else betaf[:, t].unsqueeze(-1)  # [B,H,V] or [B,H,1]

        v_minus = (state * k_t.unsqueeze(-1)).sum(dim=-2)  # [B, H, V]
        u_t = (v_t - v_minus) * beta_t
        state = state + k_t.unsqueeze(-1) * u_t.unsqueeze(-2)

        if lam_view is not None and ((t + 1) % period == 0 or t == T - 1):
            state = torch.sign(state) * torch.clamp(state.abs() - lam_view, min=0)

        states.append(state)

    return torch.stack(states, dim=0)  # [T+1, B, H, K, V]


def dense_states_to_dict(states: torch.Tensor) -> dict[int, torch.Tensor]:
    """Convert a dense [T+1, B, H, K, V] trajectory into the `{t: state}` dict format
    expected by `retrieval_error`, without copying data."""
    return {t: states[t] for t in range(states.shape[0])}


# --------------------------------------------------------------------------------------
# Real chunk-kernel boundary states (drives experiment 3: chunk vs. recurrent)
# --------------------------------------------------------------------------------------

def _chunk_wy_pipeline(k, v, beta, g, chunk_size: int, eps: float):
    """Shared first half of `chunk_gated_breg_net_fwd` / `chunk_gated_delta_rule_fwd`:
    normalize k, form the WY representation (A, w, u) used by the chunk H-kernel.

    Note: `chunk_size` must be one of {16, 32, 64} - `solve_tril`'s triangular-inverse
    kernel only supports those block sizes. 64 is what the model was actually trained
    with (matches `chunk_local_cumsum(g, chunk_size=64, ...)` hardcoded in
    `chunk_gated_breg_net_fwd` / `chunk_gated_delta_rule_fwd`).
    """
    k_n = l2norm(k, eps=eps)
    g_cum = chunk_local_cumsum(g, chunk_size=chunk_size)
    A = chunk_scaled_dot_kkt_fwd(k=k_n, g=g_cum, beta=beta, chunk_size=chunk_size, output_dtype=torch.float32)
    A = solve_tril(A=A, output_dtype=k_n.dtype)
    w, u = recompute_w_u_fwd(k=k_n, v=v, beta=beta, A=A, g=g_cum)
    return k_n, w, u, g_cum


def chunk_boundary_states_breg(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    lam: float | torch.Tensor,
    chunk_size: int = 64,
    eps: float = 1e-6,
) -> dict[int, torch.Tensor]:
    """Run the *real* Triton chunk-mode training kernel and read out the true
    per-chunk-boundary hidden states (normally computed internally but not returned
    to callers) - i.e. exactly what `chunk_gated_breg_net` uses at train time.

    Returns `{t: state[B,H,K,V] (float32)}` for t = 0, chunk_size, 2*chunk_size, ...,
    plus the true final state at t = T.
    """
    T = k.shape[1]
    k_n, w, u, g_cum = _chunk_wy_pipeline(k, v, beta, g, chunk_size, eps)
    h, _v_new, final_state = chunk_gated_breg_net_fwd_h(
        k=k_n, w=w, u=u, g=g_cum, lam=lam,
        output_final_state=True, chunk_size=chunk_size,
    )
    # h: [B, NT, H, K, V] = state at the *start* of each chunk, i.e. at
    # t = 0, chunk_size, 2*chunk_size, ... (already-thresholded state after the
    # previous chunk finished, or the zero initial state for chunk 0).
    NT = h.shape[1]
    states = {i_t * chunk_size: h[:, i_t].float() for i_t in range(NT)}
    states[T] = final_state.float()
    return states


def chunk_boundary_states_gdn(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    chunk_size: int = 64,
    eps: float = 1e-6,
) -> dict[int, torch.Tensor]:
    """Same as `chunk_boundary_states_breg` but for the (threshold-free) GDN chunk
    kernel; used as a numerical sanity check (no lossy op => should match the
    recurrent simulation almost exactly)."""
    T = k.shape[1]
    k_n, w, u, g_cum = _chunk_wy_pipeline(k, v, beta, g, chunk_size, eps)
    h, _v_new, final_state = chunk_gated_delta_rule_fwd_h(
        k=k_n, w=w, u=u, g=g_cum,
        output_final_state=True, chunk_size=chunk_size,
    )
    NT = h.shape[1]
    states = {i_t * chunk_size: h[:, i_t].float() for i_t in range(NT)}
    states[T] = final_state.float()
    return states


# --------------------------------------------------------------------------------------
# Retrieval error metric
# --------------------------------------------------------------------------------------

def retrieval_error(
    states_at: dict[int, torch.Tensor],
    k: torch.Tensor,
    v: torch.Tensor,
    anchors,
    lags,
    eps: float = 1e-6,
) -> list[dict]:
    """Compute e(i, i+1+lag) = || S_t @ k_i - v_i ||_2 for every requested
    (anchor, lag) pair whose state `t = i + 1 + lag` is available.

    Args:
        states_at: `{t: state[B,H,K,V] (float32)}`, t = number of tokens processed so
            far (state *after* writing token t-1). Produced by `dense_states_to_dict`
            or `chunk_boundary_states_*`.
        k, v: [B, T, H, *] raw tensors (k is L2-normalized here to match the key that
            was actually written into memory at each step).
        anchors: iterable of history-key indices i (0-indexed into k/v).
        lags: iterable of non-negative lags; queried state index t = i + 1 + lag.

    Returns:
        List of records `{"anchor": i, "lag": lag, "t": t, "error": float}`, where
        `error` is the retrieval error averaged over batch and heads.
    """
    T = k.shape[1]
    k_n = l2norm(k, eps=eps).float()
    v_f = v.float()

    records = []
    for i in anchors:
        if i < 0 or i >= T:
            continue
        k_i = k_n[:, i]  # [B, H, K]
        v_i = v_f[:, i]  # [B, H, V]
        for lag in lags:
            t = i + 1 + lag
            state_t = states_at.get(t)
            if state_t is None:
                continue
            v_hat = torch.einsum("bhkv,bhk->bhv", state_t, k_i)
            err = (v_hat - v_i).norm(dim=-1)  # [B, H]
            records.append({"anchor": int(i), "lag": int(lag), "t": int(t), "error": float(err.mean().item())})
    return records


def state_diff(state_a: torch.Tensor, state_b: torch.Tensor) -> float:
    """Relative Frobenius-norm difference ||a - b|| / ||a||, averaged over batch/head."""
    diff = (state_a - state_b).flatten(2).norm(dim=-1)  # [B, H]
    denom = state_a.flatten(2).norm(dim=-1).clamp_min(1e-12)
    return float((diff / denom).mean().item())


def state_sparsity_stats(state: torch.Tensor) -> dict[str, float]:
    """Exact-zero sparsity of an *already soft-thresholded* state tensor:

        sparsity = (S == 0).sum() / S.numel()

    This does NOT re-apply the soft-threshold itself: `state` here
    is expected to already be the exact post-threshold state (e.g. a chunk-boundary
    state from `simulate_state_trajectory`, which applies the threshold in place).
    Soft-thresholding is not idempotent under a second application with the same
    `lam` (already-shrunk nonzero entries would be shrunk again), so re-thresholding
    an already-thresholded state would over-count zeros.

    Returns `{"zero_count": ..., "numel": ..., "sparsity": ...}` (counts, not just the
    fraction, so callers can correctly pool sparsity across multiple states by summing
    counts rather than averaging fractions of possibly different sizes).
    """
    s = state.float()
    zero_count = float((s == 0).sum().item())
    numel = float(s.numel())
    return {"zero_count": zero_count, "numel": numel, "sparsity": zero_count / max(numel, 1.0)}


# --------------------------------------------------------------------------------------
# Small helpers for choosing anchors / lags
# --------------------------------------------------------------------------------------

def default_anchors(seq_len: int, max_lag: int, num_anchors: int = 24) -> list[int]:
    """Evenly spaced anchor positions that leave room for `max_lag` steps afterward."""
    hi = max(1, seq_len - max_lag - 1)
    if hi <= 1:
        return [0]
    step = max(1, hi // num_anchors)
    return list(range(0, hi, step))


def log_spaced_lags(max_lag: int, num: int = 12) -> list[int]:
    """Log-spaced non-negative integer lags in [0, max_lag], always including 0."""
    if max_lag <= 0:
        return [0]
    lags = {0}
    n = max(1, num - 1)
    for i in range(1, num):
        lags.add(int(round(max_lag ** (i / n))))
    return sorted(x for x in lags if 0 <= x <= max_lag)
