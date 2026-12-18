
import torch
from einops import rearrange


def soft_threshold(S, lam):
    """Apply element-wise soft-thresholding: sign(S) * max(|S| - lam, 0).

    Args:
        S: state tensor of shape [B, H, K, V].
        lam: scalar or per-head tensor of shape [H].
    """
    if isinstance(lam, torch.Tensor) and lam.ndim == 1:
        lam = lam.view(1, -1, 1, 1)
    return torch.sign(S) * torch.clamp(torch.abs(S) - lam, min=0)


def breg_delta_rule_recurrence(
    q,
    k,
    v,
    beta,
    lam=0.01,
    initial_state=None,
    output_final_state=True,
    infer_chunk=64,
    start_step=0,
    flush_at_end=True,
):
    orig_dtype = q.dtype
    b, h, l, d_k = q.shape
    q, k, v, beta = map(lambda x: x.float(), [q, k, v, beta])
    d_v = v.shape[-1]
    o = torch.zeros_like(v)
    S = torch.zeros(b, h, d_k, d_v).to(v)
    q = q * (d_k ** -0.5)

    if beta.ndim < v.ndim:
        beta = beta[..., None]

    if initial_state is not None:
        S += initial_state

    for i in range(l):
        _k = k[:, :, i]
        _q = q[:, :, i]
        _v = v[:, :, i].clone()
        beta_i = beta[:, :, i]
        _v = _v - (S.clone() * _k[..., None]).sum(-2)
        _v = _v * beta_i
        S = S.clone() + _k.unsqueeze(-1) * _v.unsqueeze(-2)
        if infer_chunk > 0:
            o[:, :, i] = torch.einsum('bhd,bhdm->bhm', _q, S)
            if (i + start_step + 1) % infer_chunk == 0 or (flush_at_end and i == l - 1):
                S = soft_threshold(S, lam)
        else:
            S = soft_threshold(S, lam)
            o[:, :, i] = torch.einsum('bhd,bhdm->bhm', _q, S)
    S = None if output_final_state is False else S
    return o.to(orig_dtype), S


def breg_delta_rule_chunkwise(q, k, v, beta, lam=0.01, chunk_size=32):
    b, h, l, d_k = q.shape
    d_v = v.shape[-1]
    q = q * (d_k ** -0.5)
    v = v * beta[..., None]
    k_beta = k * beta[..., None]

    assert l % chunk_size == 0

    # compute (I - tri(diag(beta) KK^T))^{-1}
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=0)
    q, k, v, k_beta = map(lambda x: rearrange(x, 'b h (n c) d -> b h n c d', c=chunk_size), [q, k, v, k_beta])
    attn = -(k_beta @ k.transpose(-1, -2)).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        attn[..., i, :i] = attn[..., i, :i] + (attn[..., i, :, None].clone() * attn[..., :, :i].clone()).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=torch.float, device=q.device)

    u = attn @ v
    w = attn @ k_beta
    S = k.new_zeros(b, h, d_k, d_v)
    o = torch.zeros_like(v)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=1)
    for i in range(0, l // chunk_size):
        q_i, k_i = q[:, :, i], k[:, :, i]
        attn = (q_i @ k_i.transpose(-1, -2)).masked_fill_(mask, 0)
        u_i = u[:, :, i] - w[:, :, i] @ S
        o_inter = q_i @ S
        o[:, :, i] = o_inter + attn @ u_i
        S = S + k_i.transpose(-1, -2) @ u_i
        # Bregman soft-thresholding
        S = soft_threshold(S, lam)

    return rearrange(o, 'b h n c d -> b h (n c) d'), S
