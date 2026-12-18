"""
Naive (unoptimized) recurrent Gated Linear Attention (GLA) implementation.

This module provides a straightforward Python implementation of GLA for clarity
and correctness rather than speed. Optimized versions use chunking, CUDA kernels,
or other parallelization techniques.
"""

import torch


def ceildiv(a, b):
    """
    Ceiling division: divides a by b and rounds up.
    
    Uses the trick -(a // -b) where floor division on negated values
    achieves ceiling division.
    """
    return -(a // -b)


def naive_recurrent_gla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gk: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
):
    """
    Naive recurrent Gated Linear Attention mechanism.
    
    This implements linear attention with O(T) complexity (vs O(T²) for standard attention)
    by processing sequentially with a recurrent hidden state.
    
    Args:
        q: Query tensor of shape [B, H, T, K] - what we're looking for
        k: Key tensor of shape [B, H, T, K] - what we're matching against
        v: Value tensor of shape [B, H, T, V] - the information to retrieve
        gk: Gate key tensor of shape [B, H, T, K] - controls decay/forgetting
        initial_state: Optional starting hidden state [B, H, K, V]
        output_final_state: Whether to return the final hidden state
        
    Where:
        B = batch size
        H = number of attention heads
        T = sequence length (time steps)
        K = key/query dimension
        V = value dimension
        
    Returns:
        o: Output tensor [B, H, T, V]
        h: Final hidden state [B, H, K, V] or None
    """
    # Save original dtype for later restoration
    dtype = q.dtype
    
    # Transpose from [B, H, T, ...] to [B, T, H, ...] and convert to float32 for numerical stability
    q, k, v, gk = map(lambda x: x.transpose(1, 2).float(), (q, k, v, gk))
    
    # Extract dimensions
    B, H, T, K, V = *q.shape, v.shape[-1]
    
    # Initialize output tensor with zeros
    o = torch.zeros_like(v)
    
    # Standard attention scaling factor: 1/√K
    scale = K ** -0.5

    # Initialize hidden state h with shape [B, H, K, V] - a matrix per head
    # This acts as memory, accumulating weighted key-value pairs
    h = q.new_zeros(B, H, K, V, dtype=torch.float32)
    if initial_state is not None:
        h += initial_state.float()

    # Recurrent processing loop: process each time step sequentially
    for i in range(T):
        # Extract tokens at current position i and scale query
        q_i = q[:, :, i] * scale  # [B, H, K]
        k_i = k[:, :, i]          # [B, H, K]
        v_i = v[:, :, i]          # [B, H, V]
        
        # Exponentiate gate: creates decay factors (0 to ∞)
        # Controls how much past information is retained vs. forgotten
        gk_i = gk[:, :, i].exp()  # [B, H, K]
        
        # Outer product: k_i ⊗ v_i creates a [B, H, K, V] matrix
        kv_i = k_i[..., None] * v_i[..., None, :]
        
        # Update state: h = h * gate + kv
        # - Multiply old state by gate (decay/forget)
        # - Add new key-value information
        h = h * gk_i[..., None] + kv_i
        
        # Compute output: o_i = q_i^T @ h
        # Query attends to current hidden state
        # Sum over key dimension to get output values
        o[:, :, i] = (q_i[..., None] * h).sum(-2)

    # Optionally return final hidden state
    if not output_final_state:
        h = None
    
    # Transpose output back to original dimension order and restore original dtype
    return o.transpose(1, 2).to(dtype), h
