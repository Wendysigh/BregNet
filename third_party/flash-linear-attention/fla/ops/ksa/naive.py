"""
Naive (unoptimized) recurrent Koopman State Attention (KSA) implementation.

This module provides a straightforward Python implementation of KSA using
complex-valued Koopman states with spectral evolution for clarity and 
correctness rather than speed.
"""

import torch


def naive_recurrent_ksa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gk: torch.Tensor,   # Real part of eigenvalues (log-decay/dissipation)
    gp: torch.Tensor,   # Imaginary part (phase gate/spectral rotation)
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
):
    """
    Naive recurrent Koopman Spectral Attention mechanism.
    
    This implements linear attention with complex-valued Koopman states that capture
    spectral evolution through learned eigenvalues. The state evolves through rotation
    and decay in the complex plane.
    
    Args:
        q: Query tensor of shape [B, T, H, D] - what we're looking for
        k: Key tensor of shape [B, T, H, D] - what we're matching against
        v: Value tensor of shape [B, T, H, D] - the information to retrieve
        gk: Gate key tensor of shape [B, T, H, D] - real part (log-decay/dissipation)
        gp: Gate phase tensor of shape [B, T, H, D] - imaginary part (spectral rotation)
        initial_state: Optional starting hidden state [B, H, K, V] (complex-valued)
        output_final_state: Whether to return the final hidden state
        
    Where:
        B = batch size
        T = sequence length (time steps)
        H = number of attention heads
        K = key/query dimension
        V = value dimension
        
    Returns:
        o: Output tensor [B, T, H, V]
        h: Final hidden state [B, H, K, V] (complex64) or None
    """
    # Save original dtype for later restoration
    dtype = q.dtype
    
    # Transpose to [B, H, T, D] and cast to float for precision
    q, k, v, gk, gp = map(lambda x: x.transpose(1, 2).float(), (q, k, v, gk, gp))
    
    # Extract dimensions
    B, H, T, K, V = *q.shape, v.shape[-1]
    
    # Initialize output tensor with zeros
    o = torch.zeros_like(v)
    
    # Standard attention scaling factor: 1/√K
    scale = K ** -0.5

    # Koopman state is complex-valued to capture spectral evolution
    # Shape: [B, H, K, V]
    h = q.new_zeros(B, H, K, V, dtype=torch.complex64)
    if initial_state is not None:
        h += initial_state.to(torch.complex64)

    # Recurrent processing loop: process each time step sequentially
    for i in range(T):
        # Extract tokens at current position i and scale query
        q_i = q[:, :, i] * scale  # [B, H, K]
        k_i = k[:, :, i]          # [B, H, K]
        v_i = v[:, :, i]          # [B, H, V]
        
        # 1. Parameterize the complex Koopman Eigenvalues: Lambda = exp(gk + i*gp)
        # Magnitude (gk) controls how fast info is forgotten.
        # Phase (gp) controls the spectral rotation (learned periodic logic).
        mag = gk[:, :, i].exp()   # [B, H, K]
        phase = gp[:, :, i]       # [B, H, K]
        lambda_i = torch.polar(mag, phase)  # Efficiently computes mag * exp(i * phase)
        
        # 2. Key-Value interaction lifted to complex observables
        # We treat the keys as complex observables and values as real signals
        kv_i = k_i[..., None].to(torch.complex64) * v_i[..., None, :]  # [B, H, K, V]
        
        # 3. Spectral State Update (Diagonal Koopman Evolution)
        # Each dimension of h rotates and decays according to lambda_i
        h = h * lambda_i[..., None] + kv_i
        
        # 4. Readout and Real-Projection
        # Querying the spectral dictionary and projecting back to the real domain
        o_i_complex = (q_i[..., None].to(torch.complex64) * h).sum(-2)  # [B, H, V]
        o[:, :, i] = o_i_complex.real

    # Optionally return final hidden state
    if not output_final_state:
        h = None
    
    # Transpose output back to original dimension order and restore original dtype
    return o.transpose(1, 2).to(dtype), h
