

import torch


def naive_recurrent_hgrn(
    x: torch.Tensor,
    g: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool | None = False,
) -> torch.Tensor:
    # x: [B, T, D], input sequence
    # g: [B, T, D], per-dimension log-gate (log decay) per time step
    dtype = x.dtype
    # Compute in fp32 for numerical stability; cast back at the end.
    x, g = map(lambda i: i.float(), (x, g))
    B, T, D = x.shape

    # h: [B, D], recurrent state per batch and feature
    # o: [B, T, D], output sequence (stores h at each time)
    h = torch.zeros(B, D, dtype=torch.float, device=x.device)
    o = torch.zeros_like(x)

    final_state = None
    if initial_state is not None:
        # initial_state: [B, D], adds to the starting hidden state
        h += initial_state

    # Recurrent update:
    # h_t = exp(g_t) ⊙ h_{t-1} + x_t
    # where exp(g_t) is a per-feature decay/forget gate.
    for i in range(T):
        # g[:, i]: [B, D] -> exp -> [B, D]
        # h: [B, D], x[:, i]: [B, D]
        h = g[:, i].exp() * h + x[:, i]
        # Store current state as output for time step i.
        o[:, i] = h

    if output_final_state:
        # final_state: [B, D]
        final_state = h
    return o.to(dtype), final_state


def naive_chunk_hgrn(
    x: torch.Tensor,
    g: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool | None = False,
    chunk_size: int = 64,
) -> torch.Tensor:
    # Chunked variant: computes the same recurrence but uses per-chunk
    # prefix sums of gates to combine prior-chunk state with intra-chunk state.
    # x: [B, T, D], g: [B, T, D]
    dtype = x.dtype
    x, g = map(lambda i: i.float(), (x, g))
    B, T, D = x.shape

    # gc: [B, T, D], cumulative gate sums within each chunk.
    # For each chunk, gc stores prefix sums along the time dimension.
    gc = g.view(B, chunk_size, D).cumsum(-2).view_as(g)
    # h: [B, D], carry state between chunks
    h = torch.zeros(B, D, dtype=torch.float, device=x.device)
    o = torch.zeros_like(x)

    final_state = None
    if initial_state is not None:
        # initial_state: [B, D]
        h += initial_state

    for i in range(0, T, chunk_size):
        # hp: [B, D], state entering this chunk
        hp = h
        # h: [B, D], reset intra-chunk state
        h = torch.zeros(B, D, dtype=torch.float, device=x.device)
        for j in range(i, i + chunk_size):
            # Intra-chunk recurrence (same as naive):
            h = g[:, j].exp() * h + x[:, j]
            # Combine inter-chunk contribution:
            # hp is decayed by exp(gc[:, j]) to match the effective decay up to step j.
            o[:, j] = hp * gc[:, j].exp() + h
        # Carry the final state of this chunk to the next chunk.
        h = o[:, j].clone()

    if output_final_state:
        # final_state: [B, D]
        final_state = h
    return o.to(dtype), final_state
