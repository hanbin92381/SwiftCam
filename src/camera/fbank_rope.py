"""Shared low-f f-bank utilities for camera-aware RoPE variants."""

from __future__ import annotations

import torch
from einops import rearrange


def select_low_fbank_pairs(
    freqs: torch.Tensor,
    spatial_len: int,
    *,
    head_dim: int,
    num_pairs: int,
    rope_type: str,
) -> torch.Tensor:
    """Select the lowest-frequency complex pairs from the temporal RoPE axis."""
    f_pairs = (head_dim - 2 * (head_dim // 3)) // 2
    if num_pairs > f_pairs:
        raise ValueError(f"{rope_type} selected pairs={num_pairs} exceeds f-axis pairs={f_pairs}")
    if freqs.shape[0] < spatial_len * 2:
        raise ValueError(f"{rope_type} requires full two-branch freqs, got seqlen={freqs.shape[0]}")

    delta = torch.angle(freqs[spatial_len, 0, :f_pairs] * freqs[0, 0, :f_pairs].conj()).abs()
    return torch.sort(torch.argsort(delta)[:num_pairs]).values


def mask_fbank_pairs(freqs: torch.Tensor, selected_pairs: torch.Tensor) -> torch.Tensor:
    """
    Set selected f-bank RoPE pairs to identity rotation.

    Input:
        freqs:          [..., head_dim/2], complex RoPE coefficients.
        selected_pairs: [P], complex pair indices to mask.
    Output:
        masked_freqs: [..., head_dim/2], with selected pairs set to 1+0j.
    """
    if selected_pairs.numel() == 0:
        return freqs
    out = freqs.clone()
    out[..., selected_pairs.to(device=out.device)] = torch.ones((), device=out.device, dtype=out.dtype)
    return out


def apply_fbank_4x4(
    tokens: torch.Tensor,
    matrices: torch.Tensor,
    selected_pairs: torch.Tensor,
    *,
    num_heads: int,
    label: str,
) -> torch.Tensor:
    """
    Apply per-token 4x4 matrices to selected f-bank real channels.

    Input:
        tokens:         [Bf, S, D], where D = num_heads * head_dim.
        matrices:       [Bf, S, 4, 4], one transform per attention token.
        selected_pairs: [P], complex pair indices; each pair maps to two real channels.
        num_heads:      attention head count.
    Output:
        tokens_out: [Bf, S, D], same shape as tokens.

    Notes:
        The selected real channel count is 2*P and must be divisible by 4.
        Those channels are grouped as [Bf, S, num_heads, groups, 4], then each
        4D group is multiplied by the same per-token 4x4 matrix.
    """
    if selected_pairs.numel() == 0:
        return tokens
    if matrices.shape[:2] != tokens.shape[:2]:
        raise ValueError(f"{label} matrices shape {tuple(matrices.shape)} does not match tokens {tuple(tokens.shape)}")

    selected_pairs = selected_pairs.to(device=tokens.device)
    real_indices = torch.stack([selected_pairs * 2, selected_pairs * 2 + 1], dim=-1).reshape(-1)
    if real_indices.numel() % 4:
        raise ValueError(f"{label} selected real channels must be divisible by 4, got {real_indices.numel()}")

    heads = rearrange(tokens, "b s (n d) -> b s n d", n=num_heads)
    bank = torch.index_select(heads, dim=-1, index=real_indices)  # [Bf, S, num_heads, 2*P]
    bank_shape = bank.shape
    bank = bank.reshape(*bank_shape[:-1], real_indices.numel() // 4, 4)  # [Bf, S, num_heads, groups, 4]

    matrices = matrices.to(device=tokens.device, dtype=tokens.dtype)
    bank = torch.einsum("bsij,bsngj->bsngi", matrices, bank)
    # Autocast may produce BF16 here even when normalized Q/K tokens remain FP32.
    bank = bank.to(dtype=heads.dtype).reshape(bank_shape)  # [Bf, S, num_heads, 2*P]

    heads = heads.clone()
    heads.index_copy_(dim=-1, index=real_indices, source=bank)
    return rearrange(heads, "b s n d -> b s (n d)")


def scatter_fbank_phase(
    phase_selected: torch.Tensor,
    selected_pairs: torch.Tensor,
    *,
    num_heads: int,
    complex_pairs: int,
    label: str,
) -> torch.Tensor:
    """
    Scatter selected f-bank phases into the full per-head complex-pair layout.

    Input:
        phase_selected: [Bf, S, num_heads*P], predicted/constructed phase values.
        selected_pairs: [P], destination complex pair indices.
        num_heads:      attention head count.
        complex_pairs:  head_dim/2, total complex pairs per head.
    Output:
        phase: [Bf, S, num_heads*complex_pairs], zeros outside selected_pairs.
    """
    selected_pairs = selected_pairs.to(device=phase_selected.device)
    phase = rearrange(phase_selected, "b s (n p) -> b s n p", n=num_heads)
    if phase.shape[-1] != selected_pairs.numel():
        raise ValueError(f"{label} phase has {phase.shape[-1]} pairs, expected {selected_pairs.numel()}")

    out = phase_selected.new_zeros(phase.shape[:-1] + (complex_pairs,))
    out.index_copy_(dim=-1, index=selected_pairs, source=phase)
    return rearrange(out, "b s n d -> b s (n d)")
