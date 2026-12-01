"""Primitive projections (functionalities.md §2).

Map raw scorer logits ``z [B, K]`` to the three decision primitives.
Temperatures ``T_*`` are placeholders until Phase 3 calibration fits them on
``D_cal`` and writes ``calibration.json``; callers pass them explicitly.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def choice_probs(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """``p = softmax(z / T_choice)`` for the choice primitive."""
    return F.softmax(logits.float() / temperature, dim=-1)


def choice_confidence(probs: torch.Tensor) -> torch.Tensor:
    """Normalized negative entropy: ``1 - H(p) / log K`` in [0, 1]."""
    K = probs.shape[-1]
    if K <= 1:
        return torch.ones_like(probs[..., 0])
    p = probs.clamp_min(1e-12)
    entropy = -(p * p.log()).sum(dim=-1)
    return (1.0 - entropy / math.log(K)).clamp(0.0, 1.0)


def score_probs(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """``p = softmax(z / T_score)`` for the ordered score primitive."""
    return F.softmax(logits.float() / temperature, dim=-1)


def expected_score(probs: torch.Tensor) -> torch.Tensor:
    """``sum_i i * p_i`` — expected ordinal level, i in 0..K-1."""
    K = probs.shape[-1]
    levels = torch.arange(K, dtype=probs.dtype, device=probs.device)
    return (probs * levels).sum(dim=-1)


def noul_prob(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """``p = sigmoid((z_true - z_false) / T_noul)``.

    ``logits`` is ``[..., 2]`` with column 0 = z_true, column 1 = z_false.
    """
    z = logits.float()
    return torch.sigmoid((z[..., 0] - z[..., 1]) / temperature)
