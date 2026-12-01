"""Losses for the three decision primitives (functionalities.md §3, F05).

    choice : CE + lambda_b * mean Brier
    score  : ranked probability score on CDFs + 0.3 * CE
    noul   : BCE + lambda_neg * (p(q) + p(not q) - 1)^2   on negation pairs

All functions take raw logits and return a scalar tensor.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F


def choice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    brier_weight: float = 1.0,
) -> torch.Tensor:
    """logits [N, K], target [N] class index in [0, K)."""
    ce = F.cross_entropy(logits, target)
    p = F.softmax(logits.float(), dim=-1)
    y = F.one_hot(target, num_classes=logits.shape[1]).to(p.dtype)
    brier = ((p - y) ** 2).mean()
    return ce + brier_weight * brier


def score_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    ce_weight: float = 0.3,
) -> torch.Tensor:
    """Ordinal levels 0..K-1.

    RPS = mean_{m=0..K-2} (F_m - Y_m)^2 where F_m = P(level <= m) is the
    predicted CDF and Y_m = 1[y <= m]. Plus ``ce_weight * CE``.
    """
    K = logits.shape[1]
    p = F.softmax(logits.float(), dim=-1)
    cdf = torch.cumsum(p, dim=-1)[:, :-1]  # F_m for m = 0..K-2
    m = torch.arange(K - 1, device=logits.device)
    y_cdf = (target.unsqueeze(1) <= m.unsqueeze(0)).to(p.dtype)
    rps = ((cdf - y_cdf) ** 2).mean()
    ce = F.cross_entropy(logits, target)
    return rps + ce_weight * ce


def noul_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    pairs: torch.Tensor | Sequence[Sequence[int]] | None = None,
    *,
    lambda_neg: float = 0.5,
) -> torch.Tensor:
    """Binary "statement holds" primitive.

    Args:
        logits: [N, 2] — column 0 is z_true, column 1 is z_false, so
            ``p = sigmoid(z_true - z_false)``.
        labels: [N] float/bool — 1.0 if the statement holds.
        pairs: optional [P, 2] tensor or index pairs forming negation
            pairs ``(q, not q)``; their p-values should sum to 1.
        lambda_neg: weight of the additivity penalty (0.5 in Arm B, 0 in Arm A).
    """
    z_true, z_false = logits[:, 0].float(), logits[:, 1].float()
    logit = z_true - z_false
    bce = F.binary_cross_entropy_with_logits(logit, labels.float())
    if pairs is None or lambda_neg == 0.0:
        return bce
    if not isinstance(pairs, torch.Tensor):
        if len(pairs) == 0:
            return bce
        pairs = torch.as_tensor(pairs, dtype=torch.long, device=logits.device)
    if pairs.numel() == 0:
        return bce
    p = torch.sigmoid(logit)
    i, j = pairs[:, 0].long(), pairs[:, 1].long()
    negation = ((p[i] + p[j] - 1.0) ** 2).mean()
    return bce + lambda_neg * negation
