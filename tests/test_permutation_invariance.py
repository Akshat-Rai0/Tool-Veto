"""F02: option-order invariance — 20 random permutations, max prob diff < 1e-5."""

from __future__ import annotations

import torch

from toolveto.model.architecture import ToolVetoModel

TOL = 1e-5
N_PERMUTATIONS = 20


def _probs(model: ToolVetoModel, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    with torch.no_grad():
        z = model(batch)["logits"]
    return z.softmax(-1)


def test_permutation_invariance(tiny_model: ToolVetoModel, tiny_batch):
    model = tiny_model.float().eval()
    base = _probs(model, tiny_batch)
    B, K = base.shape
    g = torch.Generator().manual_seed(1234)

    worst = 0.0
    for _ in range(N_PERMUTATIONS):
        perms = torch.stack([torch.randperm(K, generator=g) for _ in range(B)])
        rows = torch.arange(B).unsqueeze(1)
        opt_ids = tiny_batch["option_ids"][rows, perms]
        opt_mask = tiny_batch["option_mask"][rows, perms]
        p_perm = _probs(model, {**tiny_batch, "option_ids": opt_ids, "option_mask": opt_mask})
        # invert the permutation to align columns back to the original order
        inv = perms.argsort(dim=1)
        p_aligned = p_perm.gather(1, inv)
        worst = max(worst, (p_aligned - base).abs().max().item())

    assert worst < TOL, f"max prob diff {worst} >= {TOL}"
