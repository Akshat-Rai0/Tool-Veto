"""F03: forward paths for choice / score / noul-shaped option sets."""

from __future__ import annotations

import torch

from toolveto.model.architecture import ToolVetoModel


def _run(model: ToolVetoModel, K: int, B: int = 3, device: str = "cpu"):
    g = torch.Generator().manual_seed(K)
    state_ids = torch.randint(1, 1000, (B, 32), generator=g).to(device)
    state_mask = torch.ones(B, 32, dtype=torch.long, device=device)
    option_ids = torch.randint(1, 1000, (B, K, 16), generator=g).to(device)
    option_mask = torch.ones(B, K, 16, dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(
            {
                "state_ids": state_ids,
                "state_mask": state_mask,
                "option_ids": option_ids,
                "option_mask": option_mask,
            }
        )
    return out["logits"]


def test_choice_forward(tiny_model: ToolVetoModel):
    z = _run(tiny_model, K=3)
    assert z.shape == (3, 3)
    assert torch.isfinite(z).all()
    p = z.softmax(-1)
    assert torch.allclose(p.sum(-1), torch.ones(3), atol=1e-5)


def test_score_forward(tiny_model: ToolVetoModel):
    z = _run(tiny_model, K=5)  # severity levels 0..4
    assert z.shape == (3, 5)
    assert torch.isfinite(z).all()
    p = z.softmax(-1)
    expected = (p * torch.arange(5)).sum(-1)
    assert ((expected >= 0) & (expected <= 4)).all()


def test_noul_forward(tiny_model: ToolVetoModel):
    z = _run(tiny_model, K=2)  # (z_true, z_false)
    assert z.shape == (3, 2)
    assert torch.isfinite(z).all()
    p = torch.sigmoid(z[:, 0] - z[:, 1])
    assert ((p > 0) & (p < 1)).all()
