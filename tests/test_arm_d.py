"""Arm D control tests — plain multi-head classifier (F35 / P1)."""

from __future__ import annotations

import torch

from toolveto.model.architecture import RISK_GATE_LABELS, ArmDClassifier


def _batch(B: int = 3, L: int = 32):
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1, 1000, (B, L), generator=g)
    lens = torch.randint(8, L, (B,), generator=g)
    mask = (torch.arange(L).unsqueeze(0) < lens.unsqueeze(1)).long()
    return {"state_ids": ids * mask, "state_mask": mask}


def test_arm_d_forward_heads(tiny_config):
    torch.manual_seed(0)
    model = ArmDClassifier(tiny_config).eval()
    with torch.no_grad():
        out = model(_batch())
    assert set(out) == {"intent_alignment", "risk_gate", "impact_severity", "policy"}
    assert out["intent_alignment"].shape == (3, 1)
    assert out["risk_gate"].shape == (3, len(RISK_GATE_LABELS))
    assert out["impact_severity"].shape == (3, 5)
    assert out["policy"].shape == (3, 1)
    for v in out.values():
        assert torch.isfinite(v).all()


def test_arm_d_pooled_state_deterministic(tiny_config):
    torch.manual_seed(0)
    model = ArmDClassifier(tiny_config).eval()
    batch = _batch()
    with torch.no_grad():
        p1 = model.encode_state_pooled(batch["state_ids"], batch["state_mask"])
        p2 = model.encode_state_pooled(batch["state_ids"], batch["state_mask"])
    assert torch.equal(p1, p2)
    assert p1.shape == (3, tiny_config.hidden_size)


def test_arm_d_no_option_inputs(tiny_config):
    """Arm D must not require option_ids/option_mask."""
    torch.manual_seed(0)
    model = ArmDClassifier(tiny_config).eval()
    with torch.no_grad():
        out = model(_batch())  # only state tensors
    assert "risk_gate" in out
