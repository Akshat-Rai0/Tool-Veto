"""F06: gradients must reach both cross-attention layers and the backbone
under FP16 AMP (MPS when available, CPU bf16 otherwise)."""

from __future__ import annotations

import torch

from toolveto.model.architecture import ToolVetoModel


def _amp_ctx(device: torch.device):
    if device.type == "mps":
        return torch.autocast(device_type="mps", dtype=torch.float16)
    return torch.autocast(device_type="cpu", dtype=torch.bfloat16)


def _zero_grads(model: ToolVetoModel) -> None:
    for p in model.parameters():
        p.grad = None


def _nonzero(param: torch.nn.Parameter) -> bool:
    return param.grad is not None and param.grad.abs().sum().item() > 0


def test_gradient_flow(tiny_model: ToolVetoModel):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = tiny_model.to(device).train()
    batch = {
        "state_ids": torch.randint(1, 1000, (2, 32), device=device),
        "state_mask": torch.ones(2, 32, dtype=torch.long, device=device),
        "option_ids": torch.randint(1, 1000, (2, 3, 16), device=device),
        "option_mask": torch.ones(2, 3, 16, dtype=torch.long, device=device),
    }
    target = torch.randint(0, 3, (2,), device=device)

    _zero_grads(model)
    with _amp_ctx(device):
        logits = model(batch)["logits"]
        loss = torch.nn.functional.cross_entropy(logits.float(), target)
    loss.backward()

    # Both cross-attention layers: every parameter in the scorer gets gradient.
    for i, layer in enumerate(model.layers):
        for name, p in layer.named_parameters():
            assert _nonzero(p), f"layer {i} param {name} got no gradient"
    for name, p in model.final_norm.named_parameters():
        assert _nonzero(p), f"final_norm {name} got no gradient"
    assert _nonzero(model.score_head.weight)

    # Backbone: embedding rows for used ids plus encoder weights must move.
    backbone_grads = [p for p in model.backbone.parameters()]
    assert all(p.grad is not None for p in backbone_grads)
    total = sum(p.grad.abs().sum().item() for p in backbone_grads)
    assert total > 0, "no gradient reached the backbone"
    # Spot-check: token embedding and at least one encoder layer weight.
    assert _nonzero(model.backbone.embeddings.tok_embeddings.weight)
    encoder_params = [
        p for n, p in model.backbone.named_parameters() if "layers." in n
    ]
    assert any(_nonzero(p) for p in encoder_params), "no encoder layer got gradient"
