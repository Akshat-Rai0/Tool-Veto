"""F02: batch independence — an option's output must not depend on which other
options or rows share the batch."""

from __future__ import annotations

import torch

from toolveto.model.architecture import ToolVetoModel

TOL = 1e-5
LC, LS = 20, 40


def _probs(model, batch):
    with torch.no_grad():
        return model(batch)["logits"].softmax(-1)


def _logits(model, batch):
    with torch.no_grad():
        return model(batch)["logits"]


def test_batch_independence(tiny_model: ToolVetoModel):
    model = tiny_model.float().eval()
    g = torch.Generator().manual_seed(99)

    # Fixed probe option ids and a shared state row.
    probe = torch.randint(1, 1000, (LC,), generator=g)
    shared_state = torch.randint(1, 1000, (LS,), generator=g)

    def batch_with_probe(n_rows: int, K: int) -> dict[str, torch.Tensor]:
        state_ids = torch.randint(1, 1000, (n_rows, LS), generator=g)
        state_ids[0] = shared_state
        state_mask = torch.ones(n_rows, LS, dtype=torch.long)
        opt_ids = torch.randint(1, 1000, (n_rows, K, LC), generator=g)
        opt_mask = torch.ones(n_rows, K, LC, dtype=torch.long)
        opt_ids[:, 0] = probe  # every row's first option is the probe
        return {
            "state_ids": state_ids,
            "state_mask": state_mask,
            "option_ids": opt_ids,
            "option_mask": opt_mask,
        }

    # (a) probe alone: B=1, K=1 -> softmax is degenerate, compare logits.
    z_alone = _logits(model, batch_with_probe(1, 1))[0, 0].item()

    # (b) probe bundled with seven other options in the same row: B=1, K=8.
    p_bundled_k = _probs(model, batch_with_probe(1, 8))[0, 0].item()

    # (c) probe in a batch of 8 rows: B=8, K=1 -> compare logits for row 0.
    z_bundled_b = _logits(model, batch_with_probe(8, 1))[0, 0].item()

    # For (b) compare against the alone-case logit through a 2-way softmax is
    # not possible (K differs), so compare the raw logit via a second probe
    # batch at K=8 is not needed: logits are what the scorer emits. Recompute
    # the alone logit and the K=8 row-0 logit directly.
    z_bundled_k = _logits(model, batch_with_probe(1, 8))[0, 0].item()

    assert abs(z_alone - z_bundled_k) < TOL
    assert abs(z_alone - z_bundled_b) < TOL
    # sanity: probabilities agree where softmax is defined (K=8 row)
    assert 0.0 <= p_bundled_k <= 1.0
