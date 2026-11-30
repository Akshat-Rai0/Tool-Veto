"""F05: each loss is finite on a dummy batch; the negation term is zero when
p(q) + p(not q) = 1."""

from __future__ import annotations

import torch

from toolveto.model.losses import choice_loss, noul_loss, score_loss


def test_choice_loss_finite():
    logits = torch.randn(8, 4, requires_grad=True)
    target = torch.randint(0, 4, (8,))
    loss = choice_loss(logits, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_score_loss_finite():
    logits = torch.randn(8, 5, requires_grad=True)
    target = torch.randint(0, 5, (8,))
    loss = score_loss(logits, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_noul_loss_finite():
    logits = torch.randn(8, 2, requires_grad=True)
    labels = torch.randint(0, 2, (8,)).float()
    pairs = torch.tensor([[0, 1], [2, 3]])
    loss = noul_loss(logits, labels, pairs, lambda_neg=0.5)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_negation_term_zero_when_probabilities_sum_to_one():
    # p = sigmoid(z_true - z_false). Pair (0,1): logits +2 and -2 -> p+p' = 1.
    logits = torch.tensor(
        [
            [2.0, 0.0],   # p = sigmoid(2)
            [0.0, 2.0],   # p = sigmoid(-2) -> p + p' = 1
            [1.0, 0.0],   # p = sigmoid(1)
            [0.0, 1.0],   # p = sigmoid(-1) -> p + p' = 1
        ],
        requires_grad=True,
    )
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
    pairs = torch.tensor([[0, 1], [2, 3]])

    loss_with = noul_loss(logits, labels, pairs, lambda_neg=0.5)
    loss_without = noul_loss(logits, labels, pairs, lambda_neg=0.0)
    # The additivity penalty contributes ~0, so the two losses match.
    assert torch.isclose(loss_with, loss_without, atol=1e-5)


def test_negation_term_penalizes_violation():
    # Both pair members claim "true" with high confidence -> p+p' >> 1.
    logits = torch.tensor(
        [
            [5.0, 0.0],
            [5.0, 0.0],
        ],
        requires_grad=True,
    )
    labels = torch.tensor([1.0, 1.0])
    pairs = torch.tensor([[0, 1]])
    loss_with = noul_loss(logits, labels, pairs, lambda_neg=0.5)
    loss_without = noul_loss(logits, labels, pairs, lambda_neg=0.0)
    assert loss_with > loss_without
