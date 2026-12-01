"""Primitive projection tests (functionalities.md §2)."""

from __future__ import annotations

import math

import pytest
import torch

from toolveto.model.primitives import (
    choice_confidence,
    choice_probs,
    expected_score,
    noul_prob,
    score_probs,
)


def test_choice_probs_softmax():
    z = torch.tensor([[1.0, 2.0, 3.0]])
    p = choice_probs(z)
    assert torch.allclose(p.sum(-1), torch.ones(1), atol=1e-6)
    assert p.argmax(-1).item() == 2


def test_choice_temperature_sharpens():
    z = torch.tensor([[0.0, 1.0]])
    p_low = choice_probs(z, temperature=2.0)
    p_high = choice_probs(z, temperature=0.5)
    # lower temperature -> more confident (higher max prob)
    assert p_high.max() > p_low.max()


def test_choice_confidence_bounds():
    uniform = torch.full((2, 4), 0.25)
    peaked = torch.tensor([[0.97, 0.01, 0.01, 0.01]])
    c_uniform = choice_confidence(uniform)
    c_peaked = choice_confidence(peaked)
    # normalized negative entropy: 0 at uniform, -> 1 as distribution peaks
    assert c_uniform.mean().item() == pytest.approx(0.0, abs=1e-5)
    assert c_peaked.item() == pytest.approx(0.879, abs=0.01)
    assert c_peaked.item() > c_uniform.max().item()
    assert ((c_uniform >= 0) & (c_uniform <= 1)).all()


def test_score_probs_and_expected():
    z = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0]])
    p = score_probs(z)
    assert torch.allclose(p.sum(-1), torch.ones(1), atol=1e-6)
    exp = expected_score(p)
    assert exp.item() == pytest.approx(2.0)  # uniform over 0..4 -> mean 2


def test_expected_score_ordered():
    # peaked on level 4 -> expected score near 4
    z = torch.tensor([[0.0, 0.0, 0.0, 0.0, 10.0]])
    p = score_probs(z, temperature=0.5)
    assert expected_score(p).item() == pytest.approx(4.0, abs=0.1)


def test_noul_prob_sigmoid_of_diff():
    z = torch.tensor([[2.0, 0.0]])  # z_true - z_false = 2
    p = noul_prob(z)
    assert p.item() == pytest.approx(1 / (1 + math.exp(-2)), abs=1e-5)


def test_noul_prob_batch_and_temperature():
    z = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    p = noul_prob(z, temperature=1.0)
    assert p.shape == (2,)
    assert p[0].item() > 0.5 > p[1].item()
    p_sharp = noul_prob(z, temperature=0.5)
    assert abs(p_sharp[0].item() - 1.0) < abs(p[0].item() - 1.0)
