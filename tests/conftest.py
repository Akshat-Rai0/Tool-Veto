"""Shared fixtures: a tiny random ModernBERT backbone for fast unit tests.

The tiny config keeps hidden=192 (divisible by the 12 scorer heads) so the
scorer code paths are identical to the real ModernBERT-base (hidden=768).
"""

from __future__ import annotations

import pytest
import torch
from transformers import ModernBertConfig

from toolveto.model.architecture import ToolVetoModel


@pytest.fixture
def tiny_config() -> ModernBertConfig:
    return ModernBertConfig(
        hidden_size=192,
        num_hidden_layers=2,
        num_attention_heads=12,
        intermediate_size=384,
        vocab_size=1000,
        max_position_embeddings=512,
        pad_token_id=0,
    )


@pytest.fixture
def tiny_model(tiny_config: ModernBertConfig) -> ToolVetoModel:
    torch.manual_seed(0)
    return ToolVetoModel(tiny_config).eval()


@pytest.fixture
def tiny_batch() -> dict[str, torch.Tensor]:
    """B=4 rows, K=5 options, realistic padding masks."""
    g = torch.Generator().manual_seed(0)
    B, K, Ls, Lc = 4, 5, 48, 24
    state_ids = torch.randint(1, 1000, (B, Ls), generator=g)
    state_lens = torch.tensor([48, 40, 33, 48])
    state_mask = (torch.arange(Ls).unsqueeze(0) < state_lens.unsqueeze(1)).long()
    option_ids = torch.randint(1, 1000, (B, K, Lc), generator=g)
    opt_lens = torch.randint(8, Lc, (B, K), generator=g)
    option_mask = (torch.arange(Lc).unsqueeze(0).unsqueeze(0) < opt_lens.unsqueeze(-1)).long()
    state_ids = state_ids * state_mask  # pad positions -> pad id 0
    option_ids = option_ids * option_mask
    return {
        "state_ids": state_ids,
        "state_mask": state_mask,
        "option_ids": option_ids,
        "option_mask": option_mask,
    }
