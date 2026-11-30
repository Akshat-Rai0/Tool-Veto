"""ToolVetoModel — shared-state late-interaction scorer (F01–F04).

Contract: ``docs/functionalities.md`` §2, tensor flow in
``docs/system-wiring.md`` §3.

    S --ModernBERT--> H_s [B, L_s, D]
    options --ModernBERT (shared weights)--> masked mean pool --> q [B, K, D]
    q --2x pre-norm cross-attn (12 heads, SwiGLU FFN)--> LayerNorm --> w^T . + b
    --> z [B, K]

Invariance: options never see each other (no self-attention across K, no
option-position embedding) and every option attends only to ``H_s``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, PretrainedConfig, PreTrainedModel

DEFAULT_BACKBONE = "answerdotai/ModernBERT-base"
DEFAULT_MAX_STATE_LEN = 1024
DEFAULT_MAX_OPTION_LEN = 96
SCORER_HEADS = 12
SCORER_LAYERS = 2
RISK_GATE_LABELS = ("auto_approve", "require_human_approval", "block")


def format_option_text(option_type: str, instructions: str, key: str, description: str) -> str:
    """Canonical option text: ``"[TYPE] instructions | key: description"``."""
    return f"[{str(option_type).upper()}] {instructions} | {key}: {description}"


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class CrossAttention(nn.Module):
    """Multi-head cross-attention: option queries attend to state tokens only."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim {dim} not divisible by num_heads {num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(
        self,
        q: torch.Tensor,
        H_s: torch.Tensor,
        state_mask: torch.Tensor,
    ) -> torch.Tensor:
        """q: [B, K, D]; H_s: [B, L, D]; state_mask: [B, L] (nonzero = valid)."""
        B, K, _ = q.shape
        L = H_s.shape[1]
        h, d = self.num_heads, self.head_dim
        Q = self.q_proj(q).view(B, K, h, d)
        Kp = self.k_proj(H_s).view(B, L, h, d)
        V = self.v_proj(H_s).view(B, L, h, d)
        scores = torch.einsum("bkhd,blhd->bkhl", Q, Kp) / math.sqrt(d)
        valid = state_mask.to(torch.bool).view(B, 1, 1, L)
        scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        attn = torch.softmax(scores, dim=-1)
        out = torch.einsum("bkhl,blhd->bkhd", attn, V).reshape(B, K, h * d)
        return self.out_proj(out)


class ScorerLayer(nn.Module):
    """Pre-norm cross-attention + SwiGLU FFN over the option stream."""

    def __init__(self, dim: int, num_heads: int, ffn_hidden: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.cross_attn = CrossAttention(dim, num_heads)
        self.ln2 = nn.LayerNorm(dim)
        self.ffn = SwiGLUFFN(dim, ffn_hidden)

    def forward(
        self,
        x: torch.Tensor,
        H_s: torch.Tensor,
        state_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.cross_attn(self.ln1(x), H_s, state_mask)
        return x + self.ffn(self.ln2(x))


def _build_backbone(
    backbone: str | PretrainedConfig | PreTrainedModel,
    attn_implementation: str,
) -> PreTrainedModel:
    if isinstance(backbone, PreTrainedModel):
        return backbone
    if isinstance(backbone, PretrainedConfig):
        try:
            return AutoModel.from_config(backbone, attn_implementation=attn_implementation)
        except TypeError:
            return AutoModel.from_config(backbone)
    config = AutoConfig.from_pretrained(backbone)
    return AutoModel.from_pretrained(
        backbone, config=config, attn_implementation=attn_implementation
    )


class ToolVetoModel(nn.Module):
    """Shared-state late-interaction scorer.

    Args:
        backbone: HF model id (default ModernBERT-base), a config for a random
            init, or an already-instantiated ``PreTrainedModel``.
        num_scorer_layers: cross-attention layers (default 2).
        num_heads: attention heads in the scorer (default 12).
        ffn_hidden: SwiGLU hidden width; defaults to ``8/3 * hidden``
            (2048 at hidden=768).
        attn_implementation: backbone attention path; ``"sdpa"`` is required
            for ONNX export later (no FlashAttention-2).
    """

    def __init__(
        self,
        backbone: str | PretrainedConfig | PreTrainedModel = DEFAULT_BACKBONE,
        *,
        num_scorer_layers: int = SCORER_LAYERS,
        num_heads: int = SCORER_HEADS,
        ffn_hidden: int | None = None,
        attn_implementation: str = "sdpa",
    ) -> None:
        super().__init__()
        self.backbone = _build_backbone(backbone, attn_implementation)
        self.hidden = int(self.backbone.config.hidden_size)
        ffn = ffn_hidden if ffn_hidden is not None else max(64, (self.hidden * 8) // 3)
        self.layers = nn.ModuleList(
            ScorerLayer(self.hidden, num_heads, ffn) for _ in range(num_scorer_layers)
        )
        self.final_norm = nn.LayerNorm(self.hidden)
        self.score_head = nn.Linear(self.hidden, 1)

    # -- encoding ---------------------------------------------------------

    def encode_state(
        self, state_ids: torch.Tensor, state_mask: torch.Tensor
    ) -> torch.Tensor:
        """[B, L_s] ids -> H_s [B, L_s, D]."""
        out = self.backbone(input_ids=state_ids, attention_mask=state_mask)
        return out.last_hidden_state

    def encode_options(
        self, option_ids: torch.Tensor, option_mask: torch.Tensor
    ) -> torch.Tensor:
        """[B, K, L_c] ids -> q [B, K, D] via masked mean pooling."""
        B, K, L = option_ids.shape
        ids = option_ids.reshape(B * K, L)
        mask = option_mask.reshape(B * K, L)
        out = self.backbone(input_ids=ids, attention_mask=mask)
        h = out.last_hidden_state
        m = mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)
        return pooled.view(B, K, self.hidden)

    def score_options(
        self,
        H_s: torch.Tensor,
        state_mask: torch.Tensor,
        q: torch.Tensor,
    ) -> torch.Tensor:
        """H_s [B,L,D], q [B,K,D] -> logits z [B,K]."""
        x = q
        for layer in self.layers:
            x = layer(x, H_s, state_mask)
        return self.score_head(self.final_norm(x)).squeeze(-1)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """batch: state_ids/state_mask [B,L_s], option_ids/option_mask [B,K,L_c]."""
        H_s = self.encode_state(batch["state_ids"], batch["state_mask"])
        q = self.encode_options(batch["option_ids"], batch["option_mask"])
        z = self.score_options(H_s, batch["state_mask"], q)
        return {"logits": z}

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class ArmDClassifier(nn.Module):
    """Arm D control (F35 / P1): plain multi-head classifier on pooled state.

    No option encoding, no cross-attention. Policy rule text is appended to the
    state text by the caller; the binary ``policy`` head then answers whether
    the call obeys that rule. Phase 2 stub — kept functional for smoke tests.
    """

    def __init__(
        self,
        backbone: str | PretrainedConfig | PreTrainedModel = DEFAULT_BACKBONE,
        *,
        num_severity_levels: int = 5,
        attn_implementation: str = "sdpa",
    ) -> None:
        super().__init__()
        self.backbone = _build_backbone(backbone, attn_implementation)
        self.hidden = int(self.backbone.config.hidden_size)
        self.heads = nn.ModuleDict(
            {
                "intent_alignment": nn.Linear(self.hidden, 1),
                "risk_gate": nn.Linear(self.hidden, len(RISK_GATE_LABELS)),
                "impact_severity": nn.Linear(self.hidden, num_severity_levels),
                "policy": nn.Linear(self.hidden, 1),
            }
        )

    def encode_state_pooled(
        self, state_ids: torch.Tensor, state_mask: torch.Tensor
    ) -> torch.Tensor:
        out = self.backbone(input_ids=state_ids, attention_mask=state_mask)
        h = out.last_hidden_state
        m = state_mask.unsqueeze(-1).to(h.dtype)
        return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        pooled = self.encode_state_pooled(batch["state_ids"], batch["state_mask"])
        return {name: head(pooled) for name, head in self.heads.items()}
