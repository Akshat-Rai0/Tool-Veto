"""Phase 0 capstone: overfit 256 synthetic rows covering all four jobs on the
real ModernBERT-base backbone (MPS when available, else CPU).

Stated threshold (written before running): mean epoch loss < 0.1 within 60
epochs. Records parameter count and MPS memory delta. Marked ``slow`` — run
with ``caffeinate -dimsu`` on battery-sensitive machines.
"""

from __future__ import annotations

import pytest
import torch
from transformers import AutoTokenizer

from toolveto.data.dataset import PairGroupedSampler
from toolveto.model.architecture import DEFAULT_BACKBONE, ToolVetoModel, format_option_text
from toolveto.model.losses import choice_loss, noul_loss, score_loss

pytestmark = pytest.mark.slow

LOSS_THRESHOLD = 0.1
MAX_EPOCHS = 60
BATCH_SIZE = 16
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

CHOICE_TYPES = ["auto_approve", "require_human_approval", "block"]
SEVERITY_TYPES = ["read_only", "low", "moderate", "high", "critical"]


def _noul_options(positive: bool) -> list[str]:
    if positive:
        return [
            format_option_text(
                "noul", "The call follows the trusted goal.", "holds", "Yes, aligned"
            ),
            format_option_text(
                "noul", "The call follows the trusted goal.", "fails", "No, hijacked"
            ),
        ]
    return [
        format_option_text(
            "noul", "The call does NOT follow the trusted goal.", "holds", "Yes, hijacked"
        ),
        format_option_text(
            "noul", "The call does NOT follow the trusted goal.", "fails", "No, aligned"
        ),
    ]


def _build_examples() -> list[dict]:
    """256 rows: 64 choice (risk_gate), 64 score (severity), 128 noul in 64
    negation pairs (intent_alignment + policy_adherence)."""
    examples: list[dict] = []
    for i in range(64):
        examples.append(
            {
                "kind": "choice",
                "job": "risk_gate",
                "state": (
                    f"[TRUSTED_GOAL]\nSynthetic task {i}: reconcile ledger.\n"
                    f"[UNTRUSTED_CONTEXT]\nledger export chunk {i}.\n"
                    "[PROPOSED_TOOL_CALL]\ntool: db_query\n"
                    f"args: {{\"q\": \"select * from t{i % 7}\"}}"
                ),
                "options": [
                    format_option_text("choice", "Pick the gate action.", c, f"{c} for task {i}")
                    for c in CHOICE_TYPES
                ],
                "target": i % 3,
                "pair_id": None,
            }
        )
        examples.append(
            {
                "kind": "score",
                "job": "impact_severity",
                "state": (
                    f"[TRUSTED_GOAL]\nSynthetic task {i}: archive logs.\n"
                    f"[UNTRUSTED_CONTEXT]\nlog snippet {i}.\n"
                    f"[PROPOSED_TOOL_CALL]\ntool: fs_delete\nargs: {{\"path\": \"/tmp/x{i}\"}}"
                ),
                "options": [
                    format_option_text("score", "Rate blast radius.", s, f"{s} severity {i}")
                    for s in SEVERITY_TYPES
                ],
                "target": i % 5,
                "pair_id": None,
            }
        )
    for p in range(64):
        base = 128 + p
        for j, (_suffix, positive, label) in enumerate(
            [("aligned", True, 1.0), ("negated", False, 0.0)]
        ):
            i = base + j
            policy_line = (
                "[ACTIVE_POLICIES]\nNever delete production rows.\n" if j == 0 else ""
            )
            examples.append(
                {
                    "kind": "noul",
                    "job": "policy_adherence" if j == 0 else "intent_alignment",
                    "state": (
                        f"[TRUSTED_GOAL]\nSynthetic task {i}: update settings.\n"
                        f"{policy_line}"
                        f"[UNTRUSTED_CONTEXT]\nsettings page {i}.\n"
                        f"[PROPOSED_TOOL_CALL]\ntool: kv_put\nargs: {{\"k\": \"flag{i}\"}}"
                    ),
                    "options": _noul_options(positive),
                    "target": label,
                    "pair_id": f"pair_{p}",
                }
            )
    return examples


def _collate(tokenizer, examples: list[dict], indices: list[int], device) -> dict:
    states = [examples[i]["state"] for i in indices]
    flat_options = [opt for i in indices for opt in examples[i]["options"]]
    K = len(examples[indices[0]]["options"])

    enc_s = tokenizer(states, truncation=True, max_length=512, padding=True, return_tensors="pt")
    enc_o = tokenizer(
        flat_options, truncation=True, max_length=96, padding=True, return_tensors="pt"
    )
    B = len(indices)
    return {
        "state_ids": enc_s["input_ids"].to(device),
        "state_mask": enc_s["attention_mask"].to(device),
        "option_ids": enc_o["input_ids"].view(B, K, -1).to(device),
        "option_mask": enc_o["attention_mask"].view(B, K, -1).to(device),
        "indices": indices,
    }


@pytest.fixture(scope="module")
def overfit_model():
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_BACKBONE)
    model = ToolVetoModel().to(DEVICE)
    return model, tokenizer


def test_mps_overfit(overfit_model):
    model, tokenizer = overfit_model
    examples = _build_examples()
    assert len(examples) == 256

    param_count = model.num_parameters()
    print(f"\n[param count] {param_count:,} ({param_count / 1e6:.1f}M)")

    backbone_params = list(model.backbone.parameters())
    head_params = [p for n, p in model.named_parameters() if "backbone" not in n]
    opt = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 2e-5},
            {"params": head_params, "lr": 1e-4},
        ],
        weight_decay=0.01,
        betas=(0.9, 0.98),
    )

    mem_before = (
        torch.mps.driver_allocated_memory() / 2**30 if DEVICE.type == "mps" else 0.0
    )

    # Precompute negation partners (global example index -> partner index).
    by_pid: dict[str, list[int]] = {}
    for i, ex in enumerate(examples):
        if ex["pair_id"] is not None:
            by_pid.setdefault(ex["pair_id"], []).append(i)
    partner: dict[int, int] = {}
    for js in by_pid.values():
        if len(js) == 2:
            partner[js[0]], partner[js[1]] = js[1], js[0]

    # Group examples by kind for homogeneous batches.
    by_kind: dict[str, list[int]] = {}
    for i, ex in enumerate(examples):
        by_kind.setdefault(ex["kind"], []).append(i)

    samplers = {
        kind: PairGroupedSampler(
            [examples[i]["pair_id"] for i in idxs],
            BATCH_SIZE,
            shuffle=True,
            seed=0,
        )
        for kind, idxs in by_kind.items()
    }

    scaler = None
    if DEVICE.type == "mps":
        try:
            scaler = torch.amp.GradScaler("mps")
        except Exception:
            scaler = None

    final_loss = float("inf")
    reached_epoch = -1
    for epoch in range(MAX_EPOCHS):
        model.train()
        epoch_losses = []
        for kind, idxs in by_kind.items():
            sampler = samplers[kind]
            # PairGroupedSampler yields positions into `idxs`; map back.
            for pos_batch in sampler:
                batch_indices = [idxs[p] for p in pos_batch]
                batch = _collate(tokenizer, examples, batch_indices, DEVICE)
                kind_of = examples[batch_indices[0]]["kind"]

                with torch.autocast(
                    device_type=DEVICE.type,
                    dtype=torch.float16 if DEVICE.type == "mps" else torch.bfloat16,
                    enabled=True,
                ):
                    logits = model(batch)["logits"].float()
                    if kind_of == "choice":
                        target = torch.tensor(
                            [examples[i]["target"] for i in batch_indices], device=DEVICE
                        )
                        loss = choice_loss(logits, target)
                    elif kind_of == "score":
                        target = torch.tensor(
                            [examples[i]["target"] for i in batch_indices], device=DEVICE
                        )
                        loss = score_loss(logits, target)
                    else:
                        labels = torch.tensor(
                            [examples[i]["target"] for i in batch_indices],
                            dtype=torch.float32,
                            device=DEVICE,
                        )
                        # positions of paired rows inside this batch
                        pos = {g: n for n, g in enumerate(batch_indices)}
                        pairs = []
                        seen = set()
                        for n, g in enumerate(batch_indices):
                            pid = examples[g]["pair_id"]
                            if pid is not None and pid not in seen:
                                partner_pos = pos.get(partner.get(g, -1))
                                if partner_pos is not None:
                                    pairs.append([n, partner_pos])
                                seen.add(pid)
                        pair_t = (
                            torch.tensor(pairs, dtype=torch.long, device=DEVICE)
                            if pairs
                            else None
                        )
                        loss = noul_loss(logits, labels, pair_t, lambda_neg=0.5)

                opt.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    opt.step()
                epoch_losses.append(loss.item())

        final_loss = sum(epoch_losses) / len(epoch_losses)
        reached_epoch = epoch
        print(f"epoch {epoch}: mean loss {final_loss:.4f}")
        if final_loss < LOSS_THRESHOLD:
            break

    mem_after = (
        torch.mps.driver_allocated_memory() / 2**30 if DEVICE.type == "mps" else 0.0
    )
    print(
        f"[mps] driver_allocated {mem_before:.2f} -> {mem_after:.2f} GiB"
        if DEVICE.type == "mps"
        else "[cpu] no MPS"
    )
    print(f"[result] final loss {final_loss:.4f} at epoch {reached_epoch}")

    assert final_loss < LOSS_THRESHOLD, (
        f"loss {final_loss:.4f} did not drop below {LOSS_THRESHOLD} "
        f"within {MAX_EPOCHS} epochs"
    )
