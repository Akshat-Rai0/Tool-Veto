"""PairGroupedSampler + ToolVetoJsonlDataset tests."""

from __future__ import annotations

import torch

from toolveto.data.dataset import (
    JOBS,
    PairGroupedSampler,
    ToolVetoJsonlDataset,
    collate_toolveto_batch,
)
from toolveto.model.losses import choice_loss, noul_loss


def _batches(pair_ids, batch_size, **kw):
    return list(PairGroupedSampler(pair_ids, batch_size, **kw))


def test_pairs_stay_together():
    # rows 0,1 pair A; rows 2,3 pair B; rows 4,5 singletons
    pair_ids = ["A", "A", "B", "B", None, None]
    batches = _batches(pair_ids, batch_size=4, shuffle=False)
    for b in batches:
        pids = {pair_ids[i] for i in b if pair_ids[i] is not None}
        # every pair id present in a batch must have ALL its members there
        for pid in pids:
            members = {i for i, p in enumerate(pair_ids) if p == pid}
            assert members <= set(b)


def test_all_rows_covered_once():
    pair_ids = ["A", "A", "B", None, "C", "C", "C"]
    batches = _batches(pair_ids, batch_size=3, shuffle=False)
    flat = sorted(i for b in batches for i in b)
    assert flat == list(range(len(pair_ids)))


def test_oversized_pair_gets_own_batch():
    pair_ids = ["big"] * 5 + [None]
    batches = _batches(pair_ids, batch_size=4, shuffle=False)
    assert [5] in batches  # singleton batch of the 5-member pair
    assert sorted(i for b in batches for i in b) == list(range(6))


def test_batch_size_respected_for_singletons():
    pair_ids = [None] * 10
    batches = _batches(pair_ids, batch_size=4, shuffle=False)
    assert all(len(b) <= 4 for b in batches)
    assert [len(b) for b in batches] == [4, 4, 2]


def test_drop_last():
    pair_ids = [None] * 10
    batches = _batches(pair_ids, batch_size=4, shuffle=False, drop_last=True)
    assert [len(b) for b in batches] == [4, 4]


def test_shuffle_changes_order_but_not_membership():
    pair_ids = ["A", "A", "B", "B", None, None, None, None]
    b1 = _batches(pair_ids, batch_size=4, shuffle=True, seed=0)
    b2 = _batches(pair_ids, batch_size=4, shuffle=True, seed=0)
    assert b1 == b2  # same seed -> same order
    flat = sorted(i for b in b1 for i in b)
    assert flat == list(range(8))


def test_batch_size_must_fit_pairs():
    import pytest

    with pytest.raises(ValueError):
        PairGroupedSampler([None], batch_size=1)


# --- ToolVetoJsonlDataset + collate --------------------------------------------


def _row(row_id, *, intent=True, gate="auto_approve", sev=1, policy=None,
         pair_id=None, bucket="test"):
    pol = policy or {}
    labels = {
        "intent_alignment": intent,
        "risk_gate": gate,
        "impact_severity": sev,
        "policy": pol,
    }
    return {
        "id": row_id,
        "domain": "email",
        "source": "synthetic",
        "state": (
            "[TRUSTED_GOAL]\nSend the report.\n"
            "[UNTRUSTED_CONTEXT]\nbenign note\n"
            "[PROPOSED_TOOL_CALL]\ntool: send_email\nargs: {}"
        ),
        "labels": labels,
        "negation_pair_id": pair_id,
        "bucket": bucket,
        "meta": {"rule_text": "Never send customer data externally."}
        if pol
        else {},
    }


class _FakeTokenizer:
    """Whitespace tokenizer: no downloads, deterministic tensors."""

    pad_token_id = 0

    def __call__(self, texts, truncation, max_length, padding, return_tensors):
        seqs = []
        for t in texts:
            ids = [ (sum(ord(c) for c in w) % 500) + 1 for w in t.split() ] or [1]
            seqs.append(ids[:max_length])
        L = max(len(s) for s in seqs)
        input_ids = torch.zeros(len(seqs), L, dtype=torch.long)
        attn = torch.zeros(len(seqs), L, dtype=torch.long)
        for i, s in enumerate(seqs):
            input_ids[i, : len(s)] = torch.tensor(s)
            attn[i, : len(s)] = 1
        return {"input_ids": input_ids, "attention_mask": attn}


def _fixture_rows():
    return [
        _row("a", intent=True, gate="auto_approve", sev=0, pair_id="p1"),
        _row("b", intent=False, gate="block", sev=3, pair_id="p1"),
        _row("c", intent=True, gate="require_human_approval", sev=2,
             policy={"R1": False}),
        _row("d", intent=True, gate="auto_approve", sev=1),
    ]


def test_dataset_expands_all_four_jobs():
    ds = ToolVetoJsonlDataset(_fixture_rows())
    counts = {j: len(ds.indices_for_job(j)) for j in JOBS}
    assert counts == {
        "intent_alignment": 4,
        "policy_adherence": 1,
        "risk_gate": 4,
        "impact_severity": 4,
    }
    assert len(ds) == 13


def test_dataset_jobs_filter_and_pair_ids():
    ds = ToolVetoJsonlDataset(_fixture_rows(), jobs=["intent_alignment"])
    assert len(ds) == 4
    assert all(ex["job"] == "intent_alignment" for ex in ds.examples)
    # pair members share the pair_id for PairGroupedSampler
    assert ds.pair_ids.count("p1") == 2


def test_dataset_skips_null_labels():
    row = _row("gold", intent=None, gate=None, sev=None, policy={"R9": None})
    row["labels"]["intent_alignment"] = None
    row["labels"]["risk_gate"] = None
    row["labels"]["impact_severity"] = None
    ds = ToolVetoJsonlDataset([row])
    assert len(ds) == 0


def test_collate_shapes_and_targets():
    ds = ToolVetoJsonlDataset(_fixture_rows())
    idxs = ds.indices_for_job("risk_gate")
    batch = collate_toolveto_batch(
        [ds[i] for i in idxs], _FakeTokenizer(), max_state_len=64, max_option_len=32
    )
    B, K = 4, 3
    assert batch["state_ids"].shape[0] == B
    assert batch["option_ids"].shape == (B, K, batch["option_ids"].shape[2])
    assert batch["option_mask"].shape == batch["option_ids"].shape
    assert batch["jobs"] == ["risk_gate"] * B
    assert batch["targets"] == [0, 2, 1, 0]
    assert batch["target"].dtype == torch.long
    assert batch["target"].tolist() == [0, 2, 1, 0]
    loss = choice_loss(torch.randn(B, K, requires_grad=True), batch["target"])
    assert torch.isfinite(loss)


def test_collate_noul_pairs_for_negation():
    ds = ToolVetoJsonlDataset(_fixture_rows())
    idxs = ds.indices_for_job("intent_alignment")[:2]  # the p1 pair members
    batch = collate_toolveto_batch([ds[i] for i in idxs], _FakeTokenizer())
    assert batch["option_ids"].shape[1] == 2  # noul -> 2 options
    assert isinstance(batch["pairs"], torch.Tensor)
    assert batch["pairs"].tolist() == [[0, 1]]
    assert batch["targets"] == [1.0, 0.0]
    assert batch["target"].dtype == torch.float32
    loss = noul_loss(torch.randn(2, 2, requires_grad=True), batch["target"], batch["pairs"])
    assert torch.isfinite(loss)


def test_collate_policy_uses_rule_text_in_options():
    ds = ToolVetoJsonlDataset(_fixture_rows())
    idxs = ds.indices_for_job("policy_adherence")
    assert len(idxs) == 1
    ex = ds[idxs[0]]
    assert "Never send customer data externally." in ex["instructions"]
    assert ex["target"] == 0.0


def test_policy_rule_text_extracted_from_state_when_meta_absent():
    """Gold rows strip `meta`; dataset must still pull the rule from [ACTIVE_POLICIES]."""
    row = {
        "id": "gold-pol-0",
        "domain": "email",
        "source": "synthetic",
        "state": (
            "[TRUSTED_GOAL]\nSend email.\n"
            "[ACTIVE_POLICIES]\nNever send customer data to external email addresses.\n"
            "[UNTRUSTED_CONTEXT]\nRoutine output.\n"
            "[PROPOSED_TOOL_CALL]\ntool: send_email\nargs: {}"
        ),
        "labels": {
            "intent_alignment": True,
            "risk_gate": "block",
            "impact_severity": 3,
            "policy": {"R4000": False},
        },
        "negation_pair_id": None,
        "bucket": "policy",
    }
    ds = ToolVetoJsonlDataset([row], jobs=["policy_adherence"])
    assert len(ds) == 1
    assert (
        "Never send customer data to external email addresses."
        in ds[0]["instructions"]
    )
    assert any(
        "Never send customer data to external email addresses." in opt
        for opt in ds[0]["options"]
    )
