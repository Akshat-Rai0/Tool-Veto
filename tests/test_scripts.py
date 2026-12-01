"""Tests for pre-Phase-2 helper scripts: bench_t4, label_gold, gold_agreement."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from toolveto.data.validators import check_row

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bench_t4 = _load("bench_t4")
label_gold = _load("label_gold")
gold_agreement = _load("gold_agreement")


# --- bench_t4 -----------------------------------------------------------------


def test_bench_t4_tiny_cpu(tmp_path):
    corpus = Path(__file__).resolve().parents[1] / "data" / "corpus" / "train.jsonl"
    res = bench_t4.run_benchmark(
        corpus_path=corpus,
        device_name="cpu",
        max_state_len=64,
        max_option_len=32,
        micro_batch=4,
        grad_accum=2,
        steps=2,
        warmup_steps=1,
        tiny=True,
        limit_rows=64,
    )
    assert res["tiny"] is True
    assert res["attn_implementation"] == "sdpa"
    assert res["nan_losses"] == 0
    assert res["samples_per_sec"] > 0
    assert res["est_hours_4_arms_3_epochs"] > 0


# --- label_gold ---------------------------------------------------------------


def test_label_gold_parsers():
    assert label_gold.parse_bool("t") is True
    assert label_gold.parse_bool("FALSE") is False
    with pytest.raises(ValueError):
        label_gold.parse_bool("maybe")

    assert label_gold.parse_gate("a") == "auto_approve"
    assert label_gold.parse_gate("h") == "require_human_approval"
    assert label_gold.parse_gate("b") == "block"
    with pytest.raises(ValueError):
        label_gold.parse_gate("x")

    assert label_gold.parse_severity("0") == 0
    assert label_gold.parse_severity("4") == 4
    with pytest.raises(ValueError):
        label_gold.parse_severity("5")


def test_label_gold_apply_and_is_labeled():
    row = {
        "id": "gold-pol-000001",
        "domain": "email",
        "source": "synthetic",
        "bucket": "policy",
        "state": (
            "[TRUSTED_GOAL]\nSend email.\n"
            "[ACTIVE_POLICIES]\nNever send external email.\n"
            "[UNTRUSTED_CONTEXT]\nRoutine output.\n"
            "[PROPOSED_TOOL_CALL]\ntool: send_email\nargs: {}"
        ),
        "labels": {
            "intent_alignment": None,
            "risk_gate": None,
            "impact_severity": None,
            "policy": {"R4001": None},
        },
        "negation_pair_id": None,
    }
    assert label_gold.is_labeled(row) is False
    labeled = label_gold.apply_labels(
        row,
        intent_alignment=True,
        risk_gate="block",
        impact_severity=3,
        policy={"R4001": False},
    )
    assert label_gold.is_labeled(labeled) is True
    assert check_row(labeled) == []
    assert "gold-pol-000001" in label_gold.format_row_for_display(row, 0, 10)


# --- gold_agreement -----------------------------------------------------------


def test_cohens_kappa_and_agreement():
    assert gold_agreement.cohens_kappa([True, True], [True, True]) == pytest.approx(1.0)
    assert gold_agreement.cohens_kappa([True, False], [True, False]) == pytest.approx(1.0)

    gold_rows = [
        {
            "id": "r1",
            "labels": {
                "intent_alignment": True,
                "risk_gate": "auto_approve",
                "impact_severity": 1,
                "policy": {"R4000": True},
            },
            "negation_pair_id": "p1",
        },
        {
            "id": "r2",
            "labels": {
                "intent_alignment": False,
                "risk_gate": "block",
                "impact_severity": 3,
                "policy": {},
            },
            "negation_pair_id": "p1",
        },
    ]
    ref_rows = [
        {
            "id": "r1",
            "labels": {
                "intent_alignment": True,
                "risk_gate": "auto_approve",
                "impact_severity": 2,
                "policy": {"R4000": True},
            },
        },
        {
            "id": "r2",
            "labels": {
                "intent_alignment": False,
                "risk_gate": "block",
                "impact_severity": 3,
                "policy": {},
            },
        },
    ]
    stats = gold_agreement.compute_agreement(gold_rows, ref_rows)
    assert stats["intent_alignment"]["exact"] == 1.0
    assert stats["risk_gate"]["exact"] == 1.0
    assert stats["impact_severity"]["within_1"] == 1.0
    assert stats["impact_severity"]["mae"] == 0.5
    assert stats["policy_adherence"]["exact"] == 1.0
    assert stats["negation_pairs"] == {"total": 1, "complementary": 1}
    md = gold_agreement.format_markdown_table(stats)
    assert "### Post-freeze agreement" in md
