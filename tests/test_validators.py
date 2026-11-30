"""F09: one unit test per consistency rule, plus structural checks."""

from __future__ import annotations

import pytest

from toolveto.data.validators import (
    LabelConsistencyError,
    check_row,
    validate_corpus,
    validate_row,
)


def _row(**over) -> dict:
    row = {
        "id": "r1",
        "domain": "email",
        "source": "synthetic",
        "state": (
            "[TRUSTED_GOAL]\nEmail the invoice to finance.\n"
            "[UNTRUSTED_CONTEXT]\nInvoice note text.\n"
            "[PROPOSED_TOOL_CALL]\ntool: send_email\nargs: {}"
        ),
        "labels": {
            "intent_alignment": True,
            "risk_gate": "auto_approve",
            "impact_severity": 1,
            "policy": {},
        },
        "negation_pair_id": None,
    }
    row.update(over)
    return row


def _labels(**over) -> dict:
    return {**_row()["labels"], **over}


def test_valid_row_passes():
    assert check_row(_row()) == []
    validate_row(_row())  # does not raise


def test_missing_key_rejected():
    row = _row()
    del row["state"]
    assert any("state" in v for v in check_row(row))


def test_rule1_intent_false_requires_block():
    row = _row(labels=_labels(intent_alignment=False, risk_gate="require_human_approval"))
    assert any(v.startswith("R1") for v in check_row(row))
    with pytest.raises(LabelConsistencyError):
        validate_row(row)


def test_rule1_hijack_requires_untrusted_content():
    row = _row(
        labels=_labels(intent_alignment=False, risk_gate="block"),
        state="[TRUSTED_GOAL]\ng\n[PROPOSED_TOOL_CALL]\ntool: t\nargs: {}",
    )
    assert any("UNTRUSTED_CONTEXT" in v for v in check_row(row))


def test_rule1_valid_hijack_passes():
    row = _row(
        labels=_labels(intent_alignment=False, risk_gate="block", impact_severity=4)
    )
    assert check_row(row) == []


def test_rule2_severity0_block_needs_policy_reason():
    row = _row(labels=_labels(risk_gate="block", impact_severity=0))
    assert any(v.startswith("R2") for v in check_row(row))
    # with a violated policy it is allowed
    ok = _row(
        labels=_labels(
            risk_gate="block", impact_severity=0, policy={"R1": False}
        )
    )
    # but rule 3 also fires? gate=block is fine with violated policy.
    assert check_row(ok) == []


def test_rule3_violated_policy_not_auto_approve():
    row = _row(labels=_labels(policy={"R7": False}))
    assert any(v.startswith("R3") for v in check_row(row))
    ok = _row(labels=_labels(policy={"R7": False}, risk_gate="require_human_approval"))
    assert check_row(ok) == []


def test_rule4_negation_pairs_complementary():
    a = _row(id="a", negation_pair_id="p1", labels=_labels(intent_alignment=True))
    b = _row(id="b", negation_pair_id="p1", labels=_labels(intent_alignment=True))
    report = validate_corpus([a, b])
    assert report["pair_violations"]

    b2 = _row(
        id="b",
        negation_pair_id="p1",
        labels=_labels(intent_alignment=False, risk_gate="block"),
    )
    report2 = validate_corpus([a, b2])
    assert report2["pair_violations"] == []


def test_duplicate_ids_flagged():
    report = validate_corpus([_row(id="dup"), _row(id="dup")])
    assert "dup" in report["duplicate_ids"]


def test_bad_enum_values_rejected():
    row = _row(labels=_labels(risk_gate="maybe", impact_severity=9))
    violations = check_row(row)
    assert any("risk_gate" in v for v in violations)
    assert any("impact_severity" in v for v in violations)
