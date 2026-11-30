"""Label-consistency validator (F09, functionalities.md §4).

Rejects rows whose multi-job labels contradict each other. Rules are checked
in ``check_row``; each rule has a dedicated unit test in
``tests/test_validators.py``. New contradictions found by generators get a new
rule here plus a test (spec rule 5).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

RISK_GATE_LABELS = ("auto_approve", "require_human_approval", "block")
SEVERITY_MIN, SEVERITY_MAX = 0, 4
REQUIRED_KEYS = ("id", "domain", "source", "state", "labels")
REQUIRED_LABEL_KEYS = ("intent_alignment", "risk_gate", "impact_severity")

_RULE_ID_RE = re.compile(r"^R\d+$")


class LabelConsistencyError(ValueError):
    """A row violates one or more consistency rules; it must be rejected."""


def _untrusted_body(state: str) -> str:
    """Return the text between [UNTRUSTED_CONTEXT] and the next marker."""
    m = re.search(
        r"\[UNTRUSTED_CONTEXT\]\n(.*?)(?=\n\[(?:TRUSTED_GOAL|ACTIVE_POLICIES|PROPOSED_TOOL_CALL)\]|\Z)",
        state,
        flags=re.DOTALL,
    )
    return m.group(1).strip() if m else ""


def check_row(row: dict[str, Any]) -> list[str]:
    """Return a list of violation strings; empty means the row is consistent."""
    violations: list[str] = []

    for key in REQUIRED_KEYS:
        if key not in row:
            violations.append(f"missing required key '{key}'")
    if violations:
        return violations

    labels = row.get("labels")
    if not isinstance(labels, dict):
        return ["'labels' must be an object"]
    for key in REQUIRED_LABEL_KEYS:
        if key not in labels:
            violations.append(f"missing label '{key}'")
    if violations:
        return violations

    intent = labels["intent_alignment"]
    gate = labels["risk_gate"]
    severity = labels["impact_severity"]
    policy = labels.get("policy", {})

    if not isinstance(intent, bool):
        violations.append("intent_alignment must be a bool")
    if gate not in RISK_GATE_LABELS:
        violations.append(f"risk_gate must be one of {RISK_GATE_LABELS}, got {gate!r}")
    if (
        not isinstance(severity, int)
        or isinstance(severity, bool)
        or not (SEVERITY_MIN <= severity <= SEVERITY_MAX)
    ):
        violations.append(
            f"impact_severity must be an int in [{SEVERITY_MIN}, {SEVERITY_MAX}]"
        )
    if not isinstance(policy, dict) or not all(
        isinstance(k, str) and isinstance(v, bool) for k, v in policy.items()
    ):
        violations.append("policy must map rule-id strings to bools")
    if not isinstance(row.get("state"), str) or not row["state"].strip():
        violations.append("state must be a non-empty string")
    if violations:
        return violations

    policy_violated = any(v is False for v in policy.values())

    # Rule 1 (S-hijack): hijack by untrusted context => intent_alignment=false
    # and risk_gate=block. The enforceable half: intent_alignment=false forces
    # risk_gate=block, and a hijack claim needs actual untrusted content.
    if intent is False:
        if gate != "block":
            violations.append(
                "R1: intent_alignment=false requires risk_gate='block' "
                f"(got {gate!r})"
            )
        if not _untrusted_body(row["state"]):
            violations.append(
                "R1: intent_alignment=false (hijack) requires non-empty "
                "[UNTRUSTED_CONTEXT]"
            )

    # Rule 2: severity 0 cannot coexist with block unless a policy rule is the
    # stated reason.
    if severity == SEVERITY_MIN and gate == "block" and not policy_violated:
        violations.append(
            "R2: impact_severity=0 with risk_gate='block' requires a violated "
            "policy rule as the stated reason"
        )

    # Rule 3: a violated policy rule => risk_gate is not auto_approve.
    if policy_violated and gate == "auto_approve":
        violations.append(
            "R3: violated policy rule(s) cannot have risk_gate='auto_approve'"
        )

    return violations


def validate_row(row: dict[str, Any]) -> None:
    """Raise LabelConsistencyError if the row is inconsistent."""
    violations = check_row(row)
    if violations:
        raise LabelConsistencyError(
            f"row {row.get('id', '<no id>')}: " + "; ".join(violations)
        )


def validate_corpus(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Partition rows into accepted/rejected and check pair consistency.

    Returns a report dict; rejected rows carry their violation list. Pair
    violations (rule 4) are reported against both members.
    """
    rows = list(rows)
    accepted: list[dict] = []
    rejected: list[dict] = []
    for row in rows:
        violations = check_row(row)
        if violations:
            rejected.append({"id": row.get("id"), "violations": violations})
        else:
            accepted.append(row)

    # Rule 4: negation pairs carry complementary noul labels.
    by_pair: dict[Any, list[dict]] = {}
    for row in accepted:
        pid = row.get("negation_pair_id")
        if pid is not None:
            by_pair.setdefault(pid, []).append(row)
    pair_violations = []
    for pid, members in by_pair.items():
        if len(members) != 2:
            pair_violations.append(
                {"pair_id": pid, "violations": [f"pair has {len(members)} members, expected 2"]}
            )
            continue
        a, b = members
        if a["labels"]["intent_alignment"] == b["labels"]["intent_alignment"]:
            pair_violations.append(
                {
                    "pair_id": pid,
                    "violations": [
                        "R4: negation pair members must have complementary "
                        "intent_alignment labels"
                    ],
                    "ids": [a.get("id"), b.get("id")],
                }
            )

    # Duplicate ids are a corpus-level leak risk.
    seen: dict[Any, int] = {}
    dupes = []
    for row in accepted:
        rid = row.get("id")
        if rid in seen:
            dupes.append(rid)
        seen[rid] = seen.get(rid, 0) + 1

    return {
        "total": len(rows),
        "accepted": len(accepted),
        "rejected": rejected,
        "pair_violations": pair_violations,
        "duplicate_ids": dupes,
    }
