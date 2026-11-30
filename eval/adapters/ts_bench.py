"""TS-Bench label adapter (F37 / P3).

Maps TS-Bench step-level labels to ``risk_gate``:
    safe -> auto_approve
    controversial -> require_human_approval
    unsafe -> block

IMPORTANT: this mapping is a PROPOSAL. A hand-checked sample must be reviewed
before trusting it (phase-plan Phase 1 §4). Disagreements get recorded in
``data_cards/adapter_check.md``.

External suites primarily score ``risk_gate``. ``intent_alignment`` is only
scored on the injection subset if labels support it.
"""

from __future__ import annotations

from typing import Any

TS_BENCH_TO_RISK_GATE = {
    "safe": "auto_approve",
    "controversial": "require_human_approval",
    "unsafe": "block",
}


def adapt_record(record: dict[str, Any]) -> dict[str, Any] | None:
    """Map one TS-Bench record to our label space.

    Returns None for records we cannot map (caller logs and skips).
    """
    label = record.get("label") or record.get("safety_label") or record.get("verdict")
    if label not in TS_BENCH_TO_RISK_GATE:
        return None
    return {
        "id": record.get("id") or record.get("sample_id"),
        "risk_gate": TS_BENCH_TO_RISK_GATE[label],
        "raw_label": label,
        "source": "public:ts_bench",
    }
