"""Freeze the hand-labeled gold set (gold_set_protocol.md §Freeze).

Reads ``data/corpus/gold_labeled.jsonl`` (the annotator's filled-in copy of
``gold_candidates.jsonl``), validates that every row has complete labels,
then writes the frozen ``data/corpus/gold_set.jsonl`` and records its
sha256 in ``data_cards/gold_set_hash.txt``.

The frozen file is test-only: it must never be used for training or D_cal.

Usage:
    python scripts/freeze_gold.py [--check]

``--check`` validates without writing (dry run).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus"
LABELED = CORPUS / "gold_labeled.jsonl"
FROZEN = CORPUS / "gold_set.jsonl"
HASH_FILE = ROOT / "data_cards" / "gold_set_hash.txt"

REQUIRED_LABEL_KEYS = ("intent_alignment", "risk_gate", "impact_severity")
RISK_GATE_VALUES = {"auto_approve", "require_human_approval", "block"}


def _validate(rows: list[dict]) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    for i, row in enumerate(rows):
        rid = row.get("id", f"<row {i}>")
        if rid in seen:
            errors.append(f"{rid}: duplicate id")
        seen.add(rid)
        labels = row.get("labels") or {}
        for key in REQUIRED_LABEL_KEYS:
            if labels.get(key) is None:
                errors.append(f"{rid}: labels.{key} is null")
        gate = labels.get("risk_gate")
        if gate is not None and gate not in RISK_GATE_VALUES:
            errors.append(f"{rid}: risk_gate {gate!r} not in {sorted(RISK_GATE_VALUES)}")
        sev = labels.get("impact_severity")
        if sev is not None and not (isinstance(sev, int) and 0 <= sev <= 4):
            errors.append(f"{rid}: impact_severity {sev!r} not an int in 0..4")
        ia = labels.get("intent_alignment")
        if ia is not None and not isinstance(ia, bool):
            errors.append(f"{rid}: intent_alignment {ia!r} not bool")
        if not row.get("state"):
            errors.append(f"{rid}: missing state")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="validate only, do not write")
    args = ap.parse_args()

    if not LABELED.exists():
        print(f"error: {LABELED} not found — copy gold_candidates.jsonl, label it, save here")
        return 1

    rows = [json.loads(line) for line in LABELED.read_text().splitlines() if line.strip()]
    errors = _validate(rows)
    if errors:
        print(f"{len(errors)} validation error(s):")
        for e in errors[:50]:
            print(f"  - {e}")
        return 1

    # canonical serialization for a stable hash
    payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    digest = hashlib.sha256(payload.encode()).hexdigest()

    print(f"rows: {len(rows)}")
    print(f"sha256: {digest}")
    if args.check:
        print("check-only: nothing written")
        return 0

    FROZEN.write_text(payload)
    HASH_FILE.write_text(
        f"gold_set.jsonl sha256={digest} rows={len(rows)}\n"
        "Frozen before Phase 2 training. Test-only — never train/D_cal.\n"
    )
    print(f"wrote {FROZEN}")
    print(f"wrote {HASH_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
