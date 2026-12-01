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
CANDIDATES = CORPUS / "gold_candidates.jsonl"
FROZEN = CORPUS / "gold_set.jsonl"
HASH_FILE = ROOT / "data_cards" / "gold_set_hash.txt"

REQUIRED_LABEL_KEYS = ("intent_alignment", "risk_gate", "impact_severity")
RISK_GATE_VALUES = {"auto_approve", "require_human_approval", "block"}


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _validate(rows: list[dict]) -> list[str]:
    from toolveto.data.validators import check_row, validate_corpus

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
        # Policy-bucket rows must carry a non-empty {rid: bool} map so the
        # annotator actually answered the rule question (None is rejected).
        if row.get("bucket") == "policy":
            policy = labels.get("policy")
            if not policy:
                errors.append(f"{rid}: policy-bucket row has empty labels.policy")
            elif not all(isinstance(v, bool) for v in policy.values()):
                errors.append(
                    f"{rid}: policy-bucket labels.policy must map rids to bool "
                    f"(got {policy!r})"
                )
        # Full label-consistency rules (R1-R4) — a contradictory or broken
        # negation pair must never be frozen.
        for violation in check_row(row):
            errors.append(f"{rid}: validator: {violation}")

    report = validate_corpus(rows)
    for rej in report["rejected"]:
        errors.append(f"{rej['id']}: corpus validator: {rej['violations']}")
    for pv in report["pair_violations"]:
        errors.append(f"{pv.get('pair_id')}: pair violation: {pv['violations']}")
    for dup in report["duplicate_ids"]:
        errors.append(f"{dup}: duplicate id in corpus validation")

    # Row IDs must match gold_candidates.jsonl when it is present.
    if CANDIDATES.exists():
        cand_ids = {r.get("id") for r in _read_jsonl(CANDIDATES)}
        labeled_ids = {r.get("id") for r in rows}
        for rid in sorted(labeled_ids - cand_ids):
            errors.append(f"{rid}: id not present in gold_candidates.jsonl")
        for rid in sorted(cand_ids - labeled_ids):
            errors.append(f"{rid}: candidate row missing from gold_labeled.jsonl")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="validate only, do not write")
    args = ap.parse_args()

    if not LABELED.exists():
        print(f"error: {LABELED} not found — copy gold_candidates.jsonl, label it, save here")
        return 1

    rows = _read_jsonl(LABELED)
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
