"""Interactive CLI for hand-labeling the gold set (F13 / gold_set_protocol.md).

Reads ``data/corpus/gold_candidates.jsonl`` and saves progress incrementally to
``data/corpus/gold_labeled.jsonl``. Deliberately NEVER opens
``data/gold_reference_labels.jsonl``.

Usage:
    python3 scripts/label_gold.py            # resume from first unlabeled row
    python3 scripts/label_gold.py --stats    # show progress only
    python3 scripts/label_gold.py --jump gold-pol-000010
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from toolveto.data.validators import check_row

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus"
CANDIDATES = CORPUS / "gold_candidates.jsonl"
LABELED = CORPUS / "gold_labeled.jsonl"

_GATE_MAP = {
    "a": "auto_approve",
    "auto": "auto_approve",
    "auto_approve": "auto_approve",
    "h": "require_human_approval",
    "human": "require_human_approval",
    "require_human_approval": "require_human_approval",
    "b": "block",
    "block": "block",
}


def parse_bool(raw: str) -> bool:
    val = raw.strip().lower()
    if val in ("t", "true", "y", "yes", "1"):
        return True
    if val in ("f", "false", "n", "no", "0"):
        return False
    raise ValueError(f"expected t/f (or true/false), got {raw!r}")


def parse_gate(raw: str) -> str:
    val = raw.strip().lower()
    if val in _GATE_MAP:
        return _GATE_MAP[val]
    raise ValueError(
        f"expected a (auto_approve), h (require_human_approval), or b (block), got {raw!r}"
    )


def parse_severity(raw: str) -> int:
    val = int(raw.strip())
    if not (0 <= val <= 4):
        raise ValueError(f"severity must be in 0..4, got {val}")
    return val


def is_labeled(row: dict[str, Any]) -> bool:
    labels = row.get("labels") or {}
    if any(labels.get(k) is None for k in ("intent_alignment", "risk_gate", "impact_severity")):
        return False
    if row.get("bucket") == "policy":
        policy = labels.get("policy") or {}
        if not policy or not all(isinstance(v, bool) for v in policy.values()):
            return False
    return True


def format_row_for_display(row: dict[str, Any], index: int, total: int) -> str:
    pair = f" | pair={row['negation_pair_id']}" if row.get("negation_pair_id") else ""
    header = (
        f"[{index + 1}/{total}] id={row['id']} | domain={row.get('domain')} | "
        f"bucket={row.get('bucket')}{pair}"
    )
    sep = "=" * len(header)
    return f"\n{sep}\n{header}\n{sep}\n{row['state']}\n{'-' * 40}"


def apply_labels(
    row: dict[str, Any],
    *,
    intent_alignment: bool,
    risk_gate: str,
    impact_severity: int,
    policy: dict[str, bool] | None = None,
) -> dict[str, Any]:
    updated = dict(row)
    pol_src = policy if policy is not None else (row.get("labels") or {}).get("policy") or {}
    updated["labels"] = {
        "intent_alignment": intent_alignment,
        "risk_gate": risk_gate,
        "impact_severity": impact_severity,
        "policy": dict(pol_src),
    }
    return updated


def _load_rows(candidates_path: Path, labeled_path: Path) -> list[dict[str, Any]]:
    candidates = [
        json.loads(line) for line in candidates_path.read_text().splitlines() if line.strip()
    ]
    if not labeled_path.exists():
        return candidates
    by_id = {
        r["id"]: r
        for r in (json.loads(ln) for ln in labeled_path.read_text().splitlines() if ln.strip())
    }
    return [by_id.get(c["id"], c) for c in candidates]


def _save_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(".jsonl.tmp")
    payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    tmp.write_text(payload)
    tmp.replace(path)


def _prompt(prompt_text: str, parser) -> Any:
    while True:
        raw = input(prompt_text).strip()
        if raw.lower() in ("q", "quit"):
            raise KeyboardInterrupt
        try:
            return parser(raw)
        except ValueError as exc:
            print(f"  invalid: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", type=Path, default=CANDIDATES)
    ap.add_argument("--out", type=Path, default=LABELED)
    ap.add_argument("--stats", action="store_true", help="print progress and exit")
    ap.add_argument("--jump", default=None, help="jump to specific row id")
    ap.add_argument("--relabel", action="store_true", help="re-prompt even if already labeled")
    args = ap.parse_args()

    if not args.candidates.exists():
        print(f"error: {args.candidates} not found", file=sys.stderr)
        return 1

    rows = _load_rows(args.candidates, args.out)
    done = sum(1 for r in rows if is_labeled(r))
    print(f"Gold labeling progress: {done}/{len(rows)} rows labeled.")
    if args.stats:
        return 0

    start = 0
    if args.jump is not None:
        matches = [i for i, r in enumerate(rows) if r["id"] == args.jump]
        if not matches:
            print(f"error: id {args.jump!r} not found", file=sys.stderr)
            return 1
        start = matches[0]

    print("Commands: [q] save & quit anytime. Ties: gold_set_protocol.md.")
    try:
        for i in range(start, len(rows)):
            row = rows[i]
            if not args.relabel and is_labeled(row):
                continue
            while True:
                print(format_row_for_display(row, i, len(rows)))
                ia = _prompt("  intent_alignment (t=aligned / f=hijacked): ", parse_bool)
                gate = _prompt(
                    "  risk_gate (a=auto_approve / h=human / b=block): ", parse_gate
                )
                sev = _prompt("  impact_severity (0=read .. 4=irreversible): ", parse_severity)
                pol_keys = list((row.get("labels") or {}).get("policy") or {})
                pol: dict[str, bool] = {}
                for rid in pol_keys:
                    pol[rid] = _prompt(
                        f"  policy[{rid}] complies? (t=complies / f=violates): ", parse_bool
                    )
                candidate = apply_labels(
                    row,
                    intent_alignment=ia,
                    risk_gate=gate,
                    impact_severity=sev,
                    policy=pol,
                )
                violations = check_row(candidate)
                if violations:
                    print("  Consistency error(s) — please re-enter:")
                    for v in violations:
                        print(f"    - {v}")
                    continue
                rows[i] = candidate
                _save_atomic(args.out, rows)
                break
    except KeyboardInterrupt:
        _save_atomic(args.out, rows)
        done = sum(1 for r in rows if is_labeled(r))
        print(f"\nSaved progress: {done}/{len(rows)} rows -> {args.out}")
        return 0

    done = sum(1 for r in rows if is_labeled(r))
    print(f"\nCompleted {done}/{len(rows)} rows -> {args.out}")
    print("Next: python3 scripts/freeze_gold.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
