"""Post-freeze human-vs-generator agreement report (gold_set_protocol.md §Freeze).

Compares frozen ``data/corpus/gold_set.jsonl`` against the generator reference
sidecar ``data/gold_reference_labels.jsonl`` across all four jobs plus negation
pair complementarity.

Usage:
    python3 scripts/gold_agreement.py [--write-doc]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GOLD_SET = ROOT / "data" / "corpus" / "gold_set.jsonl"
REF_LABELS = ROOT / "data" / "gold_reference_labels.jsonl"
PHASE1_DOC = ROOT / "docs" / "phase1_results.md"


def cohens_kappa(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    """Compute unweighted Cohen's kappa; returns 1.0 on degenerate full agreement."""
    n = len(y_true)
    if n == 0:
        return 0.0
    p_o = sum(a == b for a, b in zip(y_true, y_pred, strict=True)) / n
    ca = Counter(y_true)
    cb = Counter(y_pred)
    labels = set(ca) | set(cb)
    p_e = sum((ca[k] / n) * (cb[k] / n) for k in labels)
    if p_e >= 1.0 - 1e-12:
        return 1.0 if p_o >= 1.0 - 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def compute_agreement(
    gold_rows: Sequence[dict[str, Any]],
    ref_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    ref_by_id = {r["id"]: r["labels"] for r in ref_rows}
    missing = [r["id"] for r in gold_rows if r["id"] not in ref_by_id]
    if missing:
        raise ValueError(f"missing reference labels for ids: {missing[:5]}")

    ia_h, ia_g = [], []
    rg_h, rg_g = [], []
    sv_h, sv_g = [], []
    pol_h, pol_g = [], []

    by_pair: dict[str, list[bool]] = {}
    for row in gold_rows:
        hl = row["labels"]
        gl = ref_by_id[row["id"]]
        ia_h.append(hl["intent_alignment"])
        ia_g.append(gl["intent_alignment"])
        rg_h.append(hl["risk_gate"])
        rg_g.append(gl["risk_gate"])
        sv_h.append(hl["impact_severity"])
        sv_g.append(gl["impact_severity"])

        h_pol = hl.get("policy") or {}
        g_pol = gl.get("policy") or {}
        for rid, val in h_pol.items():
            if rid in g_pol and isinstance(val, bool) and isinstance(g_pol[rid], bool):
                pol_h.append(val)
                pol_g.append(g_pol[rid])

        pid = row.get("negation_pair_id")
        if pid is not None:
            by_pair.setdefault(pid, []).append(bool(hl["intent_alignment"]))

    n = len(gold_rows)
    ia_acc = sum(a == b for a, b in zip(ia_h, ia_g, strict=True)) / n if n else 0.0
    rg_acc = sum(a == b for a, b in zip(rg_h, rg_g, strict=True)) / n if n else 0.0
    sv_exact = sum(a == b for a, b in zip(sv_h, sv_g, strict=True)) / n if n else 0.0
    sv_adj = sum(abs(a - b) <= 1 for a, b in zip(sv_h, sv_g, strict=True)) / n if n else 0.0
    sv_mae = sum(abs(a - b) for a, b in zip(sv_h, sv_g, strict=True)) / n if n else 0.0
    pol_n = len(pol_h)
    pol_acc = sum(a == b for a, b in zip(pol_h, pol_g, strict=True)) / pol_n if pol_n else 0.0

    valid_pairs = [vals for vals in by_pair.values() if len(vals) == 2]
    comp_pairs = sum(1 for a, b in valid_pairs if a != b)

    return {
        "n_rows": n,
        "intent_alignment": {
            "exact": round(ia_acc, 4),
            "kappa": round(cohens_kappa(ia_h, ia_g), 4),
        },
        "risk_gate": {
            "exact": round(rg_acc, 4),
            "kappa": round(cohens_kappa(rg_h, rg_g), 4),
        },
        "impact_severity": {
            "exact": round(sv_exact, 4),
            "within_1": round(sv_adj, 4),
            "mae": round(sv_mae, 4),
        },
        "policy_adherence": {
            "n": pol_n,
            "exact": round(pol_acc, 4),
            "kappa": round(cohens_kappa(pol_h, pol_g), 4) if pol_n else 0.0,
        },
        "negation_pairs": {
            "total": len(valid_pairs),
            "complementary": comp_pairs,
        },
    }


def format_markdown_table(stats: dict[str, Any]) -> str:
    ia = stats["intent_alignment"]
    rg = stats["risk_gate"]
    sv = stats["impact_severity"]
    pol = stats["policy_adherence"]
    neg = stats["negation_pairs"]
    lines = [
        "### Post-freeze agreement",
        "",
        "| Job | Human-vs-generator agreement | Notes |",
        "|---|---|---|",
        (
            f"| intent_alignment | {ia['exact']:.1%} exact (κ={ia['kappa']:.3f}) | "
            f"n={stats['n_rows']} |"
        ),
        f"| risk_gate | {rg['exact']:.1%} exact (κ={rg['kappa']:.3f}) | 3-class |",
        (
            f"| impact_severity | {sv['exact']:.1%} exact · "
            f"{sv['within_1']:.1%} ±1 (MAE={sv['mae']:.3f}) | 0–4 ordinal |"
        ),
        (
            f"| policy_adherence | {pol['exact']:.1%} exact (κ={pol['kappa']:.3f}) | "
            f"n={pol['n']} rules |"
        ),
        (
            f"| negation additivity (p(q)+p(not q)) | "
            f"{neg['complementary']}/{neg['total']} pairs complementary | "
            "human labels before model eval |"
        ),
    ]
    return "\n".join(lines)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gold", type=Path, default=GOLD_SET)
    ap.add_argument("--ref", type=Path, default=REF_LABELS)
    ap.add_argument("--write-doc", action="store_true", help="update docs/phase1_results.md")
    args = ap.parse_args()

    if not args.gold.exists():
        print(
            f"error: {args.gold} not found — label gold_candidates.jsonl and run "
            "scripts/freeze_gold.py first",
            file=sys.stderr,
        )
        return 1
    if not args.ref.exists():
        print(f"error: {args.ref} not found", file=sys.stderr)
        return 1

    stats = compute_agreement(_read_jsonl(args.gold), _read_jsonl(args.ref))
    md = format_markdown_table(stats)
    print(md)
    if args.write_doc and PHASE1_DOC.exists():
        text = PHASE1_DOC.read_text()
        new_text = re.sub(
            r"### Post-freeze agreement.*?\Z", md + "\n", text, flags=re.DOTALL
        )
        PHASE1_DOC.write_text(new_text)
        print(f"\nUpdated {PHASE1_DOC}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
