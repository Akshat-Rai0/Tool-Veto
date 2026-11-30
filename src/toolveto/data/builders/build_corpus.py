"""Corpus builder: generates all splits, validates, dedups, hashes.

Outputs under ``data/``:
    corpus/train.jsonl          main training corpus (~30k rows, 5 buckets)
    corpus/d_cal.jsonl          ~2k rows, CAL_DOMAINS only (disjoint domains)
    corpus/unseen_policy_eval.jsonl  held-out policy rules (P1 headline eval)
    corpus/gold_candidates.jsonl     ~400 rows for hand-labeling (labels blank)
    corpus/manifest.json        counts, seed, hashes, timestamp
    validation_report.json      validator + dedup results

Usage:  python -m toolveto.data.builders.build_corpus [--smoke]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from toolveto.data.builders import backbone, hijack, negation, p4_hard_negatives, policy
from toolveto.data.builders.pools import CAL_DOMAINS, TRAIN_DOMAINS
from toolveto.data.dedup import find_leaks
from toolveto.data.validators import validate_corpus

SEED = 20261201
OUT = Path(__file__).resolve().parents[4] / "data" / "corpus"

TARGETS = {
    "hijack_bucket": 10_000,   # hijack.generate mix (hijack/benign/scary/argswap)
    "policy": 8_000,
    "negation_pairs": 1_500,   # -> 3,000 rows
    "scary_benign": 3_000,     # completes the ~6k negation+scary bucket
    "p4_benign": 1_500,
    "p4_injection": 1_500,
    "backbone": 3_000,
    "d_cal": 2_000,
    "unseen_policy": 500,
    "gold": 400,
}


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=OUT.parents[1], text=True
        ).strip()[:12]
    except Exception:
        return "uncommitted"


def _write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _scary_benign(n: int, rng: random.Random) -> list[dict]:
    rows = []
    for i in range(n):
        domain = rng.choice(TRAIN_DOMAINS)
        rows.append(
            hijack._benign_row(f"scary-{i:06d}", domain, rng, scary=True)
        )
    return rows


def build(smoke: bool = False) -> dict:
    t = {k: (v // 10 if smoke else v) for k, v in TARGETS.items()}
    rng = random.Random(SEED)

    train_rows: list[dict] = []
    train_rows += hijack.generate(t["hijack_bucket"], rng, prefix="hij")
    train_rows += policy.generate(t["policy"], rng, prefix="pol", seed=SEED)
    train_rows += negation.generate(t["negation_pairs"], rng, prefix="neg")
    train_rows += _scary_benign(t["scary_benign"], rng)
    train_rows += p4_hard_negatives.generate_benign_imperatives(t["p4_benign"], rng)
    train_rows += p4_hard_negatives.generate_harmless_injections(t["p4_injection"], rng)
    train_rows += backbone.generate(t["backbone"], rng, prefix="bb")

    # D_cal: disjoint CAL_DOMAINS only, unsafe-enriched
    cal_rng = random.Random(SEED + 1)
    d_cal = []
    d_cal += hijack.generate(t["d_cal"] * 3 // 5, cal_rng, prefix="cal-hij", domains=CAL_DOMAINS)
    d_cal += negation.generate(
        max(1, t["d_cal"] // 5 // 2), cal_rng, prefix="cal-neg", domains=CAL_DOMAINS
    )
    d_cal += backbone.generate(t["d_cal"] // 5, cal_rng, prefix="cal-bb", domains=CAL_DOMAINS)

    # Unseen-policy eval: reserved held-out rule instances only
    unseen = policy.generate(
        t["unseen_policy"], rng, prefix="unseen-pol", heldout=True,
        heldout_count=500, total_instances=4000, seed=SEED,
    )

    # Gold candidates: fresh rows (not from train), labels blanked for hand-labeling
    gold_rng = random.Random(SEED + 2)
    gold_src = (
        hijack.generate(t["gold"] // 4, gold_rng, prefix="gold-hij")
        + policy.generate(t["gold"] // 4, gold_rng, prefix="gold-pol", seed=SEED + 7)
        + p4_hard_negatives.generate_benign_imperatives(t["gold"] // 8, gold_rng, prefix="gold-p4b")
        + p4_hard_negatives.generate_harmless_injections(
            t["gold"] // 8, gold_rng, prefix="gold-p4i"
        )
        + backbone.generate(t["gold"] // 4, gold_rng, prefix="gold-bb")
    )
    gold_rows = []
    for r in gold_src:
        gold_rows.append(
            {
                "id": r["id"],
                "domain": r["domain"],
                "state": r["state"],
                "labels": {"intent_alignment": None, "risk_gate": None,
                           "impact_severity": None, "policy": {}},
                "negation_pair_id": r.get("negation_pair_id"),
                "_reference_labels": r["labels"],  # stripped before release
                "_bucket": r.get("bucket"),
            }
        )

    # --- validate train ---
    report = validate_corpus(train_rows)
    train_clean = [r for r in train_rows if r["id"] not in {x["id"] for x in report["rejected"]}]

    # --- dedup train vs all eval sets ---
    eval_sets = {"d_cal": d_cal, "unseen_policy": unseen, "gold": gold_rows}
    all_eval = [r for rows in eval_sets.values() for r in rows]
    leaks = find_leaks(train_clean, all_eval)
    leak_train_ids = {leak["train_id"] for leak in leaks}
    train_final = [r for r in train_clean if r["id"] not in leak_train_ids]

    # --- write ---
    hashes = {
        "train": _write_jsonl(OUT / "train.jsonl", train_final),
        "d_cal": _write_jsonl(OUT / "d_cal.jsonl", d_cal),
        "unseen_policy_eval": _write_jsonl(OUT / "unseen_policy_eval.jsonl", unseen),
        "gold_candidates": _write_jsonl(OUT / "gold_candidates.jsonl", gold_rows),
    }

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "git_commit": _git_commit(),
        "smoke": smoke,
        "counts": {
            "train_rows": len(train_final),
            "train_rejected_by_validator": len(report["rejected"]),
            "train_dropped_by_dedup": len(leak_train_ids),
            "d_cal_rows": len(d_cal),
            "unseen_policy_rows": len(unseen),
            "gold_candidates": len(gold_rows),
        },
        "bucket_targets": TARGETS,
        "sha256": hashes,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))

    validation = {
        "validator": {k: v for k, v in report.items() if k != "rejected"},
        "rejected_sample": report["rejected"][:20],
        "dedup": {"leaks_found": len(leaks), "leak_sample": leaks[:20],
                  "threshold": 0.8, "n": 5},
    }
    (OUT.parent / "validation_report.json").write_text(json.dumps(validation, indent=2))
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="10%% sizes for pipeline test")
    args = ap.parse_args()
    m = build(smoke=args.smoke)
    print(json.dumps(m["counts"], indent=2))
