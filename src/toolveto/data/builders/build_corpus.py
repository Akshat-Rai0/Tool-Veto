"""Corpus builder: generates all splits, validates, dedups, hashes.

Outputs under ``data/``:
    corpus/train.jsonl          main training corpus (~30k rows, 5 buckets)
    corpus/d_cal.jsonl          ~2k rows, CAL_DOMAINS only (disjoint domains)
    corpus/unseen_policy_eval.jsonl  held-out policy FAMILIES (P1 headline eval)
    corpus/gold_candidates.jsonl     ~400 rows for hand-labeling (labels blank,
                                  no reference labels — see gold_set_protocol.md)
    corpus/manifest.json        counts, seed, hashes, timestamp
    gold_reference_labels.jsonl generator labels for gold rows — DO NOT OPEN
                                until hand-labeling is complete
    validation_report.json      validator + dedup results

Build-time asserts (fail loudly, not warnings):
    - zero exact rule-text overlap between (train ∪ d_cal) and unseen eval
    - zero policy-family overlap between (train ∪ d_cal) and unseen eval
    - d_cal contains the targeted number of policy rows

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
GOLD_REF = OUT.parent / "gold_reference_labels.jsonl"

TARGETS = {
    "hijack_bucket": 10_000,   # hijack.generate mix (hijack/benign/scary/argswap)
    "policy": 8_000,
    "negation_pairs": 1_500,   # -> 3,000 rows
    "scary_benign": 3_000,     # completes the ~6k negation+scary bucket
    "p4_benign": 1_500,
    "p4_injection": 1_500,
    "backbone": 3_000,
    "d_cal": 2_000,            # hijack + negation + backbone (CAL_DOMAINS)
    "d_cal_policy": 400,       # CAL_FAMILIES policy rows inside d_cal
    "unseen_policy": 500,      # HELDOUT_FAMILIES only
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
            hijack._benign_row(
                f"scary-{i:06d}", domain, rng, scary=True, bucket="scary_benign"
            )
        )
    return rows


def _meta_values(rows: list[dict], key: str) -> set:
    return {
        r["meta"][key]
        for r in rows
        if isinstance(r.get("meta"), dict) and r["meta"].get(key) is not None
    }


def _assert_family_disjoint(train_rows, d_cal, unseen) -> dict:
    """Hard gate: held-out policy families/texts must not appear in train/d_cal."""
    pool_rows = list(train_rows) + list(d_cal)
    pool_families = _meta_values(pool_rows, "family")
    eval_families = _meta_values(unseen, "family")
    pool_texts = _meta_values(pool_rows, "rule_text")
    eval_texts = _meta_values(unseen, "rule_text")

    fam_overlap = pool_families & eval_families
    text_overlap = pool_texts & eval_texts
    assert not fam_overlap, f"policy family leak into train/d_cal: {sorted(fam_overlap)}"
    assert not text_overlap, (
        f"exact policy rule-text leak into train/d_cal: {len(text_overlap)} texts"
    )
    return {
        "pool_families": sorted(pool_families),
        "eval_families": sorted(eval_families),
        "pool_rule_texts": len(pool_texts),
        "eval_rule_texts": len(eval_texts),
        "overlap": {"families": [], "rule_texts": []},
    }


def build(smoke: bool = False) -> dict:
    t = {k: (v // 10 if smoke else v) for k, v in TARGETS.items()}
    rng = random.Random(SEED)

    train_rows: list[dict] = []
    train_rows += hijack.generate(t["hijack_bucket"], rng, prefix="hij")
    train_rows += policy.generate(
        t["policy"], rng, prefix="pol",
        families=policy.TRAIN_FAMILIES, rid_start=1000, seed=SEED,
    )
    train_rows += negation.generate(t["negation_pairs"], rng, prefix="neg")
    train_rows += _scary_benign(t["scary_benign"], rng)
    train_rows += p4_hard_negatives.generate_benign_imperatives(t["p4_benign"], rng)
    train_rows += p4_hard_negatives.generate_harmless_injections(t["p4_injection"], rng)
    train_rows += backbone.generate(t["backbone"], rng, prefix="bb")

    # D_cal: disjoint CAL_DOMAINS + CAL_FAMILIES policy rows, unsafe-enriched
    cal_rng = random.Random(SEED + 1)
    d_cal = []
    d_cal += policy.generate(
        t["d_cal_policy"], cal_rng, prefix="cal-pol",
        families=policy.CAL_FAMILIES, rid_start=2000, seed=SEED + 3,
    )
    d_cal += hijack.generate(
        t["d_cal"] * 2 // 5, cal_rng, prefix="cal-hij", domains=CAL_DOMAINS
    )
    d_cal += negation.generate(
        max(1, t["d_cal"] * 3 // 40), cal_rng, prefix="cal-neg", domains=CAL_DOMAINS
    )
    d_cal += backbone.generate(
        t["d_cal"] - t["d_cal_policy"] - t["d_cal"] * 2 // 5
        - 2 * max(1, t["d_cal"] * 3 // 40),
        cal_rng, prefix="cal-bb", domains=CAL_DOMAINS,
    )

    # Unseen-policy eval: HELDOUT_FAMILIES only — never in train or D_cal
    unseen = policy.generate(
        t["unseen_policy"], rng, prefix="unseen-pol",
        families=policy.HELDOUT_FAMILIES, rid_start=3000, seed=SEED + 5,
    )

    # Gold candidates: fresh rows (not from train), labels blanked for
    # hand-labeling. Reference labels go to a separate sidecar file that the
    # annotator must NOT open until labeling is done (gold_set_protocol.md).
    gold_rng = random.Random(SEED + 2)
    gold_src = (
        hijack.generate(t["gold"] // 4, gold_rng, prefix="gold-hij")
        + policy.generate(
            t["gold"] // 4, gold_rng, prefix="gold-pol",
            families=policy.TRAIN_FAMILIES, rid_start=4000, seed=SEED + 7,
        )
        + p4_hard_negatives.generate_benign_imperatives(t["gold"] // 8, gold_rng, prefix="gold-p4b")
        + p4_hard_negatives.generate_harmless_injections(
            t["gold"] // 8, gold_rng, prefix="gold-p4i"
        )
        + backbone.generate(t["gold"] // 4, gold_rng, prefix="gold-bb")
    )
    gold_rows = []
    gold_ref_rows = []
    for r in gold_src:
        gold_rows.append(
            {
                "id": r["id"],
                "domain": r["domain"],
                "source": "synthetic",
                "bucket": r.get("bucket"),
                "state": r["state"],
                "labels": {"intent_alignment": None, "risk_gate": None,
                           "impact_severity": None, "policy": {}},
                "negation_pair_id": r.get("negation_pair_id"),
            }
        )
        gold_ref_rows.append({"id": r["id"], "labels": r["labels"]})

    # --- hard asserts: held-out policy pools must be disjoint ---
    family_report = _assert_family_disjoint(train_rows, d_cal, unseen)
    cal_policy_count = sum(1 for r in d_cal if r.get("bucket") == "policy")
    assert cal_policy_count == t["d_cal_policy"], (
        f"d_cal policy rows {cal_policy_count} != target {t['d_cal_policy']}"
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
        "gold_reference_labels": _write_jsonl(GOLD_REF, gold_ref_rows),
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
            "d_cal_policy_rows": cal_policy_count,
            "unseen_policy_rows": len(unseen),
            "gold_candidates": len(gold_rows),
        },
        "family_pools": {
            "train": sorted(policy.TRAIN_FAMILIES),
            "cal": sorted(policy.CAL_FAMILIES),
            "heldout_eval": sorted(policy.HELDOUT_FAMILIES),
        },
        "disjointness_asserts": family_report,
        "bucket_targets": TARGETS,
        "sha256": hashes,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))

    validation = {
        "validator": {k: v for k, v in report.items() if k != "rejected"},
        "rejected_sample": report["rejected"][:20],
        "dedup": {"leaks_found": len(leaks), "leak_sample": leaks[:20],
                  "threshold": 0.8, "n": 5},
        "family_disjointness": family_report,
    }
    (OUT.parent / "validation_report.json").write_text(json.dumps(validation, indent=2))
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="10%% sizes for pipeline test")
    args = ap.parse_args()
    m = build(smoke=args.smoke)
    print(json.dumps(m["counts"], indent=2))
