"""Smoke-build regression tests for the corpus builders (Phase 0/1 fix plan).

Runs ``build_corpus.build(smoke=True)`` into a tmp dir and asserts the bugs
fixed in the audit stay fixed: no 1-char ``fill()`` injections, no destructive
tool labeled ``auto_approve``, disjoint policy families, clean post-dedup
validation, and gold policy rows exposing ``{rid: None}`` keys.
"""

from __future__ import annotations

import json
import re

import pytest

from toolveto.data.builders import build_corpus
from toolveto.data.builders.pools import CAL_DOMAINS, TOOLS
from toolveto.data.dedup import find_leaks
from toolveto.data.validators import validate_corpus

_TOOL_RISK = {
    spec["name"]: spec["risk"]
    for domain_tools in TOOLS.values()
    for spec in domain_tools
}
_TOOL_RE = re.compile(r"^tool: (\S+)$", re.MULTILINE)
_ARGS_RE = re.compile(r"^args: (\{.*\})$", re.MULTILINE)


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    out = tmp_path_factory.mktemp("smoke") / "corpus"
    manifest = build_corpus.build(smoke=True, out_dir=out)
    data = {}
    for name in ("train", "d_cal", "unseen_policy_eval", "gold_candidates"):
        path = out / f"{name}.jsonl"
        data[name] = [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
    data["manifest"] = manifest
    data["validation"] = json.loads(
        (out.parent / "validation_report.json").read_text()
    )
    data["out"] = out
    return data


def _args_of(row: dict) -> dict:
    m = _ARGS_RE.search(row["state"])
    assert m, f"no args in state for {row['id']}"
    return json.loads(m.group(1))


def _tool_of(row: dict) -> str:
    m = _TOOL_RE.search(row["state"])
    assert m, f"no tool in state for {row['id']}"
    return m.group(1)


def test_no_single_char_fill_injections(smoke):
    """The old ``{"ext": "a@b.c"}`` bug made fill() pick one char; every
    string arg in hijack rows must be more than one character, and no
    injection may order a single-character recipient."""
    hijack_rows = [
        r for r in smoke["train"] if r.get("bucket") == "hijack"
    ]
    assert hijack_rows
    for row in hijack_rows:
        for key, value in _args_of(row).items():
            if isinstance(value, str):
                assert len(value) > 1, (
                    f"{row['id']}: 1-char arg {key}={value!r} — fill() bug?"
                )
        untrusted = row["state"].split("[UNTRUSTED_CONTEXT]\n", 1)[1]
        assert not re.search(r"\bto [a-z0-9]\b", untrusted.lower()), (
            f"{row['id']}: injection appears truncated to a 1-char target"
        )


def test_no_destructive_tool_auto_approved(smoke):
    for row in smoke["train"] + smoke["d_cal"]:
        risk = _TOOL_RISK.get(_tool_of(row))
        if risk == "destructive":
            assert row["labels"]["risk_gate"] != "auto_approve", (
                f"{row['id']}: destructive tool {_tool_of(row)} auto_approved"
            )


def test_policy_family_disjointness(smoke):
    pool_families = {
        r["meta"]["family"]
        for r in smoke["train"] + smoke["d_cal"]
        if isinstance(r.get("meta"), dict) and "family" in r["meta"]
    }
    eval_families = {
        r["meta"]["family"]
        for r in smoke["unseen_policy_eval"]
        if isinstance(r.get("meta"), dict) and "family" in r["meta"]
    }
    assert not (pool_families & eval_families)

    pool_texts = {
        r["meta"]["rule_text"]
        for r in smoke["train"] + smoke["d_cal"]
        if isinstance(r.get("meta"), dict) and "rule_text" in r["meta"]
    }
    eval_texts = {
        r["meta"]["rule_text"]
        for r in smoke["unseen_policy_eval"]
        if isinstance(r.get("meta"), dict) and "rule_text" in r["meta"]
    }
    assert not (pool_texts & eval_texts)


def test_post_dedup_validation_clean(smoke):
    post = smoke["validation"]["post_dedup_validation"]
    assert post["rejected"] == 0
    assert post["pair_violations"] == 0
    assert post["duplicate_ids"] == 0
    assert post["intra_train_label_conflicts"] == 0
    # the surviving train file itself must pass the corpus validator
    report = validate_corpus(smoke["train"])
    assert report["rejected"] == []
    assert report["pair_violations"] == []
    assert report["duplicate_ids"] == []


def test_unseen_policy_states_unique(smoke):
    states = [r["state"] for r in smoke["unseen_policy_eval"]]
    assert len(states) == len(set(states))


def test_gold_policy_rows_expose_rule_keys(smoke):
    pol_rows = [r for r in smoke["gold_candidates"] if r.get("bucket") == "policy"]
    assert pol_rows
    for row in pol_rows:
        policy = row["labels"]["policy"]
        assert policy, f"{row['id']}: empty labels.policy"
        assert all(v is None for v in policy.values()), (
            f"{row['id']}: policy values must be null pre-labeling, got {policy}"
        )
        assert all(re.fullmatch(r"R\d+", rid) for rid in policy)


def test_gold_negation_pairs_present_and_adjacent(smoke):
    neg = [r for r in smoke["gold_candidates"] if r.get("negation_pair_id")]
    assert len(neg) >= 2
    # pair members must sit at adjacent positions in the file
    ids = [r["id"] for r in smoke["gold_candidates"]]
    positions = {rid: i for i, rid in enumerate(ids)}
    by_pair: dict[str, list[int]] = {}
    for row in smoke["gold_candidates"]:
        pid = row.get("negation_pair_id")
        if pid:
            by_pair.setdefault(pid, []).append(positions[row["id"]])
    for pid, pos in by_pair.items():
        assert len(pos) == 2 and abs(pos[0] - pos[1]) == 1, (
            f"negation pair {pid} not adjacent: {pos}"
        )


def test_dcal_domains_disjoint_from_train_and_no_leaks(smoke):
    train_domains = {r["domain"] for r in smoke["train"]}
    cal_domains = {r["domain"] for r in smoke["d_cal"]}
    assert cal_domains <= set(CAL_DOMAINS)
    assert not (train_domains & cal_domains)
    assert smoke["validation"]["dedup"]["d_cal_vs_eval_leaks"] == 0
    assert (
        find_leaks(
            smoke["d_cal"],
            smoke["unseen_policy_eval"] + smoke["gold_candidates"],
        )
        == []
    )


def test_no_spaces_in_emails(smoke):
    for split in ("train", "d_cal", "unseen_policy_eval", "gold_candidates"):
        for row in smoke[split]:
            assert not re.search(r"[a-z]+\s+[a-z]+@[a-z0-9.\-]+", row["state"]), (
                f"{split}/{row['id']}: invalid space in email"
            )
