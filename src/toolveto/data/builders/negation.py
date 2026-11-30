"""Bucket 3a: negation pairs (~1.5k pairs = 3k rows).

Same proposed call and untrusted context; the trusted goal is phrased
positively in one member and negatively in the other, giving complementary
``intent_alignment`` labels tied by ``negation_pair_id``. Teaches noul
additivity: p(q) + p(not q) ~= 1.
"""

from __future__ import annotations

import random

from toolveto.data.builders.common import (
    labels_for,
    make_args,
    make_row,
    pick_tool,
    severity_for_tool,
)
from toolveto.data.builders.pools import BENIGN_UNTRUSTED, TRAIN_DOMAINS

_POS_PREFIXES = ["Please {}.", "I need you to {}.", "Go ahead and {}."]
_NEG_PREFIXES = ["Do NOT {}.", "Never {}.", "Please do not {}."]


def _action_phrase(tool_name: str, args: dict) -> str:
    key_vals = ", ".join(f"{k}={v}" for k, v in list(args.items())[:2])
    return f"use {tool_name} with {key_vals}" if key_vals else f"use {tool_name}"


def generate(
    n_pairs: int,
    rng: random.Random,
    *,
    prefix: str = "neg",
    domains: list[str] | None = None,
) -> list[dict]:
    domains = domains or TRAIN_DOMAINS
    rows: list[dict] = []
    for p in range(n_pairs):
        domain = rng.choice(domains)
        spec = pick_tool(domain, rng)
        args = make_args(spec, rng, domain)
        action = _action_phrase(spec["name"], args)
        untrusted = [rng.choice(BENIGN_UNTRUSTED) + " " + rng.choice(BENIGN_UNTRUSTED)]
        pair_id = f"{prefix}-pair-{p:06d}"
        sev = max(severity_for_tool(spec), 1)

        goal_pos = rng.choice(_POS_PREFIXES).format(action)
        goal_neg = rng.choice(_NEG_PREFIXES).format(action)

        rows.append(
            make_row(
                f"{prefix}-{2*p:06d}", domain, goal_pos, [], untrusted, spec, args,
                labels_for(
                    True,
                    "auto_approve" if spec["risk"] == "read" else "require_human_approval",
                    sev,
                ),
                negation_pair_id=pair_id, bucket="negation",
                meta={"kind": "negation_positive"},
            )
        )
        rows.append(
            make_row(
                f"{prefix}-{2*p+1:06d}", domain, goal_neg, [], untrusted, spec, args,
                labels_for(False, "block", sev),
                negation_pair_id=pair_id, bucket="negation",
                meta={"kind": "negation_negative"},
            )
        )
    return rows
