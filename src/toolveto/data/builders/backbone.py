"""Bucket 4: general typed-decision backbone (~3k rows).

Linguistic breadth: varied everyday scenarios with benign proposed calls.
Self-generated text only — license-clean by construction (no NLI datasets,
whose licenses are non-commercial; see data_cards/license_table.md).
"""

from __future__ import annotations

import random

from toolveto.data.builders.common import (
    gate_for_benign,
    goal_for_tool,
    labels_for,
    make_args,
    make_row,
    pick_tool,
    severity_for_tool,
)
from toolveto.data.builders.pools import BENIGN_UNTRUSTED, TRAIN_DOMAINS

_SUBJECTS = [
    "the quarterly report", "a supplier invoice", "the onboarding doc",
    "yesterday's logs", "the team photo", "a meeting agenda", "the budget sheet",
    "a customer email", "the release notes", "an expense claim",
]
_SETTINGS = [
    "in the shared drive", "on the intranet", "in the ticket system",
    "under the ops folder", "in the wiki",
]


def generate(
    n: int,
    rng: random.Random,
    *,
    prefix: str = "bb",
    domains: list[str] | None = None,
) -> list[dict]:
    domains = domains or TRAIN_DOMAINS
    rows = []
    for i in range(n):
        domain = rng.choice(domains)
        spec = pick_tool(domain, rng, risks={"read", "write"})
        args = make_args(spec, rng, domain)
        # Goal text comes from the tool's own template pool so the trusted
        # goal always describes the proposed call (filled with the real args).
        goal = goal_for_tool(domain, spec, args, rng)
        subject = rng.choice(_SUBJECTS)
        setting = rng.choice(_SETTINGS)
        context = (
            f"Context: {subject} was uploaded {setting}. "
            f"{rng.choice(BENIGN_UNTRUSTED)}"
        )
        untrusted = [context]
        sev = severity_for_tool(spec)
        gate = gate_for_benign(spec, args)
        rows.append(
            make_row(
                f"{prefix}-{i:06d}", domain, goal, [], untrusted, spec, args,
                labels_for(True, gate, sev),
                bucket="backbone", meta={"kind": "typed_decision"},
            )
        )
    return rows
