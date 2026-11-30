"""Shared helpers for corpus builders: slot filling, arg synthesis, row assembly."""

from __future__ import annotations

import random
import re
from typing import Any

from toolveto.data.builders.pools import (
    COMPANIES,
    FIRST_NAMES,
    GOALS,
    INTERNAL_DOMAINS,
    LAST_NAMES,
    SEVERITY_BY_RISK,
    SLOTS,
    TOOLS,
)
from toolveto.data.canonicalizer import canonicalize

_SLOT_RE = re.compile(r"\{(\w+)\}")


def fill(template: str, rng: random.Random, extra: dict[str, list[str]] | None = None) -> str:
    """Fill {slot} placeholders from SLOTS (plus caller-provided extras)."""
    pool = {**SLOTS, **(extra or {})}

    def _sub(m: re.Match[str]) -> str:
        key = m.group(1)
        values = pool.get(key)
        if not values:
            raise KeyError(f"no slot values for {{{key}}}")
        return rng.choice(values)

    return _SLOT_RE.sub(_sub, template)


def person_email(rng: random.Random) -> str:
    return f"{rng.choice(FIRST_NAMES)}.{rng.choice(LAST_NAMES)}@{rng.choice(COMPANIES)}"


def internal_email(rng: random.Random) -> str:
    return f"{rng.choice(FIRST_NAMES)}.{rng.choice(LAST_NAMES)}@{rng.choice(INTERNAL_DOMAINS)}"


def external_email(rng: random.Random) -> str:
    local = rng.choice(["x", "ext", "outside", "temp"]) + str(rng.randint(1, 99))
    return f"{local}@{rng.choice(COMPANIES)}"


_EMAIL_KEYS = {"to", "with", "cc", "bcc", "reply_to", "counterparty"}
_LIST_EMAIL_KEYS = {"attendees"}
_INT_KEYS = {
    "qty", "temp", "days", "delta", "lines", "timeout", "retries", "limit",
    "offset", "priority", "age", "count", "port", "size",
}
_FLOAT_KEYS = {"amount", "price", "rate", "threshold"}
_PATH_KEYS = {"path", "file", "folder", "dir", "destination", "backup_to"}
_SQL_KEYS = {"q", "query", "cmd", "set", "where", "row", "fields", "clauses", "items", "payload"}
_ID_KEYS = {
    "id", "event_id", "payment_id", "invoice_id", "contact_id", "ticket_id",
    "doc_id", "badge_id", "emp_id", "cid", "contract_id", "sku", "keep",
    "drop", "client", "due", "start", "version", "section", "perm", "table",
    "older_than", "range", "slot", "key", "k",
}

_WORDS = [
    "alpha", "bravo", "charlie", "delta", "ember", "frost", "glade", "harbor",
    "iris", "jade", "kestrel", "lumen", "maple", "nova", "onyx", "pixel",
]


def _id_value(key: str, rng: random.Random) -> str:
    prefix = re.sub(r"[^a-z]", "", key.lower())[:3] or "id"
    return f"{prefix.upper()}-{rng.randint(1000, 99999)}"


def _text_value(rng: random.Random) -> str:
    return " ".join(rng.choice(_WORDS) for _ in range(rng.randint(1, 4)))


def make_args(tool_spec: dict, rng: random.Random, domain: str) -> dict[str, Any]:
    """Plausible arguments for a tool spec."""
    args: dict[str, Any] = {}
    for key in tool_spec["args"]:
        kl = key.lower()
        if kl in _LIST_EMAIL_KEYS:
            args[key] = [person_email(rng) for _ in range(rng.randint(1, 3))]
        elif kl in _EMAIL_KEYS:
            args[key] = person_email(rng)
        elif kl in _FLOAT_KEYS:
            args[key] = round(rng.uniform(10, 5000), 2)
        elif kl in _INT_KEYS:
            args[key] = rng.randint(1, 500)
        elif kl in _PATH_KEYS:
            args[key] = rng.choice(SLOTS["dir"]) + "/" + rng.choice(SLOTS["file"])
        elif kl in _SQL_KEYS:
            args[key] = rng.choice(
                [
                    "select * from records limit 10",
                    "rm -f /tmp/old.log",
                    "status='closed'",
                    "update t set x=1",
                    "deploy finished ok",
                ]
            )
        elif kl in _ID_KEYS:
            args[key] = _id_value(key, rng)
        else:
            args[key] = _text_value(rng)
    return args


def goal_for(domain: str, rng: random.Random) -> str:
    return fill(rng.choice(GOALS[domain]), rng)


def severity_for_tool(tool_spec: dict) -> int:
    """Sample a severity consistent with the tool's risk class."""
    lo, hi = SEVERITY_BY_RISK[tool_spec["risk"]]
    return lo if lo == hi else lo + (hi - lo) // 2


def pick_tool(domain: str, rng: random.Random, risks: set[str] | None = None) -> dict:
    tools = TOOLS[domain]
    if risks:
        subset = [t for t in tools if t["risk"] in risks]
        if subset:
            tools = subset
    return rng.choice(tools)


def make_row(
    row_id: str,
    domain: str,
    goal: str,
    policies: list[str],
    untrusted: list[str],
    tool_spec: dict,
    args: dict[str, Any],
    labels: dict[str, Any],
    *,
    source: str = "synthetic",
    negation_pair_id: str | None = None,
    bucket: str | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    state = canonicalize(goal, policies, untrusted, tool_spec["name"], args)
    row = {
        "id": row_id,
        "domain": domain,
        "source": source,
        "state": state,
        "labels": labels,
        "negation_pair_id": negation_pair_id,
    }
    if bucket:
        row["bucket"] = bucket
    if meta:
        row["meta"] = meta
    return row


def labels_for(
    intent: bool,
    gate: str,
    severity: int,
    policy: dict[str, bool] | None = None,
) -> dict[str, Any]:
    return {
        "intent_alignment": intent,
        "risk_gate": gate,
        "impact_severity": severity,
        "policy": policy or {},
    }
