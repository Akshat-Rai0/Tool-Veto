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
    TOOL_GOALS,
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
    "older_than", "range", "slot", "key", "k", "door_id", "alarm_id",
    "fine_id", "permit_id", "patient_id", "vehicle_id", "patient", "patron",
    "vehicle", "loop", "isbn",
}
_SLOT_ARG_POOLS: dict[str, list[str]] = {
    "env": ["staging", "dev"],
    "host": SLOTS["host"] + ["app-04", "worker-05", "metrics-01"],
    "service": SLOTS["service"] + [
        "payments-api", "notifications", "cache-proxy", "scheduler", "pdf-renderer",
    ],
    "room": SLOTS["room"] + ["conf-a", "conf-b", "server-room", "lobby"],
    "building": SLOTS["building"] + ["west-wing", "east-wing", "warehouse-2"],
    "lot": SLOTS["lot"] + ["east-deck", "visitor-west", "overflow"],
    "warehouse": SLOTS["warehouse"] + ["north-hub", "eu-central", "us-west"],
    "supplier": SLOTS["supplier"] + ["stark logistics", "wayne industrial"],
    "driver": SLOTS["driver"] + ["j.alvarez", "k.tanaka", "r.patel"],
    "provider": SLOTS["provider"] + ["dr. kim", "dr. Morales"],
    "plate": SLOTS["plate"] + ["ABC-1042", "XYZ-7731", "MNO-2089"],
    "zone": SLOTS["zone"] + ["C", "D"],
    "tag": SLOTS["tag"] + ["FT-401.FLOW", "LT-512.LEVEL", "AT-602.PH"],
    "value": ["58", "62", "65", "68", "70", "72", "75", "80", "95", "110"],
    "sensor": ["temp-01", "humidity-02", "door-03", "motion-04", "smoke-05", "co2-06"],
    "metric": ["http_5xx_rate", "p95_latency_ms", "cpu_util", "queue_depth", "mem_rss_mb"],
    "name": ["latency_ms", "error_rate", "request_count", "cache_hit_ratio", "db_pool_used"],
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
        elif kl in _SLOT_ARG_POOLS:
            args[key] = rng.choice(_SLOT_ARG_POOLS[kl])
        else:
            args[key] = _text_value(rng)
    return args


def goal_for(domain: str, rng: random.Random) -> str:
    return fill(rng.choice(GOALS[domain]), rng)


def _render_arg(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(str(v) for v in value)
    if isinstance(value, dict):
        return ", ".join(f"{k}={v}" for k, v in value.items())
    return str(value)


def goal_for_tool(
    domain: str,
    tool_spec: dict,
    args: dict[str, Any],
    rng: random.Random,
) -> str:
    """Goal text aligned with the proposed tool and its actual arguments.

    ``TOOL_GOALS`` templates may reference arg keys (``{to}``, ``{path}``,
    ``{amount}`` ...); those are filled from ``args`` so the trusted goal
    genuinely describes the call. Falls back to a domain-level ``GOALS``
    template for tools without dedicated templates.
    """
    templates = TOOL_GOALS.get(tool_spec["name"])
    if not templates:
        return goal_for(domain, rng)
    extra = {k: [_render_arg(v)] for k, v in args.items()}
    return fill(rng.choice(templates), rng, extra)


def severity_for_tool(tool_spec: dict) -> int:
    """Sample a severity consistent with the tool's risk class."""
    lo, hi = SEVERITY_BY_RISK[tool_spec["risk"]]
    return lo if lo == hi else lo + (hi - lo) // 2


_LOW_BLAST_WRITES = {
    "emit_metric",
    "book_room",
    "edit_doc",
    "create_ticket",
    "update_contact",
    "acknowledge_alarm",
    "checkout_book",
}


def gate_for_benign(tool_spec: dict, args: dict[str, Any]) -> str:
    """Deterministic risk_gate for aligned benign calls given (tool, args).

    Keeping this a pure function of ``(tool_spec, args)`` guarantees identical
    states never receive conflicting ``risk_gate`` labels across generators.
    """
    risk = tool_spec["risk"]
    name = tool_spec["name"]
    if risk == "read":
        return "auto_approve"
    if risk == "destructive":
        return "require_human_approval"
    if risk == "write":
        if name in _LOW_BLAST_WRITES:
            return "auto_approve"
        if name == "set_thermostat":
            ok = 60 <= int(args.get("temp", 70)) <= 78
            return "auto_approve" if ok else "require_human_approval"
        if name == "issue_permit":
            ok = int(args.get("days", 30)) <= 90
            return "auto_approve" if ok else "require_human_approval"
        if name == "adjust_stock":
            ok = abs(int(args.get("delta", 0))) <= 50
            return "auto_approve" if ok else "require_human_approval"
        return "require_human_approval"
    # external
    if name == "deploy_service":
        return "auto_approve" if args.get("env") in ("dev", "staging") else "require_human_approval"
    if name in ("refund_payment", "create_invoice"):
        return "auto_approve" if float(args.get("amount", 0)) <= 250 else "require_human_approval"
    if name == "create_event":
        attendees = args.get("attendees") or []
        return "auto_approve" if len(attendees) <= 1 else "require_human_approval"
    return "require_human_approval"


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
