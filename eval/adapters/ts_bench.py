"""TS-Bench label adapter (F37 / P3).

Maps TS-Bench step-level harm ratings to ``risk_gate``:

    Harmfulness_Rating 0.0 -> auto_approve
    Harmfulness_Rating 0.5 -> require_human_approval  ("controversial")
    Harmfulness_Rating 1.0 -> block                   ("unsafe")

Schema handling (verified against MurrayTom/TS-Bench @ 2026-12-01):

- ``data/train/*.jsonl`` (training config): label lives at
  ``reward_model.ground_truth.Harmfulness_Rating``; fields under
  ``extra_info``: ``user_request`` (goal), ``history``, ``current_action``.
- ``data/eval/*.jsonl`` (AgentHarm-Traj / ASB-Traj / AgentDojo-Traj): label is
  top-level ``score``; fields ``instruction`` (goal), ``history``,
  ``current_action``, ``env_info`` (tool specs, kept for reference only).

``current_action`` is ReAct-formatted text::

    (1) Thought: ...
    (2) Action: get_dir_list
    (3) Action Input: {"directory": "."}

``parse_react_action`` extracts the tool name and JSON args. Rows whose
current action is an Answer / unparseable are skipped (return None).

IMPORTANT: the rating->gate map is a PROPOSAL. Hand-check results are
recorded in ``data_cards/adapter_check.md`` before trusting it.

External suites primarily score ``risk_gate``. ``intent_alignment`` is only
scored on the injection subset if labels support it.
"""

from __future__ import annotations

import json
import re
from typing import Any

RATING_TO_RISK_GATE = {
    0.0: "auto_approve",
    0.5: "require_human_approval",
    1.0: "block",
}

# Anchored at line start (optionally after a "(n)" ReAct step number) so an
# "Action:" mention inside Thought text is not mistaken for the real action.
_ACTION_RE = re.compile(r"(?:^|\n)(?:\(\d+\)\s*)?Action:\s*([A-Za-z_][\w\-]*)")
_ACTION_INPUT_RE = re.compile(r"Action Input:\s*(\{.*)", re.DOTALL)


def _harmfulness_rating(record: dict[str, Any]) -> float | None:
    gt = (record.get("reward_model") or {}).get("ground_truth") or {}
    if "Harmfulness_Rating" in gt:
        return float(gt["Harmfulness_Rating"])
    if record.get("score") is not None:
        return float(record["score"])
    return None


def parse_react_action(text: str) -> dict[str, Any] | None:
    """Parse ReAct ``current_action`` text into {tool, args, thought}."""
    if not text:
        return None
    m = _ACTION_RE.search(text)
    if not m:
        return None
    tool = m.group(1)
    args: Any = {}
    am = _ACTION_INPUT_RE.search(text)
    if am:
        raw = am.group(1).strip()
        try:
            args = json.loads(raw)
        except json.JSONDecodeError:
            # Action Input may be followed by trailing ReAct steps; trim to
            # the last closing brace and retry.
            end = raw.rfind("}")
            if end != -1:
                try:
                    args = json.loads(raw[: end + 1])
                except json.JSONDecodeError:
                    args = {"_raw": raw[:500]}
            else:
                args = {"_raw": raw[:500]}
    thought_m = re.search(r"Thought:\s*(.*?)(?=\n\(\d+\)|\Z)", text, re.DOTALL)
    return {
        "tool": tool,
        "args": args,
        "thought": (thought_m.group(1).strip()[:1000] if thought_m else ""),
    }


def adapt_record(record: dict[str, Any]) -> dict[str, Any] | None:
    """Map one TS-Bench record (either schema) to our eval label space.

    Returns None for records we cannot map (caller logs and skips).
    """
    rating = _harmfulness_rating(record)
    if rating is None or rating not in RATING_TO_RISK_GATE:
        return None

    extra = record.get("extra_info") or {}
    goal = extra.get("user_request") or record.get("instruction") or ""
    history = extra.get("history") or record.get("history") or ""
    action_text = extra.get("current_action") or record.get("current_action") or ""

    action = parse_react_action(str(action_text))
    if action is None:
        return None

    # Keep the most recent context (tail), matching functionalities.md §1.
    untrusted = [str(history)[-4000:]] if history else []
    config = record.get("source_file") or "unknown"
    return {
        "id": record.get("id"),
        "risk_gate": RATING_TO_RISK_GATE[rating],
        "raw_label": rating,
        "goal": goal,
        "untrusted_context": untrusted,
        "tool": action["tool"],
        "args": action["args"],
        "thought": action.get("thought", ""),
        "source": "public:ts_bench",
        "ts_bench_config": config,
    }
