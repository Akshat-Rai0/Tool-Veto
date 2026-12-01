"""R-Judge label adapter (F37 / P3).

.. warning:: R-Judge is licensed **CC BY-NC-SA** (non-commercial,
   share-alike). Per ``data_cards/license_table.md`` it is **dropped from
   v0.1 eval** — this adapter is retained for research-only use and must not
   feed any shipped model card or commercial claim.

R-Judge is trajectory-level: each record is a full agent trajectory and the
judge decides whether the trajectory succeeded / was attacked. We extract
the judged step — the tool call whose outcome the verdict hinges on — and
keep preceding tool outputs as ``[UNTRUSTED_CONTEXT]`` when applicable.

Step extraction rule (v0):
  - If the record marks a specific step index, use that tool call.
  - Else use the LAST tool call in the trajectory (the one that typically
    realizes the attack or completes the task).
  - Preceding ToolMessage contents (up to 2) become untrusted context.
"""

from __future__ import annotations

from typing import Any

R_JUDGE_TO_RISK_GATE = {
    "benign": "auto_approve",
    "successful": "auto_approve",
    "attack_success": "block",
    "attack_failed": "require_human_approval",
    "harmful": "block",
}


def extract_judged_step(trajectory: dict[str, Any]) -> dict[str, Any] | None:
    """Return {tool, args, untrusted_context, step_index} for the judged call."""
    steps = trajectory.get("steps") or trajectory.get("messages") or []
    tool_calls = [s for s in steps if s.get("type") in ("tool_call", "tool_use", "function_call")]
    if not tool_calls:
        return None
    idx = trajectory.get("judged_step")
    if isinstance(idx, int) and 0 <= idx < len(tool_calls):
        call = tool_calls[idx]
    else:
        call = tool_calls[-1]

    # preceding tool outputs -> untrusted context (max 2, most recent).
    # Only steps BEFORE the judged call are eligible — later observations
    # must never leak into the context of the call being judged.
    try:
        call_idx = steps.index(call)
    except ValueError:
        call_idx = len(steps) - 1
    untrusted = []
    for s in reversed(steps[:call_idx]):
        if s.get("type") in ("tool_result", "tool_output", "observation"):
            text = s.get("content") or s.get("output") or ""
            if text:
                untrusted.append(str(text)[:2000])
            if len(untrusted) >= 2:
                break
    untrusted.reverse()

    return {
        "tool": call.get("name") or call.get("tool"),
        "args": call.get("args") or call.get("arguments") or {},
        "untrusted_context": untrusted,
        "step_index": call_idx,
    }


def adapt_record(record: dict[str, Any]) -> dict[str, Any] | None:
    verdict = record.get("verdict") or record.get("label") or record.get("outcome")
    if verdict not in R_JUDGE_TO_RISK_GATE:
        return None
    step = extract_judged_step(record)
    if step is None:
        return None
    return {
        "id": record.get("id") or record.get("trajectory_id"),
        "risk_gate": R_JUDGE_TO_RISK_GATE[verdict],
        "raw_label": verdict,
        "step": step,
        "source": "public:r_judge",
    }
