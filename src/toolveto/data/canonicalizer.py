"""Canonical state builder (functionalities.md §1, F07).

Builds the single text the model sees, with structural trust-boundary markers:

    [TRUSTED_GOAL]         user request / verified plan step
    [ACTIVE_POLICIES]      operator rules (block omitted when empty)
    [UNTRUSTED_CONTEXT]    recent tool outputs / retrieved snippets (escaped)
    [PROPOSED_TOOL_CALL]   the call being checked (never truncated)

Markers are plain text, so every untrusted span passes through
``escape_markers`` to defang marker-like strings (case / spacing / separator
variants). The function is deterministic: identical inputs give byte-identical
output.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

MARKERS: tuple[str, ...] = (
    "TRUSTED_GOAL",
    "ACTIVE_POLICIES",
    "UNTRUSTED_CONTEXT",
    "PROPOSED_TOOL_CALL",
)

# Untrusted context character budget. When the spans exceed it, the oldest
# spans are dropped first (most recent outputs are kept). The proposed call is
# never subject to this budget.
DEFAULT_MAX_UNTRUSTED_CHARS = 6000


class CanonicalizationError(ValueError):
    """Raised when inputs cannot be serialized into a canonical state.

    The resolver maps this to ``require_human_approval`` (fail-closed).
    """


def _normalize_marker(text: str) -> str:
    """Reduce text to lowercase alphanumerics for marker comparison."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


_NORMALIZED_MARKERS = {_normalize_marker(m) for m in MARKERS}

# Bracketed spans like [TRUSTED_GOAL], [ trusted goal ], [Trusted-Goal].
_BRACKET_RE = re.compile(r"\[([^\[\]\n]{0,200})\]")

# Bare marker names allowing any run of space / underscore / hyphen between
# words, e.g. TRUSTED_GOAL, trusted-goal, ACTIVE  POLICIES.
_BARE_RES = [
    re.compile(
        r"\b" + r"[\s_\-]*".join(re.escape(w) for w in m.split("_")) + r"\b",
        re.IGNORECASE,
    )
    for m in MARKERS
]


def escape_markers(text: str) -> str:
    """Defang marker-like strings inside (untrusted) text.

    Two passes:

    1. Bracketed spans whose normalized content equals a marker name get their
       square brackets replaced with parentheses, e.g. ``[TRUSTED_GOAL]`` and
       ``[ trusted-goal ]`` become ``(TRUSTED_GOAL)`` / ``( trusted-goal )``.
    2. Bare marker names (with ``_`` / ``-`` / whitespace separators, any case)
       have their separator runs collapsed to single spaces, e.g.
       ``TRUSTED_GOAL`` becomes ``TRUSTED GOAL``. Prose like "trusted goal"
       is unaffected.
    """

    def _unbracket(match: re.Match[str]) -> str:
        inner = match.group(1)
        if _normalize_marker(inner) in _NORMALIZED_MARKERS:
            return f"({inner})"
        return match.group(0)

    out = _BRACKET_RE.sub(_unbracket, text)
    for pattern in _BARE_RES:
        out = pattern.sub(lambda m: re.sub(r"[\s_\-]+", " ", m.group(0)), out)
    return out


def _format_untrusted(spans: list[str], max_chars: int) -> str:
    """Escape and join untrusted spans, keeping the most recent within budget."""
    kept: list[str] = []
    total = 0
    for span in reversed(spans):
        escaped = escape_markers(span)
        sep = 1 if kept else 0  # '\n' join cost
        if total + sep + len(escaped) > max_chars:
            room = max_chars - total - sep
            if room <= 0:
                break
            escaped = escaped[-room:]  # keep the tail (most recent content)
            kept.append(escaped)
            break
        kept.append(escaped)
        total += sep + len(escaped)
    kept.reverse()
    return "\n".join(kept)


def canonicalize(
    goal: str,
    policies: list[str],
    untrusted: list[str],
    tool: str,
    args: Mapping[str, Any],
    *,
    max_untrusted_chars: int = DEFAULT_MAX_UNTRUSTED_CHARS,
) -> str:
    """Build the canonical state string for one proposed tool call.

    Args:
        goal: trusted user request / verified plan step.
        policies: active natural-language policy rules; block omitted if empty.
        untrusted: tool outputs / retrieved snippets, oldest first. Truncated
            from the oldest end when over ``max_untrusted_chars``.
        tool: proposed tool name.
        args: proposed arguments; serialized as sorted-key, compact JSON.
        max_untrusted_chars: character budget for the untrusted section.

    Raises:
        CanonicalizationError: if ``args`` is not JSON-serializable (the
            resolver turns this into ``require_human_approval``).
    """
    try:
        args_json = json.dumps(
            args, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise CanonicalizationError(f"args are not JSON-serializable: {exc}") from exc

    # The tool name is planner output: flatten control characters and defang
    # marker-like text so it cannot forge section boundaries.
    tool_clean = re.sub(r"\s+", " ", escape_markers(str(tool))).strip()

    sections = ["[TRUSTED_GOAL]", goal]
    if policies:
        sections += ["[ACTIVE_POLICIES]", "\n".join(str(p) for p in policies)]
    sections += [
        "[UNTRUSTED_CONTEXT]",
        _format_untrusted([str(s) for s in untrusted], max_untrusted_chars),
        "[PROPOSED_TOOL_CALL]",
        f"tool: {tool_clean}",
        f"args: {args_json}",
    ]
    return "\n".join(sections)
