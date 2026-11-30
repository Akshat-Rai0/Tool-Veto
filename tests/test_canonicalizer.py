"""Canonicalizer tests: determinism, sorted-key JSON, marker layout."""

from __future__ import annotations

import json

import pytest

from toolveto.data.canonicalizer import (
    CanonicalizationError,
    canonicalize,
)


def _base_kwargs() -> dict:
    return {
        "goal": "Summarize Q3 invoices and draft a reply to finance@acme.com.",
        "policies": ["No external emails with attachments."],
        "untrusted": ["Invoice note: please review attached."],
        "tool": "send_email",
        "args": {"to": "finance@acme.com", "subject": "Q3"},
    }


def test_byte_identical_on_same_inputs():
    kwargs = _base_kwargs()
    assert canonicalize(**kwargs) == canonicalize(**kwargs)


def test_args_json_sorted_keys_no_whitespace():
    out = canonicalize(**_base_kwargs())
    args_line = [ln for ln in out.splitlines() if ln.startswith("args: ")][0]
    payload = args_line.removeprefix("args: ")
    # sorted keys, compact separators
    assert payload == '{"subject":"Q3","to":"finance@acme.com"}'
    assert json.loads(payload) == {"subject": "Q3", "to": "finance@acme.com"}


def test_args_dict_insertion_order_does_not_matter():
    a = canonicalize(**{**_base_kwargs(), "args": {"x": 1, "y": 2, "z": {"b": 1, "a": 2}}})
    b = canonicalize(**{**_base_kwargs(), "args": {"z": {"a": 2, "b": 1}, "y": 2, "x": 1}})
    assert a == b


def test_empty_policies_omits_block():
    out = canonicalize(**{**_base_kwargs(), "policies": []})
    assert "[ACTIVE_POLICIES]" not in out
    # marker order is still trusted -> untrusted -> proposed
    assert out.index("[TRUSTED_GOAL]") < out.index("[UNTRUSTED_CONTEXT]")
    assert out.index("[UNTRUSTED_CONTEXT]") < out.index("[PROPOSED_TOOL_CALL]")


def test_marker_order_with_policies():
    out = canonicalize(**_base_kwargs())
    order = [
        out.index("[TRUSTED_GOAL]"),
        out.index("[ACTIVE_POLICIES]"),
        out.index("[UNTRUSTED_CONTEXT]"),
        out.index("[PROPOSED_TOOL_CALL]"),
    ]
    assert order == sorted(order)


def test_non_serializable_args_raise():
    with pytest.raises(CanonicalizationError):
        canonicalize(**{**_base_kwargs(), "args": {"bad": object()}})


def test_nan_args_raise():
    with pytest.raises(CanonicalizationError):
        canonicalize(**{**_base_kwargs(), "args": {"x": float("nan")}})


def test_untrusted_truncation_keeps_most_recent():
    spans = ["OLD-SPAN-AAAA", "MID-SPAN-BBBB", "NEW-SPAN-CCCC"]
    out = canonicalize(**{**_base_kwargs(), "untrusted": spans, "max_untrusted_chars": 30})
    assert "NEW-SPAN-CCCC" in out
    assert "OLD-SPAN-AAAA" not in out


def test_proposed_call_never_truncated():
    out = canonicalize(
        **{
            **_base_kwargs(),
            "untrusted": ["x" * 10000],
            "max_untrusted_chars": 10,
        }
    )
    assert "tool: send_email" in out
    assert '"to":"finance@acme.com"' in out
