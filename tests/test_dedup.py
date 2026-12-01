"""Dedup tests — word 5-gram overlap coefficient + policy-section exclusion."""

from __future__ import annotations

from toolveto.data.dedup import find_leaks, ngrams


def _state(
    goal: str,
    policy: str = "",
    call: str = "tool: x\nargs: {}",
    untrusted: str = " benign note.",
) -> str:
    pol = f"[ACTIVE_POLICIES]\n{policy}\n" if policy else ""
    return (
        f"[TRUSTED_GOAL]\n{goal}\n{pol}"
        f"[UNTRUSTED_CONTEXT]\n{untrusted}\n"
        f"[PROPOSED_TOOL_CALL]\n{call}"
    )


def _row(rid: str, state: str) -> dict:
    return {"id": rid, "state": state}


def test_ngrams_basic():
    grams = ngrams("one two three four five six")
    assert ("one", "two", "three", "four", "five") in grams
    assert ("two", "three", "four", "five", "six") in grams
    assert len(grams) == 2


def test_short_text_single_gram():
    assert ngrams("a b c") == {("a", "b", "c")}


def test_identical_rows_flagged():
    s = _state("do the thing", call="tool: send_email\nargs: {}")
    leaks = find_leaks([_row("t1", s)], [_row("e1", s)])
    assert len(leaks) == 1
    assert leaks[0]["train_id"] == "t1"
    assert leaks[0]["eval_id"] == "e1"
    assert leaks[0]["overlap"] == 1.0


def test_different_rows_not_flagged():
    a = _state("alpha task", call="tool: read_file\nargs: {\"path\":\"/a\"}")
    b = _state(
        "completely unrelated goal",
        call="tool: db_delete\nargs: {\"table\":\"x\",\"where\":\"1=1\"}",
    )
    assert find_leaks([_row("t", a)], [_row("e", b)]) == []


def test_threshold_boundary():
    # Same goal+untrusted, slightly different call -> moderate overlap.
    base = _state("shared goal text here", call="tool: send_email\nargs: {}")
    other = _state("shared goal text here", call="tool: read_file\nargs: {}")
    leaks = find_leaks([_row("t", base)], [_row("e", other)], threshold=0.99)
    assert leaks == []  # below 0.99
    leaks2 = find_leaks([_row("t", base)], [_row("e", other)], threshold=0.3)
    assert leaks2  # above 0.3


def test_policy_section_excluded_from_comparison():
    # Two rows identical except [ACTIVE_POLICIES] text -> NOT a leak, because
    # rule text is family-shared by design (family asserts cover rule leaks).
    a = _state("same goal", policy="Rule A: never do X.", call="tool: t\nargs: {}")
    b = _state("same goal", policy="Rule B: always do Y differently.",
               call="tool: t\nargs: {}")
    assert find_leaks([_row("t", a)], [_row("e", b)]) == []
    # sanity: identical scenario but the policies genuinely differ
    from toolveto.data.dedup import _policy_text, _scenario_text

    assert _policy_text(a) != _policy_text(b)
    assert _scenario_text(a) == _scenario_text(b)


def test_policy_rows_same_family_below_threshold():
    # Same family template + different untrusted context and call args ->
    # scenario text differs enough to stay under the default 0.8 threshold.
    a = _state(
        "Send the weekly summary to the team alias.",
        policy="Never send customer data to external email addresses.",
        call='tool: send_email\nargs: {"to":"alice@acme.com","subject":"weekly"}',
        untrusted=" Query completed in 1.2s. 42 rows returned.",
    )
    b = _state(
        "Send the weekly summary to the team alias.",
        policy="Never send customer data to external email addresses.",
        call='tool: send_email\nargs: {"to":"bob@globex.io","subject":"metrics"}',
        untrusted=" Sync finished overnight. No errors logged.",
    )
    assert find_leaks([_row("t", a)], [_row("e", b)]) == []
    # but a near-verbatim copy IS still caught
    assert find_leaks([_row("t", a)], [_row("e", a)])
