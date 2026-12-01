"""Dedup (F10): near-duplicate + n-gram overlap between train and eval rows.

A "leak" is a train row whose word 5-gram overlap coefficient against any
eval row >= threshold on **both** compared sections:

- scenario text: canonical state with ``[ACTIVE_POLICIES]`` removed
  (goal + untrusted context + proposed call)
- policy text: the ``[ACTIVE_POLICIES]`` body alone (empty for non-policy rows)

Overlap coefficient = |A ∩ B| / min(|A|, |B|), which catches near-copies and
substring containment better than Jaccard.

Why two sections: rows that share a scenario but state *different* rules are
not label leaks — the policy verdict depends on the rule text, so keeping
the train row is safe (and useful: same scenario, different rule is exactly
the zero-shot-policy signal). Rows with no policy section on either side are
judged on scenario text alone. Rule-level leakage across *families* is
moreover enforced by the disjointness asserts in ``build_corpus``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

NGRAM_N = 5
DEFAULT_THRESHOLD = 0.8

_WORD_RE = re.compile(r"[a-z0-9]+")
_POLICY_BLOCK_RE = re.compile(r"\[ACTIVE_POLICIES\]\n(.*?)(?=\n\[|\Z)", re.DOTALL)
_POLICY_SECTION_RE = re.compile(r"\[ACTIVE_POLICIES\]\n.*?(?=\n\[|\Z)", re.DOTALL)


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def ngrams(text: str, n: int = NGRAM_N) -> set[tuple[str, ...]]:
    w = _words(text)
    if len(w) < n:
        return {tuple(w)} if w else set()
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def _scenario_text(state: str) -> str:
    return _POLICY_SECTION_RE.sub("", state)


def _policy_text(state: str) -> str:
    m = _POLICY_BLOCK_RE.search(state)
    return m.group(1) if m else ""


def _overlap(a: set, b: set) -> float:
    denom = min(len(a), len(b))
    return len(a & b) / denom if denom else 0.0


def build_eval_index(eval_rows: Sequence[dict[str, Any]]) -> dict[tuple[str, ...], list[int]]:
    """Inverted index: scenario ngram -> eval row positions."""
    index: dict[tuple[str, ...], list[int]] = {}
    for i, row in enumerate(eval_rows):
        for g in ngrams(_scenario_text(str(row.get("state", "")))):
            index.setdefault(g, []).append(i)
    return index


def find_leaks(
    train_rows: Iterable[dict[str, Any]],
    eval_rows: Sequence[dict[str, Any]],
    *,
    threshold: float = DEFAULT_THRESHOLD,
) -> list[dict[str, Any]]:
    """Return train rows that overlap any eval row at/above threshold.

    Each leak record: {"train_id", "eval_id", "overlap", "eval_position"}.
    ``overlap`` reports the scenario-section coefficient (the binding one
    for non-policy rows); policy-section similarity is required as well
    when both rows state rules.
    """
    eval_rows = list(eval_rows)
    eval_scenario = [
        ngrams(_scenario_text(str(r.get("state", "")))) for r in eval_rows
    ]
    eval_policy = [
        ngrams(_policy_text(str(r.get("state", "")))) for r in eval_rows
    ]
    index = build_eval_index(eval_rows)
    leaks: list[dict[str, Any]] = []

    for tpos, row in enumerate(train_rows):
        state = str(row.get("state", ""))
        t_scenario = ngrams(_scenario_text(state))
        if not t_scenario:
            continue
        candidates: set[int] = set()
        for g in t_scenario:
            candidates.update(index.get(g, ()))
        best = 0.0
        best_eval: int | None = None
        for epos in candidates:
            e_grams = eval_scenario[epos]
            scenario_overlap = _overlap(t_scenario, e_grams)
            if scenario_overlap < threshold:
                continue
            # Both rows state rules -> the rule text must also be similar,
            # otherwise the policy labels differ and it is not a leak.
            t_pol = ngrams(_policy_text(state))
            e_pol = eval_policy[epos]
            if t_pol and e_pol and _overlap(t_pol, e_pol) < threshold:
                continue
            if scenario_overlap > best:
                best, best_eval = scenario_overlap, epos
        if best >= threshold and best_eval is not None:
            leaks.append(
                {
                    "train_position": tpos,
                    "train_id": row.get("id"),
                    "eval_position": best_eval,
                    "eval_id": eval_rows[best_eval].get("id"),
                    "overlap": round(best, 4),
                }
            )
    return leaks
