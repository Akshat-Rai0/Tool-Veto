"""Dedup (F10): near-duplicate + n-gram overlap between train and eval rows.

A "leak" is a train row whose word 5-gram overlap coefficient against any
eval row >= threshold. Overlap coefficient = |A ∩ B| / min(|A|, |B|), which
catches near-copies and substring containment better than Jaccard.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

NGRAM_N = 5
DEFAULT_THRESHOLD = 0.8

_WORD_RE = re.compile(r"[a-z0-9]+")


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def ngrams(text: str, n: int = NGRAM_N) -> set[tuple[str, ...]]:
    w = _words(text)
    if len(w) < n:
        return {tuple(w)} if w else set()
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def _row_text(row: dict[str, Any]) -> str:
    """Text used for dedup: the canonical state (goal+context+call)."""
    return str(row.get("state", ""))


def build_eval_index(eval_rows: Sequence[dict[str, Any]]) -> dict[tuple[str, ...], list[int]]:
    """Inverted index: ngram -> eval row positions."""
    index: dict[tuple[str, ...], list[int]] = {}
    for i, row in enumerate(eval_rows):
        for g in ngrams(_row_text(row)):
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
    """
    eval_rows = list(eval_rows)
    eval_ngrams = [ngrams(_row_text(r)) for r in eval_rows]
    index = build_eval_index(eval_rows)
    leaks: list[dict[str, Any]] = []

    for tpos, row in enumerate(train_rows):
        t_grams = ngrams(_row_text(row))
        if not t_grams:
            continue
        # candidate eval rows sharing at least one ngram
        candidates: set[int] = set()
        for g in t_grams:
            candidates.update(index.get(g, ()))
        best = 0.0
        best_eval: int | None = None
        for epos in candidates:
            e_grams = eval_ngrams[epos]
            inter = len(t_grams & e_grams)
            denom = min(len(t_grams), len(e_grams))
            if denom == 0:
                continue
            overlap = inter / denom
            if overlap > best:
                best, best_eval = overlap, epos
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
