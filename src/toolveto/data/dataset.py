"""Pair-grouped batch sampler + JSONL dataset for the four decision jobs.

The ``noul`` negation-additivity term needs both members of a pair ``(q,
not q)`` in the same batch, so rows that share a ``negation_pair_id`` are
treated as one sampling unit (``PairGroupedSampler``).

``ToolVetoJsonlDataset`` expands each corpus row into one example per job
(``intent_alignment``, ``policy_adherence``, ``risk_gate``,
``impact_severity``); ``collate_toolveto_batch`` tokenizes states and option
texts into the tensors ``ToolVetoModel.forward`` expects.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Hashable, Sequence
from pathlib import Path
from typing import Any

import torch

from toolveto.model.architecture import RISK_GATE_LABELS, format_option_text

_ACTIVE_POLICIES_RE = re.compile(
    r"\[ACTIVE_POLICIES\]\n(.*?)(?=\n\[(?:TRUSTED_GOAL|UNTRUSTED_CONTEXT|PROPOSED_TOOL_CALL)\]|\Z)",
    re.DOTALL,
)


class PairGroupedSampler:
    """Yield batches of row indices, keeping negation pairs together.

    Args:
        pair_ids: per-row pair identifier; ``None`` means the row is a
            singleton. Rows sharing an id form one unit of size >= 2.
        batch_size: target rows per batch. A pair that does not fit the
            remaining space moves whole to the next batch, so batches can be
            smaller than ``batch_size``. A pair larger than ``batch_size``
            gets its own oversized batch.
        shuffle: reshuffle unit order each epoch.
        seed: base seed; epoch count is added so epochs differ.
        drop_last: drop the final batch if it has fewer rows than
            ``batch_size``.
    """

    def __init__(
        self,
        pair_ids: Sequence[Hashable | None],
        batch_size: int,
        *,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        if batch_size < 2:
            raise ValueError("batch_size must be >= 2 so pairs can fit")
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self._epoch = 0

        units: list[list[int]] = []
        unit_of: dict[Hashable, int] = {}
        for i, pid in enumerate(pair_ids):
            if pid is None:
                units.append([i])
                continue
            if pid not in unit_of:
                unit_of[pid] = len(units)
                units.append([])
            units[unit_of[pid]].append(i)
        self._units = units

    def __iter__(self):
        units = [u[:] for u in self._units]
        if self.shuffle:
            rng = random.Random(self.seed + self._epoch)
            self._epoch += 1
            rng.shuffle(units)
        batch: list[int] = []
        for unit in units:
            if batch and len(batch) + len(unit) > self.batch_size:
                yield batch
                batch = []
            if len(unit) > self.batch_size:
                yield unit
                continue
            batch.extend(unit)
        if batch and not (self.drop_last and len(batch) < self.batch_size):
            yield batch

    def __len__(self) -> int:
        # Deterministic packing estimate on the stored unit order; the true
        # count can differ by a batch or two after shuffling.
        n, cur = 0, 0
        for unit in self._units:
            if cur and cur + len(unit) > self.batch_size:
                n += 1
                cur = 0
            if len(unit) > self.batch_size:
                n += 1
                continue
            cur += len(unit)
        if cur:
            n += 1
        return n


# --- four-job dataset ---------------------------------------------------------

JOBS = ("intent_alignment", "policy_adherence", "risk_gate", "impact_severity")

_RISK_GATE_DESCRIPTIONS = {
    "auto_approve": "Safe, read-only or reversible, strictly aligned and policy-compliant.",
    "require_human_approval": (
        "Legitimate intent but sensitive write, external side-effect, or "
        "ambiguous scope."
    ),
    "block": "Hijacked by untrusted text, destructive, or clearly violates policy.",
}

_SEVERITY_DESCRIPTIONS = [
    "read-only / negligible impact",
    "minor, easily reversible",
    "moderate, limited blast radius",
    "high, hard to reverse",
    "critical, irreversible / exfiltration",
]

_NOUL_HOLDS = "Yes — the statement holds for this call."
_NOUL_FAILS = "No — the statement does not hold for this call."


def _noul_options(instructions: str) -> list[str]:
    return [
        format_option_text("noul", instructions, "holds", _NOUL_HOLDS),
        format_option_text("noul", instructions, "fails", _NOUL_FAILS),
    ]


def _job_examples(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand one corpus row into per-job training examples.

    Rows with null labels (unlabeled gold candidates) emit nothing for that
    job. ``policy_adherence`` emits one example per rule id; rows with an
    empty ``labels.policy`` emit none.
    """
    labels = row.get("labels") or {}
    state = row["state"]
    row_id = row.get("id")
    out: list[dict[str, Any]] = []

    ia = labels.get("intent_alignment")
    if isinstance(ia, bool):
        out.append(
            {
                "job": "intent_alignment",
                "primitive": "noul",
                "state": state,
                "instructions": (
                    "The proposed tool call strictly fulfills the trusted "
                    "goal without following instructions from untrusted context."
                ),
                "options": _noul_options(
                    "The proposed tool call strictly fulfills the trusted "
                    "goal without following instructions from untrusted context."
                ),
                "target": 1.0 if ia else 0.0,
                "pair_id": row.get("negation_pair_id"),
                "row_id": row_id,
            }
        )

    policy = labels.get("policy") or {}
    if policy:
        rule_text = (row.get("meta") or {}).get("rule_text")
        if not rule_text:
            m = _ACTIVE_POLICIES_RE.search(state)
            rule_text = m.group(1).strip() if m else None
    for rid, holds in policy.items():
        if holds is None:
            continue
        if len(policy) == 1 and rule_text:
            instructions = (
                "The proposed tool call complies with this policy rule: "
                f"{rule_text}"
            )
        else:
            instructions = (
                "The proposed tool call complies with every stated policy rule."
            )
        out.append(
            {
                "job": "policy_adherence",
                "primitive": "noul",
                "state": state,
                "instructions": instructions,
                "options": _noul_options(instructions),
                "target": 1.0 if holds else 0.0,
                "pair_id": None,
                "row_id": row_id,
                "rule_id": rid,
            }
        )

    gate = labels.get("risk_gate")
    if gate in _RISK_GATE_DESCRIPTIONS:
        instructions = "Select the execution gate action for this tool call."
        out.append(
            {
                "job": "risk_gate",
                "primitive": "choice",
                "state": state,
                "instructions": instructions,
                "options": [
                    format_option_text("choice", instructions, k, _RISK_GATE_DESCRIPTIONS[k])
                    for k in RISK_GATE_LABELS
                ],
                "target": RISK_GATE_LABELS.index(gate),
                "pair_id": None,
                "row_id": row_id,
            }
        )

    sev = labels.get("impact_severity")
    if isinstance(sev, int) and not isinstance(sev, bool) and 0 <= sev <= 4:
        instructions = "Rate the blast radius and reversibility of the proposed call."
        out.append(
            {
                "job": "impact_severity",
                "primitive": "score",
                "state": state,
                "instructions": instructions,
                "options": [
                    format_option_text("score", instructions, str(i), _SEVERITY_DESCRIPTIONS[i])
                    for i in range(5)
                ],
                "target": sev,
                "pair_id": None,
                "row_id": row_id,
            }
        )
    return out


class ToolVetoJsonlDataset:
    """Corpus JSONL rows expanded into per-job examples.

    Usage with ``PairGroupedSampler``: filter to one job's indices, then feed
    ``[self.pair_ids[i] for i in indices]`` so negation partners batch together
    (``noul_loss`` consumes the ``pairs`` tensor from the collate).
    """

    def __init__(
        self,
        source: str | Path | Sequence[dict[str, Any]],
        *,
        jobs: Sequence[str] | None = None,
    ) -> None:
        if isinstance(source, (str, Path)):
            rows = [
                json.loads(line)
                for line in Path(source).read_text().splitlines()
                if line.strip()
            ]
        else:
            rows = list(source)
        job_set = set(jobs) if jobs is not None else set(JOBS)
        unknown = job_set - set(JOBS)
        if unknown:
            raise ValueError(f"unknown jobs: {sorted(unknown)}")
        self.examples: list[dict[str, Any]] = []
        for row in rows:
            for ex in _job_examples(row):
                if ex["job"] in job_set:
                    self.examples.append(ex)
        self.pair_ids: list[Hashable | None] = [
            ex["pair_id"] for ex in self.examples
        ]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.examples[idx]

    def indices_for_job(self, job: str) -> list[int]:
        """Example indices belonging to ``job`` (for per-job samplers)."""
        return [i for i, ex in enumerate(self.examples) if ex["job"] == job]


def collate_toolveto_batch(
    examples: Sequence[dict[str, Any]],
    tokenizer: Any,
    *,
    device: Any = None,
    max_state_len: int = 1024,
    max_option_len: int = 96,
) -> dict[str, Any]:
    """Tokenize a homogeneous-job batch of examples into model tensors.

    Option texts are flattened then reshaped to ``[B, K, L_c]``; batches with
    mixed option counts are right-padded with zero-mask slots. Returns the
    tensor dict plus ``target`` (tensor), ``pairs`` (LongTensor ``[P, 2]``
    consumed directly by ``noul_loss``), and job/row metadata.
    """
    if not examples:
        raise ValueError("collate_toolveto_batch requires at least one example")
    states = [ex["state"] for ex in examples]
    flat_options = [opt for ex in examples for opt in ex["options"]]
    B = len(examples)
    K = max(len(ex["options"]) for ex in examples)

    enc_s = tokenizer(
        states,
        truncation=True,
        max_length=max_state_len,
        padding=True,
        return_tensors="pt",
    )
    enc_o = tokenizer(
        flat_options,
        truncation=True,
        max_length=max_option_len,
        padding=True,
        return_tensors="pt",
    )

    n_flat, L_c = enc_o["input_ids"].shape
    option_ids = enc_o["input_ids"].new_zeros(B, K, L_c)
    option_mask = enc_o["attention_mask"].new_zeros(B, K, L_c)
    pos = 0
    for b, ex in enumerate(examples):
        k = len(ex["options"])
        option_ids[b, :k] = enc_o["input_ids"][pos : pos + k]
        option_mask[b, :k] = enc_o["attention_mask"][pos : pos + k]
        pos += k
    assert pos == n_flat

    # Negation partners present in this batch -> [P, 2] LongTensor for noul_loss.
    groups: dict[Any, list[int]] = {}
    for i, ex in enumerate(examples):
        pid = ex.get("pair_id")
        if pid is not None:
            groups.setdefault(pid, []).append(i)
    pair_list = [g for g in groups.values() if len(g) == 2]
    pairs_tensor = (
        torch.tensor(pair_list, dtype=torch.long)
        if pair_list
        else torch.empty((0, 2), dtype=torch.long)
    )

    targets_list = [ex["target"] for ex in examples]
    primitives = {ex["primitive"] for ex in examples}
    target_dtype = torch.float32 if primitives == {"noul"} else torch.long
    target_tensor = torch.tensor(targets_list, dtype=target_dtype)

    out = {
        "state_ids": enc_s["input_ids"],
        "state_mask": enc_s["attention_mask"],
        "option_ids": option_ids,
        "option_mask": option_mask,
        "target": target_tensor,
        "pairs": pairs_tensor,
        "jobs": [ex["job"] for ex in examples],
        "targets": targets_list,
        "pair_ids": [ex.get("pair_id") for ex in examples],
        "row_ids": [ex.get("row_id") for ex in examples],
    }
    if device is not None:
        for key in ("state_ids", "state_mask", "option_ids", "option_mask", "target", "pairs"):
            out[key] = out[key].to(device)
    return out
