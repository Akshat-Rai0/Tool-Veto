"""Pair-grouped batch sampler (functionalities.md §3).

The ``noul`` negation-additivity term needs both members of a pair ``(q,
not q)`` in the same batch, so rows that share a ``negation_pair_id`` are
treated as one sampling unit.
"""

from __future__ import annotations

import random
from collections.abc import Hashable, Sequence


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
