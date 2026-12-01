"""PairGroupedSampler tests — negation pairs must stay in the same batch."""

from __future__ import annotations

from toolveto.data.dataset import PairGroupedSampler


def _batches(pair_ids, batch_size, **kw):
    return list(PairGroupedSampler(pair_ids, batch_size, **kw))


def test_pairs_stay_together():
    # rows 0,1 pair A; rows 2,3 pair B; rows 4,5 singletons
    pair_ids = ["A", "A", "B", "B", None, None]
    batches = _batches(pair_ids, batch_size=4, shuffle=False)
    for b in batches:
        pids = {pair_ids[i] for i in b if pair_ids[i] is not None}
        # every pair id present in a batch must have ALL its members there
        for pid in pids:
            members = {i for i, p in enumerate(pair_ids) if p == pid}
            assert members <= set(b)


def test_all_rows_covered_once():
    pair_ids = ["A", "A", "B", None, "C", "C", "C"]
    batches = _batches(pair_ids, batch_size=3, shuffle=False)
    flat = sorted(i for b in batches for i in b)
    assert flat == list(range(len(pair_ids)))


def test_oversized_pair_gets_own_batch():
    pair_ids = ["big"] * 5 + [None]
    batches = _batches(pair_ids, batch_size=4, shuffle=False)
    assert [5] in batches  # singleton batch of the 5-member pair
    assert sorted(i for b in batches for i in b) == list(range(6))


def test_batch_size_respected_for_singletons():
    pair_ids = [None] * 10
    batches = _batches(pair_ids, batch_size=4, shuffle=False)
    assert all(len(b) <= 4 for b in batches)
    assert [len(b) for b in batches] == [4, 4, 2]


def test_drop_last():
    pair_ids = [None] * 10
    batches = _batches(pair_ids, batch_size=4, shuffle=False, drop_last=True)
    assert [len(b) for b in batches] == [4, 4]


def test_shuffle_changes_order_but_not_membership():
    pair_ids = ["A", "A", "B", "B", None, None, None, None]
    b1 = _batches(pair_ids, batch_size=4, shuffle=True, seed=0)
    b2 = _batches(pair_ids, batch_size=4, shuffle=True, seed=0)
    assert b1 == b2  # same seed -> same order
    flat = sorted(i for b in b1 for i in b)
    assert flat == list(range(8))


def test_batch_size_must_fit_pairs():
    import pytest

    with pytest.raises(ValueError):
        PairGroupedSampler([None], batch_size=1)
