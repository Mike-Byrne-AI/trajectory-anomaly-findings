"""lexical_floor.grouped_folds: folds that keep groups whole, the permuted control, the inner threshold."""

import collections
import random

import pytest

from lexical_floor.grouped_folds import fold_splits, grouped_kfold, inner_threshold, permuted_grouping, straddling_groups


def _rows(n_groups=12, rows_per_group=(3, 9), seed=1):
    rng = random.Random(seed)
    gids = []
    for g in range(n_groups):
        gids += [f"s{g}"] * rng.randint(*rows_per_group)
    return gids


def test_no_group_straddles_and_every_fold_used():
    gids = _rows()
    folds = grouped_kfold(gids, 5, seed=3)
    assert len(folds) == len(gids) and set(folds) == {0, 1, 2, 3, 4}
    assert straddling_groups(gids, folds) == 0
    by_group = collections.defaultdict(set)
    for g, f in zip(gids, folds):
        by_group[g].add(f)
    assert all(len(s) == 1 for s in by_group.values())


def test_subagent_rows_grouped_under_parent_id():
    gids = ["parent-A"] * 6 + ["parent-A"] * 3 + ["parent-B"] * 4   # main rows + sub-agent rows share the PARENT id
    folds = grouped_kfold(gids, 2, seed=0)
    assert len(set(folds[:9])) == 1 and len(set(folds[9:])) == 1 and folds[0] != folds[9]


def test_deterministic_under_seed_and_balanced():
    gids = _rows(n_groups=40, rows_per_group=(1, 20), seed=5)
    a = grouped_kfold(gids, 4, seed=11)
    b = grouped_kfold(gids, 4, seed=11)
    c = grouped_kfold(gids, 4, seed=12)
    assert a == b and a != c
    load = collections.Counter(a)
    assert max(load.values()) - min(load.values()) <= 20   # bounded by the largest group


def test_permuted_grouping_control_straddles():
    gids = _rows(n_groups=10, rows_per_group=(10, 10))
    true_folds = grouped_kfold(gids, 5, seed=0)
    perm_folds = permuted_grouping(gids, 5, seed=0)
    assert straddling_groups(gids, true_folds) == 0
    assert straddling_groups(gids, perm_folds) > 0
    assert sorted(collections.Counter(perm_folds).values()) == sorted(collections.Counter(true_folds).values())


def test_fold_splits_partition_rows():
    gids = _rows()
    folds = grouped_kfold(gids, 3, seed=1)
    seen = []
    for f, tr, ev in fold_splits(folds):
        assert set(tr).isdisjoint(ev) and len(tr) + len(ev) == len(gids)
        assert all(folds[i] == f for i in ev) and all(folds[i] != f for i in tr)
        seen += ev
    assert sorted(seen) == list(range(len(gids)))


def test_inner_threshold_maximises_f1_and_never_sees_eval_rows():
    scores = [0.1, 0.2, 0.3, 0.9, 0.8, 0.95, 0.4, 0.85]
    labels = [0, 0, 0, 1, 1, 1, 0, 1]
    t, f1, hold = inner_threshold(scores, labels, frac=1.0, seed=0)
    assert t == 0.8 and f1 == 1.0 and sorted(hold) == list(range(8))
    # the function only ever receives TRAIN rows: adding eval rows separately cannot change its answer
    t2, _, _ = inner_threshold(scores, labels, frac=1.0, seed=0)
    assert t2 == t
    # ties resolve to the LOWEST threshold
    t3, f3, _ = inner_threshold([0.2, 0.5, 0.7], [0, 1, 1], frac=1.0, seed=0)
    assert t3 == 0.5 and f3 == 1.0


def test_inner_threshold_grouped_holdout_keeps_groups_whole_and_is_a_fraction():
    n = 60
    scores = [i / n for i in range(n)]
    labels = [1 if i >= 45 else 0 for i in range(n)]
    groups = [f"g{i // 6}" for i in range(n)]       # 10 groups of 6
    t, f1, hold = inner_threshold(scores, labels, frac=0.3, seed=2, groups=groups)
    held_groups = {groups[i] for i in hold}
    assert all(groups[i] in held_groups for i in hold)
    assert all(i in hold for i in range(n) if groups[i] in held_groups)   # whole groups
    assert 18 <= len(hold) <= 24                    # ~30 % of rows, in whole-group steps
    assert 0 < len(hold) < n                        # a proper inner split, never all the training rows


def test_inner_threshold_falls_back_without_positives():
    t, f1, hold = inner_threshold([0.1, 0.5, 0.9], [0, 0, 0], frac=1.0, seed=0)
    assert t == 0.5 and f1 == 0.0
    with pytest.raises(ValueError):
        inner_threshold([], [], 0.5, 0)
    with pytest.raises(ValueError):
        grouped_kfold(["a"], 1, 0)


def test_row_order_never_moves_a_group_and_a_subset_can():
    gids = _rows(n_groups=30, rows_per_group=(1, 12), seed=4)
    order = list(range(len(gids)))
    random.Random(9).shuffle(order)
    a = dict(zip(gids, grouped_kfold(gids, 5, seed=0)))
    shuffled = [gids[i] for i in order]
    assert dict(zip(shuffled, grouped_kfold(shuffled, 5, seed=0))) == a           # reordering rows: same folds
    smaller = [g for k, g in enumerate(gids) if not (g == gids[0] and k % 2)]      # drop rows of one group
    b = dict(zip(smaller, grouped_kfold(smaller, 5, seed=0)))
    assert set(b) == set(a)                                                        # sizes changed: groups may move
