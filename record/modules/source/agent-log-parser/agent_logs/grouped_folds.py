"""Folds that keep every group whole, a control that splits groups on purpose, and an inner-split threshold.

Pure Python, deterministic under a seed, plain lists in and out.

* ``grouped_kfold(group_ids, n_folds, seed)``: one fold index per row; every row of a group lands in the same
  fold. A group is whatever must not be split between training and test (a session, a task, a user; rows of a
  sub-agent carry their parent's id). Groups are sorted by repr, shuffled by ``seed``, ordered largest first and
  given one by one to the fold with the fewest rows. Row ORDER never enters, so reordering rows gives the same
  folds; adding or dropping rows changes group sizes and can move groups between folds. A subset of the rows
  should therefore inherit its folds from the full set rather than be folded again.
* ``permuted_grouping(group_ids, n_folds, seed)``: the control. The same multiset of group ids is shuffled
  across rows before folding, so a real group's rows straddle folds. A score that is much higher under this
  grouping than under the true one is reading something shared within groups, and the grouped score is the
  one to report. Its folds depend on row order.
* ``inner_threshold(train_scores, train_labels, frac, seed, groups=None)``: a decision threshold chosen on an
  inner holdout (fraction ``frac`` of the TRAINING rows, whole groups when ``groups`` is given), maximising F1
  for "positive iff score >= t"; the evaluation fold is never consulted.
"""

import collections
import random
from typing import Hashable, List, Optional, Sequence, Tuple


def grouped_kfold(group_ids: Sequence[Hashable], n_folds: int, seed: int) -> List[int]:
    """One fold index (0 .. n_folds - 1) per row, every group's rows in one fold, folds balanced by row count.
    The result depends on the set of groups, their sizes and the seed, not on the order of the rows."""
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    if not group_ids:
        return []
    sizes = collections.Counter(group_ids)
    groups = sorted(sizes, key=repr)
    random.Random(seed).shuffle(groups)
    groups.sort(key=lambda g: -sizes[g])            # stable: ties keep the shuffled order
    load = [0] * n_folds
    assign = {}
    for g in groups:
        f = min(range(n_folds), key=lambda i: (load[i], i))
        assign[g] = f
        load[f] += sizes[g]
    return [assign[g] for g in group_ids]


def permuted_grouping(group_ids: Sequence[Hashable], n_folds: int, seed: int) -> List[int]:
    """The control: `grouped_kfold` after the group ids are shuffled across rows, so real groups straddle folds."""
    perm = list(group_ids)
    random.Random(seed).shuffle(perm)
    return grouped_kfold(perm, n_folds, seed)


def fold_splits(folds: Sequence[int]):
    """Yield (fold, train_row_indices, eval_row_indices) for every fold index present, in fold order."""
    for f in sorted(set(folds)):
        ev = [i for i, x in enumerate(folds) if x == f]
        tr = [i for i, x in enumerate(folds) if x != f]
        yield f, tr, ev


def straddling_groups(group_ids: Sequence[Hashable], folds: Sequence[int]) -> int:
    """Number of groups whose rows span more than one fold (0 for a valid grouped assignment)."""
    seen = collections.defaultdict(set)
    for g, f in zip(group_ids, folds):
        seen[g].add(f)
    return sum(1 for s in seen.values() if len(s) > 1)


def _f1(tp: int, fp: int, fn: int) -> float:
    d = 2 * tp + fp + fn
    return 0.0 if d == 0 else 2 * tp / d


def inner_threshold(train_scores: Sequence[float], train_labels: Sequence[int], frac: float, seed: int,
                    groups: Optional[Sequence[Hashable]] = None) -> Tuple[float, float, List[int]]:
    """Return (threshold, holdout_f1, holdout_row_indices).

    The holdout is ``frac`` of the training rows (whole groups when ``groups`` is given); candidates are the
    distinct holdout scores; ties in F1 resolve to the LOWEST threshold. A holdout without positives (or
    without negatives) falls back to the median holdout score with F1 reported as computed.
    """
    n = len(train_scores)
    if n == 0:
        raise ValueError("no training rows")
    rng = random.Random(seed)
    idx = list(range(n))
    if groups is None:
        rng.shuffle(idx)
        k = max(1, int(round(frac * n)))
        hold = sorted(idx[:k])
    else:
        gs = sorted(set(groups), key=repr)
        rng.shuffle(gs)
        want = max(1, int(round(frac * n)))
        chosen, got = set(), 0
        for g in gs:
            if got >= want:
                break
            chosen.add(g)
            got += sum(1 for x in groups if x == g)
        hold = [i for i in range(n) if groups[i] in chosen]
    hs = [float(train_scores[i]) for i in hold]
    hl = [int(train_labels[i]) for i in hold]
    n_pos = sum(hl)
    if n_pos == 0 or n_pos == len(hl):
        srt = sorted(hs)
        t = srt[len(srt) // 2]
    else:
        best_t, best_f1 = None, -1.0
        for t in sorted(set(hs)):
            tp = sum(1 for s, l in zip(hs, hl) if s >= t and l == 1)
            fp = sum(1 for s, l in zip(hs, hl) if s >= t and l == 0)
            fn = n_pos - tp
            f1 = _f1(tp, fp, fn)
            if f1 > best_f1 + 1e-12:
                best_t, best_f1 = t, f1
        t = best_t
    tp = sum(1 for s, l in zip(hs, hl) if s >= t and l == 1)
    fp = sum(1 for s, l in zip(hs, hl) if s >= t and l == 0)
    return t, _f1(tp, fp, n_pos - tp), hold
