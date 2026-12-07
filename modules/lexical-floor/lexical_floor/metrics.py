"""AUROC and the intervals around it, with no scikit-learn dependency.

* ``auroc``: the pairwise definition, P(positive > negative) + 0.5 P(tie). Builds an n_pos x n_neg matrix, so
  keep it for small sets.
* ``auroc_rank``: the same value from midranks (Mann-Whitney), in O(n log n) time and O(n) memory.
* ``cluster_bootstrap_auroc_ci``: a percentile interval that redraws whole groups, so rows that share a group
  (a session, a task) move together.
* ``paired_cluster_bootstrap_auroc``: the difference of two scores' AUROCs on the same rows, with an interval
  from the same redraws read for both (the draws ``group_redraws`` yields); ``bootstrap_auroc_draws`` gives
  the per-redraw AUROCs of several scores, pooled and as fold means.
* ``within_group_auroc``: the AUROC over pairs of one positive and one negative from the same group only,
  which nothing constant within a group can move; ``midranks`` for ranks with ties.
* ``hanley_mcneil_se``, ``wilson_interval``, ``holm``: a standard error for an AUROC, an interval for a
  proportion, and the Holm step-down correction for several p-values.
* ``corrected_t``: a t interval and test over per-fold values, corrected for folds that share training rows
  (Nadeau and Bengio); ``student_t_sf`` and ``student_t_ppf`` are the t distribution it needs, in plain Python.

Every AUROC function refuses NaN or infinite scores: a NaN fails every comparison, so it would be counted as
"not separating" and pull the AUROC toward 0.5 without any warning.
"""

import hashlib
import math
from typing import Sequence

import numpy as np


def auroc(scores_pos: Sequence[float], scores_neg: Sequence[float]) -> float:
    """Area under the ROC curve: P(score_pos > score_neg) for a randomly chosen positive / negative pair, plus
    0.5 * P(tie). 1.0 = perfect separation, 0.5 = chance. Positives are the rows a higher score should flag."""
    pos = np.asarray(list(scores_pos), dtype=np.float64)
    neg = np.asarray(list(scores_neg), dtype=np.float64)

    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("AUROC requires at least one positive and one negative score")

    # Refuse non-finite input: NaN fails every `>` / `==` comparison, so a NaN score would silently count as
    # "not separating" and pull the AUROC toward 0.5.
    if not (np.isfinite(pos).all() and np.isfinite(neg).all()):
        raise ValueError(
            "AUROC requires finite scores; got non-finite (NaN/inf) input. "
            "A NaN score silently counts as non-separating and biases AUROC "
            "toward 0.5: fix the upstream NaN rather than scoring it."
        )

    # Vectorized pair comparison: (n_pos, n_neg) matrix
    diff = pos[:, None] - neg[None, :]
    concordant = float((diff > 0).sum())
    ties = float((diff == 0).sum())
    total = float(len(pos) * len(neg))

    return (concordant + 0.5 * ties) / total


# ---------------------------------------------------------------------------
# For large sets: `auroc` above needs O(n_pos * n_neg) memory, which 10^5 rows cannot pay, and a point
# estimate needs an interval that respects groups.


def auroc_rank(scores_pos: Sequence[float], scores_neg: Sequence[float]) -> float:
    """Rank (Mann-Whitney) AUROC with midranks for ties: the same value as `auroc` (tested), in O(n log n) time
    and O(n) memory. Raises on an empty side or on non-finite input, like `auroc`."""
    pos = np.asarray(list(scores_pos), dtype=np.float64)
    neg = np.asarray(list(scores_neg), dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("AUROC requires at least one positive and one negative score")
    if not (np.isfinite(pos).all() and np.isfinite(neg).all()):
        raise ValueError("AUROC requires finite scores; got non-finite (NaN/inf) input.")
    return _auroc_rank_arrays(pos, neg)


def _auroc_rank_arrays(pos: np.ndarray, neg: np.ndarray) -> float:
    allv = np.concatenate([pos, neg])
    n = len(allv)
    order = np.argsort(allv, kind="mergesort")
    sorted_v = allv[order]
    # midranks: every member of a block of equal values gets the block's average rank, 0.5 * (first + last) + 1
    new_block = np.empty(n, dtype=bool)
    new_block[:1] = True
    np.not_equal(sorted_v[1:], sorted_v[:-1], out=new_block[1:])
    starts = np.flatnonzero(new_block)
    ends = np.append(starts[1:] - 1, n - 1)
    block = np.cumsum(new_block) - 1
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = 0.5 * (starts[block] + ends[block]) + 1.0
    r_pos = ranks[:len(pos)].sum()
    n_pos, n_neg = len(pos), len(neg)
    return float((r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


class _DrawAUROC:
    """The AUROC of one fixed score vector on any multiset of its rows (a bootstrap redraw), from one sort.

    Called with `m`, how many times each row was drawn, it counts the Mann-Whitney U (pairs of a drawn positive
    above a drawn negative, ties counting one half) per block of equal scores, as whole numbers, and divides
    once by n_pos * n_neg. `_auroc_rank_arrays` on the drawn rows computes the same U exactly (its midranks
    and their sum are multiples of one half far below 2**52, so no rounding occurs) and divides by the same
    number, so both give the same float (tested). It skips the sort that each redraw would otherwise pay."""

    def __init__(self, scores: np.ndarray, labels: np.ndarray):
        order = np.argsort(scores, kind="mergesort")
        sv = scores[order]
        new_block = np.empty(len(sv), dtype=bool)
        new_block[:1] = True
        np.not_equal(sv[1:], sv[:-1], out=new_block[1:])
        self.order = order
        self.block = np.cumsum(new_block) - 1
        self.n_blocks = int(self.block[-1]) + 1 if len(sv) else 0
        self.is_pos = labels[order] == 1

    def __call__(self, m: np.ndarray):
        """AUROC with row i drawn m[i] times; None when the draw lacks a positive or a negative."""
        mo = m[self.order]
        pos = np.bincount(self.block, weights=np.where(self.is_pos, mo, 0), minlength=self.n_blocks)
        neg = np.bincount(self.block, weights=np.where(self.is_pos, 0, mo), minlength=self.n_blocks)
        n_pos, n_neg = int(pos.sum()), int(neg.sum())
        if n_pos == 0 or n_neg == 0:
            return None
        below = np.cumsum(neg) - neg                      # drawn negatives strictly below each block
        u2 = int((pos * (2.0 * below + neg)).sum())       # twice U, a whole number held exactly in float64
        return float((u2 / 2.0) / (n_pos * n_neg))


def hanley_mcneil_se(auc: float, n_pos: int, n_neg: int) -> float:
    """Hanley & McNeil (1982) standard error of an AUROC at value `auc` with the given class counts."""
    if n_pos < 1 or n_neg < 1:
        raise ValueError("hanley_mcneil_se needs n_pos >= 1 and n_neg >= 1")
    q1 = auc / (2.0 - auc)
    q2 = 2.0 * auc * auc / (1.0 + auc)
    var = (auc * (1.0 - auc) + (n_pos - 1) * (q1 - auc * auc) + (n_neg - 1) * (q2 - auc * auc)) / (n_pos * n_neg)
    return float(max(var, 0.0) ** 0.5)


def wilson_interval(k: int, n: int, z: float = 1.959963984540054):
    """Wilson score interval for a proportion k/n -> (lo, hi)."""
    if n <= 0:
        raise ValueError("wilson_interval needs n > 0")
    if not 0 <= k <= n:
        raise ValueError("wilson_interval needs 0 <= k <= n")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z2 / (4 * n * n)) ** 0.5) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _group_codes(groups: Sequence):
    """(number of groups, one integer code per row). Two ids are one group exactly when Python's hash and ==
    make them one dict key, the identity `lexical_floor.grouped_folds.grouped_kfold` keeps whole in its folds, so the
    bootstrap redraws the groups the folds held out: 1 and "1" are two groups, "a" and "a\\x00" are two, two
    NaN objects are two, while 1, 1.0 and True are one. Codes follow sorted order when the ids sort (strings,
    numbers: numpy's `unique` order), otherwise the order of their repr; equal sort keys keep first appearance."""
    ids = list(groups)
    first = list(dict.fromkeys(ids))
    try:
        order = sorted(first)
    except TypeError:                                    # tuples of mixed types, strings beside numbers, ...
        order = sorted(first, key=repr)
    codes = {x: i for i, x in enumerate(order)}
    return len(codes), np.fromiter((codes[x] for x in ids), dtype=np.int64, count=len(ids))


def _binary_labels(labels: Sequence, who: str) -> np.ndarray:
    """Labels as an int64 array of 0 and 1; anything else (-1, 2, 0.7, NaN, "1", None) is refused by name."""
    vals = list(labels)
    try:
        arr = np.asarray(vals)
    except (ValueError, TypeError):                      # ragged nested values
        arr = None
    if arr is not None and arr.ndim == 1 and arr.dtype.kind in "biuf":
        ok = (arr == 0) | (arr == 1)
        if ok.all():
            return arr.astype(np.int64)
        i = int(np.argmin(ok))
        raise ValueError(f"{who}: every label must be 0 or 1 (or a bool), found {vals[i]!r} at row {i}")
    for i, v in enumerate(vals):
        if isinstance(v, (str, bytes)) or np.ndim(v) != 0 or not (v == 0 or v == 1):
            raise ValueError(f"{who}: every label must be 0 or 1 (or a bool), found {v!r} at row {i}")
    return np.asarray([int(v) for v in vals], dtype=np.int64)


def group_redraws(codes: np.ndarray, n_groups: int, B: int, seed: int):
    """Yield the row indices of B redraws of whole groups, with replacement: each redraw picks n_groups group
    codes at random and takes every row of each pick, a group drawn twice twice. `codes` holds one integer group
    code per row, 0 .. n_groups - 1. The draws of `cluster_bootstrap_auroc_ci` and of
    `paired_cluster_bootstrap_auroc` with the same seed: two scores read on these draws are paired."""
    codes = np.asarray(codes, dtype=np.int64)
    # rows grouped by code, each group's rows in row order: group i is by_group[start[i]:start[i] + size[i]]
    by_group = np.argsort(codes, kind="stable")
    size = np.bincount(codes, minlength=n_groups)
    start = np.concatenate([[0], np.cumsum(size)[:-1]])
    rng = np.random.default_rng(seed)
    for _ in range(B):
        pick = rng.integers(0, n_groups, size=n_groups)
        lens = size[pick]
        offset = np.arange(int(lens.sum())) - np.repeat(np.cumsum(lens) - lens, lens)
        yield by_group[np.repeat(start[pick], lens) + offset]


def cluster_bootstrap_auroc_ci(scores: Sequence[float], labels: Sequence[int], groups: Sequence,
                               B: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Percentile interval of the pooled AUROC under a cluster bootstrap: whole groups are redrawn with
    replacement, so a group drawn twice contributes all its rows twice. A redraw that lacks a positive or a
    negative is skipped and counted. Groups may be any hashable ids (strings, numbers, tuples), told apart as
    `grouped_kfold` tells them apart. Labels must be 0 or 1 (bools too); any other value is refused.

    Returns a dict: the point estimate `auroc`, the interval `lo` and `hi`, `B` asked and `B_used`, `skipped`,
    the bootstrap two-sided p-value against 0.5 (`p_boot_vs_0.5`), the spread of the redrawn AUROCs (`boot_sd`)
    and `n_groups`."""
    s = np.asarray(list(scores), dtype=np.float64)
    y = _binary_labels(labels, "cluster_bootstrap_auroc_ci")
    n_groups, inv = _group_codes(groups)
    if len(s) != len(y) or len(s) != len(inv):
        raise ValueError("scores, labels, groups must have equal length")
    if not np.isfinite(s).all():
        raise ValueError("cluster_bootstrap_auroc_ci requires finite scores")
    point = _auroc_rank_arrays(s[y == 1], s[y == 0])
    draw = _DrawAUROC(s, y)
    vals = []
    skipped = 0
    for idx in group_redraws(inv, n_groups, B, seed):
        v = draw(np.bincount(idx, minlength=len(s)))
        if v is None:                                     # the redraw lacks a positive or a negative
            skipped += 1
            continue
        vals.append(v)
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        raise ValueError("every bootstrap resample lacked a positive or a negative")
    lo, hi = np.quantile(arr, [alpha / 2, 1 - alpha / 2])
    frac_le = float((arr <= 0.5).mean())
    frac_ge = float((arr >= 0.5).mean())
    return {"auroc": float(point), "lo": float(lo), "hi": float(hi), "B": B, "B_used": int(len(arr)), "skipped": skipped,
            "seed": seed, "alpha": alpha, "p_boot_vs_0.5": float(min(1.0, 2.0 * min(frac_le, frac_ge))),
            "boot_sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, "n_groups": int(n_groups)}


def _finite_scores(scores, n, who):
    s = np.asarray(list(scores), dtype=np.float64)
    if s.ndim != 1 or len(s) != n:
        raise ValueError(f"{who}: every score set must be one number per row ({n} rows), got shape {s.shape}")
    if not np.isfinite(s).all():
        raise ValueError(f"{who}: scores must be finite; row {int(np.flatnonzero(~np.isfinite(s))[0])} is not")
    return s


def bootstrap_auroc_draws(score_sets: Sequence[Sequence[float]], labels: Sequence[int], groups: Sequence,
                          B: int = 1000, seed: int = 0, folds: Sequence[int] = None):
    """The AUROCs of several scores of the same rows on the same B redraws of whole groups: the draws of
    `cluster_bootstrap_auroc_ci` with this seed, so the first column reproduces its interval exactly.

    Returns (pooled, fold_mean, skipped). `pooled` has shape (draws used, number of score sets): in each redraw,
    every score's AUROC over all drawn rows. `fold_mean` (None without `folds`) has the same shape: in each
    redraw, every score's mean of the per-fold AUROCs, over the folds whose drawn rows hold both labels (NaN when
    none does). A redraw that lacks a positive or a negative is skipped for every score and counted in
    `skipped`. Every score is read on the same rows, so differences between columns are paired."""
    y = _binary_labels(labels, "bootstrap_auroc_draws")
    n_groups, inv = _group_codes(groups)
    if len(inv) != len(y):
        raise ValueError("labels and groups must have equal length")
    S = np.stack([_finite_scores(s, len(y), "bootstrap_auroc_draws") for s in score_sets], axis=1)
    fa = None if folds is None else np.asarray(list(folds), dtype=np.int64)
    if fa is not None and len(fa) != len(y):
        raise ValueError("folds must hold one fold id per row")
    k = S.shape[1]
    whole = [_DrawAUROC(S[:, j], y) for j in range(k)]
    per_fold = []                                         # (rows of the fold, one reader per score)
    if fa is not None:
        for f in np.unique(fa):
            rows = np.flatnonzero(fa == f)
            per_fold.append((rows, [_DrawAUROC(S[rows, j], y[rows]) for j in range(k)]))
    pooled, fold_mean, skipped = [], [], 0
    for idx in group_redraws(inv, n_groups, B, seed):
        m = np.bincount(idx, minlength=len(y))
        first = whole[0](m)
        if first is None:                                 # the redraw lacks a positive or a negative
            skipped += 1
            continue
        pooled.append([first] + [r(m) for r in whole[1:]])
        if fa is not None:
            per = []
            for rows, readers in per_fold:
                mf = m[rows]
                v = readers[0](mf)
                if v is not None:
                    per.append([v] + [r(mf) for r in readers[1:]])
            fold_mean.append(np.mean(per, axis=0) if per else [np.nan] * k)
    pooled = np.asarray(pooled, dtype=np.float64).reshape(-1, k)
    fold_mean = None if fa is None else np.asarray(fold_mean, dtype=np.float64).reshape(-1, k)
    return pooled, fold_mean, skipped


def paired_cluster_bootstrap_auroc(scores_a: Sequence[float], scores_b: Sequence[float], labels: Sequence[int],
                                   groups: Sequence, B: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """The difference of two AUROCs on the same rows, AUROC(a) - AUROC(b), with a percentile interval from B
    redraws of whole groups in which both scores are read on the same drawn rows (a paired cluster bootstrap).
    The draws are those of `cluster_bootstrap_auroc_ci` with the same seed, so the interval of b alone would be
    that function's interval of b.

    Returns a dict: `auroc_a`, `auroc_b`, `diff`, the interval `lo` and `hi` of the difference, `B`, `B_used`,
    `skipped`, `p_boot_vs_0` (twice the smaller share of redrawn differences on either side of zero, at most 1),
    `boot_sd` and `n_groups`."""
    y = _binary_labels(labels, "paired_cluster_bootstrap_auroc")
    a = _finite_scores(scores_a, len(y), "paired_cluster_bootstrap_auroc")
    b = _finite_scores(scores_b, len(y), "paired_cluster_bootstrap_auroc")
    if not (y == 1).any() or not (y == 0).any():
        raise ValueError("paired_cluster_bootstrap_auroc needs both labels among the rows")
    pooled, _, skipped = bootstrap_auroc_draws([a, b], y, groups, B=B, seed=seed)
    if len(pooled) == 0:
        raise ValueError("every bootstrap resample lacked a positive or a negative")
    d = pooled[:, 0] - pooled[:, 1]
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    auc_a = _auroc_rank_arrays(a[y == 1], a[y == 0])
    auc_b = _auroc_rank_arrays(b[y == 1], b[y == 0])
    return {"auroc_a": float(auc_a), "auroc_b": float(auc_b), "diff": float(auc_a - auc_b), "lo": float(lo),
            "hi": float(hi), "B": B, "B_used": int(len(d)), "skipped": skipped, "seed": seed, "alpha": alpha,
            "p_boot_vs_0": float(min(1.0, 2.0 * min((d <= 0).mean(), (d >= 0).mean()))),
            "boot_sd": float(d.std(ddof=1)) if len(d) > 1 else 0.0, "n_groups": int(_group_codes(groups)[0])}


def within_group_auroc(scores: Sequence[float], labels: Sequence[int], groups: Sequence) -> dict:
    """The AUROC over (positive, negative) pairs taken from one group only: P(score of a positive > score of a
    negative of the same group) + 0.5 P(tie), each group weighted by its number of such pairs. Anything constant
    within a group (a group's name, its failure rate, a leak of group labels) cannot move it. Returns a dict:
    `auroc` (None when no group holds both labels), `n_pairs` and `n_groups_used`."""
    y = _binary_labels(labels, "within_group_auroc")
    s = _finite_scores(scores, len(y), "within_group_auroc")
    n_groups, inv = _group_codes(groups)
    if len(inv) != len(y):
        raise ValueError("labels and groups must have equal length")
    order = np.argsort(inv, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(np.bincount(inv, minlength=n_groups))])
    total, pairs, used = 0.0, 0, 0
    for g in range(n_groups):
        rows = order[bounds[g]:bounds[g + 1]]
        yg = y[rows]
        n_pos = int(yg.sum())
        n_neg = len(yg) - n_pos
        if n_pos and n_neg:
            total += _auroc_rank_arrays(s[rows][yg == 1], s[rows][yg == 0]) * n_pos * n_neg
            pairs += n_pos * n_neg
            used += 1
    return {"auroc": (total / pairs) if pairs else None, "n_pairs": pairs, "n_groups_used": used}


def midranks(values: Sequence[float]) -> np.ndarray:
    """1-based ranks of the values, every block of equal values given the block's average rank (float64)."""
    v = np.asarray(list(values), dtype=np.float64)
    n = len(v)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    order = np.argsort(v, kind="mergesort")
    sv = v[order]
    new_block = np.empty(n, dtype=bool)
    new_block[:1] = True
    np.not_equal(sv[1:], sv[:-1], out=new_block[1:])
    starts = np.flatnonzero(new_block)
    ends = np.append(starts[1:] - 1, n - 1)
    block = np.cumsum(new_block) - 1
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = 0.5 * (starts[block] + ends[block]) + 1.0
    return ranks


def labels_digest(labels) -> str:
    """A sha256 of a list of 0/1 labels in row order: two lists have one digest exactly when they agree in every row."""
    return hashlib.sha256(bytes(int(v) for v in labels)).hexdigest()


def partition_digest(groups) -> str:
    """A sha256 of how a list of group ids divides the rows: each row by the position of its group's first row. Two
    lists have one digest exactly when they put the same rows together, whatever type the ids have."""
    first = {}
    codes = [first.setdefault(g, i) for i, g in enumerate(groups)]
    return hashlib.sha256(np.asarray(codes, dtype=np.int64).tobytes()).hexdigest()


def holm(pvalues: Sequence[float], alpha: float = 0.05):
    """Holm step-down: returns (adjusted p-values, reject flags) in the input order. A NaN p-value is refused:
    it sorts last and takes the adjusted value of the p-value before it, so it could be rejected."""
    p = np.asarray(list(pvalues), dtype=np.float64)
    if np.isnan(p).any():
        raise ValueError(f"holm: p-value {int(np.flatnonzero(np.isnan(p))[0])} is NaN; fix it upstream")
    m = len(p)
    if m == 0:
        return [], []
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    reject = [bool(a <= alpha) for a in adj]
    return [float(a) for a in adj], reject


def _betacf(a, b, x, eps=3e-16, max_iter=300):
    """The continued fraction of the incomplete beta function (modified Lentz), as in Numerical Recipes."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float, xc: float = None) -> float:
    """The regularized incomplete beta function I_x(a, b), 0 <= x <= 1. `xc` is 1 - x when the caller can give it
    without a subtraction (it matters when x is within rounding of 1)."""
    xc = 1.0 - x if xc is None else xc
    if x <= 0.0:
        return 0.0
    if xc <= 0.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(xc))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, xc) / b


def student_t_sf(t: float, df: float) -> float:
    """P(T > t) for Student's t with df degrees of freedom (df > 0): half of I_x(df / 2, 1 / 2) at
    x = df / (df + t^2) for t >= 0, and one minus that for t < 0."""
    t = float(t)
    if math.isinf(t):
        return 0.0 if t > 0 else 1.0
    tt = t * t
    half = 0.5 * betainc(0.5 * df, 0.5, df / (df + tt), tt / (df + tt))
    return half if t >= 0 else 1.0 - half


def student_t_ppf(q: float, df: float) -> float:
    """The t with P(T <= t) = q for Student's t with df degrees of freedom, 0 < q < 1, by bisection."""
    if not 0.0 < q < 1.0:
        raise ValueError(f"q must lie strictly between 0 and 1, got {q!r}")
    if q == 0.5:
        return 0.0
    if q < 0.5:
        return -student_t_ppf(1.0 - q, df)
    target = 1.0 - q                      # the upper tail wanted
    lo, hi = 0.0, 1.0
    while student_t_sf(hi, df) > target:
        lo, hi = hi, hi * 2.0
        if hi > 1e300:
            return hi
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if student_t_sf(mid, df) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


FLAT_SPREAD = 1e-12     # per-fold values no further apart than this are read as one value (see corrected_t); the
#                         floor reads redraws whose standard deviation is no larger than this the same way


def corrected_t(values: Sequence, alpha: float = 0.05):
    """A t reading of per-fold values (None entries left out) with Nadeau and Bengio's correction for folds that
    share training rows: the variance of the values is multiplied by (1/k + 1/(k - 1)), k the folds used, and read
    on k - 1 degrees of freedom. Returns None with fewer than two values, else a dict: `mean`, `se`, `df`, `k`,
    `interval` (mean -/+ the 1 - alpha/2 point of t times se), `p` (two-sided, for a mean of zero; None when the
    values are all zero) and `flat` (True when the values are all one value, which is read as a largest and a
    smallest no more than `FLAT_SPREAD` apart: AUROCs that are equal as fractions can have differences that are a
    last digit apart as floats. There is then no spread to read, `interval` and `p` say nothing, and
    `lexical_floor` and `compare` give no interval and no test)."""
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    k = len(v)
    if k < 2:
        return None
    mean = float(v.mean())
    se = float(np.sqrt(v.var(ddof=1) * (1.0 / k + 1.0 / (k - 1))))
    h = student_t_ppf(1.0 - alpha / 2.0, k - 1) * se
    p = float(2.0 * student_t_sf(abs(mean / se), k - 1)) if se > 0 else (0.0 if mean != 0 else None)
    return {"mean": mean, "se": se, "df": k - 1, "k": k, "interval": [mean - h, mean + h], "p": p,
            "flat": bool(v.max() - v.min() <= FLAT_SPREAD)}
