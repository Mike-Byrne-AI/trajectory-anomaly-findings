"""Compare your own model with the floor, on the same rows and the same folds.

    from lexical_floor import lexical_floor, compare
    floor = lexical_floor(texts, labels, groups)
    c = compare(my_scores, labels, groups, floor)
    print(c["verdict_line"])

The comparison is only fair when every one of your scores is a held-out prediction: for each row, a score
from a model trained without that row's fold, on the floor's grouped folds (`floor["folds"]`, or the file the
command writes with --folds-out). Scores from a model that saw a row's group in training carry memory of that
group, and the floor is not allowed that memory. Nothing in the scores can show whether this rule was kept.

What is compared:
* the mean of the per-fold AUROCs of the model and of the floor, and their difference, model minus floor;
* a 95% interval of that difference and a verdict, both from the per-fold differences read as a t statistic
  with Nadeau and Bengio's correction for folds that share training rows (`metrics.corrected_t`). The verdict
  names the model or the floor when the two-sided p value is under 0.05, and neither otherwise, so it names a
  side exactly when the interval leaves zero out. When the per-fold differences are all one value there is no
  spread between folds to test against: no interval and no test are given, and the verdict line says so;
* the within-group AUROC of both: pairs of one positive and one negative from the same group only. Anything
  constant within a group, a leak of test groups included, cannot move it;
* the two scores combined with nothing fitted: each turned into its rank within its fold (a share from 0 to
  1), the two shares averaged with equal weight, read against the floor the same way. No weight is fitted
  because a fitted combination would need held-out scores for its own training rows, and your scores for the
  other folds come from models that were trained on this fold.

What a verdict means. "Beats the floor" says the model beat this bag of n-grams on these rows, and no more: it
does not show that the model reads anything beyond the text. How often the verdict errs was measured on made-up
sets (`lexical-floor --self-check` prints the counts): MEASURED below, printed under every verdict, says how
often it named a winner where there was no difference and how often it named a small real one. Those counts
were taken at the default settings (five folds, a penalty chosen for each fold, p under 0.05) and the line says
so; it is the same line at any other setting, where the counts were not measured.

The note on leaks. When the verdict names the model and its lead inside groups is under half its lead on the
fold mean, a note says so: most of the lead then comes from something constant within a group. Three things
look like that, and the scores cannot tell them apart: a leak of the test groups' labels; a model that reads a
real property of the group; and an error in the floor's own scores that is the same for every row of a group,
which the model does not share. Text that names the group can give the floor such an error: the n-grams of a
name it has not seen overlap those of names it was trained on, where a model that reads whole words drops the
unseen name (NOTES.md has a measured case, with no leak in it). When no group holds both labels (one label for
every row of a group, as when a session's outcome is copied to its rows) the within-group AUROC is n/a and the
note cannot be made: a second note then says that the check did not run.

Not here: the pooled AUROC, all folds ranked together, and the paired redraws of whole groups that version
0.3.1 read its verdict from. In the checks that reading, taken at the penalty this version chooses, named a
winner far too often where there was no true difference (NOTES.md has the counts).
`metrics.paired_cluster_bootstrap_auroc` still computes that difference for whoever needs it.
"""
import numbers

import numpy as np

from lexical_floor.metrics import (_auroc_rank_arrays, _binary_labels, corrected_t, labels_digest, midranks,
                                   partition_digest, within_group_auroc)

FAIRNESS = ("fair only if every model score is a held-out prediction from a model trained without that row's "
            "fold, on these folds (--folds-out writes them)")
LEAK_SHARE = 0.5             # the note prints when the lead inside groups is under this share of the headline lead
MEASURED = ("measured on made-up sets, 200 of each kind, at the default settings (5 folds, a penalty chosen for each "
            "fold, p under 0.05; lexical-floor --self-check prints the counts): with no true difference this verdict "
            "named a winner in at most 17 of 200 sets; it named a true edge of 0.03 in 12 to 22 of 200 sets of 600 "
            "and 1,500 rows")


def who(name):
    """How a sentence names the compared model: "the model" for the default name, any other name bare."""
    return "the model" if name == "model" else str(name)


def _check_groups(groups, floor):
    """The groups must be the floor's: as many distinct ones, and each inside one of the floor's folds."""
    fold_of = {}
    for g, f in zip(groups, floor["folds"]):
        if fold_of.setdefault(g, f) != f:
            raise ValueError(f"compare: group {g!r} has rows in folds {fold_of[g]} and {f} of the floor; these groups "
                             f"are not the ones the floor was computed on (it keeps every group in one fold)")
    n_groups = floor.get("n_groups", len(fold_of))
    if len(fold_of) != n_groups:
        raise ValueError(f"compare: these groups are not the ones the floor was computed on ({len(fold_of)} distinct "
                         f"groups here, {n_groups} in the floor)")


def within_fold_ranks(scores, folds):
    """Every score's rank within its own fold as a share in (0, 1]: midrank divided by the fold's row count."""
    s = np.asarray(scores, dtype=np.float64)
    fa = np.asarray(folds, dtype=np.int64)
    out = np.empty(len(s), dtype=np.float64)
    for f in np.unique(fa):
        m = fa == f
        out[m] = midranks(s[m]) / m.sum()
    return out


def _per_fold(s, y, fa, fold_ids):
    out = []
    for f in fold_ids:
        m = fa == f
        ym = y[m]
        out.append(float(_auroc_rank_arrays(s[m][ym == 1], s[m][ym == 0])) if len(ym) and ym.min() != ym.max()
                   else None)
    return out


def _scores_array(values, n):
    """One finite float per row; a string, a bool, None, NaN or infinity is refused by row."""
    if isinstance(values, np.ndarray):
        if values.dtype.kind not in "iuf" or values.ndim != 1:
            raise ValueError(f"compare: model scores must be a 1-d array of numbers, got {values.dtype} {values.shape}")
        s = values.astype(np.float64)
    else:
        values = list(values)
        for i, v in enumerate(values):
            if isinstance(v, (str, bytes, bool, np.bool_)) or v is None or np.ndim(v) != 0:
                raise ValueError(f"compare: model score at row {i} is {v!r}; every score must be a finite number")
        try:
            s = np.asarray(values, dtype=np.float64)
        except OverflowError:                            # an integer past a float's range
            raise ValueError("compare: a model score is an integer too large for a float; every score must be a "
                             "finite number") from None
    if len(s) != n:
        raise ValueError(f"compare: give one model score per row ({n} rows), got {len(s)}")
    bad = np.flatnonzero(~np.isfinite(s))
    if len(bad):
        raise ValueError(f"compare: model score at row {int(bad[0])} is {s[bad[0]]}; every score must be a "
                         f"finite number")
    return s


def _read(scores, y, fa, fold_ids):
    """(per-fold AUROCs, their mean over the folds that hold both labels)."""
    per = _per_fold(scores, y, fa, fold_ids)
    valid = [a for a in per if a is not None]
    return per, (float(np.mean(valid)) if valid else None)


def _difference(a_fold, b_fold, alpha):
    """The corrected t reading of the per-fold differences a - b: (difference of the fold means, interval, p,
    folds used). The interval and p are None with fewer than two folds that hold both labels, and when the
    differences are all one value: the folds then show no spread to test against."""
    diffs = [a - b for a, b in zip(a_fold, b_fold) if a is not None and b is not None]
    if not diffs:
        return None, None, None, 0
    t = corrected_t(diffs, alpha)
    if t is None:
        return float(diffs[0]), None, None, 1
    if t["flat"]:
        return t["mean"], None, None, t["k"]
    return t["mean"], list(t["interval"]), t["p"], t["k"]


def compare(model_scores, labels, groups, floor, name="model", alpha=0.05):
    """Your model's held-out scores against the floor of the same rows. `floor` is the dict `lexical_floor`
    returned for these rows, in this order (its `scores` and `folds` are used); `labels` and `groups` are the
    ones it was given. `alpha` lies strictly between 0 and 1: the verdict names a side when the two-sided p value
    of the per-fold differences is under it, and the intervals are 1 - alpha ones (0.05 is the level the verdict's
    error rates were measured at). Higher scores must mean label 1, as for the floor. Returns a dict; its
    `verdict` is "model", "floor" or "neither" and `verdict_line` says it in words. See the module notes."""
    if isinstance(alpha, bool) or not isinstance(alpha, numbers.Real) or not 0 < alpha < 1:
        raise ValueError(f"compare: alpha must lie strictly between 0 and 1 (0.05 gives 95% intervals), got {alpha!r}")
    y = _binary_labels(labels, "compare")
    n = len(y)
    if not isinstance(floor, dict) or "folds" not in floor or "scores" not in floor:
        raise ValueError("compare: `floor` must be the dict lexical_floor returned (it needs its scores and folds)")
    f_scores = np.asarray(floor["scores"], dtype=np.float64)
    fa = np.asarray(floor["folds"], dtype=np.int64)
    groups = list(groups)
    if not (len(f_scores) == len(fa) == n == len(groups)):
        raise ValueError(f"compare: the floor covers {len(f_scores)} rows, the labels {n}, the groups {len(groups)}; "
                         f"give the rows the floor was computed on, in the same order")
    if int(y.sum()) != floor.get("n_pos", int(y.sum())):
        raise ValueError("compare: these labels are not the ones the floor was computed on")
    _check_groups(groups, floor)
    for key, digest, what in (("labels_sha256", labels_digest(y), "labels"),
                              ("groups_sha256", partition_digest(groups), "groups")):
        if floor.get(key) not in (None, digest):         # a floor made before the digests existed carries none
            raise ValueError(f"compare: these {what} differ, in some row, from the ones the floor was computed on; "
                             f"give both calls the same lists, in the same order")
    m_scores = _scores_array(model_scores, n)
    fold_ids = np.unique(fa)

    m_fold, m_mean = _read(m_scores, y, fa, fold_ids)
    f_fold, f_mean = _read(f_scores, y, fa, fold_ids)
    diff, interval, p, used = _difference(m_fold, f_fold, alpha)
    both = 0.5 * (within_fold_ranks(m_scores, fa) + within_fold_ranks(f_scores, fa))
    b_fold, b_mean = _read(both, y, fa, fold_ids)
    b_diff, b_interval, b_p, _ = _difference(b_fold, f_fold, alpha)
    wg_m, wg_f = within_group_auroc(m_scores, y, groups), within_group_auroc(f_scores, y, groups)

    verdict = "neither" if p is None or not p < alpha else ("model" if diff > 0 else "floor")
    m = who(name)
    how = "" if p is None else f" (a t test on the differences of the {used} folds, p = {p:.3f})"
    if p is None:
        verdict_line = (f"verdict: no test. Fewer than two folds hold both labels, so these rows cannot tell {m} and "
                        f"the floor apart" if used < 2 else
                        f"verdict: these rows do not show a difference between {m} and the floor (the two read the "
                        f"same in every fold)" if diff == 0 else
                        f"verdict: no test. The difference is the same value in each of the {used} folds "
                        f"({diff:+.4f}), so the folds show no spread to test it against")
    else:
        verdict_line = {"model": f"verdict: {m} beats the floor on these rows{how}",
                        "floor": f"verdict: the floor beats {m} on these rows{how}",
                        "neither": f"verdict: these rows do not show a difference between {m} and the floor{how}"}[verdict]
    notes = []
    if verdict == "model":
        notes.append(f"note: {m} beat this bag of n-grams on these rows. That does not show it reads anything "
                     f"beyond the text.")
    if verdict == "model" and wg_m["auroc"] is not None and wg_f["auroc"] is not None and \
            (wg_m["auroc"] - wg_f["auroc"]) < LEAK_SHARE * diff:
        notes.append(f"note: inside groups {m} leads by {wg_m['auroc'] - wg_f['auroc']:+.4f} ({wg_m['auroc']:.4f} "
                     f"against the floor's {wg_f['auroc']:.4f}), under half its lead on the fold mean ({diff:+.4f}). "
                     f"Most of the lead rests on something constant within a group: the test groups' labels "
                     f"reaching {m}, a real property of the group, or an error in the floor's scores that is the "
                     f"same for every row of a group (text that names the group can cause one). The scores cannot "
                     f"tell which.")
    if verdict == "model" and (wg_m["auroc"] is None or wg_f["auroc"] is None):
        notes.append(f"note: no group holds both labels, so the lead inside groups could not be read. A lead that "
                     f"rests on something constant within a group, the test groups' labels reaching {m} included, "
                     f"would not be marked here.")
    return {"name": name, "n_rows": n, "alpha": alpha, "fairness": FAIRNESS, "folds_used": used,
            "model": {"fold_mean_auroc": m_mean, "per_fold": m_fold, "within_group_auroc": wg_m["auroc"]},
            "floor": {"fold_mean_auroc": f_mean, "per_fold": f_fold, "within_group_auroc": wg_f["auroc"]},
            "difference": {"fold_mean": diff, "interval_95": interval, "p": p},
            "combined": {"fold_mean_auroc": b_mean, "minus_floor": b_diff, "interval_95": b_interval, "p": b_p},
            "within_group_pairs": wg_f["n_pairs"], "verdict": verdict, "verdict_line": verdict_line, "notes": notes,
            "measured": MEASURED}


def _f(v, fmt=".4f"):
    return "n/a" if v is None else format(v, fmt)


def compare_lines(c):
    """The printed block of a `compare` result, as a list of lines. A difference of two AUROCs lies between -1
    and +1, and on few folds its t interval can run past that: the printed interval is cut there, as the floor's
    own line cuts its interval at zero and one. The result keeps the interval as computed."""
    m, f, d, cb = c["model"], c["floor"], c["difference"], c["combined"]
    pairs = ", ".join(f"{_f(a, '.3f')}/{_f(b, '.3f')}" for a, b in zip(m["per_fold"], f["per_fold"]))
    width = max(len(c["name"]), 6)
    head = f"{c['name']} - floor"
    dw = max(len(head), 7)
    level = f"{100 * (1 - c['alpha']):g}%"

    def row(label, a, b, diff=None, iv=None):
        out = f"{label:27s} {_f(a):>{width}s}   {_f(b):>{width}s}"
        if diff is not None:
            out += f"   {diff:+.4f}".ljust(dw + 3) + ("" if iv is None else
                                                      f"   {max(-1.0, iv[0]):+.4f} to {min(1.0, iv[1]):+.4f}")
        return out

    wg = (None if m["within_group_auroc"] is None or f["within_group_auroc"] is None
          else m["within_group_auroc"] - f["within_group_auroc"])
    lines = [f"compare: {c['name']} against the floor, same rows, same folds",
             f"  {c['fairness']}",
             f"{'':27s} {c['name']:>{width}s}   {'floor':>{width}s}   {head:{dw}s}   {level} interval (t over the folds)",
             row("fold mean AUROC", m["fold_mean_auroc"], f["fold_mean_auroc"], d["fold_mean"], d["interval_95"]),
             f"{'per fold (' + c['name'] + '/floor)':27s} {pairs}",
             row("within-group AUROC", m["within_group_auroc"], f["within_group_auroc"], wg) +
             "   (pairs from one group only: blind to anything constant within a group)",
             row("both combined", cb["fold_mean_auroc"], f["fold_mean_auroc"], cb["minus_floor"], cb["interval_95"]),
             f"{'':28s}(each score ranked within its fold, the two ranks averaged, nothing fitted)",
             c["verdict_line"], *c["notes"],
             f"  {c['measured']}"]
    return lines
