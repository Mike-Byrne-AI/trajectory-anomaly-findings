"""lexical_floor.metrics: AUROC, its rank form, the group bootstrap, Hanley-McNeil, Wilson and Holm."""

import pytest

from lexical_floor.metrics import auroc


def test_perfect_separation():
    """Pos all higher than neg → AUROC 1.0."""
    assert auroc([5, 6, 7], [1, 2, 3]) == 1.0


def test_perfect_inversion():
    """Pos all lower than neg → AUROC 0.0."""
    assert auroc([1, 2, 3], [5, 6, 7]) == 0.0


def test_random_overlap():
    """Equal distributions → AUROC 0.5."""
    assert auroc([1, 2, 3], [1, 2, 3]) == 0.5


def test_partial_separation():
    # 3 pos vs 3 neg, 9 pairs total. pos: [3,4,5], neg: [1,4,6]
    # pos[0]=3 vs neg: >1, <4, <6 -> 1 win
    # pos[1]=4 vs neg: >1, =4 (tie), <6 -> 1 win + 0.5
    # pos[2]=5 vs neg: >1, >4, <6 -> 2 wins
    # Total: 4 wins + 0.5 ties = 4.5/9 = 0.5
    assert auroc([3, 4, 5], [1, 4, 6]) == 0.5


def test_empty_raises():
    with pytest.raises(ValueError):
        auroc([], [1, 2])
    with pytest.raises(ValueError):
        auroc([1, 2], [])


def test_nonfinite_raises():
    """NaN/inf scores raise loudly instead of silently scoring ~0.5.

    Before the guard, auroc([nan, 1.0], [0.5]) returned 0.5 (NaN fails every
    comparison and counted as non-separating): a manufactured false floor.
    """
    nan = float("nan")
    with pytest.raises(ValueError):
        auroc([nan, 1.0], [0.5])
    with pytest.raises(ValueError):
        auroc([1.0, 2.0], [nan])
    with pytest.raises(ValueError):
        auroc([float("inf")], [1.0])


def test_finite_inputs_unchanged():
    """Anti-regression: the guard does not move any finite-input number."""
    assert auroc([5, 6, 7], [1, 2, 3]) == 1.0
    assert auroc([1, 2, 3], [5, 6, 7]) == 0.0
    assert auroc([1, 2, 3], [1, 2, 3]) == 0.5
    assert auroc([3, 4, 5], [1, 4, 6]) == 0.5


# ---------------------------------------------------------------- the large-set functions


def test_auroc_rank_matches_pairwise_auroc_including_ties():
    import random

    from lexical_floor.metrics import auroc_rank

    rng = random.Random(3)
    for _ in range(50):
        pos = [rng.choice([0.1, 0.2, 0.5, 0.9, 1.0, 2.0]) for _ in range(rng.randint(1, 9))]
        neg = [rng.choice([0.0, 0.1, 0.5, 0.9, 1.5]) for _ in range(rng.randint(1, 9))]
        assert abs(auroc_rank(pos, neg) - auroc(pos, neg)) < 1e-12
    assert auroc_rank([5, 6, 7], [1, 2, 3]) == 1.0 and auroc_rank([1, 2, 3], [5, 6, 7]) == 0.0
    assert auroc_rank([1, 2, 3], [1, 2, 3]) == 0.5
    with pytest.raises(ValueError):
        auroc_rank([], [1.0])
    with pytest.raises(ValueError):
        auroc_rank([float("nan")], [1.0])


def test_hanley_mcneil_se_known_values():
    from lexical_floor.metrics import hanley_mcneil_se

    # at AUROC 0.5 the formula reduces to sqrt((0.25 + (n_pos-1)/12 + (n_neg-1)/12) / (n_pos*n_neg))
    se = hanley_mcneil_se(0.5, 200, 20000)
    assert abs(se - ((0.25 + 199 / 12 + 19999 / 12) / (200 * 20000)) ** 0.5) < 1e-12
    assert hanley_mcneil_se(0.5, 100, 100) > hanley_mcneil_se(0.5, 1000, 1000)
    assert hanley_mcneil_se(1.0, 10, 10) == 0.0
    with pytest.raises(ValueError):
        hanley_mcneil_se(0.5, 0, 10)


def test_wilson_interval_properties():
    from lexical_floor.metrics import wilson_interval

    lo, hi = wilson_interval(50, 100)
    assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3
    assert wilson_interval(0, 10)[0] == 0.0 and abs(wilson_interval(10, 10)[1] - 1.0) < 1e-12
    lo2, hi2 = wilson_interval(500, 1000)
    assert hi2 - lo2 < hi - lo
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_cluster_bootstrap_ci_contains_point_and_is_seeded():
    import random

    from lexical_floor.metrics import cluster_bootstrap_auroc_ci

    rng = random.Random(0)
    scores, labels, groups = [], [], []
    for g in range(40):
        for _ in range(10):
            lab = 1 if rng.random() < 0.2 else 0
            scores.append(rng.gauss(1.0 if lab else 0.0, 1.0))
            labels.append(lab)
            groups.append(f"s{g}")
    a = cluster_bootstrap_auroc_ci(scores, labels, groups, B=200, seed=1)
    b = cluster_bootstrap_auroc_ci(scores, labels, groups, B=200, seed=1)
    c = cluster_bootstrap_auroc_ci(scores, labels, groups, B=200, seed=2)
    assert a == b and a["lo"] != c["lo"]
    assert a["lo"] <= a["auroc"] <= a["hi"] and a["lo"] > 0.5 and a["B_used"] + a["skipped"] == 200
    assert a["n_groups"] == 40 and 0.0 <= a["p_boot_vs_0.5"] <= 1.0
    # a chance-level detector straddles 0.5
    flat = cluster_bootstrap_auroc_ci([0.0] * 400, labels, groups, B=50, seed=0)
    assert flat["auroc"] == 0.5 and flat["lo"] <= 0.5 <= flat["hi"]


def test_holm_step_down():
    from lexical_floor.metrics import holm

    adj, rej = holm([0.01, 0.04, 0.03], alpha=0.05)
    assert adj == [0.03, 0.06, 0.06] and rej == [True, False, False]
    adj2, rej2 = holm([0.001, 0.002, 0.5])
    assert rej2 == [True, True, False] and adj2[2] == 0.5
    assert holm([]) == ([], [])


# ---------------------------------------------------------------- the vectorised versions equal the earlier loops


def _old_auroc_rank_arrays(pos, neg):
    """The earlier implementation, verbatim: a Python loop over tie blocks."""
    import numpy as np
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    sorted_v = allv[order]
    ranks = np.empty(len(allv), dtype=np.float64)
    i = 0
    n = len(sorted_v)
    while i < n:
        j = i
        while j + 1 < n and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    r_pos = ranks[:len(pos)].sum()
    n_pos, n_neg = len(pos), len(neg)
    return float((r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _old_cluster_bootstrap(scores, labels, groups, B=1000, seed=0, alpha=0.05):
    """The earlier per-group setup and draw loop, verbatim (string or number groups only)."""
    import numpy as np
    s = np.asarray(list(scores), dtype=np.float64)
    y = np.asarray(list(labels), dtype=np.int64)
    g = np.asarray(list(groups))
    uniq, inv = np.unique(g, return_inverse=True)
    rows_by_group = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    vals, skipped = [], 0
    for _ in range(B):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([rows_by_group[i] for i in pick])
        yy = y[idx]
        if yy.min() == yy.max():
            skipped += 1
            continue
        vals.append(_old_auroc_rank_arrays(s[idx][yy == 1], s[idx][yy == 0]))
    arr = np.asarray(vals, dtype=np.float64)
    lo, hi = np.quantile(arr, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi), skipped, arr


def test_auroc_rank_equals_the_earlier_loop_exactly_on_tied_data():
    import numpy as np

    from lexical_floor.metrics import _auroc_rank_arrays, auroc_rank

    rng = np.random.default_rng(11)
    for trial in range(300):
        n_pos, n_neg = int(rng.integers(1, 60)), int(rng.integers(1, 60))
        levels = int(rng.integers(1, 8))                          # few distinct values: many ties
        pos = rng.integers(0, levels, n_pos).astype(np.float64) / max(1, levels - 1)
        neg = rng.integers(0, levels, n_neg).astype(np.float64) / max(1, levels - 1)
        if trial % 3 == 0:
            pos, neg = pos + rng.normal(0, 1e-3, n_pos) * (rng.random(n_pos) < 0.5), neg
        assert _auroc_rank_arrays(pos, neg) == _old_auroc_rank_arrays(pos, neg)
        assert abs(auroc_rank(pos, neg) - auroc(pos, neg)) < 1e-12
    assert auroc_rank([0.0, -0.0], [0.0]) == 0.5                 # -0.0 and 0.0 are one tie block


def test_cluster_bootstrap_equals_the_earlier_loop_exactly():
    import random

    import numpy as np

    from lexical_floor.metrics import cluster_bootstrap_auroc_ci

    rng = random.Random(4)
    scores, labels, groups = [], [], []
    for g in range(60):
        for _ in range(rng.randint(1, 15)):
            lab = int(rng.random() < 0.25)
            scores.append(round(rng.gauss(0.6 if lab else 0.0, 1.0), 1))        # rounded: ties inside redraws
            labels.append(lab)
            groups.append(f"task-{g:03d}")
    order = list(range(len(scores)))
    rng.shuffle(order)                                            # groups interleaved, not contiguous
    scores, labels, groups = ([v[i] for i in order] for v in (scores, labels, groups))
    new = cluster_bootstrap_auroc_ci(scores, labels, groups, B=300, seed=7)
    lo, hi, skipped, arr = _old_cluster_bootstrap(scores, labels, groups, B=300, seed=7)
    assert (new["lo"], new["hi"], new["skipped"]) == (lo, hi, skipped)
    assert new["boot_sd"] == float(arr.std(ddof=1))
    ints = cluster_bootstrap_auroc_ci(scores, labels, [int(g[5:]) for g in groups], B=300, seed=7)
    assert ints["n_groups"] == 60 and ints["B_used"] + ints["skipped"] == 300
    assert np.isfinite([ints["lo"], ints["hi"]]).all()


def test_cluster_bootstrap_accepts_tuple_and_ragged_group_ids():
    import random

    from lexical_floor.metrics import cluster_bootstrap_auroc_ci

    rng = random.Random(1)
    scores = [rng.random() for _ in range(200)]
    labels = [int(rng.random() < 0.3) for _ in range(200)]
    pairs = [("session", i // 10) for i in range(200)]
    a = cluster_bootstrap_auroc_ci(scores, labels, pairs, B=100, seed=0)
    b = cluster_bootstrap_auroc_ci(scores, labels, [f"session-{i // 10}" for i in range(200)], B=100, seed=0)
    assert a["n_groups"] == b["n_groups"] == 20 and a["auroc"] == b["auroc"]
    ragged = [("a",) if i % 20 < 10 else ("b", i // 20) for i in range(200)]
    c = cluster_bootstrap_auroc_ci(scores, labels, ragged, B=50, seed=0)
    assert c["n_groups"] == 11
    with pytest.raises(ValueError, match="equal length"):
        cluster_bootstrap_auroc_ci(scores, labels, pairs[:-1], B=10)


# ---------------------------------------------------------------- refusals and group identity (adversarial review)


def test_cluster_bootstrap_refuses_labels_other_than_0_and_1_by_name():
    """-1/+1 labels gave NaN, a 2 was silently dropped from both classes, 0.7 was cast to 0."""
    import random

    from lexical_floor.metrics import cluster_bootstrap_auroc_ci

    rng = random.Random(0)
    scores = [rng.random() for _ in range(40)]
    groups = [f"g{i // 4}" for i in range(40)]
    labels = [i % 2 for i in range(40)]
    for bad, shown in ((-1, "-1"), (2, "2"), (0.7, "0.7"), (float("nan"), "nan"), (None, "None"), ("1", "'1'")):
        with pytest.raises(ValueError, match=rf"label must be 0 or 1.*found {shown} at row 3"):
            cluster_bootstrap_auroc_ci(scores, labels[:3] + [bad] + labels[4:], groups, B=20)
    with pytest.raises(ValueError, match="found -1 at row 0"):
        cluster_bootstrap_auroc_ci(scores, [1 if y else -1 for y in labels], groups, B=20)
    as_int = cluster_bootstrap_auroc_ci(scores, labels, groups, B=50, seed=3)
    assert cluster_bootstrap_auroc_ci(scores, [bool(y) for y in labels], groups, B=50, seed=3) == as_int
    assert cluster_bootstrap_auroc_ci(scores, [float(y) for y in labels], groups, B=50, seed=3) == as_int


def test_holm_refuses_a_nan_p_value():
    """A NaN sorted first and was rejected at any alpha."""
    from lexical_floor.metrics import holm

    with pytest.raises(ValueError, match="p-value 1 is NaN"):
        holm([0.01, float("nan"), 0.5])


def test_the_bootstrap_tells_groups_apart_exactly_as_the_folds_do():
    """numpy merged 1 with "1", stripped a trailing NUL and merged NaN objects; the folds (a dict) did not, so the
    bootstrap redrew units the folds had kept apart."""
    import collections

    import numpy as np

    from lexical_floor.grouped_folds import grouped_kfold
    from lexical_floor.metrics import _group_codes, cluster_bootstrap_auroc_ci

    nan_a, nan_b = float("nan"), float("nan")
    cases = {"int and str": [1, "1"], "trailing NUL": ["a", "a\x00"], "two NaN objects": [nan_a, nan_b],
             "equal numbers": [1, 1.0, True]}
    for name, ids in cases.items():
        groups = [ids[i % len(ids)] for i in range(12 * len(ids))]
        n, codes = _group_codes(groups)
        assert n == len(collections.Counter(groups)), name
        folds = grouped_kfold(groups, 2, 0) if n >= 2 else [0] * len(groups)
        for c in range(n):                               # each bootstrap unit lies inside one fold, and back
            assert len({folds[i] for i in np.flatnonzero(codes == c)}) == 1, name
        for g in collections.Counter(groups):
            assert len({codes[i] for i, x in enumerate(groups) if x is g or x == g}) == 1, name
    assert _group_codes([1, "1"])[0] == 2 and _group_codes(["a", "a\x00"])[0] == 2
    assert _group_codes([nan_a, nan_b, nan_a])[0] == 2 and _group_codes([1, 1.0, True])[0] == 1
    labels = [i % 2 for i in range(24)]
    scores = [0.1 * i for i in range(24)]
    r = cluster_bootstrap_auroc_ci(scores, labels, [1 if i < 12 else "1" for i in range(24)], B=20)
    assert r["n_groups"] == 2


# ---------------------------------------------------------------- redraws read once per score; paired; within groups


def test_the_one_sort_reader_gives_the_drawn_rows_auroc_exactly():
    import numpy as np

    from lexical_floor.metrics import _DrawAUROC, _auroc_rank_arrays
    rng = np.random.default_rng(3)
    for trial in range(200):
        n = int(rng.integers(2, 80))
        s = np.round(rng.normal(size=n), int(rng.integers(0, 3)))          # ties
        y = (rng.random(n) < rng.uniform(0.1, 0.9)).astype(np.int64)
        idx = rng.integers(0, n, size=int(rng.integers(1, 2 * n)))
        got = _DrawAUROC(s, y)(np.bincount(idx, minlength=n))
        yy = y[idx]
        if yy.min() == yy.max():
            assert got is None
        else:
            assert got == _auroc_rank_arrays(s[idx][yy == 1], s[idx][yy == 0])


def test_paired_draws_reproduce_each_scores_own_interval_and_pair_them():
    import numpy as np

    from lexical_floor.metrics import bootstrap_auroc_draws, cluster_bootstrap_auroc_ci, paired_cluster_bootstrap_auroc
    rng = np.random.default_rng(4)
    n = 400
    groups = [f"g{i % 37}" for i in range(n)]
    y = (rng.random(n) < 0.3).astype(int)
    a = y + rng.normal(size=n)
    b = y * 0.3 + rng.normal(size=n)
    folds = [i % 3 for i in range(n)]
    pooled, fold_mean, skipped = bootstrap_auroc_draws([a, b], y, groups, B=300, seed=2, folds=folds)
    for j, s in enumerate((a, b)):
        alone = cluster_bootstrap_auroc_ci(s, y, groups, B=300, seed=2)
        assert [float(v) for v in np.quantile(pooled[:, j], [0.025, 0.975])] == [alone["lo"], alone["hi"]]
        assert skipped == alone["skipped"]
    assert fold_mean.shape == pooled.shape and np.isfinite(fold_mean).all()
    p = paired_cluster_bootstrap_auroc(a, b, y, groups, B=300, seed=2)
    assert p["lo"] > 0 and p["diff"] == p["auroc_a"] - p["auroc_b"] and p["p_boot_vs_0"] < 0.05
    same = paired_cluster_bootstrap_auroc(a, a, y, groups, B=50, seed=2)
    assert (same["diff"], same["lo"], same["hi"]) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="finite"):
        paired_cluster_bootstrap_auroc(a, np.r_[b[:-1], np.nan], y, groups)


def test_within_group_auroc_counts_only_pairs_inside_a_group():
    import numpy as np

    from lexical_floor.metrics import within_group_auroc
    rng = np.random.default_rng(5)
    s = np.round(rng.normal(size=90), 1)
    y = (rng.random(90) < 0.4).astype(int)
    g = [i % 7 for i in range(90)]
    num = den = 0.0
    for i in range(90):
        for j in range(90):
            if g[i] == g[j] and y[i] == 1 and y[j] == 0:
                num += (s[i] > s[j]) + 0.5 * (s[i] == s[j])
                den += 1
    r = within_group_auroc(s, y, g)
    assert r["auroc"] == pytest.approx(num / den, abs=1e-12) and r["n_pairs"] == den
    assert within_group_auroc([float(x) for x in g], y, g)["auroc"] == 0.5     # constant within every group
    assert within_group_auroc([0.0, 1.0], [0, 1], ["a", "b"])["auroc"] is None


def test_midranks_average_tied_blocks():
    from lexical_floor.metrics import midranks
    assert midranks([3.0, 1.0, 3.0, 2.0]).tolist() == [3.5, 1.0, 3.5, 2.0]
    assert midranks([]).tolist() == []


# ---- the t distribution and the corrected t reading (version 0.4.0) ----

def test_student_t_matches_its_closed_forms_and_known_points():
    import math

    from lexical_floor.metrics import student_t_ppf, student_t_sf
    for t in (0.0, 1e-8, 0.3, 1.0, 2.5, 12.7, 1e4, -0.7, -40.0):
        assert student_t_sf(t, 1) == pytest.approx(0.5 - math.atan(t) / math.pi, abs=1e-15)          # Cauchy
        assert student_t_sf(t, 2) == pytest.approx(0.5 - t / (2 * math.sqrt(2 + t * t)), abs=1e-15)
    assert student_t_ppf(0.975, 1) == pytest.approx(math.tan(math.pi * 0.475), rel=1e-12)
    assert student_t_ppf(0.975, 2) == pytest.approx(0.95 / math.sqrt(2 * 0.975 * 0.025), rel=1e-12)
    for df, t in {3: 3.1824463052837078, 4: 2.7764451051977934, 9: 2.262157162798205}.items():      # scipy 1.18's
        assert student_t_ppf(0.975, df) == pytest.approx(t, rel=1e-12)
        assert 2 * student_t_sf(t, df) == pytest.approx(0.05, rel=1e-11)
    assert student_t_ppf(0.5, 7) == 0.0
    assert student_t_ppf(0.025, 4) == -student_t_ppf(0.975, 4)
    assert student_t_sf(float("inf"), 3) == 0.0 and student_t_sf(float("-inf"), 3) == 1.0
    assert student_t_sf(30.0, 1000) == pytest.approx(7.687343722021547e-142, rel=1e-9)                # a far tail
    for q in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError):
            student_t_ppf(q, 3)


def test_student_t_agrees_with_scipy_where_scipy_is_installed():
    st = pytest.importorskip("scipy.stats")
    from lexical_floor.metrics import student_t_ppf, student_t_sf
    for df in (1, 2, 3, 4, 7, 19, 100, 2.5):
        for t in (1e-3, 0.5, 1.0, 2.0, 2.776, 5.0, 12.7, 100.0, -2.0):
            assert student_t_sf(t, df) == pytest.approx(float(st.t.sf(t, df)), rel=1e-10)
        for q in (0.9, 0.95, 0.975, 0.995, 0.6, 0.001):
            assert student_t_ppf(q, df) == pytest.approx(float(st.t.ppf(q, df)), rel=1e-10)


def test_corrected_t_is_the_plain_t_with_a_wider_standard_error():
    import numpy as np

    from lexical_floor.metrics import corrected_t, student_t_ppf, student_t_sf
    v = [0.01, 0.03, -0.005, None, 0.02, 0.015]                  # None: a fold that lacks a label, left out
    r = corrected_t(v)
    kept = np.array([x for x in v if x is not None])
    plain_se = kept.std(ddof=1) / np.sqrt(5)
    assert r["k"] == 5 and r["df"] == 4 and r["mean"] == pytest.approx(0.014)
    assert r["se"] == pytest.approx(1.5 * plain_se)              # sqrt(1 + k / (k - 1)) = 1.5 at five folds
    h = student_t_ppf(0.975, 4) * r["se"]
    assert r["interval"] == pytest.approx([0.014 - h, 0.014 + h])
    assert r["p"] == pytest.approx(2 * student_t_sf(0.014 / r["se"], 4))
    assert (r["p"] < 0.05) == (r["interval"][0] > 0 or r["interval"][1] < 0)
    wide = corrected_t(v, alpha=0.01)["interval"]
    assert wide[0] < r["interval"][0] and wide[1] > r["interval"][1]


def test_corrected_t_edge_cases():
    from lexical_floor.metrics import corrected_t
    assert corrected_t([0.5]) is None and corrected_t([None, 0.2, None]) is None and corrected_t([]) is None
    same = corrected_t([0.5, 0.5, 0.5])                           # values a float holds exactly: the variance is 0
    assert same["se"] == 0.0 and same["p"] == 0.0 and same["interval"] == [0.5, 0.5]
    assert corrected_t([0.0, 0.0])["p"] is None                  # nothing differs: no test
    assert same["flat"] and corrected_t([0.0, 0.0])["flat"] and not corrected_t([0.5, 0.6, 0.5])["flat"]
    assert corrected_t([0.1] * 5)["flat"] and corrected_t([0.3] * 7)["flat"]
    odd = corrected_t([0.7] * 3)                                 # equal values whose variance a float holds as not 0
    assert odd["se"] > 0 and odd["flat"]
    assert 0.7 - 0.3 != 0.9 - 0.5                                # 0.4 both, and two floats a last digit apart
    assert corrected_t([0.7 - 0.3, 0.9 - 0.5, 0.9 - 0.5])["flat"]
    assert not corrected_t([0.5, 0.5, 0.5 + 1e-9])["flat"]       # further apart than FLAT_SPREAD: a spread
