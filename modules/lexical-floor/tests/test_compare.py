"""lexical_floor.compare: a model's held-out scores against the floor, on synthetic rows where the truth is known."""
import random
import re

import numpy as np
import pytest

from lexical_floor import compare, compare_lines, lexical_floor, within_fold_ranks
from lexical_floor.comparison import LEAK_SHARE, MEASURED
from lexical_floor.metrics import auroc_rank, corrected_t, student_t_ppf

SMALL = {"dim": 1 << 14}                 # the tool's defaults: the penalty chosen for each fold


def _rows(seed=0, n_groups=60, per=12):
    """A text signal ('missing' fails more), a hidden cause no text shows, and group base rates that differ (so a
    model that memorises the test groups' labels looks good)."""
    rng = random.Random(seed)
    texts, labels, groups, hidden = [], [], [], []
    for g in range(n_groups):
        name = "grp_" + "".join(rng.choice("abcdefghij") for _ in range(6))
        base = 0.05 if g % 2 else 0.5
        for _ in range(per):
            risky = rng.random() < 0.3
            h = rng.random() < 0.3
            p = min(0.95, base + (0.35 if risky else 0.0) + (0.4 if h else 0.0))
            texts.append(f"cat {name}/{'missing' if risky else 'src'}/{rng.choice(['a', 'b', 'c'])}.py")
            labels.append(int(rng.random() < p))
            groups.append(name)
            hidden.append(int(h))
    return texts, labels, groups, hidden


@pytest.fixture(scope="module")
def case():
    texts, labels, groups, hidden = _rows()
    return texts, labels, groups, hidden, lexical_floor(texts, labels, groups, SMALL, control=False)


def _made(seed=0, n_folds=5, per=40):
    """Rows built by hand, no fit: labels alternate, four groups of ten rows a fold; a sharp score that ranks nearly
    every fold perfectly and a blunt one near one half. Returns (labels, groups, a floor dict holding `scores` and
    `folds` only, sharp, blunt)."""
    rng = np.random.default_rng(seed)
    n = n_folds * per
    labels = [i % 2 for i in range(n)]
    folds = [i // per for i in range(n)]
    groups = [f"g{i // 10}" for i in range(n)]
    y = np.asarray(labels, dtype=float)
    sharp = y + rng.normal(scale=0.15, size=n)
    blunt = 0.2 * y + rng.normal(scale=1.0, size=n)
    return labels, groups, {"folds": folds, "n_pos": sum(labels), "n_groups": n // 10}, sharp, blunt


def _leak(labels, groups, seed=3):
    """Each group's positive rate over ALL its rows, test rows included: memory of the test groups."""
    y, g = np.asarray(labels), np.asarray(groups)
    rate = {k: y[g == k].mean() for k in set(groups)}
    return np.asarray([rate[k] for k in groups]) + np.random.default_rng(seed).normal(scale=1e-6, size=len(y))


def _real(texts, hidden, n, seed=2):
    risky = np.asarray(["missing" in t for t in texts], dtype=float)
    return 1.5 * np.asarray(hidden) + risky + np.random.default_rng(seed).normal(scale=0.3, size=n)


def test_the_floors_numbers_in_a_comparison_are_the_floors_own(case):
    _, labels, groups, _, floor = case
    c = compare(np.random.default_rng(0).normal(size=len(labels)), labels, groups, floor)
    assert c["floor"]["per_fold"] == floor["per_fold"] and c["floor"]["fold_mean_auroc"] == floor["fold_mean_auroc"]
    assert c["folds_used"] == 5 and c["n_rows"] == len(labels) and c["measured"] == MEASURED
    assert "B" not in c and "auroc" not in c["floor"] and "interval_95" not in c["floor"]     # 0.3.1's pooled reads


def test_a_clearly_better_and_a_clearly_worse_model_are_named():
    labels, groups, floor, sharp, blunt = _made()
    c = compare(sharp, labels, groups, dict(floor, scores=blunt.tolist()))
    d = c["difference"]
    assert c["verdict"] == "model" and d["interval_95"][0] > 0 and d["p"] < 0.05 and d["fold_mean"] > 0.3
    assert c["verdict_line"].startswith("verdict: the model beats the floor on these rows (a t test on the "
                                        "differences of the 5 folds, p = 0.0")
    assert c["notes"][0] == ("note: the model beat this bag of n-grams on these rows. That does not show it reads "
                             "anything beyond the text.")
    r = compare(blunt, labels, groups, dict(floor, scores=sharp.tolist()))
    assert r["verdict"] == "floor" and r["difference"]["interval_95"][1] < 0 and r["notes"] == []
    assert r["verdict_line"].startswith("verdict: the floor beats the model on these rows (a t test")
    assert r["difference"]["fold_mean"] == pytest.approx(-d["fold_mean"]) and r["difference"]["p"] == pytest.approx(d["p"])


def test_the_test_is_the_corrected_t_of_the_per_fold_differences(case):
    texts, labels, groups, hidden, floor = case
    model = _real(texts, hidden, len(labels))
    c = compare(model, labels, groups, floor)
    y, fa = np.asarray(labels), np.asarray(floor["folds"])
    per = [auroc_rank(model[(fa == f) & (y == 1)], model[(fa == f) & (y == 0)]) for f in range(5)]
    assert c["model"]["per_fold"] == pytest.approx(per) and c["model"]["fold_mean_auroc"] == pytest.approx(np.mean(per))
    diffs = np.asarray(per) - np.asarray(floor["per_fold"])
    t = corrected_t(list(diffs))
    d = c["difference"]
    assert d["fold_mean"] == pytest.approx(t["mean"]) == pytest.approx(c["model"]["fold_mean_auroc"] - floor["fold_mean_auroc"])
    assert d["interval_95"] == pytest.approx(t["interval"]) and d["p"] == pytest.approx(t["p"])
    se = np.sqrt(diffs.var(ddof=1) * (1 / 5 + 1 / 4))             # Nadeau and Bengio: variance x (1/k + 1/(k - 1))
    half = student_t_ppf(0.975, 4) * se
    assert d["interval_95"] == pytest.approx([diffs.mean() - half, diffs.mean() + half])


def test_the_verdict_names_a_side_exactly_when_the_interval_leaves_zero_out(case):
    texts, labels, groups, hidden, floor = case
    n = len(labels)
    rng = np.random.default_rng(1)
    models = [rng.normal(size=n), np.asarray(floor["scores"]) + rng.normal(scale=3.0, size=n), np.asarray(hidden),
              _real(texts, hidden, n), _leak(labels, groups), -np.asarray(floor["scores"])]
    sides = set()
    for m in models:
        c = compare(m, labels, groups, floor)
        lo, hi = c["difference"]["interval_95"]
        named = c["verdict"] != "neither"
        assert named == (lo > 0 or hi < 0) == (c["difference"]["p"] < 0.05)
        assert c["verdict"] == ("model" if lo > 0 else "floor" if hi < 0 else "neither")
        sides.add(c["verdict"])
    assert {"model", "neither"} <= sides


def test_the_same_scores_cannot_be_told_apart(case):
    _, labels, groups, _, floor = case
    c = compare(floor["scores"], labels, groups, floor)
    assert c["difference"] == {"fold_mean": 0.0, "interval_95": None, "p": None}     # no spread: no interval
    assert c["verdict"] == "neither" and c["notes"] == []
    assert c["verdict_line"] == ("verdict: these rows do not show a difference between the model and the floor (the "
                                 "two read the same in every fold)")


def test_a_model_with_real_extra_signal_leads_inside_groups_and_gets_no_leak_note(case):
    """The verdict is slow. This model reads a cause no text shows and leads the floor by 0.09 on the fold mean and
    by more inside groups, and on these 720 rows the interval of its lead still holds zero. Combined with the floor
    it does clear zero."""
    texts, labels, groups, hidden, floor = case
    c = compare(_real(texts, hidden, len(labels)), labels, groups, floor)
    assert c["difference"]["fold_mean"] > 0.05 and c["difference"]["p"] > 0.05 and c["verdict"] == "neither"
    assert "do not show a difference" in c["verdict_line"] and "p = 0.1" in c["verdict_line"]
    assert c["combined"]["minus_floor"] > 0.05 and c["combined"]["interval_95"][0] > 0
    assert c["model"]["within_group_auroc"] > c["floor"]["within_group_auroc"]
    assert c["notes"] == []


def test_a_model_that_leaks_the_test_groups_wins_and_the_note_says_its_lead_is_not_inside_groups(case):
    """The fold mean cannot see the leak (the verdict says the model wins); the within-group AUROC can, and the
    note is printed because the lead inside groups is under half the lead on the fold mean."""
    _, labels, groups, _, floor = case
    c = compare(_leak(labels, groups), labels, groups, floor)
    assert c["verdict"] == "model" and c["difference"]["interval_95"][0] > 0
    wm, wf = c["model"]["within_group_auroc"], c["floor"]["within_group_auroc"]
    assert abs(wm - 0.5) < 0.05 < wf - 0.5 and (wm - wf) < LEAK_SHARE * c["difference"]["fold_mean"]
    assert len(c["notes"]) == 2 and c["notes"][0].startswith("note: the model beat this bag of n-grams")
    note = c["notes"][1]
    assert note.startswith(f"note: inside groups the model leads by {wm - wf:+.4f} ({wm:.4f} against the floor's {wf:.4f}), "
                           f"under half its lead on the fold mean ({c['difference']['fold_mean']:+.4f}).")
    assert ("the test groups' labels reaching the model, a real property of the group, or an error in the floor's "
            "scores that is the same for every row of a group (text that names the group can cause one)") in note
    assert note.endswith("The scores cannot tell which.")
    lines = compare_lines(c)
    assert lines[0] == "compare: model against the floor, same rows, same folds"
    assert "held-out prediction" in lines[1] and "95% interval (t over the folds)" in lines[2]
    assert lines.index(c["verdict_line"]) < lines.index(note) and lines[-1] == f"  {MEASURED}"
    assert not any("experimental" in line or "pooled" in line for line in lines)


def test_the_combined_row_is_the_two_within_fold_ranks_averaged_and_read_like_the_model(case):
    texts, labels, groups, hidden, floor = case
    model = _real(texts, hidden, len(labels))
    c = compare(model, labels, groups, floor)
    fa = np.asarray(floor["folds"])
    both = 0.5 * (within_fold_ranks(model, fa) + within_fold_ranks(floor["scores"], fa))
    again = compare(both, labels, groups, floor)
    assert c["combined"]["fold_mean_auroc"] == pytest.approx(again["model"]["fold_mean_auroc"])
    assert c["combined"]["minus_floor"] == pytest.approx(again["difference"]["fold_mean"])
    assert c["combined"]["interval_95"] == pytest.approx(again["difference"]["interval_95"])
    assert c["combined"]["p"] == pytest.approx(again["difference"]["p"])


def test_fewer_than_two_folds_with_both_labels_give_no_test():
    labels, groups, floor, sharp, blunt = _made()
    one = [y if f == 0 else int(f == 1) for y, f in zip(labels, floor["folds"])]      # fold 0 both; fold 1 ones; rest zeros
    f1 = dict(floor, scores=blunt.tolist(), n_pos=sum(one))
    c = compare(sharp, one, groups, f1)
    assert c["folds_used"] == 1 and c["verdict"] == "neither" and c["difference"]["interval_95"] is None
    assert c["difference"]["p"] is None and c["difference"]["fold_mean"] is not None
    assert c["verdict_line"] == ("verdict: no test. Fewer than two folds hold both labels, so these rows cannot tell "
                                 "the model and the floor apart")
    none = [int(f == 1) for f in floor["folds"]]                                      # no fold holds both labels
    c = compare(sharp, none, groups, dict(floor, scores=blunt.tolist(), n_pos=sum(none)))
    assert c["folds_used"] == 0 and c["difference"] == {"fold_mean": None, "interval_95": None, "p": None}
    assert c["model"]["fold_mean_auroc"] is None and c["verdict"] == "neither"
    assert any(line.startswith("fold mean AUROC") and "n/a" in line for line in compare_lines(c))


def test_labels_or_groups_that_differ_from_the_floor_s_in_any_row_are_refused(case):
    """Until 2026-11-30 `compare` took any labels with as many positives as the floor's, and with some rows changed
    it reported the floor at another value than the floor's own run had read."""
    _, labels, groups, _, floor = case
    n = len(labels)
    assert len(floor["labels_sha256"]) == 64 and len(floor["groups_sha256"]) == 64
    one, zero = labels.index(1), labels.index(0)
    swapped = list(labels)
    swapped[one], swapped[zero] = 0, 1                       # as many positives, two rows changed
    with pytest.raises(ValueError, match="these labels differ, in some row"):
        compare([0.0] * n, swapped, groups, floor)
    first, last = groups[0], groups[-1]                      # two rows trade groups: as many groups, the same sizes
    a, b = groups.index(first), groups.index(last)
    traded = list(groups)
    traded[a], traded[b] = last, first
    with pytest.raises(ValueError, match="not the ones the floor|these groups differ, in some row"):
        compare([0.0] * n, labels, traded, floor)
    same_fold = [g for g in dict.fromkeys(groups) if floor["folds"][groups.index(g)] == floor["folds"][0]][:2]
    a, b = groups.index(same_fold[0]), groups.index(same_fold[1])
    traded = list(groups)
    traded[a], traded[b] = same_fold[1], same_fold[0]        # inside one fold, so only the digest can tell
    with pytest.raises(ValueError, match="these groups differ, in some row"):
        compare([0.0] * n, labels, traded, floor)
    # the same lists under other types are the same lists; a floor made before the digests existed is still taken
    assert compare(np.zeros(n), np.asarray(labels), np.asarray(groups), floor)["verdict"] in ("floor", "neither")
    assert compare([0.0] * n, tuple(bool(v) for v in labels), tuple(groups), floor)["folds_used"] == 5
    old = {k: v for k, v in floor.items() if not k.endswith("_sha256")}
    assert compare([0.0] * n, labels, groups, old)["floor"]["fold_mean_auroc"] == floor["fold_mean_auroc"]


def test_bad_scores_and_a_foreign_floor_are_refused(case):
    _, labels, groups, _, floor = case
    n = len(labels)
    for bad, pattern in (([0.0] * (n - 1), "one model score per row"), ([float("nan")] + [0.0] * (n - 1), "row 0"),
                         (["1"] + [0.0] * (n - 1), "row 0 is '1'"), ([True] + [0.0] * (n - 1), "row 0 is True"),
                         ([None] + [0.0] * (n - 1), "row 0 is None")):
        with pytest.raises(ValueError, match=pattern):
            compare(bad, labels, groups, floor)
    for bad_floor in ({"scores": floor["scores"]}, None, [floor], "floor.json"):
        with pytest.raises(ValueError, match="dict lexical_floor returned"):
            compare([0.0] * n, labels, groups, bad_floor)
    with pytest.raises(ValueError, match="not the ones the floor"):
        compare([0.0] * n, [1 - v for v in labels], groups, floor)


def test_alpha_must_lie_strictly_between_0_and_1_and_sets_the_level(case):
    _, labels, groups, hidden, floor = case
    for alpha in (1.5, 1.0, 0.0, -0.1, True, "0.05", None, float("nan")):
        with pytest.raises(ValueError, match="alpha must lie strictly between 0 and 1"):
            compare(hidden, labels, groups, floor, alpha=alpha)
    wide, narrow = (compare(hidden, labels, groups, floor, alpha=a) for a in (0.01, 0.2))
    assert wide["difference"]["interval_95"][0] < narrow["difference"]["interval_95"][0] <= \
        narrow["difference"]["interval_95"][1] < wide["difference"]["interval_95"][1]
    assert wide["difference"]["p"] == narrow["difference"]["p"]
    assert "99% interval (t over the folds)" in compare_lines(wide)[2] and "80% interval" in compare_lines(narrow)[2]
    labels2, groups2, floor2, sharp, blunt = _made()
    strict = compare(sharp, labels2, groups2, dict(floor2, scores=blunt.tolist()), alpha=1e-9)
    assert strict["verdict"] == "neither" and strict["difference"]["p"] > 1e-9       # the level is the verdict's too


def test_the_redraw_arguments_of_version_0_3_1_are_gone(case):
    """The comparison reads no redraws of groups any more, so `B` and `seed` are refused, not ignored."""
    _, labels, groups, hidden, floor = case
    for old in ({"B": 1000}, {"seed": 0}):
        with pytest.raises(TypeError):
            compare(hidden, labels, groups, floor, **old)
    few = dict(floor, settings=dict(floor["settings"], bootstrap_B=1))          # a floor run with one redraw: fine
    assert compare(hidden, labels, groups, few)["difference"] == compare(hidden, labels, groups, floor)["difference"]


def test_groups_that_are_not_the_floors_are_refused(case):
    _, labels, groups, hidden, floor = case
    order = np.random.default_rng(5).permutation(len(groups))
    with pytest.raises(ValueError, match=r"group .* has rows in folds \d and \d of the floor"):
        compare(hidden, labels, [groups[i] for i in order], floor)
    names = sorted(set(groups))
    same_fold = [g for g in names if floor["folds"][groups.index(g)] == floor["folds"][groups.index(names[0])]]
    merged = [same_fold[0] if g == same_fold[1] else g for g in groups]       # two groups of one fold made one
    with pytest.raises(ValueError, match=r"not the ones the floor was computed on \(59 distinct groups here, 60"):
        compare(hidden, labels, merged, floor)
    renamed = ["x_" + g for g in groups]                  # the same partition under other names is the same groups
    assert compare(hidden, labels, renamed, floor)["verdict"] == compare(hidden, labels, groups, floor)["verdict"]


def test_the_verdict_names_a_named_model_bare_and_the_default_as_the_model(case):
    labels, groups, floor, sharp, blunt = _made()
    weak, strong = dict(floor, scores=blunt.tolist()), dict(floor, scores=sharp.tolist())
    lines = {name: compare(sharp, labels, groups, weak, name=name)["verdict_line"] for name in ("model", "m_leak")}
    assert lines["model"].startswith("verdict: the model beats the floor on these rows")
    assert lines["m_leak"].startswith("verdict: m_leak beats the floor on these rows")
    assert compare(blunt, labels, groups, strong, name="m_leak")["verdict_line"].startswith(
        "verdict: the floor beats m_leak on these rows")
    assert compare(sharp, labels, groups, strong, name="m_leak")["verdict_line"].startswith(
        "verdict: these rows do not show a difference between m_leak and the floor")
    _, labels, groups, _, floor = case
    notes = compare(_leak(labels, groups), labels, groups, floor, name="m_leak")["notes"]
    assert notes[0].startswith("note: m_leak beat this bag of n-grams on these rows.")
    assert notes[1].startswith("note: inside groups m_leak leads by ") and "labels reaching m_leak, a real" in notes[1]


def test_within_fold_ranks_are_shares_of_each_fold():
    r = within_fold_ranks([5.0, 1.0, 1.0, 9.0, 2.0], [0, 0, 0, 1, 1])
    assert r.tolist() == [1.0, 0.5, 0.5, 1.0, 0.5]


def test_differences_that_are_one_value_in_every_fold_give_no_test():
    """Found by an outside code review, 2026-12-02: ten rows, two a fold, a model right in every fold and a floor
    that ties in every fold gave "the model beats the floor ... p = 0.000", a t statistic with no spread under it."""
    labels = [0, 1] * 5
    groups = [f"g{i}" for i in range(10)]
    floor = {"folds": [i // 2 for i in range(10)], "scores": [0.0] * 10, "n_pos": 5, "n_groups": 10}
    c = compare([float(y) for y in labels], labels, groups, floor)
    assert c["model"]["per_fold"] == [1.0] * 5 and c["floor"]["per_fold"] == [0.5] * 5
    assert c["difference"] == {"fold_mean": 0.5, "interval_95": None, "p": None}
    assert c["combined"]["interval_95"] is None and c["combined"]["p"] is None
    assert c["verdict"] == "neither" and c["notes"] == []
    assert c["verdict_line"] == ("verdict: no test. The difference is the same value in each of the 5 folds (+0.5000), "
                                 "so the folds show no spread to test it against")
    assert not any("p = 0.000" in line or "beats" in line for line in compare_lines(c))
    worse = compare([-float(y) for y in labels], labels, groups, floor)          # the same, the other way round
    assert worse["verdict"] == "neither" and "(-0.5000)" in worse["verdict_line"]


def test_differences_that_are_one_value_but_for_rounding_give_no_test():
    """Found by a check of the changed sentences, 2026-12-02: a model at 0.7 in one fold and 0.9 in four, against a
    floor at 0.3 and 0.5, leads by 0.4 in every fold, but 0.7 - 0.3 and 0.9 - 0.5 are two floats a last digit apart,
    and the differences were tested: "the model beats the floor ... p = 0.000"."""
    def fold(right):                         # 2 positives and 5 negatives, `right` of the 10 pairs in the right order
        a = min(5, right)
        return [a + 0.5, right - a + 0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
    plan = [(7, 3)] + [(9, 5)] * 4
    labels, groups = [1, 1, 0, 0, 0, 0, 0] * 5, [f"g{i}" for i in range(35)]
    floor = {"folds": [i // 7 for i in range(35)], "scores": [x for _, f in plan for x in fold(f)], "n_pos": 10,
             "n_groups": 35}
    c = compare([x for m, _ in plan for x in fold(m)], labels, groups, floor)
    assert c["model"]["per_fold"] == [0.7] + [0.9] * 4 and c["floor"]["per_fold"] == [0.3] + [0.5] * 4
    assert 0.7 - 0.3 != 0.9 - 0.5
    assert c["difference"]["interval_95"] is None and c["difference"]["p"] is None and c["verdict"] == "neither"
    assert c["verdict_line"].startswith("verdict: no test. The difference is the same value in each of the 5 folds "
                                        "(+0.4000), so the folds show no spread")
    assert not any("p = 0.000" in line or "beats" in line for line in compare_lines(c))


def test_when_no_group_holds_both_labels_a_note_says_the_lead_inside_groups_was_not_read():
    """Found by an outside tester, 2026-12-02: with one label for every row of a group the within-group line is
    n/a, the note on leaks cannot be made, and nothing said so."""
    labels, groups, floor, _, blunt = _made()
    pure = [int(g[1:]) % 2 for g in groups]                  # every group all 0 or all 1; each fold holds two of each
    leak = np.asarray(pure, dtype=float) + np.random.default_rng(5).normal(scale=0.05, size=len(pure))
    c = compare(leak, pure, groups, dict(floor, scores=blunt.tolist(), n_pos=sum(pure)), name="leak")
    assert c["verdict"] == "model" and c["within_group_pairs"] == 0
    assert c["model"]["within_group_auroc"] is None and c["floor"]["within_group_auroc"] is None
    assert len(c["notes"]) == 2 and c["notes"][0].startswith("note: leak beat this bag of n-grams")
    assert c["notes"][1] == ("note: no group holds both labels, so the lead inside groups could not be read. A lead "
                             "that rests on something constant within a group, the test groups' labels reaching leak "
                             "included, would not be marked here.")
    assert c["notes"][1] in compare_lines(c)
    lost = compare(blunt, pure, groups, dict(floor, scores=leak.tolist(), n_pos=sum(pure)))
    assert lost["verdict"] == "floor" and lost["notes"] == []            # the note goes with a verdict for the model


PROJECTS = ("atlas billing cobalt dynamo ember falcon garnet harbor iris juniper kestrel lantern meadow nimbus "
            "orchid pepper quartz raven saffron tundra umbra velvet walnut xenon yonder zephyr anvil bramble cinder "
            "driftwood eclipse fjord glacier hemlock indigo jasper koala lotus mosaic nectar").split()


def _project_rows():
    """The quick start's rows: 40 projects of 16 calls, every text starting with its project's name."""
    rng = random.Random(11)
    broken = set(rng.sample(PROJECTS, 10))
    texts, labels, groups = [], [], []
    for project in PROJECTS:
        rate = 0.7 if project in broken else 0.05
        for _ in range(16):
            missing = rng.random() < 0.3
            name = f"{'missing' if missing else 'src'}/{rng.choice(['notes', 'main', 'util', 'data'])}.py"
            flaky = rng.random() < 0.3
            p = rate + (0.35 if missing else 0.0) + (0.4 if flaky else 0.0)
            labels.append(int(rng.random() < min(0.95, p)))
            texts.append(f"cd {project} && cat {name}")
            groups.append(project)
    return texts, labels, groups


def test_a_word_bag_with_no_leak_draws_the_note_where_the_text_names_the_group_and_the_note_names_that_cause():
    """The note marks a lead that rests on something constant within a group. A leak is one cause and a real
    property of the group another; the third is an error of the floor's own. Here every text starts with its
    project's name: the floor's n-grams of a name it has not seen overlap those of names it trained on, and a bag
    of whole words, fitted inside the same folds, drops the unseen name. That bag holds no leak and reads no
    property of a group, and it is named and draws the note, which has to name this cause. With the name cut out
    of every text the floor reads higher, the two read alike, and there is no note."""
    texts, labels, groups = _project_rows()
    floor = lexical_floor(texts, labels, groups, control=False)
    words = lexical_floor(texts, labels, groups, {"analyzer": "word"}, control=False)
    assert words["folds"] == floor["folds"]
    c = compare(words["scores"], labels, groups, floor, name="word bag")
    assert c["verdict"] == "model" and c["difference"]["fold_mean"] > 0.02
    note = [n for n in c["notes"] if n.startswith("note: inside groups word bag leads by ")]
    assert len(note) == 1
    assert "or an error in the floor's scores that is the same for every row of a group" in note[0]
    bare = [t.split(" && ", 1)[1] for t in texts]
    floor_bare = lexical_floor(bare, labels, groups, control=False)
    words_bare = lexical_floor(bare, labels, groups, {"analyzer": "word"}, control=False)
    cb = compare(words_bare["scores"], labels, groups, floor_bare, name="word bag")
    assert cb["verdict"] == "neither" and cb["notes"] == []
    assert floor_bare["fold_mean_auroc"] > floor["fold_mean_auroc"] + 0.02        # what the names cost the floor


def test_the_printed_interval_of_a_difference_is_cut_at_minus_one_and_plus_one():
    """A difference of two AUROCs lies between -1 and +1, and on five folds its t interval can run past that: here
    one score is right in every fold and the floor right in two folds and wrong in three. The printed lines cut the
    interval there, as the floor's own line cuts its interval at zero and one; the result keeps it as computed."""
    labels, groups, floor, _, _ = _made()
    y, folds = np.asarray(labels, dtype=float), np.asarray(floor["folds"])
    floor["scores"] = list(np.where(folds < 2, y, -y))
    shown = re.compile(r"([+-]\d\.\d{4}) to ([+-]\d\.\d{4})")
    for model, mean, cut in ((y, 0.6, "upper"), (-y, -0.4, "lower")):
        c = compare(list(model), labels, groups, floor)
        lo, hi = c["difference"]["interval_95"]
        assert c["difference"]["fold_mean"] == pytest.approx(mean) and hi - lo > 2.0
        assert (hi > 1.5 and -1 < lo < 0) if cut == "upper" else (lo < -1.4 and 0 < hi < 1)
        lines = compare_lines(c)
        assert lines[3].startswith("fold mean AUROC")
        assert lines[3].endswith(f"{lo:+.4f} to +1.0000" if cut == "upper" else f"-1.0000 to {hi:+.4f}")
        printed = [float(v) for line in lines for pair in shown.findall(line) for v in pair]
        assert printed and all(-1.0 <= v <= 1.0 for v in printed)
        assert c["difference"]["interval_95"] == [lo, hi]


def test_the_measured_line_names_the_settings_its_counts_were_taken_at():
    """The counts under a verdict were measured at the default settings; the line is printed at any setting, so it
    has to say which ones the counts belong to."""
    from lexical_floor.floor import DEFAULTS
    assert DEFAULTS["n_folds"] == 5 and DEFAULTS["l2"] is None
    assert "at the default settings (5 folds, a penalty chosen for each fold, p under 0.05;" in MEASURED
    labels, groups, floor, sharp, _ = _made(n_folds=10)
    floor["scores"] = list(np.random.default_rng(4).normal(size=len(labels)))
    c = compare(sharp, labels, groups, floor, alpha=0.3)
    assert c["folds_used"] == 10 and compare_lines(c)[-1] == f"  {MEASURED}"
