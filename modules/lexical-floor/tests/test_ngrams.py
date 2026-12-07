"""lexical_floor.ngrams: the n-grams that carry the floor, and those that move scores under the control only."""
import random

import numpy as np
import pytest

from lexical_floor import floor as lf
from lexical_floor import ngrams, tfidf

# a fixed penalty and one shuffle of the control: one fit a fold, so the fits the fixture keeps are the fold fits
SMALL = {"dim": 1 << 14, "bootstrap_B": 100, "l2": 1e-4, "control_shuffles": 1}


def _rows(seed=0, n_groups=40, per=16):
    """'missing' fails in every group (a signal that carries to new groups); each group's own file name fails
    often in that group only (a signal only memory of the group can use)."""
    rng = random.Random(seed)
    texts, labels, groups = [], [], []
    for _ in range(n_groups):
        name = "".join(rng.choice("klmnopqrstuvwxyz") for _ in range(7))
        for _ in range(per):
            r = rng.random()
            if r < 0.3:
                text, p = "cat missing/a.py", 0.8
            elif r < 0.6:
                text, p = f"cat {name}.py", 0.85
            else:
                text, p = "cat src/b.py", 0.05
            texts.append(text)
            labels.append(int(rng.random() < p))
            groups.append(name)
    return texts, labels, groups


@pytest.fixture(scope="module")
def run():
    texts, labels, groups = _rows()
    models = []
    orig = lf.fit_logistic_sparse

    def keep(*a, **k):
        m = orig(*a, **k)
        models.append(m)
        return m

    lf.fit_logistic_sparse = keep
    try:
        r = lf.lexical_floor(texts, labels, groups, SMALL, top_ngrams=5)
    finally:
        lf.fit_logistic_sparse = orig
    return texts, labels, groups, r, models


def test_show_ngram_makes_whitespace_visible():
    assert ngrams.show_ngram(" a\tb\n\\") == '"·a\\tb\\n\\\\"'
    assert ngrams.show_ngram("x\x01\ry") == '"x\\x01\\ry"'
    assert ngrams.show_ngram('":"') == '"\\":\\""'


def test_ngrams_in_columns_finds_what_hashes_there_and_counts_rows():
    s = lf.resolve_settings({"dim": 8})
    texts = ["abcd", "abcd abcd", "xyz"]
    col = tfidf.hash_token("abc", 8, 0)
    found = ngrams.ngrams_in_columns(texts, [col], s)
    assert ("abc", 2) in found[col]                       # in two rows (counted once per row)
    assert all(tfidf.hash_token(g, 8, 0) == col for g, _ in found[col])


def test_the_scores_do_not_change_when_n_grams_are_asked_for(run):
    texts, labels, groups, r, _ = run
    plain = lf.lexical_floor(texts, labels, groups, SMALL)
    assert plain["scores"] == r["scores"] and plain["permuted_control_auroc"] == r["permuted_control_auroc"]
    assert "top_ngrams" not in plain


def test_the_generic_signal_leads_the_grouped_list_and_group_names_are_marked_control_only(run):
    texts, labels, groups, r, _ = run
    top = r["top_ngrams"]["splits"]
    # the generic signal: a src path fails rarely (the other two kinds fail alike, so "not src" carries them)
    first = [g for g, _ in top["grouped"]["toward_0"][0]["ngrams"]]
    assert any(g in "cat src/b.py" and g not in "cat missing/a.py" for g in first)
    assert set(top) == {"grouped", "control", "control_only"}
    assert top["grouped"]["toward_0"][0]["grouped"] > 10 * top["control_only"]["toward_1"][0]["control"]
    marked = top["control_only"]["toward_1"]
    assert marked and all(e["control_only"] for e in marked) and "group_memory" not in marked[0]
    names, generic = set(groups), "cat missing/a.py cat src/b.py"
    for e in marked:                                       # on these rows every marked n-gram is a piece of a group's name
        assert any(g not in generic and any(g in f" {n}.py" for n in names) for g, _ in e["ngrams"])
        assert e["grouped"] < ngrams.MEMORY_RATIO * e["control"]
    lines = ngrams.top_ngram_lines(r["top_ngrams"])
    assert any(line.rstrip().endswith("control only") for line in lines)
    assert any(line.startswith("  marked control only, largest gain of the control first, toward label 1") for line in lines)
    assert not any("group memory only" in line or line.rstrip().endswith("group memory") for line in lines)
    assert "Not by itself a sign of group memory" in lines[-1]
    alone = ngrams.top_ngram_lines(r["top_ngrams"], splits=("grouped",))        # no list that carries the mark: no legend
    assert not any("control only" in line for line in alone) and alone[-1].startswith("  +N more")


def test_with_several_shuffles_the_controls_effect_is_their_mean(run):
    texts, labels, groups, r, _ = run
    both = lf.lexical_floor(texts, labels, groups, dict(SMALL, control_shuffles=2), top_ngrams=5)
    second = lf.lexical_floor(texts, labels, groups, dict(SMALL, perm_seed=2), top_ngrams=5)
    firsts = [x["top_ngrams"]["splits"]["grouped"]["toward_0"][0] for x in (r, second, both)]
    assert firsts[0]["columns"][0] == firsts[1]["columns"][0] == firsts[2]["columns"][0]      # the grouped list's leader
    assert firsts[2]["control"] == pytest.approx((firsts[0]["control"] + firsts[1]["control"]) / 2)
    assert firsts[0]["control"] != firsts[1]["control"] and firsts[0]["grouped"] == firsts[2]["grouped"]


def test_the_terms_add_up_to_the_gap_in_mean_held_out_score(run):
    """Every held-out score is its fold's intercept plus the terms of its columns, so the per-column effects plus
    the intercepts' share give the difference of mean held-out scores between positives and negatives."""
    texts, labels, groups, r, models = run
    y, scores = np.asarray(labels), np.asarray(r["scores"])
    acc = {}
    s = lf.resolve_settings(SMALL)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        store = lf.build_store(texts, tmp, s)
        folds = np.asarray(r["folds"])
        for f in range(5):
            tr, ev = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
            data = lf._fold_data(store, tr, s["batch_rows"])
            lf._add_contributions(acc, store, data, ev, models[f], y, s["batch_rows"])
        del store
    effect, _ = ngrams.column_effects(acc, labels)
    b = np.asarray([models[f][1] for f in folds])
    gap = scores[y == 1].mean() - scores[y == 0].mean()
    assert effect.sum() + b[y == 1].mean() - b[y == 0].mean() == pytest.approx(gap, abs=1e-5)


def test_without_the_control_only_the_grouped_lists_are_given(run):
    texts, labels, groups, _, _ = run
    r = lf.lexical_floor(texts, labels, groups, SMALL, control=False, top_ngrams=3)
    assert set(r["top_ngrams"]["splits"]) == {"grouped"}
    assert not any("control only" in line for line in ngrams.top_ngram_lines(r["top_ngrams"]))


def test_columns_that_always_occur_together_are_one_entry(run):
    _, _, _, r, _ = run
    for d in r["top_ngrams"]["splits"]["grouped"].values():
        keys = [(e["grouped"], e["control"]) for e in d]
        assert len(keys) == len(set(keys))                 # no two entries with exactly the same effects


def test_at_a_chosen_penalty_no_entry_is_marked_and_a_line_says_why(run):
    """Found by an outside code review, 2026-12-02: with a penalty chosen for each split the control chose weaker
    ones than the grouped folds, and the n-grams that head the grouped list were marked "control only"."""
    texts, labels, groups, fixed, _ = run
    assert fixed["penalty"]["rule"] == "fixed" and fixed["top_ngrams"]["marked"] is True
    r = lf.lexical_floor(texts, labels, groups, {"dim": 1 << 14, "control_shuffles": 1}, top_ngrams=5)
    top = r["top_ngrams"]
    assert r["penalty"]["rule"] == "chosen" and top["marked"] is False
    assert set(top["splits"]) == {"grouped", "control"}
    entries = [e for d in top["splits"].values() for v in d.values() for e in v]
    assert entries and all(e["control_only"] is None and e["control"] is not None for e in entries)
    lines = ngrams.top_ngram_lines(top)
    assert not any(line.rstrip().endswith("control only") or line.startswith("  marked control only") for line in lines)
    assert lines[-1].startswith("  no entry is marked control only: the grouped folds and the control each chose")
    assert "(--l2)" in lines[-1] and not any("Not by itself a sign" in line for line in lines)
    alone = ngrams.top_ngram_lines(top, splits=("grouped",))               # no list that could carry a mark: no line
    assert alone[-1].startswith("  +N more")
