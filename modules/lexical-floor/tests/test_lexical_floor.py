"""lexical_floor/floor.py: the character-bag floor as one command."""
import json
import os
import random
import subprocess
import sys
import traceback
import warnings
from pathlib import Path

import numpy as np
import pytest

from lexical_floor import floor as lf

# SMALL is the research record's setting with one shuffle of the control: a fixed penalty, so one fit a fold, and
# what version 0.3.1 computed. Most tests are about input, refusals and structure and use it for speed. DEFAULT is
# the tool as it runs: the penalty chosen for each fold, three shuffles.
SMALL = {"dim": 1 << 14, "bootstrap_B": 200, "l2": 1e-4, "control_shuffles": 1}
DEFAULT = {"dim": 1 << 14}
FAST = ["--l2", "1e-4", "--control-shuffles", "1"]               # the same, on the command line


def _rows(n_groups=40, per=10, seed=0, text_signal=True, group_signal=False):
    """Synthetic rows: a failing row says 'missing' more often (text signal); each group has its own name in every
    row and its own failure rate (a signal only memorising groups can use)."""
    rng = random.Random(seed)
    texts, labels, groups = [], [], []
    for g in range(n_groups):
        name = "grp_" + "".join(rng.choice("abcdefghij") for _ in range(6))
        base = rng.choice([0.05, 0.7]) if group_signal else 0.3
        for _ in range(per):
            y = int(rng.random() < base)
            word = "missing" if (text_signal and y and rng.random() < 0.8) else rng.choice(["main", "util", "data"])
            texts.append(f"cat {name}/{word}.py")
            labels.append(y)
            groups.append(name)
    return texts, labels, groups


def _write(path, rows):
    path.write_text("".join(json.dumps({"text": t, "label": y, "group": g}) + "\n" for t, y, g in zip(*rows)),
                    encoding="utf-8")
    return path


def test_cap_text_cuts_bytes_and_drops_a_split_character():
    assert lf.cap_text("abcdef", 3) == "abc"
    assert lf.cap_text("é" * 3, 3) == "é"            # 2 bytes each: the third byte starts a character and is dropped
    assert lf.cap_text(None, 5) == ""


def test_cap_text_reads_a_lone_surrogate_as_a_question_mark():
    assert lf.cap_text("a\ud800b", 10) == "a?b"


def test_read_rows_keeps_order_and_refuses_bad_rows(tmp_path):
    p = tmp_path / "rows.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [{"t": "a", "y": 1, "g": "x"}, {"t": "b", "y": 0, "g": "y"}]) + "\n\n",
                 encoding="utf-8")
    assert lf.read_rows(p, "t", "y", "g") == (["a", "b"], [1, 0], ["x", "y"])
    with pytest.raises(ValueError, match="no field 'text'"):
        lf.read_rows(p)
    p.write_text(json.dumps({"text": "a", "label": 2, "group": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="is not 0 or 1"):
        lf.read_rows(p)


def test_read_rows_names_the_line_of_every_refusal(tmp_path):
    p = tmp_path / "rows.jsonl"
    good = json.dumps({"text": "a", "label": 1, "group": "x"})
    cases = [(good + "\n{not json\n", r"rows.jsonl:2: not valid JSON"),
             (good + "\n" + json.dumps({"text": None, "label": 0, "group": "x"}) + "\n", r":2: the text field 'text' is null"),
             (json.dumps({"text": "a", "label": 0, "group": None}) + "\n", r":1: the group field 'group' is null"),
             (good + "\n[1, 2]\n", r":2: a line must be one JSON object"),
             (json.dumps({"text": "a", "label": "1", "group": "x"}) + "\n", r":1: label '1' is not 0 or 1")]
    for body, pattern in cases:
        p.write_text(body, encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            lf.read_rows(p)
    p.write_bytes(good.encode() + b"\n" + b'{"text": "\xff", "label": 0, "group": "x"}\n')
    with pytest.raises(ValueError, match=r":2: not UTF-8 text"):
        lf.read_rows(p)


def test_read_rows_accepts_a_bom_a_surrogate_escape_and_non_string_values(tmp_path):
    p = tmp_path / "rows.jsonl"
    p.write_bytes(b"\xef\xbb\xbf" + b'{"text": "a\\ud800b", "label": true, "group": 7}\n'
                  + b'{"text": 12, "label": 0.0, "group": "g"}\n')
    texts, labels, groups = lf.read_rows(p)
    assert texts == ["a\ud800b", "12"] and labels == [1, 0] and groups == ["7", "g"]
    assert lf.cap_text(texts[0], 512) == "a?b"


def test_a_text_signal_is_found_and_the_interval_brackets_it():
    texts, labels, groups = _rows()
    r = lf.lexical_floor(texts, labels, groups, DEFAULT)
    assert r["fold_mean_auroc"] > 0.8
    lo, hi = r["fold_mean_interval_95"]
    assert lo <= r["fold_mean_auroc"] <= hi
    assert r["n_rows"] == len(texts) and r["n_groups"] == 40 and len(r["per_fold"]) == 5 and len(r["scores"]) == len(texts)
    assert r["fold_mean_auroc"] == pytest.approx(np.mean(r["per_fold"]))
    assert "auroc" not in r and "interval_95" not in r             # version 0.3.1's pooled keys are gone, not renamed
    assert r["record_metric"] is None                              # the pooled value is given at the record's penalty only


def test_the_penalty_is_chosen_for_each_fold_by_default_and_fixed_on_request():
    texts, labels, groups = _rows()
    r = lf.lexical_floor(texts, labels, groups, DEFAULT, control=False)
    pen = r["penalty"]
    assert r["settings"]["l2"] is None and pen["rule"] == "chosen" and pen["inner_folds"] == 3
    assert pen["grid"] == [0.1, 0.3, 1.0, 3.0, 10.0, 30.0] and len(pen["m"]) == 5 and set(pen["m"]) <= set(pen["grid"])
    sizes = [sum(1 for f in r["folds"] if f != k) for k in range(5)]
    assert pen["l2"] == pytest.approx([m / n for m, n in zip(pen["m"], sizes)])       # l2 = m / the fold's training rows
    assert pen["notes"] == [""] * 5 and pen["control"] is None
    line = lf.penalty_line(r)
    assert line.startswith("penalty                     chosen for each fold on 3 inner folds: m = ")
    fixed = lf.lexical_floor(texts, labels, groups, dict(DEFAULT, l2=0.01), control=False)
    assert fixed["penalty"] == {"rule": "fixed", "grid": None, "inner_folds": None, "l2": [0.01] * 5, "m": [None] * 5,
                                "notes": [""] * 5, "control": None}
    assert lf.penalty_line(fixed) == "penalty                     fixed, l2 = 0.01"
    assert fixed["record_metric"] is None and not any(x.startswith("pooled AUROC") for x in lf.report_lines(fixed))
    assert fixed["scores"] != r["scores"]


def test_choose_penalty_takes_the_best_inner_auroc_a_tie_to_the_stronger_and_says_when_it_cannot(monkeypatch, tmp_path):
    texts, labels, groups = _rows(n_groups=20, per=8)
    s = lf.resolve_settings(DEFAULT)
    y = np.asarray(labels)
    store = lf.build_store(texts, tmp_path, s)
    train = np.arange(len(y))
    m, note = lf.choose_penalty(store, y, train, groups, s)
    assert m in lf.PENALTY_GRID and note == ""
    # the rule itself, with the inner readings set by hand: the highest mean wins, and an exact tie goes to the larger m
    readings = {0.1: 0.60, 0.3: 0.70, 1.0: 0.70, 3.0: 0.65, 10.0: 0.5, 30.0: 0.5}
    seen = []

    def fake_fit(batches, dim, n_rows, l2=None, **kw):
        seen.append(l2 * n_rows)                                   # the multiplier this fit was asked for
        return np.array([l2 * n_rows])                             # stands in for a model, and then for its scores

    monkeypatch.setattr(lf, "fit_logistic_sparse", fake_fit)
    monkeypatch.setattr(lf, "score_sparse_batches", lambda batches, model, dim, logits=True: model)
    monkeypatch.setattr(lf, "_auroc", lambda got, held: readings[min(readings, key=lambda m: abs(m - got[0]))])
    assert lf.choose_penalty(store, y, train, groups, s) == (1.0, "")
    assert len(seen) == 18 and sorted(set(round(v, 6) for v in seen)) == sorted(lf.PENALTY_GRID)   # 6 values x 3 inner folds
    readings[30.0] = 0.70
    assert lf.choose_penalty(store, y, train, groups, s) == (30.0, "")
    monkeypatch.undo()
    # no choice: an inner fold without a positive (two positives in all, so one of three inner folds lacks one)
    few = np.zeros(len(y), dtype=np.int64)
    few[[0, 9]] = 1
    m, note = lf.choose_penalty(store, few, train, groups, s)
    assert m == 1.0 and note.startswith("inner fold ") and note.endswith(" lacks a label")
    # keys decide the inner folds: one key per row ignores the groups
    by_row = [f"r{i}" for i in train]
    assert lf.grouped_kfold(by_row, 3, 0) != lf.grouped_kfold(groups, 3, 0)
    assert lf.choose_penalty(store, y, train, by_row, s)[1] == ""
    del store


def test_out_of_fold_needs_the_groups_to_choose_a_penalty(tmp_path):
    texts, labels, groups = _rows(n_groups=10, per=6)
    s = lf.resolve_settings(DEFAULT)
    store = lf.build_store(texts, tmp_path, s)
    folds = lf.grouped_kfold(groups, 5, 0)
    with pytest.raises(ValueError, match="need `groups`"):
        lf.out_of_fold(store, labels, folds, s)
    pen_g, pen_r = {}, {}
    a = lf.out_of_fold(store, labels, folds, s, groups=groups, penalty=pen_g)
    b = lf.out_of_fold(store, labels, folds, s, ignore_groups=True, penalty=pen_r)
    assert len(a) == len(b) == len(labels) and set(pen_g) == {"l2", "m", "notes"} and len(pen_g["m"]) == 5
    fixed = {}
    lf.out_of_fold(store, labels, folds, dict(s, l2=1e-4), penalty=fixed)              # a fixed penalty needs neither
    assert fixed == {"l2": [1e-4] * 5, "m": [None] * 5, "notes": [""] * 5}
    del store


def test_the_permuted_control_exposes_group_memorisation():
    texts, labels, groups = _rows(text_signal=False, group_signal=True, seed=1)
    r = lf.lexical_floor(texts, labels, groups, DEFAULT)
    assert r["permuted_control_auroc"] > r["fold_mean_auroc"] + 0.15   # the bag learns each group's name and failure rate
    assert r["fold_mean_auroc"] < 0.65 and all(n > 0 for n in r["groups_split_by_control"])
    vals = r["permuted_control_values"]
    assert len(vals) == 3 and r["permuted_control_auroc"] == pytest.approx(np.mean(vals))
    assert r["control_gap"] == pytest.approx(r["permuted_control_auroc"] - r["fold_mean_auroc"])
    interpretation = next(x for x in lf.report_lines(r) if x.startswith("A control far above"))
    assert "same groups" in interpretation and "does not establish memorisation" in interpretation
    assert "The grouped score is the floor." in interpretation
    assert r["control_folds"] == [lf.permuted_grouping(groups, 5, seed) for seed in (1, 2, 3)]
    assert len(r["penalty"]["control"]) == 3 and all(len(c["m"]) == 5 for c in r["penalty"]["control"])
    line = next(x for x in lf.report_lines(r) if x.startswith("permuted control AUROC"))
    assert f"lowest {min(vals):.3f}, highest {max(vals):.3f} of 3 shuffles" in line
    one = lf.lexical_floor(texts, labels, groups, dict(DEFAULT, control_shuffles=1))
    assert one["permuted_control_values"] == vals[:1] and one["scores"] == r["scores"]
    assert "one shuffle" in next(x for x in lf.report_lines(one) if x.startswith("permuted control AUROC"))


def test_it_refuses_one_label_and_too_few_groups():
    texts, labels, groups = _rows(n_groups=10)
    with pytest.raises(ValueError, match="both labels"):
        lf.lexical_floor(texts, [0] * len(texts), groups)
    with pytest.raises(ValueError, match="cannot fill"):
        lf.lexical_floor(texts, labels, [g if g < "grp_e" else "z" for g in groups][:len(texts)], {"n_folds": 20})


def test_a_fold_whose_training_rows_hold_one_label_is_refused_not_scored_as_a_constant():
    """Every positive sits in one group: the fold holding that group trains on negatives only. The record's version
    scored that fold with a constant 0.5, which ranked its rows above the other folds' low probabilities."""
    rng = random.Random(0)
    texts = [f"noise {rng.random():.6f}" for _ in range(200)]
    groups = [f"g{i // 20}" for i in range(200)]
    labels = [int(g == "g3" and rng.random() < 0.5) for g in groups]
    with pytest.raises(ValueError, match=r"grouped folds, fold \d: its training rows hold no positive row"):
        lf.lexical_floor(texts, labels, groups, SMALL)


def test_word_analyzer_defaults_to_one_and_two_word_grams_and_settings_are_checked():
    texts, labels, groups = _rows(n_groups=20, per=8)
    r = lf.lexical_floor(texts, labels, groups, dict(SMALL, analyzer="word"))
    assert r["settings"]["ngram"] == [1, 2]
    assert lf.resolve_settings({"analyzer": "word", "ngram": (2, 3)})["ngram"] == [2, 3]
    assert lf.resolve_settings()["ngram"] == [3, 4]
    with pytest.raises(ValueError, match="unknown setting"):
        lf.resolve_settings({"n_fold": 3})
    with pytest.raises(ValueError, match="ngram must be"):
        lf.resolve_settings({"ngram": [4, 3]})
    with pytest.raises(ValueError, match="ngram must be"):
        lf.resolve_settings({"ngram": 3})


def test_tuple_groups_work_end_to_end():
    texts, labels, groups = _rows(n_groups=20, per=8)
    r = lf.lexical_floor(texts, labels, [("team", g) for g in groups], SMALL)
    assert r["n_groups"] == 20 and r["fold_mean_interval_95"][0] <= r["fold_mean_auroc"] <= r["fold_mean_interval_95"][1]


def test_reordering_rows_keeps_the_folds_and_the_grouped_score():
    texts, labels, groups = _rows(n_groups=20, per=8)
    order = list(range(len(texts)))
    random.Random(5).shuffle(order)
    a = lf.lexical_floor(texts, labels, groups, SMALL)
    b = lf.lexical_floor([texts[i] for i in order], [labels[i] for i in order], [groups[i] for i in order], SMALL)
    assert abs(a["fold_mean_auroc"] - b["fold_mean_auroc"]) < 1e-4   # the same folds; only float sums run in another order
    fa = lf.grouped_kfold(groups, 5, 0)
    fb = lf.grouped_kfold([groups[i] for i in order], 5, 0)
    assert {g: f for g, f in zip(groups, fa)} == {groups[i]: f for i, f in zip(order, fb)}


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_a_call_leaves_torch_threads_and_warning_filters_as_it_found_them(backend):
    torch = pytest.importorskip("torch")
    texts, labels, groups = _rows(n_groups=20, per=8)
    threads, filters = torch.get_num_threads(), list(warnings.filters)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = lf.lexical_floor(texts, labels, groups, dict(SMALL, backend=backend))
    assert torch.get_num_threads() == threads and warnings.filters == filters
    assert not [w for w in caught if "parse" in str(w.message)]          # torch's sparse beta notice is kept local
    assert r["settings"]["backend"] == backend


def test_the_numpy_and_torch_backends_agree_on_the_fixtures():
    """Not bit for bit: torch fuses multiply-adds, sums in other orders and its float32 loss decides when the fit
    stops. Measured on five fixtures (these three, test_compare's and test_ngrams'): max|logit difference| 2.0e-3
    to 2.8e-2, grouped AUROC differences 0 to 1.8e-4. torch against itself at 8 and at 1 threads differs as much
    (2.1e-3 to 2.8e-2; up to 2.3e-4). Frozen with margin: 0.1 and 1e-3. Doubling l2 moves these logits by 0.86
    and stopping at 20 iterations by 0.14, so 0.1 still sees a different fit. The 20 x 8 rows read 0.941643 with
    numpy, torch at 8 threads and torch at 1, so their grouped AUROC must agree to four decimals. (The l2 and
    iteration figures are from the first fixture.)"""
    pytest.importorskip("torch")
    for rows, four_decimals in ((_rows(), False), (_rows(text_signal=False, group_signal=True, seed=1), False),
                                (_rows(n_groups=20, per=8), True)):
        a = lf.lexical_floor(*rows, dict(SMALL, backend="numpy"))
        b = lf.lexical_floor(*rows, dict(SMALL, backend="torch"))
        assert np.abs(np.asarray(a["scores"]) - np.asarray(b["scores"])).max() < 0.1
        for key in ("permuted_control_auroc", "fold_mean_auroc"):
            assert abs(a[key] - b[key]) < 1e-3
        pa, pb = a["record_metric"]["pooled_auroc"], b["record_metric"]["pooled_auroc"]     # version 0.3.1's "auroc"
        assert abs(pa - pb) < 1e-3
        if four_decimals:
            assert f"{pa:.4f}" == f"{pb:.4f}" == "0.9416"
        assert a["folds"] == b["folds"] and a["settings"]["backend"] == "numpy" and b["settings"]["backend"] == "torch"


def test_importing_the_tool_does_not_change_torch_threads():
    pytest.importorskip("torch")
    code = ("import torch; torch.set_num_threads(3); import lexical_floor.floor, lexical_floor.logistic; "
            "print(torch.get_num_threads())")
    out = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True,
                         cwd=Path(lf.__file__).resolve().parents[1])
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "3"


def test_the_command_prints_the_floor_and_writes_json(tmp_path, capsys):
    p = _write(tmp_path / "rows.jsonl", _rows(n_groups=20, per=8))
    assert lf.main([str(p), "--json-out", str(tmp_path / "out.json"), "--quiet"]) == 0
    out = capsys.readouterr().out
    assert "grouped AUROC (fold mean)" in out and "permuted control AUROC" in out and "of 3 shuffles" in out
    assert "penalty                     chosen for each fold on 3 inner folds" in out and "pooled AUROC" not in out
    saved = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert saved["n_rows"] == 160 and saved["settings"]["ngram"] == [3, 4] and len(saved["scores"]) == 160


def test_the_command_prints_json_and_progress_on_stderr(tmp_path, capsys):
    p = _write(tmp_path / "rows.jsonl", _rows(n_groups=20, per=8))
    assert lf.main([str(p), "--json", "--ngram", "3", "--bootstrap-draws", "50", "--control-shuffles", "2"]) == 0
    cap = capsys.readouterr()
    r = json.loads(cap.out)
    assert r["settings"]["ngram"] == [3, 3] and r["settings"]["bootstrap_B"] == 50 and "scores" not in r
    assert r["settings"]["l2"] is None and r["settings"]["control_shuffles"] == 2 and len(r["permuted_control_values"]) == 2
    assert "fitting fold 1 of 5" in cap.err and "choosing the penalty on 3 inner folds" in cap.err
    assert "permuted control 2 of 2 folds" in cap.err


def test_the_command_refuses_bad_flags_and_bad_input_with_a_message(tmp_path, capsys):
    p = _write(tmp_path / "rows.jsonl", _rows(n_groups=20, per=8))
    for flags in (["--ngram", "a,b"], ["--ngram", "4,3"], ["--folds", "1"], ["--l2", "-1"], ["--l2", "chosen"],
                  ["--control-shuffles", "0"]):
        with pytest.raises(SystemExit) as e:
            lf.main([str(p)] + flags)
        assert e.value.code == 2
    assert "give LOW,HIGH" in capsys.readouterr().err
    assert lf.main([str(tmp_path / "missing.jsonl")]) == 2
    assert "No such file" in capsys.readouterr().err
    p.write_text(json.dumps({"text": None, "label": 1, "group": "g"}) + "\n", encoding="utf-8")
    assert lf.main([str(p)]) == 2
    assert "rows.jsonl:1: the text field 'text' is null" in capsys.readouterr().err
    p.write_text("\n", encoding="utf-8")
    assert lf.main([str(p)]) == 2
    assert "no rows" in capsys.readouterr().err


# ---------------------------------------------------------------- adversarial review: pooled vs per fold, ties, refusals


def _group_label_rows():
    """20 groups of 16 rows with one text, the label set per group: every fold scores its rows with one constant,
    but the constants differ by fold, so the pooled ranking reads far below one half while every fold reads 0.5."""
    return ["ls -la"] * 320, [(i // 16) % 2 for i in range(320)], [f"g{i // 16}" for i in range(320)]


def test_texts_that_give_no_feature_stop_the_run_instead_of_printing_a_number(tmp_path, capsys):
    """Until 2026-11-30 a set whose texts were all empty printed a headline (0.3858 with an interval on one stored
    set) while every fold read one half: with nothing to fit on, the scores are one level per fold."""
    _texts, labels, groups = _group_label_rows()
    with pytest.raises(ValueError, match="no training row of fold 0 has a feature: 320 of the 320 rows"):
        lf.lexical_floor([""] * 320, labels, groups, SMALL)
    with pytest.raises(ValueError, match="shorter than 3 characters"):
        lf.lexical_floor(["ab"] * 320, labels, groups, SMALL)        # too short for a three-gram
    p = tmp_path / "rows.jsonl"
    p.write_text("".join(json.dumps({"text": "", "label": y, "group": g}) + "\n" for y, g in zip(labels, groups)),
                 encoding="utf-8")
    assert lf.main([str(p), "--quiet"]) == 2
    out, err = capsys.readouterr()
    assert "no training row of fold 0 has a feature" in err and "AUROC" not in out and "Traceback" not in err
    assert lf.main([str(_write(tmp_path / "ok.jsonl", _rows())), "--quiet", "--cap-bytes", "1"]) == 2   # too short a cut
    assert "has a feature" in capsys.readouterr().err
    texts = ["ls -la"] * 320                                         # some rows without a feature: counted, and said
    for i in range(0, 320, 40):
        texts[i] = ""
    r = lf.lexical_floor(texts, labels, groups, SMALL)
    assert r["rows_without_features"] == 8
    assert any(line.startswith("note: 8 of the 320 rows have no feature") for line in lf.report_lines(r))
    assert lf.lexical_floor(*_rows(), SMALL)["rows_without_features"] == 0
    # the check is per fold: with text only in the groups of one fold, that fold has nothing to train on, though
    # 64 rows do have a feature (an outside reviewer found the first test could not tell the two checks apart)
    folds = lf.floor_folds(groups, SMALL)
    only = [("ls -la" if f == 2 else "") for f in folds]
    with pytest.raises(ValueError, match=f"no training row of fold 2 has a feature: {320 - folds.count(2)} of the 320"):
        lf.lexical_floor(only, labels, groups, SMALL)
    but = [("" if f == 2 else "ls -la") for f in folds]              # the other way round every fold can train
    assert lf.lexical_floor(but, labels, groups, SMALL)["rows_without_features"] == folds.count(2)
    with pytest.raises(ValueError, match="a text that holds no word"):       # the word analyzer's own wording
        lf.lexical_floor(["!!! ???"] * 320, labels, groups, dict(SMALL, analyzer="word"))
    with pytest.raises(ValueError, match="a text of fewer than 2 words"):    # one word each, and two are needed
        lf.lexical_floor(["make"] * 320, labels, groups, dict(SMALL, analyzer="word", ngram=[2, 3]))


def test_the_fold_mean_is_the_headline_and_the_pooled_value_is_given_at_the_records_penalty_only():
    """Each fold reads one half and the pooled ranking reads 0.26: the fault of version 0.3.1's headline. The pooled
    value is still computed as it was, and printed, at the research record's penalty; at any other it is not given."""
    texts, labels, groups = _group_label_rows()
    r = lf.lexical_floor(texts, labels, groups, SMALL)
    assert r["per_fold"] == [0.5] * 5 and r["fold_mean_auroc"] == 0.5
    assert r["fold_mean_interval_95"] is None                       # five folds of one value: no spread, no interval
    rec = r["record_metric"]
    assert rec["pooled_auroc"] < 0.4                                # the pooled value is computed as before ...
    scores, y = np.asarray(r["scores"]), np.asarray(labels)
    assert rec["pooled_auroc"] == lf.auroc_rank(scores[y == 1], scores[y == 0])
    ci = lf.cluster_bootstrap_auroc_ci(scores, labels, groups, B=SMALL["bootstrap_B"], seed=0)
    assert rec["interval_95"] == [ci["lo"], ci["hi"]]              # ... and so is its interval
    assert 0.0 <= rec["pooled_control_auroc"] <= 1.0
    lines = lf.report_lines(r)
    head = next(i for i, line in enumerate(lines) if line.startswith("grouped AUROC (fold mean)   0.5000"))
    assert lines[head - 1] == "penalty                     fixed, l2 = 0.0001 (the research record's setting)"
    pooled = next(line for line in lines if line.startswith("pooled AUROC"))
    assert pooled.startswith(f"pooled AUROC                {rec['pooled_auroc']:.4f}   95% interval")
    assert "the research record's metric, all folds ranked together" in pooled
    assert lines.index(pooled) > head and r["warnings"] == []
    for other in (dict(SMALL, l2=1e-3), dict(SMALL, l2=None)):      # another fixed penalty, and the chosen one
        q = lf.lexical_floor(texts, labels, groups, other, control=False)
        assert q["record_metric"] is None and q["fold_mean_auroc"] == 0.5
        assert not any(line.startswith("pooled AUROC") for line in lf.report_lines(q))


def test_thin_folds_and_rare_labels_are_warned_about():
    """Section 6, item 6 of the floor plan: a largest fold more than twice the smallest, a label with fewer than ten
    rows in all, a fold with fewer than two rows of a label."""
    def blocks(*sizes):
        return [f for f, n in enumerate(sizes) for _ in range(n)]

    assert lf.fold_warnings([0, 1] * 50, [i % 5 for i in range(100)], 5) == []
    sizes = lf.fold_warnings([0, 1] * 50, blocks(60, 10, 10, 10, 10), 5)
    assert sizes == ["warning: the folds are unequal, 10 to 60 rows (a group is kept whole, and one is large): the "
                     "fold mean weighs a small fold as much as a large one."]
    assert lf.fold_warnings([0, 1] * 50, blocks(28, 18, 18, 18, 18), 5) == []        # under twice the smallest
    assert len(lf.fold_warnings([0, 1] * 50, blocks(38, 18, 18, 18, 8), 5)) == 1    # 38 against 8
    assert len(lf.fold_warnings([0, 1] * 50, blocks(26, 22, 22, 20, 10), 5)) == 1   # 26 against 10: over twice
    assert lf.fold_warnings([0, 1] * 50, blocks(20, 24, 24, 20, 12), 5) == []       # 24 against 12: twice, not more
    labels = [0] * 100
    for i in (0, 5, 10, 11):
        labels[i] = 1                                               # four positives: three in fold 0, one in fold 1
    rare = lf.fold_warnings(labels, [i % 5 for i in range(100)], 5)
    assert rare == ["warning: only 4 positive rows in all: every number here rests on them, and the interval is "
                    "not to be trusted with so few.",
                    "warning: folds 1, 2, 3, 4 hold fewer than 2 positive rows: their AUROC is n/a or rests on one row."]
    one = [0] * 100
    for i in range(0, 100, 5):
        one[i] = 1                                                  # twenty positives: fold 0 is all of them
    said = lf.fold_warnings(one, [i % 5 for i in range(100)], 5)
    assert said == ["warning: folds 1, 2, 3, 4 hold fewer than 2 positive rows: their AUROC is n/a or rests on one row.",
                    "warning: fold 0 holds fewer than 2 negative rows: its AUROC is n/a or rests on one row."]
    texts, _, groups = _rows(n_groups=20, per=8)
    y = [0] * 160
    for i in (0, 9, 17, 30, 44, 58, 90, 131):
        y[i] = 1
    r = lf.lexical_floor(texts, y, groups, SMALL, control=False)
    assert r["warnings"][0] == ("warning: only 8 positive rows in all: every number here rests on them, and the "
                                "interval is not to be trusted with so few.")
    assert r["warnings"][0] in lf.report_lines(r)
    assert lf.lexical_floor(*_rows(), SMALL)["warnings"] == []


def test_identical_rows_tie_exactly_whatever_their_position():
    """Every text the same: each fold's rows must share one score. Probabilities split them by position in the
    tensor (per fold 0.537 in file order, 0.200 with the positives last); logits do not."""
    rng = random.Random(0)
    labels = []
    for _ in range(300):
        labels.append(int(rng.random() < 0.3))
        rng.random()
    texts, groups = ["ls -la"] * 300, [f"g{i // 10}" for i in range(300)]
    pos_last = sorted(range(300), key=lambda i: labels[i])
    runs = [lf.lexical_floor(texts, labels, groups, SMALL),
            lf.lexical_floor(texts, [labels[i] for i in pos_last], [groups[i] for i in pos_last], SMALL)]
    for r, gs in zip(runs, (groups, [groups[i] for i in pos_last])):
        assert r["per_fold"] == [0.5] * 5
        folds, scores = lf.grouped_kfold(gs, 5, 0), np.asarray(r["scores"])
        assert all(len(set(scores[np.asarray(folds) == f])) == 1 for f in range(5))
    pooled = [r["record_metric"]["pooled_auroc"] for r in runs]
    assert abs(pooled[0] - pooled[1]) < 1e-3                        # 0.4295 vs 0.3725 on probabilities


def test_a_permuted_control_that_cannot_be_fitted_is_reported_not_fatal(tmp_path, capsys):
    groups = [f"g{i // 10}" for i in range(200)]
    labels = [int(i in (30, 50)) for i in range(200)]              # two positives, in groups g3 and g5
    texts = [("bad row " if y else "fine row ") + str(i) for i, y in enumerate(labels)]
    one_label = lambda folds: any(len({labels[i] for i in tr}) < 2 for _, tr, _ in lf.fold_splits(folds))
    assert not one_label(lf.grouped_kfold(groups, 5, 0)) and one_label(lf.permuted_grouping(groups, 5, 1))
    r = lf.lexical_floor(texts, labels, groups, SMALL)
    assert r["permuted_control_auroc"] is None and "permuted control folds, fold" in r["permuted_control_reason"]
    assert 0.0 <= r["fold_mean_auroc"] <= 1.0 and r["permuted_control_values"] is None and r["control_gap"] is None
    assert any(line.startswith("permuted control AUROC      not computed: permuted control folds")
               for line in lf.report_lines(r))
    p = _write(tmp_path / "rows.jsonl", (texts, labels, groups))
    assert lf.main([str(p), "--json", "--quiet", "--bootstrap-draws", "50"] + FAST) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["permuted_control_auroc"] is None and out["permuted_control_reason"] and "fold_mean_auroc" in out
    good = lf.lexical_floor(*_rows(n_groups=20, per=8), SMALL)
    assert good["permuted_control_reason"] is None and good["permuted_control_auroc"] is not None


@pytest.mark.parametrize("key,value", [("n_folds", 1), ("n_folds", 2.5), ("n_folds", "5"), ("n_folds", True),
                                       ("cap_bytes", 0), ("cap_bytes", -1), ("cap_bytes", 2.5), ("dim", 0),
                                       ("bootstrap_B", 0), ("max_iter", 0), ("batch_rows", 0), ("max_threads", 0),
                                       ("fold_seed", None), ("perm_seed", None), ("fold_seed", 1.0),
                                       ("hash_seed", "x"), ("bootstrap_seed", -1), ("bootstrap_seed", None),
                                       ("l2", -1.0), ("l2", float("nan")), ("l2", "1e-4"), ("l2", True),
                                       ("control_shuffles", 0), ("control_shuffles", 1.5), ("control_shuffles", None),
                                       ("backend", "jax"), ("backend", None), ("backend", "Torch")])
def test_every_setting_value_is_checked_by_name(key, value):
    with pytest.raises(ValueError, match=rf"^{key} must be"):
        lf.resolve_settings({key: value})


def test_numpy_setting_values_are_accepted_and_kept_json_ready():
    s = lf.resolve_settings({"n_folds": np.int64(3), "l2": np.float32(0.5), "fold_seed": -4})
    assert s["n_folds"] == 3 and type(s["n_folds"]) is int and type(s["l2"]) is float and s["fold_seed"] == -4
    json.dumps(s)
    d = lf.resolve_settings()
    assert d["l2"] is None and d["control_shuffles"] == 3 and json.loads(json.dumps(d))["l2"] is None
    assert lf.resolve_settings({"l2": None})["l2"] is None and lf.resolve_settings({"l2": 0})["l2"] == 0.0


def test_a_none_label_and_a_non_string_text_are_refused_by_row():
    texts, labels, groups = _rows(n_groups=10)
    with pytest.raises(ValueError, match=r"label must be 0 or 1, found None at row 2"):
        lf.lexical_floor(texts, labels[:2] + [None] + labels[3:], groups, SMALL)
    for bad in (None, 5, b"cat x.py"):
        with pytest.raises(TypeError, match=rf"text must be a str; row 4 is {type(bad).__name__}"):
            lf.lexical_floor(texts[:4] + [bad] + texts[5:], labels, groups, SMALL)


def test_a_json_out_that_cannot_be_written_is_refused_before_the_fit(tmp_path, capsys):
    p = _write(tmp_path / "rows.jsonl", _rows(n_groups=20, per=8))
    assert lf.main([str(p), "--json-out", str(tmp_path / "no_such_folder" / "out.json")]) == 2
    err = capsys.readouterr().err
    assert "no_such_folder does not exist" in err and "fitting fold" not in err and "hashing" not in err
    assert lf.main([str(p), "--json-out", str(tmp_path)]) == 2
    assert "is a folder; give a file name" in capsys.readouterr().err
    assert lf.main([str(tmp_path), "--quiet"]) == 2
    assert "is a folder; give the JSON-lines file" in capsys.readouterr().err


def test_an_output_file_that_is_the_rows_file_is_refused_and_the_rows_are_kept(tmp_path, capsys):
    """--json-out or --folds-out naming the rows file wrote over the rows and exited 0. Each is refused before
    anything is written, by the spellings of the path tried here and a hard link to it, and so is one file named
    for both outputs by one spelling, where the result wrote over the folds."""
    p = _write(tmp_path / "rows.jsonl", _rows(n_groups=20, per=8))
    before = p.read_bytes()
    (tmp_path / "sub").mkdir()
    spellings = [str(p), str(tmp_path / "sub" / ".." / "rows.jsonl")]
    if sys.platform == "win32":
        spellings.append(str(tmp_path / "ROWS.JSONL"))
    link = tmp_path / "link.jsonl"
    try:
        os.link(p, link)
        spellings.append(str(link))
    except OSError:                                   # a file system without hard links
        pass
    fast = ["--quiet", "--l2", "1e-4", "--no-control"]
    for out in spellings:
        for extra in (["--json-out", out], ["--folds-out", out, "--folds-only"], ["--folds-out", out]):
            assert lf.main([str(p), *fast, *extra]) == 2
            err = capsys.readouterr().err
            assert f"{extra[0]} {out} is the rows file. Give another file name" in err
            assert p.read_bytes() == before
    one = tmp_path / "one.json"
    assert lf.main([str(p), *fast, "--json-out", str(one), "--folds-out", str(one)]) == 2
    assert f"--json-out and --folds-out both name {one}" in capsys.readouterr().err and not one.exists()
    folds = tmp_path / "folds.jsonl"
    assert lf.main([str(p), *fast, "--json-out", str(one), "--folds-out", str(folds)]) == 0      # two files: written
    assert json.loads(one.read_text(encoding="utf-8"))["n_rows"] == 160
    assert len(folds.read_text(encoding="utf-8").splitlines()) == 160 and p.read_bytes() == before


# ---------------------------------------------------------------- folds out, compare, top n-grams, no control, gap


def _scored(path, rows, scores, field="my_score"):
    path.write_text("".join(json.dumps({"text": t, "label": y, "group": g, field: s}) + "\n"
                            for t, y, g, s in zip(*rows, scores)), encoding="utf-8")
    return path


def test_the_result_carries_the_grouped_and_the_control_folds():
    texts, labels, groups = _rows(n_groups=20, per=8)
    r = lf.lexical_floor(texts, labels, groups, SMALL)
    assert r["folds"] == lf.grouped_kfold(groups, 5, 0) == lf.floor_folds(groups)
    assert r["control_folds"] == [lf.permuted_grouping(groups, 5, 1)]
    assert r["control_gap"] == r["permuted_control_auroc"] - r["fold_mean_auroc"]
    with pytest.raises(ValueError, match="cannot fill"):
        lf.floor_folds(groups[:8])


def test_folds_out_writes_one_row_per_input_row_and_folds_only_skips_the_fit(tmp_path, capsys):
    rows = _rows(n_groups=20, per=8)
    p = _write(tmp_path / "rows.jsonl", rows)
    out = tmp_path / "folds.jsonl"
    assert lf.main([str(p), "--folds-out", str(out), "--folds-only"]) == 0
    cap = capsys.readouterr()
    assert "hashing" not in cap.err and "wrote the 5 grouped folds of 160 rows" in cap.out
    written = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [w["row"] for w in written] == list(range(160)) and [w["group"] for w in written] == rows[2]
    assert [w["fold"] for w in written] == lf.grouped_kfold(rows[2], 5, 0)
    assert lf.main([str(p), "--folds-only"]) == 2
    assert "give --folds-out FILE" in capsys.readouterr().err
    assert lf.main([str(p), "--folds-out", str(tmp_path / "none" / "f.jsonl")]) == 2
    assert "does not exist" in capsys.readouterr().err


def test_json_out_carries_the_folds_and_json_leaves_the_per_row_lists_out(tmp_path, capsys):
    p = _write(tmp_path / "rows.jsonl", _rows(n_groups=20, per=8))
    assert lf.main([str(p), "--json", "--quiet", "--json-out", str(tmp_path / "o.json"), "--bootstrap-draws", "50"]) == 0
    printed = json.loads(capsys.readouterr().out)
    saved = json.loads((tmp_path / "o.json").read_text(encoding="utf-8"))
    assert not set(lf.PER_ROW) & set(printed)
    assert len(saved["scores"]) == len(saved["folds"]) == 160 and [len(f) for f in saved["control_folds"]] == [160] * 3


def test_the_gap_line_states_the_control_minus_the_fold_mean_to_three_decimals():
    texts, labels, groups = _rows(text_signal=False, group_signal=True, seed=1)
    r = lf.lexical_floor(texts, labels, groups, SMALL)
    lines = lf.report_lines(r)
    i = next(k for k, line in enumerate(lines) if line.startswith("permuted control AUROC"))
    gap = r["permuted_control_auroc"] - r["fold_mean_auroc"]
    assert lines[i + 1] == (f"gap                         {gap:+.3f}   a split that ignores groups would report "
                            f"{gap:.3f} higher")
    assert "group ids shuffled across rows" in lines[i] and lines[i].startswith(
        f"permuted control AUROC      {r['permuted_control_auroc']:.3f}   one shuffle")
    assert lf.gap_line(dict(r, control_gap=-0.0312)).endswith("would report 0.031 lower")
    assert lf.gap_line(dict(r, control_gap=0.0004)) == ("gap                         +0.000   a split that ignores "
                                                         "groups would report the same, to three decimals")
    assert lf.gap_line(dict(r, control_gap=None)) is None


def test_no_control_skips_it_says_so_and_leaves_the_grouped_result_alone(tmp_path, capsys):
    rows = _rows(n_groups=20, per=8)
    full = lf.lexical_floor(*rows, SMALL)
    skipped = lf.lexical_floor(*rows, SMALL, control=False)
    assert skipped["scores"] == full["scores"] and skipped["fold_mean_interval_95"] == full["fold_mean_interval_95"]
    assert skipped["record_metric"]["pooled_control_auroc"] is None and full["record_metric"]["pooled_control_auroc"] > 0
    assert skipped["permuted_control_auroc"] is None and skipped["permuted_control_skipped"]
    assert skipped["control_folds"] is None and skipped["control_gap"] is None
    lines = lf.report_lines(skipped)
    assert any(line.startswith("permuted control AUROC      not computed: skipped on request") for line in lines)
    assert not any(line.startswith("gap ") for line in lines)
    p = _write(tmp_path / "rows.jsonl", rows)
    assert lf.main([str(p), "--no-control", "--quiet"] + FAST) == 0
    assert "skipped on request (--no-control" in capsys.readouterr().out


def test_the_command_compares_a_score_field_and_refuses_a_bad_one(tmp_path, capsys):
    rows = _rows(n_groups=20, per=8)
    rng = random.Random(3)
    scores = [y + 0.01 * rng.random() for y in rows[1]]           # a model that knows the labels: no fair score
    p = _scored(tmp_path / "rows.jsonl", rows, scores)
    assert lf.main([str(p), "--compare", "my_score", "--quiet", "--json-out", str(tmp_path / "o.json"),
                    "--bootstrap-draws", "1"]) == 0               # the comparison needs no redraws
    out = capsys.readouterr().out
    assert "compare: my_score against the floor" in out and "held-out prediction" in out
    assert "the my_score" not in out and "measured on made-up sets" in out
    saved = json.loads((tmp_path / "o.json").read_text(encoding="utf-8"))
    c = saved["compare"]
    assert c["floor"]["fold_mean_auroc"] == saved["fold_mean_auroc"] and c["model"]["fold_mean_auroc"] == 1.0
    # the verdict is slow: a model that ranks every fold perfectly leads a floor near 0.95 by about 0.05, and on five
    # folds of 32 rows that is not shown (the interval holds zero), so no winner is named
    assert c["verdict"] == "neither" and c["difference"]["interval_95"][0] < 0 < c["difference"]["fold_mean"]
    assert 0.93 < saved["fold_mean_auroc"] < 0.96 and saved["n_rows"] == 160     # the README's note cites this case
    assert "verdict: these rows do not show a difference between my_score and the floor (a t test" in out
    for bad, msg in (('"high"', "is 'high'"), ("true", "is True"), ("NaN", "is nan"), ("null", "is None")):
        body = p.read_text(encoding="utf-8").splitlines()
        body[3] = body[3].replace(f"{json.loads(body[3])['my_score']}", bad)
        p.write_text("\n".join(body) + "\n", encoding="utf-8")
        assert lf.main([str(p), "--compare", "my_score", "--quiet"] + FAST) == 2
        err = capsys.readouterr().err
        assert "rows.jsonl:4: the score 'my_score'" in err and msg in err and "hashing" not in err
        p = _scored(tmp_path / "rows.jsonl", rows, scores)
    assert lf.main([str(p), "--compare", "other", "--quiet"]) == 2
    assert "no field 'other' to compare" in capsys.readouterr().err


def test_the_command_prints_top_ngrams_with_visible_whitespace(tmp_path, capsys):
    p = _write(tmp_path / "rows.jsonl", _rows(n_groups=20, per=8))
    assert lf.main([str(p), "--top-ngrams", "3", "--quiet"] + FAST) == 0
    out = capsys.readouterr().out
    assert "top n-grams:" in out and "grouped folds, toward label 1" in out and "marked control only" in out
    assert "group memory only" not in out and "Not by itself a sign of group memory" in out
    assert "·" in out and "lexical_floor.ngrams" not in out
    with pytest.raises(SystemExit):
        lf.main([str(p), "--top-ngrams", "0"])
    with pytest.raises(ValueError, match="top_ngrams must be"):
        lf.lexical_floor(*_rows(n_groups=10), SMALL, top_ngrams=-1)


def test_memory_running_out_in_the_control_keeps_the_grouped_result(monkeypatch, tmp_path, capsys):
    rows = _rows(n_groups=20, per=8)
    orig = lf.out_of_fold

    def fail_control(store, labels, folds, s, name="grouped", *rest, **kw):
        if name.startswith("permuted"):
            raise RuntimeError("[enforce fail at alloc_cpu.cpp:114] DefaultCPUAllocator: not enough memory: you "
                               "tried to allocate 1073741824 bytes.")
        return orig(store, labels, folds, s, name, *rest, **kw)

    monkeypatch.setattr(lf, "out_of_fold", fail_control)
    r = lf.lexical_floor(*rows, SMALL)
    assert r["permuted_control_auroc"] is None and "memory ran out during its fits" in r["permuted_control_reason"]
    assert r["fold_mean_auroc"] == lf.lexical_floor(*rows, SMALL, control=False)["fold_mean_auroc"]

    def fail_all(*a, **k):
        raise MemoryError()

    monkeypatch.setattr(lf, "out_of_fold", fail_all)
    p = _write(tmp_path / "rows.jsonl", rows)
    assert lf.main([str(p), "--quiet"]) == 1
    assert "lexical-floor: error: memory ran out before the grouped results were complete" in capsys.readouterr().err

    def paging(*a, **k):
        err = OSError(22, "The paging file is too small for this operation to complete")
        err.winerror = 1455
        raise err

    monkeypatch.setattr(lf, "out_of_fold", paging)
    assert lf.main([str(p), "--quiet"]) == 1
    assert "memory ran out" in capsys.readouterr().err

    def bad_allocation(*a, **k):                      # what torch's backward raised under a memory cap on Windows
        raise RuntimeError("bad allocation")

    monkeypatch.setattr(lf, "out_of_fold", bad_allocation)
    assert lf.main([str(p), "--quiet"]) == 1
    assert "memory ran out" in capsys.readouterr().err

    def other(*a, **k):
        raise RuntimeError("not a memory problem")

    monkeypatch.setattr(lf, "out_of_fold", other)
    with pytest.raises(RuntimeError, match="not a memory problem"):
        lf.main([str(p), "--quiet"])


def test_messages_and_help_name_the_installed_command(capsys):
    with pytest.raises(SystemExit):
        lf.main(["--help"])
    out = capsys.readouterr().out
    assert out.startswith("usage: lexical-floor") and "python -m lexical_floor rows.jsonl" in out
    assert "lexical_floor.py" not in out and "TIME_NOTE" not in out


def test_the_package_and_the_command_need_only_numpy(tmp_path):
    """torch, the benchmark's packages, scikit-learn and scipy blocked as if not installed: import, call and run
    the command anyway; asking for the torch backend then fails with a message that says how to install it."""
    rows = _rows(n_groups=10, per=6)
    _scored(tmp_path / "scored.jsonl", rows, [0.5] * 60)
    code = ("import sys\n"
            "for m in ('torch', 'pandas', 'pyarrow', 'zstandard', 'huggingface_hub', 'sklearn', 'scipy'):\n"
            "    sys.modules[m] = None\n"
            "import json\n"
            "import lexical_floor\n"
            "from lexical_floor.floor import main\n"
            f"texts, labels, groups = json.loads({json.dumps(json.dumps(rows))})\n"
            "r = lexical_floor.lexical_floor(texts, labels, groups, {'dim': 1 << 12, 'bootstrap_B': 100})\n"
            "print('call', r['settings']['backend'], round(r['fold_mean_auroc'], 4), len(r['scores']))\n"
            f"rc = main([{str(tmp_path / 'scored.jsonl')!r}, '--compare', 'my_score', '--top-ngrams', '2', '--quiet',\n"
            "           '--bootstrap-draws', '100'])\n"
            f"rc_torch = main([{str(tmp_path / 'scored.jsonl')!r}, '--quiet', '--backend', 'torch'])\n"
            "print('rc', rc, rc_torch, any(sys.modules.get(m) is not None for m in ('torch', 'pandas', 'scipy')))\n")
    out = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, encoding="utf-8",
                         cwd=Path(lf.__file__).resolve().parents[1])
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().endswith("rc 0 2 False") and "verdict:" in out.stdout and "call numpy" in out.stdout
    assert "lexical-floor: error: the torch backend needs torch" in out.stderr
    assert "python -m pip install torch" in out.stderr and "hashing" not in out.stderr


def test_fewer_than_100_redraws_leave_only_the_records_pooled_value_without_an_interval(tmp_path, capsys):
    """Until 2026-11-30 `--bootstrap-draws 1` printed "95% interval 0.528 to 0.528" beside a score of 0.5938. Since
    0.4.0 the redraws serve only the record's pooled value; the headline's interval is a t interval over the folds."""
    rows = _rows(n_groups=20, per=8)
    few = lf.lexical_floor(*rows, dict(SMALL, bootstrap_B=99))
    assert few["record_metric"]["interval_95"] is None and few["fold_mean_interval_95"] is not None
    line = next(x for x in lf.report_lines(few) if x.startswith("pooled AUROC"))
    assert "no interval (bootstrap_B is 99; one needs 100 redraws of whole groups)" in line and "95%" not in line
    enough = lf.lexical_floor(*rows, dict(SMALL, bootstrap_B=100))
    rec = enough["record_metric"]
    assert rec["interval_95"][0] <= rec["pooled_auroc"] <= rec["interval_95"][1]
    assert enough["scores"] == few["scores"] and rec["pooled_auroc"] == few["record_metric"]["pooled_auroc"]
    assert enough["fold_mean_interval_95"] == few["fold_mean_interval_95"]     # the headline's interval needs no redraw
    p = _write(tmp_path / "rows.jsonl", rows)
    assert lf.main([str(p), "--quiet", "--bootstrap-draws", "1"] + FAST) == 0
    out = capsys.readouterr().out
    assert "no interval (bootstrap_B is 1;" in out
    head = next(x for x in out.splitlines() if x.startswith("grouped AUROC (fold mean)"))
    assert "95% interval" in head and "t over the folds" in head


def test_the_headline_has_no_interval_when_fewer_than_two_folds_hold_both_labels():
    texts, _, groups = _rows(n_groups=20, per=8)
    folds = lf.floor_folds(groups)
    y = [int(f == 3) for f in folds]                                # fold 3 holds positives only ...
    for i in [k for k, f in enumerate(folds) if f == 2][:6]:
        y[i] = 1                                                    # ... fold 2 both labels, the others negatives only
    r = lf.lexical_floor(texts, y, groups, SMALL, control=False)
    assert [a is None for a in r["per_fold"]] == [True, True, False, True, True]
    assert r["fold_mean_auroc"] == r["per_fold"][2] and r["fold_mean_interval_95"] is None
    line = next(x for x in lf.report_lines(r) if x.startswith("grouped AUROC (fold mean)"))
    assert "no interval (fewer than two folds hold both labels)" in line
    none = dict(r, fold_mean_auroc=None, per_fold=[None] * 5)
    assert "n/a (no fold holds both labels)" in next(x for x in lf.report_lines(none) if x.startswith("grouped AUROC"))


def test_a_score_too_large_for_a_float_is_refused_in_one_line(tmp_path, capsys):
    """Until 2026-11-30 an integer score of 2**64 or more ended the command in a traceback."""
    rows = _rows(n_groups=20, per=8)
    for big, code in ((2 ** 64, 0), (2 ** 70, 0), (10 ** 400, 2)):   # the first two are finite as floats
        p = _scored(tmp_path / f"s{code}{len(str(big))}.jsonl", rows, [float(y) for y in rows[1]][:-1] + [big])
        assert lf.main([str(p), "--compare", "my_score", "--quiet"] + FAST) == code, big
        err = capsys.readouterr().err
        assert "Traceback" not in err and (code == 0 or ("must be a finite number" in err and len(err) < 400))
    from lexical_floor import compare
    floor = lf.lexical_floor(*rows, SMALL)
    with pytest.raises(ValueError, match="too large for a float"):
        compare([0.0] * (len(rows[1]) - 1) + [10 ** 400], rows[1], rows[2], floor)


def test_a_text_and_a_value_that_read_alike_are_not_made_one_group(tmp_path):
    """Found by an outside tester, 2026-11-30: a group given as 1 and a group given as "1" became one group."""
    p = tmp_path / "g.jsonl"
    rows = [{"text": "cat a", "label": 1, "group": 1}, {"text": "cat b", "label": 0, "group": 2},
            {"text": "cat c", "label": 0, "group": "1"}]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(ValueError) as refused:
        lf.read_rows(p)
    said = str(refused.value)
    assert "g.jsonl:3: the group '1' and the group at" in said and "g.jsonl:1 are a text and a value" in said
    rows[2]["group"] = 1                                             # one type: one group, as before
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert lf.read_rows(p)[2] == ["1", "2", "1"]
    rows = [{"text": "a", "label": 1, "group": {"repo": "x", "day": 3}},
            {"text": "b", "label": 0, "group": {"day": 3, "repo": "x"}}]      # one object, its keys in another order
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    groups = lf.read_rows(p)[2]
    assert groups[0] == groups[1] == '{"day": 3, "repo": "x"}'
    p.write_text('{"text": "a", "label": 1, "group": "g1"}\n{"text": "b", "label": 0, "group": NaN}\n',
                 encoding="utf-8")                                   # Python's json reads a bare NaN
    with pytest.raises(ValueError, match=r"g.jsonl:2: the group field 'group' is NaN; every row needs a group"):
        lf.read_rows(p)
    p.write_text('{"text": "a", "label": 1, "group": null}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="is null; every row needs a group"):
        lf.read_rows(p)


def test_a_group_that_is_none_or_nan_is_refused_from_python_too():
    """Until 2026-11-30 a NaN group id made every such row a group of its own (120 groups where there were 31)."""
    texts, labels, groups = _rows(n_groups=20, per=8)
    for nothing in (None, float("nan"), np.float64("nan"), np.float32("nan")):
        bad = list(groups)
        bad[7] = nothing
        with pytest.raises(ValueError, match="every row needs a group; row 7 has"):
            lf.lexical_floor(texts, labels, bad, SMALL)
        with pytest.raises(ValueError, match="every row needs a group; row 7 has"):
            lf.floor_folds(bad)
    assert len(lf.floor_folds([0.5 if g == groups[0] else g for g in groups])) == len(groups)    # a number is a group


def test_a_fit_that_stops_at_its_iteration_limit_is_counted_and_said():
    """Until 2026-11-30 a fit that ran out of iterations carried no flag."""
    rows = _rows(n_groups=20, per=8)
    cut = lf.lexical_floor(*rows, dict(SMALL, max_iter=1))
    assert cut["fits_stopped_at_max_iter"] == {"grouped": 5, "permuted control": 5}
    said = [x for x in lf.report_lines(cut) if "used every iteration or evaluation allowed (max_iter 1)" in x]
    assert len(said) == 2 and said[0].startswith("warning: 5 of the 5 grouped fits")
    three = lf.lexical_floor(*rows, dict(SMALL, max_iter=1, control_shuffles=3))
    assert three["fits_stopped_at_max_iter"] == {"grouped": 5, "permuted control": 15}
    assert any(x.startswith("warning: 15 of the 15 permuted control fits") for x in lf.report_lines(three))
    full = lf.lexical_floor(*rows, SMALL)
    assert full["fits_stopped_at_max_iter"] == {"grouped": 0, "permuted control": 0}
    assert not any("may not have converged" in x for x in lf.report_lines(full))
    assert lf.lexical_floor(*rows, SMALL, control=False)["fits_stopped_at_max_iter"]["permuted control"] == 0
    assert "a higher max_iter (--max-iter) lets them finish" in said[0]
    # each half of the rule on its own (with max_iter 1 both limits are 1, so the run above cannot tell them apart)
    assert lf.stopped_at_limit({"n_iter": 100, "func_evals": 101}, 100)          # every iteration
    assert lf.stopped_at_limit({"n_iter": 60, "func_evals": 125}, 100)           # every evaluation: 100 * 5 // 4
    assert not lf.stopped_at_limit({"n_iter": 99, "func_evals": 124}, 100)
    assert not lf.stopped_at_limit({}, 100)


def test_the_command_takes_the_iteration_limit_its_warning_names(tmp_path, capsys):
    p = _write(tmp_path / "rows.jsonl", _rows(n_groups=20, per=8))
    assert lf.main([str(p), "--quiet", "--max-iter", "1"] + FAST) == 0
    out = capsys.readouterr().out
    assert "warning: 5 of the 5 grouped fits used every iteration or evaluation allowed (max_iter 1)" in out
    assert lf.main([str(p), "--quiet", "--json", "--max-iter", "250"] + FAST) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["settings"]["max_iter"] == 250 and r["fits_stopped_at_max_iter"] == {"grouped": 0, "permuted control": 0}
    with pytest.raises(SystemExit):
        lf.main([str(p), "--max-iter", "0"])


def test_the_command_takes_a_backend_and_enables_faulthandler(tmp_path, capsys):
    p = _write(tmp_path / "rows.jsonl", _rows(n_groups=20, per=8))
    assert lf.main([str(p), "--json", "--quiet", "--bootstrap-draws", "50", "--backend", "numpy"] + FAST) == 0
    assert json.loads(capsys.readouterr().out)["settings"]["backend"] == "numpy"
    with pytest.raises(SystemExit):
        lf.main([str(p), "--backend", "jax"])
    assert "invalid choice: 'jax'" in capsys.readouterr().err
    code = ("import faulthandler, sys\n"
            "from lexical_floor.floor import main\n"
            "try:\n    main(['-h'])\nexcept SystemExit:\n    pass\n"
            "print('enabled', faulthandler.is_enabled())\n"
            "sys.stderr = None\n"                            # no stderr at all: main must still run
            "try:\n    main(['-h'])\nexcept SystemExit:\n    pass\n"
            "print('still ran')\n")
    out = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, encoding="utf-8",
                         cwd=Path(lf.__file__).resolve().parents[1])
    assert out.returncode == 0, out.stderr
    assert "enabled True" in out.stdout and out.stdout.strip().endswith("still ran")


def test_the_command_marks_no_n_gram_when_the_penalty_is_chosen(tmp_path, capsys):
    p = _write(tmp_path / "rows.jsonl", _rows(n_groups=20, per=8))
    assert lf.main([str(p), "--top-ngrams", "3", "--quiet", "--control-shuffles", "1"]) == 0
    out = capsys.readouterr().out
    assert "permuted control, toward label 1" in out and "no entry is marked control only" in out
    assert "marked control only, largest gain" not in out and "Not by itself a sign of group memory" not in out


def test_one_number_written_two_ways_is_not_made_two_groups(tmp_path, capsys):
    """Found by an outside tester, 2026-12-02: ids written 7 in some rows and 7.0 in others (two exports joined)
    became two groups on the command line, where Python holds them equal."""
    p = tmp_path / "g.jsonl"
    p.write_text('{"text": "cat a", "label": 1, "group": 7}\n{"text": "cat b", "label": 0, "group": 8}\n'
                 '{"text": "cat c", "label": 0, "group": 7.0}\n', encoding="utf-8")
    with pytest.raises(ValueError) as refused:
        lf.read_rows(p)
    said = str(refused.value)
    assert "g.jsonl:3: the group 7.0 and the group 7 at" in said
    assert "g.jsonl:1 are one value written two ways" in said and "write it one way" in said
    assert lf.main([str(p), "--quiet"]) == 2 and "one value written two ways" in capsys.readouterr().err
    p.write_text('{"text": "a", "label": 1, "group": 7.0}\n{"text": "b", "label": 0, "group": 7.0}\n'
                 '{"text": "c", "label": 0, "group": 7.5}\n{"text": "d", "label": 0, "group": 8}\n',
                 encoding="utf-8")                                   # each id one way: read as before, as its text
    assert lf.read_rows(p)[2] == ["7.0", "7.0", "7.5", "8"]
    p.write_text('{"text": "a", "label": 1, "group": ["x", 2]}\n{"text": "b", "label": 0, "group": ["x", 2.0]}\n',
                 encoding="utf-8")                                   # inside a list too
    with pytest.raises(ValueError, match=r"the group \[\"x\", 2.0\] and the group \[\"x\", 2\] at"):
        lf.read_rows(p)
    p.write_text('{"text": "a", "label": 1, "group": true}\n{"text": "b", "label": 0, "group": 1}\n'
                 '{"text": "c", "label": 0, "group": "7.0"}\n{"text": "d", "label": 0, "group": "7"}\n',
                 encoding="utf-8")                                   # two JSON values, and two texts: four groups
    assert lf.read_rows(p)[2] == ["true", "1", "7.0", "7"]


def test_folds_that_all_read_the_same_value_get_no_interval():
    """Found by an outside tester, 2026-12-02: texts cut to the same three bytes scored every row alike, and the
    report printed "0.5000   95% interval 0.500 to 0.500"."""
    _, labels, groups = _rows(n_groups=20, per=8)
    r = lf.lexical_floor(["cat same"] * len(labels), labels, groups, SMALL, control=False)
    assert r["per_fold"] == [0.5] * 5 and r["fold_mean_auroc"] == 0.5 and r["fold_mean_interval_95"] is None
    line = next(x for x in lf.report_lines(r) if x.startswith("grouped AUROC"))
    assert line.endswith("0.5000   no interval (the folds that hold both labels all read the same value, so they show "
                         "no spread to make one from)")


def test_redraws_that_all_read_the_same_value_give_the_pooled_value_no_interval():
    """Found by the main session on 2026-12-02, after the fix above: at the record's penalty the pooled line still
    printed "0.5000   95% interval 0.500 to 0.500 (whole groups redrawn)" when every row had the same score (the
    same text in every row, and the same share of each label in every fold), since every redraw then reads 0.5."""
    labels, groups = [0, 1] * 20, [f"g{i // 2}" for i in range(40)]
    r = lf.lexical_floor(["the same text"] * 40, labels, groups, SMALL, control=False)
    rec = r["record_metric"]
    assert len(set(r["scores"])) == 1 and rec["pooled_auroc"] == 0.5 and rec["interval_95"] is None
    line = next(x for x in lf.report_lines(r) if x.startswith("pooled AUROC"))
    assert "0.5000   no interval (every redraw of whole groups read the same value" in line and "95%" not in line
    # Found by a check of that fix, the same day: it compared the redraws' spread with 0, and the spread of equal
    # values that are not a sum of halves can compute as about 1e-16. Forty groups of the same four rows read 2/3 in
    # every redraw, and the line read "0.6667   95% interval 0.667 to 0.667 (whole groups redrawn)".
    four = [("the same text here", 1), ("the same text here", 0), ("the same text here", 0), ("quite another line", 0)]
    texts, labels = [t for _ in range(40) for t, _ in four], [y for _ in range(40) for _, y in four]
    r = lf.lexical_floor(texts, labels, [f"g{i // 4}" for i in range(160)], SMALL, control=False)
    rec = r["record_metric"]
    assert abs(rec["pooled_auroc"] - 2 / 3) < 1e-12 and rec["interval_95"] is None
    line = next(x for x in lf.report_lines(r) if x.startswith("pooled AUROC"))
    assert "0.6667   no interval (every redraw of whole groups read the same value" in line and "95%" not in line
    spread = lf.lexical_floor(*_rows(n_groups=20, per=8), SMALL, control=False)["record_metric"]
    assert spread["interval_95"][0] < spread["interval_95"][1]            # redraws that differ keep their interval


def test_a_run_that_is_stopped_leaves_no_file_in_the_temporary_folder(tmp_path, monkeypatch):
    """Found by a check of the parser's changed sentences, 2026-12-02: on Windows a floor that was refused after it
    had hashed the texts left the files of its hashed counts in the temporary folder, and so did one that an error
    or an interrupt stopped. The frames the error passed through still held the mapped files, the folder could not
    be removed, and that failure is passed over in silence."""
    import tempfile
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    texts, labels, groups = _rows(n_groups=20, per=8)

    def left():
        return sorted(p.name for p in temp.rglob("*"))

    with pytest.raises(ValueError, match="no training row of fold 0 has a feature"):       # no text holds an n-gram
        lf.lexical_floor(["ab"] * len(texts), labels, groups, SMALL)
    assert left() == []
    real, calls = lf.tfidf.vectorize_text, []

    def stop_at_the_tenth_text(*args, **kwargs):
        calls.append(1)
        if len(calls) == 10:
            raise KeyboardInterrupt("stopped while hashing")
        return real(*args, **kwargs)
    monkeypatch.setattr(lf.tfidf, "vectorize_text", stop_at_the_tenth_text)
    with pytest.raises(KeyboardInterrupt, match="stopped while hashing"):
        lf.lexical_floor(texts, labels, groups, SMALL)
    assert left() == []
    monkeypatch.setattr(lf.tfidf, "vectorize_text", real)
    folds = lf.floor_folds(groups, SMALL)
    one_fold = [t if f == folds[0] else "ab" for t, f in zip(texts, folds)]    # only one fold's rows hold an n-gram
    with pytest.raises(ValueError, match=f"no training row of fold {folds[0]} has a feature"):
        lf.lexical_floor(one_fold, labels, groups, SMALL)
    assert left() == []
    for kind in (RuntimeError, KeyboardInterrupt):                             # stopped inside the grouped fits
        seen = []

        def stop(msg, kind=kind, seen=seen):
            seen.append(msg)
            if "fold" in msg and "hashing" not in msg:
                raise kind("stopped by the test")
        with pytest.raises(kind, match="stopped by the test"):
            lf.lexical_floor(texts, labels, groups, SMALL, progress=stop)
        assert any("hashing" in m for m in seen) and left() == []
    # Found by a check of that fix, the same day: an error raised while a fit reads a batch of rows still left three
    # files. The batches come from a function that closes over the store, and an emptied frame keeps its function.
    gather = lf.tfidf.gather_index
    for kind in (RuntimeError, KeyboardInterrupt):
        calls = []

        def stop_in_a_batch(*args, kind=kind, calls=calls, **kwargs):
            calls.append(1)
            if len(calls) == 12:                                               # the third grouped fold, scoring
                raise kind("stopped while a batch is read")
            return gather(*args, **kwargs)
        monkeypatch.setattr(lf.tfidf, "gather_index", stop_in_a_batch)
        with pytest.raises(kind, match="stopped while a batch is read") as caught:
            lf.lexical_floor(texts, labels, groups, SMALL)
        assert "gen" in [f.name for f in traceback.extract_tb(caught.value.__traceback__)]     # it was in a batch
        assert left() == []
        monkeypatch.setattr(lf.tfidf, "gather_index", gather)
    assert lf.lexical_floor(texts, labels, groups, SMALL)["fold_mean_auroc"] is not None and left() == []


def test_the_fold_seed_only_orders_groups_of_equal_size():
    """What the help of --fold-seed says. Found by an outside code review, 2026-12-02: with groups of all-different
    sizes every seed gives the same folds."""
    distinct = [f"g{i}" for i in range(30) for _ in range(i + 1)]            # 30 groups, no two of one size
    assert len({tuple(lf.floor_folds(distinct, {"fold_seed": s})) for s in range(10)}) == 1
    equal = [f"g{i}" for i in range(30) for _ in range(4)]                   # 30 groups of one size
    assert len({tuple(lf.floor_folds(equal, {"fold_seed": s})) for s in range(10)}) > 1
