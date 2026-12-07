"""Tests for --floor with a stub ``lexical_floor`` module put into sys.modules (the real one needs numpy and is a
separate tool). Synthetic rows only."""

import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from agent_logs import floor_check as fc
from agent_logs import label as lml
from agent_logs.grouped_folds import grouped_kfold

PKG = Path(__file__).resolve().parents[1]


def _rows(n_groups=12, per=10, tools=("Bash", "Read", "mcp__x__y")):
    rows = []
    for g in range(n_groups):
        for j in range(per):
            tool = tools[j % len(tools)]
            fail = tool == "Bash" and (g + j) % 3 == 0
            rows.append({"group_id": f"s{g}", "label": fail, "tool_name": tool, "source": "main",
                         "call_text": f"[tool_use:{tool}] {{\"command\": \"{'cat missing' if fail else 'ls'} {g}\"}}"})
    return rows


def _write(tmp_path, rows):
    p = tmp_path / "tool_call_errors.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return p


def _stub(with_folds=True, raises=None, version="0.4.0", t=True):
    """A stand-in for lexical-floor 0.4.0: its result's keys, `grouped_kfold` and `corrected_t` (here the mean of
    the values give or take 0.01; with ``t=False`` no interval, as with fewer than two usable folds)."""
    calls = {}
    mod = types.ModuleType("lexical_floor")
    if version is not None:
        mod.__version__ = version

    def corrected_t(values, alpha=0.05):
        v = [x for x in values if x is not None]
        if not t or len(v) < 2:
            return None
        m = sum(v) / len(v)
        return {"mean": m, "interval": [m - 0.01, m + 0.01], "p": 0.5, "k": len(v), "df": len(v) - 1, "se": 0.004}
    mod.corrected_t = corrected_t

    def lexical_floor(texts, labels, groups, settings=None, progress=None, control=True):
        calls.setdefault("args", (list(texts), list(labels), list(groups), settings))        # the first run's
        calls.setdefault("runs", []).append({"rows": len(texts), "control": control})
        if raises:
            raise raises
        if progress:
            progress("hashing")
        scores = [float("missing" in t) + 0.01 * i / len(texts) for i, t in enumerate(texts)]
        res = {"fold_mean_auroc": 0.9, "fold_mean_interval_95": [0.8, 0.95] if t else None, "per_fold": [0.9] * 5,
               "permuted_control_auroc": 0.93, "permuted_control_reason": None, "warnings": [], "scores": scores,
               "settings": {"n_folds": 5, "fold_seed": 0, "bootstrap_B": 200, "bootstrap_seed": 0}}
        if with_folds:
            res["folds"] = grouped_kfold(groups, 5, 0)
        return res

    def stub_kfold(groups, n_folds, seed):
        calls.setdefault("kfold", (n_folds, seed))
        return grouped_kfold(groups, n_folds, seed)
    mod.lexical_floor, mod.grouped_kfold = lexical_floor, stub_kfold
    return mod, calls


def test_sample_sessions_takes_whole_sessions_until_the_cap():
    groups = [f"g{i % 7}" for i in range(70)]
    idx = fc.sample_sessions(groups, 25, seed=0)
    chosen = {groups[i] for i in idx}
    assert len(idx) >= 25 and len(idx) == 10 * len(chosen) and idx == sorted(idx)
    assert all(groups.count(g) == sum(1 for i in idx if groups[i] == g) for g in chosen)        # whole
    assert idx == fc.sample_sessions(groups, 25, seed=0) and idx != fc.sample_sessions(groups, 25, seed=1)
    assert fc.sample_sessions(groups, 0) == list(range(70)) == fc.sample_sessions(groups, 70)


def test_the_tool_name_baseline_is_out_of_fold():
    tools = ["A", "A", "B", "B", "A", "C"]
    folds = [0, 1, 0, 1, 0, 1]
    labels = [1, 0, 0, 1, 1, 0]
    s = fc.tool_rate_scores(tools, labels, folds)
    # fold 0 rows score with fold 1's counts: A 0 of 1, B 1 of 1, base 1/3; C absent from fold 0 -> fold 0's rate
    assert s[0] == pytest.approx((0 + 1 / 3) / 2) and s[2] == pytest.approx((1 + 1 / 3) / 2)
    assert s[5] == pytest.approx(2 / 3)
    flipped = [1 - y if f == 0 else y for y, f in zip(labels, folds)]        # fold 0's own labels must not matter
    assert [v for v, f in zip(fc.tool_rate_scores(tools, flipped, folds), folds) if f == 0] == \
        [v for v, f in zip(s, folds) if f == 0]


def test_a_baseline_is_read_fold_by_fold_like_the_floor():
    mod, _calls = _stub()
    folds = [0] * 4 + [1] * 4 + [2] * 4
    labels = [1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0]                    # fold 2 lacks a positive
    base = [0.9, 0.1, 0.8, 0.2, 0.3, 0.7, 0.5, 0.6, 0.1, 0.2, 0.3, 0.4]
    per = fc.per_fold_aurocs(base, labels, folds)
    assert per == [1.0, 0.5, None] and fc.fold_mean(per) == 0.75 and fc.fold_mean([None, None]) is None
    b = fc.beside(mod, [0.9, 0.9, 0.9], base, labels, folds)
    assert b["auroc"] == 0.75 and b["per_fold"] == per
    assert b["text_minus"] == pytest.approx((0.9 - 1.0 + 0.9 - 0.5) / 2)       # the folds both can be read on
    assert b["interval_95"] == pytest.approx([0.74, 0.76]) and b["text_minus_interval_95"] == pytest.approx([0.14, 0.16])
    none, _ = _stub(t=False)
    bare = fc.beside(none, [0.9, 0.9, 0.9], base, labels, folds)
    assert bare["auroc"] == 0.75 and bare["interval_95"] is None and bare["text_minus_interval_95"] is None
    old = types.ModuleType("lexical_floor")                          # a floor with no corrected_t: numbers, no interval
    assert fc.beside(old, [0.9, 0.9, 0.9], base, labels, folds)["interval_95"] is None
    pooled = fc._rank_auroc(base, labels)                            # all folds ranked together reads otherwise
    assert pooled != b["auroc"]


@pytest.mark.parametrize("with_folds", [True, False])
def test_run_floor_with_a_stub(tmp_path, monkeypatch, with_folds):
    mod, calls = _stub(with_folds=with_folds)
    monkeypatch.setitem(sys.modules, "lexical_floor", mod)
    rows = _rows()
    res = fc.run_floor(_write(tmp_path, rows), max_rows=0)
    assert res["status"] == "done" and res["rows"] == len(rows) and res["sessions"] == 12
    texts, labels, groups, _settings = calls["args"]
    assert texts == [r["call_text"] for r in rows] and groups == [r["group_id"] for r in rows]
    assert labels == [int(r["label"]) for r in rows]
    assert ("kfold" in calls) is (not with_folds)
    assert res["folds_from"] == ("the floor's result" if with_folds else "lexical_floor.grouped_kfold")
    assert res["auroc"] == 0.9 == res["fold_mean_auroc"] and res["statistic"] == "the mean of the per-fold AUROCs"
    assert res["permuted_control_auroc"] == 0.93 and 0 <= res["tool_name_auroc"] <= 1
    labels_ = [int(r["label"]) for r in rows]
    folds = grouped_kfold([r["group_id"] for r in rows], 5, 0)
    per = fc.per_fold_aurocs(fc.tool_rate_scores([r["tool_name"] for r in rows], labels_, folds), labels_, folds)
    assert res["tool_name_auroc"] == pytest.approx(fc.fold_mean(per))                    # the fold mean, not pooled
    assert res["text_minus_tool_name"] == pytest.approx(0.9 - res["tool_name_auroc"])
    assert res["tool_name_interval_95"] == pytest.approx([res["tool_name_auroc"] - 0.01, res["tool_name_auroc"] + 0.01])
    assert res["text_minus_tool_name_interval_95"] == pytest.approx(
        [res["text_minus_tool_name"] - 0.01, res["text_minus_tool_name"] + 0.01])
    lines = fc.floor_lines(res)
    text = "\n".join(lines)
    assert "AUROC 0.900" in text and "which tool it was, alone" in text and "careless split" in text
    assert "95 % interval 0.800 to 0.950 (over the folds)" in text and "(over the folds' differences)" in text
    assert "every AUROC is the mean of the folds' own" in text and "redraw" not in text
    assert "mcp__x__y" not in text and "s0" not in text and "missing" not in text


def test_a_floor_that_gives_no_interval_is_printed_as_such(tmp_path, monkeypatch):
    """The lexical floor gives no interval when fewer than two folds hold both labels (its interval is over the
    folds); an outside reviewer once found that `run_floor` ended in a TypeError on a floor without one."""
    mod, _calls = _stub(t=False)
    monkeypatch.setitem(sys.modules, "lexical_floor", mod)
    res = fc.run_floor(_write(tmp_path, _rows()), max_rows=0)
    assert res["status"] == "done" and res["interval_95"] is None and res["auroc"] == 0.9
    lines = fc.floor_lines(res)
    line = next(x for x in lines if "the call's own text" in x)
    assert "AUROC 0.900" in line and line.endswith("no interval (fewer than two folds hold both labels, or the "
                                                   "folds that do all read the same value)")
    assert "95 %" not in line
    # and none of its own beside it
    assert "tool_name_interval_95" not in res and "text_minus_tool_name_interval_95" not in res
    assert not any("95 %" in x or "folds' differences" in x for x in lines)
    seen = res.get("status_seen") or {}
    assert "program_interval_95" not in seen and "text_minus_program_interval_95" not in seen
    assert fc._iv([0.1, 0.2]) == "95 % interval 0.100 to 0.200" and fc._pair((0.1, 0.2)) == [0.1, 0.2]
    assert fc._iv([0.1, 0.2], how=" (x)").endswith("0.200 (x)") and fc._iv(None, how=" (x)").endswith("the same value)")
    assert fc._iv([-0.05, 1.2], unit=True) == "95 % interval 0.000 to 1.000"       # an AUROC's is shown inside 0 to 1
    assert fc._iv([-0.05, 0.2], signed=True) == "95 % interval -0.050 to +0.200"   # a difference's is not cut
    full_mod, _ = _stub()                                            # with an interval, the lines carry it
    monkeypatch.setitem(sys.modules, "lexical_floor", full_mod)
    full = fc.run_floor(_write(tmp_path, _rows()), max_rows=0)
    assert "95 % interval 0.800 to 0.950 (over the folds)" in "\n".join(fc.floor_lines(full))


def test_the_cap_draws_whole_sessions(tmp_path, monkeypatch):
    mod, calls = _stub()
    monkeypatch.setitem(sys.modules, "lexical_floor", mod)
    res = fc.run_floor(_write(tmp_path, _rows()), max_rows=55)
    assert res["status"] == "done" and res["rows"] == 60 and res["sessions"] == 6 and res["rows_in_file"] == 120
    assert "drawn at random with seed 0" in "\n".join(fc.floor_lines(res))


def test_rows_that_cannot_support_the_floor_say_why(tmp_path, monkeypatch):
    mod, _calls = _stub()
    monkeypatch.setitem(sys.modules, "lexical_floor", mod)
    one_label = [dict(r, label=False) for r in _rows()]
    res = fc.run_floor(_write(tmp_path, one_label), max_rows=0)
    assert res["status"] == "cannot run" and "one label only" in res["reason"]
    assert "not run: the rows hold one label only" in "\n".join(fc.floor_lines(res))
    few = [r for r in _rows() if r["group_id"] in ("s0", "s1", "s2")]
    assert "3 sessions cannot fill 5 folds" in fc.run_floor(_write(tmp_path, few), max_rows=0)["reason"]
    bad, _ = _stub(raises=ValueError("grouped folds, fold 2: its training rows hold no positive row"))
    monkeypatch.setitem(sys.modules, "lexical_floor", bad)
    res = fc.run_floor(_write(tmp_path, _rows()), max_rows=0)
    assert res["status"] == "cannot run" and "fold 2" in res["reason"]
    no_text = [{k: v for k, v in r.items() if k != "call_text"} for r in _rows()]
    res = fc.run_floor(_write(tmp_path, no_text), max_rows=0)
    assert res["status"] == "no call_text" and "--call-text-bytes 0" in "\n".join(fc.floor_lines(res))


def test_without_the_module_it_says_how_to_install_and_exits_0(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "lexical_floor", None)          # import lexical_floor -> ImportError
    assert fc.run_floor(_write(tmp_path, _rows()))["status"] == "not installed"
    out = tmp_path / "labels"
    out.mkdir()
    _write(out, _rows())
    assert lml.main(["--out", str(out), "--summary-only", "--floor"]) == 0
    printed = capsys.readouterr().out
    assert "--floor needs the lexical-floor tool (package lexical_floor, version 0.4.0 or later; it needs numpy)" in printed
    assert "offered on the same page as this one" in printed and "python -m pip install lexical-floor.zip" in printed
    rerun = next(line for line in printed.splitlines() if "agent-logs --out" in line)
    assert str(out) in rerun and rerun.endswith(" --summary-only --floor")


def test_without_the_module_a_labelling_run_stops_before_reading_any_log(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "lexical_floor", None)
    monkeypatch.setattr(lml, "label_my_logs", lambda *a, **k: pytest.fail("the logs were read"))
    claude = tmp_path / ".claude"
    (claude / "projects" / "P").mkdir(parents=True)
    out = tmp_path / "o"
    assert lml.main(["--claude-root", str(claude), "--out", str(out), "--floor"]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and not out.exists()
    assert captured.err.startswith("error: --floor needs the lexical-floor tool (package lexical_floor, version 0.4.0 "
                                   "or later; it needs numpy)")
    assert "No log was read." in captured.err and "python -m pip install lexical-floor.zip" in captured.err
    assert "offered on the same page as this one" in captured.err and "run the same command again" in captured.err


def test_import_floor_reports_why(monkeypatch):
    monkeypatch.setitem(sys.modules, "lexical_floor", None)
    mod, error = fc.import_floor()
    assert mod is None and error.startswith(("ImportError", "ModuleNotFoundError"))
    stub, _ = _stub()
    monkeypatch.setitem(sys.modules, "lexical_floor", stub)
    assert fc.import_floor() == (stub, None)


def test_an_older_floor_is_refused_before_any_log_is_read(tmp_path, monkeypatch, capsys):
    """Version 0.4.0 of the floor changed its result (the fold mean is its headline, with an interval over the
    folds); this block reads that result, so an older floor is named and refused, not read wrongly."""
    assert fc.MIN_FLOOR == (0, 4)
    assert fc._version_tuple("0.4.0") == (0, 4) and fc._version_tuple("1.2") == (1, 2) and fc._version_tuple("x") is None
    for version in ("0.3.1", "0.3.0", "0.1"):
        old, _ = _stub(version=version)
        monkeypatch.setitem(sys.modules, "lexical_floor", old)
        mod, error = fc.import_floor()
        assert mod is None and error == (f"lexical-floor {version} is installed, and its result is not the one this "
                                         f"block reads: 0.4.0 or later is needed")
        assert fc.run_floor(_write(tmp_path, _rows()))["status"] == "not installed"
        # an old floor imports, so the first printed line must not say it cannot be imported
        first = fc.install_lines(error=error)[0]
        assert "cannot be used here" in first and "imported" not in first and f"lexical-floor {version}" in first
    for version in ("0.4.0", "0.4.1", "0.10.0", "1.0.0", None, "dev"):          # no version, or none readable: taken
        new, _ = _stub(version=version)
        monkeypatch.setitem(sys.modules, "lexical_floor", new)
        assert fc.import_floor() == (new, None)
    old, _ = _stub(version="0.3.1")
    monkeypatch.setitem(sys.modules, "lexical_floor", old)
    monkeypatch.setattr(lml, "label_my_logs", lambda *a, **k: pytest.fail("the logs were read"))
    claude = tmp_path / ".claude"
    (claude / "projects" / "P").mkdir(parents=True)
    assert lml.main(["--claude-root", str(claude), "--out", str(tmp_path / "o"), "--floor"]) == 2
    err = capsys.readouterr().err
    assert "lexical-floor 0.3.1 is installed" in err and "No log was read." in err


def test_the_default_reads_every_row_of_most_logs(capsys):
    assert fc.DEFAULT_ROWS == 250000
    with pytest.raises(SystemExit):
        lml.main(["--help"])
    flat = " ".join(capsys.readouterr().out.split())
    assert "default 250000" in flat and "try a small N first" in flat and "2 min 48 s" not in flat


def test_riskiest_share_on_known_scores():
    n = 2000
    scores = [0.0] * n
    labels = [0] * n
    for i in range(20):                       # the 20 riskiest rows (1 % of 2000), 15 of them failed
        scores[i] = 10.0 - 0.1 * i
        labels[i] = 1 if i < 15 else 0
    for i in range(100, 125):                 # 25 more failures among the rest: 40 of 2000 = 2 %
        labels[i] = 1
    top = fc.riskiest_share(scores, labels)
    assert top["calls"] == 20 and top["failed"] == 15 and top["rate"] == pytest.approx(0.75)
    assert top["overall_rate"] == pytest.approx(0.02) and top["times_overall_rate"] == pytest.approx(37.5)
    assert fc.riskiest_line(top) == ("the riskiest 1 % of calls by the text's score (20 calls) failed 75.0 % of the "
                                     "time, 38 times the overall rate (2.00 %)")


def test_riskiest_share_rounds_up_breaks_ties_by_row_order_and_needs_enough_rows():
    n = 1001                                  # ceil(10.01) = 11 rows
    labels = [1 if i < 3 else 0 for i in range(n)]
    labels[500] = 1
    top = fc.riskiest_share([1.0] * n, labels)                  # every score tied: the first 11 rows by row order
    assert top["calls"] == 11 and top["failed"] == 3
    assert fc.riskiest_share([1.0] * n, labels) == top           # deterministic
    assert fc.riskiest_share([1.0] * 999, [1] + [0] * 998) is None            # fewer than 1,000 rows
    assert fc.riskiest_share([1.0] * 1000, [0] * 1000) is None                # no failed call
    nan_first = [float("nan")] + [0.5] * 1000                    # a NaN score ranks last, not first
    assert fc.riskiest_share(nan_first, [1] + [0] * 1000)["failed"] == 0
    low = fc.riskiest_share([0.0] * 1000, [0] * 990 + [1] * 10)  # the riskiest are no riskier than the rest
    assert fc.riskiest_line(low).endswith("failed 0.0 % of the time, 0.0 times the overall rate (1.00 %)")


def test_the_riskiest_calls_are_placed_inside_their_own_fold():
    """Since lexical-floor 0.4.0 each fold's fit can have its own penalty, so one fold's scores can all sit above
    another's. Ranked together, the riskiest 1 % would then be one fold's rows; placed inside their folds they are
    the top of every fold."""
    n = 2000
    folds = [i % 4 for i in range(n)]
    labels = [0] * n
    scores = [0.0] * n
    for i in range(n):
        f = folds[i]
        top_of_fold = i < 20                               # the first five rows of every fold: its riskiest
        labels[i] = 1 if top_of_fold else 0
        scores[i] = (100.0 if f == 0 else 1.0) * ((2.0 if top_of_fold else 1.0) - i * 1e-6)      # fold 0 on a larger scale
    assert fc.fold_places([3.0, 1.0, 2.0, 9.0, float("nan"), 5.0], [0, 0, 0, 1, 1, 1]) == [0.0, 2 / 3, 1 / 3, 0.0, 2 / 3, 1 / 3]
    inside = fc.riskiest_share(scores, labels, folds=folds)
    assert inside["calls"] == 20 and inside["failed"] == 20          # five from each of the four folds
    pooled = fc.riskiest_share(scores, labels)
    assert pooled["calls"] == 20 and pooled["failed"] == 5           # ranked together: twenty rows of fold 0
    assert fc.riskiest_share(scores, labels, folds=folds[:-1]) == pooled      # folds of another length are not used


def test_sample_warnings_say_which_and_what_it_means():
    healthy = {"rows": 5000, "rows_in_file": 5000, "sessions": 40, "sessions_in_file": 40,
               "largest_session_share": 0.1}
    assert fc.sample_warnings(healthy) == []
    sampled = fc.sample_warnings(dict(healthy, rows_in_file=9000, sessions_in_file=80))
    assert len(sampled) == 1 and sampled[0].startswith("WARNING: rows were sampled (5,000 of 9,000, 40 of 80 sessions)")
    assert "interval describe the sessions drawn only" in sampled[0] and "--floor-rows 0" in sampled[0]
    big = fc.sample_warnings(dict(healthy, largest_session_share=0.4))
    assert len(big) == 1 and big[0].startswith("WARNING: one session holds 40 % of the rows used")
    few = fc.sample_warnings(dict(healthy, sessions=12, sessions_in_file=12))
    assert few == ["WARNING: only 12 sessions were used. With fewer than 30 whole sessions the folds hold few each, and "
                   "the answer and its interval are rough."]
    assert fc.sample_warnings(dict(healthy, sessions=1, sessions_in_file=1))[0].startswith("WARNING: only 1 session was")
    assert len(fc.sample_warnings(dict(healthy, rows_in_file=9000, sessions=12, largest_session_share=0.5))) == 3


def test_the_block_carries_the_warnings_and_the_riskiest_line(tmp_path, monkeypatch):
    mod, _calls = _stub()
    monkeypatch.setitem(sys.modules, "lexical_floor", mod)
    rows = _rows(n_groups=40, per=30)                              # 1,200 rows in 40 sessions
    res = fc.run_floor(_write(tmp_path, rows), max_rows=0)
    assert res["status"] == "done" and res["rows"] == 1200 and res["sample_warnings"] == []
    top = res["riskiest_1_percent"]
    labels = [int(r["label"]) for r in rows]
    again = mod.lexical_floor([r["call_text"] for r in rows], labels, [r["group_id"] for r in rows])
    assert top == fc.riskiest_share(again["scores"], labels, folds=again["folds"])       # placed inside each fold
    assert top["calls"] == 12 and top["failed"] == 12                # the stub scores every failed call highest
    lines = fc.floor_lines(res)
    assert lines[-1] == "  " + fc.riskiest_line(top) and "A model of these calls has to beat the first line" in lines[-2]
    small = fc.run_floor(_write(tmp_path, _rows()), max_rows=55)     # 60 rows of 6 sessions, sampled
    assert small["riskiest_1_percent"] is None
    text = "\n".join(fc.floor_lines(small))
    assert "WARNING: rows were sampled" in text and "WARNING: only 6 sessions were used" in text
    assert "riskiest" not in text


def test_next_steps_fill_in_the_rows_path(tmp_path):
    rows = tmp_path / "my labels" / "tool_call_errors.jsonl"
    lines = fc.next_steps(rows)
    text = "\n".join(lines)
    q = f'"{rows}"'
    assert f"    lexical-floor {q} --text call_text --group group_id --top-ngrams 20" in lines
    folds = f'"{rows.parent / "folds.jsonl"}"'
    assert f"    lexical-floor {q} --text call_text --group group_id --folds-out {folds} --folds-only" in lines
    scored = f'"{rows.parent / "tool_call_errors_scored.jsonl"}"'
    assert f"    lexical-floor {scored} --text call_text --group group_id --compare my_score" in lines
    assert "do not share" in text and "without that row's fold" in text
    plain = fc.next_steps(Path("labels") / "tool_call_errors.jsonl")
    assert f"    lexical-floor {Path('labels') / 'tool_call_errors.jsonl'} --text call_text --group group_id " \
           f"--top-ngrams 20" in plain


def test_floor_after_labelling_in_one_run(tmp_path, monkeypatch, capsys):
    mod, calls = _stub()
    monkeypatch.setitem(sys.modules, "lexical_floor", mod)
    claude = tmp_path / ".claude"
    for k in range(8):
        recs = [{"type": "user", "uuid": "u0", "message": {"role": "user", "content": "go"}}]
        for j in range(1, 5):
            err = (j + k) % 3 == 0
            recs.append({"type": "assistant", "uuid": f"a{j}", "message": {"id": f"m{j}", "role": "assistant", "content": [
                {"type": "tool_use", "id": f"t{j}", "name": "Bash", "input": {"command": f"cat f{j}"}}]}})
            recs.append({"type": "user", "uuid": f"r{j}", "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": f"t{j}", "content": "Exit code 1" if err else "ok", "is_error": err}]}})
        p = claude / "projects" / "P" / f"aaaaaaaa-aaaa-aaaa-aaaa-{k:012d}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    rc = lml.main(["--claude-root", str(claude), "--out", str(tmp_path / "o"), "--progress", "0", "--floor"])
    printed = capsys.readouterr().out
    assert rc == 0 and "Lexical floor on each call's own text" in printed and "floor: hashing" in printed
    assert calls["args"][0][0].startswith("[tool_use:Bash] ")
    assert printed.index("Lexical floor") > printed.index("What failed")
    rows = tmp_path / "o" / "tool_call_errors.jsonl"
    assert f"    lexical-floor {rows} --text call_text --group group_id --top-ngrams 20" in printed.splitlines()
    assert printed.index("Next, with the lexical-floor command") > printed.index("has to beat the first line")
    assert "WARNING: only 8 sessions were used" in printed
    # every call here is a bare `cat`: its status is its own, so the second run reads every row
    assert calls["runs"] == [{"rows": 32, "control": True}, {"rows": 32, "control": False}]
    assert "rows used: 32 of 32 Bash calls (8 sessions), 10 failed" in printed
    # the same with no folder: both runs from memory, nothing written, no command that needs a rows file
    calls.clear()
    before = sorted(p.name for p in tmp_path.iterdir())
    rc = lml.main(["--claude-root", str(claude), "--progress", "0", "--floor"])
    printed = capsys.readouterr().out
    assert rc == 0 and sorted(p.name for p in tmp_path.iterdir()) == before
    assert calls["runs"] == [{"rows": 32, "control": True}, {"rows": 32, "control": False}]
    assert "Lexical floor on each call's own text" in printed and "which program it ran, alone" in printed
    assert "Next, with the lexical-floor command" not in printed and "Nothing was written" in printed


def test_importing_the_package_never_imports_lexical_floor(tmp_path):
    fake = tmp_path / "fake" / "lexical_floor"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("raise RuntimeError('imported at module import')\n", encoding="utf-8")
    code = "import agent_logs, agent_logs.label, agent_logs.floor_check, sys; print('lexical_floor' in sys.modules)"
    env_path = f"{PKG}{__import__('os').pathsep}{tmp_path / 'fake'}"
    done = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True,      # -B: no bytecode
                          env={**__import__("os").environ, "PYTHONPATH": env_path})
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "False"


# ---------------------------------------------------------------- the second run: calls that can record every failure


def _shell_rows(n_groups=12, per=12, fail_seen=True):
    """Bash rows with the `shell` field: per session, a third each of seen `make`, seen `pytest` and piped `pytest`
    (the piped ones never fail; `make` fails in some sessions when ``fail_seen``), and one Read."""
    rows = []
    for g in range(n_groups):
        for j in range(per):
            kind = j % 3
            program, seen = ("make", "all") if kind == 0 else ("pytest", "all") if kind == 1 else ("pytest", "none")
            fail = fail_seen and kind == 0 and (g + j) % 4 == 0
            rows.append({"group_id": f"s{g}", "label": fail, "tool_name": "Bash", "source": "main",
                         "call_text": f"[tool_use:Bash] {program} {'missing' if fail else 'fine'} {g} {j}",
                         "shell": {"seen": seen, "why": [] if seen == "all" else ["filter"], "work_commands": 1,
                                   "program": program, "subcommand": "", "first_program": program}})
        rows.append({"group_id": f"s{g}", "label": False, "tool_name": "Read", "source": "main",
                     "call_text": "[tool_use:Read] x", "shell": None})
    return rows


def test_the_floor_runs_again_on_the_calls_that_can_record_every_failure(tmp_path, monkeypatch):
    mod, calls = _stub()
    monkeypatch.setitem(sys.modules, "lexical_floor", mod)
    rows = _shell_rows()
    res = fc.run_floor(_write(tmp_path, rows))
    seen = res["status_seen"]
    n_seen = sum(1 for r in rows if r["shell"] and r["shell"]["seen"] == "all")
    assert calls["runs"] == [{"rows": len(rows), "control": True}, {"rows": n_seen, "control": False}]
    assert (seen["status"], seen["rows"], seen["bash_rows"], seen["sessions"]) == ("done", n_seen, 12 * 12, 12)
    assert seen["positives"] == sum(1 for r in rows if r["label"]) > 0
    assert seen["auroc"] == 0.9 and 0.5 < seen["program_auroc"] < 1.0        # only `make` fails: the program tells
    assert seen["text_minus_program"] == pytest.approx(0.9 - seen["program_auroc"])
    assert len(seen["program_interval_95"]) == 2 and len(seen["text_minus_program_interval_95"]) == 2
    text = "\n".join(fc.floor_lines(res))
    assert "The same test on the Bash calls in which every counted command's exit status reaches the call's" in text
    assert text.splitlines()[-1].startswith("  took ")
    assert f"rows used: {n_seen:,} of 144 Bash calls (12 sessions), {seen['positives']} failed" in text
    assert "which program it ran, alone  AUROC" in text and "(each program's failure rate in the training folds)" in text
    assert text.index("which tool it was, alone") < text.index("which program it ran, alone")
    # the same rows from memory give the same answer
    again = fc.run_floor(rows=rows)

    def timeless(result):
        out = {k: v for k, v in result.items() if k != "seconds"}
        out["status_seen"] = {k: v for k, v in result["status_seen"].items() if k != "seconds"}
        return out
    assert timeless(again) == timeless(res) and res["status_seen"]["seconds"] >= 0


def _read_rows(first, sessions, per=4):
    return [{"group_id": f"r{g}", "label": j == 0 and g % 2 == 0, "tool_name": "Read", "source": "main",
             "call_text": f"[tool_use:Read] x {g} {j}", "shell": None}
            for g in range(first, first + sessions) for j in range(per)]


def test_the_second_run_warns_when_few_sessions_hold_its_own_rows(monkeypatch):
    mod, _calls = _stub()
    monkeypatch.setitem(sys.modules, "lexical_floor", mod)
    warning = ("WARNING: only 8 sessions were used. With fewer than 30 whole sessions the folds hold few each, and "
               "the answer and its interval are rough.")
    # 40 sessions in all, so the first run has enough; the Bash calls sit in 8 of them
    res = fc.run_floor(rows=_shell_rows(n_groups=8) + _read_rows(0, 32))
    seen = res["status_seen"]
    assert (res["sessions"], res["sample_warnings"], seen["sessions"]) == (40, [], 8)
    assert seen["sample_warnings"] == [warning] == [fc.few_sessions_warning(8)]
    lines = fc.floor_lines(res)
    first, second = lines[:lines.index("")], lines[lines.index(""):]
    assert not any("WARNING" in x for x in first) and second == fc.status_seen_lines(seen)
    at = second.index("  " + warning)
    assert second[at - 1].startswith("  what the text adds there") and second[at + 1].startswith("  took ")
    # thirty sessions among its own rows: the block is line for line what it was
    enough = fc.run_floor(rows=_shell_rows(n_groups=30))["status_seen"]
    assert (enough["sessions"], enough["sample_warnings"], fc.few_sessions_warning(30)) == (30, [], None)
    assert not any("WARNING" in x for x in fc.status_seen_lines(enough))
    assert fc.status_seen_lines({k: v for k, v in enough.items() if k != "sample_warnings"}) == fc.status_seen_lines(enough)


def test_the_second_run_does_not_say_when_one_session_holds_most_of_its_rows(monkeypatch):
    """The notes say so: of the first run's three warnings the second run prints one. The second run has no
    line of its own for one session with more than a quarter of its rows; the floor's warning on unequal folds can
    show such a session, and need not below a third of the rows (the next test)."""
    mod, _calls = _stub()
    monkeypatch.setitem(sys.modules, "lexical_floor", mod)
    rows = _shell_rows(n_groups=30) + _shell_rows(n_groups=1, per=600)[:-1] + _read_rows(0, 60, per=40)
    res = fc.run_floor(rows=rows)
    seen = res["status_seen"]
    largest = max(sum(1 for r in rows if r["group_id"] == g and r["shell"] and r["shell"]["seen"] == "all")
                  for g in {r["group_id"] for r in rows})
    assert largest / seen["rows"] > fc.MAX_SESSION_SHARE and res["largest_session_share"] < fc.MAX_SESSION_SHARE
    assert seen["sample_warnings"] == [] and not any("WARNING" in x for x in fc.floor_lines(res))


def test_folds_the_floor_calls_unequal_have_one_session_as_their_largest():
    """The notes read the floor's unequal-folds warning (largest fold more than twice the smallest) as the sign of
    one large session. Folds are filled largest session first, each into the fold with the fewest rows, so a
    fold of two sessions or more is never more than twice the smallest. A session with more than a third of the
    rows always makes the folds unequal (the other four folds share less than two thirds, so the smallest holds
    less than half of what it holds); one with between a quarter and a third need not."""
    import random
    rng = random.Random(7)
    seen_unequal = seen_third = 0
    for _ in range(400):
        sizes = [rng.choice((1, 2, 5, 20, 80, 300)) * rng.randint(1, 9) for _ in range(rng.randint(5, 40))]
        groups = [f"s{k}" for k, n in enumerate(sizes) for _ in range(n)]
        folds = grouped_kfold(groups, 5, rng.randint(0, 9))
        rows = [folds.count(f) for f in range(5)]
        if max(rows) > 2 * min(rows):
            seen_unequal += 1
            largest = rows.index(max(rows))
            assert len({g for g, f in zip(groups, folds) if f == largest}) == 1
        if 3 * max(sizes) > sum(sizes):
            seen_third += 1
            assert max(rows) > 2 * min(rows)
    assert seen_unequal > 50 and seen_third > 20
    sizes = [280] + [10] * 18 + [9] * 54                                   # one session with 280 of 946 rows
    groups = [f"s{k}" for k, n in enumerate(sizes) for _ in range(n)]
    folds = grouped_kfold(groups, 5, 0)
    rows = sorted(folds.count(f) for f in range(5))
    assert 0.25 < 280 / sum(sizes) < 1 / 3 and rows == [166, 166, 167, 167, 280] and rows[-1] <= 2 * rows[0]


def test_the_second_run_says_why_it_cannot_run(tmp_path, monkeypatch):
    mod, _calls = _stub()
    monkeypatch.setitem(sys.modules, "lexical_floor", mod)
    rows = _shell_rows(fail_seen=False)
    rows[2]["label"] = True                                  # one failure, on a piped call: the seen calls have none
    seen = fc.run_floor(_write(tmp_path, rows))["status_seen"]
    assert seen["status"] == "cannot run" and "one label only (0 failed calls of 96)" in seen["reason"]
    assert "  not run: these calls hold one label only" in "\n".join(fc.status_seen_lines(seen))
    few = [r for r in _shell_rows() if r["group_id"] in ("s0", "s1", "s2", "s3") or r["shell"] is None
           or r["shell"]["seen"] != "all"]
    seen = fc.run_floor(_write(tmp_path, few))["status_seen"]
    assert seen["status"] == "cannot run" and "4 sessions cannot fill 5 folds" in seen["reason"]


def test_a_floor_with_no_fold_that_holds_both_labels_is_said_so(monkeypatch):
    """Where every session holds one label only among the calls a run reads, every training set can hold both labels
    while no held-out fold does, and the lexical floor then gives None for its headline. A check of the notes'
    sentences found that either printed block then ended in a TypeError (2026-12-02). This test uses the stand-in;
    the two tools are run together on such rows by a test of the source tree that is not in this folder."""
    mod, calls = _stub()
    whole = mod.lexical_floor

    def floor(second_only):
        def run(texts, labels, groups, settings=None, progress=None, control=True):
            res = whole(texts, labels, groups, settings=settings, progress=progress, control=control)
            if second_only and control:                              # the first run (the second asks for no control)
                return res
            return dict(res, fold_mean_auroc=None, fold_mean_interval_95=None, per_fold=[None] * 5)
        return run
    monkeypatch.setitem(sys.modules, "lexical_floor", mod)
    mod.lexical_floor = floor(second_only=True)
    res = fc.run_floor(rows=_shell_rows())
    seen = res["status_seen"]
    assert res["status"] == "done" and seen["status"] == "no auroc" and "seconds" not in seen
    assert seen["reason"] == fc.no_auroc_reason(5)
    assert seen["reason"].startswith("none of the 5 folds holds both a failed call and a successful one")
    lines = fc.floor_lines(res)                                      # this call ended in the TypeError
    assert any("the call's own text          AUROC 0.900" in x for x in lines)        # the first block stands
    assert lines[-1] == "  no AUROC: " + seen["reason"] == fc.status_seen_lines(seen)[-1]
    assert not any("which program it ran" in x or "not run" in x for x in lines)
    mod.lexical_floor = floor(second_only=False)
    res = fc.run_floor(rows=_shell_rows())
    assert res["status"] == "no auroc" and res["floor_started"] is True and "status_seen" not in res
    assert len(calls["runs"]) == 3                                   # no second run after a first without an AUROC
    lines = fc.floor_lines(res)
    assert len(lines) == 3 and lines[-1] == "  no AUROC: " + fc.no_auroc_reason(5)
    assert "not run" not in "\n".join(lines) and "AUROC 0." not in "\n".join(lines)


def test_rows_without_the_shell_field_get_no_second_block(tmp_path, monkeypatch):
    mod, calls = _stub()
    monkeypatch.setitem(sys.modules, "lexical_floor", mod)
    res = fc.run_floor(_write(tmp_path, _rows()))
    assert res["status_seen"] == {"status": "no shell field"} and len(calls["runs"]) == 1
    assert fc.status_seen_lines(res["status_seen"]) == [] == fc.status_seen_lines(None)
    assert "The same test" not in "\n".join(fc.floor_lines(res))


def test_values_that_are_one_value_in_every_fold_get_no_interval():
    """The floor's `corrected_t` says in `flat` that its values were all one value (a tool-name baseline on calls of
    one tool reads 0.5 in every fold): an interval of no width is then not given as one."""
    mod, _calls = _stub()
    plain = mod.corrected_t

    def with_flat(values, alpha=0.05):
        t = plain(values, alpha)
        return t if t is None else dict(t, flat=len({v for v in values if v is not None}) == 1)
    mod.corrected_t = with_flat
    folds = [0] * 4 + [1] * 4
    labels = [1, 0, 1, 0, 1, 1, 0, 0]
    b = fc.beside(mod, [0.9, 0.9], [0.5] * 8, labels, folds)          # one score for every row: 0.5 in both folds
    assert b["per_fold"] == [0.5, 0.5] and b["auroc"] == 0.5 and b["interval_95"] is None
    assert b["text_minus"] == pytest.approx(0.4) and b["text_minus_interval_95"] is None      # 0.4 in both folds
    b = fc.beside(mod, [0.9, 0.7], [0.5] * 8, labels, folds)          # the differences differ: theirs is given
    assert b["interval_95"] is None and b["text_minus_interval_95"] == pytest.approx([0.29, 0.31])
    assert fc._iv(None) == ("no interval (fewer than two folds hold both labels, or the folds that do all read the "
                            "same value)")


def _one_tool_logs(claude, fails):
    for k in range(8):
        recs = [{"type": "user", "uuid": "u0", "message": {"role": "user", "content": "go"}}]
        for j in range(1, 5):
            err = fails and (j + k) % 3 == 0
            recs.append({"type": "assistant", "uuid": f"a{j}", "message": {"id": f"m{j}", "role": "assistant", "content": [
                {"type": "tool_use", "id": f"t{j}", "name": "Bash", "input": {"command": f"cat f{j}"}}]}})
            recs.append({"type": "user", "uuid": f"r{j}", "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": f"t{j}", "content": "Exit code 1" if err else "ok", "is_error": err}]}})
        p = claude / "projects" / "P" / f"aaaaaaaa-aaaa-aaaa-aaaa-{k:012d}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")


def test_the_closing_text_names_the_floors_temporary_folder_only_when_the_floor_was_started(tmp_path, monkeypatch,
                                                                                            capsys):
    """Found by an outside tester, 2026-12-02: after a --floor that was refused before it began (no failed call in
    the rows), the closing text still said that the floor had kept hashed counts in a temporary folder while it
    ran."""
    kept = "(The floor kept hashed counts, no text, in a temporary folder while it ran.)"
    mod, calls = _stub()
    monkeypatch.setitem(sys.modules, "lexical_floor", mod)
    quiet = tmp_path / "quiet" / ".claude"
    _one_tool_logs(quiet, fails=False)
    assert lml.main(["--claude-root", str(quiet), "--progress", "0", "--floor"]) == 0
    printed = capsys.readouterr().out
    assert "runs" not in calls and "the rows hold one label only" in printed
    assert "Nothing was written: your logs were only read." in printed and kept not in printed
    mixed = tmp_path / "mixed" / ".claude"
    _one_tool_logs(mixed, fails=True)
    assert lml.main(["--claude-root", str(mixed), "--progress", "0", "--floor"]) == 0
    assert calls["runs"] and kept in capsys.readouterr().out
    assert lml.main(["--claude-root", str(mixed), "--progress", "0"]) == 0                # no --floor: no such words
    assert kept not in capsys.readouterr().out
    refusing, calls = _stub(raises=ValueError("a fold holds one label only"))             # the floor itself refuses:
    monkeypatch.setitem(sys.modules, "lexical_floor", refusing)                           # it was called, and may have begun
    assert lml.main(["--claude-root", str(mixed), "--progress", "0", "--floor"]) == 0
    printed = capsys.readouterr().out
    assert calls["runs"] and "a fold holds one label only" in printed and kept in printed
