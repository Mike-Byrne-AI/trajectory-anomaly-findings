"""lexical_floor/selfcheck.py and the calibration file it ships with: the measurement, and the check that makes a
part of it again."""
import copy
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

import lexical_floor
from lexical_floor import floor as lf
from lexical_floor import selfcheck
from lexical_floor.comparison import MEASURED

ROOT = Path(__file__).resolve().parents[1]


def test_the_calibration_file_names_its_build_and_holds_the_sets_the_check_reads():
    cal = selfcheck.calibration()
    assert set(cal) >= {"what", "measured_on", "kinds_of_set", "models", "bars", "counts", "self_check"}
    mo = cal["measured_on"]
    assert re.fullmatch(r"[0-9a-f]{64}", mo["zip_sha256"]) and re.fullmatch(r"[0-9a-f]{64}", mo["frozen_design_sha256"])
    assert mo["command"]["lexical-floor"] == selfcheck.CALIBRATION_RULES_VERSION
    # Package patches can change staging or wording while retaining the measured rules. Their executable
    # continuity, including defaults and imports, is held separately by test_calibration_rules.py.
    sc = cal["self_check"]
    assert set(sc["cells"]) == set(selfcheck.CELLS) == set(sc["all_200"]) and sc["tolerance"] == selfcheck.TOL
    for cell, recs in sc["cells"].items():
        assert len(recs) == sc["sets_per_kind"] and [r["seed"] for r in recs] == list(range(len(recs)))
        assert [label for label, _v in sc["all_200"][cell]] == [label for label, _v in selfcheck.table(cell, recs)]
        for r in recs:
            assert set(selfcheck.MODELS[cell]) <= set(r) and len(r["floor"]["I1"]) == 2 and len(r["floor"]["m"]) == 5
    assert set(cal["counts"]) == {"penalty", "headline", "interval", "verdict", "note", "gap"}
    assert all(x["sets"] == 200 for x in cal["counts"]["verdict"]["cells"].values())


def test_the_rows_are_a_pure_function_of_the_kind_and_the_seed():
    for cell, (_kind, ng, pg, _what) in selfcheck.CELLS.items():
        a, b = selfcheck.rows(cell, 3), selfcheck.rows(cell, 3)
        assert a["texts"] == b["texts"] and a["y"] == b["y"] and a["groups"] == b["groups"]
        assert len(a["texts"]) == ng * pg == len(a["y"]) and len(set(a["groups"])) == ng and set(a["y"]) == {0, 1}
        assert selfcheck.rows(cell, 4)["texts"] != a["texts"]
    assert "texts_b" in selfcheck.rows("T-hot-600", 0) and "texts_b" not in selfcheck.rows("N-alt-640", 0)


def test_one_set_of_each_kind_reads_as_on_the_measured_build():
    result = selfcheck.run(sets=1)
    assert result["sets"] == 3 and result["differences"] == [] and result["sets_that_differ"] == 0
    lines = selfcheck.result_lines(result)
    assert "Set by set: 3 of 3 sets read as on the measured build" in "\n".join(lines)
    for cell, c in result["cells"].items():
        assert c["here"][0]["seed"] == 0 and selfcheck.differences(c["here"][0], c["stored"][0]) == []


def test_a_reading_that_moved_is_named_and_one_inside_the_tolerance_is_not():
    there = selfcheck.calibration()["self_check"]["cells"]["T-hot-600"][0]
    here = copy.deepcopy(there)
    here["floor"]["H1"] += selfcheck.TOL / 2
    assert selfcheck.differences(here, there) == []
    here["floor"]["H1"] += 1e-4
    here["W1"]["verdict"] = "neither" if there["W1"]["verdict"] != "neither" else "model"
    here["floor"]["m"][0] = 0.1 if there["floor"]["m"][0] != 0.1 else 0.3
    assert {name for name, _a, _b in selfcheck.differences(here, there)} == {"floor.H1", "W1.verdict", "floor.m[0]"}
    del here["gap"]
    assert "gap" in {name for name, _a, _b in selfcheck.differences(here, there)}


def test_the_report_sets_each_count_beside_the_measured_builds_and_keeps_the_two_note_rows_apart():
    cal = selfcheck.calibration()
    stored = {cell: recs for cell, recs in cal["self_check"]["cells"].items()}
    result = {"version": lexical_floor.__version__, "measured_on": cal["measured_on"], "differences": [],
              "cells": {cell: {"here": recs, "stored": recs} for cell, recs in stored.items()},
              "sets": sum(len(r) for r in stored.values()), "sets_that_differ": 0}
    lines = selfcheck.result_lines(result)
    shows = "This shows that this install computes on these sets what the measured build computed."
    assert shows in "\n".join(lines)
    notes = [line for line in lines if line.startswith("    the note on the lead inside groups printed")]
    assert len(notes) == 2
    want = [v for label, v in cal["self_check"]["all_200"]["T-hot-600"] if label.startswith("  the note")]
    assert [line.split()[-3:] for line in notes] == [v.split() for v in want] and want[0] != want[1]
    assert any(line.startswith("N-alt-640: ") and line.endswith("640 rows in 40 groups") for line in lines)
    result["differences"] = [{"cell": "N-alt-640", "seed": 0, "reading": "floor.H1", "here": 0.5, "stored": 0.6}]
    result["sets_that_differ"] = 1
    text = "\n".join(selfcheck.result_lines(result))
    n = result["sets"]
    assert f"{n - 1} of {n} sets read as on the measured build" in text and "differs: N-alt-640 set 0, floor.H1" in text
    # the closing lines claim the install computes what the measured build did only when no set differs
    assert shows not in text and "This shows" not in text
    assert "this run does not show that this install computes what\nthat build computed." in text


def test_the_measured_lines_are_read_from_the_file_and_the_compare_line_agrees_with_them():
    cal = selfcheck.calibration()
    lines = selfcheck.measured_lines(cal)
    text = " ".join(line.strip() for line in lines)
    v = cal["counts"]["verdict"]
    worst = max(x["named"] for x in v["cells"].values())
    small = [x["model"] for name, x in v["wins"].items() if name.startswith("W2@")]
    assert f"a winner named in at most {worst} of 200 sets ({len(v['cells'])} pairings" in text
    assert f"the model named in {min(small)} to {max(small)} of 200 sets of 600 and 1,500 rows" in text
    assert all(len(line) <= 110 for line in lines)
    # the line `compare` prints under every verdict is typed in comparison.py: hold it to the file
    assert f"named a winner in at most {worst} of 200 sets" in MEASURED
    assert f"a true edge of 0.03 in {min(small)} to {max(small)} of 200 sets of 600 and 1,500 rows" in MEASURED
    assert all(f"{x['mean_difference']:.2f}" == "0.03" for name, x in v["wins"].items() if name.startswith("W2@"))
    changed = copy.deepcopy(cal)
    changed["counts"]["verdict"]["cells"]["Z1@N-alt-640"]["named"] = 31
    assert "at most 31 of 200 sets" in " ".join(line.strip() for line in selfcheck.measured_lines(changed))
    head = selfcheck.head_lines(cal)
    assert head[0] == f"lexical-floor {lexical_floor.__version__} self-check." and lines[0] in head


def test_the_command_runs_the_check_and_refuses_rows_with_it(monkeypatch, capsys, tmp_path):
    seen = []
    monkeypatch.setattr(selfcheck, "main", lambda argv=None, quiet=False: seen.append(quiet) or 0)
    assert lf.main(["--self-check"]) == 0 and lf.main(["--self-check", "--quiet"]) == 0 and seen == [False, True]
    with pytest.raises(SystemExit) as e:
        lf.main([str(tmp_path / "rows.jsonl"), "--self-check"])
    assert e.value.code == 2 and "--self-check makes its own rows" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        lf.main([])
    assert e.value.code == 2 and "ROWS.jsonl" in capsys.readouterr().err


def test_main_prints_what_was_measured_before_it_reads_a_set_and_exits_1_on_a_difference(monkeypatch, capsys):
    order = []
    cal = selfcheck.calibration()
    stored = {cell: recs[:1] for cell, recs in cal["self_check"]["cells"].items()}

    def fake_run(sets=None, progress=None, differences=()):
        order.append(capsys.readouterr().out)                       # what was printed before the first set
        return {"version": lexical_floor.__version__, "measured_on": cal["measured_on"],
                "cells": {cell: {"here": r, "stored": r} for cell, r in stored.items()},
                "differences": list(differences), "sets": 3, "sets_that_differ": len(differences)}

    monkeypatch.setattr(selfcheck, "run", fake_run)
    assert selfcheck.main(quiet=True) == 0
    assert "What was measured on that build" in order[0] and "Set by set: 3 of 3" in capsys.readouterr().out
    bad = [{"cell": "N-alt-640", "seed": 0, "reading": "gap", "here": 0.1, "stored": 0.2}]
    monkeypatch.setattr(selfcheck, "run", lambda sets=None, progress=None: fake_run(differences=bad))
    assert selfcheck.main(quiet=True) == 1 and "Set by set: 2 of 3" in capsys.readouterr().out


def test_help_describes_the_input_the_output_and_the_method_in_about_thirty_lines():
    out = subprocess.run([sys.executable, "-B", "-m", "lexical_floor", "-h"], capture_output=True, text=True,
                         encoding="utf-8", cwd=ROOT).stdout
    assert 25 <= len(lf.HELP.splitlines()) <= 32 and lf.HELP.strip() in out
    for word in ("Input:", "Output:", "Method:", "--self-check", "NOTES.md"):
        assert word in lf.HELP
    assert max(len(line) for line in lf.HELP.splitlines()) <= 115
    assert not re.search(r"20\d\d-\d\d-\d\d|phase [A-F]\b", lf.HELP + (lf.__doc__ or ""))   # no dated measurement


def test_the_package_exports_the_tools_own_functions_and_the_kit_stays_in_its_modules():
    assert len(lexical_floor.__all__) == len(set(lexical_floor.__all__)) <= 20
    for name in lexical_floor.__all__:
        assert callable(getattr(lexical_floor, name)), name
    for name in ("lexical_floor", "compare", "grouped_kfold", "corrected_t"):      # what the log parser calls
        assert name in lexical_floor.__all__
    from lexical_floor import logistic, metrics, tfidf
    assert callable(logistic.fit_logistic_sparse) and callable(metrics.holm) and callable(tfidf.vectorize_text)
    assert not hasattr(lexical_floor, "probe_baselines")
    with pytest.raises(ImportError):
        __import__("lexical_floor.probe_baselines")


def test_the_calibration_file_is_plain_json_with_no_path_of_this_machine():
    text = selfcheck.CALIBRATION.read_text(encoding="utf-8")
    json.loads(text)
    assert "\\\\" not in text and "Users" not in text and ":/" not in text
