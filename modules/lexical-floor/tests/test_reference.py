"""The package against the code its rules were measured with.

The penalty rule, the headline, its interval, the control, the gap, the verdict and the leak note of version 0.4.0
were chosen by a frozen battery (the research repository's docs/floor_checks_2026-11-29/harness, 2026-12-01) that
computed each of them with its own code on version 0.3.1. `phase_b_reference.json` holds what that frozen code
gives on four small made-up sets it never read for a decision, rows included: `phase_c_reference.py` in that folder
wrote it. The package must give the same, or the error rates stated for these rules are not the package's.

Scores are compared to 1e-6 and what is read from their ranks to 1e-9: on the machine that wrote the file both
agree to the last digit, and another numpy or processor may move a logit's last digits without moving a rank."""
import json
from pathlib import Path

import numpy as np
import pytest

from lexical_floor import compare, lexical_floor, ngrams
from lexical_floor.floor import PENALTY_GRID

REF = json.loads((Path(__file__).with_name("phase_b_reference.json")).read_text(encoding="utf-8"))
SETS = {s["name"]: s for s in REF["sets"]}


@pytest.fixture(scope="module", params=sorted(SETS))
def both(request):
    ref = SETS[request.param]
    plain = ngrams.top_ngrams

    def marking(*args, **kwargs):        # the frozen code applied the marking rule at the chosen penalties; the
        return plain(*args, **dict(kwargs, mark=True))   # package makes no mark there, so the rule is forced on here

    ngrams.top_ngrams = marking
    try:
        return ref, lexical_floor(ref["texts"], ref["labels"], ref["groups"], top_ngrams=8)
    finally:
        ngrams.top_ngrams = plain


def test_the_file_is_the_frozen_rules_output():
    assert REF["rule"] == "P2b" and REF["floor_version"] == "0.3.1" and tuple(REF["grid"]) == PENALTY_GRID
    assert sorted(SETS) == ["hot", "nothing", "rare", "uneven"]
    assert any(note for note in SETS["rare"]["floor"]["notes"])            # one set where no penalty can be chosen
    named = [(s, k) for s, ref in SETS.items() for k, m in ref["models"].items() if m["V3"] == "model"]
    assert named and any(SETS[s]["models"][k]["L2"] for s, k in named)     # a verdict for the model, and a leak note


def test_the_folds_the_penalty_and_the_scores(both):
    ref, r = both
    f = ref["floor"]
    assert r["folds"] == ref["folds"]
    assert r["penalty"]["rule"] == "chosen" and r["penalty"]["m"] == f["m"]
    assert r["penalty"]["l2"] == pytest.approx(f["l2"], rel=1e-12)
    assert [bool(n) for n in r["penalty"]["notes"]] == [bool(n) for n in f["notes"]]
    assert np.max(np.abs(np.asarray(r["scores"]) - np.asarray(f["scores"]))) < 1e-6


def test_the_headline_and_its_interval(both):
    ref, r = both
    f = ref["floor"]
    assert [a is None for a in r["per_fold"]] == [a is None for a in f["per_fold"]]
    assert [a for a in r["per_fold"] if a is not None] == pytest.approx([a for a in f["per_fold"] if a is not None], abs=1e-9)
    assert r["fold_mean_auroc"] == pytest.approx(f["H1"], abs=1e-9)
    if f["I1"] is None:
        assert r["fold_mean_interval_95"] is None
    else:
        assert r["fold_mean_interval_95"] == pytest.approx(f["I1"], abs=1e-9)


def test_the_three_controls_and_the_gap(both):
    ref, r = both
    assert len(ref["controls"]) == 3 == len(r["permuted_control_values"])
    for j, c in enumerate(ref["controls"]):
        assert r["control_folds"][j] == c["folds"] and r["settings"]["perm_seed"] + j == c["perm_seed"]
        assert r["penalty"]["control"][j]["m"] == c["m"]
        assert r["permuted_control_values"][j] == pytest.approx(c["H1"], abs=1e-9)
    assert r["control_gap"] == pytest.approx(ref["gap"], abs=1e-9)


def test_the_list_of_n_grams_marked_control_only(both):
    """The marking rule's arithmetic against the frozen code's. Since 2026-12-02 the package applies the rule only
    at one fixed penalty (`lexical_floor.ngrams` says why), so the fixture forces it on at the chosen ones."""
    ref, r = both
    assert r["penalty"]["rule"] == "chosen" and r["top_ngrams"]["marked"] is True
    got = {d: [e["columns"] for e in r["top_ngrams"]["splits"]["control_only"][d]] for d in ("toward_1", "toward_0")}
    assert got == ref["memory_list"]


def test_the_verdict_its_interval_and_the_leak_note(both):
    ref, r = both
    for name, m in ref["models"].items():
        c = compare(m["scores"], ref["labels"], ref["groups"], r, name=name)
        d = c["difference"]
        assert c["verdict"] == m["V3"], name
        assert d["fold_mean"] == pytest.approx(m["diff_H1"], abs=1e-9)
        assert (d["p"] is None) == (m["p_V3"] is None) and (d["p"] is None or d["p"] == pytest.approx(m["p_V3"], abs=1e-9))
        if m["diff_interval_t"] is None:
            assert d["interval_95"] is None
        else:
            assert d["interval_95"] == pytest.approx(m["diff_interval_t"], abs=1e-9)
        assert c["model"]["within_group_auroc"] == pytest.approx(m["wg_model"], abs=1e-9)
        assert c["floor"]["within_group_auroc"] == pytest.approx(m["wg_floor"], abs=1e-9)
        noted = any(n.startswith(f"note: inside groups {name} leads by") for n in c["notes"])
        assert noted == (m["V3"] == "model" and m["L2"]), name            # the note needs a verdict for the model
