"""A fixed small part of the checks this version's rules were measured with, run again on this machine.

    lexical-floor --self-check        (or: python -m lexical_floor.selfcheck; 3 to 20 minutes, numpy only)

How the penalty is chosen, the fold mean and its interval, the verdict of `compare`, its note on the lead inside
groups and the gap were measured on made-up sets with known answers, up to 200 of each kind, through the installed
command. `calibration.json`, beside this file, holds those counts, the build they were measured on and, for the
first sets of three kinds, every set's readings. This module holds the generators of those three kinds. It
prints what was measured (`measured_lines`), then makes those first sets again, reads them with
this install, and prints each count beside the measured build's count on the same sets and beside its count
over all 200.

What it shows, when every set reads the same: that this install computes on these sets what the measured build
computed. What it does not show: the error rates again. Twenty sets cannot measure a rate of a few in a
hundred, and they are the same sets.

The rows are drawn with Python's `random` and the made-up models' noise with numpy's `default_rng`. A numpy
that drew other numbers from the same seed would move the readings of the models only (the lines that name a
model), not the floor's.
"""
import json
import math
import random
import sys
import textwrap
import time
from pathlib import Path

import numpy as np

if not __package__:                      # run as a file, not with -m or as an installed command
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lexical_floor import __version__  # noqa: E402
from lexical_floor.comparison import compare  # noqa: E402
from lexical_floor.floor import lexical_floor  # noqa: E402

CALIBRATION = Path(__file__).with_name("calibration.json")
CALIBRATION_RULES_VERSION = "0.4.0"       # measured rules, distinct from the installed package's version;
                                        # test_calibration_rules pins their executable source and frozen evidence
TOL = 1e-6                               # a reading equals the measured build's when it is within this
NOTE_PREFIX = "note: inside groups "     # the note on the lead inside groups, as `compare` words it
WORDS = "alpha beta gamma delta eps zeta eta theta iota kappa lambda mu nu xi pi rho sigma tau phi chi psi".split()
SYL = ["ka", "lo", "mi", "ne", "su", "ta", "ri", "po", "ve", "zu", "ba", "do", "fe", "gu", "hi", "jo"]
CMDS = ["cat", "ls", "grep -n foo", "python", "head -20", "wc -l"]
# the three kinds read here, by the names the checks gave them: (generator, groups, rows per group, what it is)
CELLS = {
    "N-alt-640": ("alt", 40, 16, "text that holds nothing, the groups' failure rates 0.1 and 0.8 in turn"),
    "N-drawn-640": ("drawn", 40, 16, "text that holds nothing, three groups in ten (drawn) with a high failure rate"),
    "T-hot-600": ("T", 60, 10, "text with a weak signal, three groups in ten (drawn) failing more often"),
}
MODELS = {"N-alt-640": ("Z1",), "N-drawn-640": ("Z1",), "T-hot-600": ("Z2", "W1", "K1")}


def calibration():
    """The shipped file as a dict: the counts over all the sets of every kind, the build they were measured on,
    and each set's readings for the sets this module makes again."""
    return json.loads(CALIBRATION.read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ the rows

def _alt(rng, ng, pg):
    texts, y, g = [], [], []
    for k in range(ng):
        rate = 0.8 if k % 2 else 0.1
        for _ in range(pg):
            texts.append("".join(rng.choice("abcdefgh ") for _ in range(30)))
            y.append(int(rng.random() < rate))
            g.append(f"g{k:03d}")
    return {"texts": texts, "y": y, "groups": g}


def _drawn(rng, ng, pg):
    texts, y, g = [], [], []
    for k in range(ng):
        "".join(rng.choice(SYL) for _ in range(4))        # a name the first version of these rows drew: kept, unused
        high = rng.random() < 0.3
        for _ in range(pg):
            missing = rng.random() < 0.3
            path = f"{'missing' if missing else 'src'}/{rng.choice(['a', 'b', 'c', 'd'])}.py"
            cmd = rng.choice(CMDS)
            texts.append(f"{cmd} {path}")
            y.append(int(rng.random() < (0.7 if high else 0.05)))
            g.append(f"g{k}")
    return {"texts": texts, "y": y, "groups": g}


def _two_texts(rng, ng, pg, hot=0.25, flip=0.2):
    """Two texts per row, each a marker of a hidden cause z that is wrong with chance `flip`; a second cause h is
    in no text; both texts carry the group's name; three groups in ten (drawn) add `hot` to the failure chance."""
    ta, tb, y, g, z_, h_ = [], [], [], [], [], []
    for k in range(ng):
        name = "".join(rng.choice("bcdfghjklmnpqrstvwxz") + rng.choice("aeiou") for _ in range(3)) + str(k)
        is_hot = rng.random() < 0.3
        for _ in range(pg):
            z = rng.random() < 0.35
            h = rng.random() < 0.3
            ma = z if rng.random() > flip else not z
            mb = z if rng.random() > flip else not z
            w1 = " ".join(rng.choice(WORDS) for _ in range(3))
            w2 = " ".join(rng.choice(WORDS) for _ in range(3))
            ta.append(f"cd {name} && {'qqfail' if ma else 'okpath'} {w1}")
            tb.append(f"in {name}: {'zzbroke' if mb else 'fine'} {w2}")
            p = 0.08 + 0.35 * z + 0.3 * h + hot * is_hot
            y.append(int(rng.random() < p))
            g.append(f"g{k}")
            z_.append(float(z))
            h_.append(float(h))
    return {"texts": ta, "texts_b": tb, "y": y, "groups": g, "z": np.array(z_), "h": np.array(h_)}


def rows(cell, seed):
    """The rows of set `seed` of the kind `cell`: a dict with `texts`, `y` (0/1), `groups` and, for T-hot-600,
    a second text `texts_b` and the two hidden causes `z` and `h`. A pure function of its arguments."""
    kind, ng, pg, _what = CELLS[cell]
    return {"alt": _alt, "drawn": _drawn, "T": _two_texts}[kind](random.Random(seed), ng, pg)


# ------------------------------------------------------------------------------------------------ the models

def _fold_sd(s, folds):
    out = np.zeros_like(s)
    for f in np.unique(folds):
        m = folds == f
        out[m] = s[m].std()
    return out


def _group_rate(y, groups):
    tot, cnt = {}, {}
    for gi, yi in zip(groups, y):
        tot[gi] = tot.get(gi, 0.0) + yi
        cnt[gi] = cnt.get(gi, 0) + 1
    return np.array([tot[gi] / cnt[gi] for gi in groups])


def model_scores(kind, d, seed, floor_b=None, folds=None, coef=None):
    """A made-up model's score column, as the checks built it. Z1: noise, N(0, 1). Z2: the floor of the second
    text, which is worth as much as the first, so there is no true difference. W1: a model that sees both hidden
    causes, one of which no text shows. K1: the second text's floor plus `coef` x (the SD of that floor's scores
    in the row's fold) x the failure rate of the row's own group, the row included: a leak of the labels."""
    rng = np.random.default_rng(seed + 1000)
    n = len(d["y"])
    if kind == "Z1":
        return rng.normal(0, 1, n)
    if kind == "Z2":
        return np.asarray(floor_b, float)
    if kind == "W1":
        return d["z"] + d["h"] + rng.normal(0, 0.5, n)
    if kind == "K1":
        base = np.asarray(floor_b, float)
        return base + coef * _fold_sd(base, np.asarray(folds)) * _group_rate(np.asarray(d["y"], float), d["groups"])
    raise ValueError(kind)


# ------------------------------------------------------------------------------------------------ one set

def _compare_rec(c):
    return {"verdict": c["verdict"], "diff": c["difference"]["fold_mean"], "p": c["difference"]["p"],
            "note": bool(any(n.startswith(NOTE_PREFIX) for n in c["notes"]))}


def read_set(cell, seed, coef=None):
    """The readings of one set, in the shape `calibration.json` stores them: the floor at its defaults (`H1` the
    fold mean, `I1` its interval, `m` each fold's penalty multiplier), the `gap`, and for each made-up model the
    verdict, the difference of the fold means, its p value and whether the note on the lead inside groups printed."""
    d = rows(cell, seed)
    y, g = d["y"], d["groups"]
    rec = {"seed": seed}
    floor_b = folds = None
    if "texts_b" in d:
        rb = lexical_floor(d["texts_b"], y, g, control=False)
        floor_b, folds = rb["scores"], rb["folds"]
        rec["fb"] = {"H1": rb["fold_mean_auroc"]}
    r = lexical_floor(d["texts"], y, g)
    rec["floor"] = {"H1": r["fold_mean_auroc"], "I1": r["fold_mean_interval_95"], "m": r["penalty"]["m"]}
    rec["gap"] = r["control_gap"]
    for kind in MODELS[cell]:
        rec[kind] = _compare_rec(compare(model_scores(kind, d, seed, floor_b, folds, coef), y, g, r))
    return rec


def _leaves(here, there, path=""):
    """(path, here, there) for every reading of `there` that `here` does not match: a number within TOL, anything
    else equal."""
    if isinstance(there, dict):
        return [x for k, v in there.items() for x in _leaves((here or {}).get(k), v, f"{path}.{k}" if path else k)]
    if isinstance(there, list):
        if not isinstance(here, list) or len(here) != len(there):
            return [(path, here, there)]
        return [x for i, (a, b) in enumerate(zip(here, there)) for x in _leaves(a, b, f"{path}[{i}]")]
    if isinstance(there, float) and isinstance(here, (int, float)) and not isinstance(here, bool):
        return [] if abs(here - there) <= TOL else [(path, here, there)]
    return [] if here == there else [(path, here, there)]


def differences(here, there):
    """The readings of one set that differ from the stored ones, as (name, here, stored)."""
    return _leaves(here, there)


# ------------------------------------------------------------------------------------------------ the counts

def half_left_out(rec):
    lo, hi = rec["floor"]["I1"]
    return not (lo <= 0.5 <= hi)


def table(cell, recs):
    """The counts of one kind over the sets `recs`, as (label, value) pairs in print order. The same function
    reads the sets made here, the stored sets, and (when the file was made) all 200."""
    n = len(recs)
    mean = lambda vals: sum(vals) / len(vals)                                         # noqa: E731
    out = [("mean of the grouped AUROC (the fold mean)", f"{mean([r['floor']['H1'] for r in recs]):.4f}")]
    if cell.startswith("N-"):
        out += [("its 95% interval leaves one half out", f"{sum(half_left_out(r) for r in recs)} of {n}"),
                ("a column of pure noise named better or worse", f"{sum(r['Z1']['verdict'] != 'neither' for r in recs)} of {n}"),
                ("mean gap (control minus grouped)", f"{mean([r['gap'] for r in recs]):+.4f}")]
        return out
    w1 = [r for r in recs if r["W1"]["verdict"] == "model"]
    k1 = [r for r in recs if r["K1"]["verdict"] == "model"]
    out += [("a second text's floor, no true difference: named", f"{sum(r['Z2']['verdict'] != 'neither' for r in recs)} of {n}"),
            ("a model that sees what no text shows: named", f"{len(w1)} of {n}"),
            ("  the note on the lead inside groups printed", f"{sum(r['W1']['note'] for r in w1)} of {len(w1)}"),
            ("a model made to leak its group's labels: named", f"{len(k1)} of {n}"),
            ("  the note on the lead inside groups printed", f"{sum(r['K1']['note'] for r in k1)} of {len(k1)}"),
            ("mean gap (control minus grouped)", f"{mean([r['gap'] for r in recs]):+.4f}")]
    return out


# ------------------------------------------------------------------------------------------------ the run

def run(sets=None, progress=None):
    """Make the sets again and read them. `sets` limits the sets of each kind (the tests read one); None reads
    all the file stores. Returns {"cells": {kind: {"here": [...], "stored": [...]}}, "differences": [...]}."""
    cal = calibration()
    sc = cal["self_check"]
    out = {"version": __version__, "measured_on": cal["measured_on"], "cells": {}, "differences": []}
    for cell in CELLS:
        stored = sc["cells"][cell][:sets]
        here = []
        for i, there in enumerate(stored):
            if progress:
                progress(f"{cell}: set {i + 1} of {len(stored)}")
            rec = read_set(cell, there["seed"], sc["coef"].get(f"K1@{cell}"))
            here.append(rec)
            out["differences"] += [{"cell": cell, "seed": there["seed"], "reading": name, "here": a, "stored": b}
                                   for name, a, b in differences(rec, there)]
        out["cells"][cell] = {"here": here, "stored": stored}
    out["sets"] = sum(len(c["here"]) for c in out["cells"].values())
    out["sets_that_differ"] = len({(x["cell"], x["seed"]) for x in out["differences"]})
    return out


def _span(vals, fmt="{}"):
    lo, hi = fmt.format(min(vals)), fmt.format(max(vals))
    return lo if lo == hi else f"{lo} to {hi}"


def _listed(parts):
    parts = list(parts)
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _rows_of(names):
    """The row counts in names like "W1@T-hot-600", as words: "600 and 1,500"."""
    return _listed(f"{n:,}" for n in sorted({int(name.rsplit("-", 1)[1]) for name in names}))


def _within(values):
    """The largest distance from zero, rounded up at four decimals, so that "within" holds."""
    return f"{math.ceil(max(abs(v) for v in values) * 1e4 - 1e-9) / 1e4:.4f}"


def measured_lines(cal=None):
    """What was measured, as lines. Every number is read from `calibration.json`; the
    README's sentences on how often the tool errs quote these lines."""
    cal = cal or calibration()
    c = cal["counts"]
    v, iv, note, gap = c["verdict"], c["interval"], c["note"], c["gap"]
    n = next(iter(v["cells"].values()))["sets"]
    null = sorted(x["named"] for x in v["cells"].values())
    lines = [f"What was measured on that build, {n} made-up sets of each kind, at the default settings:",
             f"  the verdict, no true difference: a winner named in at most {null[-1]} of {n} sets ({len(null)} pairings "
             f"of a kind of set with a model; at most {null[-2]} in the other {len(null) - 1})"]
    for kind, what in (("W2", "a small true lead"), ("W1", "a large true lead")):
        w = {name: x for name, x in v["wins"].items() if name.startswith(kind + "@")}
        lines.append(f"  the verdict, {what} (the model ahead by {_span([x['mean_difference'] for x in w.values()], '{:.2f}')} "
                     f"on average): the model named in {_span([x['model'] for x in w.values()])} of {n} sets of "
                     f"{_rows_of(w)} rows")
    half, cov = list(iv["leaves_half_out"].values()), [x["covered"] for x in iv["coverage"].values()]
    lines += [f"  the 95% interval, text that holds nothing: one half left out in {_span(half)} of {n} sets "
              f"({len(half)} kinds; {round(0.05 * n)} would be 5%)",
              f"  the 95% interval, text with a signal: the mean of its kind of set inside in {_span(cov)} of {n} sets "
              f"({len(cov)} kinds)"]
    leak = [x for x in note["K"].values() if x["gating"]]
    honest = list(note["W"].values())
    real = [x for name, x in note["reported"].items() if name.startswith("G1@") and x["wins"]]
    lines += ["  the note on the lead inside groups, a model made to leak its group's labels: printed on "
              + _listed(f"{x['wins'] - x['note_off']} of {x['wins']}" for x in leak) + " wins",
              f"  the same note, a model whose true lead comes from a cause of the row: printed on at most "
              f"{max(x['note_on'] for x in honest)} of its {_span([x['wins'] for x in honest])} wins ({len(honest)} "
              f"pairings; no model of the battery was built to lead through an error of the floor's that is the "
              f"same for every row of a group, and a model that leads through one can draw the note with no leak: "
              f"NOTES.md has a case)",
              "  the same note, a model that reads a real property of its group: printed on "
              + _listed(f"{x['note_on']} of {x['wins']}" for x in real) + " wins (the note cannot tell this from a leak)"]
    made_up = [x["mean"] for name, x in c["penalty"]["cells"].items() if not name.startswith("B-")]
    lines += [f"  the grouped AUROC, text that holds nothing: its mean within {_within(x['mean'] for x in c['headline']['cells'].values())} "
              f"of one half ({len(c['headline']['cells'])} kinds)",
              f"  the gap, nothing to memorise: its mean within {_within(x['mean'] for x in gap['no_memory'].values())} of zero "
              f"({len(gap['no_memory'])} kinds); with memory of groups made in: "
              + _listed(f"{x['mean_gap']:.3f}" for x in gap["memory"].values()),
              f"  the chosen penalty against a scikit-learn logistic over the same n-grams, its penalty tuned on inner "
              f"grouped folds: the floor's mean within {_within(made_up)} ({len(made_up)} kinds), and "
              f"{c['penalty']['benchmark']['diff']:+.4f} on the public benchmark"]
    return [part for line in lines for part in textwrap.wrap(line, 110, subsequent_indent="      ")]


def head_lines(cal=None):
    """The lines printed before any set is made: the measured build and what was measured on it."""
    cal = cal or calibration()
    mo = cal["measured_on"]
    n_each = cal["self_check"]["sets_per_kind"]
    return [f"lexical-floor {__version__} self-check.",
            f"The measured build: lexical-floor {mo['command']['lexical-floor']} with numpy {mo['command']['numpy']} "
            f"on Python {mo['command']['python']}, {mo['date']}; {mo['sets']:,} sets, read through the installed "
            f"command.", ""] + measured_lines(cal) + [
            "", f"Now the first {n_each} sets of three of those kinds are made again and read with this install."]


def result_lines(result):
    """The lines printed after the sets were read: one table per kind, and how many sets read the same."""
    cal = calibration()
    lines = []
    head = f"  {'':50s} {'here':>10s}   {'measured build,':>16s}   {'measured build,':>16s}"
    head2 = f"  {'':50s} {'':>10s}   {'the same sets':>16s}   {'all 200 sets':>16s}"
    for cell, c in result["cells"].items():
        _kind, ng, pg, what = CELLS[cell]
        lines += [f"{cell}: {what}; {ng * pg} rows in {ng} groups", head, head2]
        all200 = cal["self_check"]["all_200"][cell]                 # the same rows in the same order (a label repeats)
        for (label, a), (_l, b), (_m, z) in zip(table(cell, c["here"]), table(cell, c["stored"]), all200):
            lines.append(f"  {label:50s} {a:>10s}   {b:>16s}   {z:>16s}")
        lines.append("")
    same = result["sets"] - result["sets_that_differ"]
    lines.append(f"Set by set: {same} of {result['sets']} sets read as on the measured build (every number within "
                 f"{TOL:g}; every penalty, verdict and note the same).")
    for x in result["differences"][:8]:
        lines.append(f"  differs: {x['cell']} set {x['seed']}, {x['reading']}: here {x['here']!r}, measured build "
                     f"{x['stored']!r}")
    if len(result["differences"]) > 8:
        lines.append(f"  and {len(result['differences']) - 8} more readings")
    if result["differences"]:
        lines.append("A difference in last digits may come from another numpy or processor; a difference only in "
                     "the lines that name a model, from a numpy that draws other noise from the same seed.")
        lines += ["", "Not every set read as on the measured build, so this run does not show that this install "
                  "computes what", "that build computed. It does not measure the"]
    else:
        lines += ["", "This shows that this install computes on these sets what the measured build computed. It "
                  "does not measure the"]
    lines += ["error rates again: these few sets cannot, and they are the same sets. The right-hand column and the "
              "list above",
              "are the measurement; calibration.json in the package holds it for every kind of set",
              "(lexical_floor.selfcheck.calibration())."]
    return lines


def report_lines(result):
    """The whole printed report of `run`, as a list of lines."""
    return head_lines() + [""] + result_lines(result)


def main(argv=None, quiet=False):
    """Print what was measured, run the check and print its tables. Exit status 0 when every set reads as on the
    measured build, else 1."""
    t0 = time.time()
    progress = None if quiet else (lambda msg: print(f"[{time.time() - t0:5.0f}s] {msg}", file=sys.stderr, flush=True))
    for line in head_lines() + [""]:
        print(line)
    sys.stdout.flush()
    result = run(progress=progress)
    for line in result_lines(result):
        print(line)
    print(f"Took {time.time() - t0:.0f} s.")
    return 1 if result["differences"] else 0


if __name__ == "__main__":
    sys.exit(main())
