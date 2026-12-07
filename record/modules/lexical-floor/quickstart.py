"""Quick start for the lexical floor.

Run it from anywhere:  python quickstart.py   (CPU only, numpy only, a few seconds)

The lexical floor is what a character bag of each row's own text, with a
logistic on top, scores on a labelled set, out of fold with whole groups
held out. Measure it before training a model on the same label: a model
that does not beat it has not shown that it reads anything the text does
not already say. A model that does beat it has beaten this bag of n-grams
on these rows, and no more.

The rows here are made up, so the script needs no data of yours. For your
own data, write one JSON object per line with a text, a 0/1 label and a
group, and run:

    python -m lexical_floor rows.jsonl      (or the installed command: lexical-floor rows.jsonl)

A group is whatever must not be split between training and test: a
session, a task, a trajectory, a user. `python -m lexical_floor -h`
explains the input, the output and every flag. To test your own model
against the floor: write the folds with --folds-out folds.jsonl
--folds-only, score every row with a model trained without that row's
fold, add the score to each row, and run with --compare FIELD.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lexical_floor import compare, compare_lines, lexical_floor, report_lines, top_ngram_lines

# ---- 40 made-up agent sessions of 16 tool calls each, fixed seed. Every session works in a project folder of its
# own and every call starts with `cd <folder> &&`. A call fails more often when it reads a missing path: a signal
# in the call's own text, the same in every session. Ten of the projects are broken and fail far more often: a
# signal only memory of the session can use (the folder name stands for the session's own failure rate), so a
# split that ignores sessions scores it and a grouped split cannot. Some failures have a cause no text shows
# (a flaky disk, say).
PROJECTS = ("atlas billing cobalt dynamo ember falcon garnet harbor iris juniper kestrel lantern meadow nimbus "
            "orchid pepper quartz raven saffron tundra umbra velvet walnut xenon yonder zephyr anvil bramble cinder "
            "driftwood eclipse fjord glacier hemlock indigo jasper koala lotus mosaic nectar").split()
rng = random.Random(11)
broken = set(rng.sample(PROJECTS, 10))
texts, labels, groups, flaky_calls = [], [], [], []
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
        flaky_calls.append(flaky)

# Two made-up model columns, fixed rules with no training. The first sees the flaky disk and the missing path, so
# it leads the floor fairly, inside sessions as much as across them. The second LEAKS: its score is the share of
# failed calls in the row's own session, counting the very row it scores. It leads on the fold mean and not
# inside sessions, and the note flags it.
fair = [1.5 * f + 1.0 * ("missing/" in t) + rng.gauss(0, 0.3) for t, f in zip(texts, flaky_calls)]
share = {g: sum(y for y, h in zip(labels, groups) if h == g) / groups.count(g) for g in PROJECTS}
leak = [share[g] + rng.gauss(0, 1e-3) for g in groups]

# the defaults (the benchmark run below fixes --l2 1e-4); top_ngrams=3 also lists what carries the score
result = lexical_floor(texts, labels, groups, top_ngrams=3)
grouped, ignored = result["fold_mean_auroc"], result["permuted_control_auroc"]
print("Made-up rows: 40 agent sessions of 16 tool calls, each session in a project folder of its own.")
print(f"  the floor, every session held out whole:   AUROC {grouped:.3f}")
print(f"  the same fit with the sessions ignored:     AUROC {ignored:.3f}")
print(f"  gap {ignored - grouped:+.3f}: memory of each project's own failure rate, which a new project cannot use")
print()
for line in report_lines(result):
    print(line)

print()
print("Two made-up model columns, both fixed rules with no training. The first sees a cause of failure")
print("that no text shows (a flaky disk):")
for line in compare_lines(compare(fair, labels, groups, result)):
    print(line)
print()
print("The second is made up to leak: its score is the share of failed calls in the row's own session,")
print("that row's own outcome included:")
for line in compare_lines(compare(leak, labels, groups, result, name="leaky_model")):
    print(line)

print()   # what carries the grouped score (--top-ngrams also lists what moves scores under the control)
for line in top_ngram_lines(result["top_ngrams"], splits=("grouped",)):
    print(line)

print()
print("The same command on CodeTraceBench's public step labels (a 0.15 GB download,")
print("about 0.4 GB on disk once rendered):")
print("  python -m lexical_floor.ctb_download")
print("  python -m lexical_floor.ctb_adapter --render-all")
print("  python -m lexical_floor.ctb_rows")
print("  python -m lexical_floor data/codetracebench/lexical_rows.jsonl --l2 1e-4")
print("prints, in its line on the pooled AUROC, 0.7744 (95% interval 0.740 to 0.806) with the default")
print("numpy fit: the research record's metric at the record's fixed penalty. Its unrounded value,")
print("0.774352, sits so close to the rounding point that another machine may print 0.7743. The")
print("record's 0.7743 came from torch's fit of the same model: add --backend torch to print it (that")
print("needs torch). Without --l2 the penalty of each fold is chosen on inner folds, which takes")
print("many times longer on rows this many, and the report has no pooled line. The data goes to")
print("data/codetracebench under the folder you run the commands in (the three data steps take")
print("--data-dir). Stop if a step ends with an error: python -m lexical_floor.ctb_rows writes")
print("nothing when the data differs from the record's.")
