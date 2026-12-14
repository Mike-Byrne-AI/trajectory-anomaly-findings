"""The lexical floor: how well a bag of character n-grams of each row's own text, with a logistic on top,
predicts a 0/1 label, out of fold, with every group held out whole.

Measure it before training a model to predict the same label: a model that does not beat this number has not
shown that it reads anything the text itself does not already say. The reverse does not hold: a model that
beats it has beaten this bag of n-grams on these rows, and no more. From the trajectory-anomaly research record.

Input: a JSON-lines file, one object per line, for example
  {"text": "cat src/missing.py", "label": 1, "group": "session-17"}
  text   the row's text: a string (a number or other JSON value is written out as JSON; null is refused)
  label  0 or 1 (true and false are accepted)
  group  whatever must not be split between training and test: a session, a task, a trajectory, a user
         (a string, or any other JSON value, read as its JSON text; a text and a value that read alike, such
         as "1" and 1, are refused, since they would be one group, and so is one number written two ways,
         such as 7 and 7.0, since it would be two; null is refused)
Other fields are ignored; --text, --label and --group name different fields. Blank lines are skipped and a
UTF-8 byte-order mark is accepted. A lone surrogate escape such as "\\ud800" in a text is read as "?". The
run stops when no training row of some fold has an n-gram (every text empty, for one, or shorter than the
n-gram); otherwise rows without one are counted in a note.

Output: rows, positives and groups; the penalty of each fold; the grouped AUROC, which is the mean of the
per-fold AUROCs, with a 95% interval (a t interval over the folds, widened for the training rows the fits
share); the AUROC inside each fold; a permuted control, the same fit on folds with the group ids shuffled
across rows, so that a group's rows sit on both sides of a split (what a careless split that ignores groups
would report), as the mean of three shuffles with the lowest and the highest; and the gap between the two. A
control far above the grouped score is a higher score when rows from the same groups can enter both training and
evaluation. The gap alone does not establish memorisation; report the grouped score. When the permuted folds
leave a training fold without one of the labels, or memory runs out during its fits, the control is reported
as not computed, with the reason;
--no-control skips it and says so. Warnings: a fit that uses every iteration or evaluation it is allowed, folds
of very unequal size, a label with few rows in all or in a fold. Every AUROC is ranked on the logistic's logits
(the out-of-fold scores --json-out writes), not on probabilities; the folds' fits can differ in penalty and so
in scale, so compare scores inside a fold, not across folds.

The penalty. Without --l2 the L2 penalty of each fold is chosen on that fold's training rows alone: l2 = m /
training rows with m from 0.1, 0.3, 1, 3, 10, 30, the one with the highest mean AUROC over three inner folds
that keep groups whole (the control's inner folds ignore groups, as the control does). A tie goes to the
stronger penalty; a fold with an inner split that lacks a label uses m = 1 and the report says so. That is
nineteen fits a fold where a fixed penalty needs one. --l2 VALUE fixes the penalty for every fold. --l2 1e-4 is
the research record's setting, and with it the record's own metric is printed as well: the pooled AUROC, all
folds ranked together, with its interval from 1,000 redraws of whole groups. The pooled value is printed at no
other setting: when folds differ in their score level it can read low on text that holds nothing, where the
fold mean does not (NOTES.md has the measurement).

Your own model against the floor: write the folds first (--folds-out FILE --folds-only, no fit), score every
row with a model trained without that row's fold, put the score in each row and run with --compare FIELD. The
report then sets the two side by side on the same rows and folds: the difference of the fold means with a 95%
interval, and a verdict from a t test on the per-fold differences (both widened for the training rows the fits
share). It is only fair if your scores are held-out predictions made that way; nothing in the scores can show
it. How often the verdict errs was measured on made-up sets with known answers, at the default settings
(--self-check prints the counts; the comparison prints, under its verdict, how often it named a winner where
there was no difference and how often it named a small true edge). When the per-fold differences are all one
value there is no spread between folds to test against: no interval and no test are given. When the verdict
names the model and its lead inside groups is under half its lead on the fold mean, a note says so: most of the
lead then rests on something constant within a group, which is a leak of the test groups' labels, a real
property of the group, or an error of the floor's own that is the same for every row of a group (text that
names the group can cause one), and the scores cannot tell which. When no group holds both labels that check
cannot run, and a note says that instead.
--top-ngrams K lists the n-grams that move held-out scores most (see lexical_floor.ngrams).

Method (the defaults): character 3 and 4 grams of each text's first 512 UTF-8 bytes, lowercased, hashed into
2**18 columns; sublinear tf, idf fitted on each fold's training rows only, rows scaled to unit length; an L2
logistic fitted by L-BFGS (100 iterations), its penalty chosen as above; 5 folds that keep every group whole
(seed 0). With --analyzer word the default is word 1 and 2 grams. CPU only; needs numpy only. The fit is
torch's L-BFGS ported to numpy step for step (PyTorch's notice and licence for that part are in the package's
NOTICE file); --backend torch runs torch's own (it needs torch), the reference the record's numbers came from.
The two agree to about five decimals on the public benchmark (NOTES.md has both numbers).

--self-check takes no rows: it makes 60 made-up sets again, a small part of those the rules were measured on,
reads them with this install and prints its counts beside the measured ones (lexical_floor.selfcheck).

Folds depend on the groups and their sizes, not on row order; reordering rows changes the permuted control
and, through the order of floating point sums, the last digits of the scores. The numpy fit uses up to eight
threads and gives the same scores whatever their number. Torch runs on at most eight CPU threads during the
call (its thread count also moves the last digits), and the caller's setting is restored.
"""
import argparse
import contextlib
import faulthandler
import json
import math
import numbers
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

if not __package__:                      # run as a file, not with -m or as an installed command
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lexical_floor import tfidf  # noqa: E402
from lexical_floor.grouped_folds import fold_splits, grouped_kfold, permuted_grouping, straddling_groups  # noqa: E402
from lexical_floor.logistic import (BACKENDS, DEFAULT_BACKEND, BackendError, fit_logistic_sparse,  # noqa: E402
                                    limit_threads, require_torch, score_sparse_batches)
from lexical_floor.metrics import (FLAT_SPREAD, auroc_rank, cluster_bootstrap_auroc_ci, corrected_t,  # noqa: E402
                                   labels_digest, partition_digest)

DEFAULTS = {"analyzer": "char", "ngram": [3, 4], "cap_bytes": 512, "dim": 1 << 18, "hash_seed": 0, "l2": None,
            "max_iter": 100, "n_folds": 5, "fold_seed": 0, "perm_seed": 1, "control_shuffles": 3, "bootstrap_B": 1000,
            "bootstrap_seed": 0, "batch_rows": 8192, "max_threads": 8, "backend": DEFAULT_BACKEND}
PENALTY_GRID = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)     # the multipliers m tried when l2 is None: l2 = m / training rows
INNER_FOLDS = 3              # inner folds of each fold's training rows, on which m is chosen (their seed is 0)
RECORD_L2 = 1e-4             # the research record's fixed penalty: at it the record's pooled metric is printed too
INTERVAL_MIN_DRAWS = 100     # fewer redraws give no interval worth printing (one redraw gives one of zero width)
WORD_NGRAM = [1, 2]          # the default n-gram range when analyzer is "word"
INT_LOWER = {"cap_bytes": 1, "dim": 1, "n_folds": 2, "bootstrap_B": 1, "max_iter": 1, "batch_rows": 1,
             "max_threads": 1, "control_shuffles": 1, "bootstrap_seed": 0, "fold_seed": None, "perm_seed": None,
             "hash_seed": None}
FOLD_SIZE_WARN = 2           # warn when the largest fold holds more than this many times the rows of the smallest
LABEL_MIN_ROWS = 10          # warn when a label has fewer rows than this in all
FOLD_LABEL_MIN = 2           # warn when a fold holds fewer rows of a label than this


class FoldLabelError(ValueError):
    """A fold's training rows hold only one label, so no model can be fitted for it."""


def cap_text(text, cap):
    """The first `cap` UTF-8 bytes of a text; a character cut in half is dropped, a lone surrogate becomes '?'."""
    return (text or "").encode("utf-8", "replace")[:cap].decode("utf-8", "ignore")


def _json_rows(path):
    """(where, row) for every non-blank line of a JSON-lines file, in order; where = "path:line"."""
    with open(path, "rb") as fh:
        for n, raw in enumerate(fh, 1):
            where = f"{path}:{n}"
            try:
                line = raw.decode("utf-8")
            except UnicodeDecodeError as e:
                raise ValueError(f"{where}: not UTF-8 text ({e.reason} at byte {e.start}); "
                                 f"save the file as UTF-8") from None
            if n == 1:
                line = line.lstrip("\ufeff")
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{where}: not valid JSON ({e.msg} at column {e.colno})") from None
            if not isinstance(row, dict):
                raise ValueError(f"{where}: a line must be one JSON object, got {type(row).__name__}")
            yield where, row


def _finite_number(v) -> bool:
    """True for an int or a float (not a bool) that is finite as a float; an integer past a float's range is not."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(float(v))
    except OverflowError:
        return False


def read_scores(path, field):
    """One float per row from a numeric field of the same JSON-lines file `read_rows` reads, in the same order
    (blank lines skipped alike). A missing field, a string, a bool, null, NaN, infinity or an integer too large
    for a float is refused by line."""
    out = []
    for where, row in _json_rows(path):
        if field not in row:
            raise ValueError(f"{where}: no field {field!r} to compare (fields here: "
                             f"{', '.join(map(repr, row)) or 'none'})")
        v = row[field]
        if not _finite_number(v):
            shown = repr(v) if len(repr(v)) <= 40 else repr(v)[:37] + "..."
            raise ValueError(f"{where}: the score {field!r} is {shown}; it must be a finite number")
        out.append(float(v))
    return out


def _group_key(g):
    """A group id as the text the folds are made of: a string as it is, anything else as its JSON text with an
    object's keys sorted, so that one object is one group however its keys were written."""
    return g if isinstance(g, str) else json.dumps(g, ensure_ascii=False, sort_keys=True)


def _whole_floats_as_integers(g):
    """A group value with every whole-valued float in it turned into an integer, so that `7` and `7.0` come out
    the same. Lists and objects are walked; everything else is returned as it is."""
    if isinstance(g, float):
        return int(g) if math.isfinite(g) and g == int(g) else g
    if isinstance(g, list):
        return [_whole_floats_as_integers(v) for v in g]
    if isinstance(g, dict):
        return {k: _whole_floats_as_integers(v) for k, v in g.items()}
    return g


def read_rows(path, text="text", label="label", group="group"):
    """(texts, labels, groups) from a JSON-lines file, in file order. Every refusal names the file and line. A
    group that is not a string is read as its JSON text (`_group_key`); a text and a value that read alike, such
    as "1" and 1, would then be one group, so that file is refused. So is a file in which one number is written
    as an integer in one row and with a fraction of zero in another, such as 7 and 7.0, inside a list or an
    object too: the two would be two groups, where Python counts them as one."""
    texts, labels, groups = [], [], []
    kinds = {}                                   # group text -> (it was a string, where it was first seen)
    written = {}                                 # a value's text with 7.0 read as 7 -> (its text, where first seen)
    for where, row in _json_rows(path):
        for key in (text, label, group):
            if key not in row:
                raise ValueError(f"{where}: no field {key!r} (fields here: {', '.join(map(repr, row)) or 'none'}); "
                                 f"name the right one with --text, --label or --group")
        t, y, g = row[text], row[label], row[group]
        if t is None:
            raise ValueError(f"{where}: the text field {text!r} is null; give it a string (an empty one is fine)")
        if isinstance(y, bool) or y in (0, 1):
            y = int(y)
        else:
            raise ValueError(f"{where}: label {y!r} is not 0 or 1")
        if g is None or (isinstance(g, float) and g != g):       # null, or the NaN that Python's json reads
            raise ValueError(f"{where}: the group field {group!r} is {'null' if g is None else 'NaN'}; every row "
                             f"needs a group")
        key, is_text = _group_key(g), isinstance(g, str)
        was_text, first = kinds.setdefault(key, (is_text, where))
        if was_text != is_text:
            raise ValueError(f"{where}: the group {g!r} and the group at {first} are a text and a value that read "
                             f"alike ({key}), and would be counted as one group; give them one type, or ids that "
                             f"differ")
        if not is_text:
            as_first, first = written.setdefault(_group_key(_whole_floats_as_integers(g)), (key, where))
            if as_first != key:
                raise ValueError(f"{where}: the group {key} and the group {as_first} at {first} are one value "
                                 f"written two ways, and would be "
                                 f"counted as two groups; write it one way")
        texts.append(t if isinstance(t, str) else json.dumps(t, ensure_ascii=False))
        labels.append(y)
        groups.append(key)
    return texts, labels, groups


def build_store(texts, directory, settings):
    """Hashed n-gram counts of every capped text, on disk (`CsrStore`), in row order."""
    s = settings
    store = tfidf.CsrStore(directory, "lexical", dim=s["dim"], mode="w")
    try:
        for t in texts:
            store.append(*tfidf.vectorize_text(cap_text(t, s["cap_bytes"]), s["analyzer"], tuple(s["ngram"]),
                                               s["dim"], s["hash_seed"]))
        return store.finalize()
    except BaseException:                    # stopped while hashing: close the two files being written, so that
        store._fi.close()                    # the temporary folder that holds them can be removed
        store._fd.close()
        raise


def _fold_data(store, train, batch):
    """The TF-IDF values of every stored row with idf from the training rows only, aligned with the store's layout."""
    idf = tfidf.idf_from_df(tfidf.document_frequency(store, train, batch), len(train))
    data = np.zeros(max(1, store.nnz), dtype=np.float32)
    n = store.n_rows
    for k in range(0, n, batch):
        ids = np.arange(k, min(n, k + batch))
        indptr, indices, counts = store.rows(ids)
        s, e = int(store.indptr[ids[0]]), int(store.indptr[ids[-1] + 1])
        if e > s:
            data[s:e] = tfidf.transform_rows(indptr, indices, counts, idf)
    return data


def _batches(store, data, ids, batch, y=None):
    ids = np.asarray(ids, dtype=np.int64)

    def gen():
        for k in range(0, len(ids), batch):
            sel = ids[k:k + batch]
            starts, ends = store.indptr[sel], store.indptr[sel + 1]
            indptr = np.concatenate([[0], np.cumsum(ends - starts)]).astype(np.int64)
            if indptr[-1] == 0:
                indices, values = np.zeros(0, np.int32), np.zeros(0, np.float32)
            else:
                take = tfidf.gather_index(starts, ends - starts, indptr)
                indices, values = np.asarray(store.indices[take]), data[take]
            yield (indptr, indices, values, y[sel]) if y is not None else (indptr, indices, values)
    return gen


def _add_contributions(acc, store, data, ev, model, y, batch):
    """Add, per column, each held-out row's term (its weight times its TF-IDF value) to acc["pos"] or acc["neg"]
    by the row's label."""
    w = model[0]
    w = np.asarray(w.detach().numpy() if hasattr(w, "detach") else w, dtype=np.float64)   # a torch or numpy model
    for key in ("pos", "neg"):
        acc.setdefault(key, np.zeros(store.dim, dtype=np.float64))
    for k in range(0, len(ev), batch):
        sel = ev[k:k + batch]
        starts, ends = store.indptr[sel], store.indptr[sel + 1]
        indptr = np.concatenate([[0], np.cumsum(ends - starts)]).astype(np.int64)
        if indptr[-1] == 0:
            continue
        take = tfidf.gather_index(starts, ends - starts, indptr)
        cols = np.asarray(store.indices[take], dtype=np.int64)
        terms = data[take].astype(np.float64) * w[cols]
        is_pos = np.repeat(y[sel] == 1, np.diff(indptr))
        acc["pos"] += np.bincount(cols[is_pos], weights=terms[is_pos], minlength=store.dim)
        acc["neg"] += np.bincount(cols[~is_pos], weights=terms[~is_pos], minlength=store.dim)


def stopped_at_limit(used, max_iter) -> bool:
    """True when an L-BFGS fit used every iteration it was allowed, or every evaluation (max_iter * 5 // 4, as in
    torch): it may not have converged. `used` is the dict `fit_logistic_sparse` fills (n_iter, func_evals)."""
    return used.get("n_iter", 0) >= max_iter or used.get("func_evals", 0) >= max_iter * 5 // 4


def _both_labels(y) -> bool:
    return bool(len(y)) and y.min() == 0 and y.max() == 1


def choose_penalty(store, labels, train, keys, settings):
    """(m, note): the penalty multiplier for one fold, chosen on its training rows alone. `keys` holds one group
    key per training row; the INNER_FOLDS inner folds keep every key's rows together (pass one key per row for
    inner folds that ignore groups). For each m of PENALTY_GRID a logistic is fitted at l2 = m / inner training
    rows on each inner fold's other rows and read by its AUROC on the inner fold; the m with the highest mean
    wins, an exact tie going to the larger m (the stronger penalty). When an inner fold, or the rows outside it,
    lack a label, no choice is made: m is 1 and `note` says which inner fold; otherwise `note` is empty."""
    s = settings
    y = np.asarray(labels, dtype=np.int64)
    train = np.asarray(train, dtype=np.int64)
    batch = int(s["batch_rows"])
    inner = np.asarray(grouped_kfold(list(keys), INNER_FOLDS, 0))
    splits = []
    for f in range(INNER_FOLDS):
        itr, iev = train[inner != f], train[inner == f]
        if not (_both_labels(y[itr]) and _both_labels(y[iev])):
            return 1.0, f"inner fold {f} lacks a label"
        splits.append((itr, iev))
    y32 = y.astype(np.float32)
    per_m = {m: [] for m in PENALTY_GRID}
    for itr, iev in splits:
        data = _fold_data(store, itr, batch)              # idf from the inner training rows: one pass for all six m
        for m in PENALTY_GRID:
            model = fit_logistic_sparse(_batches(store, data, itr, batch, y32), store.dim, len(itr),
                                        l2=m / len(itr), max_iter=int(s["max_iter"]), backend=s.get("backend"),
                                        threads=s.get("max_threads"))
            got = score_sparse_batches(_batches(store, data, iev, batch)(), model, store.dim, logits=True)
            per_m[m].append(_auroc(np.asarray(got, dtype=np.float64), y[iev]))
    best_m, best_a = None, None
    for m in PENALTY_GRID:
        a = float(np.mean(per_m[m]))
        if best_a is None or a > best_a or (a == best_a and m > best_m):
            best_m, best_a = m, a
    return best_m, ""


def out_of_fold(store, labels, folds, settings, name="grouped", progress=None, contributions=None, stops=None,
                groups=None, ignore_groups=False, penalty=None):
    """Out-of-fold LOGITS (float64, row order): for each fold, idf and the logistic fitted on the other folds'
    rows only, and the held-out rows scored by their logit, not by a probability (equal rows then tie exactly;
    a sigmoid gives the same ranking otherwise). Raises FoldLabelError (a ValueError), before any fit, when a
    fold's training rows hold only one label: no model can be fitted there.

    The penalty: settings["l2"] when it is a number. When it is None, each fold's penalty is chosen on its own
    training rows (`choose_penalty`), on inner folds that keep `groups` whole, or, with `ignore_groups`, that
    treat every row as a group of its own (the permuted control's choice); one of the two must be given.
    `penalty` (a dict) receives, per fold in order, "l2", "m" (None at a fixed penalty) and "notes" (why a fold
    made no choice, or "").

    With `contributions` (a dict), it also sums every held-out row's term per column, weight times feature, into
    contributions["pos"] and contributions["neg"] by the row's label (what `--top-ngrams` reads); the scores do
    not change. With `stops` (a dict), stops["fits_at_limit"] counts the fold fits that used every iteration or
    every evaluation they were allowed, and so may not have converged (the inner fits of a penalty choice are not
    counted)."""
    s = settings
    y = np.asarray(labels, dtype=np.int64)
    chosen = s.get("l2") is None
    if chosen and groups is None and not ignore_groups:
        raise ValueError("out_of_fold: with no fixed l2 the penalty is chosen on inner folds, which need `groups` "
                         "(or ignore_groups=True, as the permuted control does)")
    scores = np.zeros(len(y), dtype=np.float64)
    batch = int(s["batch_rows"])
    splits = [(f, np.asarray(tr, dtype=np.int64), np.asarray(ev, dtype=np.int64)) for f, tr, ev in fold_splits(folds)]
    for f, tr, ev in splits:
        if len(tr) == 0 or y[tr].min() == y[tr].max():
            lacking = "positive" if len(tr) == 0 or y[tr].max() == 0 else "negative"
            raise FoldLabelError(
                f"{name} folds, fold {f}: its training rows hold no {lacking} row (the held-out fold has "
                f"{int(y[ev].sum())} of the {int(y.sum())} positives), so no model can be fitted for it. Use fewer "
                f"folds, or rows from more groups that hold this label.")
    for k, (f, tr, ev) in enumerate(splits, 1):
        m, note = None, ""
        if chosen:
            if progress:
                progress(f"{name} folds: fold {k} of {len(splits)}, choosing the penalty on {INNER_FOLDS} inner folds "
                         f"({len(tr)} training rows)")
            keys = [f"r{i}" for i in tr] if ignore_groups else [groups[i] for i in tr]
            m, note = choose_penalty(store, y, tr, keys, s)
            l2 = m / len(tr)
        else:
            l2 = float(s["l2"])
        if progress:
            progress(f"{name} folds: fitting fold {k} of {len(splits)} ({len(tr)} training rows)")
        data = _fold_data(store, tr, batch)
        used = {}
        model = fit_logistic_sparse(_batches(store, data, tr, batch, y.astype(np.float32)), store.dim, len(tr),
                                    l2=l2, max_iter=int(s["max_iter"]), backend=s.get("backend"),
                                    threads=s.get("max_threads"), info=used)
        if stops is not None and stopped_at_limit(used, int(s["max_iter"])):
            stops["fits_at_limit"] = stops.get("fits_at_limit", 0) + 1
        scores[ev] = score_sparse_batches(_batches(store, data, ev, batch)(), model, store.dim, logits=True)
        if contributions is not None:
            _add_contributions(contributions, store, data, ev, model, y, batch)
        if penalty is not None:
            penalty.setdefault("l2", []).append(float(l2))
            penalty.setdefault("m", []).append(m)
            penalty.setdefault("notes", []).append(note)
    return scores


def _auroc(scores, labels):
    y = np.asarray(labels)
    return auroc_rank(scores[y == 1], scores[y == 0])


def resolve_settings(settings=None):
    """DEFAULTS with `settings` laid over them, checked for type and range (a ValueError names the setting).
    With analyzer "word" and no ngram, the range is 1 to 2. "l2" is None (the penalty is chosen for each fold) or a
    number (fixed)."""
    settings = dict(settings or {})
    unknown = sorted(set(settings) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"unknown setting(s) {', '.join(unknown)}; known: {', '.join(DEFAULTS)}")
    s = dict(DEFAULTS, **settings)
    if s["analyzer"] not in ("char", "word"):
        raise ValueError(f"analyzer must be 'char' or 'word', got {s['analyzer']!r}")
    if s["analyzer"] == "word" and "ngram" not in settings:
        s["ngram"] = list(WORD_NGRAM)
    try:
        tfidf.analyze("", s["analyzer"], tuple(s["ngram"]))
    except (TypeError, ValueError):
        raise ValueError(f"ngram must be [low, high] with 1 <= low <= high, got {s['ngram']!r}") from None
    s["ngram"] = [int(v) for v in s["ngram"]]
    for key, low in INT_LOWER.items():
        v = s[key]
        what = "a whole number" + ("" if low is None else f" of at least {low}")
        if isinstance(v, bool) or not isinstance(v, numbers.Integral):
            raise ValueError(f"{key} must be {what}, got {v!r}")
        if low is not None and v < low:
            raise ValueError(f"{key} must be {what}, got {v}")
        s[key] = int(v)
    v = s["l2"]
    if v is not None:                            # None: chosen for each fold (choose_penalty)
        if isinstance(v, bool) or not isinstance(v, numbers.Real) or not (np.isfinite(v) and v >= 0):
            raise ValueError(f"l2 must be None (chosen for each fold) or a number of zero or more, got {v!r}")
        s["l2"] = float(v)
    if not isinstance(s["backend"], str) or s["backend"] not in BACKENDS:
        raise ValueError(f"backend must be 'numpy' or 'torch', got {s['backend']!r}")
    return s


def memory_error(e):
    """True when an exception reports that memory ran out: numpy's MemoryError, torch's allocator failure (a
    RuntimeError), or Windows' "paging file is too small" (an OSError, WinError 1455)."""
    if isinstance(e, MemoryError):
        return True
    text = str(e).lower()
    if isinstance(e, OSError):
        return getattr(e, "winerror", None) == 1455 or "paging file" in text
    return isinstance(e, RuntimeError) and any(k in text for k in (
        "not enough memory", "out of memory", "can't allocate", "cannot allocate", "defaultcpuallocator", "bad_alloc",
        "bad allocation"))                           # the last: how torch reports a failed C++ allocation on Windows


def _no_group(g) -> bool:
    """None, or a NaN: neither names a group."""
    return g is None or (isinstance(g, (float, np.floating)) and g != g)


def floor_folds(groups, settings=None):
    """The grouped folds `lexical_floor` uses for these groups: one fold id per row, every group's rows in one
    fold. They depend on the groups, their sizes, n_folds and fold_seed only, not on the texts or the labels, so
    they can be written out before any fit (score your own model out of fold on exactly these)."""
    s = resolve_settings(settings)
    groups = list(groups)
    bad = next((i for i, g in enumerate(groups) if _no_group(g)), None)
    if bad is not None:
        raise ValueError(f"every row needs a group; row {bad} has {groups[bad]!r}")
    n_groups = len(set(groups))
    if n_groups < s["n_folds"]:
        raise ValueError(f"{n_groups} groups cannot fill {s['n_folds']} folds: every fold needs at least one whole "
                         f"group; use fewer folds")
    return grouped_kfold(groups, s["n_folds"], s["fold_seed"])


def per_fold_aurocs(scores, labels, folds, n_folds):
    """The AUROC inside each of the folds 0 .. n_folds - 1; None for a fold that lacks a label."""
    scores, y, fa = np.asarray(scores), np.asarray(labels), np.asarray(folds)
    out = []
    for f in range(n_folds):
        m = fa == f
        out.append(_auroc(scores[m], y[m]) if (y[m] == 1).any() and (y[m] == 0).any() else None)
    return out


def fold_mean(per_fold):
    """The mean of the per-fold AUROCs over the folds that hold both labels; None when none does."""
    valid = [a for a in per_fold if a is not None]
    return float(np.mean(valid)) if valid else None


def fold_warnings(labels, folds, n_folds):
    """Warning lines for folds and labels too thin to read much from: the largest fold holding more than
    FOLD_SIZE_WARN times the rows of the smallest, a label with fewer than LABEL_MIN_ROWS rows in all, and folds
    holding fewer than FOLD_LABEL_MIN rows of a label."""
    y, fa = np.asarray(labels), np.asarray(folds)
    sizes = [int((fa == f).sum()) for f in range(n_folds)]
    lines = []
    if min(sizes) and max(sizes) > FOLD_SIZE_WARN * min(sizes):
        lines.append(f"warning: the folds are unequal, {min(sizes)} to {max(sizes)} rows (a group is kept whole, and "
                     f"one is large): the fold mean weighs a small fold as much as a large one.")
    for label, name in ((1, "positive"), (0, "negative")):
        total = int((y == label).sum())
        if total < LABEL_MIN_ROWS:
            lines.append(f"warning: only {total} {name} rows in all: every number here rests on them, and the "
                         f"interval is not to be trusted with so few.")
        thin = [f for f in range(n_folds) if int(((fa == f) & (y == label)).sum()) < FOLD_LABEL_MIN]
        if thin:
            lines.append(f"warning: fold{'s' if len(thin) > 1 else ''} {', '.join(map(str, thin))} "
                         f"hold{'' if len(thin) > 1 else 's'} fewer than {FOLD_LABEL_MIN} {name} rows: "
                         f"{'their' if len(thin) > 1 else 'its'} AUROC is n/a or rests on one row.")
    return lines


def _release_frames(error):
    """Empty the frames an error passed through on its way out of the fits, its causes' frames too. Those frames
    can hold the memory-mapped files of the hashed counts, and the error keeps them alive: on Windows a mapped
    file cannot be removed, so the temporary folder stayed behind with the files in it. Emptying a frame does not
    reach what its function closes over, so `lexical_floor` also takes the mapped arrays off the store itself.
    (A debugger opened on such an error afterwards finds no local variables in those frames.)"""
    seen, todo = set(), [error]
    while todo:
        e = todo.pop()
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        if e.__traceback__ is not None:
            traceback.clear_frames(e.__traceback__)
        todo += [e.__cause__, e.__context__]


def lexical_floor(texts, labels, groups, settings=None, progress=None, control=True, top_ngrams=0):
    """The floor as a dict.

    The headline is `fold_mean_auroc`: the mean of the AUROCs inside each grouped fold (`per_fold`, None for a
    fold that lacks a label), with `fold_mean_interval_95`, a t interval over the folds widened for the training
    rows the fits share (`metrics.corrected_t`; None when fewer than two folds hold both labels, and when the
    folds that do all read the same value, which leaves no spread to make an interval from). `penalty` says
    how each fold was penalized: `rule` ("chosen" or "fixed"), per fold `l2`, `m` and `notes` (why a fold made no
    choice), and the same per shuffle under `control`. The permuted control is `permuted_control_auroc`, the mean
    of `permuted_control_values` (the fold mean under each shuffle of the group ids), or None with
    `permuted_control_reason` when its folds cannot be fitted or `control=False` skipped it; `control_gap` is the
    control minus the headline. `record_metric` is None unless the penalty is the research record's (l2 = 1e-4):
    then it holds `pooled_auroc` (all folds ranked together), its `interval_95` from redraws of whole groups (None
    when bootstrap_B is under 100, and when every redraw read the same value, which is read as a standard
    deviation of the redraws of no more than `metrics.FLAT_SPREAD`) and `pooled_control_auroc` (the
    first shuffle). The pooled value is given at no
    other penalty because it reads low when folds differ in their score level.

    Also: `warnings` (lines the report prints), `scores` (every out-of-fold LOGIT in row order, the values all
    the AUROCs are ranked on; apply a sigmoid for probabilities), `folds` (the grouped fold of every row, the
    folds a fair comparison must score its own model on, out of fold), `control_folds` (one list per shuffle),
    `rows_without_features`, `fits_stopped_at_max_iter` (per kind of fold, see `stopped_at_limit`), and
    `labels_sha256` / `groups_sha256`, by which `compare` knows the lists it is given are these.

    Texts must be strings; labels 0 or 1 (bools too); a group may be any hashable value but None and NaN. A
    ValueError is raised when some fold has no training row with a feature. `settings` overrides any of DEFAULTS:
    "l2" None (the default) chooses each fold's penalty on inner folds of its training rows (`choose_penalty`),
    a number fixes it; "control_shuffles" is the number of shuffles (3). `progress`, when given, is called with a
    short message before each slow step. `control=False` skips the control's fits, most of the run's time.
    `top_ngrams=K` adds `top_ngrams`: the K n-grams that move held-out scores most, see `lexical_floor.ngrams`
    (its "control only" mark is made only at a fixed "l2"); the scores do not change. The setting "backend" picks the fit: "numpy" (the default) or "torch" (needs torch;
    a BackendError, an ImportError, says how to install it); `result["settings"]["backend"]` names the one used."""
    s = resolve_settings(settings)
    texts, labels, groups = list(texts), list(labels), list(groups)
    if isinstance(top_ngrams, bool) or not isinstance(top_ngrams, numbers.Integral) or top_ngrams < 0:
        raise ValueError(f"top_ngrams must be a whole number of zero or more, got {top_ngrams!r}")
    if not len(texts) == len(labels) == len(groups):
        raise ValueError(f"texts, labels and groups differ in length ({len(texts)}, {len(labels)}, {len(groups)})")
    bad = next((i for i, t in enumerate(texts) if not isinstance(t, str)), None)
    if bad is not None:
        raise TypeError(f"every text must be a str; row {bad} is {type(texts[bad]).__name__} {texts[bad]!r:.60}")
    bad = next((i for i, y in enumerate(labels)
                if y is None or isinstance(y, (str, bytes)) or np.ndim(y) != 0 or y not in (0, 1)), None)
    if bad is not None:
        raise ValueError(f"every label must be 0 or 1, found {labels[bad]!r} at row {bad}")
    labels = [int(y) for y in labels]
    n_pos = sum(labels)
    if not 0 < n_pos < len(labels):
        raise ValueError(f"the rows need both labels ({n_pos} positives of {len(labels)} rows)")
    bad = next((i for i, g in enumerate(groups) if _no_group(g)), None)
    if bad is not None:                          # NaN is unequal to itself: every such row would be a group of its own
        raise ValueError(f"every row needs a group; row {bad} has {groups[bad]!r}")
    n_groups = len(set(groups))
    if n_groups < s["n_folds"]:
        raise ValueError(f"{n_groups} groups cannot fill {s['n_folds']} folds: every fold needs at least one whole "
                         f"group; use fewer folds")
    if s["backend"] == "torch":
        require_torch()                          # before any work: a BackendError that says how to install it
    t0 = time.time()

    def say(msg):
        if progress:
            progress(f"[{time.time() - t0:5.0f}s] {msg}")

    chosen = s["l2"] is None
    grouped = grouped_kfold(groups, s["n_folds"], s["fold_seed"])
    shuffles = ([permuted_grouping(groups, s["n_folds"], s["perm_seed"] + j) for j in range(s["control_shuffles"])]
                if control else [])
    acc = {"grouped": {}, "control": [{} for _ in shuffles]} if top_ngrams else None
    top = None
    threads = limit_threads(s["max_threads"]) if s["backend"] == "torch" else contextlib.nullcontext()
    with threads, tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        store = None
        try:
            say(f"hashing {len(texts)} texts")
            store = build_store(texts, tmp, s)
            has = np.diff(np.asarray(store.indptr, dtype=np.int64)) > 0     # the rows that hold at least one n-gram
            n_bare = int(len(texts) - has.sum())
            folds_arr = np.asarray(grouped)
            for f in range(s["n_folds"]):
                if not has[folds_arr != f].any():    # nothing to fit on: the scores would be one level per fold
                    low = s["ngram"][0]
                    why = (f"a text shorter than {low} characters, or empty" if s["analyzer"] == "char"
                           else "a text that holds no word" if low == 1 else f"a text of fewer than {low} words")
                    raise ValueError(f"no training row of fold {f} has a feature: {n_bare} of the {len(texts)} rows give "
                                     f"no n-gram ({why}). Check the text field and the cut (--text, --cap-bytes).")
            stops = {"grouped": {}, "permuted control": {}}
            pen_g, pen_c = {}, [{} for _ in shuffles]
            g_scores = out_of_fold(store, labels, grouped, s, "grouped", say, acc and acc["grouped"], stops["grouped"],
                                   groups=groups, penalty=pen_g)
            c_scores, control_reason = [], None
            if not control:
                control_reason = "skipped on request (--no-control, or control=False in a call)"
            else:
                try:
                    for j, pf in enumerate(shuffles):
                        name = "permuted control" if len(shuffles) == 1 else f"permuted control {j + 1} of {len(shuffles)}"
                        c_scores.append(out_of_fold(store, labels, pf, s, name, say, acc and acc["control"][j],
                                                    stops["permuted control"], ignore_groups=True, penalty=pen_c[j]))
                except FoldLabelError as e:              # the control only: the grouped result stands without it
                    control_reason = str(e)
                except (MemoryError, RuntimeError, OSError) as e:
                    if not memory_error(e):
                        raise
                    control_reason = (f"memory ran out during its fits ({type(e).__name__}: {str(e)[:120]}); the grouped "
                                      f"results above are complete. Close other programs and run again for the control")
                if control_reason:
                    c_scores = []
                    say(f"permuted control not computed: {control_reason}")
            if top_ngrams:
                from lexical_floor import ngrams
                say(f"finding the n-grams of the top {top_ngrams} columns")
                effects = {"grouped": ngrams.column_effects(acc["grouped"], labels)}
                if c_scores:                             # the control's effects: the mean over its shuffles
                    each = [ngrams.column_effects(a, labels) for a in acc["control"]]
                    effects["control"] = (np.mean([e for e, _ in each], axis=0), np.mean([q for _, q in each], axis=0))
                top = ngrams.top_ngrams(effects, top_ngrams, texts, s, store=store, mark=not chosen)
        except BaseException as error:       # a refusal, an error in a fit, an interrupt (see _release_frames)
            _release_frames(error)
            raise
        finally:
            if store is not None:            # a fit's batches come from a function that closes over the store, and
                store.indptr = store.indices = store.data = None    # a frame keeps its function after it is emptied
            store = None
    per_fold = per_fold_aurocs(g_scores, labels, grouped, s["n_folds"])
    headline = fold_mean(per_fold)
    t = corrected_t(per_fold)
    control_values = [fold_mean(per_fold_aurocs(c, labels, pf, s["n_folds"])) for c, pf in zip(c_scores, shuffles)]
    usable = [v for v in control_values if v is not None]
    control_auroc = float(np.mean(usable)) if usable else None
    if c_scores and control_auroc is None:
        control_reason = "no fold of any shuffle holds both labels"
    record = None
    if s["l2"] == RECORD_L2:                     # the research record's setting: its pooled metric is given too
        interval = None
        if s["bootstrap_B"] >= INTERVAL_MIN_DRAWS:
            say(f"the pooled value's interval from {s['bootstrap_B']} redraws of whole groups")
            ci = cluster_bootstrap_auroc_ci(g_scores, labels, groups, B=int(s["bootstrap_B"]),
                                            seed=int(s["bootstrap_seed"]))
            if ci["boot_sd"] > FLAT_SPREAD:      # redraws that all read one value show no spread: no interval.
                interval = [ci["lo"], ci["hi"]]  # (The spread of equal values can compute as about 1e-16, not 0.)
        record = {"pooled_auroc": _auroc(g_scores, labels), "interval_95": interval,
                  "pooled_control_auroc": _auroc(c_scores[0], labels) if c_scores else None}
    warn_lines = fold_warnings(labels, grouped, s["n_folds"])
    limit_stops = {name: info.get("fits_at_limit", 0) for name, info in stops.items()}
    for name, count in limit_stops.items():
        if count:
            total = s["n_folds"] * (1 if name == "grouped" else max(1, len(shuffles)))
            warn_lines.append(f"warning: {count} of the {total} {name} fits used every iteration or "
                              f"evaluation allowed (max_iter {s['max_iter']}) and may not have converged; a higher "
                              f"max_iter (--max-iter) lets them finish.")
    unchosen = [(f, note) for f, note in enumerate(pen_g.get("notes", [])) if note]
    if unchosen:
        warn_lines.append("note: no penalty could be chosen for fold" + ("s " if len(unchosen) > 1 else " ")
                          + ", ".join(f"{f} ({note})" for f, note in unchosen)
                          + ": m = 1 was used there (l2 = 1 / training rows).")
    c_unchosen = sum(1 for pen in pen_c for note in pen.get("notes", []) if note) if c_scores else 0
    if c_unchosen:
        warn_lines.append(f"note: {c_unchosen} of the control's {s['n_folds'] * len(shuffles)} folds had an inner "
                          f"fold that lacks a label and used m = 1.")
    if n_bare:
        warn_lines.append(f"note: {n_bare} of the {len(labels)} rows have no feature (a text too short for an "
                          f"n-gram, or empty): each scores its fold's level alone.")
    result = {"n_rows": len(labels), "n_pos": int(n_pos), "n_groups": n_groups,
              "fold_mean_auroc": headline,
              "fold_mean_interval_95": None if t is None or t["flat"] else list(t["interval"]),
              "per_fold": per_fold,
              "penalty": {"rule": "chosen" if chosen else "fixed", "grid": list(PENALTY_GRID) if chosen else None,
                          "inner_folds": INNER_FOLDS if chosen else None, "l2": pen_g["l2"], "m": pen_g["m"],
                          "notes": pen_g["notes"], "control": [dict(pen) for pen in pen_c] if c_scores else None},
              "record_metric": record,
              "rows_without_features": n_bare, "fits_stopped_at_max_iter": dict(limit_stops),
              "labels_sha256": labels_digest(labels), "groups_sha256": partition_digest(groups),
              "permuted_control_auroc": control_auroc,
              "permuted_control_values": control_values if c_scores else None,
              "permuted_control_reason": control_reason, "permuted_control_skipped": not control,
              "control_gap": None if control_auroc is None or headline is None else control_auroc - headline,
              "groups_split_by_control": [straddling_groups(groups, pf) for pf in shuffles] if c_scores else None,
              "warnings": warn_lines, "settings": s, "scores": g_scores.tolist(), "folds": list(grouped),
              "control_folds": [list(pf) for pf in shuffles] if c_scores else None}
    if top is not None:
        result["top_ngrams"] = top
    return result


PER_ROW = ("scores", "folds", "control_folds")        # the per-row lists --json leaves out and --json-out keeps


def gap_line(r):
    """The plain-words line under the control: what a split that ignores groups would add to the grouped fold
    mean, to three decimals. None when there is no control or no fold mean."""
    gap = r["control_gap"]
    if gap is None:
        return None
    how = ("a split that ignores groups would report the same, to three decimals" if round(gap, 3) == 0 else
           f"a split that ignores groups would report {abs(gap):.3f} {'higher' if gap > 0 else 'lower'}")
    return f"gap                         {gap:+.3f}   {how}"


def penalty_line(r):
    """The report's line on the penalty: the fixed l2, or the multiplier each fold chose."""
    pen, s = r["penalty"], r["settings"]
    if pen["rule"] == "fixed":
        return (f"penalty                     fixed, l2 = {s['l2']:g}"
                + (" (the research record's setting)" if r["record_metric"] is not None else ""))
    ms = ", ".join(f"{m:g}" for m in pen["m"])
    unchosen = sum(1 for note in pen["notes"] if note)
    return (f"penalty                     chosen for each fold on {pen['inner_folds']} inner folds: m = {ms} "
            f"(l2 = m / training rows" + (f"; no choice in {unchosen} of them, see the note below)" if unchosen
                                          else ")"))


def report_lines(r):
    """The printed report of a `lexical_floor` result, as a list of lines."""
    s = r["settings"]
    iv = r["fold_mean_interval_95"]
    interval = ("95% interval {:.3f} to {:.3f} (t over the folds, widened for shared training rows)".format(
        max(0.0, iv[0]), min(1.0, iv[1])) if iv else
        "no interval (fewer than two folds hold both labels)" if sum(a is not None for a in r["per_fold"]) < 2
        else "no interval (the folds that hold both labels all read the same value, so they show no spread to make "
             "one from)")
    folds = ", ".join("n/a" if a is None else f"{a:.3f}" for a in r["per_fold"])
    mean = r["fold_mean_auroc"]
    mean = "n/a (no fold holds both labels)" if mean is None else f"{mean:.4f}   {interval}"
    control = r["permuted_control_auroc"]
    if control is None:
        control = f"not computed: {r['permuted_control_reason']}"
    else:
        vals = [v for v in r["permuted_control_values"] if v is not None]
        spread = ("one shuffle" if len(vals) == 1 else
                  f"lowest {min(vals):.3f}, highest {max(vals):.3f} of {len(vals)} shuffles")
        control = (f"{control:.3f}   {spread} (the same fit on folds with the group ids shuffled across rows, so a "
                   f"group's rows sit on both sides of a split)")
    gap = gap_line(r)
    lines = [f"rows {r['n_rows']}, positives {r['n_pos']}, groups {r['n_groups']}",
             f"{s['analyzer']} {s['ngram'][0]}-{s['ngram'][1]} grams of the first {s['cap_bytes']} bytes, "
             f"{s['n_folds']} folds with every group whole",
             penalty_line(r),
             f"grouped AUROC (fold mean)   {mean}",
             f"per fold                    {folds}",
             f"permuted control AUROC      {control}",
             *([gap] if gap else [])]
    rec = r["record_metric"]
    if rec is not None:
        rec_iv = ("95% interval {:.3f} to {:.3f} (whole groups redrawn)".format(*rec["interval_95"])
                  if rec["interval_95"] else
                  f"no interval (bootstrap_B is {s['bootstrap_B']}; one needs {INTERVAL_MIN_DRAWS} redraws of "
                  f"whole groups)" if s["bootstrap_B"] < INTERVAL_MIN_DRAWS else
                  "no interval (every redraw of whole groups read the same value, so the redraws show no spread "
                  "to make one from)")
        ctl = rec["pooled_control_auroc"]
        lines.append(f"pooled AUROC                {rec['pooled_auroc']:.4f}   {rec_iv}; the research record's "
                     f"metric, all folds ranked together" + ("" if ctl is None else
                                                             f" (its control, the first shuffle: {ctl:.4f})"))
    lines += r["warnings"]
    if gap:
        lines.append("A control far above the grouped score shows higher scores when rows from the same groups can enter "
                     "both training and evaluation. The gap alone does not establish memorisation. "
                     "The grouped score is the floor.")
    else:
        lines.append("The grouped score is the floor.")
    return lines


def _ngram(value):
    """'3,4' -> [3, 4]; '3' -> [3, 3]."""
    parts = value.replace(" ", "").split(",")
    try:
        lo, hi = (int(parts[0]), int(parts[-1])) if 1 <= len(parts) <= 2 else (0, 0)
    except ValueError:
        lo = hi = 0
    if not 1 <= lo <= hi:
        raise argparse.ArgumentTypeError(f"{value!r}: give LOW,HIGH with 1 <= LOW <= HIGH, for example 3,4 (or one "
                                         f"number such as 3)")
    return [lo, hi]


def _at_least(low):
    def parse(value):
        try:
            v = int(value)
        except ValueError:
            v = low - 1
        if v < low:
            raise argparse.ArgumentTypeError(f"{value!r}: give a whole number of at least {low}")
        return v
    return parse


def _positive_float(value):
    try:
        v = float(value)
    except ValueError:
        v = -1.0
    if not (v >= 0 and np.isfinite(v)):
        raise argparse.ArgumentTypeError(f"{value!r}: give a number of zero or more, for example 1e-4 (the "
                                         f"research record's setting)")
    return v


PROG = "lexical-floor"
# What -h prints above the flags: the input, the output and the method. The module's docstring has the rest.
HELP = """\
The lexical floor: how well a bag of character n-grams of each row's own text, with a logistic on top, predicts
a 0/1 label, out of fold, with every group held out whole. Measure it before training a model on the same
label. A model that does not beat it has not shown that it reads anything the text does not already say; one
that does has beaten this bag of n-grams on these rows, and no more.

Input: a JSON-lines file, one object per line, for example
  {"text": "cat src/missing.py", "label": 1, "group": "session-17"}
  text   the row's text (a string; any other JSON value is written out as JSON; null is refused)
  label  0 or 1 (true and false are accepted)
  group  whatever must not be split between training and test: a session, a task, a user (null is refused)
Other fields are ignored; --text, --label and --group name different fields.

Output: the rows, positives and groups; the penalty of each fold; the grouped AUROC, which is the mean of the
AUROCs inside each fold, with a 95% interval (a t interval over the folds, widened for the training rows the
fits share); the AUROC of each fold; a permuted control, the same fit with the group ids shuffled across rows,
which is what a split that ignores groups would report (the mean of three shuffles); and the gap between the
two. A control far above the grouped score is a higher score when rows from the same groups can enter training
and evaluation. The gap alone does not establish memorisation; report the grouped score. With
--compare FIELD your own model's held-out scores are set beside the floor on the same rows and folds: the
difference of the fold means, its interval, and a verdict by a t test on the per-fold differences (p < 0.05).

Method: character 3 and 4 grams of each text's first 512 UTF-8 bytes, lowercased, hashed into 2**18 columns;
sublinear tf, idf fitted on each fold's training rows, rows scaled to unit length; an L2 logistic fitted by
L-BFGS; 5 folds that keep every group whole. The penalty of each fold is chosen on that fold's training rows:
l2 = m / training rows, m from 0.1, 0.3, 1, 3, 10, 30 by the mean AUROC over three inner folds. --l2 VALUE
fixes it; --l2 1e-4 is the research record's setting, which is much faster and adds the record's pooled AUROC
to the report. CPU only; needs numpy only.

How often the interval, the verdict and its note err was measured on made-up sets with known answers:
--self-check prints those counts and makes a small part of them again on this machine. NOTES.md, in the folder
the tool came in, has every warning, the limits and the measurements.
"""


def _print(line, stream=None):
    """Print one line; a character the stream cannot encode (an n-gram from your texts) is escaped, not fatal."""
    stream = stream or sys.stdout
    try:
        print(line, file=stream)
    except UnicodeEncodeError:
        enc = getattr(stream, "encoding", None) or "ascii"
        print(line.encode(enc, "backslashreplace").decode(enc), file=stream)


def _check_out(path, flag, example):
    """Refuse, before the fit, an output path that is a folder or whose folder does not exist."""
    out = Path(path)
    if out.is_dir():
        raise ValueError(f"{flag} {path} is a folder; give a file name, such as {out / example}")
    if not out.parent.is_dir():
        raise ValueError(f"{flag} {path}: the folder {out.parent} does not exist; create it first")


def _same_file(a, b):
    """Whether two paths name one file: the same file on disk when both exist (another spelling, a link), the
    same absolute path when one of them does not exist yet."""
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _check_outputs_apart(rows, json_out, folds_out):
    """Refuse, before anything is read or written, an output file that is the rows file and one file named for
    both outputs, as far as `_same_file` can tell that two paths are one. A run that wrote there would write over
    the rows, or the result over the folds."""
    for flag, out in (("--json-out", json_out), ("--folds-out", folds_out)):
        if out and _same_file(out, rows):
            raise ValueError(f"{flag} {out} is the rows file. Give another file name")
    if json_out and folds_out and _same_file(json_out, folds_out):
        raise ValueError(f"--json-out and --folds-out both name {json_out}. Give two file names")


def write_folds(path, groups, folds):
    """One JSON object per line, {"row": i, "group": g, "fold": f}, UTF-8 with LF line endings. `row` counts the
    rows from 0 in file order, blank lines not counted, as `read_rows` reads them."""
    Path(path).write_bytes("".join(json.dumps({"row": i, "group": g, "fold": int(f)}, ensure_ascii=False) + "\n"
                                   for i, (g, f) in enumerate(zip(groups, folds))).encode("utf-8"))


def main(argv=None):
    try:
        faulthandler.enable()                    # a crash inside numpy or torch then prints where it happened
    except (AttributeError, OSError, RuntimeError, ValueError):     # no usable stderr (pythonw, a captured stream)
        pass
    ap = argparse.ArgumentParser(
        prog=PROG, formatter_class=argparse.RawDescriptionHelpFormatter, description=HELP,
        epilog="examples:\n  lexical-floor rows.jsonl              (or: python -m lexical_floor rows.jsonl)\n"
               "  lexical-floor calls.jsonl --text command --label failed --group session --json-out floor.json\n"
               "  lexical-floor rows.jsonl --folds-out folds.jsonl --folds-only    (the folds, no fit)\n"
               "  lexical-floor scored.jsonl --compare my_score --top-ngrams 10\n"
               "  lexical-floor rows.jsonl --l2 1e-4    (the research record's fixed penalty and pooled metric)\n"
               "  lexical-floor --self-check            (no rows needed; 3 to 20 minutes)\n\n"
               "exit status: 0 done, 2 the input or a flag was refused, 1 memory ran out before the grouped results\n"
               "were complete (in the control's fits it is reported, not fatal). --self-check: 0 when every set\n"
               "reads as on the measured build, else 1.")
    ap.add_argument("rows", metavar="ROWS.jsonl", nargs="?", default=None,
                    help="the JSON-lines file of rows (see Input above); needed by everything but --self-check")
    ap.add_argument("--text", default="text", metavar="FIELD", help="the text field (default: text)")
    ap.add_argument("--label", default="label", metavar="FIELD", help="the 0/1 label field (default: label)")
    ap.add_argument("--group", default="group", metavar="FIELD",
                    help="the field whose rows must stay together in one fold (default: group)")
    ap.add_argument("--analyzer", choices=("char", "word"), default=DEFAULTS["analyzer"],
                    help="n-grams of characters or of words (default: char)")
    ap.add_argument("--ngram", type=_ngram, default=None, metavar="LOW,HIGH",
                    help="n-gram lengths (default: 3,4 for char, 1,2 for word)")
    ap.add_argument("--cap-bytes", type=_at_least(1), default=DEFAULTS["cap_bytes"], metavar="N",
                    help="read only each text's first N UTF-8 bytes (default: 512)")
    ap.add_argument("--folds", type=_at_least(2), default=DEFAULTS["n_folds"], metavar="K",
                    help="number of folds; needs at least K groups (default: 5)")
    ap.add_argument("--fold-seed", type=int, default=DEFAULTS["fold_seed"], metavar="S",
                    help="seed that orders groups of equal size before the folds are filled, largest group first. "
                         "It does nothing else: where no two groups are of one size, every seed gives the same "
                         "folds (default: 0)")
    ap.add_argument("--l2", type=_positive_float, default=DEFAULTS["l2"], metavar="VALUE",
                    help="fix the L2 penalty of the logistic for every fold. Without it the penalty of each fold is "
                         "chosen on inner folds of its training rows (see Method above). 1e-4 is the research "
                         "record's setting, and adds the record's pooled AUROC to the report")
    ap.add_argument("--control-shuffles", type=_at_least(1), default=DEFAULTS["control_shuffles"], metavar="N",
                    help="shuffles of the group ids the permuted control is the mean of (default: 3)")
    ap.add_argument("--max-iter", type=_at_least(1), default=DEFAULTS["max_iter"], metavar="N",
                    help="iterations each fit may take (default: 100). A warning counts the folds' fits that used "
                         "them all, or every evaluation allowed (the inner fits that choose a penalty are not "
                         "counted); the rules' error rates were measured at the default")
    ap.add_argument("--bootstrap-draws", type=_at_least(1), default=DEFAULTS["bootstrap_B"], metavar="B",
                    help="redraws of whole groups for the interval of the record's pooled AUROC, which is printed "
                         "only with --l2 1e-4 (default: 1000; with fewer than 100 it gets no interval)")
    ap.add_argument("--compare", default=None, metavar="FIELD",
                    help="a numeric field of ROWS.jsonl holding your own model's score for every row (higher means "
                         "label 1): adds a block that sets it beside the floor on the same rows and folds, with "
                         "the difference of the fold means, its interval and a verdict from a t test over the "
                         "folds. Fair only if every score is a held-out prediction from a model trained without "
                         "that row's fold, on the folds --folds-out writes")
    ap.add_argument("--folds-out", default=None, metavar="FILE",
                    help="also write the grouped fold of every row to FILE, one JSON object per line: "
                         '{"row": 0-based row number, "group": ..., "fold": ...}; score your own model out of fold '
                         "on these folds for a fair comparison, and run --compare on the same rows with the same "
                         "--folds and --fold-seed. Its folder must exist")
    ap.add_argument("--folds-only", action="store_true",
                    help="write --folds-out and stop, without any fit (the folds depend only on the groups, --folds "
                         "and --fold-seed)")
    ap.add_argument("--top-ngrams", type=_at_least(1), default=0, metavar="K",
                    help="also list the K n-grams that move held-out scores most, toward each label, under the "
                         "grouped folds and under the control. With --l2, which gives both one penalty, those "
                         "that move them under the control and less than half as much under the grouped folds "
                         "are marked; without it each chooses its own penalty and no mark is made")
    ap.add_argument("--no-control", action="store_true",
                    help="skip the permuted control, which is most of the run's time (three shuffles, each fitted "
                         "like the grouped folds); the report then says it was skipped")
    ap.add_argument("--json", action="store_true",
                    help="print the result as JSON instead of the report (without the per-row scores and folds)")
    ap.add_argument("--json-out", default=None, metavar="FILE",
                    help="also write the result, with every out-of-fold score (a logit), the grouped fold and the "
                         "control's fold of every row in row order, to FILE; its folder must exist")
    ap.add_argument("--backend", choices=BACKENDS, default=DEFAULTS["backend"],
                    help="how the logistic is fitted: numpy (the default; needs numpy only) or torch (torch's own "
                         "L-BFGS, which the numpy fit is ported from; needs torch)")
    ap.add_argument("--quiet", action="store_true", help="no progress messages (they go to stderr)")
    ap.add_argument("--self-check", action="store_true",
                    help="take no rows: make 60 made-up sets again, a small part of those the rules were measured "
                         "on, read them with this install and print each count beside the measured build's. Where "
                         "it was timed, on one machine that other work was using, it took about 3 minutes on Linux "
                         "and up to 19 on Windows. When every set reads the same, that shows that this install "
                         "computes on those sets what the measured build did; it does not measure the error rates "
                         "again")
    a = ap.parse_args(argv)
    if a.self_check:
        if a.rows is not None:
            ap.error("--self-check makes its own rows: give it no ROWS.jsonl")
        from lexical_floor import selfcheck
        return selfcheck.main(quiet=a.quiet)
    if a.rows is None:
        ap.error("the following arguments are required: ROWS.jsonl")
    settings = {"analyzer": a.analyzer, "cap_bytes": a.cap_bytes, "n_folds": a.folds, "fold_seed": a.fold_seed,
                "l2": a.l2, "control_shuffles": a.control_shuffles, "max_iter": a.max_iter,
                "bootstrap_B": a.bootstrap_draws, "backend": a.backend}
    if a.ngram is not None:
        settings["ngram"] = a.ngram
    progress = None if a.quiet else (lambda msg: print(msg, file=sys.stderr, flush=True))
    try:
        if a.folds_only and not a.folds_out:
            raise ValueError("--folds-only writes the folds to the file --folds-out names; give --folds-out FILE")
        if a.json_out:                               # checked before the fit, which can take minutes
            _check_out(a.json_out, "--json-out", "floor.json")
        if a.folds_out:
            _check_out(a.folds_out, "--folds-out", "folds.jsonl")
        _check_outputs_apart(a.rows, a.json_out, a.folds_out)
        if Path(a.rows).is_dir():
            raise ValueError(f"{a.rows} is a folder; give the JSON-lines file of rows inside it")
        texts, labels, groups = read_rows(a.rows, a.text, a.label, a.group)
        if not texts:
            raise ValueError(f"{a.rows}: no rows")
        model_scores = read_scores(a.rows, a.compare) if a.compare else None
        if a.folds_out:
            write_folds(a.folds_out, groups, floor_folds(groups, settings))
            if a.folds_only:
                _print(f"wrote the {settings['n_folds']} grouped folds of {len(groups)} rows to {a.folds_out}")
                return 0
        r = lexical_floor(texts, labels, groups, settings, progress, control=not a.no_control,
                          top_ngrams=a.top_ngrams)
        if model_scores is not None:
            from lexical_floor.comparison import compare
            from lexical_floor.comparison import who
            if progress:
                progress(f"comparing {who(a.compare)} with the floor")
            r["compare"] = compare(model_scores, labels, groups, r, name=a.compare)
    except (ValueError, OSError, MemoryError, RuntimeError, BackendError) as e:
        if memory_error(e):
            print(f"{PROG}: error: memory ran out before the grouped results were complete ({type(e).__name__}: "
                  f"{str(e)[:200]}). Close other programs and run again; --no-control does not help here, the "
                  f"grouped fits come first (memory running out in the control's fits is reported, not fatal)",
                  file=sys.stderr)
            return 1
        if isinstance(e, (ValueError, OSError, BackendError)):
            print(f"{PROG}: error: {e}", file=sys.stderr)
            return 2
        raise
    if a.json:
        print(json.dumps({k: v for k, v in r.items() if k not in PER_ROW}, indent=1))
    else:
        lines = report_lines(r)
        if "compare" in r:
            from lexical_floor.comparison import compare_lines
            lines += [""] + compare_lines(r["compare"])
        if "top_ngrams" in r:
            from lexical_floor.ngrams import top_ngram_lines
            lines += [""] + top_ngram_lines(r["top_ngrams"])
        for line in lines:
            _print(line)
    if a.json_out:
        try:
            Path(a.json_out).write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8")
        except OSError as e:
            print(f"{PROG}: error: could not write {a.json_out}: {e}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
