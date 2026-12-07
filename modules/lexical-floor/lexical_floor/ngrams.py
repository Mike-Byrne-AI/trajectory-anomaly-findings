"""Which n-grams carry the floor's score, and which move scores only when groups are split.

The number shown for an n-gram is how far it moves held-out scores apart: over all rows, each scored by the
fold fit that did not train on it, the mean of the n-gram's term (its weight in that fit times its TF-IDF value
in the row) on the positives minus the mean on the negatives, in logit units. Added over all columns (and the
fits' intercepts), these terms make up the gap between the mean held-out score of the positives and of the
negatives. It is read twice: once for the grouped folds and once for the permuted control (the mean over the
control's shuffles).

Why not plain weights. Each fold fit trains on four fifths of the rows under both splits, so at one penalty the
weights the two splits learn are much alike, and one fit on all rows is the same fit for both. What differs is
whether a weight reaches the rows it is tested on: an n-gram that occurs in one group only has weight zero in
the fit that held that group out, so under the grouped folds it moves no held-out score, while under the control
(which held out rows of groups it trained on) it moves them. An n-gram that moves held-out scores under the
control, but less than half as much under the grouped folds, is marked "control only". Its direction (toward
label 1 or 0) is the sign of its mean held-out term.

The mark is made only when both splits were fitted at one fixed penalty (the setting "l2", --l2 on the command
line). When each fold chooses its own penalty, which is the default, the grouped folds and the control can choose
differently, and a weaker penalty gives larger weights overall and so larger effects: the two columns are then
not on one scale, and an effect under one split that is half of its effect under the other may show the two
penalties and not the two splits. So at a chosen penalty the lists and both columns are given, no entry is
marked, and a line says why.

The mark is not a finding of group memory. Version 0.3.1 called these entries "group memory"; the tool's checks
on made-up sets did not bear the name out: on text with nothing to learn the list still held entries in most
sets, and with a group effect planted it often missed the n-grams that only an affected group's rows hold
(NOTES.md has the counts; they were read with a penalty chosen for each split). Read the list as where the two
splits differ most, and judge group memory by the gap line.

Up to three lists per direction: the top of the grouped folds (what carries the floor), the top of the control
when one ran (with the marks, when they are made), and, when the marks are made, the marked n-grams alone, largest
gain of the control first (its effect under the control less any positive effect under the grouped folds; a harm
under the grouped folds does not count as gain).

The features are hashed, so a column can hold several n-grams. For the listed columns only, the texts are read
again to find the n-grams that hash there and in how many rows each occurs; neither the features nor the scores
change. N-grams that always occur together (a word and its pieces) get the same weight and the same effect;
columns whose effects are exactly equal under both splits are shown as one entry, its most frequent n-gram
first. Whitespace is shown visibly: a space as a middle dot, tab, newline and return as \\t, \\n, \\r.
"""
import collections

import numpy as np

from lexical_floor import tfidf

MEMORY_RATIO = 0.5       # grouped below this share of the control's effect: marked "control only"


def show_ngram(s):
    """An n-gram in quotes with its whitespace visible: space as a middle dot, \\t \\n \\r, other control
    characters as \\xNN, a backslash doubled and a double quote escaped."""
    out = []
    for ch in s:
        if ch == " ":
            out.append("·")
        elif ch in "\\\"":
            out.append("\\" + ch)
        elif ch in "\t\n\r":
            out.append({"\t": "\\t", "\n": "\\n", "\r": "\\r"}[ch])
        elif ord(ch) < 32 or ord(ch) == 127:
            out.append(f"\\x{ord(ch):02x}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def column_effects(acc, labels):
    """(effect, push) per column from summed held-out terms: effect = mean term on positives minus mean term on
    negatives; push = mean term over all rows (its sign is the n-gram's direction)."""
    y = np.asarray(labels)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    return acc["pos"] / n_pos - acc["neg"] / n_neg, (acc["pos"] + acc["neg"]) / (n_pos + n_neg)


def _top(effect, push, k, sign):
    cand = np.flatnonzero((np.sign(push) == sign) & (effect > 0))
    return cand[np.argsort(-effect[cand], kind="stable")][:k].tolist()


def ngrams_in_columns(texts, columns, settings, rows=None):
    """{column: [(n-gram, rows holding it), ...] most frequent first} for the given hashed columns, read from
    the texts (only the rows listed in `rows`, when given) under the floor's settings (analyzer, n-gram range,
    byte cap, dim, hash seed). The features themselves are not touched."""
    from lexical_floor.floor import cap_text, resolve_settings
    s = resolve_settings(settings)
    wanted = set(int(c) for c in columns)
    found = collections.defaultdict(collections.Counter)
    for i in (range(len(texts)) if rows is None else rows):
        for g in set(tfidf.analyze(cap_text(texts[i], s["cap_bytes"]), s["analyzer"], tuple(s["ngram"]))):
            c = tfidf.hash_token(g, s["dim"], s["hash_seed"])
            if c in wanted:
                found[c][g] += 1
    return {c: sorted(found[c].items(), key=lambda kv: (-kv[1], kv[0])) for c in wanted}


def rows_with_columns(store, columns):
    """Row ids of a `CsrStore` whose stored columns include any of `columns`."""
    hit = np.flatnonzero(np.isin(np.asarray(store.indices), np.asarray(sorted(columns), dtype=np.int64)))
    return np.unique(np.searchsorted(np.asarray(store.indptr), hit, side="right") - 1).tolist()


def _merge_ties(picked, g_eff, c_eff, k):
    """Columns in ranked order, those with exactly the same effects (both splits) as the entry before them
    folded into it: n-grams that always occur together get the same weight and the same effect. At most k
    entries, each a list of columns."""
    out = []
    for c in picked:
        key = (g_eff[c], None if c_eff is None else c_eff[c])
        if out and out[-1][0] == key:
            out[-1][1].append(c)
        elif len(out) < k:
            out.append((key, [c]))
    return [cols for _, cols in out]


def top_ngrams(effects, k, texts, settings, store=None, show=5, mark=True):
    """The k entries that move held-out scores apart most, toward label 1 and toward label 0, for each split
    in `effects` ({"grouped": (effect, push), "control": (effect, push) or absent}), with their n-grams.
    Columns whose effects are exactly equal under both splits (n-grams that always occur together) form one
    entry; its `ngrams` lists the n-grams of all its columns, most frequent first. `mark` says whether the two
    splits were fitted at one penalty: only then is the "control only" rule applied (the result's `marked`).
    Without it there is no `control_only` list and every entry's `control_only` is None (False, as with the mark,
    when there is no control at all)."""
    g_eff = effects["grouped"][0]
    c_eff = effects["control"][0] if "control" in effects else None
    lists = {}
    for split, (effect, push) in effects.items():
        lists[split] = {d: _merge_ties(_top(effect, push, 8 * k, sign), g_eff, c_eff, k)
                        for d, sign in (("toward_1", 1), ("toward_0", -1))}
    marked_run = bool(mark) and c_eff is not None
    if marked_run:                        # the n-grams that meet the marking rule, largest gain of the control first
        marked = (c_eff > 0) & (g_eff < MEMORY_RATIO * c_eff)
        # the gain counts only what the control gets from the n-gram, not a harm under the grouped folds
        gain, push = np.where(marked, c_eff - np.maximum(g_eff, 0.0), 0.0), effects["control"][1]
        lists["control_only"] = {d: _merge_ties(_top(gain, push, 8 * k, sign), g_eff, c_eff, k)
                                 for d, sign in (("toward_1", 1), ("toward_0", -1))}
    cols = sorted({c for d in lists.values() for v in d.values() for entry in v for c in entry})
    rows = rows_with_columns(store, cols) if store is not None and cols else None
    names = ngrams_in_columns(texts, cols, settings, rows) if cols else {}
    out = {"k": int(k), "memory_ratio": MEMORY_RATIO, "marked": marked_run, "splits": {}}
    for split, d in lists.items():
        out["splits"][split] = {}
        for direction, picked in d.items():
            entries = []
            for entry in picked:
                c = entry[0]
                ng = sorted((x for col in entry for x in names.get(col, [])), key=lambda kv: (-kv[1], kv[0]))
                e = {"columns": [int(x) for x in entry], "ngrams": [[g, n] for g, n in ng[:show]],
                     "n_ngrams": len(ng), "grouped": float(g_eff[c]),
                     "control": None if c_eff is None else float(c_eff[c])}
                e["control_only"] = (bool(c_eff[c] > 0 and g_eff[c] < MEMORY_RATIO * c_eff[c]) if marked_run
                                     else None if c_eff is not None else False)
                entries.append(e)
            out["splits"][split][direction] = entries
    return out


def top_ngram_lines(top, splits=("grouped", "control", "control_only")):
    """The printed block of a `top_ngrams` result, as a list of lines; `splits` picks the lists shown."""
    has_control = "control" in top["splits"]
    lines = [f"top n-grams: how far each moves held-out scores apart (mean of its term on held-out positives minus "
             f"on negatives, in logits), read from the fold fits; · is a space"]
    titles = {"grouped": "grouped folds", "control": "permuted control",
              "control_only": "marked control only, largest gain of the control first"}
    lines.append(f"    {'':40s}{'grouped':>9s}" + (f"{'control':>10s}" if has_control else ""))
    for split, d in top["splits"].items():
        if split not in splits:
            continue
        for direction in ("toward_1", "toward_0"):
            entries = d[direction]
            lines.append(f"  {titles[split]}, toward label {direction[-1]}" + ("" if entries else ": none"))
            for e in entries:
                shown = show_ngram(e["ngrams"][0][0]) if e["ngrams"] else "(no n-gram found)"
                more = e["n_ngrams"] - 1
                label = shown + (f" (+{more} more)" if more > 0 else "")
                vals = f"{e['grouped']:9.4f}" + (f"{e['control']:10.4f}" if has_control else "")
                mark = "   control only" if split in ("control", "control_only") and e["control_only"] else ""
                lines.append(f"    {label:40s}{vals}{mark}")
    lines.append("  +N more: other n-grams in the same hashed column, or that always occur with this one")
    if has_control and not top.get("marked", True):
        if "control" in splits:
            lines.append("  no entry is marked control only: the grouped folds and the control each chose their own "
                         "penalty, so the two columns are not on one scale (a weaker penalty gives larger effects "
                         "overall). With one fixed penalty for both (--l2) the mark is made")
    elif has_control and {"control", "control_only"} & set(splits):     # the lists that carry the mark
        lines.append("  control only: moves held-out scores under the control but less than half as much under the "
                     "grouped folds. Not by itself a sign of group memory: in the tool's checks such entries also "
                     "appeared on text with nothing to learn")
    return lines
