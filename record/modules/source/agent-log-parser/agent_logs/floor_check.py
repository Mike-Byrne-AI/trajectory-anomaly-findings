"""--floor: what each call's own text predicts about its failure, beside what the tool's name alone predicts.

    from agent_logs.floor_check import run_floor, floor_lines
    for line in floor_lines(run_floor("my_labels/tool_call_errors.jsonl")):
        print(line)

It runs the lexical floor (the separate ``lexical-floor`` tool, package ``lexical_floor``, version 0.4.0 or later,
which needs numpy) on the rows' ``call_text`` with ``group_id`` as the group, so every session is held out whole,
together with its sub-agents. Beside the floor it scores a tool-name baseline OUT OF FOLD on the same folds: each
call is ranked by its tool's failure rate in the training folds (with one pseudo-call at the training folds' overall
rate, so a rarely seen tool is pulled towards it; a tool never seen in training gets the overall rate). Every AUROC
here is the mean of the AUROCs inside each fold, as the floor reads its own (ranking all folds together can
mislead when folds differ in their score level). The gap between the two is what the call's own text adds beyond which tool
it was. The intervals are the floor's kind: a t interval over the per-fold values, or over the per-fold
differences for the gap, widened for the training rows the fits share (``lexical_floor.corrected_t``). The
careless-split control is the floor's permuted control: the same fit with sessions split across folds on purpose.

The floor's time grows with the rows, and since version 0.4.0 of the floor it chooses each fold's penalty on inner
folds, which is many more fits than before. It reads every row up to ``DEFAULT_ROWS``; above that it reads whole
sessions drawn in a random order fixed by ``seed`` until that many rows are reached, the last session whole.
``max_rows=0`` reads every row. When rows were sampled, one session holds more than ``MAX_SESSION_SHARE`` of the
rows used, or fewer than ``MIN_SESSIONS`` sessions are used, the result carries a warning about its interval
(``sample_warnings``); the second run, below, carries only the last of the three, for its own rows. It also
gives the failure rate among the 1 % of calls the text scores riskiest (``riskiest_share``).

The label is blind where a shell call's exit status is not its command's (``agent_logs.shell_status``): a call that
ends in ``| tail`` reports ``tail``'s status whatever its command did, and its text shows the pipe, which can hand
the floor a separation that is not about failing. So the floor runs a second time on the Bash calls in which every
counted command's exit status reaches the call's (``shell.seen`` is ``all``), beside each call's program and
subcommand scored by their failure rate in the training folds (``status_seen_floor``; under ``status_seen`` in the
result). Read the two together.
"""

import collections
import math
import random
import time
from pathlib import Path

from agent_logs.archive_snapshot import count

DEFAULT_ROWS = 250000
MAX_SESSION_SHARE = 0.25
MIN_SESSIONS = 30
RISKIEST_FRACTION = 0.01
RISKIEST_MIN_ROWS = 1000
MIN_FLOOR = (0, 4)           # the floor's result changed in 0.4.0: the fold mean is its headline, with a t interval
INSTALL_HINT = ("--floor needs the lexical-floor tool (package lexical_floor, version 0.4.0 or later; it needs numpy), "
                "which cannot be used here")


def _version_tuple(text):
    """(major, minor) of a version string such as "0.4.0"; None when it does not start with two numbers."""
    parts = str(text).split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return None


def import_floor():
    """(the ``lexical_floor`` module, None), or (None, why it cannot be used): it cannot be imported, or it is older
    than ``MIN_FLOOR``. A module that states no version is taken as it is."""
    try:
        import lexical_floor
    except Exception as e:                       # ImportError, or a dependency that fails while loading
        return None, f"{type(e).__name__}: {e}"
    stated = getattr(lexical_floor, "__version__", None)
    version = None if stated is None else _version_tuple(stated)
    if version is not None and version < MIN_FLOOR:
        return None, (f"lexical-floor {stated} is installed, and its result is not the one this block reads: "
                      f"{'.'.join(map(str, MIN_FLOOR))}.0 or later is needed")
    return lexical_floor, None


def install_lines(rerun=None, error=None) -> list:
    """How to get the lexical floor (``error``: why it cannot be used), then ``rerun``, the command line to run after
    installing it; without ``rerun``, "run the same command again"."""
    out = [INSTALL_HINT + (f" ({error})" if error else "") + ".",
           "It is the lexical-floor tool offered on the same page as this one. Install it from the folder that holds "
           "its zip:",
           "    python -m pip install lexical-floor.zip     (inside its unpacked folder: python -m pip install .)"]
    return out + (["then run:", f"    {rerun}"] if rerun else ["then run the same command again."])


def quote_path(path) -> str:
    """``path`` in double quotes when it holds a space, an ampersand, a parenthesis or an apostrophe; otherwise as
    it is. Other characters a shell reads (a backslash among them) are not quoted."""
    s = str(path)
    return f'"{s}"' if any(ch in s for ch in " &()'") else s


def sample_sessions(groups, max_rows, seed=0) -> list:
    """Row indices of whole groups drawn in a seeded random order until ``max_rows`` rows are reached (the last
    group whole); every row when ``max_rows`` is 0 or the rows are fewer. Indices come back in row order."""
    if not max_rows or len(groups) <= max_rows:
        return list(range(len(groups)))
    members = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    order = sorted(members, key=repr)
    random.Random(seed).shuffle(order)
    chosen = []
    for g in order:
        if len(chosen) >= max_rows:
            break
        chosen += members[g]
    return sorted(chosen)


def tool_rate_scores(tools, labels, folds, prior_weight=1.0) -> list:
    """Out-of-fold scores of the tool-name baseline: for each fold, every held-out call scores its tool's failure
    rate among the other folds' calls, (failures + w x rate) / (calls + w) with w = ``prior_weight`` and rate the
    other folds' overall failure rate; a tool absent from them scores that rate."""
    scores = [0.0] * len(labels)
    for f in sorted(set(folds)):
        n, k = {}, {}
        n_all = k_all = 0
        for t, y, g in zip(tools, labels, folds):
            if g != f:
                n[t] = n.get(t, 0) + 1
                k[t] = k.get(t, 0) + y
                n_all += 1
                k_all += y
        base = k_all / n_all if n_all else 0.0
        for i, (t, g) in enumerate(zip(tools, folds)):
            if g == f:
                scores[i] = (k.get(t, 0) + prior_weight * base) / (n.get(t, 0) + prior_weight)
    return scores


def per_fold_aurocs(scores, labels, folds) -> list:
    """The AUROC inside each fold, folds in sorted order; None for a fold that lacks a label."""
    out = []
    for f in sorted(set(folds)):
        pos = [s for s, y, g in zip(scores, labels, folds) if g == f and y]
        neg = [s for s, y, g in zip(scores, labels, folds) if g == f and not y]
        out.append(_rank_auroc(pos + neg, [1] * len(pos) + [0] * len(neg)) if pos and neg else None)
    return out


def fold_mean(per_fold):
    """The mean of the per-fold AUROCs over the folds that hold both labels; None when none does."""
    valid = [a for a in per_fold if a is not None]
    return sum(valid) / len(valid) if valid else None


def beside(lexical_floor, text_per_fold, base_scores, labels, folds) -> dict:
    """A baseline's out-of-fold scores read the way the floor reads its text: the mean of its per-fold AUROCs with
    the floor's kind of interval (``lexical_floor.corrected_t`` over the per-fold values), and the text's lead over
    it, the mean of the per-fold differences, with the same kind of interval over those differences. An interval
    is None when fewer than two folds hold both labels, when the values it would be made from are all one value
    (``corrected_t`` says so in ``flat``: the folds then show no spread), or when the floor at hand has no
    ``corrected_t``."""
    per = per_fold_aurocs(base_scores, labels, folds)
    diffs = [a - b for a, b in zip(text_per_fold, per) if a is not None and b is not None]
    read = getattr(lexical_floor, "corrected_t", None)
    t_base = read(per) if read else None
    t_diff = read(diffs) if read else None
    spread = lambda t: bool(t) and not t.get("flat")                 # noqa: E731
    return {"auroc": fold_mean(per), "per_fold": per,
            "interval_95": [float(v) for v in t_base["interval"]] if spread(t_base) else None,
            "text_minus": sum(diffs) / len(diffs) if diffs else None,
            "text_minus_interval_95": [float(v) for v in t_diff["interval"]] if spread(t_diff) else None}


def _rank_auroc(scores, labels):
    from agent_logs.derive_labels import rank_auroc
    return rank_auroc([s for s, y in zip(scores, labels) if y], [s for s, y in zip(scores, labels) if not y])


def fold_places(scores, folds) -> list:
    """Each row's place among the rows of its own fold, highest score first, as a share of the fold: 0 for a
    fold's highest row, towards 1 for its lowest. Ties keep row order and a NaN score ranks last."""
    members = {}
    for i, f in enumerate(folds):
        members.setdefault(f, []).append(i)
    out = [0.0] * len(scores)
    for rows in members.values():
        order = sorted(rows, key=lambda i: -float(scores[i]) if scores[i] == scores[i] else math.inf)
        for place, i in enumerate(order):
            out[i] = place / len(rows)
    return out


def riskiest_share(scores, labels, fraction=RISKIEST_FRACTION, min_rows=RISKIEST_MIN_ROWS, folds=None):
    """The failure rate among the ceil(``fraction`` x n) riskiest rows, beside the overall rate, as a dict; None
    with fewer than ``min_rows`` rows or no failed row. With ``folds`` (each row's fold) a row is placed by its
    score among its own fold's rows (``fold_places``), and the riskiest are the rows placed highest in their
    folds: out-of-fold scores come from one fit for each fold, and the fits can differ in penalty and so in
    scale, so raw scores of different folds may not compare. Without ``folds``, or with a list that is not one fold
    for each row, the raw scores are ranked together. Ties keep row order (a stable sort), so the answer does not depend on how the sort breaks them."""
    n, failed = len(labels), sum(1 for y in labels if y)
    if n < min_rows or failed == 0 or scores is None or len(scores) != n:
        return None
    k = math.ceil(fraction * n)
    if folds is not None and len(folds) == n:
        key = fold_places(scores, folds)
    else:
        key = [-float(s) if s == s else math.inf for s in scores]      # a NaN score ranks last
    top = sorted(range(n), key=key.__getitem__)[:k]
    top_failed = sum(1 for i in top if labels[i])
    rate, overall = top_failed / k, failed / n
    return {"fraction": fraction, "calls": k, "failed": top_failed, "rate": rate, "overall_rate": overall,
            "times_overall_rate": rate / overall}


def sample_warnings(result) -> list:
    """Plain warnings about what the rows used mean for the answer: rows sampled, one session holding more than
    ``MAX_SESSION_SHARE`` of them, or fewer than ``MIN_SESSIONS`` sessions."""
    out = []
    if result["rows"] < result["rows_in_file"]:
        out.append(f"WARNING: rows were sampled ({result['rows']:,} of {result['rows_in_file']:,}, "
                   f"{result['sessions']:,} of {count(result['sessions_in_file'], 'session', comma=True)}). The "
                   f"answer and its interval describe the sessions drawn only, and another draw gives another "
                   f"answer; --floor-rows 0 reads every row.")
    share = result.get("largest_session_share")
    if share is not None and share > MAX_SESSION_SHARE:
        out.append(f"WARNING: one session holds {100.0 * share:.0f} % of the rows used. The fold that holds it is far "
                   f"larger than the others, and every fold counts alike in the answer and in its interval: read "
                   f"both as rough.")
    few = few_sessions_warning(result["sessions"])
    if few:
        out.append(few)
    return out


def few_sessions_warning(sessions):
    """The warning for fewer than ``MIN_SESSIONS`` sessions, or None. The second run prints it for its own rows."""
    if sessions >= MIN_SESSIONS:
        return None
    return (f"WARNING: only {count(sessions, 'session')} {'was' if sessions == 1 else 'were'} "
            f"used. With fewer than {MIN_SESSIONS} whole sessions the folds hold few each, and the answer "
            f"and its interval are rough.")


def next_steps(rows_path) -> list:
    """The commands that go further with the ``lexical-floor`` tool on the rows file at ``rows_path``."""
    rows = Path(rows_path)
    common = "--text call_text --group group_id"
    folds, scored = rows.parent / "folds.jsonl", rows.parent / (rows.stem + "_scored.jsonl")
    return [
        "Next, with the lexical-floor command on every row of the same file:",
        "  the n-grams of call_text that move the text's score most (text from your own logs: do not share them):",
        f"    lexical-floor {quote_path(rows)} {common} --top-ngrams 20",
        "  to test a model of your own against the floor on the same folds, write the folds:",
        f"    lexical-floor {quote_path(rows)} {common} --folds-out {quote_path(folds)} --folds-only",
        "  then score every row with your model trained without that row's fold, save a copy of the rows (same",
        f"  rows, same order) with the score added to each row as the field my_score, as {scored.name}, and run:",
        f"    lexical-floor {quote_path(scored)} {common} --compare my_score",
    ]


def no_auroc_reason(n_folds) -> str:
    """Why a floor that ran has no AUROC to give: its headline is None when every fold lacks one of the labels."""
    return (f"none of the {n_folds} folds holds both a failed call and a successful one, and a fold's AUROC needs "
            f"both (a fold is made of whole sessions)")


def status_seen_floor(lexical_floor, texts, labels, groups, shells, settings=None, progress=None) -> dict:
    """The floor on the Bash calls whose every counted command's exit status reaches the call's, beside each program
    (with its subcommand) scored by its failure rate in the training folds, out of fold on the same folds.

    ``shells`` holds, per row, None (not a Bash call, or no ``shell`` field) or (seen, program). ``status`` is
    ``done``, ``no shell field`` (no Bash call carries one), ``cannot run`` (``reason``) or ``no auroc`` (the floor
    ran, and no fold holds both labels; ``reason``). The
    control fit is skipped: the first run has it. Of the first run's three warnings this result carries one
    (``sample_warnings``): fewer than ``MIN_SESSIONS`` sessions among its own rows. It does not say when one
    session holds more than ``MAX_SESSION_SHARE`` of them."""
    shell_rows = sum(1 for s in shells if s is not None)
    if not shell_rows:
        return {"status": "no shell field"}
    keep = [i for i, s in enumerate(shells) if s is not None and s[0] == "all"]
    t, y, g = [texts[i] for i in keep], [labels[i] for i in keep], [groups[i] for i in keep]
    programs = [shells[i][1] for i in keep]
    out = {"rows": len(keep), "bash_rows": shell_rows, "positives": sum(y), "sessions": len(set(g))}
    n_folds = int((settings or {}).get("n_folds", 5))
    if sum(y) == 0 or sum(y) == len(y):
        return dict(out, status="cannot run", reason=f"these calls hold one label only ({count(sum(y), 'failed call')} "
                                                     f"of {len(y)}); the floor needs both")
    if out["sessions"] < n_folds:
        return dict(out, status="cannot run", reason=f"{count(out['sessions'], 'session')} cannot fill {n_folds} "
                                                     f"folds")
    try:
        res = lexical_floor.lexical_floor(t, y, g, settings=settings, progress=progress, control=False)
    except ValueError as e:
        return dict(out, status="cannot run", reason=str(e))
    s = res.get("settings") or {}
    if res.get("fold_mean_auroc") is None:                 # the fits ran; no held-out fold can be read
        return dict(out, status="no auroc", reason=no_auroc_reason(int(s.get("n_folds", n_folds))))
    folds = res.get("folds")
    if folds is None or len(folds) != len(y):
        folds = lexical_floor.grouped_kfold(g, int(s.get("n_folds", n_folds)), int(s.get("fold_seed", 0)))
    text_per = res.get("per_fold") or per_fold_aurocs(res["scores"], y, folds)
    b = beside(lexical_floor, text_per, tool_rate_scores(programs, y, folds), y, folds)
    out.update(status="done", auroc=res["fold_mean_auroc"], interval_95=_pair(res.get("fold_mean_interval_95")),
               n_folds=len(set(folds)), program_auroc=b["auroc"], text_minus_program=b["text_minus"],
               warnings=list(res.get("warnings") or []))
    few = few_sessions_warning(out["sessions"])
    out["sample_warnings"] = [few] if few else []
    if b["interval_95"] is not None:
        out["program_interval_95"] = b["interval_95"]
    if b["text_minus_interval_95"] is not None:
        out["text_minus_program_interval_95"] = b["text_minus_interval_95"]
    return out


def run_floor(rows_path=None, max_rows=DEFAULT_ROWS, seed=0, settings=None, progress=None, rows=None) -> dict:
    """The floor on ``call_text`` grouped by ``group_id``, with the tool-name baseline, as a dict. The rows come
    from the file ``rows_path`` or, when ``rows`` is given, from that iterable of row dicts (each needs
    ``call_text``, ``label``, ``group_id``, ``tool_name`` and, for the second run, ``shell``).

    ``status`` is ``done``, ``not installed`` (``lexical_floor`` cannot be imported, or is older than 0.4.0),
    ``no call_text`` (the rows were written without it), ``cannot run`` (one label only, too few sessions, a fold
    without one of the labels; ``reason`` says which) or ``no auroc`` (the floor ran, and no fold holds both labels,
    so it has no AUROC to give; ``reason`` says so, and the second run is not made). ``settings`` go to
    ``lexical_floor.lexical_floor``; ``progress`` gets its messages."""
    t0 = time.time()
    lexical_floor, error = import_floor()
    if lexical_floor is None:
        return {"status": "not installed", "error": error}
    from agent_logs.summary import _read_jsonl
    texts, labels, groups, tools, shells = [], [], [], [], []
    no_text = 0
    for row in (_read_jsonl(rows_path) if rows is None else rows):
        text = row.get("call_text")
        if not isinstance(text, str):
            no_text += 1
            text = ""
        texts.append(text)
        labels.append(1 if row.get("label") else 0)
        groups.append(str(row.get("group_id")))
        tools.append(str(row.get("tool_name")))
        shell = row.get("shell")
        if row.get("tool_name") == "Bash" and isinstance(shell, dict):
            shells.append((shell.get("seen"), f"{shell.get('program') or ''} {shell.get('subcommand') or ''}".strip()))
        else:
            shells.append(None)
    out = {"rows_in_file": len(labels), "sessions_in_file": len(set(groups)), "max_rows": max_rows, "seed": seed}
    if no_text:
        return dict(out, status="no call_text", rows_without_call_text=no_text)
    idx = sample_sessions(groups, max_rows, seed)
    texts, labels, groups, tools, shells = ([v[i] for i in idx] for v in (texts, labels, groups, tools, shells))
    n_pos, n_groups = sum(labels), len(set(groups))
    largest = max(collections.Counter(groups).values()) if groups else 0
    out.update(rows=len(labels), positives=n_pos, sessions=n_groups,
               sessions_with_a_failure=len({g for g, y in zip(groups, labels) if y}),
               largest_session_share=largest / len(labels) if labels else None)
    n_folds = int((settings or {}).get("n_folds", 5))
    if n_pos == 0 or n_pos == len(labels):
        return dict(out, status="cannot run", reason=f"the rows hold one label only ({count(n_pos, 'failed call')} "
                                                     f"of {len(labels)}); the floor needs both")
    if n_groups < n_folds:
        return dict(out, status="cannot run", reason=f"{count(n_groups, 'session')} cannot fill {n_folds} folds; the "
                                                     f"floor holds whole sessions out, so it needs at least {n_folds}")
    try:
        res = lexical_floor.lexical_floor(texts, labels, groups, settings=settings, progress=progress)
    except ValueError as e:                # refused by the floor itself, which may have begun: ``floor_started``
        return dict(out, status="cannot run", reason=str(e), floor_started=True)
    s = res.get("settings") or {}
    if res.get("fold_mean_auroc") is None:                 # the fits ran; no held-out fold can be read
        return dict(out, status="no auroc", reason=no_auroc_reason(int(s.get("n_folds", n_folds))), floor_started=True)
    folds = res.get("folds")
    if folds is None or len(folds) != len(labels):
        folds = lexical_floor.grouped_kfold(groups, int(s.get("n_folds", n_folds)), int(s.get("fold_seed", 0)))
        out["folds_from"] = "lexical_floor.grouped_kfold"
    else:
        out["folds_from"] = "the floor's result"
    text_per = res.get("per_fold") or per_fold_aurocs(res["scores"], labels, folds)
    b = beside(lexical_floor, text_per, tool_rate_scores(tools, labels, folds), labels, folds)
    out.update(status="done", statistic="the mean of the per-fold AUROCs", auroc=res["fold_mean_auroc"],
               interval_95=_pair(res.get("fold_mean_interval_95")), fold_mean_auroc=res["fold_mean_auroc"],
               permuted_control_auroc=res.get("permuted_control_auroc"),
               permuted_control_reason=res.get("permuted_control_reason"), warnings=list(res.get("warnings") or []),
               n_folds=len(set(folds)), tool_name_auroc=b["auroc"], text_minus_tool_name=b["text_minus"])
    if b["interval_95"] is not None:
        out["tool_name_interval_95"] = b["interval_95"]
    if b["text_minus_interval_95"] is not None:
        out["text_minus_tool_name_interval_95"] = b["text_minus_interval_95"]
    out["sample_warnings"] = sample_warnings(out)
    out["riskiest_1_percent"] = riskiest_share(res.get("scores"), labels, folds=folds)
    out["seconds"] = round(time.time() - t0, 1)
    t1 = time.time()
    out["status_seen"] = status_seen_floor(lexical_floor, texts, labels, groups, shells, settings, progress)
    if out["status_seen"].get("status") == "done":
        out["status_seen"]["seconds"] = round(time.time() - t1, 1)
    return out


def _duration(seconds) -> str:
    return f"{seconds:.0f} s" if seconds < 60 else f"{int(seconds // 60)} min {int(seconds % 60)} s"


def _pair(interval):
    """The floor's interval as a list, or None: the lexical floor gives none when fewer than two folds hold both
    labels, and none when the folds that do all read the same value."""
    return list(interval) if interval else None


def _iv(pair, signed=False, how="", unit=False) -> str:
    """An interval as printed. An AUROC's is shown inside 0 to 1 (``unit``): a t interval can run past either end."""
    if not pair:
        return "no interval (fewer than two folds hold both labels, or the folds that do all read the same value)"
    lo, hi = (max(0.0, pair[0]), min(1.0, pair[1])) if unit else pair
    fmt = "{:+.3f}" if signed else "{:.3f}"
    return f"95 % interval {fmt.format(lo)} to {fmt.format(hi)}{how}"


def floor_lines(result, rerun=None, shell_check=None) -> list:
    """The printed block of ``run_floor``'s result. ``rerun`` is the command line that reruns the floor, shown when
    the lexical floor is not installed. ``shell_check`` is the summary's verdict on the shell's options
    (``agent_logs.summary``): when it ``does not hold``, the second block says its calls may not be what it names."""
    st = result.get("status")
    if st == "not installed":
        return install_lines(rerun, result.get("error"))
    head = "Lexical floor on each call's own text (call_text), whole sessions held out:"
    if st == "no call_text":
        n = result['rows_without_call_text']
        return [head, f"  not run: {n:,} of {count(result['rows_in_file'], 'row', comma=True)} "
                      f"{'has' if n == 1 else 'have'} no call_text (as rows written with --call-text-bytes 0); label again "
                      f"with the default to add it"]
    used = (f"  rows used: {result['rows']:,} of {result['rows_in_file']:,} ({result['sessions']:,} of "
            f"{count(result['sessions_in_file'], 'session', comma=True)}")
    if result["rows"] < result["rows_in_file"]:
        used += (f", whole, drawn at random with seed {result['seed']}; --floor-rows 0 uses every row), "
                 f"{result['positives']:,} failed")
    else:
        used += f"), {result['positives']:,} failed"
    if st == "cannot run":
        return [head, used, f"  not run: {result['reason']}"]
    if st == "no auroc":
        return [head, used, f"  no AUROC: {result['reason']}"]
    out = [head, used,
           f"  the call's own text          AUROC {result['auroc']:.3f}   {_iv(result['interval_95'], how=' (over the folds)', unit=True)}"]
    tl = f"  which tool it was, alone     AUROC {result['tool_name_auroc']:.3f}"
    if result.get("tool_name_interval_95"):
        tl += f"   {_iv(result['tool_name_interval_95'], unit=True)}"
    out.append(tl + "   (each tool's failure rate in the training folds)")
    gl = f"  what the text adds           {result['text_minus_tool_name']:+.3f}"
    if result.get("text_minus_tool_name_interval_95"):
        gl += f"         {_iv(result['text_minus_tool_name_interval_95'], signed=True)} (over the folds' differences)"
    out.append(gl)
    ctl = result.get("permuted_control_auroc")
    if ctl is None:
        out.append(f"  careless split (control)     not computed: {result.get('permuted_control_reason')}")
    else:
        out.append(f"  careless split (control)     AUROC {ctl:.3f}   (sessions split across folds on purpose; far "
                   f"above the first line means the text can name its session)")
    out += [f"  {w}" for w in result.get("sample_warnings", [])]
    out += [f"  {w}" for w in result.get("warnings", [])]
    out.append(f"  {result['n_folds']} folds, the same for the text and the tool name; every AUROC is the mean of the "
               f"folds' own; took {_duration(result['seconds'])}. A model of these calls has to beat the first line.")
    top = result.get("riskiest_1_percent")
    if top:
        out.append("  " + riskiest_line(top))
    more = status_seen_lines(result.get("status_seen"))
    if more and shell_check == "does not hold":
        more.append("  WARNING: the exit-status block's check of the shell's options failed, so these may not be the "
                    "calls this block names: read nothing from it.")
    return out + more


def status_seen_lines(seen) -> list:
    """The printed block of ``status_seen_floor``'s result; nothing for rows without the ``shell`` field."""
    if not seen or seen.get("status") == "no shell field":
        return []
    out = ["", "The same test on the Bash calls in which every counted command's exit status reaches the call's (the",
           "first class of the exit-status block). In the block above, a call that ends in `| tail` reports tail's",
           "status whatever its command did, and its text shows the pipe. This block leaves such calls out:",
           f"  rows used: {seen['rows']:,} of {seen['bash_rows']:,} Bash calls ({count(seen['sessions'], 'session', comma=True)}), "
           f"{seen['positives']:,} failed"]
    if seen["status"] == "cannot run":
        return out + [f"  not run: {seen['reason']}"]
    if seen["status"] == "no auroc":
        return out + [f"  no AUROC: {seen['reason']}"]
    out.append(f"  the text, on these calls     AUROC {seen['auroc']:.3f}   {_iv(seen['interval_95'], how=' (over the folds)', unit=True)}")
    pl = f"  which program it ran, alone  AUROC {seen['program_auroc']:.3f}"
    if seen.get("program_interval_95"):
        pl += f"   {_iv(seen['program_interval_95'], unit=True)}"
    out.append(pl + "   (each program's failure rate in the training folds)")
    gl = f"  what the text adds there     {seen['text_minus_program']:+.3f}"
    if seen.get("text_minus_program_interval_95"):
        gl += f"         {_iv(seen['text_minus_program_interval_95'], signed=True)} (over the folds' differences)"
    out.append(gl)
    out += [f"  {w}" for w in seen.get("sample_warnings", [])]
    out += [f"  {w}" for w in seen.get("warnings", [])]
    if seen.get("seconds") is not None:
        out.append(f"  took {_duration(seen['seconds'])}.")
    return out


def riskiest_line(top) -> str:
    """The one line of ``riskiest_share``'s result."""
    times = top["times_overall_rate"]
    times = f"{times:.0f}" if times >= 10 else f"{times:.1f}"
    return (f"the riskiest {100.0 * top['fraction']:g} % of calls by the text's score "
            f"({count(top['calls'], 'call', comma=True)}) failed {100.0 * top['rate']:.1f} % of the time, "
            f"{times} times the overall rate ({100.0 * top['overall_rate']:.2f} %)")
