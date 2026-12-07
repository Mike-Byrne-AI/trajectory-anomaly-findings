"""Label your own agent logs in one step: pin the log files, parse them, and write one labelled row per tool call
(did it return an error?) and per Codex turn (was it aborted?), each with the text a model may see, and a short
summary of what failed that is safe to share.

    agent-logs                                                     (reads ~/.claude, prints, writes nothing)
    agent-logs --details                                           (the same, and the counts by program)
    agent-logs --claude-root ~/.claude --out my_labels            (or: python -m agent_logs ...)
    agent-logs --claude-root ~/.claude --codex-root ~/.codex --out my_labels
    agent-logs --snapshot my_labels/snapshot.json --claude-root ~/.claude --out my_labels_again
    agent-logs --out my_labels --summary-only --floor              (no log is read: the rows already written)

Without ``--out`` nothing is kept: the logs are read and the summary is printed. (``--floor`` holds hashed counts,
no text, in a temporary folder while it runs.)

Your logs are read where they are and nothing there is changed. The Claude Code root is the folder that holds
``projects/`` (usually ``~/.claude``, which is used when neither root is given and it holds ``projects/``; the
first printed line then says so), or, for logs kept elsewhere, the folder whose subfolders hold the session
``.jsonl`` files, whatever its name. The Codex root is optional: ``~/.codex``, its ``sessions`` folder, or a
mirror with ``current/``. Codex keeps most rollouts as ``.jsonl.zst``; install the ``zstandard`` package to read
them, otherwise they are counted and skipped.

What it writes into ``--out``:

    snapshot.json (+ .sha256)     the pin: every log file's path, size and digest; no log text
    tool_call_errors.jsonl        one row per Claude Code tool call that has a result, every session;
                                  label = the result's is_error flag
    tool_call_errors.card.json    counts, the two checks, any file that could not be read
    aborted_turns.jsonl           one row per ended Codex turn (with --codex-root); label = it was aborted
    aborted_turns.card.json
    summary.txt, summary.json     what failed: counts and rates only, safe to share (``agent_logs.summary``)
    details.txt                   only with --details: shell calls by program; program names, NOT safe to share
    texts.jsonl                   only with --write-texts: each transcript's WHOLE text, results included

``label`` is the target; every other top-level field of a row except ``label_side`` is known at its cut, so none
of them reads the label (the ids, ``transcript`` and ``project_folder`` are for grouping, not features). ``prefix_tail`` holds the
last ``--prefix-tail-bytes`` (default 1024; earlier versions wrote 4096) of the text a model may see, ending with
the call itself, and ``call_text`` the call's own line, cut to its first ``--call-text-bytes`` (default 4096, the
cut it has always had). ``--floor`` runs the lexical floor (the separate lexical-floor tool; without it the command
stops before reading any log) on ``call_text`` grouped by session, beside what the tool's name alone predicts, and,
when the rows were written with ``--out``, prints the lexical-floor commands that go further on them. The fields under ``label_side`` read the
result or the whole session and must NOT be used as inputs. For the full prefix, run with ``--write-texts`` and cut
a transcript's text at the row's ``prefix_end_byte`` with ``agent_logs.derive_labels.prefix_text``.
``agent_logs.derive_labels`` documents every field and both checks.

is_error is set for more than failed commands: permission denials, hook blocks, calls the user rejected and
interrupted calls are flagged too. The summary splits the failures by kind (hook blocks and interrupted calls
share its "another message" row).

is_error also misses failures. On a shell call it follows the exit status of the whole command line (Claude Code
does not count exit code 1 from a search or a comparison such as ``grep`` or ``diff`` as a failure), which is the
status of the last stage of the last command the shell ran: ``pytest | tail`` is recorded with ``tail``'s. Every
row carries ``shell`` (``agent_logs.shell_status``), read from the call's own text: whether all, some or none of
the commands it counts can fail the call, and why not. The summary counts them, tests on the logs that the shell
reported like a bash with default options (which this reading assumes), compares the same programs seen and not
seen, and ``--floor`` runs a second time on the Bash calls in which every counted command's status reaches the
call's.

``--limit N`` reads the first N sessions by path (and the first N Codex rollouts), and pins only those files
with their sub-agent logs, so a quick try does not hash every log. Its snapshot holds those sessions only. With
fewer than 100 failed calls that carry a marker, the planted control reports "too few rows to judge" for a small
miss instead of "did not pass"; neither is a pass.

Logs that are still being written: a running session keeps appending, so the pin reads each file only up to its
pinned length and a later run on the same pin reads the same bytes. A file that was rewritten or deleted since
the pin is skipped and listed in the card. A file another program holds locked while pinning is listed as
unreadable and the pin goes on; one odd record in a log is skipped and counted, not the whole log. The summary
also counts what was found but not labelled: sub-agent logs whose main session is missing, ``.jsonl`` files that
fit no known layout, and ``.jsonl.gz`` copies of a log also kept as ``.jsonl`` (the ``.jsonl`` is labelled once).

Reusing ``--out``: every output is written under a temporary name and renamed into place when complete, and this
tool's own output files that the new run does not rewrite (``aborted_turns.*`` without Codex logs, ``texts.jsonl``
without ``--write-texts``, ...) are removed first and named in the output, so after a run that completes the
folder holds no outputs of an earlier one.

Privacy: the snapshot, the rows, the cards and the texts hold your project-folder names, which encode your paths
and user name, and the rows and texts hold text from your sessions. details.txt names your programs and scripts.
Do not share them as they are. summary.txt and summary.json hold counts only.
"""

import argparse
import faulthandler
import json
import sys
import time
from pathlib import Path

if not __package__:                      # run as a file, not with -m or as an installed command
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_logs import derive_labels, floor_check, summary  # noqa: E402
from agent_logs.archive_snapshot import (PROJECTS_KEY, build_snapshot, count, load_snapshot, remove_quietly,  # noqa: E402
                                         roots_config, say, the_first, write_snapshot, zstd_available)

TAIL_DEFAULT = 1024
CALL_DEFAULT = 4096
DESCRIPTION = """\
Read your own agent logs: what the tool calls failed at, in which shell calls a failure could not be recorded,
and one labelled row per Claude Code tool call and per Codex turn, with the text a model may see before the outcome.

    agent-logs                         read ~/.claude, print the summary, write nothing
    agent-logs --out my_labels         the same, and keep the rows

Your logs are only read. With --out it writes snapshot.json (the pin: every log file's digest; not with --snapshot),
tool_call_errors.jsonl (the rows) and its card (counts and checks), aborted_turns.jsonl and its card with
--codex-root, and summary.txt / summary.json (counts only, safe to share). The snapshot, rows and cards hold your
folder names, the rows text from your sessions, and details.txt (--details) your program names: do not share them.

Every field and both checks: python -m pydoc agent_logs.label (and agent_logs.derive_labels)."""
EPILOG = "exit status: 0 done; 2 a flag or the input was refused; 3 --check failed (the reason is printed)."


def _duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f} s"
    return f"{int(seconds // 60)} min {int(seconds % 60)} s"


def _zstd_skipped(cards) -> int:
    """How many zstd-compressed Codex rollouts a run skipped because the zstandard package was missing, when
    the logs were pinned or when they were read."""
    return ((cards.get("aborts") or {}).get("counts") or {}).get("rollouts_unreadable_without_zstandard", 0)


def _in_snapshot(n, where) -> str:
    """What follows "not pinned": that the snapshot lists the files, when the run wrote one."""
    return f"; {'it is' if n == 1 else 'they are'} listed in the snapshot" if where else ""


def pin_lines(manifest: dict, seconds: float, where) -> list:
    """Plain-language lines about a fresh pin (``where``: the snapshot file, or None when none was written)."""
    c, x = manifest["archives"]["claude"], manifest["archives"]["codex"]
    limit = manifest.get("limit")
    out = []
    if c["present"]:
        cs = c["stats"]
        what = ""
        if limit:
            what = (f": {the_first(limit, 'session')} with {'its' if limit == 1 else 'their'} sub-agent logs "
                    f"(--limit)")
        out.append(f"Pinned {count(len(c['rows']), 'Claude Code log file')} ({cs['bytes_on_disk'] / 1e9:.2f} GB) in "
                   f"{count(cs['project_folders'], 'project folder')}{what}.")
        n = cs.get("files_not_pinned_by_limit")
        if limit and n:
            out.append(f"  {count(n, 'other log file')} {'was' if n == 1 else 'were'} found and not pinned (--limit).")
        n = cs.get("unreadable_files")
        if n:
            out.append(f"  {count(n, 'file')} could not be read (locked by another program, gone, or not the gzip "
                       f"data {'its' if n == 1 else 'their'} name says) and {'was' if n == 1 else 'were'} not "
                       f"pinned{_in_snapshot(n, where)}.")
        n = cs.get("compression_twins_skipped")
        if n:
            out.append(f"  {count(n, '.jsonl.gz copy', '.jsonl.gz copies')} of a log also kept as .jsonl "
                       f"{'was' if n == 1 else 'were'} skipped; the .jsonl was pinned.")
        n = cs.get("unrecognised_jsonl")
        if n and not c["rows"]:     # with a log pinned, the block for failed tool calls (when it is made) counts these files
            out.append(f"  {count(n, '.jsonl file')} {'was' if n == 1 else 'were'} found and not pinned: "
                       f"{'it fits' if n == 1 else 'they fit'} no known log layout (a session's log is read at "
                       f"<project folder>/<session id>.jsonl or .jsonl.gz, the id a lower-case UUID).")
    if x["present"]:
        xs = x["stats"]
        what = " (the first ones, --limit)" if limit else ""
        out.append(f"Pinned {count(len(x['rows']), 'Codex rollout')}{what} ({xs['bytes_on_disk'] / 1e9:.2f} GB): "
                   f"plain {xs['raw']}, gzip {xs['gz']}, zstd {xs['zst']}.")
        n = xs.get("unreadable_zst")
        if n:
            out.append(f"  {count(n, 'zstd rollout')} cannot be read without the zstandard package "
                       f"(python -m pip install zstandard, then run again); {'it is' if n == 1 else 'they are'} "
                       f"skipped.")
        n = xs.get("unreadable_files")
        if n:
            out.append(f"  {count(n, 'rollout')} could not be read and {'was' if n == 1 else 'were'} not "
                       f"pinned{_in_snapshot(n, where)}.")
    out.append(f"  took {_duration(seconds)}" + (f"; the pin is in {where}" if where else ""))
    return out


def _say_other_folder(cfg, log):
    """One line when the Claude Code logs are read from a folder of project folders that is not named projects."""
    name = cfg.get(PROJECTS_KEY)
    if name:
        log(f"No projects/ folder there: reading {name}/ as the folder of project folders (its subfolders hold "
            f"session logs).")


def _with_the_commands_cuts(options) -> dict:
    """``options`` with the command's two cuts added when the caller gave neither of them: the rows then carry
    ``prefix_tail`` and ``call_text`` as the command's rows do. With either one given the options are returned as
    they are, and ``derive``'s own rule holds: ``call_bytes`` follows ``tail_bytes`` unless given, and 0 writes
    no text."""
    if "tail_bytes" in options or "call_bytes" in options:
        return options
    return {"tail_bytes": TAIL_DEFAULT, "call_bytes": CALL_DEFAULT, **options}


def label_my_logs(out, claude_root=None, codex_root=None, snapshot=None, log=say, **options) -> dict:
    """Pin (or reuse ``snapshot``), parse and label the logs under the given roots into the folder ``out``, and
    write ``summary.txt`` / ``summary.json`` (``agent_logs.summary``) beside the rows.

    ``options`` go to ``agent_logs.derive_labels.derive`` (``labels``, ``sources``, ``only_with_positive``,
    ``tail_bytes``, ``call_bytes``, ``write_texts``, ``limit``, ``progress``, ``marker_check``, ``control_rule``,
    ...). With neither ``tail_bytes`` nor ``call_bytes`` given, the rows carry ``prefix_tail`` and ``call_text``
    at the command's cuts, as the command's rows do (``_with_the_commands_cuts``). With ``limit`` and no
    ``snapshot``, only the files of the first ``limit`` sessions are pinned.
    Returns ``{"errors": card, "aborts": card}`` for the labels it could derive.
    """
    if isinstance(out, str) and not out.strip():
        raise ValueError('the folder to write into is an empty name: name it ("." is the current folder)')
    options = _with_the_commands_cuts(options)
    cfg = roots_config(claude_root, codex_root)
    _say_other_folder(cfg, log)
    out = Path(out).expanduser()
    names = derive_labels.OWN_NAMES if not snapshot else tuple(
        n for n in derive_labels.OWN_NAMES if n not in derive_labels.PIN_NAMES)      # a given pin is not rewritten
    derive_labels.check_out_folder(out, names)       # once, before the pin, which is the first file written
    out.mkdir(parents=True, exist_ok=True)
    limit = options.get("limit") or None
    if snapshot:
        manifest = load_snapshot(snapshot)
        for archive, key in (("claude", "claude_archive_root"), ("codex", "codex_archive_root")):
            if manifest["archives"][archive]["rows"] and not cfg[key]:
                raise ValueError(f"the snapshot pins {archive} logs; give the root it was made from "
                                 f"(--{archive}-root)")
        log(f"Using the pin in {snapshot}.")
    else:
        if limit:
            log(f"Pinning the log files of {the_first(limit, 'session')} (each file is read once to hash it)...")
        else:
            log("Pinning the log files (every file is read once to hash it)...")
        t0 = time.time()
        manifest = build_snapshot(cfg, limit=limit)
        where = out / "snapshot.json"
        write_snapshot(manifest, where)
        for line in pin_lines(manifest, time.time() - t0, where):
            log(line)
    for name in summary.SUMMARY_FILES + (summary.DETAILS_FILE,):     # rewritten below; a failed run leaves none
        remove_quietly(out / name)
    log("Parsing and labelling...")
    cards = derive_labels.derive(manifest, cfg, out, log=log, check_out=False, **options)
    if cards:
        summary.write_summary(out, summary.summarize_out(out))
    return cards


ROW_FIELDS_KEPT = ("call_text", "label", "group_id", "tool_name", "shell")


def read_my_logs(claude_root=None, codex_root=None, snapshot=None, log=say, keep_rows=False, **options) -> dict:
    """Pin (or reuse ``snapshot``), parse and label the logs under the given roots and write NOTHING.

    Returns ``{"cards": {"errors": card, "aborts": card}, "summary": ..., "details": ..., "rows": ...}``:
    ``summary`` as ``agent_logs.summary.summarize_out`` gives it (counts only, safe to share), ``details`` the
    shell calls by program (program names: not safe to share), and ``rows``, with ``keep_rows``, each tool-call
    row's ``ROW_FIELDS_KEPT`` for ``agent_logs.floor_check.run_floor(rows=...)`` (they hold text from your
    sessions). ``options`` go to ``agent_logs.derive_labels.derive``; with neither ``tail_bytes`` nor
    ``call_bytes`` given the command's cuts are used, as in ``label_my_logs``, so the kept rows carry the
    ``call_text`` the floor reads.
    """
    options = _with_the_commands_cuts(options)
    cfg = roots_config(claude_root, codex_root)
    _say_other_folder(cfg, log)
    limit = options.get("limit") or None
    if snapshot:
        manifest = load_snapshot(snapshot)
        for archive, key in (("claude", "claude_archive_root"), ("codex", "codex_archive_root")):
            if manifest["archives"][archive]["rows"] and not cfg[key]:
                raise ValueError(f"the snapshot pins {archive} logs; give the root it was made from "
                                 f"(--{archive}-root)")
        log(f"Using the pin in {snapshot}.")
    else:
        if limit:
            log(f"Pinning the log files of {the_first(limit, 'session')} (each file is read once to hash it)...")
        else:
            log("Pinning the log files (every file is read once to hash it)...")
        t0 = time.time()
        manifest = build_snapshot(cfg, limit=limit)
        for line in pin_lines(manifest, time.time() - t0, None):
            log(line)
    calls, turns, rows = summary.FailureTally(), summary.TurnTally(), []

    def on_call(row):
        calls.add(row)
        if keep_rows:
            rows.append({k: row.get(k) for k in ROW_FIELDS_KEPT})

    log("Parsing and labelling...")
    cards = derive_labels.derive(manifest, cfg, None, log=log, sinks={"errors": on_call, "aborts": turns.add},
                                 **options)
    return {"cards": cards,
            "summary": summary.summary_of(calls if "errors" in cards else None, turns if "aborts" in cards else None,
                                          cards.get("errors")),
            "details": calls.details() if "errors" in cards else None, "rows": rows if keep_rows else None}


def written_lines(out_dir) -> list:
    """The output files in ``out_dir`` with their sizes (and the rows of a rows file)."""
    out_dir = Path(out_dir)
    lines = []
    for name in derive_labels.OWN_NAMES:
        p = out_dir / name
        if not p.is_file():
            continue
        extra = ""
        card = out_dir / name.replace(".jsonl", ".card.json")
        if name.endswith(".jsonl") and name != derive_labels.TEXTS_NAME and card.is_file():
            n_rows = json.loads(card.read_text(encoding="utf-8")).get("rows_written")
            extra = f"   {count(n_rows, 'row', comma=True)}" if n_rows is not None else ""
        lines.append(f"  {name:<28}{derive_labels.file_size(p.stat().st_size):>10}{extra}")
    return [f"Written to {out_dir}:"] + lines if lines else []


def home_folder() -> Path:
    """The home folder, ``Path.home()``. Everything that looks in the home folder goes through here, so a test can
    point it at a folder of its own."""
    return Path.home()


def default_claude_root():
    """``~/.claude`` when it holds a ``projects/`` folder, else None: the root used when neither root is given."""
    root = home_folder() / ".claude"
    return root if (root / "projects").is_dir() else None


def _print_summary(s):
    for line in summary.summary_lines(s):
        say(line)


def _rerun(args) -> str:
    """The command line that runs the floor again on the rows already in --out."""
    rerun = "agent-logs --out " + floor_check.quote_path(args.out) + " --summary-only --floor"
    if args.floor_rows != floor_check.DEFAULT_ROWS:
        rerun += f" --floor-rows {args.floor_rows}"
    return rerun


def _shell_verdict(s):
    """The summary's verdict on the shell's options, or None."""
    shell = ((s or {}).get("tool_calls") or {}).get("shell") or {}
    return (shell.get("default_shell_check") or {}).get("verdict")


def _floor(args, kept=None, shell_check=None) -> bool:
    """Run --floor on the rows in --out (or on ``kept``, the rows of a run that wrote nothing) and print its block,
    then the commands that go further. Returns whether the floor was started on the rows (it then kept hashed
    counts in a temporary folder while it ran); False when it was refused before that."""
    progress = lambda msg: say("  floor: " + msg)                     # noqa: E731
    if args.out is None:
        if not kept:
            say("--floor: no Claude Code tool call with a result was read, nothing to run.")
            return False
        say()
        res = floor_check.run_floor(rows=kept, max_rows=args.floor_rows, progress=progress)
        for line in floor_check.floor_lines(res, shell_check=shell_check):
            say(line)
        return res.get("status") == "done" or bool(res.get("floor_started"))
    rows = Path(args.out).expanduser() / summary.ROWS_NAME
    if not rows.is_file():
        say(f"--floor: no {summary.ROWS_NAME} in {args.out} (Claude Code rows are needed), nothing to run.")
        return False
    say()
    res = floor_check.run_floor(rows, max_rows=args.floor_rows, progress=progress)
    for line in floor_check.floor_lines(res, rerun=_rerun(args), shell_check=shell_check):
        say(line)
    if res.get("status") == "done":
        say()
        for line in floor_check.next_steps(rows):
            say(line)
    return res.get("status") == "done" or bool(res.get("floor_started"))


def _details(details, out=None):
    """Print the by-program block and, with ``out``, write it as details.txt there."""
    if not details:
        return
    say()
    for line in summary.details_lines(details):
        say(line)
    if out is not None:
        summary.write_details(out, details)


def _rows_arg(value):
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {value!r}") from None
    if n < 0:
        raise argparse.ArgumentTypeError(f"must be 0 or more (0 = every row), not {n}")
    return n


def main(argv=None):
    try:
        faulthandler.enable()            # a crash in a long run prints where it was
    except Exception:                    # no usable stderr (pythonw, a closed or captured stream)
        pass
    p = argparse.ArgumentParser(prog="agent-logs", description=DESCRIPTION, epilog=EPILOG,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--claude-root", default=None,
                   help="the folder that holds Claude Code's projects/ (usually ~/.claude; when neither root is given, "
                        "~/.claude is used if it holds projects/). For logs kept elsewhere, an export or a data set, "
                        "the folder whose subfolders hold the session .jsonl files")
    p.add_argument("--codex-root", default=None, help="optional: ~/.codex, a Codex sessions folder, or a mirror with current/")
    p.add_argument("--out", default=None, help="the folder to write the rows, the pin and the summary into; without "
                                               "it nothing is kept (created if needed; give it a folder of its own: "
                                               "files there that this tool wrote are replaced, or removed when this "
                                               "run does not write them; a file under one of this tool's output "
                                               "names that does not read as one it wrote stops the run before "
                                               "anything is written)")
    p.add_argument("--details", action="store_true",
                   help="also print the shell calls by program, most failures first, and with --out write them as "
                        "details.txt: program and script names from your logs, for your own eyes, not for sharing")
    p.add_argument("--snapshot", default=None, help="reuse this pin instead of making a new one")
    p.add_argument("--summary-only", action="store_true",
                   help="read no log: print the what-failed summary of the rows already in --out and rewrite "
                        "summary.txt and summary.json there (with --floor, also run the floor on those rows)")
    p.add_argument("--floor", action="store_true",
                   help="after labelling, run the lexical floor on each call's own text (call_text), whole sessions "
                        "held out, beside what the tool's name alone predicts; needs the lexical-floor tool, version "
                        "0.4.0 or later (it needs numpy): without it the command stops before reading any log and says "
                        "how to install it")
    p.add_argument("--floor-rows", type=_rows_arg, default=floor_check.DEFAULT_ROWS, metavar="N",
                   help="the floor reads every row up to N; above N, whole sessions drawn at random (seed 0) until N "
                        "is reached, with a warning (0 = every row; default %(default)s). Its time grows with the "
                        "rows, and the floor fits many models (it chooses each fold's penalty on inner folds): try a "
                        "small N first")
    derive_labels.add_label_options(p, tail_default=TAIL_DEFAULT, call_default=CALL_DEFAULT,
                                    tail_note="; earlier versions used 4096, which also cut call_text")
    args = p.parse_args(argv)
    for flag, value in (("--claude-root", args.claude_root), ("--codex-root", args.codex_root),
                        ("--out", args.out), ("--snapshot", args.snapshot)):
        if value is not None and not value.strip():      # as bash gives for an unset variable: --claude-root "$LOGS"
            p.error(f"{flag} was given an empty name: name the folder or file, or leave the option out")
    if args.out is None:
        if args.summary_only:
            p.error("--summary-only reads the rows a run has written: name that folder with --out")
        if args.write_texts:
            p.error("--write-texts writes texts.jsonl: name a folder with --out")
    if args.summary_only and args.check:
        p.error("--check judges a run that labels: --summary-only labels nothing, so there is nothing for it to pass")
    if args.summary_only:
        out = Path(args.out).expanduser()
        try:
            derive_labels.check_out_folder(out, summary.SUMMARY_FILES + (summary.DETAILS_FILE,))   # the rows are read
            s = summary.summarize_out(out)
            summary.write_summary(out, s)
            details = summary.details_out(out) if args.details and (out / summary.ROWS_NAME).is_file() else None
        except (OSError, ValueError) as e:
            say(f"error: {e}", file=sys.stderr)
            return 2
        _print_summary(s)
        if not args.details:
            remove_quietly(out / summary.DETAILS_FILE)
        _details(details, out)
        if args.floor:
            _floor(args, shell_check=_shell_verdict(s))
        return 0
    try:
        options = derive_labels.options_from_args(args)      # a bad value stops the run before a line is printed
    except ValueError as e:
        say(f"error: {e}", file=sys.stderr)
        return 2
    default_root = None
    if not args.claude_root and not args.codex_root:
        default_root = default_claude_root()
        if default_root is None:
            p.error("give --claude-root (usually ~/.claude), --codex-root, or both; with neither, ~/.claude is used, "
                    "but it holds no projects/ folder")
        args.claude_root = str(default_root)
    if args.floor:                       # before the pin and the parse, which can take minutes
        _module, error = floor_check.import_floor()
        if error:
            lines = floor_check.install_lines(error=error)
            say(f"error: {lines[0]} No log was read.", file=sys.stderr)
            for line in lines[1:]:
                say(line, file=sys.stderr)
            return 2
    if default_root is not None:             # named as ~/.claude, never by its full path: this line gets screenshotted
        say("No --claude-root or --codex-root given: reading the Claude Code logs in ~/.claude (the default).")
        if (home_folder() / ".codex").is_dir():
            say("Codex rollouts under ~/.codex are not read: to add them, name both roots "
                "(--claude-root ~/.claude --codex-root ~/.codex).")
    elif not args.claude_root:               # then --codex-root was given, and it does not add to a default
        say("Only --codex-root was given: no Claude Code logs are read. To read both, name --claude-root too "
            "(usually ~/.claude).")
    t0 = time.time()
    if args.out is None:
        try:
            got = read_my_logs(claude_root=args.claude_root, codex_root=args.codex_root, snapshot=args.snapshot,
                               log=say, keep_rows=args.floor, **options)
        except (OSError, ValueError) as e:
            say(f"error: {e}", file=sys.stderr)
            return 2
        cards = got["cards"]
        say()
        for line in derive_labels.summary_lines(cards, None, sizes=False, written=False):
            say(line)
        if _zstd_skipped(cards):
            say("Note: zstd-compressed Codex rollouts were skipped: reading them needs the zstandard package.")
        if cards:
            say()
            _print_summary(got["summary"])
        if args.details:
            _details(got["details"])
        started = _floor(args, got["rows"], _shell_verdict(got["summary"])) if args.floor else False
        say()
        say(f"Took {_duration(time.time() - t0)} in all. Nothing was written: your logs were only read."
            + (" (The floor kept hashed counts, no text, in a temporary folder while it ran.)" if started else ""))
        say("To keep one labelled row per tool call (for a model of your own), run again with --out DIR.")
    else:
        try:
            cards = label_my_logs(args.out, claude_root=args.claude_root, codex_root=args.codex_root,
                                  snapshot=args.snapshot, log=say, **options)
        except (OSError, ValueError) as e:
            say(f"error: {e}", file=sys.stderr)
            return 2
        out = Path(args.out).expanduser()
        details = None
        if args.details and (out / summary.ROWS_NAME).is_file():
            details = summary.details_out(out)
            summary.write_details(out, details)
        say()
        for line in derive_labels.summary_lines(cards, out, sizes=False):
            say(line)
        if _zstd_skipped(cards):
            say("Note: zstd-compressed Codex rollouts were skipped: reading them needs the zstandard package.")
        say()
        for line in written_lines(out):
            say(line)
        js = out / summary.SUMMARY_FILES[1]
        printed = json.loads(js.read_text(encoding="utf-8")) if cards and js.is_file() else None
        if printed:
            say()
            _print_summary(printed)
        if details:
            say()
            for line in summary.details_lines(details):
                say(line)
        if args.floor:
            _floor(args, shell_check=_shell_verdict(printed))
        say()
        say(f"Took {_duration(time.time() - t0)} in all.")
        say("Privacy: " + derive_labels.PRIVACY_NOTE + " summary.txt and summary.json hold counts only"
            + ("; details.txt names your programs." if details else "."))
    if args.check:
        reasons = derive_labels.check_failures(cards)
        if reasons:
            say("--check failed: " + "; ".join(reasons) + ".")
            return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
