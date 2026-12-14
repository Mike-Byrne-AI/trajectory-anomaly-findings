"""Derive a label for every tool call (did it return an error?) and every Codex turn (was it aborted?), with the
text cut so that nothing after the decision point is visible.

Labels and cuts come from log metadata and the event -> byte-span map, never from reading a result's text into
an input.

Failed tool calls (is_error), from Claude Code logs. One row per tool call that has a result. The label is the
result's own ``is_error`` flag. Claude Code sets that flag for more than failed commands: a call blocked by a
permission rule or a hook, a call the user rejected, and an interrupted call are flagged too, so read the label
as "the call did not do what was asked", not "the command exited non-zero". The row's text is the rendered
session up to and INCLUDING the call's own line (``prefix_end_byte`` is the end of its byte span); the result
and everything after it are excluded. Results of EARLIER calls are in the text, as they should be.

One subtlety: calls the agent issued together in one message (parallel calls) are logged one after another,
each followed by its result, so a later sibling's text holds an earlier sibling's result, which the agent had
not seen when it issued both. ``sibling_results_in_prefix`` counts them per row; drop or split on it if that
matters to you.

Aborted turns, from Codex rollouts. One row per turn that ended, completed or aborted (turns still open at the
end of a file are skipped and counted; an abort whose turn never started in that file is counted, never made a
row). The label is "the turn ended in an abort" (the user interrupted it). ``prefix_end_byte`` is the end of the
turn's opening user and developer text: the history plus the request, the same cut for both classes. The request
is the run of those messages right after the turn start that belong to this turn; it stops at a message carrying
another turn's id and at an interrupt notice (a ``<turn_aborted>`` message, which would give the label away). Two other
cuts are carried: ``cut_turn_start_byte`` (before the request) and, under ``label_side``, ``cut_terminator_byte``
(just before the turn's last record). The terminator cut sees the whole turn, so "a final assistant message is
present" nearly gives the label away for completed turns; it is there for comparison only. Rows are grouped by
ROOT thread (sub-agent rollouts under the thread that started them).

Row fields. ``label`` is the target. Every other top-level field is known at the cut, so none of them reads the
label: ``task``, ``transcript`` (the log's path relative to its root), ids, ``source``, ``project_folder``,
``project_class``, ``event_idx``, ``prefix_end_byte``, ``prefix_len_events``, ``tool_name``, ``arg_kind``,
``turn_origin_kind`` (what started the user turn the call sits in), ``sibling_results_in_prefix``,
``prefix_marker_hits`` (error-marker strings found inside the prefix, by where they sit), ``timestamp`` (the
call's), ``shell`` (for a Bash or PowerShell call, whose exit status the call reports, read from its own command
line by ``agent_logs.shell_status``: whether all, some or none of its commands can fail the call, why not, and the
program it runs; None for any other tool), and, when asked for, ``prefix_tail`` (the end of the prefix, ``--prefix-tail-bytes``) and ``call_text``
(the call's own line, the text a floor over the call alone reads, cut at ``--call-text-bytes``, which follows
``--prefix-tail-bytes`` here unless given). The ids, ``transcript`` and ``project_folder`` are for grouping rows,
not model features: a model can memorise sessions by them. Everything under ``label_side`` reads the call's result
or the whole session and must NOT be used as an input: ``result_class`` IS the label, ``result_first_line_class`` and
``planted`` read the result's first line (``exit_code`` is its number), ``permission_decision`` sits on the record that carries the result,
``no_match_substratum`` reads the result, ``result_idx`` / ``result_timestamp`` locate it, and
``session_n_events`` / ``session_n_bytes`` count the whole session. For turn rows, ``label_side`` holds the
terminator, the turn's length, ``has_final_assistant_text`` and the session sizes.

Checks.

* The cut check, on every tool-call row: the call's result must start at or after the cut, and every error
  marker string (``Exit code N``, ``<tool_use_error>``, ``is_error``) found before the cut is located: in an
  earlier call's result (normal), in other content (for example a user typing "it said Exit code 7"), or in a
  frame tag or outside any event, which cannot happen by construction and would mean a rendering bug. A marker
  that lies wholly inside a tool's NAME in its frame tag (a tool called ``mcp__lint__report_is_error``) is its own
  class, ``tool_name``, and is not a rendering bug. The default ``lenient`` reading passes when no result starts
  before its cut and no marker sits in a frame tag; ``strict`` also fails on any marker in non-result content or
  in a tool name, which real logs nearly always have.
* The planted control, on main-session tool-call rows: a small logistic fitted in session-grouped folds on three
  markers copied from each call's OWN result (the first line starts ``Exit code N``; the first line holds
  ``<tool_use_error>``; the first line is empty). A pipeline that misaligned rows, labels, groups or folds could
  not recover a signal planted on purpose. Not every failed call carries such a marker (permission denials and
  rejections usually do not), so even a perfect yes-or-no reader of the first two, the failure markers, reaches only
  ``ceiling = 0.5 * (1 + recall - false_positive_rate)``, where recall is the share of failed calls with one
  of those two markers. The default rule passes when the control reaches 0.98 of that ceiling, or comes within two standard
  errors of it (Hanley-McNeil, so a small set of logs is not failed by chance; on tens of thousands of rows the
  0.98 bar is the stricter one), and the markers appear on at most 0.001 of successful calls. A held-out row is
  scored by its markers weighted with the weights fitted on the other folds, so a row with no marker scores 0 in
  every fold and the rows of all folds can be ranked together. (Until 2026-11-30 the fitted probability was
  ranked. It carries each fold's own level, and a fold that holds more of the failed calls without a marker
  trains on fewer of them and so sets that level lower: the control then landed under its ceiling on a pipeline
  whose rows line up.) The ceiling counts the two failure markers only, so the third marker can lift the control
  above it. A marker that the training folds never hold gets no weight, and a held-out call that carries only
  that marker then ties with the calls that carry none. A misaligned pipeline lands near 0.5. When too few failed
  calls carry a marker, the AUROC needed falls to within
  two standard errors of 0.5 (the Hanley-McNeil error of an AUROC of 0.5 at these counts), where a misaligned
  pipeline could pass by chance: the control is then ``uninformative``, which is not a pass. On a small run
  (fewer than 100 failed calls with a marker, as with ``--limit`` on a few dozen sessions) a control that misses
  the bar by no more than the bar is below the ceiling is ``too few rows to judge``, also not a pass. Measured on
  one person's logs on 2026-11-30 (14,416 main-session rows, 182 failed calls, 76 sessions). Over twenty fold
  assignments the control read 0.9306 each time, on a ceiling of 0.9286; the fitted probability, ranked as it was
  until that day, read 0.914 to 0.924. On 400 random draws of 5 to 80 whole sessions, 217 of them small, a
  pipeline whose rows line up missed the bar in 2 small draws (1 of them reads too few rows to judge) and in no
  large one. With each out-of-fold score moved with a chance of one in four (the moved ones shuffled among their
  rows), 147 small draws did not pass, 53 read too few rows to judge and 17 passed, and all 183 large draws did
  not pass; with all of them moved, all 400 did not pass. Under the earlier ranking the same draws read: lined
  up, 22 missed the bar (16 small draws, 15 of which read too few rows to judge, and 6 large ones); a quarter
  moved, 5 small draws passed. So the new scoring raises fewer false alarms (2 draws against 22) and is the more
  lenient of the two on a small draw that is partly out of line: 17 such draws passed where 5 did.
  ``--se-allowance 0``, the ``fixed`` rule and runs with 100 marked failures or more never read too few rows.

Usage::

    python -m agent_logs.derive_labels --snapshot snapshot.json --claude-root ~/.claude --out-dir labels/
    python -m agent_logs.derive_labels --snapshot snapshot.json --config roots.json --out-dir labels/ --check

``agent-logs`` (``python -m agent_logs``, ``agent_logs.label``) pins and labels in one step; start there.
"""

import argparse
import bisect
import collections
import json
import math
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if not __package__:                      # run as a file, not with -m or as an installed command
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_logs.grouped_folds import fold_splits, grouped_kfold  # noqa: E402
from agent_logs import cc_events, codex_events, shell_status  # noqa: E402
from agent_logs.summary import DETAILS_FILE, SEVERAL_LOGS, SEVERAL_LOGS_MEANS, SUMMARY_FILES  # noqa: E402
from agent_logs.archive_snapshot import (PIN_STATS, SUBAGENT_KINDS, TWIN_SUBSTITUTIONS, atomic_write,  # noqa: E402
                                    count, load_archives_config, load_snapshot, manifest_sha256, partial_path, say,
                                    read_pinned, remove_quietly, replace_file, roots_config, sha256_file, snapshot_rows,
                                    CodecMissing)

TOOL_TASK = "tool_call_error"
TURN_TASK = "turn_aborted"
LABEL_KINDS = ("errors", "aborts")
MARKERS = {"exit_code": re.compile(rb"Exit code \d+"), "tool_use_error": re.compile(rb"<tool_use_error>"),
           "is_error": re.compile(rb"is_error")}
HIT_CLASSES = ("prior_result", "other", "frame", "tool_name")
SOURCES = ("main", "subagent")
_EXIT_FIRST = re.compile(r"^\s*Exit code (\d+)")
_CD_PREFIX = re.compile(r"""^\s*cd\s+(?:"[^"]*"|'[^']*'|\S+)\s*(?:&&|;)\s*""")
_HEAD_TOKEN = re.compile(r"^\s*(?:[A-Za-z]:)?(?:\S*[\\/])?([^\s|;&<>()]+)")
_NOMATCH_HEADS = frozenset({"grep", "egrep", "fgrep", "rg", "ls", "find", "findstr", "dir", "select-string", "get-childitem"})
_NOMATCH_TOOLS = ("Bash", "PowerShell")
TOOL_FILES = ("agent_logs/archive_snapshot.py", "agent_logs/cc_events.py", "agent_logs/codex_events.py", "agent_logs/derive_labels.py")
PRIVACY_NOTE = ("These outputs hold your project-folder names, which encode your paths and user name, and the rows "
                "and texts hold text from your sessions. Do not share them as they are.")
CEILING_NOTE = ("The planted control learns markers copied from each call's own result. Only the failed calls that "
                "carry a marker can be found that way, so even a perfect yes-or-no reader of the two failure markers "
                "(a first line that starts Exit code N or holds <tool_use_error>) reaches only the ceiling, 0.5 x (1 + share of failed calls with a marker - share of successful calls with one), not 1. "
                "(A third marker, an empty first line, is not counted in the ceiling; it can lift the control "
                "above it.)")


# ---------------------------------------------------------------- label-side helpers (they read the result)


def first_line(text: str) -> str:
    return text.split("\n", 1)[0] if text else ""


def first_line_class(text: str) -> str:
    if not text or not text.strip():
        return "empty"
    fl = first_line(text)
    if _EXIT_FIRST.match(fl):
        return "exit_code"
    if "<tool_use_error>" in fl:
        return "tool_use_error"
    return "other"


def exit_code(text: str):
    """The N of a result whose first line starts ``Exit code N``, else None."""
    m = _EXIT_FIRST.match(first_line(text or ""))
    return int(m.group(1)) if m else None


def planted_features(text: str):
    fl = first_line(text or "")
    return [1.0 if _EXIT_FIRST.match(fl) else 0.0, 1.0 if "<tool_use_error>" in fl else 0.0,
            1.0 if not fl.strip() else 0.0]


def command_head(command: str) -> str:
    """Lower-cased first word of a shell command, after one leading ``cd <path> &&`` (or ``;``) and any folder."""
    if not command:
        return ""
    rest = _CD_PREFIX.sub("", command, count=1)
    m = _HEAD_TOKEN.match(rest)
    return m.group(1).lower() if m else ""


def no_match_substratum(tool_name, command, result_text) -> bool:
    """A standalone search/listing command with a first line of ``Exit code 1``, a possible no-match result.

    Leave out command chains, pipelines and redirections: the status could come from something other than the
    search. PowerShell is not parsed by the Bash reader, so accept only lines without its shell metacharacters.
    Reads the result, so it is for splitting results, never an input.
    """
    if tool_name not in _NOMATCH_TOOLS or not command:
        return False
    m = _EXIT_FIRST.match(first_line(result_text or ""))
    if not m or m.group(1) != "1" or command_head(command) not in _NOMATCH_HEADS:
        return False
    if tool_name == "Bash":
        return shell_status.is_standalone_command(command)
    return not re.search(r"[;&|\r\n(){}<>`]", command)


# ---------------------------------------------------------------- span-map helpers


def _tag(e) -> str:
    if e.kind == "text":
        return (cc_events.BLOCK_CLAUDE if e.role == "assistant" else cc_events.BLOCK_USER) + " "
    if e.kind == "tool_use":
        return f"[tool_use:{e.tool_name}] "
    return f"[tool_result:{e.tool_name}] "


def event_content(se, idx: int) -> str:
    e = se.events[idx]
    return se.lines[idx][len(_tag(e)):] if e.rendered else ""


def tool_input(se, idx: int):
    try:
        return json.loads(event_content(se, idx))
    except ValueError:
        return None


def command_of(se, idx: int):
    inp = tool_input(se, idx)
    return inp.get("command") if isinstance(inp, dict) and isinstance(inp.get("command"), str) else None


def _tool_name_span(se, i):
    """(start, end) bytes of the tool name inside event ``i``'s frame tag, or None for an event without one."""
    e = se.events[i]
    if e.kind not in ("tool_use", "tool_result") or not e.tool_name:
        return None
    start = se.spans[i][0] + len(f"[{e.kind}:".encode("utf-8"))
    return start, start + len(e.tool_name.encode("utf-8"))


def marker_hits(se, rendered_bytes=None):
    """Sorted (pos, marker, host_idx, hit_class) for every error-marker hit in the rendered text.

    A hit inside a frame tag is ``tool_name`` when it lies wholly inside the tool's name (a tool called
    ``mcp__lint__report_is_error``), else ``frame``; a hit outside any event is ``frame`` too."""
    rb = se.rendered_bytes() if rendered_bytes is None else rendered_bytes
    rendered = [i for i, e in enumerate(se.events) if e.rendered]
    starts = [se.spans[i][0] for i in rendered]
    content_start = {i: se.spans[i][0] + len(_tag(se.events[i]).encode("utf-8")) for i in rendered}
    hits = []
    for name, rx in MARKERS.items():
        for m in rx.finditer(rb):
            pos = m.start()
            j = bisect.bisect_right(starts, pos) - 1
            host = rendered[j] if j >= 0 else None
            if host is None or pos < content_start[host]:
                span = _tool_name_span(se, host) if host is not None else None
                cls = "tool_name" if span and span[0] <= pos and m.end() <= span[1] else "frame"
            elif se.events[host].kind == "tool_result":
                cls = "prior_result"
            else:
                cls = "other"
            hits.append((pos, name, host, cls))
    hits.sort()
    return hits


def _cumulative(hits):
    keys = [f"{n}:{c}" for n in MARKERS for c in HIT_CLASSES]
    cum = {k: [0] for k in keys}
    for _pos, name, _host, cls in hits:
        for k in keys:
            cum[k].append(cum[k][-1] + (1 if k == f"{name}:{cls}" else 0))
    return cum


def _tail(rb: bytes, end: int, tail_bytes: int):
    """(start byte, text) of the last ``tail_bytes`` bytes before ``end``, moved forward to a character boundary."""
    start = max(0, end - tail_bytes)
    while start < end and (rb[start] & 0xC0) == 0x80:
        start += 1
    return start, rb[start:end].decode("utf-8")


def _head(rb: bytes, start: int, end: int, n: int) -> str:
    """The first ``n`` bytes of ``rb[start:end]``, cut back to a character boundary."""
    stop = min(end, start + n)
    while start < stop < end and (rb[stop] & 0xC0) == 0x80:
        stop -= 1
    return rb[start:stop].decode("utf-8")


def prefix_text(text, row, tail_bytes=None) -> str:
    """The text a model may see for ``row``: the transcript's rendered text cut at ``row["prefix_end_byte"]``.

    ``text`` is the transcript's whole rendered text (str or UTF-8 bytes, as in ``texts.jsonl`` or
    ``SessionEvents.rendered``). ``tail_bytes`` keeps only the end of the prefix, moved to a character boundary.
    """
    rb = text.encode("utf-8") if isinstance(text, str) else bytes(text)
    end = int(row["prefix_end_byte"])
    if end > len(rb):
        raise ValueError(f"prefix_end_byte {end} is past the end of this text ({len(rb)} bytes): wrong transcript?")
    if tail_bytes:
        return _tail(rb, end, int(tail_bytes))[1]
    return rb[:end].decode("utf-8")


# ---------------------------------------------------------------- failed tool calls


def tool_call_rows(se, *, group_id, source, transcript=None, tail_bytes=0, call_bytes=None) -> tuple:
    """Labelled rows for one Claude Code transcript (main or sub-agent). Returns (rows, counters).

    ``tail_bytes`` > 0 adds ``prefix_tail``: the last bytes of the row's prefix text (and ``prefix_tail_start_byte``).
    ``call_bytes`` > 0 adds ``call_text``: the call's own line (its byte span), cut to its first ``call_bytes`` bytes;
    None (the default) cuts it at ``tail_bytes``, as before the two were separate.
    """
    call_bytes = tail_bytes if call_bytes is None else call_bytes
    cnt = collections.Counter()
    # a call answered by more than one result keeps the LAST one (the record's choice); such calls are counted
    res_of_use = {e.result_of_idx: e.idx for e in se.events if e.kind == "tool_result" and e.result_of_idx is not None}
    n_results = collections.Counter(e.result_of_idx for e in se.events
                                    if e.kind == "tool_result" and e.result_of_idx is not None)
    cnt["calls_with_several_results"] = sum(1 for v in n_results.values() if v > 1)
    use_message = {e.idx: e.message_id for e in se.events if e.kind == "tool_use"}
    rb = se.rendered_bytes()
    hits = marker_hits(se, rb)
    hit_pos = [h[0] for h in hits]
    cum = _cumulative(hits)
    n_bytes = len(rb)
    turn_origin = None
    results_seen = collections.Counter()      # message id -> results of that message's calls seen so far
    rows = []
    for e in se.events:
        if e.kind == "text" and e.role == "user":
            turn_origin = e.origin_kind or ("meta" if e.is_meta else "unlabeled")
        if e.kind == "tool_result" and e.result_of_idx is not None:
            mid = use_message.get(e.result_of_idx)
            if mid:
                results_seen[mid] += 1
        if e.kind != "tool_use":
            continue
        cnt["calls"] += 1
        r_idx = res_of_use.get(e.idx)
        if r_idx is None:
            cnt["dangling_skipped"] += 1
            continue
        r = se.events[r_idx]
        prefix_end = se.spans[e.idx][1]
        if se.spans[r_idx][0] < prefix_end:
            cnt["result_overlaps_prefix"] += 1
        k = bisect.bisect_left(hit_pos, prefix_end)
        marker_counts = {key: col[k] for key, col in cum.items() if col[k]}
        siblings = results_seen[e.message_id] if e.message_id else 0
        cnt["rows_with_sibling_results"] += siblings > 0
        rtext = event_content(se, r_idx)
        label = r.is_error is True
        cnt["positives"] += label
        row = {
            "task": TOOL_TASK, "transcript": transcript, "session_id": se.session_id if source == "main" else None,
            "group_id": group_id, "parent_id": se.parent_id, "agent_id": se.agent_id, "source": source,
            "project_folder": se.project_folder, "project_class": se.project_class,
            "event_idx": e.idx, "label": label, "prefix_end_byte": prefix_end, "prefix_len_events": e.idx + 1,
            "tool_name": e.tool_name, "arg_kind": e.arg_kind, "turn_origin_kind": turn_origin,
            "sibling_results_in_prefix": siblings, "prefix_marker_hits": marker_counts, "timestamp": e.timestamp,
            "shell": shell_status.shell_field(
                e.tool_name, tool_input(se, e.idx) if e.tool_name in shell_status.SHELL_TOOLS else None),
            "label_side": {
                "result_idx": r_idx, "result_class": r.result_class, "result_first_line_class": first_line_class(rtext),
                "exit_code": exit_code(rtext),
                "planted": planted_features(rtext), "permission_decision": r.permission_decision,
                "no_match_substratum": no_match_substratum(e.tool_name, command_of(se, e.idx), rtext),
                "result_timestamp": r.timestamp, "session_n_events": len(se.events), "session_n_bytes": n_bytes,
            },
        }
        if tail_bytes:
            row["prefix_tail_start_byte"], row["prefix_tail"] = _tail(rb, prefix_end, tail_bytes)
        if call_bytes:
            row["call_text"] = _head(rb, se.spans[e.idx][0], prefix_end, call_bytes)
        rows.append(row)
    return rows, cnt


def _quantiles(xs, qs=(0.0, 0.25, 0.5, 0.75, 0.9, 1.0)):
    if not xs:
        return None
    s = sorted(xs)
    return {str(q): s[min(len(s) - 1, int(q * (len(s) - 1)))] for q in qs}


def _failure(row, exc):
    return {"transcript": row.get("rel_path"), "error": f"{type(exc).__name__}: {str(exc)[:300]}"}


def _read_records(cfg, manifest, row):
    """(records, number of bad lines) of a snapshot row, read exactly as pinned. Raises if it cannot be read so."""
    bad = []
    return list(read_pinned(cfg, manifest, row, bad_lines=bad)), len(bad)


def _read_then_parse(card, cfg, manifest, row, parse, rollout=False):
    """``parse(records, n_bad)``'s result, or None after recording the failure on ``card``: a file that cannot be
    read as pinned goes to ``files_failed``, one that was read but failed to parse to ``files_failed_to_parse``.
    A compressed file whose data ended early or was damaged when it was pinned is read as far as
    ``archive_snapshot.iter_content`` reads such a file, and counted (``compressed_files_cut_or_damaged``): what
    it does not yield is in no row, and what it yields from after a damaged byte can be wrong. A Codex rollout
    (``rollout``) that is a zstd file and cannot be read because the zstandard package is missing now is counted
    with the zstd rollouts the pin could not read (``rollouts_unreadable_without_zstandard``), not as a file
    that changed; a Claude Code log in that state goes to ``files_failed``."""
    try:
        recs, n_bad = _read_records(cfg, manifest, row)
    except Exception as e:              # one bad file must not stop the run: record it and go on
        if rollout and isinstance(e, CodecMissing):         # the package that reads the rollout is missing
            card.c["rollouts_unreadable_without_zstandard"] += 1
        else:
            card.fail(row, e)
        return None
    if row.get("content_truncated"):
        card.c["compressed_files_cut_or_damaged"] += 1
    try:
        return parse(recs, n_bad)
    except Exception as e:
        card.fail_parse(row, e)
        return None


class ToolCallCard:
    """Counts for a failed-tool-call derivation: everything parsed, before and after the optional filter."""

    def __init__(self):
        self.c = collections.Counter()
        self.dropped = collections.Counter()
        self.items_dropped = collections.Counter()
        self.blocks_dropped = collections.Counter()
        self.failed_parse = []
        self.by_folder = collections.defaultdict(collections.Counter)
        self.by_class = collections.defaultdict(collections.Counter)
        self.by_tool = collections.defaultdict(collections.Counter)
        self.by_tool_all = collections.defaultdict(collections.Counter)
        self.first_line = collections.Counter()
        self.origin = collections.Counter()
        self.permission = collections.Counter()
        self.pos_per_session = []
        self.plen = {"pos_events": [], "neg_events": [], "pos_bytes": [], "neg_bytes": []}
        self.markers = collections.Counter()
        self.emitted = collections.Counter()
        self.failed = []

    def fail(self, row, exc):
        self.failed.append(_failure(row, exc))

    def fail_parse(self, row, exc):
        self.failed_parse.append(_failure(row, exc))

    def add_transcript(self, se, source):
        st = se.stats
        self.c[f"{source}_files_parsed"] += 1
        self.c["records_total"] += st["n_records"]
        self.c["bad_lines"] += st["bad_lines"]
        self.c["malformed_records"] += st.get("malformed_records", 0)
        for k, v in st.get("unknown_block_types", {}).items():
            self.blocks_dropped[k] += v
        self.c["sidechain_dropped"] += st["sidechain_dropped"]
        self.c["thinking_dropped"] += st["thinking_dropped"]
        self.c["orphan_results"] += st["orphan_results"]
        self.c["dangling_tool_uses"] += st["dangling_tool_uses"]
        self.c["surrogates_replaced"] += st.get("surrogates_replaced", 0)
        for k, v in st["dropped_by_type"].items():
            self.dropped[k] += v
        for k, v in st.get("result_items_dropped", {}).items():
            self.items_dropped[k] += v
        for k, v in st["origin_kinds"].items():
            self.origin[f"session_user_origin:{k}"] += v

    def add_rows(self, rows, cnt, source, emitted: bool):
        self.c[f"{source}_calls"] += cnt["calls"]
        self.c[f"{source}_rows_all"] += len(rows)
        self.c[f"{source}_positives_all"] += cnt["positives"]
        self.c[f"{source}_dangling_skipped"] += cnt["dangling_skipped"]
        self.c["result_overlaps_prefix"] += cnt["result_overlaps_prefix"]
        self.c[f"{source}_rows_with_sibling_results"] += cnt["rows_with_sibling_results"]
        self.c[f"{source}_calls_with_several_results"] += cnt["calls_with_several_results"]
        if rows:
            folder = rows[0]["project_folder"]
            cls = rows[0]["project_class"]
            self.by_folder[folder][f"{source}_rows"] += len(rows)
            self.by_folder[folder][f"{source}_positives"] += cnt["positives"]
            self.by_folder[folder]["class"] = cls
            self.by_class[cls][f"{source}_rows"] += len(rows)
            self.by_class[cls][f"{source}_positives"] += cnt["positives"]
        if source == "main":
            self.pos_per_session.append(cnt["positives"])
            self.c["main_sessions_with_positive"] += cnt["positives"] > 0
            if rows:
                self.c["main_sessions_with_calls"] += 1
                self.by_class[rows[0]["project_class"]]["main_sessions_with_calls"] += 1
                self.by_class[rows[0]["project_class"]]["main_sessions_with_positive"] += cnt["positives"] > 0
        if not emitted:
            return
        self.emitted[f"{source}_rows"] += len(rows)
        self.emitted[f"{source}_positives"] += cnt["positives"]
        for r in rows:
            lab = "pos" if r["label"] else "neg"
            ls = r["label_side"]
            self.by_tool_all[r["tool_name"]][lab] += 1
            if source == "main":
                self.by_tool[r["tool_name"]][lab] += 1
                self.first_line[f"{lab}:{ls['result_first_line_class']}"] += 1
                self.origin[f"{lab}:{r['turn_origin_kind']}"] += 1
                if ls["permission_decision"]:
                    self.permission[f"{lab}:{ls['permission_decision']}"] += 1
                self.c[f"{lab}_no_match_substratum"] += ls["no_match_substratum"]
                self.plen[f"{lab}_events"].append(r["prefix_len_events"])
                self.plen[f"{lab}_bytes"].append(r["prefix_end_byte"])
            for key, n in r["prefix_marker_hits"].items():
                self.markers[f"{source}:{key}:hits"] += n
                self.markers[f"{source}:{key}:rows"] += 1

    def to_dict(self):
        pps = sorted(self.pos_per_session, reverse=True)
        total_pos = sum(pps)
        return {
            "counts": dict(self.c), "dropped_by_type": dict(self.dropped),
            "result_items_dropped": dict(self.items_dropped), "message_blocks_dropped": dict(self.blocks_dropped),
            "emitted": dict(self.emitted),
            "files_failed": list(self.failed), "files_failed_to_parse": list(self.failed_parse),
            "top_session_positive_share": (pps[0] / total_pos) if total_pos else None,
            "positives_per_session_quantiles": _quantiles([p for p in pps if p > 0]),
            "by_project_class": {k: dict(v) for k, v in sorted(self.by_class.items())},
            "by_project_folder": {k: dict(v) for k, v in sorted(self.by_folder.items())},
            "by_tool_name_main_emitted": {k: dict(v) for k, v in sorted(self.by_tool.items(), key=lambda kv: -sum(kv[1].values()))},
            "by_tool_name_main_and_subagent_emitted": {
                k: dict(v) for k, v in sorted(self.by_tool_all.items(), key=lambda kv: -sum(kv[1].values()))},
            "result_first_line_class_main_emitted": dict(self.first_line),
            "turn_origin_kind_main_emitted": dict(self.origin),
            "permission_decision_main_emitted": dict(self.permission),
            "prefix_len_quantiles_main_emitted": {k: _quantiles(v) for k, v in self.plen.items()},
            "prefix_marker_hits_emitted": dict(self.markers),
        }


# ---------------------------------------------------------------- aborted turns


def turn_rows(se, *, transcript=None, tail_bytes=0) -> tuple:
    """Labelled rows for one Codex rollout: one per ended turn. ``group_id`` is filled in later (root thread).

    The request (what ``prefix_end_byte`` closes) is the run of user and developer messages right after the turn
    start that belong to THIS turn: it stops at the first message that carries another turn's id (a later turn's
    request can be logged before this turn's abort), at an interrupt notice (``codex_events.is_interrupt_notice``:
    it says the turn was aborted, so it is never part of the request), and at any other event. Both stops are
    counted (``request_stopped_at_another_turn``, ``request_stopped_at_interrupt_notice``)."""
    cnt = collections.Counter()
    term_of_start = {}
    for e in se.events:
        if e.kind in ("turn_end", "abort"):
            if e.turn_start_idx is None:
                cnt["aborts_untied" if e.kind == "abort" else "ends_untied"] += 1
            else:
                term_of_start.setdefault(e.turn_start_idx, e.idx)
    rb = se.rendered_bytes()
    n_bytes = len(rb)
    rows = []
    for s in se.events:
        if s.kind != "turn_start":
            continue
        cnt["turns"] += 1
        t_idx = term_of_start.get(s.idx)
        if t_idx is None:
            cnt["open_turns_skipped"] += 1
            continue
        t = se.events[t_idx]
        members = se.events[s.idx + 1:t_idx]
        j = s.idx
        for e in members:
            if e.kind != "text" or e.role != "user":
                break
            if e.turn_id is not None and s.turn_id is not None and e.turn_id != s.turn_id:
                cnt["request_stopped_at_another_turn"] += 1
                break
            if codex_events.is_interrupt_notice(event_content(se, e.idx)):
                cnt["request_stopped_at_interrupt_notice"] += 1
                break
            j = e.idx
        rendered_members = [e for e in members if e.rendered]
        label = t.kind == "abort"
        cnt["positives"] += label
        prompt_end = se.spans[j][1] if j != s.idx else se.spans[s.idx][0]
        row = {
            "task": TURN_TASK, "transcript": transcript, "session_id": se.session_id, "group_id": None,
            "root_known": None, "parent_id": se.parent_id, "agent_id": se.agent_id, "source": se.source,
            "turn_idx": s.idx, "turn_id": s.turn_id, "label": label, "trigger": s.origin_kind,
            "prefix_end_byte": prompt_end, "prefix_len_events": j + 1,
            "cut_turn_start_byte": se.spans[s.idx][0], "cut_turn_start_event": s.idx + 1,
            "timestamp": s.timestamp,
            "label_side": {
                "terminator_idx": t_idx, "terminator_kind": t.kind, "reason": t.origin_kind if label else None,
                "cut_terminator_byte": se.spans[t_idx][0], "cut_terminator_event": t_idx,
                "turn_n_events": len(members), "turn_n_tool_calls": sum(1 for e in members if e.kind == "tool_use"),
                "turn_n_bytes": se.spans[t_idx][0] - se.spans[s.idx][0],
                "has_final_assistant_text": bool(rendered_members) and rendered_members[-1].kind == "text"
                and rendered_members[-1].role == "assistant",
                "session_n_events": len(se.events), "session_n_bytes": n_bytes,
            },
        }
        if tail_bytes:
            row["prefix_tail_start_byte"], row["prefix_tail"] = _tail(rb, prompt_end, tail_bytes)
        rows.append(row)
    return rows, cnt


def resolve_roots(parent_of: dict):
    """thread -> (root, root_known). Follows parent links across the snapshot; an unknown parent is a root too."""
    out = {}
    for tid in parent_of:
        seen, cur = set(), tid
        while cur in parent_of and parent_of[cur] and cur not in seen:
            seen.add(cur)
            cur = parent_of[cur]
        out[tid] = (cur, cur in parent_of)
    return out


class TurnCard:
    """Counts for an aborted-turn derivation."""

    def __init__(self):
        self.c = collections.Counter()
        self.meta = collections.defaultdict(collections.Counter)
        self.dropped = collections.Counter()
        self.trig = collections.Counter()
        self.reasons = collections.Counter()
        self.emitted = collections.Counter()
        self.tlen = collections.defaultdict(list)
        self.final = collections.Counter()
        self.prompt_cut_eq_start = collections.Counter()
        self.items_dropped = collections.Counter()
        self.failed = []
        self.failed_parse = []

    def fail(self, row, exc):
        self.failed.append(_failure(row, exc))

    def fail_parse(self, row, exc):
        self.failed_parse.append(_failure(row, exc))

    def add_rollout(self, se):
        st = se.stats
        self.c["rollouts_parsed"] += 1
        self.c[f"source_{se.source}"] += 1
        self.c["records_total"] += st["n_records"]
        self.c["bad_lines"] += st["bad_lines"]
        self.c["malformed_records"] += st.get("malformed_records", 0)
        self.c["interrupt_notices"] += st.get("interrupt_notices", 0)
        for key in ("result_items_dropped", "message_items_dropped"):
            for k, v in st.get(key, {}).items():
                self.items_dropped[f"{key.split('_')[0]}:{k}"] += v
        self.c["reasoning_dropped"] += st["thinking_dropped"]
        self.c["orphan_results"] += st["orphan_results"]
        self.c["dangling_tool_uses"] += st["dangling_tool_uses"]
        self.c["later_session_meta_ignored"] += st.get("later_session_meta", 0)
        self.c["surrogates_replaced"] += st.get("surrogates_replaced", 0)
        for k in ("source_kind", "thread_source", "originator"):
            self.meta[k][str(st["meta"].get(k))] += 1
        for k, v in st["dropped_by_type"].items():
            self.dropped[k] += v
        for k, v in st["abort_reasons"].items():
            self.reasons[k] += v

    def add_rows(self, rows, cnt, emitted):
        self.c["turns_total"] += cnt["turns"]
        self.c["open_turns_skipped"] += cnt["open_turns_skipped"]
        self.c["aborts_untied"] += cnt["aborts_untied"]
        self.c["request_stopped_at_another_turn"] += cnt["request_stopped_at_another_turn"]
        self.c["request_stopped_at_interrupt_notice"] += cnt["request_stopped_at_interrupt_notice"]
        self.c["positives_all"] += cnt["positives"]
        self.c["rows_all"] += len(rows)
        self.c["rollouts_with_abort"] += cnt["positives"] > 0
        if not emitted:
            return
        self.emitted["rows"] += len(rows)
        self.emitted["positives"] += cnt["positives"]
        for r in rows:
            lab = "pos" if r["label"] else "neg"
            ls = r["label_side"]
            self.emitted[f"{lab}_source_{r['source']}"] += 1
            self.trig[f"{lab}:{r['trigger']}"] += 1
            self.final[f"{lab}:final_assistant_text={ls['has_final_assistant_text']}"] += 1
            self.prompt_cut_eq_start[f"{lab}:prompt_cut_equals_turn_start={r['prefix_end_byte'] == r['cut_turn_start_byte']}"] += 1
            for k in ("turn_n_events", "turn_n_tool_calls", "turn_n_bytes"):
                self.tlen[f"{lab}_{k}"].append(ls[k])

    def to_dict(self):
        return {"counts": dict(self.c), "meta": {k: dict(v) for k, v in self.meta.items()},
                "dropped_by_type": dict(self.dropped), "abort_reasons": dict(self.reasons), "emitted": dict(self.emitted),
                "items_dropped": dict(self.items_dropped),
                "files_failed": list(self.failed), "files_failed_to_parse": list(self.failed_parse),
                "trigger_by_label_emitted": dict(self.trig),
                "has_final_assistant_text_by_label_emitted": dict(self.final),
                "prompt_cut_equals_turn_start_by_label_emitted": dict(self.prompt_cut_eq_start),
                "turn_length_quantiles_emitted": {k: _quantiles(v) for k, v in self.tlen.items()},
                "cut_check": "by construction: abort and turn-end markers are never rendered, so no label byte can "
                             "enter a prefix"}


# ---------------------------------------------------------------- the planted control


def _sigmoid(z: float) -> float:
    if z < -30:
        return 0.0
    if z > 30:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


def fit_logistic_counts(X, y, w, iters: int = 800, lr: float = 0.5):
    """Standardized full-batch logistic regression on rows with integer weights ``w`` (a row with weight 3 counts
    as three copies). Deterministic: zero start, fixed ``iters`` and ``lr``. Returns (weights, bias, means, stds)."""
    n, d = float(sum(w)), len(X[0])
    means = [sum(wi * row[j] for row, wi in zip(X, w)) / n for j in range(d)]
    stds = [(sum(wi * (row[j] - means[j]) ** 2 for row, wi in zip(X, w)) / n) ** 0.5 or 1.0 for j in range(d)]
    Xs = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in X]
    coef, b = [0.0] * d, 0.0
    for _ in range(iters):
        gw, gb = [0.0] * d, 0.0
        for xi, yi, wi in zip(Xs, y, w):
            err = (_sigmoid(b + sum(coef[j] * xi[j] for j in range(d))) - yi) * wi
            for j in range(d):
                gw[j] += err * xi[j]
            gb += err
        for j in range(d):
            coef[j] -= lr * gw[j] / n
        b -= lr * gb / n
    return coef, b, means, stds


def logistic_score(x, model) -> float:
    coef, b, means, stds = model
    return _sigmoid(b + sum(coef[j] * (x[j] - means[j]) / stds[j] for j in range(len(coef))))


def marker_score(x, model) -> float:
    """The features of ``x`` weighted by a fitted model's weights, without its level: a row whose features are all
    zero scores 0 under every model, so scores from models fitted on different folds can be ranked together."""
    coef, _b, _means, stds = model
    return sum(coef[j] * x[j] / stds[j] for j in range(len(coef)))


def rank_auroc(scores_pos, scores_neg) -> float:
    """AUROC by ranks, ties counted half (Mann-Whitney). Linear memory; raises on an empty side or a non-finite score."""
    pos, neg = [float(s) for s in scores_pos], [float(s) for s in scores_neg]
    if not pos or not neg:
        raise ValueError("AUROC needs at least one positive and one negative score")
    if not all(math.isfinite(s) for s in pos + neg):
        raise ValueError("AUROC needs finite scores")
    allv = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg])
    r_pos, i, n = 0.0, 0, len(allv)
    while i < n:
        j = i
        while j + 1 < n and allv[j + 1][0] == allv[i][0]:
            j += 1
        r_pos += (0.5 * (i + j) + 1.0) * sum(lab for _s, lab in allv[i:j + 1])
        i = j + 1
    return (r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def planted_control(planted, labels, groups, *, n_folds=5, seed=0, fit_cap=20000):
    """Grouped out-of-fold AUROC of a small logistic on the planted marker features (see the module docstring).

    A held-out row is scored by its markers weighted with the weights fitted on the other folds (``marker_score``),
    not by the fitted probability: the probability carries each fold's own level, which differs a little from fold
    to fold, and ranking all folds together then orders the rows that carry no marker by their fold. Identical
    (features, label) rows are fitted as one weighted row, so the fit costs the same at any size. In a fold whose
    training rows exceed ``fit_cap``, all positives and a seeded sample of negatives are fitted.
    """
    n = len(labels)
    if n == 0 or sum(labels) == 0 or sum(labels) == n:
        return {"auroc": None, "n": n, "n_pos": int(sum(labels)), "note": "no positives or no negatives"}
    folds = grouped_kfold(groups, n_folds, seed)
    rng = random.Random(seed)
    pos_scores, neg_scores = [], []
    for _f, tr, ev in fold_splits(folds):
        tr_pos = [i for i in tr if labels[i]]
        tr_neg = [i for i in tr if not labels[i]]
        if len(tr) > fit_cap:
            rng.shuffle(tr_neg)
            tr_fit = tr_pos + tr_neg[:max(0, fit_cap - len(tr_pos))]
        else:
            tr_fit = tr
        if not tr_fit or sum(labels[i] for i in tr_fit) in (0, len(tr_fit)):
            return {"auroc": None, "n": n, "n_pos": int(sum(labels)),
                    "note": "a training fold holds one class only (too few sessions with a positive for the folds)"}
        counts = collections.Counter((tuple(planted[i]), float(labels[i])) for i in tr_fit)
        keys = sorted(counts)
        model = fit_logistic_counts([list(k[0]) for k in keys], [k[1] for k in keys], [counts[k] for k in keys])
        for i in ev:
            (pos_scores if labels[i] else neg_scores).append(marker_score(planted[i], model))
    any_marker = [1 if (p[0] or p[1]) else 0 for p in planted]
    recall = sum(a for a, l in zip(any_marker, labels) if l) / sum(labels)
    fpr = sum(a for a, l in zip(any_marker, labels) if not l) / (n - sum(labels))
    return {"auroc": rank_auroc(pos_scores, neg_scores), "n": n, "n_pos": int(sum(labels)), "n_folds": n_folds,
            "seed": seed, "fit_cap": fit_cap, "marker_recall_positives": recall, "marker_rate_negatives": fpr,
            "binary_marker_auroc_ceiling": 0.5 * (1 + recall) - 0.5 * fpr}


def hanley_mcneil_se(auc: float, n_pos: int, n_neg: int) -> float:
    """The Hanley-McNeil standard error of an AUROC of ``auc`` on ``n_pos`` positives and ``n_neg`` negatives."""
    q1, q2 = auc / (2.0 - auc), 2.0 * auc * auc / (1.0 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc * auc) + (n_neg - 1) * (q2 - auc * auc)) / (n_pos * n_neg)
    return math.sqrt(max(var, 0.0))


CONTROL_VERDICTS = ("passed", "did not pass", "uninformative", "too few rows to judge", "not run")
UNINFORMATIVE_NOTE = ("Too few failed calls carry a marker for the planted control to test whether rows, labels and "
                      "folds line up: the AUROC it needs is no further from a coin flip than chance alone can move it. "
                      "This is not a pass; with --check it exits 3.")
SMALL_RUN_MARKED = 100
TOO_FEW_NOTE = (f"Fewer than {SMALL_RUN_MARKED} failed calls carry a marker, too few to tell a miss this small from "
                f"chance: the control is short of the bar by less than the bar's own allowance below the ceiling, as "
                f"a pipeline whose rows line up often is at this size. Run on more sessions (without --limit) for a "
                f"judgement. This is not a pass; with --check it exits 3.")


def _decimals_apart(a, b, least=3, most=12) -> int:
    """How many decimals to print two numbers with: ``least``, or as many more (up to ``most``) as it takes for two
    unequal numbers to print differently."""
    for d in range(least, most):
        if a == b or f"{a:.{d}f}" != f"{b:.{d}f}":
            return d
    return most


def planted_control_verdict(control, rule="ceiling", fraction=0.98, bar=0.95, max_negative_rate=1e-3,
                            se_allowance=2.0, informative_se=2.0, small_run_marked=SMALL_RUN_MARKED):
    """(verdict, plain description) for a planted-control result; verdict is one of ``CONTROL_VERDICTS``.

    ``ceiling``: AUROC >= min(fraction x ceiling, ceiling - se_allowance x its Hanley-McNeil standard error), and the
    markers on at most ``max_negative_rate`` of negatives. ``se_allowance=0`` gives the plain fraction rule.
    ``fixed``: AUROC >= ``bar``. Either way the result is ``uninformative``, never a pass, when the AUROC needed is at
    most 0.5 + ``informative_se`` x the Hanley-McNeil standard error of an AUROC of 0.5 at these counts (cut at 1,
    which a handful of calls can pass): a misaligned pipeline (AUROC near 0.5) could then pass by chance.

    A small run: under the ``ceiling`` rule with ``se_allowance`` > 0, a control that misses the bar is ``too few
    rows to judge``, not ``did not pass``, when fewer than ``small_run_marked`` failed calls carry a marker, the
    markers stay on at most ``max_negative_rate`` of negatives, and the AUROC is short of the bar by no more than
    the bar is below the ceiling (AUROC >= bar - (ceiling - bar)). Neither verdict is a pass. With
    ``se_allowance=0``, under the ``fixed`` rule, or at ``small_run_marked`` marked failures and more, a miss is
    ``did not pass`` as before.
    """
    if not control or control.get("auroc") is None:
        return "not run", "not run: " + ((control or {}).get("note") or "no rows")
    n_pos, n_neg = control["n_pos"], control["n"] - control["n_pos"]
    if rule == "fixed":
        need = bar
        ok = control["auroc"] >= bar
        d = _decimals_apart(control["auroc"], bar)
        desc = f"AUROC {control['auroc']:.{d}f}, needed {bar:.{d}f} (fixed bar)"
    else:
        ceiling = control["binary_marker_auroc_ceiling"]
        se = hanley_mcneil_se(min(max(ceiling, 1e-6), 1 - 1e-9), n_pos, n_neg)
        need = min(fraction * ceiling, ceiling - se_allowance * se)
        ok = control["auroc"] >= need and control["marker_rate_negatives"] <= max_negative_rate
        d = _decimals_apart(control["auroc"], need)
        desc = (f"AUROC {control['auroc']:.{d}f}, ceiling {control['binary_marker_auroc_ceiling']:.3f}, needed {need:.{d}f}; "
                f"markers on {control['marker_recall_positives']:.0%} of failed calls and "
                f"{control['marker_rate_negatives']:.2%} of successful ones (at most {max_negative_rate:.1%} allowed)")
    chance = min(1.0, 0.5 + informative_se * hanley_mcneil_se(0.5, n_pos, n_neg))    # an AUROC is at most 1
    if need <= chance:
        return "uninformative", desc + f"; a coin flip reaches {chance:.3f} by chance here"
    if ok:
        return "passed", desc
    if rule != "fixed" and se_allowance > 0:
        marked = control["marker_recall_positives"] * n_pos
        allowance = control["binary_marker_auroc_ceiling"] - need
        if (marked < small_run_marked and control["marker_rate_negatives"] <= max_negative_rate
                and control["auroc"] >= need - allowance):
            n_marked = round(marked)
            return "too few rows to judge", (desc + f"; {count(n_marked, 'failed call')} "
                                             f"{'carries' if n_marked == 1 else 'carry'} a marker, fewer than the "
                                             f"{small_run_marked} a judgement needs, and the miss is within the "
                                             f"bar's own allowance ({allowance:.3f})")
    return "did not pass", desc


def judge_planted_control(control, rule="ceiling", fraction=0.98, bar=0.95, max_negative_rate=1e-3, se_allowance=2.0):
    """(passed, plain description) for a planted-control result: ``planted_control_verdict`` == ``passed``."""
    verdict, desc = planted_control_verdict(control, rule=rule, fraction=fraction, bar=bar,
                                            max_negative_rate=max_negative_rate, se_allowance=se_allowance)
    return verdict == "passed", desc


def cut_check_summary(card: dict) -> dict:
    """The cut check's counts and both readings (see the module docstring)."""
    hits = card["prefix_marker_hits_emitted"]
    c = card["counts"]
    content = ("main:exit_code:", "main:tool_use_error:")
    rows_other = sum(v for k, v in hits.items() if k.startswith(content) and k.endswith(":other:rows"))
    rows_frame = sum(v for k, v in hits.items() if k.endswith(":frame:rows"))
    rows_tool_name = sum(v for k, v in hits.items() if k.endswith(":tool_name:rows"))
    rows_is_error = sum(v for k, v in hits.items() if k.startswith("main:is_error:") and k.endswith(":rows"))
    rows_prior = sum(v for k, v in hits.items() if k.startswith(content) and k.endswith(":prior_result:rows"))
    overlaps = c.get("result_overlaps_prefix", 0)
    return {"rows_whose_result_starts_before_the_cut": overlaps,
            "main_rows_with_is_error_literal_in_prefix": rows_is_error,
            "main_rows_with_marker_in_earlier_results": rows_prior,
            "main_rows_with_marker_in_other_content": rows_other,
            "rows_with_marker_in_frame_or_outside": rows_frame,
            "rows_with_marker_in_a_tool_name": rows_tool_name,
            "strict_pass": overlaps == 0 and rows_frame == 0 and rows_tool_name == 0 and rows_other == 0
            and rows_is_error == 0,
            "lenient_pass": overlaps == 0 and rows_frame == 0}


# ---------------------------------------------------------------- driver


def _tool_hashes():
    root = Path(__file__).resolve().parent.parent
    return {f: sha256_file(root / f) for f in TOOL_FILES if (root / f).is_file()}


class _JsonlOut:
    """JSON lines to ``path``, written under a temporary name (``<name>.partial``) and renamed into place by
    ``commit``; ``abort`` removes the temporary file, so a failed run leaves no partial output. A lone UTF-16
    surrogate in any string (which UTF-8 cannot hold) is replaced by U+FFFD and counted in ``surrogates``. With
    ``path`` None nothing is opened or written."""

    def __init__(self, path):
        self.path = Path(path) if path is not None else None
        self.tmp = partial_path(self.path) if path is not None else None
        self.fh = open(self.tmp, "wb") if path is not None else None
        self.surrogates = 0

    def write(self, obj):
        if self.fh is None:
            return
        line = json.dumps(obj, ensure_ascii=False) + "\n"
        try:
            data = line.encode("utf-8")
        except UnicodeEncodeError:
            line, k = cc_events.clean_text(line)
            self.surrogates += k
            data = line.encode("utf-8")
        self.fh.write(data)

    def commit(self):
        if self.fh is not None:
            self.fh.close()
            replace_file(self.tmp, self.path)

    def abort(self):
        if self.fh is not None:
            self.fh.close()
            remove_quietly(self.tmp)


def _write_text(texts, transcript, se):
    obj = {"transcript": transcript, "text": se.rendered}
    if isinstance(texts, _JsonlOut):
        texts.write(obj)
    else:                                   # a plain text handle passed in by a caller
        texts.write(json.dumps(obj, ensure_ascii=False) + "\n")


class _Writer:
    """Rows to one JSONL file (none when ``rows_path`` is None) and to ``sink``, a function called with each
    row; transcript texts (optional) to another file."""

    def __init__(self, rows_path, texts_fh=None, sink=None):
        self.out = _JsonlOut(rows_path)
        self.texts = texts_fh
        self.sink = sink
        self.n = 0

    def rows(self, rows):
        for r in rows:
            self.out.write(r)
            if self.sink is not None:
                self.sink(r)
        self.n += len(rows)

    def text(self, transcript, se):
        if self.texts is not None:
            _write_text(self.texts, transcript, se)

    def close(self, commit=True):
        if commit:
            self.out.commit()
        else:
            self.out.abort()


def _pin_counts(c, manifest, archive):
    """Copy the pin's own counts of files that were not made rows into a card's counts."""
    stats = manifest["archives"][archive]["stats"]
    c["files_unreadable_at_pin"] = stats.get("unreadable_files", 0)
    if archive == "claude":
        c["compression_twins_skipped"] = stats.get("compression_twins_skipped", 0)
        c["unrecognised_jsonl_files"] = stats.get("unrecognised_jsonl", 0)
    return list(stats.get("unreadable", []))


def derive_tool_call_labels(manifest, cfg, rows_path, *, sources=("main", "subagent"), only_with_positive=False,
                            tail_bytes=0, texts_fh=None, limit=None, progress=0, log=say, call_bytes=None,
                            sink=None):
    """Write failed-tool-call rows for every Claude Code session in the snapshot. Returns the card (a dict).
    With ``rows_path`` None no file is written; ``sink``, when given, is called with every row either way.

    A file that cannot be read as pinned (changed since the pin, gone, damaged) is recorded in ``files_failed``
    and skipped; one that was read but failed to parse goes to ``files_failed_to_parse``. Sub-agent logs whose
    main session is not in the snapshot are counted (``subagent_logs_without_main_session``), not labelled. With
    ``only_with_positive``, a main session's rows are written only if it has a failed call, and a session's
    sub-agent rows only if one of its sub-agents does (the card counts everything either way). The rows file is
    written under a temporary name and renamed into place only when the run succeeds.
    """
    card = ToolCallCard()
    pairs = list(cc_events.sessions_from_snapshot(manifest, cfg))
    card.c["main_sessions_in_snapshot"] = len(pairs)
    unreadable_at_pin = _pin_counts(card.c, manifest, "claude")
    mains = {(r["project_folder"], r["session_id"]) for r in snapshot_rows(manifest, "claude", "main")}
    card.c["subagent_logs_without_main_session"] = sum(
        1 for r in snapshot_rows(manifest, "claude", SUBAGENT_KINDS) if (r["project_folder"], r["parent_id"]) not in mains)
    if limit:
        pairs = pairs[:limit]
    planted, labels, groups = [], [], []
    files_of = collections.Counter()                         # main log files read, per session id
    out = _Writer(rows_path, texts_fh, sink)
    t0 = time.time()
    PIN_STATS.clear()
    finished = False
    try:
        for k, (main_row, sub_rows) in enumerate(pairs, 1):
            if "main" in sources:
                def parse_main(recs, n_bad, row=main_row):
                    se = cc_events.parse_records(recs, session_id=row["session_id"], source="main",
                                                 project_folder=row["project_folder"], bad_lines=n_bad)
                    return (se,) + tool_call_rows(se, group_id=row["session_id"], source="main",
                                                  transcript=row["rel_path"], tail_bytes=tail_bytes,
                                                  call_bytes=call_bytes)
                got = _read_then_parse(card, cfg, manifest, main_row, parse_main)
                if got is not None:
                    se, rows, cnt = got
                    card.add_transcript(se, "main")
                    files_of[main_row["session_id"]] += 1
                    emit = cnt["positives"] > 0 or not only_with_positive
                    card.add_rows(rows, cnt, "main", emit)
                    if emit and rows:
                        out.rows(rows)
                        out.text(main_row["rel_path"], se)
                        for r in rows:
                            planted.append(r["label_side"]["planted"])
                            labels.append(1 if r["label"] else 0)
                            groups.append(r["group_id"])
            if "subagent" in sources and sub_rows:
                sub_results = []
                for sr in sub_rows:
                    def parse_sub(recs, n_bad, sr=sr, main_row=main_row):
                        sse = cc_events.parse_records(recs, session_id=None, source="subagent",
                                                      parent_id=main_row["session_id"], agent_id=sr.get("agent_id"),
                                                      project_folder=main_row["project_folder"], bad_lines=n_bad)
                        return sse, tool_call_rows(sse, group_id=main_row["session_id"], source="subagent",
                                                   transcript=sr["rel_path"], tail_bytes=tail_bytes,
                                                   call_bytes=call_bytes)
                    got = _read_then_parse(card, cfg, manifest, sr, parse_sub)
                    if got is None:
                        continue
                    sse, res = got
                    card.add_transcript(sse, "subagent")
                    sub_results.append((sr, sse, res))
                any_pos = any(c["positives"] > 0 for _sr, _se, (_r, c) in sub_results)
                card.c["parents_with_subagent_positive"] += any_pos
                emit = any_pos or not only_with_positive
                for sr, sse, (rows, cnt) in sub_results:
                    card.add_rows(rows, cnt, "subagent", emit)
                    if emit and rows:
                        out.rows(rows)
                        out.text(sr["rel_path"], sse)
            if progress and k % progress == 0:
                log(f"  failed tool calls: {k} of {count(len(pairs), 'session')}, {count(out.n, 'row')}, "
                    f"{time.time() - t0:.0f} s")
        finished = True
    finally:
        out.close(commit=finished)
    card.c["surrogates_replaced_in_output"] = out.out.surrogates
    several = sum(1 for n in files_of.values() if n > 1)
    if several:                         # one id, several main log files (a log copied to a second project folder):
        card.c["session_ids_with_several_main_logs"] = several      # each file was read as a session of its own
    result = card.to_dict()
    result["files_unreadable_at_pin"] = unreadable_at_pin
    result["cut_check"] = cut_check_summary(result)
    result["planted_control"] = planted_control(planted, labels, groups) if labels else None
    result["pin_verification"] = dict(PIN_STATS)
    result["rows_written"] = out.n if rows_path is not None else 0
    result["rows_labelled"] = out.n
    result["elapsed_s"] = round(time.time() - t0, 1)
    return result


def derive_turn_labels(manifest, cfg, rows_path, *, only_with_positive=False, tail_bytes=0, texts_fh=None, limit=None,
                       progress=0, log=say, sink=None):
    """Write aborted-turn rows for every Codex rollout in the snapshot. Returns the card (a dict). With
    ``rows_path`` None no file is written; ``sink``, when given, is called with every row either way."""
    card = TurnCard()
    every = snapshot_rows(manifest, "codex", "rollout")
    rows_all = [r for r in every if r.get("readable", True)]
    card.c["rollouts_in_snapshot"] = len(every)
    unreadable_at_pin = _pin_counts(card.c, manifest, "codex")
    in_reach = every
    if limit and len(rows_all) >= limit:                    # the run ends at its last rollout: what the pin lists
        rows_all = rows_all[:limit]                         # after that one is not this run's to read or to skip
        in_reach = every[:next(i for i, r in enumerate(every) if r is rows_all[-1]) + 1]
    card.c["rollouts_unreadable_without_zstandard"] = sum(1 for r in in_reach if not r.get("readable", True))
    parent_of, per_rollout = {}, []
    t0 = time.time()
    PIN_STATS.clear()
    for k, mr in enumerate(rows_all, 1):
        def parse(recs, n_bad, mr=mr):
            se = codex_events.parse_records(recs, session_id=mr["session_id"], bad_lines=n_bad)
            return (se,) + turn_rows(se, transcript=mr["rel_path"], tail_bytes=tail_bytes)
        got = _read_then_parse(card, cfg, manifest, mr, parse, rollout=True)
        if got is None:
            continue
        se, rows, cnt = got
        card.add_rollout(se)
        parent_of[se.session_id] = se.parent_id
        if texts_fh is not None and rows and (cnt["positives"] > 0 or not only_with_positive):
            _write_text(texts_fh, mr["rel_path"], se)
        per_rollout.append((mr, rows, cnt))
        if progress and k % progress == 0:
            log(f"  aborted turns: {k} of {count(len(rows_all), 'rollout')}, {time.time() - t0:.0f} s")
    roots = resolve_roots(parent_of)
    n_out = 0
    out = _JsonlOut(rows_path)
    try:
        for mr, rows, cnt in per_rollout:
            emit = cnt["positives"] > 0 or not only_with_positive
            for r in rows:
                root, known = roots.get(r["session_id"], (r["session_id"], True))
                r["group_id"], r["root_known"] = root, known
            card.add_rows(rows, cnt, emit)
            if emit and rows:
                for r in rows:
                    out.write(r)
                    if sink is not None:
                        sink(r)
                n_out += len(rows)
    except BaseException:
        out.abort()
        raise
    out.commit()
    card.c["surrogates_replaced_in_output"] = out.surrogates
    result = card.to_dict()
    result["files_unreadable_at_pin"] = unreadable_at_pin
    emitted = [r for _m, rows, cnt in per_rollout if cnt["positives"] > 0 or not only_with_positive for r in rows]
    result["root_groups_emitted"] = len({r["group_id"] for r in emitted})
    result["roots_unknown_parent"] = sum(1 for _tid, (_root, known) in roots.items() if not known)
    result["pin_verification"] = dict(PIN_STATS)
    result["rows_written"] = n_out if rows_path is not None else 0
    result["rows_labelled"] = n_out
    result["elapsed_s"] = round(time.time() - t0, 1)
    return result


OUTPUT_NAMES = {"errors": "tool_call_errors", "aborts": "aborted_turns"}
TEXTS_NAME = "texts.jsonl"
OUTPUT_FILES = tuple(f"{OUTPUT_NAMES[k]}{ext}" for k in LABEL_KINDS for ext in (".jsonl", ".card.json")) + (TEXTS_NAME,)


def planned_outputs(manifest, labels=LABEL_KINDS, write_texts=False) -> set:
    """The names in ``OUTPUT_FILES`` that ``derive`` will write for this snapshot and these options."""
    names = set()
    for kind, archive in (("errors", "claude"), ("aborts", "codex")):
        if kind in labels and manifest["archives"][archive]["rows"]:
            names |= {f"{OUTPUT_NAMES[kind]}.jsonl", f"{OUTPUT_NAMES[kind]}.card.json"}
    if write_texts:
        names.add(TEXTS_NAME)
    return names


def remove_stale_outputs(out_dir, keep) -> list:
    """Remove the files of this tool's own output names (``OUTPUT_FILES``) in ``out_dir`` that this run will not
    rewrite (not in ``keep``), so a reused folder holds no outputs of an earlier run. A file is known by its name
    alone, so a file of the caller's own that carries one of those names goes too. Nothing else is touched.
    Returns the names removed."""
    removed = []
    for name in OUTPUT_FILES:
        p = Path(out_dir) / name
        if name not in keep and p.is_file():
            p.unlink()
            removed.append(name)
    return removed


# every name this tool writes, replaces or removes in an output folder; each is first written as <name>.partial
PIN_NAMES = ("snapshot.json", "snapshot.json.sha256")
OWN_NAMES = PIN_NAMES + OUTPUT_FILES + SUMMARY_FILES + (DETAILS_FILE,)
_PIN_DIGEST_LINE = re.compile(r"[0-9a-f]{64}\s+\*?snapshot\.json\s*")


def _first_json(path, whole=True):
    """The JSON object a file holds (its first non-blank line when ``whole`` is false), or None."""
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read() if whole else next((line for line in fh if line.strip()), "")
        obj = json.loads(text)
    except (OSError, ValueError, RecursionError):
        return None
    return obj if isinstance(obj, dict) else None


def _first_line(path) -> str:
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.readline()
    except (OSError, ValueError):
        return ""


def reads_as_own(out_dir, name) -> bool:
    """True when the file ``name`` in ``out_dir`` reads as one this tool wrote, or is empty (there is nothing in it
    to lose). ``name`` is one of ``OWN_NAMES`` or its ``.partial``. Each kind is known by what this tool puts in
    it: the pin by its schema, the pin's digest file by its one line, a rows file by a first row with ``label`` and
    ``label_side``, the texts by a first row with ``transcript`` and ``text``, a card by ``counts`` and
    ``created_utc``, ``summary.json`` by ``safe_to_share``, and the two text files by how their first line starts.
    A file cut off in the middle of its JSON does not read as its own."""
    path = Path(out_dir) / name
    base = name[:-len(".partial")] if name.endswith(".partial") else name
    try:
        if not path.is_file():
            return False
        if path.stat().st_size == 0:
            return True
    except OSError:
        return False
    if base == "snapshot.json":
        return str((_first_json(path) or {}).get("schema", "")).startswith("agent-log-snapshot")
    if base == "snapshot.json.sha256":
        return bool(_PIN_DIGEST_LINE.fullmatch(_first_line(path)))
    if base.endswith(".card.json"):
        card = _first_json(path) or {}
        return "counts" in card and "created_utc" in card
    if base == TEXTS_NAME:
        row = _first_json(path, whole=False) or {}
        return "transcript" in row and "text" in row
    if base.endswith(".jsonl"):
        row = _first_json(path, whole=False) or {}
        return "label" in row and "label_side" in row
    if base == SUMMARY_FILES[1]:
        return "safe_to_share" in (_first_json(path) or {})
    if base == SUMMARY_FILES[0]:
        return _first_line(path).startswith("What failed (safe to paste")
    if base == DETAILS_FILE:
        return _first_line(path).startswith("Details: shell calls by program")
    return False


def check_out_folder(out_dir, names=OUTPUT_FILES) -> None:
    """Raise ``ValueError`` when ``out_dir`` holds, under one of ``names`` or its ``.partial``, a file that does
    not read as this tool's own (``reads_as_own``): the run would replace or remove it.

    ``names`` are the ones the run can touch: ``derive`` alone writes the rows, the cards and the texts
    (``OUTPUT_FILES``, the default); ``agent-logs --out`` also the summary files, the details and, unless it was
    given a pin, the pin (``OWN_NAMES``); ``--summary-only`` only the summary files and the details. Every such file
    is judged by its own content, so one file of this tool's does not speak for another beside it. A folder that
    does not exist yet, an empty one, and one that holds only other names pass. Call it before anything is written:
    a refusal then leaves the folder as it was."""
    out_dir = Path(out_dir)
    if not out_dir.exists():
        return
    if not out_dir.is_dir():
        raise ValueError(f"{out_dir} is a file: name a folder to write into")
    foreign = [name for base in names for name in (base, base + ".partial")
               if (out_dir / name).exists() and not reads_as_own(out_dir, name)]
    if not foreign:
        return
    one = len(foreign) == 1
    raise ValueError(f"{out_dir} holds {', '.join(foreign)}, which {'does' if one else 'do'} not read as "
                     f"{'a file' if one else 'files'} this tool wrote, and this run may replace or remove "
                     f"{'it' if one else 'them'}. Nothing was written. Name another folder, or move "
                     f"{'it' if one else 'them'} away first.")


def _sanitize(obj):
    """(a copy of a JSON-like object with every lone surrogate in its strings and keys replaced by U+FFFD, number
    replaced)."""
    if isinstance(obj, str):
        return cc_events.clean_text(obj)
    if isinstance(obj, dict):
        out, n = {}, 0
        for k, v in obj.items():
            k2, a = _sanitize(k) if isinstance(k, str) else (k, 0)
            v2, b = _sanitize(v)
            out[k2] = v2
            n += a + b
        return out, n
    if isinstance(obj, (list, tuple)):
        items = [_sanitize(v) for v in obj]
        return [v for v, _n in items], sum(n for _v, n in items)
    return obj, 0


def _write_card(path, card) -> dict:
    """Write a card (renamed into place when complete); a lone surrogate in it is replaced and counted."""
    text = json.dumps(card, indent=1, sort_keys=True, ensure_ascii=False)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        card, k = _sanitize(card)
        card["counts"]["surrogates_replaced_in_output"] = card["counts"].get("surrogates_replaced_in_output", 0) + k
        text = json.dumps(card, indent=1, sort_keys=True, ensure_ascii=False)
    atomic_write(path, text, text=True)
    return card


def derive(manifest, cfg, out_dir, *, labels=LABEL_KINDS, sources=SOURCES, only_with_positive=False,
           tail_bytes=0, write_texts=False, limit=None, progress=0, marker_check="lenient", control_rule="ceiling",
           ceiling_fraction=0.98, control_bar=0.95, se_allowance=2.0, log=say, call_bytes=None, sinks=None,
           check_out=True) -> dict:
    """Derive the asked-for labels into ``out_dir`` and return {kind: card}. See ``agent_logs.label``.
    ``check_out=False`` skips ``check_out_folder``: for a caller that has run it already, on all it writes.

    With ``out_dir`` None nothing is written (no rows, no cards; ``write_texts`` is then refused). ``sinks`` maps
    ``"errors"`` and ``"aborts"`` to a function that is called with every row, written or not.

    Writes ``tool_call_errors.jsonl`` + ``tool_call_errors.card.json`` (from Claude Code logs, when the snapshot has
    any) and ``aborted_turns.jsonl`` + ``aborted_turns.card.json`` (from Codex rollouts, when it has any), and with
    ``write_texts`` ``texts.jsonl``: one ``{"transcript", "text"}`` line per transcript that has rows. A text holds
    the WHOLE transcript, results included: cut it with ``prefix_text`` before showing it to a model.

    Every file is written under a temporary name and renamed into place when it is complete. Before writing, the
    files of these names that this run will not rewrite are removed from ``out_dir`` (and listed in the cards'
    ``stale_outputs_removed``), so after a run that completes the folder holds no outputs of an earlier one; nothing
    else in it is touched.
    """
    sources = tuple(s.strip() for s in sources.split(",") if s.strip()) if isinstance(sources, str) else tuple(sources)
    bad = [s for s in sources if s not in SOURCES]
    if bad or not sources:
        raise ValueError(f"unknown sources {bad or list(sources)}; use main, subagent or both")
    if limit is not None and limit < 0:
        raise ValueError("limit must be 0 or more (0 = no limit)")
    sinks = sinks or {}
    if out_dir is None and write_texts:
        raise ValueError("write_texts needs a folder to write into")
    del TWIN_SUBSTITUTIONS[:]
    stale = []
    if out_dir is not None:
        out_dir = Path(out_dir)
        if check_out:
            check_out_folder(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stale = remove_stale_outputs(out_dir, planned_outputs(manifest, labels, write_texts))
    if stale:
        log(f"Removed files that carry this tool's output names and that this run does not rewrite: {', '.join(stale)}")

    def path(name):
        return out_dir / name if out_dir is not None else None

    def keep(name, card):
        return _write_card(out_dir / name, card) if out_dir is not None else card
    common = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "snapshot_sha256": manifest_sha256(manifest), "tool_files_sha256": _tool_hashes(),
              "limit": limit, "only_sessions_with_positive": bool(only_with_positive),
              "prefix_tail_bytes": tail_bytes, "privacy": PRIVACY_NOTE, "stale_outputs_removed": stale}
    call_bytes = tail_bytes if call_bytes is None else call_bytes
    texts_out = _JsonlOut(out_dir / TEXTS_NAME) if write_texts else None
    cards = {}
    finished = False
    try:
        if "errors" in labels and manifest["archives"]["claude"]["rows"]:
            name = OUTPUT_NAMES["errors"]
            card = derive_tool_call_labels(manifest, cfg, path(f"{name}.jsonl"), sources=sources,
                                           only_with_positive=only_with_positive, tail_bytes=tail_bytes,
                                           texts_fh=texts_out, limit=limit, progress=progress, log=log,
                                           call_bytes=call_bytes, sink=sinks.get("errors"))
            card.update(common)
            card["task"], card["sources"] = TOOL_TASK, list(sources)
            card["call_text_bytes"] = call_bytes
            cut_ok = card["cut_check"]["strict_pass" if marker_check == "strict" else "lenient_pass"]
            if card["planted_control"] is None:
                verdict = "not run"
                ctl_desc = ("not run: main sessions were not labelled (--sources has no main)" if "main" not in sources
                            else "not run: no main-session tool call with a result")
            else:
                verdict, ctl_desc = planted_control_verdict(card["planted_control"], rule=control_rule,
                                                            fraction=ceiling_fraction, bar=control_bar,
                                                            se_allowance=se_allowance)
            card["checks"] = {"marker_check": marker_check, "cut_check_pass": bool(cut_ok),
                              "control_rule": control_rule, "ceiling_fraction": ceiling_fraction,
                              "se_allowance": se_allowance, "planted_control_pass": verdict == "passed",
                              "planted_control_verdict": verdict,
                              "planted_control_desc": ctl_desc, "ceiling_note": CEILING_NOTE}
            if verdict == "uninformative":
                card["checks"]["planted_control_note"] = UNINFORMATIVE_NOTE
            elif verdict == "too few rows to judge":
                card["checks"]["planted_control_note"] = TOO_FEW_NOTE
            card["compression_twin_substitutions"] = list(TWIN_SUBSTITUTIONS)
            cards["errors"] = keep(f"{name}.card.json", card)
        if "aborts" in labels and manifest["archives"]["codex"]["rows"]:
            name = OUTPUT_NAMES["aborts"]
            card = derive_turn_labels(manifest, cfg, path(f"{name}.jsonl"), only_with_positive=only_with_positive,
                                      tail_bytes=tail_bytes, texts_fh=texts_out, limit=limit, progress=progress, log=log,
                                      sink=sinks.get("aborts"))
            card.update(common)
            card["task"] = TURN_TASK
            cards["aborts"] = keep(f"{name}.card.json", card)
        finished = True
    finally:
        if texts_out is not None:
            if finished:
                texts_out.commit()
            else:
                texts_out.abort()
    return cards


def _pct(k, n):
    return f"{100.0 * k / n:.1f} %" if n else "n/a"


def file_size(n_bytes) -> str:
    """A size in bytes, kB, MB or GB (powers of 1000)."""
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if n_bytes >= scale:
            return f"{n_bytes / scale:.1f} {unit}"
    return f"{n_bytes} bytes"


def summary_lines(cards, out_dir=None, sizes=True, written=None) -> list:
    """A plain-language summary of ``derive``'s cards (with ``sizes``, each rows file's size in ``out_dir``).
    ``written=False`` says that the run wrote nothing, no rows and no card: no line then names one as written."""
    out = []
    where = (lambda name: str(Path(out_dir) / name)) if out_dir else (lambda name: name)

    def size(name):
        p = Path(out_dir) / name if out_dir else None
        return f", {file_size(p.stat().st_size)}" if sizes and p is not None and p.is_file() else ""
    which = "only sessions with at least one positive" if any(c.get("only_sessions_with_positive") for c in cards.values()) \
        else "every session"
    card = cards.get("errors")
    if card:
        c = card["counts"]
        calls, pos = c.get("main_rows_all", 0), c.get("main_positives_all", 0)
        out.append("Failed tool calls (is_error), from Claude Code logs:")
        read, used = c.get('main_files_parsed', 0), c.get('main_sessions_with_calls', 0)
        none = f" (the other {read - used} made none, so they give no rows)" if read > used else ""
        out.append(f"  main sessions: {read} read; {used} made a tool call that has a result{none}; "
                   f"{count(calls, 'call')} with a result, {pos} returned an error ({_pct(pos, calls)})")
        if c.get("session_ids_with_several_main_logs"):
            out.append(f"  {SEVERAL_LOGS}: {c['session_ids_with_several_main_logs']} ({SEVERAL_LOGS_MEANS})")
        if c.get("subagent_files_parsed"):
            s_calls, s_pos = c.get("subagent_rows_all", 0), c.get("subagent_positives_all", 0)
            out.append(f"  sub-agent logs: {c['subagent_files_parsed']} read; {count(s_calls, 'call')}, {s_pos} "
                       f"returned an error ({_pct(s_pos, s_calls)})")
        out.append(_rows_line(card, which, size('tool_call_errors.jsonl'), where('tool_call_errors.jsonl'), written))
        out.append(f"  calls whose text holds an earlier parallel call's result: "
                   f"{c.get('main_rows_with_sibling_results', 0) + c.get('subagent_rows_with_sibling_results', 0)} "
                   f"(field sibling_results_in_prefix)")
        dropped = card.get("result_items_dropped") or {}
        if dropped:                    # their type names come from the logs, so the names are not printed
            out.append(f"  non-text items dropped from results: {sum(dropped.values())} "
                       f"({_in_card('by type under result_items_dropped', written)})")
        blocks = card.get("message_blocks_dropped") or {}
        if blocks:
            out.append(f"  other content blocks not rendered (images in messages, redacted thinking, server tool calls, "
                       f"...): {sum(blocks.values())} ({_in_card('by type under message_blocks_dropped', written)})")
        if c.get("sidechain_dropped"):
            out.append(f"  user and assistant records marked as a side chain inside main logs (isSidechain), dropped: "
                       f"{c['sidechain_dropped']}; a tool call in them is not labelled or counted")
        several = c.get("main_calls_with_several_results", 0) + c.get("subagent_calls_with_several_results", 0)
        if several:
            out.append(f"  calls answered by more than one result (the last result is used): {several}")
        cc, ck = card["cut_check"], card["checks"]
        tool_name_rows = cc.get("rows_with_marker_in_a_tool_name", 0)
        early, framed = cc['rows_whose_result_starts_before_the_cut'], cc['rows_with_marker_in_frame_or_outside']
        out.append(f"  cut check ({ck['marker_check']}): {'passed' if ck['cut_check_pass'] else 'FAILED'}: "
                   f"{count(early, 'result')} {'starts' if early == 1 else 'start'} before {'its' if early == 1 else 'their'} "
                   f"cut, {count(framed, 'row')} {'has' if framed == 1 else 'have'} an error marker inside a frame tag"
                   + (f" ({tool_name_rows} more {'has' if tool_name_rows == 1 else 'have'} one inside a tool's name, "
                      f"which is not a rendering bug)" if tool_name_rows else ""))
        verdict = ck.get("planted_control_verdict") or ("passed" if ck["planted_control_pass"] else "did not pass")
        desc = ck["planted_control_desc"]
        out.append(f"  planted control: {desc}" if verdict == "not run" else f"  planted control: {verdict}: {desc}")
        if verdict != "not run":
            out.append(f"    {CEILING_NOTE}")
        if verdict == "uninformative":
            out.append(f"    {UNINFORMATIVE_NOTE}")
        elif verdict == "too few rows to judge":
            out.append(f"    {TOO_FEW_NOTE}")
        elif verdict == "did not pass":
            out.append("    A control far below its ceiling (near 0.5) means rows, labels or folds do not line up. A small "
                       "miss with few failed calls is more likely noise; with markers on many successful calls the "
                       "planted signal itself is weak.")
        out += _file_problem_lines(card, c, "files", written)
        if c.get("subagent_logs_without_main_session"):
            out.append(f"  sub-agent logs whose main session is missing: {c['subagent_logs_without_main_session']}, "
                       f"not labelled")
        if c.get("unrecognised_jsonl_files"):
            out.append(f"  .jsonl files under projects/ that fit no known log layout, not labelled: "
                       f"{c['unrecognised_jsonl_files']}")
        if c.get("compression_twins_skipped"):
            out.append(f"  .jsonl.gz copies of a log also kept as .jsonl, skipped (the .jsonl was labelled): "
                       f"{c['compression_twins_skipped']}")
    card = cards.get("aborts")
    if card:
        c = card["counts"]
        turns, pos = c.get("rows_all", 0), c.get("positives_all", 0)
        out.append("Aborted turns, from Codex rollouts:")
        out.append(f"  rollouts: {c.get('rollouts_parsed', 0)} read; {count(turns, 'ended turn')}, {pos} aborted "
                   f"({_pct(pos, turns)}); still open at the end, skipped: {c.get('open_turns_skipped', 0)}")
        if c.get("rollouts_unreadable_without_zstandard"):
            out.append(f"  zstd-compressed rollouts skipped: {c['rollouts_unreadable_without_zstandard']} "
                       f"(reading them needs the zstandard package: python -m pip install zstandard, then run "
                       f"again without --snapshot)")
        out.append(_rows_line(card, which, size('aborted_turns.jsonl'), where('aborted_turns.jsonl'), written))
        stopped = c.get("request_stopped_at_another_turn", 0), c.get("request_stopped_at_interrupt_notice", 0)
        if any(stopped):
            out.append(f"  turns whose request ends early: {stopped[0]} at a message of another turn, {stopped[1]} at an "
                       f"interrupt notice (neither is part of the turn's request)")
        out += _file_problem_lines(card, c, "rollouts", written)
    if not cards:
        out.append("No logs found to label.")
    return out


def _in_card(what, written) -> str:
    """Where a card says more: ``what`` "in the card", or, after a run that wrote no card, how to get one."""
    return f"{what} in the card" if written is not False else f"with --out DIR, {what} in the card"


def _rows_line(card, which, size, where, written=None) -> str:
    labelled = card.get("rows_labelled", card["rows_written"])
    if written is False or (labelled and not card["rows_written"]):
        return f"  rows: {labelled} ({which}), not written (no --out folder was given)"
    return f"  rows written: {card['rows_written']} ({which}{size}) -> {where}"


def _file_problem_lines(card, c, what, written=None) -> list:
    """Summary lines for files that were not labelled, and other per-file problems."""
    out = []
    if c.get("files_unreadable_at_pin"):
        out.append(f"  {what} that could not be read when pinning, not labelled: {c['files_unreadable_at_pin']} "
                   f"({_in_card('listed under files_unreadable_at_pin', written)})")
    gone = [f for f in card["files_failed"] if str(f.get("error", "")).startswith("FileNotFoundError")]
    if gone:
        out.append(f"  {what} in the pin that were not found, so not read: {len(gone)} (deleted or moved since the "
                   f"pin with no copy left, or the pin was made from another folder; "
                   f"{_in_card('listed under files_failed', written)})")
    if len(card["files_failed"]) > len(gone):
        out.append(f"  {what} skipped because they could not be read as pinned: {len(card['files_failed']) - len(gone)} "
                   f"({_in_card('listed under files_failed', written)})")
    failed_parse = card.get("files_failed_to_parse") or []
    if failed_parse:
        kinds = sorted({f["error"].split(":", 1)[0] for f in failed_parse})
        out.append(f"  {what} that failed to parse ({', '.join(kinds)}), not labelled: {len(failed_parse)} "
                   f"({_in_card('listed under files_failed_to_parse', written)})")
    if c.get("compressed_files_cut_or_damaged"):
        out.append(f"  compressed {what} that end early or hold damaged data: {c['compressed_files_cut_or_damaged']} "
                   f"(rows of theirs may be missing or wrong)")
    not_json = c.get("bad_lines", 0) - c.get("malformed_records", 0)
    if not_json > 0:
        out.append(f"  log lines that could not be read as JSON (cut off or damaged), skipped: {not_json}")
    not_object = (card.get("dropped_by_type") or {}).get("(not an object)", 0)
    if not_object:
        out.append(f"  log lines that hold JSON other than an object (a list, a number, null), skipped: {not_object}")
    if c.get("malformed_records"):
        out.append(f"  records that could not be turned into events, skipped and counted as bad lines: "
                   f"{c['malformed_records']}")
    if c.get("surrogates_replaced_in_output"):
        out.append(f"  broken characters (lone surrogates) replaced by U+FFFD while writing: "
                   f"{c['surrogates_replaced_in_output']}")
    return out


def rows_labelled(cards) -> int:
    """The rows the cards count in all: tool calls with a result, and Codex turns that ended."""
    n = 0
    for kind, card in cards.items():
        c = card["counts"]
        n += (c.get("main_rows_all", 0) + c.get("subagent_rows_all", 0)) if kind == "errors" else c.get("rows_all", 0)
    return n


def check_failures(cards) -> list:
    """Why ``--check`` fails, in plain words; empty when every check passes. See ``add_label_options``. A run
    with no card, or whose cards count no row, fails; ``rows_labelled(cards)`` counts before ``--only-sessions-with-error``."""
    out = []
    if not rows_labelled(cards):
        out.append("nothing was labelled")
    if "errors" in cards:
        ck = cards["errors"]["checks"]
        if not ck["cut_check_pass"]:
            out.append(f"the cut check ({ck['marker_check']}) failed")
        if not ck["planted_control_pass"]:
            verdict = ck.get("planted_control_verdict", "did not pass")
            if verdict == "uninformative":
                out.append("the planted control was uninformative (too few failed calls carry a marker to test it)")
            elif verdict == "too few rows to judge":
                out.append(f"the planted control had too few rows to judge (fewer than {SMALL_RUN_MARKED} failed calls "
                           f"carry a marker, and its miss is within what that size allows)")
            elif verdict == "not run":
                out.append("the planted control did not run (" + ck["planted_control_desc"].replace("not run: ", "", 1) + ")")
            else:
                out.append("the planted control did not pass")
    for kind, card in cards.items():
        what = "Claude Code log file" if kind == "errors" else "Codex rollout"
        n_pin = card["counts"].get("files_unreadable_at_pin", 0)
        if n_pin:
            out.append(f"{count(n_pin, what)} could not be read when pinning")
        gone = sum(1 for f in card["files_failed"] if str(f.get("error", "")).startswith("FileNotFoundError"))
        if gone:
            out.append(f"{count(gone, what)} in the pin {'was' if gone == 1 else 'were'} not found (deleted or "
                       f"moved since the pin, or the pin was made from another folder)")
        if len(card["files_failed"]) > gone:
            out.append(f"{count(len(card['files_failed']) - gone, what)} could not be read as pinned")
        if card.get("files_failed_to_parse"):
            out.append(f"{count(len(card['files_failed_to_parse']), what)} failed to parse")
        broken = card["counts"].get("compressed_files_cut_or_damaged", 0)
        if broken:
            out.append(f"{count(broken, what)} {'is a compressed file that ends' if broken == 1 else 'are compressed files that end'} "
                       f"early or {'holds' if broken == 1 else 'hold'} damaged data")
        no_zstd = card["counts"].get("rollouts_unreadable_without_zstandard", 0)
        if no_zstd:
            out.append(f"{count(no_zstd, 'zstd-compressed Codex rollout')} {'was' if no_zstd == 1 else 'were'} skipped "
                       f"(reading {'it' if no_zstd == 1 else 'them'} needs the zstandard package)")
    return out


def checks_pass(cards) -> bool:
    return not check_failures(cards)


def sources_arg(value: str) -> str:
    """argparse type for ``--sources``: a comma list drawn from main, subagent."""
    parts = [s.strip() for s in value.split(",") if s.strip()]
    bad = [s for s in parts if s not in SOURCES]
    if bad or not parts:
        raise argparse.ArgumentTypeError(f"unknown value(s) {bad or [value]}: use main, subagent, or main,subagent")
    return value


def limit_arg(value: str) -> int:
    """argparse type for ``--limit``: a whole number, 0 or more (0 = no limit)."""
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {value!r}") from None
    if n < 0:
        raise argparse.ArgumentTypeError(f"must be 0 or more (0 = no limit), not {n}")
    return n


ADVANCED_GROUP = "checks (advanced)"


def add_label_options(p, tail_default=0, call_default=None, tail_note=""):
    """The labelling options. ``call_default`` None makes ``--call-text-bytes`` follow ``--prefix-tail-bytes`` (the
    one cut both fields had before they were separate); ``tail_note`` is added to ``--prefix-tail-bytes``' help. The
    five settings of the two checks go in their own group, ``ADVANCED_GROUP``."""
    p.add_argument("--labels", default="errors,aborts",
                   help="which labels: 'errors' = failed tool calls (is_error) from Claude Code logs, 'aborts' = aborted "
                        "turns from Codex rollouts (default both, where the logs exist)")
    p.add_argument("--sources", default="main,subagent", type=sources_arg,
                   help="for failed tool calls: main, subagent, or main,subagent (the default); the planted control "
                        "reads main sessions only")
    p.add_argument("--only-sessions-with-error", action="store_true",
                   help="write a session's rows only if it has at least one positive (the default writes every "
                        "session; this filter raises the share of positives, so base rates read from it are inflated)")
    p.add_argument("--prefix-tail-bytes", type=int, default=tail_default,
                   help="add each row's last N bytes of prefix text, ending with the call, as prefix_tail (0 = none; "
                        "default %(default)s" + tail_note + ")")
    p.add_argument("--call-text-bytes", type=int, default=call_default,
                   help="add a tool call's own line, cut to its first N bytes, as call_text (0 = none; default "
                        + ("the same as --prefix-tail-bytes" if call_default is None else "%(default)s") + "; the "
                        "lexical floor reads a text's first 512 bytes)")
    p.add_argument("--write-texts", action="store_true",
                   help="also write texts.jsonl: each transcript's WHOLE text, results included; cut it at a row's "
                        "prefix_end_byte (prefix_text) before showing it to a model")
    p.add_argument("--limit", type=limit_arg, default=None,
                   help="only the first N sessions / rollouts, for a quick try (0 = no limit, the same as leaving it out)")
    p.add_argument("--check", action="store_true",
                   help="exit 3 unless the cut check passes, the planted control passes, and every file could be "
                        "pinned, read and parsed (a line that cannot be read as JSON, inside a file that was read, is "
                        "skipped and counted, and does not fail the check; a compressed file whose data ends early, or "
                        "holds damage that the decompressor finds, fails it, and so does a Codex rollout kept as "
                        ".jsonl.zst that is skipped because the zstandard package was missing). A planted control that "
                        "did not run (no main-session rows, for "
                        "example with --sources subagent, or too few sessions with a failed call for its folds) or "
                        "was uninformative (too few failed calls carry a marker) is not a pass and also exits 3, and "
                        "so does a run that found nothing to label (rows that --only-sessions-with-error leaves out count "
                        "as found); the reason is printed")
    p.add_argument("--progress", type=int, default=200, help="print progress every N sessions (0 = quiet)")
    checks = p.add_argument_group(ADVANCED_GROUP)          # printed after the main options in -h
    checks.add_argument("--marker-check", choices=["lenient", "strict"], default="lenient",
                        help="lenient (default): no result starts before its cut and no error marker sits in a frame "
                             "tag; strict: also no error-marker text in any non-result content before the cut, a "
                             "tool's name included")
    checks.add_argument("--control-rule", choices=["ceiling", "fixed"], default="ceiling",
                        help="ceiling (default): the planted control must reach --ceiling-fraction of the ceiling of its "
                             "two failure markers, or come within --se-allowance standard errors of it; fixed: it must reach "
                             "--control-bar")
    checks.add_argument("--ceiling-fraction", type=float, default=0.98, help="default %(default)s")
    checks.add_argument("--se-allowance", type=float, default=2.0,
                        help="the ceiling rule also passes within this many standard errors of the ceiling "
                             "(0 = off; default %(default)s)")
    checks.add_argument("--control-bar", type=float, default=0.95, help="default %(default)s")


def options_from_args(args) -> dict:
    """The keyword options of ``derive`` from parsed ``add_label_options`` arguments. Raises ValueError on a bad value."""
    labels = tuple(s.strip() for s in args.labels.split(",") if s.strip())
    bad = [s for s in labels if s not in LABEL_KINDS]
    if bad:
        raise ValueError(f"unknown --labels value(s) {bad}; use errors, aborts or both")
    if not labels:
        raise ValueError(f"--labels names no label ({args.labels!r}); use errors, aborts or both")
    if args.prefix_tail_bytes < 0:
        raise ValueError("--prefix-tail-bytes must be 0 or more")
    call_bytes = getattr(args, "call_text_bytes", None)
    if call_bytes is not None and call_bytes < 0:
        raise ValueError("--call-text-bytes must be 0 or more")
    if args.progress < 0:
        raise ValueError("--progress must be 0 or more")
    for flag, value, low, high in (("--ceiling-fraction", args.ceiling_fraction, 0.0, 1.0),
                                   ("--control-bar", args.control_bar, 0.5, 1.0)):
        if not low < value <= high:                          # nan fails both comparisons
            raise ValueError(f"{flag} must be above {low:g} and at most {high:g}, not {value:g}")
    if not 0 <= args.se_allowance <= 10:
        raise ValueError(f"--se-allowance must be between 0 and 10 standard errors, not {args.se_allowance:g}")
    return dict(labels=labels, sources=tuple(s.strip() for s in args.sources.split(",") if s.strip()),
                only_with_positive=args.only_sessions_with_error, tail_bytes=args.prefix_tail_bytes, call_bytes=call_bytes,
                write_texts=args.write_texts, limit=args.limit, progress=args.progress, marker_check=args.marker_check,
                control_rule=args.control_rule, ceiling_fraction=args.ceiling_fraction, control_bar=args.control_bar,
                se_allowance=args.se_allowance)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m agent_logs.derive_labels", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--snapshot", required=True,
                   help="a snapshot written by agent-logs (python -m agent_logs) or python -m agent_logs.archive_snapshot")
    p.add_argument("--claude-root", default=None, help="the folder that holds projects/ (usually ~/.claude)")
    p.add_argument("--codex-root", default=None, help="the Codex root the snapshot was made from")
    p.add_argument("--config", default=None, help="a roots file instead of --claude-root / --codex-root")
    p.add_argument("--out-dir", required=True, help="the folder to write rows and cards into")
    add_label_options(p)
    args = p.parse_args(argv)
    for flag, value in (("--snapshot", args.snapshot), ("--claude-root", args.claude_root),
                        ("--codex-root", args.codex_root), ("--config", args.config), ("--out-dir", args.out_dir)):
        if value is not None and not value.strip():      # as bash gives for an unset variable: --out-dir "$OUT"
            p.error(f"{flag} was given an empty name: name the folder or file")
    try:
        if args.claude_root or args.codex_root:
            cfg = roots_config(args.claude_root, args.codex_root)
        else:
            cfg = load_archives_config(args.config)
        manifest = load_snapshot(args.snapshot)
        cards = derive(manifest, cfg, args.out_dir, **options_from_args(args))
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for line in summary_lines(cards, args.out_dir):
        print(line)
    print(PRIVACY_NOTE)
    if args.check:
        reasons = check_failures(cards)
        if reasons:
            print("--check failed: " + "; ".join(reasons) + ".")
            return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
