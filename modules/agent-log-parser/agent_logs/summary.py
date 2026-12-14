"""What failed: a short summary of labelled rows that is safe to share.

    from agent_logs.summary import summarize_out, summary_lines
    for line in summary_lines(summarize_out("my_labels")):
        print(line)

It reads the rows ``agent-logs`` wrote (``tool_call_errors.jsonl``, and ``aborted_turns.jsonl`` when there is one)
and, when it is there, the card beside them, and gives counts and rates only: how many calls failed overall and in
main sessions against sub-agents, which tools failed most, what kind of failure it was, how concentrated the
failures are, how many rows hold an earlier parallel call's result, and, for shell calls, whose exit status each
call reports (``agent_logs.shell_status``): how many calls can record every failure, how many cannot and why, and
what the same programs' failure rates say about the failures that went unrecorded.

``details_out`` gives the part that is NOT safe to share: the same counts by program name, for your own eyes.

Safe to share means: no folder, project, session, file, agent or program names, no log text and no ids. A tool is named only
when its name is on ``BUILTIN_TOOLS``, a fixed list of tools built into Claude Code; every other tool (an MCP tool,
whose name carries its server's name, a custom tool, or a built-in tool newer than the list) is counted in one line,
``other tools (MCP and custom)``. Kinds of failure are fixed words mapped from the label-side fields
(``label_side.permission_decision``, ``no_match_substratum``, ``result_first_line_class``); a permission decision
of a kind not listed here is counted as "denied for another reason", never printed.
"""

import collections
import json
from pathlib import Path

from agent_logs.shell_status import SEEN, WHY

ROWS_NAME = "tool_call_errors.jsonl"
CARD_NAME = "tool_call_errors.card.json"
TURNS_NAME = "aborted_turns.jsonl"
TURNS_CARD_NAME = "aborted_turns.card.json"
SUMMARY_FILES = ("summary.txt", "summary.json")
DETAILS_FILE = "details.txt"                     # only with --details: program names, not safe to share
SEVERAL_LOGS = "session ids with more than one main log file"       # a log copied to a second project folder
SEVERAL_LOGS_MEANS = "each file is counted as a main session, so a call that the files share is counted once per file"
TOP_TOOLS = 8
TOP_SESSIONS = 5
OTHER_TOOLS = "other tools (MCP and custom)"

# tools built into Claude Code, named in the summary; any other name is folded into OTHER_TOOLS
BUILTIN_TOOLS = frozenset({
    "Agent", "Artifact", "AskUserQuestion", "Bash", "BashOutput", "CronCreate", "CronDelete", "CronList", "Edit",
    "EnterPlanMode", "EnterWorktree", "ExitPlanMode", "ExitWorktree", "Glob", "Grep", "KillBash", "KillShell",
    "ListAgents", "ListMcpResourcesTool", "LS", "Monitor", "MultiEdit", "NotebookEdit", "NotebookRead", "PowerShell",
    "Read", "ReadMcpResourceTool", "ReadNotifications", "ScheduleWakeup", "SendMessage", "Skill", "SlashCommand",
    "StructuredOutput", "Task", "TaskCreate", "TaskGet", "TaskList", "TaskOutput", "TaskStop", "TaskUpdate",
    "TodoRead", "TodoWrite", "ToolSearch", "WebFetch", "WebSearch", "Workflow", "Write",
})

# (key, plain words), in the order they are tried: the first that fits a failed call is its kind
FAILURE_KINDS = (
    ("permission_rule", "blocked by a permission rule"),
    ("user_rejected", "rejected by the user"),
    ("denied_other", "denied for another reason"),
    ("no_match", "a possible search with no match (grep, ls, find, ... exit code 1)"),
    ("exit_code", "the command exited non-zero (Exit code N)"),
    ("tool_use_error", "Claude Code refused or could not run the call (<tool_use_error>)"),
    ("empty", "an empty result marked as an error"),
    ("other", "another message (an interrupted call, a hook, a tool's own error text, ...)"),
)
_DENIALS = {"permission-rule": "permission_rule", "user-rejected": "user_rejected"}
STATUS_KINDS = ("exit_code", "no_match")         # the kinds of failure that are an exit status
SAME_PROGRAM_MIN_CALLS = 20
# the comparison's "not seen" side: reasons that say how the line was written, not what its author expected of the
# command (a fallback or a test is written because the command may fail)
SAME_PROGRAM_WHY = frozenset({"filter", "pipe", "sequence"})
TOP_PROGRAMS = 15
TOP_REFUSED = 6
# the check of the shell's options: lines that must end with status 0 in a default shell, recorded with a real exit code
CHECK_MIN_CALLS = 30
CHECK_MAX_SHARE = 0.01
CHECK_MIN_HITS = 3
CHECK_WORDS = {"holds": "holds", "does not hold": "does not hold", "too few calls": "too few calls to tell",
               "no exit codes": "cannot be made on these rows"}
SEEN_WORDS = (
    ("all", "every counted command's status reaches the call's"),
    ("some", "some counted commands' do, some do not"),
    ("none", "no counted command's does"),
    ("background", "run in the background (the tool's own flag)"),
    ("not_read", "not read"),
)
WHY_WORDS = {
    "filter": "piped into a filter (| tail, | head, | tee, ...)",
    "pipe": "piped into another command (| grep, ...)",
    "sequence": "another command runs after it (; or a new line)",
    "fallback": "a fallback swallows the failure (|| true, || echo ...)",
    "condition": "it is the test of an if, while or until",
    "loop": "it is in a loop's body (only the last pass counts)",
    "background": "sent to the background (&)",
    "negated": "negated (!)",
}
NOT_READ_WORDS = {"powershell": "PowerShell", "syntax": "could not be parsed", "empty": "no command",
                  "no_command": "no command", "status_used": "the line reads a saved exit status ($?, wait $!)",
                  "unsupported": "a construct not followed"}
DETAILS_NOTE = ("From your logs: program and script names can identify your work. For your own eyes, not for "
                "sharing.")


def tool_label(name) -> str:
    """The name to show for a tool: its own when it is on ``BUILTIN_TOOLS``, else ``OTHER_TOOLS``."""
    return name if name in BUILTIN_TOOLS else OTHER_TOOLS


def failure_kind(label_side) -> str:
    """The ``FAILURE_KINDS`` key of a failed call, from its row's ``label_side`` fields."""
    ls = label_side or {}
    denial = ls.get("permission_decision")
    if denial:
        return _DENIALS.get(denial, "denied_other")
    if ls.get("no_match_substratum"):
        return "no_match"
    first = ls.get("result_first_line_class")
    return first if first in ("exit_code", "tool_use_error", "empty") else "other"


class FailureTally:
    """Counts over tool-call rows, added one at a time; ``to_dict`` gives the shareable summary."""

    def __init__(self):
        self.calls = collections.Counter()          # source -> calls
        self.failed = collections.Counter()         # source -> failed calls
        self.tool_calls = collections.Counter()     # shown name -> calls
        self.tool_failed = collections.Counter()
        self.kinds = collections.Counter()
        self.by_group = collections.Counter()       # group -> failed calls (the ids never leave this object)
        self.groups = set()
        self.sibling_rows = 0
        self.other_names = set()
        # shell calls, by whose exit status they report (the `shell` field; rows written before it have none)
        self.shell_seen = {k: collections.Counter() for k in SEEN}       # calls / failed / by_status
        self.shell_why = {"none": collections.Counter(), "some": collections.Counter()}
        self.shell_not_read = collections.Counter()
        self.programs = {}                           # (program, subcommand) -> counts; the names never leave to_dict
        self.zero_calls = self.zero_coded = 0        # lines that must end with 0 in a default shell; with a failing code
        self.pipe_calls = self.pipe_coded = 0        # lines whose status is a pure filter's; with a failing code
        self.exit_codes_known = 0                    # shell rows that carry label_side.exit_code at all
        self.first_calls = collections.Counter()     # the line's first command -> calls
        self.first_refused = collections.Counter()   # ... -> calls Claude Code refused to run

    def add(self, row):
        source = row.get("source") or "main"
        failed = bool(row.get("label"))
        name = row.get("tool_name")
        shown = tool_label(name)
        if shown == OTHER_TOOLS:
            self.other_names.add(name)
        self.calls[source] += 1
        self.tool_calls[shown] += 1
        self.groups.add(row.get("group_id"))
        if (row.get("sibling_results_in_prefix") or 0) > 0:
            self.sibling_rows += 1
        kind = failure_kind(row.get("label_side")) if failed else None
        if failed:
            self.failed[source] += 1
            self.tool_failed[shown] += 1
            self.kinds[kind] += 1
            self.by_group[row.get("group_id")] += 1
        shell = row.get("shell")
        if isinstance(shell, dict) and shell.get("seen") in self.shell_seen:
            self._add_shell(shell, failed, kind, row.get("label_side") or {})

    def _add_shell(self, shell, failed, kind, label_side):
        seen = shell["seen"]
        by_status = kind in STATUS_KINDS
        if "exit_code" in label_side:
            self.exit_codes_known += 1
            code = label_side["exit_code"]
            failing = isinstance(code, int) and (code == 1 or 3 <= code <= 127)
            if shell.get("always_zero"):
                self.zero_calls += 1
                self.zero_coded += failing
            if shell.get("filter_status"):
                self.pipe_calls += 1
                self.pipe_coded += failing
        c = self.shell_seen[seen]
        c["calls"] += 1
        c["failed"] += failed
        c["by_status"] += by_status
        if seen == "not_read":
            self.shell_not_read[shell.get("not_read") or "syntax"] += 1
            return
        if seen in self.shell_why:
            for why in shell.get("why") or ():
                self.shell_why[seen][why] += 1
        self.first_calls[shell.get("first_program") or ""] += 1
        self.first_refused[shell.get("first_program") or ""] += kind == "tool_use_error"
        p = self.programs.setdefault((shell.get("program") or "", shell.get("subcommand") or ""),
                                     collections.Counter())
        p["calls"] += 1
        p["failed"] += failed
        p["by_status"] += by_status
        p["refused"] += kind == "tool_use_error"
        p["blocked"] += kind in ("permission_rule", "user_rejected", "denied_other")
        p["seen_" + seen] += 1
        plain = seen == "all" or (seen == "none" and set(shell.get("why") or ()) <= SAME_PROGRAM_WHY)
        if shell.get("work_commands") == 1 and plain:                         # the same-program comparison
            p["one_" + seen] += 1
            p["one_" + seen + "_by_status"] += by_status

    def same_program(self, min_calls=SAME_PROGRAM_MIN_CALLS):
        """Among calls of one work command: the programs (with their subcommand) run at least ``min_calls`` times
        with their status seen and as often without, the failures by exit status recorded when it is not seen, and
        the number the same programs' rate when seen would give. None when no program qualifies."""
        strata = [p for p in self.programs.values() if p["one_all"] >= min_calls and p["one_none"] >= min_calls]
        if not strata:
            return None
        seen_calls, seen_failed = sum(p["one_all"] for p in strata), sum(p["one_all_by_status"] for p in strata)
        return {"min_calls": min_calls, "programs": len(strata), "seen_calls": seen_calls,
                "seen_failed_by_exit_status": seen_failed,
                "not_seen_calls": sum(p["one_none"] for p in strata),
                "not_seen_failed_by_exit_status": sum(p["one_none_by_status"] for p in strata),
                "expected_at_the_seen_rate": sum(p["one_none"] * p["one_all_by_status"] / p["one_all"] for p in strata)}

    def default_shell_check(self) -> dict:
        """Whether the logs show a shell that did not report like a bash with default options, which every class
        of the block assumes. Two kinds of line end with status 0 in such a shell: those that end in ``echo`` or
        ``true`` after other commands (``shell.always_zero``; a failing exit code on one suggests ``set -e``) and
        those that end in one pipeline into filters that do not fail on their own (``shell.filter_status``; a
        failing exit code suggests ``pipefail``). A failing exit code is 1, or 3 to 127. 2 is left out because bash
        also gives it for a line it cannot parse (it runs the lines before the bad one, then stops), so a command
        that itself exits with 2, as ``make`` does, cannot show here; 128 and above is a signal (a time-out, a kill).

        ``verdict`` is ``does not hold`` (in either kind, at least ``CHECK_MIN_HITS`` such calls making up
        ``CHECK_MAX_SHARE`` of them or more), ``too few calls`` (either kind has fewer than ``CHECK_MIN_CALLS``),
        ``no exit codes`` (rows written before the code was kept) or ``holds``: each kind has at least
        ``CHECK_MIN_CALLS`` and neither reaches that bar. With
        no such call at all the block says the logs show nothing against a default shell, which is not proof of
        one; with some under the bar it gives the counts and says the classes are kept."""
        pairs = ((self.zero_calls, self.zero_coded), (self.pipe_calls, self.pipe_coded))
        if not self.exit_codes_known:
            verdict = "no exit codes"
        elif any(k >= CHECK_MIN_HITS and k >= CHECK_MAX_SHARE * n for n, k in pairs):
            verdict = "does not hold"
        elif any(n < CHECK_MIN_CALLS for n, _k in pairs):
            verdict = "too few calls"
        else:
            verdict = "holds"
        return {"calls_that_must_end_with_0": self.zero_calls, "recorded_with_a_failing_exit_code": self.zero_coded,
                "pipelines_into_a_filter": self.pipe_calls,
                "pipelines_recorded_with_a_failing_exit_code": self.pipe_coded, "verdict": verdict}

    def shell_dict(self):
        """The shareable shell block (counts only), or None when no row carries the ``shell`` field."""
        calls = sum(c["calls"] for c in self.shell_seen.values())
        if not calls:
            return None
        return {"calls": calls, "default_shell_check": self.default_shell_check(),
                "seen": {k: {"calls": c["calls"], "failed": c["failed"], "failed_by_exit_status": c["by_status"],
                             "rate": c["failed"] / c["calls"]}
                         for k, c in self.shell_seen.items() if c["calls"]},
                "why": {k: {w: c[w] for w in WHY if c[w]} for k, c in self.shell_why.items()},
                "not_read": dict(sorted(self.shell_not_read.items())),
                "same_program": self.same_program()}

    def details(self, top=TOP_PROGRAMS) -> dict:
        """Shell calls by program, most failures first: NOT safe to share (program and script names)."""
        order = sorted(self.programs.items(), key=lambda kv: (-kv[1]["failed"], -kv[1]["calls"], kv[0]))
        rows = [{"program": prog, "subcommand": sub, "calls": p["calls"], "failed": p["failed"],
                 "rate": p["failed"] / p["calls"], "failed_by_exit_status": p["by_status"],
                 "refused_by_claude_code": p["refused"], "blocked_or_rejected": p["blocked"],
                 "seen": {k: p["seen_" + k] for k in ("all", "some", "none", "background") if p["seen_" + k]}}
                for (prog, sub), p in order[:top]]
        rest = order[top:]
        refused = [{"first_program": name, "calls": self.first_calls[name], "refused": n}
                   for name, n in sorted(self.first_refused.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_REFUSED] if n]
        return {"private": DETAILS_NOTE, "programs": rows, "programs_in_all": len(order), "refused": refused,
                "other_programs": {"programs": len(rest), "calls": sum(p["calls"] for _k, p in rest),
                                   "failed": sum(p["failed"] for _k, p in rest)}}

    def to_dict(self, card=None, top_tools=TOP_TOOLS, top_sessions=TOP_SESSIONS) -> dict:
        calls, failed = sum(self.calls.values()), sum(self.failed.values())

        def part(n, k):
            return {"calls": n, "failed": k, "rate": k / n if n else None}

        builtin = sorted((t for t in self.tool_calls if t != OTHER_TOOLS),
                         key=lambda t: (-self.tool_failed[t], -self.tool_calls[t], t))
        shown, rest = builtin[:top_tools], builtin[top_tools:]
        tools = [dict(part(self.tool_calls[t], self.tool_failed[t]), tool=t,
                      share_of_failures=self.tool_failed[t] / failed if failed else None) for t in shown]
        if rest:
            n, k = sum(self.tool_calls[t] for t in rest), sum(self.tool_failed[t] for t in rest)
            tools.append(dict(part(n, k), tool=f"{len(rest)} more built-in tools",
                              share_of_failures=k / failed if failed else None))
        if self.tool_calls[OTHER_TOOLS]:
            n, k = self.tool_calls[OTHER_TOOLS], self.tool_failed[OTHER_TOOLS]
            tools.append(dict(part(n, k), tool=OTHER_TOOLS, share_of_failures=k / failed if failed else None,
                              distinct_tools=len(self.other_names)))
        kinds = [{"kind": key, "words": words, "failed": self.kinds[key],
                  "share_of_failures": self.kinds[key] / failed if failed else None}
                 for key, words in FAILURE_KINDS if self.kinds[key]]
        top = sorted(self.by_group.values(), reverse=True)[:top_sessions]
        out = {
            "calls": calls, "failed": failed, "rate": failed / calls if calls else None,
            "main": part(self.calls["main"], self.failed["main"]),
            "subagent": part(self.calls["subagent"], self.failed["subagent"]),
            "tools": tools, "kinds": kinds,
            "sessions_with_rows": len(self.groups), "sessions_with_a_failure": len(self.by_group),
            "top_sessions": len(top), "top_sessions_share_of_failures": sum(top) / failed if failed else None,
            "rows_with_an_earlier_parallel_result": self.sibling_rows,
        }
        shell = self.shell_dict()
        if shell:
            out["shell"] = shell
        if card:
            c = card.get("counts", {})
            failed_files = collections.Counter(
                "deleted" if str(f.get("error", "")).startswith("FileNotFoundError") else "other"
                for f in card.get("files_failed", []))
            out.update({
                "main_sessions_read": c.get("main_files_parsed", 0),
                "main_sessions_with_a_tool_call": c.get("main_sessions_with_calls", 0),
                "subagent_logs_read": c.get("subagent_files_parsed", 0),
                "files_unreadable_at_pin": c.get("files_unreadable_at_pin", 0),
                "files_deleted_since_the_pin": failed_files["deleted"],
                "files_changed_or_unreadable_since_the_pin": failed_files["other"],
                "files_failed_to_parse": len(card.get("files_failed_to_parse", [])),
                "limit": card.get("limit"),
                "only_sessions_with_error": bool(card.get("only_sessions_with_positive")),
            })
            if c.get("session_ids_with_several_main_logs"):         # present only when there is one
                out["session_ids_with_several_main_logs"] = c["session_ids_with_several_main_logs"]
        return out


def _read_jsonl(path):
    """The rows of a file this tool wrote, one JSON object a line; a line that is not UTF-8 text, or that holds
    more than white space and is not one such object, ends the read with an error that names the file and the line."""
    with open(path, "rb") as fh:
        for n, raw in enumerate(fh, 1):
            try:
                line = raw.decode("utf-8")
            except UnicodeDecodeError as e:
                raise ValueError(f"{Path(path).name}, line {n}: holds bytes that are not UTF-8 text ({e.reason}); the "
                                 f"file is damaged, or was not written by this tool") from None
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as e:
                raise ValueError(f"{Path(path).name}, line {n}: cannot be read as JSON ({e}); the file is damaged, "
                                 f"or was not written by this tool") from None
            if not isinstance(row, dict):
                raise ValueError(f"{Path(path).name}, line {n}: holds JSON that is not an object; the file is "
                                 f"damaged, or was not written by this tool")
            yield row


def _read_card(path):
    path = Path(path)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError as e:
        raise ValueError(f"{path.name}: cannot be read as JSON ({e}); the file is damaged, or was not written by "
                         f"this tool") from None


def summarize_rows(rows_path, card=None) -> dict:
    """The summary of one ``tool_call_errors.jsonl`` (any file of such rows). ``card`` (a dict, or the path of a
    ``tool_call_errors.card.json``) adds the session counts, the log files that could not be read when the logs
    were pinned (``files_unreadable_at_pin``), the pinned files that were not found (the key
    ``files_deleted_since_the_pin``: deleted or moved since the pin, or the pin was made from another folder) and
    the run's filters."""
    tally = FailureTally()
    for row in _read_jsonl(rows_path):
        tally.add(row)
    if card is not None and not isinstance(card, dict):
        card = _read_card(card)
    return tally.to_dict(card)


def details_rows(rows_path) -> dict:
    """Shell calls by program for one ``tool_call_errors.jsonl``: NOT safe to share (``FailureTally.details``)."""
    tally = FailureTally()
    for row in _read_jsonl(rows_path):
        tally.add(row)
    return tally.details()


def details_out(out_dir) -> dict:
    """``details_rows`` of an ``agent-logs`` output folder."""
    path = Path(out_dir) / ROWS_NAME
    if not path.is_file():
        raise FileNotFoundError(f"no {ROWS_NAME} in {out_dir}: run agent-logs with --out {out_dir} first")
    return details_rows(path)


class TurnTally:
    """Counts over Codex turn rows, added one at a time."""

    def __init__(self):
        self.turns = self.aborted = 0
        self.rollouts, self.roots = set(), set()

    def add(self, row):
        self.turns += 1
        self.aborted += bool(row.get("label"))
        self.rollouts.add(row.get("session_id"))
        self.roots.add(row.get("group_id"))

    def to_dict(self) -> dict:
        return {"turns": self.turns, "aborted": self.aborted, "rate": self.aborted / self.turns if self.turns else None,
                "rollouts": len(self.rollouts), "root_threads": len(self.roots)}


def summarize_turns(rows_path) -> dict:
    """Aborted Codex turns: counts only."""
    tally = TurnTally()
    for row in _read_jsonl(rows_path):
        tally.add(row)
    return tally.to_dict()


def summary_of(tool_calls=None, turns=None, card=None) -> dict:
    """The summary from tallies filled row by row (``FailureTally``, ``TurnTally``), as ``summarize_out`` gives it
    from an output folder: for a run that writes no rows."""
    return {"tool_calls": tool_calls.to_dict(card) if tool_calls is not None else None,
            "aborted_turns": turns.to_dict() if turns is not None else None, "safe_to_share": SAFE_NOTE}


def summarize_out(out_dir) -> dict:
    """The summary of an ``agent-logs`` output folder, read from its rows and cards (the logs are not read)."""
    out_dir = Path(out_dir)
    result = {"tool_calls": None, "aborted_turns": None}
    if (out_dir / ROWS_NAME).is_file():
        result["tool_calls"] = summarize_rows(out_dir / ROWS_NAME, _read_card(out_dir / CARD_NAME))
    if (out_dir / TURNS_NAME).is_file():
        result["aborted_turns"] = summarize_turns(out_dir / TURNS_NAME)
    if result["tool_calls"] is None and result["aborted_turns"] is None:
        raise FileNotFoundError(f"no {ROWS_NAME} or {TURNS_NAME} in {out_dir}: run agent-logs with --out {out_dir} "
                                f"first")
    result["safe_to_share"] = SAFE_NOTE
    return result


SAFE_NOTE = ("Counts only: no folder, project, session or file names and no log text. Tools that are not on this "
             "tool's list of Claude Code's built-in tools (MCP tools, whose names carry a server name, custom tools, "
             "and any newer built-in tool) are counted together as \"other tools (MCP and custom)\".")


def _n(k) -> str:
    return f"{k:,}"


def _pct(x, digits=1) -> str:
    return "n/a" if x is None else f"{100.0 * x:.{digits}f} %"


def summary_lines(summary) -> list:
    """The printed block of ``summarize_out``'s result (or of a ``summarize_rows`` result alone), as lines."""
    if "tool_calls" not in summary and "aborted_turns" not in summary:
        summary = {"tool_calls": summary, "aborted_turns": None}
    out = ["What failed (safe to paste: counts only, no folder, project, session or file names and no log text;",
           "tools that are not built into Claude Code, such as MCP tools, are counted in one line)"]
    s = summary.get("tool_calls")
    if s:
        notes = []
        if s.get("limit"):
            notes.append("only the first session was read (--limit)" if s["limit"] == 1 else
                         f"only the first {_n(s['limit'])} sessions were read (--limit)")
        if s.get("only_sessions_with_error"):
            notes.append("only sessions with a failed call were written, so every rate below is inflated")
        out += [f"  NOTE: {n}" for n in notes]
        w = max(len(_n(s["calls"])), 6)
        lw = 26
        out.append(f"  {'tool calls with a result':<{lw}}{_n(s['calls']):>{w}}   failed {_n(s['failed']):>7}"
                   f"   {_pct(s['rate'], 2):>8}")
        for key, words in (("main", "in main sessions"), ("subagent", "in sub-agents")):
            p = s[key]
            if p["calls"]:
                out.append(f"    {words:<{lw - 2}}{_n(p['calls']):>{w}}   failed {_n(p['failed']):>7}"
                           f"   {_pct(p['rate'], 2):>8}")
        if s["failed"]:
            tw = max([len(t["tool"]) for t in s["tools"]] + [len("tool")])
            out.append("")
            out.append(f"  {'tool':<{tw + 2}}   failed      calls      rate   share of failures")
            for t in s["tools"]:
                out.append(f"    {t['tool']:<{tw}}   {_n(t['failed']):>6}  {_n(t['calls']):>9}  {_pct(t['rate']):>8}"
                           f"   {_pct(t['share_of_failures']):>8}")
            kinds = sorted(s["kinds"], key=lambda k: -k["failed"])
            kw = max(len(k["words"]) for k in kinds)
            out.append("")
            out.append(f"  {'kind of failure':<{kw + 2}}   failed   share")
            for k in kinds:
                out.append(f"    {k['words']:<{kw}}   {_n(k['failed']):>6}  {_pct(k['share_of_failures']):>7}")
            out.append("")
            top = ("the session with the most failures holds" if s["top_sessions"] == 1 else
                   f"the {s['top_sessions']} sessions with the most failures hold")
            out.append(f"  {top} {_pct(s['top_sessions_share_of_failures'])} of them")
            out.append(f"  {_n(s['sessions_with_a_failure'])} of {_n(s['sessions_with_rows'])} "
                       f"{'session' if s['sessions_with_rows'] == 1 else 'sessions'} had a failure "
                       f"(a session counts its sub-agents)")
        elif s["calls"]:
            out.append("  no call failed")
        if s["calls"]:
            sib = s["rows_with_an_earlier_parallel_result"]
            out.append(f"  {_n(sib)} {'call' if sib == 1 else 'calls'} ({_pct(sib / s['calls'])}) "
                       f"{'has' if sib == 1 else 'have'} an earlier parallel call's result in "
                       f"{'its' if sib == 1 else 'their'} text (field sibling_results_in_prefix)")
        if "main_sessions_read" in s:
            read, used = s["main_sessions_read"], s["main_sessions_with_a_tool_call"]
            line = f"  main sessions read: {_n(read)}; {_n(used)} made a tool call that has a result"
            if read > used:
                line += f", the other {_n(read - used)} made none, so they give no rows"
            out.append(line)
            if s.get("session_ids_with_several_main_logs"):
                out.append(f"  {SEVERAL_LOGS}: {_n(s['session_ids_with_several_main_logs'])} ({SEVERAL_LOGS_MEANS})")
            if s.get("files_unreadable_at_pin"):
                out.append(f"  log files that could not be read when the logs were pinned, so not read: "
                           f"{_n(s['files_unreadable_at_pin'])}")
            gone, other = s["files_deleted_since_the_pin"], s["files_changed_or_unreadable_since_the_pin"]
            if gone:
                out.append(f"  log files in the pin that were not found, so not read: {_n(gone)} (deleted or moved "
                           f"since the pin, or the pin was made from another folder)")
            if other:
                out.append(f"  log files changed or unreadable since the pin, so not read: {_n(other)}")
            if s.get("files_failed_to_parse"):
                out.append(f"  log files that failed to parse: {_n(s['files_failed_to_parse'])}")
        if s.get("shell"):
            out += [""] + shell_lines(s["shell"])
    t = summary.get("aborted_turns")
    if t:
        out.append(f"  Codex turns that ended: {_n(t['turns'])}, aborted {_n(t['aborted'])} ({_pct(t['rate'], 2)}), "
                   f"in {_n(t['rollouts'])} {'rollout' if t['rollouts'] == 1 else 'rollouts'}")
    return out


def shell_lines(shell) -> list:
    """The printed block of a summary's ``shell`` part: whose exit status the shell calls report."""
    calls = shell["calls"]
    out = ["Exit status of shell calls (Bash; PowerShell calls are counted as not read), read from each call's own",
           "text. A shell reports the status of the last stage of the last command it ran, so a failure can go",
           "unrecorded: `pytest | tail` reports tail's status. (Counted: the command each pipeline starts with,",
           "or the next stage when the first only feeds it (echo, cat, ...), unless it only sets up, reports or",
           "tests, such as cd, echo and [ ], or is a fallback to the right of ||. In `pytest | tail` that is",
           "pytest. A command inside bash -c \"...\", a function or a $(...) argument is not read.)"]
    words = dict(SEEN_WORDS)
    nr = shell.get("not_read") or {}
    parts = collections.Counter()
    for reason, n in nr.items():
        parts[NOT_READ_WORDS.get(reason, "could not be parsed")] += n
    lw = max(len(words[k]) for k, _w in SEEN_WORDS if k in shell["seen"]) + 2
    w = max(len(_n(calls)), 6)
    out.append(f"  {'shell calls':<{lw + 2}}{_n(calls):>{w}}")
    for key, _words in SEEN_WORDS:
        c = shell["seen"].get(key)
        if c:
            out.append(f"    {words[key]:<{lw}}{_n(c['calls']):>{w}}  {_pct(c['calls'] / calls):>7}   failed "
                       f"{_n(c['failed']):>6}  {_pct(c['rate'], 2):>7}")
    if parts:
        out.append("      not read: " + "; ".join(f"{k} {_n(v)}" for k, v in parts.most_common()))
    check = shell.get("default_shell_check") or {"verdict": "no exit codes"}
    verdict = check["verdict"]
    n0, k0 = check.get("calls_that_must_end_with_0", 0), check.get("recorded_with_a_failing_exit_code", 0)
    n1, k1 = check.get("pipelines_into_a_filter", 0), check.get("pipelines_recorded_with_a_failing_exit_code", 0)
    kinds = (f"{_n(n0)} {'call ends' if n0 == 1 else 'calls end'} in echo or true after other commands, and "
             f"{_n(n1)} {'ends' if n1 == 1 else 'end'} in")
    bar = f"{CHECK_MIN_HITS} calls or more that make up {round(CHECK_MAX_SHARE * 100)} % or more of a kind"
    if verdict == "does not hold":
        out += [f"  WARNING: {kinds}",
                "  one pipeline into a filter (tail, head, wc, ...). A bash that starts with default options ends all",
                f"  of them with status 0, but {_n(k0)} of the first kind and {_n(k1)} of the second were recorded "
                f"with a failing",
                "  exit code (1, or 3 to 127). So this shell does not report like one: `set -e` or `pipefail` may be on",
                "  from the start (Claude Code applies the shell options it captures from the rc file), or the shell is",
                "  not bash. The classes above assume default options, so the share of calls whose commands' failures",
                "  can be recorded cannot be read from them. (A failed command can still go unrecorded.)"]
        return out
    if verdict == "holds":
        out += [f"  check of the shell's options: {kinds}",
                "  one pipeline into a filter (tail, head, wc, ...). A bash that starts with default options ends all",
                f"  of them with status 0; {_n(k0)} of the first kind and {_n(k1)} of the second were recorded with a "
                f"failing exit",
                "  code (1, or 3 to 127). `set -e` already on gives the first kind such codes (together with `pipefail`",
                "  when the failing command is piped), and `pipefail` the second."]
        if k0 or k1:
            out += [f"  That is under this check's bar ({bar}), so the classes above,",
                    "  which assume default options, are kept."]
        else:
            out += ["  The classes above assume default options; the logs show nothing against it."]
    elif verdict == "too few calls":
        out += [f"  check of the shell's options: {kinds}",
                f"  one pipeline into a filter. Under {CHECK_MIN_CALLS} of a kind is too few to tell whether the shell "
                f"starts with default",
                f"  options ({_n(k0)} of the first kind and {_n(k1)} of the second were recorded with a failing exit "
                f"code). The classes",
                "  above assume that it does: `set -e` or `pipefail` already on would change them."]
    else:
        out += ["  check of the shell's options: not made (these rows were written before exit codes were kept). The "
                "classes",
                "  above assume a shell that starts with default options."]
    why = collections.Counter()
    for per_class in (shell.get("why") or {}).values():
        why.update(per_class)
    if why:
        ww = max(len(WHY_WORDS[k]) for k in why) + 2
        out.append("  why a command's status does not reach the call's (calls with such a command; a call can have "
                   "several)")
        for key, n in why.most_common():
            out.append(f"    {WHY_WORDS[key]:<{ww}}{_n(n):>{w}}")
    sp = shell.get("same_program")
    if sp:
        seen_rate = sp["seen_failed_by_exit_status"] / sp["seen_calls"]
        cw = max(len(_n(sp["seen_calls"])), len(_n(sp["not_seen_calls"])))
        fw = max(len(_n(sp["seen_failed_by_exit_status"])), len(_n(sp["not_seen_failed_by_exit_status"])))
        out += [f"  the same programs, status seen and not seen (calls of one command; {_n(sp['programs'])} "
                f"{'program' if sp['programs'] == 1 else 'programs'}, each with its subcommand,",
                f"  ran at least {sp['min_calls']} times each way; not seen here means piped, or with another command "
                f"after it):",
                f"    status seen      {_n(sp['seen_calls']):>{cw}} calls   {_n(sp['seen_failed_by_exit_status']):>{fw}} "
                f"failed by exit status   {_pct(seen_rate, 2)}",
                f"    status not seen  {_n(sp['not_seen_calls']):>{cw}} calls   "
                f"{_n(sp['not_seen_failed_by_exit_status']):>{fw}} recorded as failed by exit status; at each "
                f"program's seen rate, {_n(round(sp['expected_at_the_seen_rate']))} would be",
                "  (An estimate: it assumes that whether a run is piped, followed by another command or guarded by",
                "  `|| exit` has nothing to do with whether it fails.)"]
    full = shell["seen"].get("all", {"calls": 0})["calls"]
    lead = "So" if verdict == "holds" else "If the shell starts with default options, then"
    out += [f"  {lead} for shell calls a failed command can go unrecorded: every counted command's status",
            f"  reaches the call's in {_pct(full / calls)} of them."]
    return out


def details_lines(details) -> list:
    """The printed block of ``FailureTally.details`` (``details_out``): shell calls by program. Not for sharing."""
    out = ["Details: shell calls by program, most failures first. " + details["private"]]
    rows = details["programs"]
    if not rows:
        return out + ["  no shell call was read"]
    names = [(r["program"] or "(none)") + (" " + r["subcommand"] if r["subcommand"] else "") for r in rows]
    nw = max(len(x) for x in names + ["program"])
    out.append(f"  {'program':<{nw}}    calls   failed     rate   by exit status   refused   blocked   "
               f"status seen: all / some / none / background")
    for name, r in zip(names, rows):
        s = r["seen"]
        out.append(f"  {name:<{nw}}  {_n(r['calls']):>7}  {_n(r['failed']):>7}  {_pct(r['rate']):>7}   "
                   f"{_n(r['failed_by_exit_status']):>14}   {_n(r['refused_by_claude_code']):>7}   "
                   f"{_n(r['blocked_or_rejected']):>7}   "
                   f"{_n(s.get('all', 0))} / {_n(s.get('some', 0))} / {_n(s.get('none', 0))} / "
                   f"{_n(s.get('background', 0))}")
    other = details["other_programs"]
    if other["programs"]:
        out.append(f"  {_n(other['programs'])} more programs: {_n(other['calls'])} calls, {_n(other['failed'])} failed")
    out.append("  refused = Claude Code did not run the call (<tool_use_error>); blocked = a permission rule, the user "
               "or another denial stopped it.")
    if details.get("refused"):
        out.append(f"  calls Claude Code refused to run, by the command the line starts with (at most {TOP_REFUSED}, those "
                   f"with the most):")
        for r in details["refused"]:
            out.append(f"    {r['first_program'] or '(none)':<{nw}}  {_n(r['refused']):>7} of {_n(r['calls'])} calls")
    return out


def write_details(out_dir, details) -> Path:
    """Write ``details.txt`` (the printed block of ``details``) into ``out_dir``; return its path."""
    from agent_logs.archive_snapshot import atomic_write
    path = Path(out_dir) / DETAILS_FILE
    atomic_write(path, "\n".join(details_lines(details)) + "\n", text=True)
    return path


def write_summary(out_dir, summary) -> list:
    """Write ``summary.txt`` (the printed block) and ``summary.json`` into ``out_dir``; return their paths."""
    from agent_logs.archive_snapshot import atomic_write
    out_dir = Path(out_dir)
    txt, js = out_dir / SUMMARY_FILES[0], out_dir / SUMMARY_FILES[1]
    atomic_write(txt, "\n".join(summary_lines(summary)) + "\n", text=True)
    atomic_write(js, json.dumps(summary, indent=1, sort_keys=True) + "\n", text=True)
    return [txt, js]
