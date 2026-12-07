"""Agent log parser: Claude Code and Codex session logs into events, and tool calls into labelled rows.

    from agent_logs import label_my_logs, summarize_out

    from agent_logs import read_my_logs, read_command

The pieces are importable from here: pin a set of log files by digest, parse a session into events with byte
spans, derive one row per tool call with the text cut at the call, check the result with a planted control,
read whose exit status a shell command line reports (``read_command``), summarise what failed and what the logs
could not record (counts only, safe to share), and run the lexical floor on each call's own text (``run_floor``;
it needs the separate lexical-floor module, imported only when called). ``read_my_logs`` does all of it and writes
nothing; ``label_my_logs`` writes the rows.
"""
from agent_logs.archive_snapshot import (
    build_snapshot, load_snapshot, read_pinned, roots_config, snapshot_rows, write_snapshot,
)
from agent_logs.cc_events import Event, parse_file, parse_pinned, parse_session, SessionEvents
from agent_logs.codex_events import parse_rollout
from agent_logs.derive_labels import (
    derive, judge_planted_control, planted_control, planted_control_verdict, prefix_text, tool_call_rows, turn_rows,
)
from agent_logs.floor_check import run_floor
from agent_logs.label import label_my_logs, read_my_logs
from agent_logs.shell_status import NotRead, read_command, read_commands, shell_field
from agent_logs.summary import details_out, summarize_out, summarize_rows, write_summary

__version__ = "0.5.0"
__all__ = [
    "build_snapshot", "derive", "details_out", "Event", "judge_planted_control", "label_my_logs", "load_snapshot",
    "NotRead", "parse_file", "parse_pinned", "parse_rollout", "parse_session", "planted_control", "planted_control_verdict",
    "prefix_text", "read_command", "read_commands", "read_my_logs", "read_pinned", "roots_config", "run_floor",
    "SessionEvents", "shell_field", "snapshot_rows", "summarize_out", "summarize_rows", "tool_call_rows", "turn_rows",
    "write_snapshot", "write_summary",
]
