"""Claude Code session logs -> a table of events, a one-symbol-per-event token stream, and a rendered text with
the byte span of every event in it.

One Claude Code log (``<session-uuid>.jsonl[.gz]``, or a sub-agent's ``agent-*.jsonl[.gz]``) becomes a
``SessionEvents``: an ordered event table (one row per content block kept), a token per event, the rendered
text, and an event -> byte-span map into that text, so any cut point can be stated as a byte offset.

What is kept. Only records of type ``user`` and ``assistant``; every other record type (``summary``,
``attachment``, ``system``, the request copies some versions write as ``api-request-blob``, ...) is dropped
and counted in ``stats["dropped_by_type"]``. ``thinking`` blocks are dropped and counted. In a main log,
side-chain records (``isSidechain``) are dropped and counted; a sub-agent log is parsed as its OWN event
sequence (``source="subagent"``, tagged with the parent session id), never interleaved into the parent's.
Inside a tool result only text is kept: images, documents and other non-text items are dropped and counted
in ``stats["result_items_dropped"]`` (an image-only result renders as an empty result). Other content blocks
(images in user messages, ``redacted_thinking``, ``server_tool_use`` and its results, ...) are not rendered;
they are counted by type in ``stats["unknown_block_types"]``. A record that cannot be turned into events (a text
that is not a string, an id that is a list, ...) is skipped whole and counted in ``stats["bad_lines"]`` and
``stats["malformed_records"]``, and the rest of the log is parsed. ``stats["dangling_tool_uses"]`` counts calls
that no result answers, per call.

The rendered text, one line per event, joined by a single newline (no trailing newline)::

    [user] <text>                 user text (a plain string, or a text block)
    [claude] <text>               assistant text
    [tool_use:NAME] <json input>  the call's input as compact JSON
    [tool_result:NAME] <text>     the result's text items joined by newlines; NAME is the matching call's

A text that holds a lone UTF-16 surrogate (a broken ``\\ud83d`` escape in the log) cannot be written as UTF-8;
such characters are replaced by U+FFFD and counted in ``stats["surrogates_replaced"]``.

Small taxonomies, computed per event (never the label):

* ``arg_kind`` of a call's input: ``command`` (has a ``command`` key) > ``path`` (has ``file_path``, ``path``,
  ``notebook_path`` or ``filePath``) > ``text`` (a plain string, or a dict whose only key is one of
  ``prompt``, ``query``, ``pattern``, ``description``, ``url``, ``skill``, ``message``, ``content``, ``text``)
  > ``json`` (anything else); ``none`` when the input is missing or empty.
* ``result_class`` of a result: ``error`` when its ``is_error`` flag is true, else ``empty`` when its text is
  blank, else ``ok``. It reads the result, so it describes the outcome, not what came before it.
* ``size_bucket``: 0 for 0 bytes, else ``min(15, bit_length(bytes))``.

``project_class(folder_name)`` is a rough guess from the folder NAME alone, tuned on one person's folders:
``harness_test`` when the lower-cased name (with any ``--claude-worktrees-...`` suffix removed, so a worktree
takes its parent's class) contains ``tmp``, ``temp``, ``scratch``, ``pytest`` or ``harness-test``, else
``real_work``. Check it against your own folder names before relying on it.

Usage (prints counts, never log text)::

    python -m agent_logs.cc_events --file ~/.claude/projects/<folder>/<session>.jsonl
    python -m agent_logs.cc_events --snapshot snapshot.json --claude-root ~/.claude --sample 5
"""

import argparse
import ast
import collections
import json
import random
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

if not __package__:                      # run as a file, not with -m or as an installed command
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_logs.archive_snapshot import (load_archives_config, load_snapshot, open_jsonl, read_pinned,  # noqa: E402
                                    roots_config, snapshot_rows)

BLOCK_USER = "[user]"
BLOCK_CLAUDE = "[claude]"
ARG_KINDS = ("path", "command", "json", "text", "none")
RESULT_CLASSES = ("ok", "error", "empty")
_PATH_KEYS = frozenset({"file_path", "path", "notebook_path", "filePath"})
_COMMAND_KEYS = frozenset({"command"})
_TEXT_KEYS = frozenset({"prompt", "query", "pattern", "description", "url", "skill", "message", "content", "text"})
_HARNESS_MARKERS = ("tmp", "temp", "scratch", "pytest", "harness-test")
_WORKTREE_SUFFIX = "--claude-worktrees-"
_SURROGATE = re.compile("[\ud800-\udfff]")
KEPT_RECORD_TYPES = ("user", "assistant")
STRUCTURAL_KINDS = ("turn_start", "turn_end", "abort")   # Codex turn markers: events and tokens, never rendered


# ---------------------------------------------------------------- text helpers


def clean_text(text: str) -> Tuple[str, int]:
    """(text with every lone UTF-16 surrogate replaced by U+FFFD, number replaced)."""
    return _SURROGATE.subn("\ufffd", text)


def _stringify_input(raw):
    """A call's input as compact JSON (a Python-repr string is parsed first; anything unparsable is kept as is)."""
    if isinstance(raw, dict):
        try:
            return json.dumps(raw, ensure_ascii=False)
        except Exception:
            return str(raw)
    if isinstance(raw, str):
        try:
            return json.dumps(ast.literal_eval(raw), ensure_ascii=False)
        except Exception:
            return raw
    return json.dumps(raw, ensure_ascii=False)


def result_parts(content):
    """(text, Counter of dropped non-text item types) of a tool result's content."""
    dropped = collections.Counter()
    if isinstance(content, str):
        return content, dropped
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict) and b.get("type") == "text":
                parts.append(b.get("text", ""))
            elif isinstance(b, str):
                parts.append(b)
            else:
                dropped[str(b.get("type")) if isinstance(b, dict) else type(b).__name__] += 1
        return "\n".join(parts), dropped
    return ("" if content is None else str(content)), dropped


def _result_text(content):
    """A tool result's text: text items joined by newlines; images and other items dropped."""
    return result_parts(content)[0]


# ---------------------------------------------------------------- taxonomies


def arg_kind(tool_input) -> str:
    if tool_input is None or tool_input == "" or tool_input == {} or tool_input == []:
        return "none"
    if isinstance(tool_input, str):
        try:
            parsed = ast.literal_eval(tool_input)
        except Exception:
            return "text"
        if not isinstance(parsed, dict):
            return "text"
        tool_input = parsed
        if not tool_input:
            return "none"
    if not isinstance(tool_input, dict):
        return "json"
    keys = set(tool_input)
    if keys & _COMMAND_KEYS:
        return "command"
    if keys & _PATH_KEYS:
        return "path"
    if len(keys) == 1 and next(iter(keys)) in _TEXT_KEYS:
        return "text"
    return "json"


def result_class(content, is_error) -> str:
    if is_error is True:
        return "error"
    return "empty" if not _result_text(content).strip() else "ok"


def size_bucket(n_bytes: int) -> int:
    return 0 if n_bytes <= 0 else min(15, int(n_bytes).bit_length())


def project_class(folder_name: str) -> str:
    """A rough guess from the folder name: 'harness_test' for throwaway test folders, else 'real_work'.
    See the module docstring; tuned on one person's folder names."""
    name = (folder_name or "").lower().split(_WORKTREE_SUFFIX)[0]
    return "harness_test" if any(m in name for m in _HARNESS_MARKERS) else "real_work"


# ---------------------------------------------------------------- data model


@dataclass
class Event:
    idx: int
    record_idx: int
    role: str                      # user | assistant
    kind: str                      # text | tool_use | tool_result | (Codex markers) turn_start | turn_end | abort
    tool_name: Optional[str] = None
    tool_use_id: Optional[str] = None
    arg_kind: Optional[str] = None     # tool_use only
    result_class: Optional[str] = None  # tool_result only
    is_error: Optional[bool] = None     # tool_result only (None = field absent)
    result_of_idx: Optional[int] = None  # tool_result -> idx of its tool_use (None = no matching call)
    bytes: int = 0                 # UTF-8 bytes of the rendered line
    timestamp: Optional[str] = None
    origin_kind: Optional[str] = None   # user record origin.kind (human / task-notification / ...)
    permission_decision: Optional[str] = None  # toolDenialKind on the record carrying the result
    is_meta: bool = False
    uuid: Optional[str] = None
    parent_uuid: Optional[str] = None
    message_id: Optional[str] = None    # assistant API message id (one message is split across records)
    source: str = "main"           # main | subagent
    rendered: bool = True          # False = a structural marker (Codex turn_start / turn_end / abort): a row + token, no line
    turn_id: Optional[str] = None       # Codex only: the turn this event belongs to
    turn_start_idx: Optional[int] = None  # Codex turn_end / abort -> idx of the turn_start they end (None = no start seen)

    def token(self) -> str:
        if self.kind in STRUCTURAL_KINDS:
            return f"S|{self.kind}|{self.origin_kind or '-'}|-|0"
        role = "U" if self.role == "user" else "A"
        if self.kind == "text":
            return f"{role}|text|-|-|{size_bucket(self.bytes)}"
        if self.kind == "tool_use":
            return f"{role}|{self.tool_name}|{self.arg_kind}|-|{size_bucket(self.bytes)}"
        return f"{role}|{self.tool_name}|-|{self.result_class}|{size_bucket(self.bytes)}"


@dataclass
class SessionEvents:
    session_id: Optional[str]
    source: str                    # main | subagent
    parent_id: Optional[str] = None
    agent_id: Optional[str] = None
    project_folder: Optional[str] = None
    project_class: Optional[str] = None
    events: List[Event] = field(default_factory=list)
    lines: List[str] = field(default_factory=list)       # rendered line per event (same index)
    spans: List[Tuple[int, int]] = field(default_factory=list)  # byte span per event into rendered_bytes()
    rendered: str = ""
    stats: Dict = field(default_factory=dict)
    subagents: List["SessionEvents"] = field(default_factory=list)

    @property
    def tokens(self) -> List[str]:
        return [e.token() for e in self.events]

    def rendered_bytes(self) -> bytes:
        return self.rendered.encode("utf-8")

    def event_bytes(self, idx: int) -> bytes:
        return self.lines[idx].encode("utf-8")

    def spans_round_trip(self) -> bool:
        rb = self.rendered_bytes()
        return all(rb[s:e] == self.event_bytes(i) for i, (s, e) in enumerate(self.spans))


# ---------------------------------------------------------------- parser


def _new_stats() -> Dict:
    return {"n_records": 0, "kept_records": collections.Counter(), "dropped_by_type": collections.Counter(),
            "sidechain_dropped": 0, "thinking_dropped": 0, "empty_text_skipped": 0, "non_dict_blocks": 0,
            "unknown_block_types": collections.Counter(), "result_items_dropped": collections.Counter(),
            "surrogates_replaced": 0, "bad_lines": 0, "malformed_records": 0, "tool_uses": 0, "tool_results": 0,
            "errors": 0, "orphan_results": 0, "dangling_tool_uses": 0, "assistant_messages": 0,
            "human_text_turns": 0, "meta_text_turns": 0, "origin_kinds": collections.Counter(),
            "permission_decisions": collections.Counter(), "entrypoints": collections.Counter(),
            "versions": collections.Counter(), "first_timestamp": None, "last_timestamp": None}


def _prepare_record(rec, typ):
    """Every value of one kept record that an odd field can make fail (a text that is not a string, an id that is a
    list, ...), computed before anything is counted, so a record that fails is dropped whole. Returns one prepared
    item per block of a list content (None for a string content)."""
    msg = rec.get("message") if isinstance(rec.get("message"), dict) else {}
    origin = rec.get("origin")
    origin_kind = origin.get("kind") if isinstance(origin, dict) else (str(origin) if origin else None)
    if typ == "user" and origin_kind:
        hash(origin_kind)
    if typ == "assistant" and msg.get("id"):
        hash(msg["id"])
    content = msg.get("content")
    if not isinstance(content, list):
        return None
    prepared = []
    for b in content:
        bt = b.get("type") if isinstance(b, dict) else None
        if bt == "text":
            prepared.append((b.get("text") or "").strip())
        elif bt == "tool_use":
            tid = b.get("id")
            if tid:
                hash(tid)
            inp = b.get("input")
            prepared.append((str(b.get("name", "unknown")), tid, arg_kind(inp), _stringify_input(inp)))
        elif bt == "tool_result":
            tid = b.get("tool_use_id")
            hash(tid)
            prepared.append((tid, result_parts(b.get("content"))))
        else:
            prepared.append(None)
    return prepared


# what one odd record can raise while it is turned into events; such a record is counted as a bad line and skipped
MALFORMED_RECORD_ERRORS = (TypeError, KeyError, AttributeError, ValueError, RecursionError)


def parse_records(records, *, session_id=None, source="main", parent_id=None, agent_id=None,
                  project_folder=None, bad_lines=0) -> SessionEvents:
    """Turn an iterable of raw JSONL records (one log) into a SessionEvents.

    A record that cannot be turned into events (a text field holding a number, a tool_use_id holding a list, ...)
    is skipped whole and counted in ``stats["bad_lines"]`` and ``stats["malformed_records"]``; the rest of the log
    is parsed as usual."""
    se = SessionEvents(session_id=session_id, source=source, parent_id=parent_id, agent_id=agent_id,
                       project_folder=project_folder,
                       project_class=project_class(project_folder) if project_folder else None)
    st = _new_stats()
    st["bad_lines"] = bad_lines
    drop_sidechain = source == "main"
    id_to_use: Dict[str, int] = {}
    message_ids = set()
    lines: List[str] = []
    events: List[Event] = []

    def add(ev: Event, line: str):
        try:
            n = len(line.encode("utf-8"))
        except UnicodeEncodeError:
            line, k = clean_text(line)
            st["surrogates_replaced"] += k
            n = len(line.encode("utf-8"))
        if ev.tool_name is not None:
            ev.tool_name = clean_text(ev.tool_name)[0]
        ev.idx = len(events)
        ev.bytes = n
        events.append(ev)
        lines.append(line)

    for rec_idx, rec in enumerate(records):
        st["n_records"] += 1
        if not isinstance(rec, dict):
            st["dropped_by_type"]["(not an object)"] += 1
            continue
        typ = rec.get("type")
        if typ not in KEPT_RECORD_TYPES:
            st["dropped_by_type"][str(typ)] += 1
            continue
        if drop_sidechain and rec.get("isSidechain"):
            st["sidechain_dropped"] += 1
            continue
        try:
            prepared = _prepare_record(rec, typ)
        except MALFORMED_RECORD_ERRORS:
            st["bad_lines"] += 1
            st["malformed_records"] += 1
            continue
        st["kept_records"][typ] += 1
        ts = rec.get("timestamp")
        if ts:
            st["first_timestamp"] = st["first_timestamp"] or ts
            st["last_timestamp"] = ts
        if rec.get("version"):
            st["versions"][str(rec["version"])] += 1
        if rec.get("entrypoint"):
            st["entrypoints"][str(rec["entrypoint"])] += 1
        msg = rec.get("message") if isinstance(rec.get("message"), dict) else {}
        content = msg.get("content")
        origin = rec.get("origin")
        origin_kind = origin.get("kind") if isinstance(origin, dict) else (str(origin) if origin else None)
        if typ == "user" and origin_kind:
            st["origin_kinds"][origin_kind] += 1
        denial = rec.get("toolDenialKind")
        if typ == "user" and denial:
            st["permission_decisions"][str(denial)] += 1
        is_meta = bool(rec.get("isMeta"))
        common = dict(record_idx=rec_idx, role=typ, timestamp=ts, origin_kind=origin_kind if typ == "user" else None,
                      is_meta=is_meta, uuid=rec.get("uuid"), parent_uuid=rec.get("parentUuid"),
                      message_id=msg.get("id") if typ == "assistant" else None, source=source)
        if typ == "assistant" and msg.get("id"):
            message_ids.add(msg["id"])

        if isinstance(content, str):
            text = content.strip()
            if text:
                if typ == "user":
                    st["meta_text_turns" if is_meta else "human_text_turns"] += 1
                tag = BLOCK_CLAUDE if typ == "assistant" else BLOCK_USER
                add(Event(idx=-1, kind="text", **common), f"{tag} {text}")
            else:
                st["empty_text_skipped"] += 1
            continue
        if not isinstance(content, list):
            st["empty_text_skipped"] += 1
            continue
        for b, pb in zip(content, prepared):
            if not isinstance(b, dict):
                st["non_dict_blocks"] += 1
                continue
            bt = b.get("type")
            if bt == "thinking":
                st["thinking_dropped"] += 1
            elif bt == "text":
                text = pb
                if not text:
                    st["empty_text_skipped"] += 1
                    continue
                if typ == "user":
                    st["meta_text_turns" if is_meta else "human_text_turns"] += 1
                tag = BLOCK_CLAUDE if typ == "assistant" else BLOCK_USER
                add(Event(idx=-1, kind="text", **common), f"{tag} {text}")
            elif bt == "tool_use":
                name, tid, ak, input_text = pb
                ev = Event(idx=-1, kind="tool_use", tool_name=name, tool_use_id=tid, arg_kind=ak, **common)
                add(ev, f"[tool_use:{name}] {input_text}")
                st["tool_uses"] += 1
                if tid:
                    id_to_use[tid] = ev.idx
            elif bt == "tool_result":
                tid, (text, dropped) = pb
                use_idx = id_to_use.get(tid)
                name = events[use_idx].tool_name if use_idx is not None else "unknown"
                if use_idx is None:
                    st["orphan_results"] += 1
                ie = b.get("is_error")
                st["result_items_dropped"].update(dropped)
                ev = Event(idx=-1, kind="tool_result", tool_name=name, tool_use_id=tid, is_error=ie,
                           result_class="error" if ie is True else ("empty" if not text.strip() else "ok"),
                           result_of_idx=use_idx,
                           permission_decision=str(denial) if (denial and typ == "user") else None, **common)
                add(ev, f"[tool_result:{name}] {text}")
                st["tool_results"] += 1
                if ie is True:
                    st["errors"] += 1
            else:
                st["unknown_block_types"][str(bt)] += 1

    st["dangling_tool_uses"] = dangling_calls(events)
    st["assistant_messages"] = len(message_ids)
    for k in ("kept_records", "dropped_by_type", "unknown_block_types", "result_items_dropped", "origin_kinds",
              "permission_decisions", "entrypoints", "versions"):
        st[k] = dict(st[k])

    se.events, se.lines, se.stats = events, lines, st
    se.rendered, se.spans = finalize_render(events, lines)
    return se


def dangling_calls(events: Sequence[Event]) -> int:
    """Calls that no result answers, counted per call (two calls sharing one id, or a call with no id, count each)."""
    answered = {e.result_of_idx for e in events if e.kind == "tool_result" and e.result_of_idx is not None}
    return sum(1 for e in events if e.kind == "tool_use" and e.idx not in answered)


def finalize_render(events: Sequence[Event], lines: Sequence[str]):
    """Join the RENDERED events' lines with "\\n"; return (rendered, byte span per event).

    A non-rendered event (``rendered=False``; its line must be "") gets a zero-length span at the start of the
    next rendered line (or at the end of the text) and never introduces a blank line.
    """
    spans: List[Optional[Tuple[int, int]]] = [None] * len(events)
    rendered_idx = [i for i, e in enumerate(events) if e.rendered]
    pieces, offset = [], 0
    for n_done, i in enumerate(rendered_idx):
        b = len(lines[i].encode("utf-8"))
        spans[i] = (offset, offset + b)
        pieces.append(lines[i])
        offset += b + (1 if n_done < len(rendered_idx) - 1 else 0)
    next_start = offset
    for i in range(len(events) - 1, -1, -1):
        if spans[i] is None:
            spans[i] = (next_start, next_start)
        else:
            next_start = spans[i][0]
    return "\n".join(pieces), spans


def _read(path):
    bad = []
    recs = list(open_jsonl(path, bad_lines=bad))
    return recs, len(bad)


def parse_file(path, *, session_id=None, source="main", parent_id=None, agent_id=None, project_folder=None) -> SessionEvents:
    """Parse one Claude Code log file (``.jsonl`` or ``.jsonl.gz``) as it is now. Malformed lines are counted."""
    recs, n_bad = _read(path)
    return parse_records(recs, session_id=session_id, source=source, parent_id=parent_id, agent_id=agent_id,
                         project_folder=project_folder, bad_lines=n_bad)


def parse_pinned(cfg, manifest, row, *, session_id=None, source="main", parent_id=None, agent_id=None,
                 project_folder=None) -> SessionEvents:
    """Parse a snapshot row, reading exactly the pinned content (``archive_snapshot.read_pinned``)."""
    bad = []
    recs = list(read_pinned(cfg, manifest, row, bad_lines=bad))
    return parse_records(recs, session_id=session_id, source=source, parent_id=parent_id, agent_id=agent_id,
                         project_folder=project_folder, bad_lines=len(bad))


def parse_session(main_path, subagent_paths: Sequence = (), *, session_id=None, project_folder=None,
                  agent_ids: Optional[Sequence[Optional[str]]] = None) -> SessionEvents:
    """Parse a main log and its sub-agent logs (each its own SessionEvents under ``.subagents``)."""
    main = parse_file(main_path, session_id=session_id, source="main", project_folder=project_folder)
    agent_ids = list(agent_ids) if agent_ids is not None else [None] * len(subagent_paths)
    for p, aid in zip(subagent_paths, agent_ids):
        main.subagents.append(parse_file(p, session_id=None, source="subagent", parent_id=session_id,
                                         agent_id=aid, project_folder=project_folder))
    return main


# ---------------------------------------------------------------- snapshot-driven iteration


def sessions_from_snapshot(manifest: dict, cfg: dict, kinds_sub=("subagent", "workflow_agent")):
    """Yield (main_row, [sub-agent rows]) pairs from a snapshot (main rows sorted by path)."""
    subs = collections.defaultdict(list)
    for r in snapshot_rows(manifest, "claude", kinds_sub):
        subs[(r["project_folder"], r["parent_id"])].append(r)
    for r in snapshot_rows(manifest, "claude", "main"):
        yield r, subs.get((r["project_folder"], r["session_id"]), [])


def parse_snapshot_session(manifest: dict, cfg: dict, main_row: dict, sub_rows: Sequence[dict]) -> SessionEvents:
    """The main and sub-agent streams of one snapshot session, every file read exactly as pinned."""
    main = parse_pinned(cfg, manifest, main_row, session_id=main_row["session_id"], source="main",
                        project_folder=main_row["project_folder"])
    for r in sub_rows:
        main.subagents.append(parse_pinned(cfg, manifest, r, source="subagent", parent_id=main_row["session_id"],
                                           agent_id=r.get("agent_id"), project_folder=main_row["project_folder"]))
    return main


def _summarize(se: SessionEvents) -> str:
    st = se.stats
    return (f"{se.source:8s} session={str(se.session_id)[:8]} agent={se.agent_id or '-'} events={len(se.events)} "
            f"calls={st['tool_uses']} results={st['tool_results']} errors={st['errors']} "
            f"results without a call={st['orphan_results']} calls without a result={st['dangling_tool_uses']} "
            f"thinking dropped={st['thinking_dropped']} side-chain dropped={st['sidechain_dropped']} "
            f"other records dropped={sum(st['dropped_by_type'].values())} result items dropped={st['result_items_dropped']} "
            f"other blocks dropped={sum(st['unknown_block_types'].values())} "
            f"bad lines={st['bad_lines']} (records that could not be parsed: {st.get('malformed_records', 0)}) "
            f"spans ok={se.spans_round_trip()} text bytes={len(se.rendered_bytes())}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m agent_logs.cc_events", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--file", default=None, help="parse one log file as it is now and print its counts")
    p.add_argument("--snapshot", default=None,
                   help="a snapshot written by agent-logs (python -m agent_logs) or python -m agent_logs.archive_snapshot")
    p.add_argument("--claude-root", default=None, help="with --snapshot: the folder that holds projects/")
    p.add_argument("--config", default=None, help="with --snapshot: a roots file instead of --claude-root")
    p.add_argument("--session", default=None, help="one main session id (a prefix is enough)")
    p.add_argument("--sample", type=int, default=3, help="random main sessions to check when --session is absent")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-bytes", type=int, default=20000, help="skip small sessions when sampling")
    args = p.parse_args(argv)

    if args.file:
        se = parse_file(Path(args.file).expanduser())
        print(_summarize(se))
        return 0 if se.spans_round_trip() else 2
    if not args.snapshot:
        p.error("give --file, or --snapshot with --claude-root")
    cfg = roots_config(args.claude_root) if args.claude_root else load_archives_config(args.config)
    manifest = load_snapshot(args.snapshot)
    pairs = list(sessions_from_snapshot(manifest, cfg))
    if args.session:
        pairs = [pr for pr in pairs if pr[0]["session_id"].startswith(args.session)]
    else:
        big = [pr for pr in pairs if pr[0]["size"] >= args.min_bytes]
        random.Random(args.seed).shuffle(big)
        pairs = big[:args.sample]
    if not pairs:
        print("no matching session")
        return 1
    all_ok = True
    for main_row, sub_rows in pairs:
        se = parse_snapshot_session(manifest, cfg, main_row, sub_rows)
        print(_summarize(se))
        ok = se.spans_round_trip() and len(se.tokens) == len(se.events)
        for sub in se.subagents:
            print("  " + _summarize(sub))
            ok = ok and sub.spans_round_trip() and len(sub.tokens) == len(sub.events)
        all_ok = all_ok and ok
    print("all checks pass" if all_ok else "a check failed")
    return 0 if all_ok else 2


if __name__ == "__main__":
    sys.exit(main())
