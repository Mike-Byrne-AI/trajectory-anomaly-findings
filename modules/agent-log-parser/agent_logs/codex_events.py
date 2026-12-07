"""Codex rollouts -> the same event schema as ``agent_logs/cc_events.py`` (``SessionEvents``), with turn markers and
aborted turns.

A rollout (``rollout-<timestamp>-<uuid>.jsonl[.gz|.zst]``) is a list of records ``{"type", "timestamp",
"payload", ...}``. The records and payloads read here, and what each becomes::

  session_meta                       payload.id (thread id), parent_thread_id, source ('cli' | 'vscode' |
                                     {"subagent": ...}), thread_source, originator, cli_version, agent_path
  event_msg / task_started           payload.turn_id, turn_attribution.turn_trigger   -> kind turn_start (marker)
  event_msg / task_complete          payload.turn_id                                  -> kind turn_end   (marker)
  event_msg / turn_aborted           payload.turn_id, reason                          -> kind abort      (marker)
  response_item / message            payload.role (developer | user | assistant), content[].{type, text}
  response_item / agent_message      payload.content[].{type: input_text, text}
  response_item / function_call      payload.name, call_id, arguments (JSON string)   -> tool_use
  response_item / custom_tool_call   payload.name, call_id, input (free text)         -> tool_use
  response_item / function_call_output, custom_tool_call_output
                                     payload.call_id, output (str | [{type: input_text, text} | {type: input_image}])
                                                                                      -> tool_result
  response_item / reasoning          dropped and counted as thinking

Every other record (``event_msg/token_count``, ``turn_context``, ``compacted``, the duplicate
``event_msg/user_message``, ...) is dropped and counted in ``stats["dropped_by_type"]`` under
``"<type>/<payload.type>"``. Non-text items (images in outputs, encrypted content in agent messages) are
dropped and counted: in ``stats["result_items_dropped"]`` for outputs, ``stats["message_items_dropped"]`` for
messages.

Identity comes from the FIRST ``session_meta``. A sub-agent's rollout can embed its parent's history,
including the parent's ``session_meta`` further down; later ones are ignored and counted in
``stats["later_session_meta"]``.

Turns. A ``response_item`` carries its turn in ``internal_chat_message_metadata_passthrough.turn_id``; when
that is absent, the open turn (the last ``task_started`` not yet ended) is used. ``turn_end`` and ``abort``
events carry ``turn_start_idx``, the index of the ``turn_start`` they end. An abort whose turn never started
in this rollout gets ``turn_start_idx=None`` and is counted (``aborts_without_start``); it is never tied to a
guessed turn. When a turn is interrupted Codex may also write a user message starting ``<turn_aborted>`` into
the history; it is kept as user text, counted in ``stats["interrupt_notices"]``, and never counted as part of a
turn's request (``derive_labels.turn_rows``).

A record that cannot be turned into events (a text that is not a string, a call id that is a list, ...) is
skipped whole and counted in ``stats["bad_lines"]`` and ``stats["malformed_records"]``.

Rendering is the Claude Code frame: ``developer`` and ``user`` messages as ``[user]`` (developer ones with
``is_meta=True`` and ``origin_kind="developer"``), assistant messages and agent messages as ``[claude]``,
calls as ``[tool_use:NAME] <compact JSON, or the raw input string>``, outputs as ``[tool_result:NAME] <text>``.
Markers are events and tokens (``S|kind|trigger-or-reason|-|0``) but not lines: their byte span is empty.

``arg_kind``: a ``function_call``'s arguments are parsed as JSON and classified like a Claude Code call; a
``custom_tool_call``'s free-text input is ``command`` when the tool name contains ``shell``, ``exec`` or
``command``, else ``text``. Codex outputs carry no error flag, so ``is_error`` is always ``None`` and
``result_class`` is ``ok`` or ``empty``. The aborted-turn label comes from the ``abort`` marker, never from text.

Usage (prints counts and indices, never log text)::

    python -m agent_logs.codex_events --file ~/.codex/sessions/2026/01/02/rollout-....jsonl
    python -m agent_logs.codex_events --snapshot snapshot.json --codex-root ~/.codex --sample 3 --with-abort
"""

import argparse
import collections
import json
import random
import sys
from pathlib import Path
from typing import Dict, Optional

if not __package__:                      # run as a file, not with -m or as an installed command
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_logs.archive_snapshot import (load_archives_config, load_snapshot, open_jsonl, read_pinned,  # noqa: E402
                                    roots_config, snapshot_rows)
from agent_logs.cc_events import (BLOCK_CLAUDE, BLOCK_USER, MALFORMED_RECORD_ERRORS, Event, SessionEvents,  # noqa: E402
                             _stringify_input, arg_kind, clean_text, dangling_calls, finalize_render)

READ_PAYLOADS = frozenset({
    ("session_meta", None), ("event_msg", "task_started"), ("event_msg", "task_complete"), ("event_msg", "turn_aborted"),
    ("response_item", "message"), ("response_item", "agent_message"), ("response_item", "function_call"),
    ("response_item", "custom_tool_call"), ("response_item", "function_call_output"),
    ("response_item", "custom_tool_call_output"), ("response_item", "reasoning"),
})
_SHELL_MARKERS = ("shell", "exec", "command")
_TEXT_ITEM_TYPES = ("input_text", "output_text", "text")
INTERRUPT_NOTICE_PREFIX = "<turn_aborted>"


def is_interrupt_notice(text) -> bool:
    """A user message Codex writes into the history when a turn is interrupted (it starts ``<turn_aborted>``). It
    tells the reader the turn was aborted, so it is never part of a turn's request (see derive_labels.turn_rows)."""
    return isinstance(text, str) and text.lstrip().startswith(INTERRUPT_NOTICE_PREFIX)


def items_parts(items):
    """(text, Counter of dropped non-text item types) of a message's content or a call's output."""
    dropped = collections.Counter()
    if isinstance(items, str):
        return items, dropped
    if isinstance(items, list):
        parts = []
        for it in items:
            if isinstance(it, dict) and it.get("type") in _TEXT_ITEM_TYPES:
                parts.append(it.get("text", ""))
            else:
                dropped[str(it.get("type")) if isinstance(it, dict) else type(it).__name__] += 1
        return "\n".join(parts), dropped
    return ("" if items is None else str(items)), dropped


def _items_text(items) -> str:
    return items_parts(items)[0]


def _call_input(payload: dict, custom: bool):
    if custom:
        return payload.get("input")
    args = payload.get("arguments")
    if isinstance(args, str):
        try:
            return json.loads(args)
        except ValueError:
            return args
    return args


def custom_arg_kind(name: Optional[str], inp) -> str:
    if inp is None or inp == "":
        return "none"
    return "command" if any(m in (name or "").lower() for m in _SHELL_MARKERS) else "text"


def _new_stats() -> Dict:
    return {"n_records": 0, "kept": collections.Counter(), "dropped_by_type": collections.Counter(),
            "thinking_dropped": 0, "empty_text_skipped": 0, "tool_uses": 0, "tool_results": 0, "orphan_results": 0,
            "dangling_tool_uses": 0, "turns": 0, "completed_turns": 0, "aborted_turns": 0, "aborts_without_start": 0,
            "open_turns": 0, "triggers": collections.Counter(), "abort_reasons": collections.Counter(),
            "human_text_turns": 0, "developer_messages": 0, "agent_messages": 0, "meta": {}, "later_session_meta": 0,
            "result_items_dropped": collections.Counter(), "message_items_dropped": collections.Counter(),
            "surrogates_replaced": 0, "bad_lines": 0, "malformed_records": 0, "interrupt_notices": 0,
            "first_timestamp": None, "last_timestamp": None}


def _prepare_payload(t, pt, pl):
    """Every value of one read record that an odd field can make fail, computed before anything is counted, so a
    record that fails is dropped whole (see cc_events._prepare_record)."""
    if t == "session_meta":
        hash(pl.get("id"))
        hash(pl.get("parent_thread_id"))
        return None
    explicit_turn = pl.get("turn_id") or (pl.get("internal_chat_message_metadata_passthrough") or {}).get("turn_id")
    if pt in ("task_started", "task_complete", "turn_aborted"):
        hash(pl.get("turn_id"))
    if pt == "task_started":
        return explicit_turn, (pl.get("turn_attribution") or {}).get("turn_trigger")
    if pt in ("message", "agent_message"):
        return explicit_turn, items_parts(pl.get("content"))
    if pt in ("function_call", "custom_tool_call"):
        custom = pt == "custom_tool_call"
        name = str(pl.get("name") or "unknown")
        cid = pl.get("call_id")
        if cid:
            hash(cid)
        inp = _call_input(pl, custom)
        ak = custom_arg_kind(name, inp) if (custom and isinstance(inp, str)) else arg_kind(inp)
        return explicit_turn, (name, cid, ak, _stringify_input(inp))
    if pt in ("function_call_output", "custom_tool_call_output"):
        hash(pl.get("call_id"))
        return explicit_turn, items_parts(pl.get("output"))
    return explicit_turn, None


def parse_records(records, *, session_id=None, bad_lines=0) -> SessionEvents:
    """Turn one rollout's raw records into a SessionEvents (the same schema as agent_logs/cc_events.py).

    A record that cannot be turned into events is skipped whole and counted in ``stats["bad_lines"]`` and
    ``stats["malformed_records"]``; interrupt notices (``is_interrupt_notice``) are kept as user text and counted
    in ``stats["interrupt_notices"]``."""
    st = _new_stats()
    st["bad_lines"] = bad_lines
    events, lines = [], []
    id_to_use: Dict[str, int] = {}
    start_idx_by_turn: Dict[str, int] = {}
    terminated = set()
    open_turn = None
    sid, parent_id, agent_id, source = session_id, None, None, "main"
    seen_meta = False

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
        t = rec.get("type")
        pl = rec.get("payload") if isinstance(rec.get("payload"), dict) else {}
        pt = None if t == "session_meta" else pl.get("type")
        try:
            read = (t, pt) in READ_PAYLOADS
            prep = _prepare_payload(t, pt, pl) if read else None
        except MALFORMED_RECORD_ERRORS:
            st["bad_lines"] += 1
            st["malformed_records"] += 1
            continue
        ts = rec.get("timestamp")
        if ts:
            st["first_timestamp"] = st["first_timestamp"] or ts
            st["last_timestamp"] = ts
        if not read:
            st["dropped_by_type"][f"{t}/{pt}"] += 1
            continue
        st["kept"][f"{t}/{pt}"] += 1
        if t == "session_meta":
            if seen_meta:                     # a parent's metadata embedded in a sub-agent's rollout
                st["later_session_meta"] += 1
                continue
            seen_meta = True
            src = pl.get("source")
            sid = pl.get("id") or sid
            parent_id = pl.get("parent_thread_id") or None
            is_sub = bool(parent_id) or (isinstance(src, dict) and "subagent" in src)
            source = "subagent" if is_sub else "main"
            agent_id = (pl.get("agent_path") or pl.get("agent_nickname")) if is_sub else None
            st["meta"] = {"thread_id": pl.get("id"), "parent_thread_id": parent_id,
                          "source_kind": ("subagent" if isinstance(src, dict) else str(src) if src else None),
                          "thread_source": pl.get("thread_source"), "originator": pl.get("originator"),
                          "cli_version": pl.get("cli_version")}
            continue
        explicit_turn, value = prep
        turn_id = explicit_turn or open_turn
        common = dict(record_idx=rec_idx, timestamp=ts, uuid=pl.get("id") or pl.get("call_id"), turn_id=turn_id)

        if pt == "task_started":
            trig = value
            ev = Event(idx=-1, role="user", kind="turn_start", origin_kind=str(trig) if trig else None, rendered=False, **common)
            add(ev, "")
            start_idx_by_turn[pl.get("turn_id")] = ev.idx
            open_turn = pl.get("turn_id")
            st["turns"] += 1
            st["triggers"][str(trig)] += 1
        elif pt in ("task_complete", "turn_aborted"):
            tid = pl.get("turn_id")
            sidx = start_idx_by_turn.get(tid)
            if pt == "task_complete":
                ev = Event(idx=-1, role="assistant", kind="turn_end", rendered=False, turn_start_idx=sidx, **common)
                st["completed_turns"] += 1
            else:
                reason = pl.get("reason")
                ev = Event(idx=-1, role="user", kind="abort", origin_kind=str(reason) if reason else None, rendered=False,
                           turn_start_idx=sidx, **common)
                st["aborted_turns"] += 1
                st["abort_reasons"][str(reason)] += 1
                if sidx is None:
                    st["aborts_without_start"] += 1
            add(ev, "")
            terminated.add(tid)
            if open_turn == tid:
                open_turn = None
        elif pt == "reasoning":
            st["thinking_dropped"] += 1
        elif pt in ("message", "agent_message"):
            text, dropped = value
            st["message_items_dropped"].update(dropped)
            text = text.strip()
            if not text:
                st["empty_text_skipped"] += 1
                continue
            role = pl.get("role") if pt == "message" else "assistant"
            if role == "assistant":
                origin = "agent_message" if pt == "agent_message" else None
                st["agent_messages"] += pt == "agent_message"
                add(Event(idx=-1, role="assistant", kind="text", origin_kind=origin, **common), f"{BLOCK_CLAUDE} {text}")
            else:
                is_dev = role == "developer"
                st["developer_messages" if is_dev else "human_text_turns"] += 1
                st["interrupt_notices"] += is_interrupt_notice(text)
                add(Event(idx=-1, role="user", kind="text", is_meta=is_dev, origin_kind="developer" if is_dev else None,
                          **common), f"{BLOCK_USER} {text}")
        elif pt in ("function_call", "custom_tool_call"):
            name, cid, ak, input_text = value
            ev = Event(idx=-1, role="assistant", kind="tool_use", tool_name=name, tool_use_id=cid, arg_kind=ak, **common)
            add(ev, f"[tool_use:{name}] {input_text}")
            st["tool_uses"] += 1
            if cid:
                id_to_use[cid] = ev.idx
        else:  # function_call_output / custom_tool_call_output
            cid = pl.get("call_id")
            use_idx = id_to_use.get(cid)
            name = events[use_idx].tool_name if use_idx is not None else "unknown"
            if use_idx is None:
                st["orphan_results"] += 1
            text, dropped = value
            st["result_items_dropped"].update(dropped)
            ev = Event(idx=-1, role="user", kind="tool_result", tool_name=name, tool_use_id=cid, is_error=None,
                       result_class="empty" if not text.strip() else "ok", result_of_idx=use_idx, **common)
            add(ev, f"[tool_result:{name}] {text}")
            st["tool_results"] += 1

    for e in events:
        e.source = source
    st["dangling_tool_uses"] = dangling_calls(events)
    st["open_turns"] = len(set(start_idx_by_turn) - terminated)
    for k in ("kept", "dropped_by_type", "triggers", "abort_reasons", "result_items_dropped", "message_items_dropped"):
        st[k] = dict(st[k])
    se = SessionEvents(session_id=sid, source=source, parent_id=parent_id, agent_id=agent_id, events=events,
                       lines=lines, stats=st)
    se.rendered, se.spans = finalize_render(events, lines)
    return se


def parse_rollout(path, *, session_id=None) -> SessionEvents:
    """Parse one rollout file (``.jsonl``, ``.jsonl.gz``, or ``.jsonl.zst`` with zstandard) as it is now."""
    bad = []
    recs = list(open_jsonl(path, bad_lines=bad))
    return parse_records(recs, session_id=session_id, bad_lines=len(bad))


def parse_pinned(cfg, manifest, row) -> SessionEvents:
    """Parse a snapshot rollout row, reading exactly the pinned content (``archive_snapshot.read_pinned``)."""
    bad = []
    recs = list(read_pinned(cfg, manifest, row, bad_lines=bad))
    return parse_records(recs, session_id=row["session_id"], bad_lines=len(bad))


def abort_events(se: SessionEvents):
    return [e for e in se.events if e.kind == "abort"]


def _summarize(se: SessionEvents) -> str:
    st = se.stats
    m = st["meta"]
    return (f"rollout {str(se.session_id)[:8]} source={se.source} parent={'yes' if se.parent_id else 'no'} "
            f"origin={m.get('originator')}/{m.get('thread_source')} events={len(se.events)} turns={st['turns']} "
            f"completed={st['completed_turns']} aborted={st['aborted_turns']} (no start seen {st['aborts_without_start']}) "
            f"still open={st['open_turns']} calls={st['tool_uses']} results={st['tool_results']} "
            f"later session_meta ignored={st['later_session_meta']} reasoning dropped={st['thinking_dropped']} "
            f"bad lines={st['bad_lines']} spans ok={se.spans_round_trip()} text bytes={len(se.rendered_bytes())}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m agent_logs.codex_events", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--file", default=None, help="parse one rollout file as it is now and print its counts")
    p.add_argument("--snapshot", default=None,
                   help="a snapshot written by agent-logs (python -m agent_logs) or python -m agent_logs.archive_snapshot")
    p.add_argument("--codex-root", default=None, help="with --snapshot: the Codex root it was made from")
    p.add_argument("--config", default=None, help="with --snapshot: a roots file instead of --codex-root")
    p.add_argument("--rollout", default=None, help="one rollout id (a prefix is enough)")
    p.add_argument("--sample", type=int, default=3)
    p.add_argument("--with-abort", action="store_true", help="show only rollouts with at least one aborted turn")
    p.add_argument("--max-scan", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    if args.file:
        se = parse_rollout(Path(args.file).expanduser())
        print(_summarize(se))
        return 0 if se.spans_round_trip() else 2
    if not args.snapshot:
        p.error("give --file, or --snapshot with --codex-root")
    cfg = roots_config(codex_root=args.codex_root) if args.codex_root else load_archives_config(args.config)
    manifest = load_snapshot(args.snapshot)
    rows = [r for r in snapshot_rows(manifest, "codex", "rollout") if r.get("readable", True)]
    if args.rollout:
        rows = [r for r in rows if r["session_id"].startswith(args.rollout)]
    else:
        random.Random(args.seed).shuffle(rows)
    shown, scanned, all_ok = 0, 0, True
    for r in rows:
        if shown >= args.sample or scanned >= args.max_scan:
            break
        scanned += 1
        se = parse_pinned(cfg, manifest, r)
        if args.with_abort and not abort_events(se):
            continue
        shown += 1
        print(_summarize(se))
        for a in abort_events(se):
            print(f"  aborted turn: event {a.idx} ends the turn started at event {a.turn_start_idx}, reason {a.origin_kind}, "
                  f"{sum(1 for e in se.events if e.turn_id == a.turn_id)} events in the turn")
        all_ok = all_ok and se.spans_round_trip() and len(se.tokens) == len(se.events)
    if shown == 0:
        print("no matching rollout")
        return 1
    print("all checks pass" if all_ok else "a check failed")
    return 0 if all_ok else 2


if __name__ == "__main__":
    sys.exit(main())
