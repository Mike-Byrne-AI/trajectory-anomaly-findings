"""Tests for the Codex rollout parser. A synthetic fixture built only from the documented field set (real field
names, synthetic values); no real log bytes."""

import gzip
import json

import pytest

from agent_logs import cc_events as ce
from agent_logs import codex_events as cx

TID = "eeeeeeee-eeee-eeee-eeee-00000000100b"
TURN_1, TURN_2, TURN_3, TURN_9 = "turn-1", "turn-2", "turn-3", "turn-9"


def _r(typ, payload, ordinal, ts="2026-04-22T10:00:00.000Z"):
    return {"type": typ, "ordinal": ordinal, "timestamp": ts, "payload": payload}


def _pass(turn_id):
    return {"internal_chat_message_metadata_passthrough": {"turn_id": turn_id}}


def rollout_records(subagent=False):
    meta = {"id": TID, "parent_thread_id": "parent-thread" if subagent else None,
            "source": {"subagent": {"kind": "x"}} if subagent else "vscode", "thread_source": "subagent" if subagent else "user",
            "originator": "codex_vscode", "cli_version": "codex-cli 0.1", "agent_path": "team/alice" if subagent else None,
            "cwd": "X:/secret", "git": {"branch": "main"}}
    recs = [
        _r("session_meta", meta, 0),
        _r("event_msg", {"type": "thread_settings_applied", "thread_id": TID}, 1),                        # dropped
        _r("event_msg", {"type": "task_started", "turn_id": TURN_1, "turn_attribution": {"turn_trigger": "composer"}}, 2),
        _r("response_item", {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "AGENTS rules"}], **_pass(TURN_1)}, 3),
        _r("response_item", {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "  please list files  "}], **_pass(TURN_1)}, 4),
        _r("event_msg", {"type": "user_message", "message": "please list files"}, 5),                      # dropped duplicate
        _r("response_item", {"type": "reasoning", "summary": [], "encrypted_content": "zzz", **_pass(TURN_1)}, 6),  # thinking analogue
        _r("response_item", {"type": "function_call", "name": "run_cmd", "call_id": "c1", "arguments": json.dumps({"command": "ls -la"}), **_pass(TURN_1)}, 7),
        _r("event_msg", {"type": "token_count", "info": {}}, 8),                                            # dropped
        _r("response_item", {"type": "function_call_output", "call_id": "c1", "output": "a.py\nb.py", **_pass(TURN_1)}, 9),
        _r("response_item", {"type": "custom_tool_call", "name": "shell", "call_id": "c2", "input": "cat a.py", **_pass(TURN_1)}, 10),
        _r("response_item", {"type": "custom_tool_call_output", "call_id": "c2", "output": [{"type": "input_text", "text": "print(1)"}, {"type": "input_image", "image_url": "data:"}], **_pass(TURN_1)}, 11),
        _r("response_item", {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Two files."}], **_pass(TURN_1)}, 12),
        _r("event_msg", {"type": "task_complete", "turn_id": TURN_1, "last_agent_message": "Two files."}, 13),
        _r("token_usage_record", {"turn_id": TURN_1, "usage": {}}, 14),                                          # dropped
        _r("event_msg", {"type": "task_started", "turn_id": TURN_2, "turn_attribution": {"turn_trigger": "guardian_review"}}, 15),
        _r("response_item", {"type": "agent_message", "author": "bob", "recipient": "alice", "content": [{"type": "input_text", "text": "review this"}, {"type": "encrypted_content", "data": "x"}], **_pass(TURN_2)}, 16),
        _r("response_item", {"type": "custom_tool_call", "name": "apply_patch", "call_id": "c3", "input": "*** Begin Patch"}, 17),  # no passthrough -> open turn
        _r("event_msg", {"type": "turn_aborted", "turn_id": TURN_2, "reason": "interrupted", "started_at": 1}, 18),
        _r("event_msg", {"type": "turn_aborted", "turn_id": TURN_9, "reason": "interrupted", "started_at": 2}, 19),   # never started
        _r("event_msg", {"type": "task_started", "turn_id": TURN_3, "turn_attribution": {}}, 20),
        _r("response_item", {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "   "}], **_pass(TURN_3)}, 21),  # empty -> skipped
        _r("response_item", {"type": "function_call_output", "call_id": "nope", "output": "", **_pass(TURN_3)}, 22),   # orphan + empty
        _r("compacted", {"message": "", "replacement_history": []}, 23),                                    # dropped
    ]
    return recs


def _write(path, records, gz=False):
    text = "".join(json.dumps(r) + "\n" for r in records)
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.write(text)
    else:
        path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def se():
    return cx.parse_records(rollout_records(), session_id="from-filename")


def test_fixture_uses_only_documented_payloads_plus_dropped_examples():
    """Every record the parser READS in the fixture is in the documented set; the rest are representative dropped
    types (asserted by count below)."""
    kept = {(r["type"], None if r["type"] == "session_meta" else r["payload"].get("type")) for r in rollout_records()}
    assert cx.READ_PAYLOADS <= kept
    extra = kept - cx.READ_PAYLOADS
    assert extra == {("event_msg", "thread_settings_applied"), ("event_msg", "user_message"), ("event_msg", "token_count"),
                     ("token_usage_record", None), ("compacted", None)}


def test_meta_and_record_policy(se):
    st = se.stats
    assert se.session_id == TID and se.source == "main" and se.parent_id is None and se.agent_id is None
    assert st["meta"] == {"thread_id": TID, "parent_thread_id": None, "source_kind": "vscode", "thread_source": "user",
                          "originator": "codex_vscode", "cli_version": "codex-cli 0.1"}
    assert st["n_records"] == 24
    assert st["dropped_by_type"] == {"event_msg/thread_settings_applied": 1, "event_msg/user_message": 1,
                                     "event_msg/token_count": 1, "token_usage_record/None": 1, "compacted/None": 1}
    assert st["thinking_dropped"] == 1 and st["empty_text_skipped"] == 1
    assert st["tool_uses"] == 3 and st["tool_results"] == 3 and st["orphan_results"] == 1 and st["dangling_tool_uses"] == 1
    assert st["turns"] == 3 and st["completed_turns"] == 1 and st["aborted_turns"] == 2 and st["aborts_without_start"] == 1
    assert st["open_turns"] == 1                           # TURN_3 never ended
    assert st["triggers"] == {"composer": 1, "guardian_review": 1, "None": 1}
    assert st["abort_reasons"] == {"interrupted": 2}
    assert st["human_text_turns"] == 1 and st["developer_messages"] == 1 and st["agent_messages"] == 1
    assert st["result_items_dropped"] == {"input_image": 1} and st["message_items_dropped"] == {"encrypted_content": 1}
    assert st["later_session_meta"] == 0 and st["surrogates_replaced"] == 0
    assert "secret" not in json.dumps(st).lower()


def test_event_table_turns_and_aborts(se):
    ev = se.events
    kinds = [e.kind for e in ev]
    assert kinds == ["turn_start", "text", "text", "tool_use", "tool_result", "tool_use", "tool_result", "text", "turn_end",
                     "turn_start", "text", "tool_use", "abort", "abort", "turn_start", "tool_result"]
    assert [e.idx for e in ev] == list(range(len(ev)))
    t1_start, t1_end = ev[0], ev[8]
    assert t1_start.origin_kind == "composer" and not t1_start.rendered and t1_start.turn_id == TURN_1
    assert t1_end.turn_start_idx == 0 and t1_end.turn_id == TURN_1 and not t1_end.rendered
    assert all(e.turn_id == TURN_1 for e in ev[1:9])
    dev, user = ev[1], ev[2]
    assert dev.role == "user" and dev.is_meta and dev.origin_kind == "developer"
    assert user.role == "user" and not user.is_meta and user.origin_kind is None
    fc, fco = ev[3], ev[4]
    assert fc.tool_name == "run_cmd" and fc.arg_kind == "command" and fc.tool_use_id == "c1"
    assert fco.tool_name == "run_cmd" and fco.result_of_idx == 3 and fco.is_error is None and fco.result_class == "ok"
    sh, sho = ev[5], ev[6]
    assert sh.tool_name == "shell" and sh.arg_kind == "command" and sho.result_class == "ok" and sho.result_of_idx == 5
    assert ev[7].role == "assistant" and ev[7].origin_kind is None
    t2_start, agent_msg, patch, abort2 = ev[9], ev[10], ev[11], ev[12]
    assert t2_start.origin_kind == "guardian_review"
    assert agent_msg.role == "assistant" and agent_msg.origin_kind == "agent_message" and agent_msg.turn_id == TURN_2
    assert patch.turn_id == TURN_2 and patch.arg_kind == "text" and patch.tool_name == "apply_patch"   # open-turn fallback
    assert abort2.kind == "abort" and abort2.turn_start_idx == 9 and abort2.turn_id == TURN_2 and abort2.origin_kind == "interrupted"
    untied = ev[13]
    assert untied.kind == "abort" and untied.turn_start_idx is None and untied.turn_id == TURN_9
    orphan = ev[15]
    assert orphan.tool_name == "unknown" and orphan.result_of_idx is None and orphan.result_class == "empty" and orphan.turn_id == TURN_3
    assert cx.abort_events(se) == [abort2, untied]
    assert all(e.source == "main" for e in ev)


def test_tokens_rendering_and_spans(se):
    toks = se.tokens
    assert len(toks) == len(se.events) and all(len(t.split("|")) == 5 for t in toks)
    assert toks[0] == "S|turn_start|composer|-|0" and toks[8] == "S|turn_end|-|-|0" and toks[12] == "S|abort|interrupted|-|0"
    assert toks[3].startswith("A|run_cmd|command|-|") and toks[4].startswith("U|run_cmd|-|ok|")
    lines = se.rendered.split("\n")
    assert lines[0] == "[user] AGENTS rules" and lines[1] == "[user] please list files"
    assert lines[2] == '[tool_use:run_cmd] {"command": "ls -la"}' and lines[3] == "[tool_result:run_cmd] a.py"
    assert "[tool_use:shell] cat a.py" in se.rendered and "[tool_result:shell] print(1)" in se.rendered
    assert "[claude] Two files." in se.rendered and "[claude] review this" in se.rendered
    assert "" not in lines                                 # markers never create blank lines
    assert "encrypted" not in se.rendered and "data:" not in se.rendered
    assert se.spans_round_trip()
    rb = se.rendered_bytes()
    for e, (s, t) in zip(se.events, se.spans):
        if e.rendered:
            assert t > s and rb[s:t] == se.event_bytes(e.idx)
        else:
            assert t == s and se.lines[e.idx] == ""
    # a marker's empty span sits at the start of the next rendered line
    assert se.spans[0] == (0, 0) and se.spans[8] == se.spans[9] == (se.spans[10][0], se.spans[10][0])
    assert se.spans[14] == se.spans[13] and se.spans[15][1] == len(rb)


def test_subagent_rollout_meta():
    se = cx.parse_records(rollout_records(subagent=True), session_id="x")
    assert se.source == "subagent" and se.parent_id == "parent-thread" and se.agent_id == "team/alice"
    assert se.stats["meta"]["source_kind"] == "subagent" and all(e.source == "subagent" for e in se.events)


def test_identity_comes_from_the_first_session_meta():
    """A sub-agent rollout can embed its parent's history, parent session_meta included, further down."""
    recs = rollout_records(subagent=True)
    parent_meta = _r("session_meta", {"id": "parent-thread", "parent_thread_id": None, "source": "vscode",
                                      "thread_source": "user", "originator": "codex_vscode"}, 99)
    recs.insert(5, parent_meta)
    recs.append(dict(parent_meta, ordinal=100))
    se = cx.parse_records(recs, session_id="x")
    assert se.session_id == TID and se.source == "subagent" and se.parent_id == "parent-thread" and se.agent_id == "team/alice"
    assert se.stats["later_session_meta"] == 2 and se.stats["meta"]["thread_id"] == TID
    assert len(se.events) == 16


def test_custom_arg_kind_and_call_input():
    assert cx.custom_arg_kind("shell", "ls") == "command" and cx.custom_arg_kind("exec_command", "x") == "command"
    assert cx.custom_arg_kind("apply_patch", "p") == "text" and cx.custom_arg_kind("shell", "") == "none"
    assert cx._call_input({"arguments": '{"a": 1}'}, custom=False) == {"a": 1}
    assert cx._call_input({"arguments": "not json"}, custom=False) == "not json"
    assert cx._call_input({"input": "raw"}, custom=True) == "raw"
    assert cx._items_text([{"type": "input_text", "text": "a"}, {"type": "input_image"}, {"type": "output_text", "text": "b"}]) == "a\nb"
    assert cx.items_parts([{"type": "input_image"}, {"type": "input_text", "text": "a"}])[1] == {"input_image": 1}


def test_lone_surrogates_and_non_object_lines_are_not_fatal():
    bad = "\ud83d"
    recs = rollout_records()[:5] + [[1, 2],
        _r("response_item", {"type": "function_call", "name": "run" + bad, "call_id": "c9", "arguments": json.dumps({"command": "x" + bad}), **_pass(TURN_1)}, 30),
        _r("response_item", {"type": "function_call_output", "call_id": "c9", "output": "y" + bad, **_pass(TURN_1)}, 31)]
    se = cx.parse_records(recs, session_id="x")
    assert se.stats["surrogates_replaced"] == 3 and se.spans_round_trip() and bad not in se.rendered
    assert se.stats["dropped_by_type"]["(not an object)"] == 1


def test_parse_rollout_gz_and_bad_line(tmp_path):
    gz = _write(tmp_path / f"rollout-2026-04-22T10-00-00-{TID}.jsonl.gz", rollout_records(), gz=True)
    se = cx.parse_rollout(gz, session_id=TID)
    assert se.session_id == TID and len(se.events) == 16 and se.spans_round_trip()
    p = tmp_path / "bad.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rollout_records()[:3]) + '{"type": "event_msg", "pay', encoding="utf-8")
    se2 = cx.parse_rollout(p)
    assert se2.stats["bad_lines"] == 1 and se2.stats["n_records"] == 3 and se2.session_id == TID


def test_parse_a_zstd_rollout(tmp_path):
    zstandard = pytest.importorskip("zstandard")
    text = "".join(json.dumps(r) + "\n" for r in rollout_records()).encode("utf-8")
    p = tmp_path / f"rollout-2026-04-22T10-00-00-{TID}.jsonl.zst"
    p.write_bytes(zstandard.ZstdCompressor().compress(text))
    se = cx.parse_rollout(p)
    assert se.session_id == TID and len(se.events) == 16 and se.spans_round_trip()


def test_schema_is_shared_with_the_claude_parser(se):
    assert isinstance(se, ce.SessionEvents) and all(isinstance(e, ce.Event) for e in se.events)
    claude = ce.parse_records([{"type": "user", "message": {"role": "user", "content": "hi"}}], session_id="c")
    assert set(vars(claude.events[0])) == set(vars(se.events[0]))
    assert claude.events[0].turn_id is None and claude.events[0].rendered


def test_cli_file_mode_prints_counts_only(tmp_path, capsys):
    p = _write(tmp_path / f"rollout-2026-04-22T10-00-00-{TID}.jsonl", rollout_records())
    assert cx.main(["--file", str(p)]) == 0
    out = capsys.readouterr().out
    assert "aborted=2" in out and "please list files" not in out
