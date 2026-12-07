"""Tests for the Claude Code event parser. Synthetic records only; no real log bytes."""

import gzip
import json

import pytest

from agent_logs import archive_snapshot as snap
from agent_logs import cc_events as ce
from agent_logs import convert_real_traces as crt   # a separate, simpler renderer: the independent check of the text

SID = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"


def _rec(typ, content, **extra):
    rec = {"type": typ, "uuid": f"u{len(json.dumps(content)) % 97}", "parentUuid": None, "timestamp": "2026-01-01T00:00:00Z",
           "sessionId": SID, "version": "2.1.226", "entrypoint": "claude-vscode", "isSidechain": False,
           "message": {"role": typ, "content": content}}
    if typ == "assistant":
        rec["message"]["id"] = extra.pop("message_id", "msg_1")
    rec.update(extra)
    return rec


def main_records():
    return [
        _rec("user", "hello there", origin={"kind": "human"}, uuid="u1"),
        _rec("assistant", [{"type": "thinking", "thinking": "hmm"}], message_id="m1"),
        _rec("assistant", [{"type": "text", "text": "  I will run ls.  "}], message_id="m1"),
        _rec("assistant", [{"type": "tool_use", "id": "tu1", "name": "Bash", "input": {"command": "ls", "description": "list"}, "caller": {"type": "direct"}}], message_id="m1"),
        {"type": "api-request-blob", "blob": {"content": [{"type": "tool_use", "id": "tu1", "name": "Bash"}]}},
        _rec("user", [{"type": "tool_result", "tool_use_id": "tu1", "content": "Exit code 1\nls: cannot access", "is_error": True}], uuid="u2"),
        {"type": "summary", "summary": "a summary", "leafUuid": "x"},
        _rec("assistant", [{"type": "tool_use", "id": "tu2", "name": "Read", "input": {"file_path": "a.py"}}], message_id="m2"),
        _rec("user", [{"type": "tool_result", "tool_use_id": "tu2", "content": [{"type": "text", "text": "line one"}, {"type": "image", "source": {}}, {"type": "text", "text": "line two"}, {"type": "tool_reference", "tool_name": "x"}]}]),
        _rec("user", [{"type": "tool_result", "tool_use_id": "nope", "content": ""}]),                    # orphan + empty
        _rec("assistant", [{"type": "tool_use", "id": "tu3", "name": "Edit", "input": {"file_path": "a.py", "old_string": "x", "new_string": "y"}}], message_id="m3"),
        _rec("user", [{"type": "tool_result", "tool_use_id": "tu3", "content": "Permission denied", "is_error": True}], toolDenialKind="permission-rule"),
        _rec("assistant", [{"type": "tool_use", "id": "tu4", "name": "WebSearch", "input": {"query": "cats"}}], message_id="m3"),   # dangling
        _rec("user", [{"type": "text", "text": "<local-command-stdout>ok</local-command-stdout>"}], isMeta=True, origin={"kind": "task-notification"}),
        _rec("assistant", [{"type": "text", "text": "side"}], isSidechain=True, message_id="m9"),
        _rec("assistant", [{"type": "text", "text": "   "}], message_id="m4"),
        _rec("assistant", [{"type": "tool_use", "id": "tu5", "name": "Agent", "input": "{'prompt': 'do it'}"}], message_id="m5"),    # python-repr input
        _rec("user", [{"type": "tool_result", "tool_use_id": "tu5", "content": "done ✓"}]),
        _rec("assistant", "a plain string reply", message_id="m6"),                                       # string content, assistant
    ]


def subagent_records():
    return [
        _rec("user", "sub task", isSidechain=True, agentId="agent-1"),
        _rec("assistant", [{"type": "tool_use", "id": "s1", "name": "Grep", "input": {"pattern": "x", "path": "src"}}], isSidechain=True, agentId="agent-1", message_id="sm1"),
        _rec("user", [{"type": "tool_result", "tool_use_id": "s1", "content": "match", "is_error": False}], isSidechain=True, agentId="agent-1"),
    ]


def _write(path, records, gz=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.write(text)
    else:
        path.write_text(text, encoding="utf-8", newline="\n")
    return path


@pytest.fixture
def parsed():
    return ce.parse_records(main_records(), session_id=SID, source="main", project_folder="C--Users-X-Desktop-Proj")


# ---------------------------------------------------------------- record policy + counts


def test_drop_counts_and_record_policy(parsed):
    st = parsed.stats
    assert st["n_records"] == 19
    assert st["dropped_by_type"] == {"api-request-blob": 1, "summary": 1}
    assert st["sidechain_dropped"] == 1 and st["thinking_dropped"] == 1 and st["empty_text_skipped"] == 1
    assert st["kept_records"] == {"user": 7, "assistant": 9}
    assert st["tool_uses"] == 5 and st["tool_results"] == 5 and st["errors"] == 2
    assert st["orphan_results"] == 1 and st["dangling_tool_uses"] == 1
    assert st["assistant_messages"] == 6          # m1..m6; m9 is a dropped side-chain record
    assert st["human_text_turns"] == 1 and st["meta_text_turns"] == 1
    assert st["origin_kinds"] == {"human": 1, "task-notification": 1}
    assert st["permission_decisions"] == {"permission-rule": 1}
    assert st["result_items_dropped"] == {"image": 1, "tool_reference": 1}
    assert st["bad_lines"] == 0 and st["surrogates_replaced"] == 0


def test_event_table_kinds_join_and_taxonomies(parsed):
    ev = parsed.events
    assert [e.kind for e in ev] == ["text", "text", "tool_use", "tool_result", "tool_use", "tool_result", "tool_result",
                                    "tool_use", "tool_result", "tool_use", "text", "tool_use", "tool_result", "text"]
    assert [e.idx for e in ev] == list(range(len(ev)))
    assert ev[0].role == "user" and ev[0].origin_kind == "human" and not ev[0].is_meta
    assert ev[1].role == "assistant" and ev[1].message_id == "m1"
    bash_use, bash_res = ev[2], ev[3]
    assert bash_use.tool_name == "Bash" and bash_use.arg_kind == "command" and bash_use.tool_use_id == "tu1"
    assert bash_res.tool_name == "Bash" and bash_res.result_of_idx == 2 and bash_res.is_error is True and bash_res.result_class == "error"
    read_res = ev[5]
    assert read_res.tool_name == "Read" and read_res.is_error is None and read_res.result_class == "ok" and ev[4].arg_kind == "path"
    orphan = ev[6]
    assert orphan.tool_name == "unknown" and orphan.result_of_idx is None and orphan.result_class == "empty"
    denied = ev[8]
    assert denied.permission_decision == "permission-rule" and denied.result_class == "error" and denied.result_of_idx == 7
    assert ev[9].tool_name == "WebSearch" and ev[9].arg_kind == "text"
    assert ev[10].is_meta and ev[10].origin_kind == "task-notification" and ev[10].kind == "text"
    assert ev[11].arg_kind == "text"            # python-repr {'prompt': ...} parsed
    assert ev[13].role == "assistant" and parsed.lines[13] == "[claude] a plain string reply"
    assert all(e.source == "main" for e in ev) and parsed.project_class == "real_work"


def test_tokens_one_per_event_five_fields(parsed):
    toks = parsed.tokens
    assert len(toks) == len(parsed.events) and all(len(t.split("|")) == 5 for t in toks)
    assert toks[0].startswith("U|text|-|-|") and toks[2].startswith("A|Bash|command|-|")
    assert toks[3].startswith("U|Bash|-|error|") and toks[6] == "U|unknown|-|empty|5"   # "[tool_result:unknown] " = 22 bytes
    assert toks[13].startswith("A|text|-|-|")


# ---------------------------------------------------------------- rendering + spans


def test_rendering_matches_the_independent_renderer(parsed):
    expected, n_tool = crt.render_session(main_records())
    assert parsed.rendered == expected
    assert n_tool == parsed.stats["tool_uses"] + parsed.stats["tool_results"]
    assert parsed.rendered.startswith("[user] hello there\n[claude] I will run ls.\n[tool_use:Bash] {\"command\": \"ls\"")
    assert parsed.rendered.endswith("\n[claude] a plain string reply")


def test_span_map_round_trips_every_event_in_bytes(parsed):
    rb = parsed.rendered_bytes()
    assert parsed.spans_round_trip()
    for i, (s, e) in enumerate(parsed.spans):
        assert rb[s:e] == parsed.event_bytes(i) and e - s == parsed.events[i].bytes
    for (s0, e0), (s1, _) in zip(parsed.spans, parsed.spans[1:]):
        assert s1 == e0 + 1
    assert parsed.spans[-1][1] == len(rb) and len(parsed.rendered) != len(rb)      # the check mark is multi-byte


def test_result_text_and_stringify():
    assert ce._result_text([{"type": "text", "text": "a"}, "b", {"type": "image"}]) == "a\nb"
    assert ce.result_parts([{"type": "image"}, {"type": "document"}, 3])[1] == {"image": 1, "document": 1, "int": 1}
    assert ce._result_text(None) == "" and ce._result_text(7) == "7"
    assert ce._stringify_input({"b": 1, "a": "é"}) == '{"b": 1, "a": "é"}'
    assert ce._stringify_input("{'k': 'v'}") == '{"k": "v"}' and ce._stringify_input("not a dict repr") == "not a dict repr"


def test_lone_surrogates_are_replaced_not_fatal(tmp_path):
    bad = "\ud83d"
    recs = [_rec("user", f"broken {bad} emoji"),
            _rec("assistant", [{"type": "tool_use", "id": "t1", "name": f"To{bad}ol", "input": {"command": f"echo {bad}"}}], message_id="m"),
            _rec("user", [{"type": "tool_result", "tool_use_id": "t1", "content": f"out {bad}"}])]
    se = ce.parse_records(recs, session_id=SID)
    assert se.stats["surrogates_replaced"] == 4 and "�" in se.rendered and bad not in se.rendered
    assert se.spans_round_trip() and se.events[1].tool_name == "To�ol" and se.events[2].tool_name == "To�ol"
    p = tmp_path / f"{SID}.jsonl"                      # the same through a file: a "\ud83d" escape in the JSON text
    p.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    assert "\\ud83d" in p.read_text(encoding="utf-8")
    se2 = ce.parse_file(p, session_id=SID)
    assert se2.rendered == se.rendered and crt.render_session(recs)[0] == se.rendered


def test_non_object_lines_and_odd_messages_are_counted():
    se = ce.parse_records([[1, 2], "text", {"type": "user", "message": "not a dict"}, _rec("user", "ok")], session_id=SID)
    assert se.stats["dropped_by_type"] == {"(not an object)": 2} and [e.kind for e in se.events] == ["text"]


# ---------------------------------------------------------------- taxonomies


@pytest.mark.parametrize("inp,expected", [
    (None, "none"), ("", "none"), ({}, "none"), ("{}", "none"),
    ({"command": "ls", "file_path": "x"}, "command"),
    ({"file_path": "a.py", "old_string": "x"}, "path"), ({"path": "src"}, "path"), ({"notebook_path": "n.ipynb"}, "path"),
    ({"pattern": "x", "glob": "*.py"}, "json"), ({"query": "cats"}, "text"), ({"prompt": "p"}, "text"),
    ("free text", "text"), ("{'prompt': 'p'}", "text"), ([1, 2], "json"), ({"todos": []}, "json"),
])
def test_arg_kind_taxonomy(inp, expected):
    assert ce.arg_kind(inp) == expected


def test_result_class_and_size_bucket():
    assert ce.result_class("x", True) == "error" and ce.result_class("", True) == "error"
    assert ce.result_class("", None) == "empty" and ce.result_class([{"type": "image"}], False) == "empty"
    assert ce.result_class("ok", False) == "ok" and ce.result_class("ok", None) == "ok"
    assert [ce.size_bucket(n) for n in (0, 1, 2, 3, 4, 7, 8, 1023, 1024)] == [0, 1, 2, 2, 3, 3, 4, 10, 11]
    assert ce.size_bucket(10 ** 9) == 15


def test_project_class_heuristic():
    assert ce.project_class("C--tmp-crd-hproj-v2") == "harness_test"
    assert ce.project_class("c--Users-X-AppData-Local-Temp-pytest-of-X") == "harness_test"
    assert ce.project_class("c--Users-X-Desktop-Research-myrepo") == "real_work"
    assert ce.project_class("c--Users-X-Desktop-scratch-repo") == "harness_test"
    assert ce.project_class("c--Users-X-Desktop-Systems-proj--claude-worktrees-2") == "real_work"   # a worktree takes its parent's class
    assert ce.project_class("C--tmp-proj--claude-worktrees-ledger") == "harness_test"
    assert ce.project_class("c--Users-X-Desktop-worktree-tools") == "real_work"


# ---------------------------------------------------------------- files, gz, sub-agents, bad lines


def test_parse_session_with_gz_main_and_subagent_files(tmp_path):
    main = _write(tmp_path / f"{SID}.jsonl.gz", main_records(), gz=True)
    sub = _write(tmp_path / "agent-1.jsonl", subagent_records())
    se = ce.parse_session(main, [sub], session_id=SID, project_folder="C--tmp-x", agent_ids=["agent-1"])
    assert se.session_id == SID and se.source == "main" and se.project_class == "harness_test"
    assert len(se.events) == 14 and se.spans_round_trip() and len(se.subagents) == 1
    sa = se.subagents[0]
    assert sa.source == "subagent" and sa.parent_id == SID and sa.agent_id == "agent-1" and sa.session_id is None
    assert sa.stats["sidechain_dropped"] == 0 and [e.kind for e in sa.events] == ["text", "tool_use", "tool_result"]
    assert sa.events[2].result_of_idx == 1 and sa.events[2].is_error is False and sa.events[1].arg_kind == "path"
    assert "sub task" not in se.rendered and "[tool_use:Grep]" not in se.rendered     # never interleaved


def test_bad_lines_and_a_truncated_gz_are_counted_not_fatal(tmp_path):
    p = tmp_path / f"{SID}.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in main_records()[:4]) + '{"type": "user", "trunc', encoding="utf-8")
    se = ce.parse_file(p, session_id=SID)
    assert se.stats["bad_lines"] == 1 and se.stats["n_records"] == 4
    big = main_records() * 200
    data = gzip.compress("".join(json.dumps(r) + "\n" for r in big).encode("utf-8"))
    g = tmp_path / f"{SID}.jsonl.gz"
    g.write_bytes(data[:len(data) // 2])
    se2 = ce.parse_file(g, session_id=SID)
    assert 0 < se2.stats["n_records"] < len(big) and se2.stats["bad_lines"] >= 1 and se2.spans_round_trip()


def test_sessions_from_a_real_snapshot_group_subagents_under_their_parent(tmp_path):
    proj = tmp_path / "claude" / "projects" / "P"
    _write(proj / f"{SID}.jsonl", main_records())
    _write(proj / SID / "subagents" / "agent-1.jsonl", subagent_records())
    _write(proj / SID / "subagents" / "workflows" / "wf_1" / "agent-2.jsonl", subagent_records())
    _write(proj / SID / "subagents" / "workflows" / "wf_1" / "journal.jsonl", [{"ev": 1}])
    cfg = snap.roots_config(tmp_path / "claude")
    manifest = snap.build_snapshot(cfg)
    assert all(r["content_sha256"] for r in snap.snapshot_rows(manifest, "claude"))     # pinned with digests
    pairs = list(ce.sessions_from_snapshot(manifest, cfg))
    assert len(pairs) == 1
    main_row, subs = pairs[0]
    assert main_row["session_id"] == SID and [r["agent_id"] for r in subs] == ["agent-1", "agent-2"]   # journal excluded
    se = ce.parse_snapshot_session(manifest, cfg, main_row, subs)
    assert se.rendered == ce.parse_records(main_records(), session_id=SID).rendered and len(se.events) == 14
    assert [s.agent_id for s in se.subagents] == ["agent-1", "agent-2"] and all(s.parent_id == SID for s in se.subagents)
    assert all([e.kind for e in s.events] == ["text", "tool_use", "tool_result"] for s in se.subagents)
    (proj / f"{SID}.jsonl").write_text("{}\n", encoding="utf-8")                        # rewritten after the pin
    with pytest.raises(ValueError, match="pin again"):
        ce.parse_snapshot_session(manifest, cfg, main_row, subs)


def test_cli_file_mode_prints_counts_only(tmp_path, capsys):
    p = _write(tmp_path / f"{SID}.jsonl", main_records())
    assert ce.main(["--file", str(p)]) == 0
    out = capsys.readouterr().out
    assert "calls=5" in out and "errors=2" in out and "hello there" not in out


def test_independent_renderer_has_no_hidden_folder_exclusion(tmp_path, capsys):
    root = tmp_path / ".claude" / "projects"
    for name in ("research-project", "other"):
        _write(root / name / f"{SID}.jsonl", main_records())
    out = tmp_path / "t.jsonl"
    assert crt.main(["--root", str(tmp_path / ".claude"), "--out", str(out), "--min-bytes", "0"]) == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2
    assert crt.main(["--root", str(root), "--out", str(out), "--min-bytes", "0", "--exclude", "research"]) == 0
    assert [json.loads(line)["id"].split("_")[1] for line in out.read_text(encoding="utf-8").splitlines()] == ["other"]
    capsys.readouterr()
