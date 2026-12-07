"""Tests for the what-failed summary: counts, the kinds of failure, folding of tools that are not built in, and that
nothing private reaches the printed block or the two files. Synthetic rows and tmp_path folders only."""

import json

import pytest

from agent_logs import archive_snapshot as snap
from agent_logs import derive_labels as dl
from agent_logs import label as lml
from agent_logs import summary as sm

FOLDER = "C--Users-somebody-secret-project"
SECRET_TOOL = "mcp__acme-internal-server__lookup"
SECRET_DENIAL = "denied-by-acme-policy"


def sid(k):
    return f"aaaaaaaa-aaaa-aaaa-aaaa-{k:012d}"


def row(tool="Bash", label=False, source="main", group="g0", first="other", denial=None, no_match=False, siblings=0):
    return {"tool_name": tool, "label": label, "source": source, "group_id": group, "transcript": f"projects/{FOLDER}/x",
            "project_folder": FOLDER, "sibling_results_in_prefix": siblings,
            "label_side": {"result_first_line_class": first, "permission_decision": denial,
                           "no_match_substratum": no_match}}


@pytest.mark.parametrize("ls, kind", [
    ({"permission_decision": "permission-rule", "result_first_line_class": "other"}, "permission_rule"),
    ({"permission_decision": "user-rejected"}, "user_rejected"),
    ({"permission_decision": SECRET_DENIAL}, "denied_other"),
    ({"no_match_substratum": True, "result_first_line_class": "exit_code"}, "no_match"),
    ({"result_first_line_class": "exit_code"}, "exit_code"),
    ({"result_first_line_class": "tool_use_error"}, "tool_use_error"),
    ({"result_first_line_class": "empty"}, "empty"),
    ({"result_first_line_class": "other"}, "other"),
    ({}, "other"),
])
def test_every_failure_kind(ls, kind):
    assert sm.failure_kind(ls) == kind
    assert kind in dict(sm.FAILURE_KINDS)


def test_tools_not_built_in_are_folded():
    assert sm.tool_label("Bash") == "Bash" and sm.tool_label(SECRET_TOOL) == sm.OTHER_TOOLS
    assert sm.tool_label("MyCustomThing") == sm.OTHER_TOOLS and sm.tool_label(None) == sm.OTHER_TOOLS
    assert not any(t.startswith("mcp__") for t in sm.BUILTIN_TOOLS)


def _rows():
    rows = []
    for g in range(7):                                   # sessions g0..g6; g0 holds most failures
        for j in range(20):
            rows.append(row(tool="Bash", group=f"g{g}", label=(g == 0 and j < 10) or (g > 0 and j == 0),
                            first="exit_code", source="subagent" if j % 2 else "main", siblings=1 if j % 5 == 0 else 0))
    rows += [row(tool="Read", group="g1", label=True, first="tool_use_error"),
             row(tool=SECRET_TOOL, group="g2", label=True, denial=SECRET_DENIAL),
             row(tool=SECRET_TOOL, group="g2"),
             row(tool="Grep", group="g3", label=True, first="exit_code", no_match=True)]
    for k, t in enumerate(["Edit", "Write", "Glob", "WebFetch", "WebSearch", "Skill", "Monitor", "Agent", "TaskStop"]):
        rows.append(row(tool=t, group="g4", label=k == 0, first="empty"))
    return rows


def test_counts_rates_tools_kinds_and_concentration(tmp_path):
    rows = _rows()
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    s = sm.summarize_rows(path)
    n_fail = sum(r["label"] for r in rows)
    assert s["calls"] == len(rows) == 153 and s["failed"] == n_fail == 20
    assert s["main"]["calls"] + s["subagent"]["calls"] == s["calls"]
    assert s["main"]["failed"] + s["subagent"]["failed"] == s["failed"]
    # most failures first; ties by calls, then by name
    assert [t["tool"] for t in s["tools"][:4]] == ["Bash", "Edit", "Grep", "Read"] and s["tools"][0]["failed"] == 16
    assert len([t for t in s["tools"] if not t["tool"].endswith("built-in tools") and t["tool"] != sm.OTHER_TOOLS]) == 8
    assert [t["tool"] for t in s["tools"]][-2:] == ["4 more built-in tools", sm.OTHER_TOOLS]
    other = s["tools"][-1]
    assert other["calls"] == 2 and other["failed"] == 1 and other["distinct_tools"] == 1
    assert abs(sum(t["share_of_failures"] for t in s["tools"]) - 1.0) < 1e-9
    assert sum(t["calls"] for t in s["tools"]) == s["calls"]
    kinds = {k["kind"]: k["failed"] for k in s["kinds"]}
    assert kinds == {"exit_code": 16, "tool_use_error": 1, "denied_other": 1, "no_match": 1, "empty": 1}
    # per session: g0 10, g1 to g4 2 each (one Bash and one more), g5 and g6 1 each
    assert s["top_sessions"] == 5 and abs(s["top_sessions_share_of_failures"] - 18 / 20) < 1e-9
    assert s["sessions_with_rows"] == 7 and s["sessions_with_a_failure"] == 7
    assert s["rows_with_an_earlier_parallel_result"] == sum(1 for r in rows if r["sibling_results_in_prefix"])


def test_nothing_private_reaches_the_block_or_the_files(tmp_path):
    rows = _rows()
    path = tmp_path / "tool_call_errors.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    result = sm.summarize_out(tmp_path)
    paths = sm.write_summary(tmp_path, result)
    blob = "\n".join(sm.summary_lines(result)) + "".join(p.read_text(encoding="utf-8") for p in paths)
    for secret in (FOLDER, SECRET_TOOL, "acme", SECRET_DENIAL, "g0", "projects/"):
        assert secret not in blob, secret
    assert "other tools (MCP and custom)" in blob and "safe to paste" in blob
    assert json.loads(paths[1].read_text(encoding="utf-8")) == json.loads(json.dumps(result))
    assert paths[0].read_text(encoding="utf-8").splitlines() == sm.summary_lines(result)


def test_the_tally_kept_while_labelling_matches_the_file(tmp_path):
    rows = _rows()
    tally = sm.FailureTally()
    for r in rows:
        tally.add(r)
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert tally.to_dict() == sm.summarize_rows(path)


def test_no_rows_folder_is_a_plain_error(tmp_path, capsys):
    with pytest.raises(FileNotFoundError, match="run agent-logs"):
        sm.summarize_out(tmp_path)
    assert lml.main(["--out", str(tmp_path), "--summary-only"]) == 2
    assert "tool_call_errors.jsonl" in capsys.readouterr().err


# ---------------------------------------------------------------- end to end


def _rec(typ, content, n, **extra):
    r = {"type": typ, "uuid": f"u{n}", "timestamp": "2026-01-01T00:00:00Z", "message": {"role": typ, "content": content}}
    if typ == "assistant":
        r["message"]["id"] = extra.pop("msg_id", f"m{n}")
    r.update(extra)
    return r


def _session(k, calls=4):
    recs = [_rec("user", "tidy up", 0)]
    for j in range(1, calls + 1):
        err = (j + k) % 3 == 0
        name = SECRET_TOOL if j == 2 else "Bash"
        recs.append(_rec("assistant", [{"type": "tool_use", "id": f"t{j}", "name": name, "input": {"command": f"cat f{j}"}}], 2 * j))
        recs.append(_rec("user", [{"type": "tool_result", "tool_use_id": f"t{j}",
                                   "content": "Exit code 1\nno such file" if err else "ok", "is_error": err}], 2 * j + 1))
    return recs


def _write(claude, rel, records):
    p = claude / "projects" / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8", newline="\n")
    return p


@pytest.fixture
def claude(tmp_path):
    root = tmp_path / "home" / ".claude"
    for k in range(6):
        _write(root, f"{FOLDER}/{sid(k)}.jsonl", _session(k))
    _write(root, f"{FOLDER}/{sid(6)}.jsonl", [_rec("user", "just a question", 0), _rec("assistant", "an answer", 1)])
    return root


def test_the_run_prints_and_writes_the_summary(claude, tmp_path, capsys):
    out = tmp_path / "out"
    assert lml.main(["--claude-root", str(claude), "--out", str(out), "--progress", "0"]) == 0
    printed = capsys.readouterr().out
    txt = (out / "summary.txt").read_text(encoding="utf-8")
    assert txt.splitlines()[0] in printed and "What failed" in txt
    assert all(line in printed.splitlines() for line in txt.splitlines())
    for secret in (FOLDER, SECRET_TOOL, "acme", sid(0), str(tmp_path)):
        assert secret not in txt and secret not in (out / "summary.json").read_text(encoding="utf-8")
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))["tool_calls"]
    assert s["calls"] == 24 and s["failed"] == 8 and s["main_sessions_read"] == 7 and s["main_sessions_with_a_tool_call"] == 6
    assert "the other 1 made none, so they give no rows" in printed          # the card line and the summary line
    assert "Written to" in printed and "tool_call_errors.jsonl" in printed and "24 rows" in printed
    assert printed.index("What failed") > printed.index("Written to")       # the answer comes last, before privacy
    assert "summary.txt and summary.json hold counts only" in printed
    # the same block for the folder, without reading the logs
    assert lml.main(["--out", str(out), "--summary-only"]) == 0
    again = capsys.readouterr().out
    assert again.splitlines() == txt.splitlines()


def test_a_pinned_file_that_is_gone_is_reported_as_not_found_with_both_causes(claude, tmp_path, capsys):
    first = tmp_path / "first"
    assert lml.main(["--claude-root", str(claude), "--out", str(first), "--progress", "0"]) == 0
    (claude / "projects" / FOLDER / f"{sid(3)}.jsonl").unlink()
    second = tmp_path / "second"
    rc = lml.main(["--snapshot", str(first / "snapshot.json"), "--claude-root", str(claude), "--out", str(second),
                   "--progress", "0", "--check"])
    printed = capsys.readouterr().out
    assert rc == 3
    assert ("in the pin that were not found, so not read: 1 (deleted or moved since the pin with no copy left, or the "
            "pin was made from another folder; ") in printed
    assert ("log files in the pin that were not found, so not read: 1 (deleted or moved since the pin, or the pin was "
            "made from another folder)") in printed
    assert ("1 Claude Code log file in the pin was not found (deleted or moved since the pin, or the pin was made from "
            "another folder)") in printed and "could not be read as pinned" not in printed
    assert json.loads((second / "summary.json").read_text(encoding="utf-8"))["tool_calls"]["files_deleted_since_the_pin"] == 1


def test_a_file_that_could_not_be_read_at_the_pin_is_counted_in_the_summary(claude, tmp_path, capsys):
    """Found by an outside tester, 2026-12-02: a log file that could not be read when the logs were pinned was
    counted by the pin's lines and by the labelling block, while the summary block (the one made for pasting),
    summary.txt and summary.json said only how many main sessions were read."""
    bad = claude / "projects" / FOLDER / f"{sid(7)}.jsonl.gz"
    bad.write_bytes(b"these bytes are not gzip data\n")
    out = tmp_path / "out"
    assert lml.main(["--claude-root", str(claude), "--out", str(out), "--progress", "0"]) == 0
    printed = capsys.readouterr().out.splitlines()
    line = "  log files that could not be read when the logs were pinned, so not read: 1"
    assert printed.count(line) == 1 and printed.index(line) == printed.index(
        "  main sessions read: 7; 6 made a tool call that has a result, the other 1 made none, so they give no rows") + 1
    assert line in (out / "summary.txt").read_text(encoding="utf-8").splitlines()
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["tool_calls"]["files_unreadable_at_pin"] == 1
    assert lml.main(["--summary-only", "--out", str(out)]) == 0          # from the card, with no log read
    assert line in capsys.readouterr().out.splitlines()
    assert lml.main(["--claude-root", str(claude), "--progress", "0"]) == 0           # and without --out
    assert line in capsys.readouterr().out.splitlines()
    bad.unlink()                                                         # a run that meets no such file has no such line
    clean = tmp_path / "clean"
    assert lml.main(["--claude-root", str(claude), "--out", str(clean), "--progress", "0"]) == 0
    assert "when the logs were pinned" not in capsys.readouterr().out
    assert json.loads((clean / "summary.json").read_text(encoding="utf-8"))["tool_calls"]["files_unreadable_at_pin"] == 0


def test_a_pin_of_another_folder_is_not_reported_as_deleted_files(claude, tmp_path, capsys):
    """A pin made from one folder of logs, given to a run on another, printed that its Claude Code log files "were
    deleted since the pin" though nothing had been deleted. The files are reported as not found, and each line that
    counts them names causes that can be behind it."""
    first = tmp_path / "first"
    assert lml.main(["--claude-root", str(claude), "--out", str(first), "--progress", "0"]) == 0
    other = tmp_path / "other_home" / ".claude"
    for k in range(20, 23):
        _write(other, f"{FOLDER}/{sid(k)}.jsonl", _session(k))
    capsys.readouterr()
    rc = lml.main(["--snapshot", str(first / "snapshot.json"), "--claude-root", str(other), "--progress", "0", "--check"])
    printed = capsys.readouterr().out
    assert rc == 3 and all((claude / "projects" / FOLDER / f"{sid(k)}.jsonl").is_file() for k in range(7))
    assert "7 Claude Code log files in the pin were not found (deleted or moved since the pin, or the pin was made " \
           "from another folder)" in printed
    assert "log files in the pin that were not found, so not read: 7 (deleted or moved since the pin, or the pin was " \
           "made from another folder)" in printed
    assert "were deleted since the pin" not in printed and "files deleted since the pin" not in printed


def test_filters_are_named_in_the_summary(claude, tmp_path, capsys):
    out = tmp_path / "out"
    assert lml.main(["--claude-root", str(claude), "--out", str(out), "--progress", "0", "--limit", "3",
                     "--only-sessions-with-error"]) == 0
    printed = capsys.readouterr().out
    assert "NOTE: only the first 3 sessions were read (--limit)" in printed
    assert "every rate below is inflated" in printed


def test_a_failed_run_leaves_no_summary_of_an_earlier_one(claude, tmp_path, monkeypatch):
    out = tmp_path / "out"
    assert lml.main(["--claude-root", str(claude), "--out", str(out), "--progress", "0"]) == 0
    assert (out / "summary.txt").is_file()

    def boom(*a, **kw):
        raise RuntimeError("disk full")
    monkeypatch.setattr(dl, "derive", boom)
    with pytest.raises(RuntimeError):
        lml.label_my_logs(out, claude_root=str(claude), progress=0, log=lambda *_: None)
    assert not (out / "summary.txt").exists() and not (out / "summary.json").exists()


def test_card_keeps_the_main_only_tool_counts_and_adds_the_overall_ones(tmp_path):
    claude = tmp_path / ".claude"
    _write(claude, f"{FOLDER}/{sid(0)}.jsonl", _session(0))
    sub = _session(1)
    for r in sub:
        r["isSidechain"] = True
    _write(claude, f"{FOLDER}/{sid(0)}/subagents/agent-a1.jsonl", sub)
    cfg = snap.roots_config(claude)
    card = dl.derive(snap.build_snapshot(cfg), cfg, tmp_path / "o", progress=0)["errors"]
    main_only, overall = card["by_tool_name_main_emitted"], card["by_tool_name_main_and_subagent_emitted"]
    assert sum(sum(v.values()) for v in main_only.values()) == card["emitted"]["main_rows"] == 4
    assert sum(sum(v.values()) for v in overall.values()) == card["emitted"]["main_rows"] + card["emitted"]["subagent_rows"] == 8
    assert overall["Bash"]["neg"] + overall["Bash"].get("pos", 0) == 6


def test_one_of_everything_reads_in_the_singular(tmp_path):
    rows = [{"group_id": "g", "label": True, "tool_name": "Bash", "source": "main", "sibling_results_in_prefix": 1,
             "label_side": {"result_first_line_class": "exit_code"}}]
    p = tmp_path / "rows.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    s = sm.summarize_rows(p, {"counts": {}, "files_failed": [], "limit": 1})
    text = "\n".join(sm.summary_lines(s))
    assert "the session with the most failures holds 100.0 % of them" in text
    assert "1 of 1 session had a failure" in text and "only the first session was read (--limit)" in text
    assert "1 call (100.0 %) has an earlier parallel call's result in its text" in text
    turns = {"tool_calls": None, "aborted_turns": {"turns": 1, "aborted": 0, "rate": 0.0, "rollouts": 1}}
    assert "in 1 rollout" in "\n".join(sm.summary_lines(turns))
