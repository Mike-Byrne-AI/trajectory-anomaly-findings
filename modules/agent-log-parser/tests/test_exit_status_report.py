"""The exit-status report end to end: the ``shell`` field on the rows, the shareable block of the summary, the
by-program details that are not shareable, and the command that writes nothing unless it is given a folder.
Synthetic logs in tmp_path only."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agent_logs import archive_snapshot as snap
from agent_logs import derive_labels as dl
from agent_logs import label as lml
from agent_logs import summary as sm

SECRET = "acmesecrettool"            # a program name that must never reach the shareable summary


def sid(k):
    return f"aaaaaaaa-aaaa-aaaa-aaaa-{k:012d}"


def _session(k):
    """One session of eight calls. Every session: a seen `SECRET run` (fails in every fourth session), the same
    program piped into tail (never recorded as failed), a loop, a sequence, a background call, a PowerShell call,
    a Read, and a refused `sleep` line."""
    calls = [
        ("Bash", {"command": f"{SECRET} run --n {k}"}, k % 4 == 0, "Exit code 1\nboom"),
        ("Bash", {"command": f"cd repo && {SECRET} run --n {k} 2>&1 | tail -5"}, False, "ok"),
        ("Bash", {"command": f"for f in a b; do {SECRET} check $f; done"}, False, "ok"),
        ("Bash", {"command": "make build; echo done"}, False, "done"),
        ("Bash", {"command": "make serve", "run_in_background": True}, False, "started"),
        ("PowerShell", {"command": "Get-ChildItem | Select-Object -First 3"}, False, "ok"),
        ("Read", {"file_path": "notes.txt"}, False, "text"),
        ("Bash", {"command": "sleep 30; make test"}, k % 2 == 0, "<tool_use_error>Blocked: sleep</tool_use_error>"),
    ]
    recs = [{"type": "user", "uuid": "u0", "timestamp": "2026-01-01T00:00:00Z",
             "message": {"role": "user", "content": "go"}}]
    for j, (tool, inp, err, result) in enumerate(calls, 1):
        recs.append({"type": "assistant", "uuid": f"a{j}", "timestamp": "2026-01-01T00:00:00Z",
                     "message": {"role": "assistant", "id": f"m{j}",
                                 "content": [{"type": "tool_use", "id": f"t{j}", "name": tool, "input": inp}]}})
        recs.append({"type": "user", "uuid": f"r{j}", "timestamp": "2026-01-01T00:00:00Z",
                     "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{j}",
                                                              "content": result if err else "ok", "is_error": err}]}})
    return recs


N_SESSIONS = 24
PKG = Path(__file__).resolve().parents[1]


def test_a_name_the_output_cannot_encode_does_not_end_the_run(tmp_path):
    """Found by an outside tester, 2026-12-02: with the output sent to a file on Windows (code page 1252),
    `agent-logs --details` on logs that run a program with a Cyrillic name ended with a UnicodeEncodeError and a
    traceback (exit 1), and a folder of project folders named in letters outside that code page, given as
    --claude-root, ended a run with exit 2 and a codec's message. The command is started here as a process of
    its own whose output has that code page."""
    name = "тест"
    folder = tmp_path / "logs_日本" / "one project"
    folder.mkdir(parents=True)
    for k in range(4):
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in _session(k)).replace(SECRET, name)
        (folder / f"{sid(k)}.jsonl").write_bytes(text.encode("utf-8"))
    home = tmp_path / "home"
    home.mkdir()
    code = "import sys; from agent_logs import label; sys.exit(label.main(sys.argv[1:]))"
    env = {**os.environ, "PYTHONPATH": str(PKG), "PYTHONIOENCODING": "cp1252", "HOME": str(home),
           "USERPROFILE": str(home), "AGENT_LOG_ROOTS": ""}
    done = subprocess.run([sys.executable, "-B", "-c", code, "--claude-root", str(folder.parent), "--details",       # -B: no bytecode
                           "--progress", "0"], capture_output=True, env=env,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    out = done.stdout.decode("cp1252")
    assert "reading logs_\\u65e5\\u672c/ as the folder of project folders" in out
    named = [x.split()[0] for x in out.splitlines() if x.strip().startswith("\\u0442")]       # the by-program lines
    assert named and set(named) == {"\\u0442\\u0435\\u0441\\u0442"}
    assert "Traceback" not in done.stderr.decode("utf-8", "replace")


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    folder = home / ".claude" / "projects" / "C--Users-X-proj"
    folder.mkdir(parents=True)
    for k in range(N_SESSIONS):
        (folder / f"{sid(k)}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _session(k)), encoding="utf-8",
                                                newline="\n")
    monkeypatch.setattr(lml, "home_folder", lambda: home)
    return home


def _rows(out):
    return [json.loads(line) for line in (out / "tool_call_errors.jsonl").read_text(encoding="utf-8").splitlines()]


def test_every_row_carries_the_shell_field(home, tmp_path):
    out = tmp_path / "out"
    lml.label_my_logs(out, claude_root=home / ".claude", log=lambda *a, **k: None)
    rows = [r for r in _rows(out) if r["session_id"] == sid(1)]
    by_call = [r["shell"] for r in rows]
    assert [s and s["seen"] for s in by_call] == ["all", "none", "none", "none", "background", "not_read", None, "all"]
    assert [s and s["why"] for s in by_call] == [[], ["filter"], ["loop"], ["sequence"], ["background"], [], None, []]
    assert by_call[1]["program"] == SECRET and by_call[1]["subcommand"] == "run" and by_call[1]["first_program"] == "cd"
    assert by_call[5]["not_read"] == "powershell" and by_call[7]["first_program"] == "sleep"
    assert all("shell" in r and "shell" not in r["label_side"] for r in _rows(out))


def test_the_last_row_of_the_fixture_reads_as_written():
    from agent_logs.shell_status import read_command
    got = read_command("sleep 30; make test")
    assert (got["seen"], got["work_commands"], got["program"], got["first_program"]) == ("all", 1, "make", "sleep")


def test_the_summary_counts_whose_status_each_call_reports(home, tmp_path):
    out = tmp_path / "out"
    lml.label_my_logs(out, claude_root=home / ".claude", log=lambda *a, **k: None)
    shell = sm.summarize_out(out)["tool_calls"]["shell"]
    n = N_SESSIONS
    assert shell["calls"] == 7 * n                                           # every call but the Read
    seen = shell["seen"]
    assert {k: v["calls"] for k, v in seen.items()} == {"all": 2 * n, "none": 3 * n, "background": n, "not_read": n}
    assert seen["all"]["failed"] == n // 4 + n // 2 and seen["all"]["failed_by_exit_status"] == n // 4
    assert seen["none"]["failed"] == 0 and seen["all"]["rate"] == pytest.approx((n // 4 + n // 2) / (2 * n))
    assert shell["why"] == {"none": {"filter": n, "loop": n, "sequence": n}, "some": {}}
    assert shell["not_read"] == {"powershell": n}
    sp = shell["same_program"]                               # SECRET run: 24 seen (6 failed), 24 piped (0 recorded)
    assert sp == {"min_calls": 20, "programs": 1, "seen_calls": n, "seen_failed_by_exit_status": n // 4,
                  "not_seen_calls": n, "not_seen_failed_by_exit_status": 0,
                  "expected_at_the_seen_rate": pytest.approx(n // 4)}
    text = "\n".join(sm.summary_lines(sm.summarize_out(out)))
    assert "Exit status of shell calls" in text and "piped into a filter" in text and "it is in a loop's body" in text
    assert "(calls of one command; 1 program, each with its subcommand," in text
    assert "ran at least 20 times each way; not seen here means piped, or with another command after it):" in text
    assert "    status seen      24 calls   6 failed by exit status   25.00 %" in text
    assert ("    status not seen  24 calls   0 recorded as failed by exit status; at each program's seen rate, "
            "6 would be") in text
    assert "      not read: PowerShell 24" in text
    assert f"call's in {100 * 2 * n / (7 * n):.1f} % of them." in text
    assert "If the shell starts with default options, then for shell calls a failed command can go unrecorded" in text


def test_the_same_program_comparison_needs_enough_calls_each_way():
    tally = sm.FailureTally()
    for k in range(19):
        for seen in ("all", "none"):
            tally.add({"tool_name": "Bash", "label": False, "group_id": "g",
                       "shell": {"seen": seen, "why": [] if seen == "all" else ["filter"], "work_commands": 1,
                                 "program": "make", "subcommand": "", "first_program": "make"}})
    assert tally.same_program() is None and tally.shell_dict()["same_program"] is None
    assert "the same programs" not in "\n".join(sm.shell_lines(tally.shell_dict()))
    assert tally.same_program(min_calls=19)["programs"] == 1
    assert sm.FailureTally().shell_dict() is None                            # rows without the field: no block


def test_rows_written_before_the_field_give_no_shell_block(tmp_path):
    out = tmp_path / "old"
    out.mkdir()
    (out / "tool_call_errors.jsonl").write_text(json.dumps(
        {"tool_name": "Bash", "label": True, "group_id": "g", "source": "main",
         "label_side": {"result_first_line_class": "exit_code"}}) + "\n", encoding="utf-8")
    s = sm.summarize_out(out)
    assert "shell" not in s["tool_calls"] and "Exit status of shell calls" not in "\n".join(sm.summary_lines(s))
    assert sm.details_out(out)["programs"] == []
    assert "no shell call was read" in "\n".join(sm.details_lines(sm.details_out(out)))


def test_no_program_name_reaches_the_shareable_summary(home, tmp_path, capsys):
    out = tmp_path / "out"
    assert lml.main(["--claude-root", str(home / ".claude"), "--out", str(out), "--details"]) == 0
    printed = capsys.readouterr().out
    summary_json = (out / "summary.json").read_text(encoding="utf-8")
    summary_txt = (out / "summary.txt").read_text(encoding="utf-8")
    assert SECRET not in summary_json and SECRET not in summary_txt
    assert "sleep" not in summary_txt.replace("sleep 30", "")               # the refused first command is a detail
    details = (out / "details.txt").read_text(encoding="utf-8")
    assert f"{SECRET} run" in details and "not for sharing" in details and details in printed.replace("\r\n", "\n")
    assert "calls Claude Code refused to run, by the command the line starts with" in details
    assert f"{N_SESSIONS // 2} of {N_SESSIONS} calls" in details
    assert "details.txt" in printed.split("Written to")[1] and "details.txt names your programs" in printed
    d = sm.details_out(out)
    top = d["programs"][0]
    assert (top["program"], top["subcommand"]) == ("make", "test") and top["refused_by_claude_code"] == N_SESSIONS // 2
    assert d["refused"] == [{"first_program": "sleep", "calls": N_SESSIONS, "refused": N_SESSIONS // 2}]
    by_name = {(p["program"], p["subcommand"]): p for p in d["programs"]}
    assert by_name[(SECRET, "run")]["seen"] == {"all": N_SESSIONS, "none": N_SESSIONS}
    # a later run without --details removes the file; --summary-only --details writes it again
    assert lml.main(["--claude-root", str(home / ".claude"), "--out", str(out)]) == 0
    assert not (out / "details.txt").exists() and SECRET not in capsys.readouterr().out.split("Written to")[1]
    assert lml.main(["--out", str(out), "--summary-only", "--details"]) == 0
    assert (out / "details.txt").read_text(encoding="utf-8") == details and SECRET in capsys.readouterr().out
    assert lml.main(["--out", str(out), "--summary-only"]) == 0
    assert not (out / "details.txt").exists() and SECRET not in capsys.readouterr().out


def _files(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


def test_without_out_nothing_is_written_and_the_summary_is_the_same(home, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    before = _files(tmp_path)
    assert lml.main([]) == 0
    printed = capsys.readouterr().out
    assert _files(tmp_path) == before                                        # no folder, no pin, no rows
    assert "reading the Claude Code logs in ~/.claude" in printed.splitlines()[0]
    assert f"rows: {8 * N_SESSIONS} (every session), not written (no --out folder was given)" in printed
    assert "Nothing was written: your logs were only read." in printed and "run again with --out DIR" in printed
    assert "the pin is in" not in printed and "Written to" not in printed and SECRET not in printed
    assert "Exit status of shell calls" in printed
    out = tmp_path / "out"
    cuts = {"tail_bytes": 1024, "call_bytes": 4096}                          # the command's defaults
    lml.label_my_logs(out, claude_root=home / ".claude", log=lambda *a, **k: None, **cuts)
    got = lml.read_my_logs(claude_root=home / ".claude", log=lambda *a, **k: None, keep_rows=True, **cuts)
    assert got["summary"] == sm.summarize_out(out)
    assert got["details"] == sm.details_out(out)
    assert "\n".join(sm.summary_lines(got["summary"])) in printed.replace("\r\n", "\n")
    assert [set(r) for r in got["rows"]] == [set(lml.ROW_FIELDS_KEPT)] * (8 * N_SESSIONS)
    assert [r["call_text"] for r in got["rows"]] == [r["call_text"] for r in _rows(out)]
    assert lml.read_my_logs(claude_root=home / ".claude", log=lambda *a, **k: None)["rows"] is None
    assert got["cards"]["errors"]["rows_written"] == 0 and got["cards"]["errors"]["rows_labelled"] == 8 * N_SESSIONS
    assert lml.main(["--details"]) == 0
    assert f"{SECRET} run" in capsys.readouterr().out and _files(tmp_path) == _files(tmp_path)
    assert not (tmp_path / "details.txt").exists()


def test_flags_that_need_a_folder_say_so(home, capsys):
    for flags, needle in ((["--summary-only"], "--summary-only reads the rows a run has written"),
                          (["--write-texts"], "--write-texts writes texts.jsonl")):
        with pytest.raises(SystemExit) as e:
            lml.main(flags)
        assert e.value.code == 2 and needle in capsys.readouterr().err


def test_derive_without_a_folder_writes_nothing_and_feeds_the_sinks(home, tmp_path):
    cfg = snap.roots_config(home / ".claude", None)
    manifest = snap.build_snapshot(cfg)
    seen = []
    cards = dl.derive(manifest, cfg, None, sinks={"errors": seen.append}, log=lambda *a, **k: None, call_bytes=4096)
    assert len(seen) == 8 * N_SESSIONS == cards["errors"]["rows_labelled"] and cards["errors"]["rows_written"] == 0
    assert cards["errors"]["checks"]["cut_check_pass"] and "stale_outputs_removed" in cards["errors"]
    with pytest.raises(ValueError, match="write_texts needs a folder"):
        dl.derive(manifest, cfg, None, write_texts=True, log=lambda *a, **k: None)
    line = [x for x in dl.summary_lines(cards) if x.startswith("  rows")][0]
    assert line == f"  rows: {8 * N_SESSIONS} (every session), not written (no --out folder was given)"


def test_a_folder_of_project_folders_under_another_name_is_read(home, tmp_path, capsys):
    """An export or a published data set keeps the logs as transcripts/<project>/<session>.jsonl."""
    export = tmp_path / "data set" / "transcripts"
    export.parent.mkdir()
    (home / ".claude" / "projects").rename(export)
    assert snap.claude_root_and_dir(export) == (export.parent, "transcripts")
    assert snap.roots_config(export, None) == {"claude_archive_root": str(export.parent), "codex_archive_root": None,
                                               "claude_projects_dir": "transcripts"}
    out = tmp_path / "out"
    assert lml.main(["--claude-root", str(export), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert printed.splitlines()[0].startswith("No projects/ folder there: reading transcripts/ as the folder of project")
    rows = _rows(out)
    assert len(rows) == 8 * N_SESSIONS and all(r["transcript"].startswith("transcripts/C--Users-X-proj/") for r in rows)
    assert lml.main(["--claude-root", str(export)]) == 0 and "Exit status of shell calls" in capsys.readouterr().out
    # the pin made from it is read again from the same folder
    assert lml.main(["--claude-root", str(export), "--snapshot", str(out / "snapshot.json"), "--out", str(tmp_path / "o2")]) == 0
    assert len(_rows(tmp_path / "o2")) == 8 * N_SESSIONS
    # a roots file can name it too; a folder that holds no project folders is still refused, and the error says what to pass
    cfg_file = tmp_path / "roots.json"
    cfg_file.write_text(json.dumps({"claude_archive_root": str(export.parent), "claude_projects_dir": "transcripts",
                                    "codex_archive_root": None}), encoding="utf-8")
    assert snap.load_archives_config(cfg_file)["claude_projects_dir"] == "transcripts"
    with pytest.raises(FileNotFoundError, match="pass the folder whose subfolders hold the session .jsonl files"):
        snap.roots_config(tmp_path / "data set", None)
    assert not snap.holds_project_folders(tmp_path / "nowhere") and snap.holds_project_folders(export)


# ---------------------------------------------------------------- the check of the shell's options


def _zero_row(code, zero=True):
    """A Bash row whose line must end with status 0 in a default shell (or not), recorded with exit code `code`."""
    return {"tool_name": "Bash", "label": code is not None, "group_id": "g", "source": "main",
            "label_side": {"result_first_line_class": "exit_code" if code is not None else "other", "exit_code": code},
            "shell": {"seen": "none", "why": ["sequence"], "work_commands": 1, "program": "make", "subcommand": "",
                      "first_program": "make", "always_zero": zero}}


def _check(codes, zero=True):
    tally = sm.FailureTally()
    for code in codes:
        tally.add(_zero_row(code, zero))
    return tally.default_shell_check()


def test_the_check_of_the_shells_options():
    def both(zero_codes, pipe_codes):
        tally = sm.FailureTally()
        for code in zero_codes:
            tally.add(_zero_row(code))
        for code in pipe_codes:
            row = _zero_row(code, zero=False)
            row["shell"]["filter_status"] = True
            tally.add(row)
        return tally.default_shell_check()
    assert both([None] * 200, [None] * 300) == {
        "calls_that_must_end_with_0": 200, "recorded_with_a_failing_exit_code": 0, "pipelines_into_a_filter": 300,
        "pipelines_recorded_with_a_failing_exit_code": 0, "verdict": "holds"}
    # 2 is what a shell gives for a line it cannot parse, 128 and above is usually a signal: neither is counted
    got = both([None] * 190 + [2] * 6 + [137, 143, 141, 130], [None] * 40 + [2, 141])
    assert (got["recorded_with_a_failing_exit_code"], got["pipelines_recorded_with_a_failing_exit_code"],
            got["verdict"]) == (0, 0, "holds")
    assert both([None] * 195 + [1, 1, 127, 3, 1], [None] * 300)["verdict"] == "does not hold"      # set -e shows
    assert both([None] * 200, [None] * 290 + [1] * 10)["verdict"] == "does not hold"               # pipefail shows
    assert both([None] * 198 + [1, 1], [None] * 300)["verdict"] == "holds"       # two calls are not three
    assert both([None] * 997 + [1, 1, 1], [None] * 300)["verdict"] == "holds"    # three of a thousand are under 1 %
    assert both([None] * 20, [None] * 300)["verdict"] == "too few calls"          # either kind too small
    assert both([None] * 200, [None] * 20)["verdict"] == "too few calls"
    assert both([None] * 17 + [1, 1, 1], [])["verdict"] == "does not hold"        # few calls, but three of them failed
    assert _check([1] * 50, zero=False)["verdict"] == "too few calls"
    assert _check([None] * 200)["verdict"] == "too few calls"                     # no pipeline into a filter at all
    old = sm.FailureTally()                                  # rows written before the exit code was kept
    row = _zero_row(None)
    del row["label_side"]["exit_code"]
    old.add(row)
    assert old.default_shell_check()["verdict"] == "no exit codes"


def test_the_block_withdraws_its_conclusion_when_the_check_fails():
    def block(codes):
        tally = sm.FailureTally()
        for code in codes:
            tally.add(_zero_row(code))
        return "\n".join(sm.shell_lines(tally.shell_dict()))
    def with_pipes(codes, pipes=40):
        tally = sm.FailureTally()
        for code in codes:
            tally.add(_zero_row(code))
        for _ in range(pipes):
            row = _zero_row(None, zero=False)
            row["shell"]["filter_status"] = True
            tally.add(row)
        return "\n".join(sm.shell_lines(tally.shell_dict()))
    def flat(text):
        return " ".join(text.split())
    good = flat(with_pipes([None] * 60))
    assert ("check of the shell's options: 60 calls end in echo or true after other commands, and 40 end in one "
            "pipeline into a filter") in good
    assert "0 of the first kind and 0 of the second were recorded with a failing exit code" in good
    assert "the logs show nothing against it" in good and "WARNING" not in good and "under this check's bar" not in good
    assert "So for shell calls a failed command can go unrecorded" in good and "why a command's status does not" in good
    # a few failing codes under the bar: the counts are given, and the block does not say the logs show nothing
    some = flat(with_pipes([None] * 298 + [1, 1], pipes=300))
    assert "2 of the first kind and 0 of the second were recorded with a failing exit code" in some
    assert "the logs show nothing against it" not in some and "WARNING" not in some
    assert ("That is under this check's bar (3 calls or more that make up 1 % or more of a kind), so the classes "
            "above, which assume default options, are kept.") in some
    assert "So for shell calls a failed command can go unrecorded" in some
    bad = flat(with_pipes([None] * 50 + [1] * 10))
    assert "WARNING: 60 calls end in echo or true after other commands, and 40 end in one pipeline into a filter" in bad
    assert "but 10 of the first kind and 0 of the second were recorded with a failing exit code" in bad
    assert "So this shell does not report like one: `set -e` or `pipefail` may be on from the start (Claude Code applies the shell options it captures from the rc file)" in bad
    assert "or the shell is not bash" in bad
    assert "can be recorded cannot be read from them. (A failed command can still go unrecorded.)" in bad
    assert "So for shell calls" not in bad and "why a command's status" not in bad and "the same programs" not in bad
    few = flat(block([None] * 5))
    assert "5 calls end in echo or true after other commands, and 0 end in one pipeline into a filter" in few
    assert "Under 30 of a kind is too few to tell" in few
    assert "If the shell starts with default options, then for shell calls a failed command can go unrecorded" in few


def test_a_strict_shell_is_found_from_the_logs_and_said(tmp_path, capsys, monkeypatch):
    """Logs of a shell that runs with `set -e`: `make; echo done` is recorded with make's exit code."""
    claude = tmp_path / ".claude"
    folder = claude / "projects" / "P"
    folder.mkdir(parents=True)
    for k in range(40):
        recs = [{"type": "user", "uuid": "u0", "message": {"role": "user", "content": "go"}}]
        for j, (command, err) in enumerate([("make build; echo done", k % 4 == 0), ("ls src", False)], 1):
            recs.append({"type": "assistant", "uuid": f"a{j}", "message": {"id": f"m{j}", "role": "assistant", "content": [
                {"type": "tool_use", "id": f"t{j}", "name": "Bash", "input": {"command": command}}]}})
            recs.append({"type": "user", "uuid": f"r{j}", "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": f"t{j}", "content": "Exit code 1\nboom" if err else "ok",
                 "is_error": err}]}})
        (folder / f"{sid(k)}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    out = tmp_path / "out"
    assert lml.main(["--claude-root", str(claude), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "WARNING: 40 calls end in echo or true after other commands, and 0 end in" in printed
    assert "but 10 of the first kind and 0 of the second were recorded" in printed
    assert "for shell calls a failed command can go unrecorded" not in printed
    rows = _rows(out)
    assert [r["label_side"]["exit_code"] for r in rows[:2]] == [1, None] and rows[0]["shell"]["always_zero"] is True
    check = sm.summarize_out(out)["tool_calls"]["shell"]["default_shell_check"]
    assert check == {"calls_that_must_end_with_0": 40, "recorded_with_a_failing_exit_code": 10,
                     "pipelines_into_a_filter": 0, "pipelines_recorded_with_a_failing_exit_code": 0,
                     "verdict": "does not hold"}
    assert lml._shell_verdict(sm.summarize_out(out)) == "does not hold" and lml._shell_verdict(None) is None
    # the floor's second block is told, and says its calls are not what it names
    from agent_logs import floor_check as fc
    seen = {"status": "done", "rows": 40, "bash_rows": 80, "sessions": 40, "positives": 0, "auroc": 0.5,
            "interval_95": [0.4, 0.6], "program_auroc": 0.5, "text_minus_program": 0.0, "warnings": []}
    result = {"status": "done", "rows": 80, "rows_in_file": 80, "sessions": 40, "sessions_in_file": 40,
              "positives": 10, "auroc": 0.6, "interval_95": [0.5, 0.7], "tool_name_auroc": 0.5,
              "text_minus_tool_name": 0.1, "n_folds": 5, "seconds": 1.0, "seed": 0, "status_seen": seen}
    warning = "WARNING: the exit-status block's check of the shell's options failed"
    assert warning in fc.floor_lines(result, shell_check="does not hold")[-1]
    assert warning not in "\n".join(fc.floor_lines(result, shell_check="holds"))
    assert warning not in "\n".join(fc.floor_lines(result))
    # nothing to warn about when the floor did not run
    assert "WARNING" not in "\n".join(fc.floor_lines({"status": "not installed", "error": "x"}, shell_check="does not hold"))
