"""Tests for the one-step entry point, on a fake home folder laid out like ~/.claude and ~/.codex."""

import json
import os

import pytest

from agent_logs import archive_snapshot as snap
from agent_logs import label as lml

SID = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
RID = "eeeeeeee-eeee-eeee-eeee-00000000100b"
RID_Z = "eeeeeeee-eeee-eeee-eeee-00000000100d"


def _claude_session(k):
    def rec(typ, content, n):
        r = {"type": typ, "uuid": f"u{n}", "timestamp": "2026-01-01T00:00:00Z", "message": {"role": typ, "content": content}}
        if typ == "assistant":
            r["message"]["id"] = f"m{n}"
        return r
    recs = [rec("user", "tidy up", 0)]
    for j in range(1, 5):
        err = (j + k) % 3 == 0
        recs.append(rec("assistant", [{"type": "tool_use", "id": f"t{j}", "name": "Bash", "input": {"command": f"cat f{j}"}}], 2 * j))
        recs.append(rec("user", [{"type": "tool_result", "tool_use_id": f"t{j}", "content": "Exit code 1\nno such file" if err else "ok",
                                  "is_error": err}], 2 * j + 1))
    return recs


def _rollout(thread):
    def r(typ, payload):
        return {"type": typ, "timestamp": "2026-01-01T00:00:00Z", "payload": payload}
    return [r("session_meta", {"id": thread, "source": "cli"}),
            r("event_msg", {"type": "task_started", "turn_id": "A"}),
            r("response_item", {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "do X"}]}),
            r("event_msg", {"type": "turn_aborted", "turn_id": "A", "reason": "interrupted"}),
            r("event_msg", {"type": "task_started", "turn_id": "B"}),
            r("response_item", {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "do Y"}]}),
            r("event_msg", {"type": "task_complete", "turn_id": "B"})]


def _lines(records):
    return "".join(json.dumps(x) + "\n" for x in records)


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    for k in range(6):
        p = home / ".claude" / "projects" / "C--Users-X-proj" / f"{SID[:-1]}{k}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_lines(_claude_session(k)), encoding="utf-8", newline="\n")
    d = home / ".codex" / "sessions" / "2026" / "01" / "01"
    d.mkdir(parents=True)
    (d / f"rollout-2026-01-01T00-00-00-{RID}.jsonl").write_text(_lines(_rollout("th-1")), encoding="utf-8")
    try:
        import zstandard
        (d / f"rollout-2026-01-01T00-00-01-{RID_Z}.jsonl.zst").write_bytes(
            zstandard.ZstdCompressor().compress(_lines(_rollout("th-2")).encode("utf-8")))
    except ImportError:
        pass
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    return home


def test_label_my_logs_end_to_end_from_a_home_folder(home, tmp_path, capsys):
    out = tmp_path / "labels"
    rc = lml.main(["--claude-root", "~/.claude", "--codex-root", "~/.codex", "--out", str(out), "--progress", "0", "--check"])
    printed = capsys.readouterr().out
    assert rc == 0, printed
    for name in ("snapshot.json", "snapshot.json.sha256", "tool_call_errors.jsonl", "tool_call_errors.card.json",
                 "aborted_turns.jsonl", "aborted_turns.card.json"):
        assert (out / name).is_file(), name
    assert not (out / "texts.jsonl").exists()
    rows = [json.loads(line) for line in (out / "tool_call_errors.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 24 and sum(r["label"] for r in rows) == 8
    assert all(r["prefix_tail"].endswith(f'"command": "cat f{(r["event_idx"] + 1) // 2}"}}') for r in rows)
    assert all("Exit code 1\nno such file" not in r["prefix_tail"].split("\n")[-1] for r in rows)
    assert all(r["call_text"] == r["prefix_tail"].split("\n")[-1] for r in rows)    # the call's own line
    turns = [json.loads(line) for line in (out / "aborted_turns.jsonl").read_text(encoding="utf-8").splitlines()]
    n_rollouts = 2 if snap.zstd_available() else 1
    assert len(turns) == 2 * n_rollouts and sum(t["label"] for t in turns) == n_rollouts
    assert "Pinned 6 Claude Code log files" in printed and "Failed tool calls (is_error)" in printed
    assert "planted control: passed" in printed and "Privacy:" in printed
    for word in ("Gate", "T1", "T2"):
        assert word not in printed


def test_reuse_a_pin_and_accept_the_projects_folder(home, tmp_path, capsys):
    first = tmp_path / "first"
    assert lml.main(["--claude-root", "~/.claude", "--out", str(first), "--progress", "0"]) == 0
    second = tmp_path / "second"
    assert lml.main(["--snapshot", str(first / "snapshot.json"), "--claude-root", "~/.claude/projects",
                     "--out", str(second), "--progress", "0"]) == 0
    printed = capsys.readouterr().out
    assert "Using the pin in" in printed and not (second / "snapshot.json").exists()
    assert (first / "tool_call_errors.jsonl").read_bytes() == (second / "tool_call_errors.jsonl").read_bytes()
    assert lml.main(["--snapshot", str(first / "snapshot.json"), "--codex-root", "~/.codex", "--out", str(second)]) == 2
    assert "--claude-root" in capsys.readouterr().err


def test_zstd_rollouts_are_counted_and_reported_without_the_codec(home, tmp_path, monkeypatch, capsys):
    pytest.importorskip("zstandard")
    monkeypatch.setattr(snap, "_zstd", None)
    out = tmp_path / "nozstd"
    assert lml.main(["--codex-root", "~/.codex", "--out", str(out), "--progress", "0"]) == 0
    printed = capsys.readouterr().out
    card = json.loads((out / "aborted_turns.card.json").read_text(encoding="utf-8"))
    assert card["counts"]["rollouts_unreadable_without_zstandard"] == 1 and card["counts"]["rollouts_parsed"] == 1
    assert "python -m pip install zstandard" in printed and not (out / "tool_call_errors.jsonl").exists()


def test_errors_are_plain(home, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lml, "home_folder", lambda: tmp_path / "a home with no logs")
    with pytest.raises(SystemExit):
        lml.main(["--out", str(tmp_path / "x")])
    err = capsys.readouterr().err
    assert "--claude-root" in err and "holds no projects/ folder" in err and not (tmp_path / "x").exists()
    assert lml.main(["--claude-root", str(tmp_path / "nowhere"), "--out", str(tmp_path / "x")]) == 2
    assert "projects/" in capsys.readouterr().err
    assert lml.main(["--claude-root", "~/.claude", "--out", str(tmp_path / "x"), "--labels", "everything"]) == 2


@pytest.mark.parametrize("flag", ["--claude-root", "--codex-root", "--out", "--snapshot"])
@pytest.mark.parametrize("empty", ["", "  "])
def test_an_empty_name_for_a_folder_is_refused_before_any_log_is_read(flag, empty, home, tmp_path, monkeypatch, capsys):
    """As from an unset shell variable (--claude-root "$LOGS"). Until 2026-12-02 an empty --claude-root read the
    home folder's logs, an empty --out wrote into the current folder, and an empty --codex-root ended in a traceback."""
    monkeypatch.setattr(lml, "home_folder", lambda: home)          # the default would find logs here
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)                                        # and an empty --out would write here
    named = [] if flag == "--claude-root" else ["--claude-root", str(home / ".claude")]
    for argv in ([flag, empty], named + [flag, empty], [flag, empty, "--summary-only"]):
        with pytest.raises(SystemExit) as stop:
            lml.main(argv)
        got = capsys.readouterr()
        assert stop.value.code == 2 and f"{flag} was given an empty name" in got.err
        assert got.out == "" and list(work.iterdir()) == []


def test_an_empty_root_from_python_is_a_plain_error(home):
    for kwargs in ({"claude_root": ""}, {"codex_root": ""}, {"claude_root": str(home / ".claude"), "codex_root": " "}):
        with pytest.raises(ValueError, match="is an empty name"):
            snap.roots_config(**kwargs)


@pytest.mark.parametrize("name", ["$AGENT_LOGS_TEST_NOTHING", "${AGENT_LOGS_TEST_NOTHING}", "%AGENT_LOGS_TEST_NOTHING%"])
def test_a_root_whose_name_expands_to_nothing_is_refused(name, home, tmp_path, monkeypatch, capsys):
    """A variable that is set and empty, reaching the tool unexpanded: the tool expands it itself, and an empty
    name is the current folder to Python. Until the review of 2026-12-02 the logs under the current folder were read."""
    monkeypatch.setenv("AGENT_LOGS_TEST_NOTHING", "")
    if os.path.expandvars(name) != "":
        pytest.skip("this system does not expand that spelling")   # %NAME% outside Windows
    monkeypatch.chdir(home / ".claude")                            # the current folder holds projects/
    for kwargs in ({"claude_root": name}, {"codex_root": name}):
        with pytest.raises(ValueError, match="is an empty name"):
            snap.roots_config(**kwargs)
    for flag in ("--claude-root", "--codex-root"):
        assert lml.main([flag, name, "--progress", "0"]) == 2
        got = capsys.readouterr()
        assert "is an empty name" in got.err and "Pinned" not in got.out
    assert not snap.names_nothing(".") and not snap.names_nothing("~/.claude") and snap.names_nothing(" ")


def test_an_empty_out_folder_from_python_is_refused(home, tmp_path, monkeypatch):
    """The command refuses --out "" itself; from Python the empty text was the current folder."""
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    for out in ("", "  "):
        with pytest.raises(ValueError, match="folder to write into is an empty name"):
            lml.label_my_logs(out, claude_root=str(home / ".claude"), log=lambda *a, **k: None)
    assert list(work.iterdir()) == []


@pytest.mark.parametrize("flag", ["--claude-root", "--codex-root", "--config", "--out"])
def test_an_empty_name_is_refused_by_the_snapshot_command_too(flag, home, tmp_path, monkeypatch, capsys):
    """Until the review of 2026-12-02 an --out of blanks ended in a traceback there."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AGENT_LOG_ROOTS", raising=False)
    argv = ["--claude-root", str(home / ".claude"), "--out", "pin.json"]
    argv = argv + [flag, " "] if flag not in argv else [" " if k == argv.index(flag) + 1 else a for k, a in enumerate(argv)]
    with pytest.raises(SystemExit) as stop:
        snap.main(argv)
    assert stop.value.code == 2 and f"{flag} was given an empty name" in capsys.readouterr().err
    assert not (tmp_path / "pin.json").exists()


def test_check_fails_when_nothing_was_labelled(home, tmp_path, capsys):
    """Until 2026-12-02 --check exited 0 when no log was found, and when the logs do not carry the label asked for."""
    none = tmp_path / "none" / ".claude"
    (none / "projects").mkdir(parents=True)
    assert lml.main(["--claude-root", str(none)]) == 0             # without --check, nothing to read is not a failure
    assert "No logs found to label." in capsys.readouterr().out
    failed = "--check failed: nothing was labelled."
    assert lml.main(["--claude-root", str(none), "--check"]) == 3
    out = capsys.readouterr().out
    assert "No logs found to label." in out and out.rstrip().splitlines()[-1] == failed
    assert lml.main(["--claude-root", str(none), "--out", str(tmp_path / "o"), "--check"]) == 3
    assert capsys.readouterr().out.rstrip().splitlines()[-1] == failed
    # logs with tool calls, asked only for the label that Claude Code logs do not carry
    assert lml.main(["--claude-root", str(home / ".claude"), "--labels", "aborts", "--check"]) == 3
    assert capsys.readouterr().out.rstrip().splitlines()[-1] == failed


def test_check_fails_on_a_rollout_whose_only_turn_never_ends(tmp_path, capsys):
    """Such a rollout gives a card that counts no row. Until the review of 2026-12-02 the run passed --check."""
    day = tmp_path / "codex" / "sessions" / "2026" / "01" / "01"
    day.mkdir(parents=True)
    (day / f"rollout-2026-01-01T00-00-00-{RID}.jsonl").write_text(_lines(_rollout("th-1")[:3]), encoding="utf-8")
    assert lml.main(["--codex-root", str(tmp_path / "codex"), "--progress", "0"]) == 0
    assert "0 ended turns" in capsys.readouterr().out
    for more in ([], ["--out", str(tmp_path / "o")]):
        assert lml.main(["--codex-root", str(tmp_path / "codex"), "--progress", "0", "--check"] + more) == 3
        assert capsys.readouterr().out.rstrip().splitlines()[-1] == "--check failed: nothing was labelled."
    (day / f"rollout-2026-01-01T00-00-00-{RID}.jsonl").write_text(_lines(_rollout("th-1")), encoding="utf-8")
    assert lml.main(["--codex-root", str(tmp_path / "codex"), "--progress", "0", "--check"]) == 0    # turns that ended


def test_check_beside_summary_only_is_refused(home, tmp_path, capsys):
    """--summary-only labels nothing, so --check has nothing to pass; it used to be passed over and the run exit 0."""
    out = tmp_path / "o"
    assert lml.main(["--claude-root", str(home / ".claude"), "--out", str(out), "--progress", "0"]) == 0
    capsys.readouterr()
    before = sorted((p.name, p.read_bytes()) for p in out.iterdir())
    with pytest.raises(SystemExit) as stop:
        lml.main(["--out", str(out), "--summary-only", "--check"])
    got = capsys.readouterr()
    assert stop.value.code == 2 and "--summary-only labels nothing" in got.err and got.out == ""
    assert sorted((p.name, p.read_bytes()) for p in out.iterdir()) == before
    assert lml.main(["--out", str(out), "--summary-only"]) == 0


@pytest.mark.parametrize("value", ["", ",", " , "])
def test_a_labels_list_that_names_no_label_is_refused(value, home, tmp_path, monkeypatch, capsys):
    """Until 2026-12-02 it was taken, nothing was labelled, and the run said that no logs were found."""
    for more in ([], ["--check"], ["--out", str(tmp_path / "o")]):
        assert lml.main(["--claude-root", str(home / ".claude"), "--labels", value] + more) == 2
        got = capsys.readouterr()
        assert "--labels names no label" in got.err and "No logs found" not in got.out
    assert not (tmp_path / "o").exists()
    monkeypatch.setattr(lml, "home_folder", lambda: home)          # with no root named, the default finds logs here
    assert lml.main(["--labels", value]) == 2
    got = capsys.readouterr()
    assert "--labels names no label" in got.err and got.out == ""  # no line that says the logs are being read


def test_with_neither_root_it_uses_the_home_claude_folder_and_says_so_first(home, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lml, "home_folder", lambda: home)
    assert lml.default_claude_root() == home / ".claude"
    out = tmp_path / "default"
    assert lml.main(["--out", str(out), "--progress", "0"]) == 0
    printed = capsys.readouterr().out
    assert printed.splitlines()[0] == ("No --claude-root or --codex-root given: reading the Claude Code logs in "
                                       "~/.claude (the default).")
    assert printed.splitlines()[1] == ("Codex rollouts under ~/.codex are not read: to add them, name both roots "
                                       "(--claude-root ~/.claude --codex-root ~/.codex).")
    assert str(home) not in printed                    # no line shows where the home folder is
    rows = (out / "tool_call_errors.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 24 and not (out / "aborted_turns.jsonl").exists()          # Codex is never a default
    monkeypatch.setattr(lml, "home_folder", lambda: tmp_path / "elsewhere")
    assert lml.default_claude_root() is None


def test_with_only_the_codex_root_no_claude_code_log_is_read_and_the_first_line_says_so(home, tmp_path, monkeypatch, capsys):
    def never():
        raise AssertionError("the home folder must not be looked at when a root is named")
    monkeypatch.setattr(lml, "home_folder", never)
    out = tmp_path / "codex_only"
    assert lml.main(["--codex-root", str(home / ".codex"), "--out", str(out), "--progress", "0"]) == 0
    printed = capsys.readouterr().out
    assert printed.splitlines()[0] == ("Only --codex-root was given: no Claude Code logs are read. To read both, name "
                                       "--claude-root too (usually ~/.claude).")
    assert (out / "aborted_turns.jsonl").exists() and not (out / "tool_call_errors.jsonl").exists()
    both = tmp_path / "both"
    assert lml.main(["--claude-root", str(home / ".claude"), "--codex-root", str(home / ".codex"), "--out", str(both),
                     "--progress", "0"]) == 0
    assert "Only --codex-root" not in capsys.readouterr().out
    assert (both / "aborted_turns.jsonl").exists() and (both / "tool_call_errors.jsonl").exists()


def test_home_folder_is_path_home():
    assert lml.home_folder() == lml.Path.home()


class _FlushCheck:
    """A stdout that records every line written and not flushed before the next write."""

    def __init__(self):
        self.text, self.pending, self.unflushed = [], False, []

    def write(self, s):
        if self.pending:
            self.unflushed.append("".join(self.text).splitlines()[-1])
        self.text.append(s)
        self.pending = self.pending or "\n" in s
        return len(s)

    def flush(self):
        self.pending = False


def test_every_line_is_flushed_as_it_is_printed(home, tmp_path, monkeypatch):
    stream = _FlushCheck()
    monkeypatch.setattr("sys.stdout", stream)
    assert lml.main(["--claude-root", "~/.claude", "--out", str(tmp_path / "f"), "--progress", "1"]) == 0
    printed = "".join(stream.text)
    assert "failed tool calls: 1 of 6 sessions, 4 rows" in printed and "Took " in printed
    assert stream.unflushed == [] and not stream.pending


def test_faulthandler_is_enabled_first_and_a_failure_to_enable_is_not_fatal(home, tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(lml.faulthandler, "enable", lambda *a, **k: calls.append("enable"))
    with pytest.raises(SystemExit):                       # enabled before the flags are even read
        lml.main(["--no-such-flag"])
    assert calls == ["enable"]

    def broken(*a, **k):
        raise RuntimeError("sys.stderr is None")
    monkeypatch.setattr(lml.faulthandler, "enable", broken)
    assert lml.main(["--claude-root", "~/.claude", "--out", str(tmp_path / "t"), "--progress", "0"]) == 0
    capsys.readouterr()


def test_the_function_returns_the_cards(home, tmp_path):
    cards = lml.label_my_logs(tmp_path / "f", claude_root="~/.claude", progress=0, tail_bytes=0, log=lambda *_: None)
    assert set(cards) == {"errors"} and cards["errors"]["rows_written"] == 24
    written = (tmp_path / "f" / "tool_call_errors.jsonl").read_text(encoding="utf-8")
    assert "prefix_tail" not in written and "call_text" not in written        # no session text without a tail


def test_the_two_functions_give_the_commands_rows_when_no_cut_is_named(home, tmp_path):
    """With no cut named, label_my_logs() and read_my_logs() gave rows without `prefix_tail` and `call_text`, where
    the command's rows carry both, and the floor then refused them. They now take the command's two cuts. A cut
    that is named still rules: `tail_bytes=0` alone writes no session text (the test above), and `call_bytes=0`
    leaves `call_text` out."""
    def quiet(*_):
        pass
    cards = lml.label_my_logs(tmp_path / "py", claude_root="~/.claude", progress=0, log=quiet)
    assert cards["errors"]["prefix_tail_bytes"] == lml.TAIL_DEFAULT == 1024
    assert cards["errors"]["call_text_bytes"] == lml.CALL_DEFAULT == 4096
    assert lml.main(["--claude-root", "~/.claude", "--out", str(tmp_path / "cmd"), "--progress", "0"]) == 0
    py = (tmp_path / "py" / "tool_call_errors.jsonl").read_bytes()
    assert py == (tmp_path / "cmd" / "tool_call_errors.jsonl").read_bytes()
    assert py.count(b'"call_text"') == py.count(b'"prefix_tail"') == 24
    got = lml.read_my_logs(claude_root="~/.claude", keep_rows=True, progress=0, log=quiet)
    assert len(got["rows"]) == 24 and all(r["call_text"] for r in got["rows"])
    bare = lml.read_my_logs(claude_root="~/.claude", keep_rows=True, progress=0, call_bytes=0, log=quiet)
    assert len(bare["rows"]) == 24 and all(r["call_text"] is None for r in bare["rows"])


def test_the_default_cuts_and_the_card(home, tmp_path):
    out = tmp_path / "cuts"
    assert lml.main(["--claude-root", "~/.claude", "--out", str(out), "--progress", "0"]) == 0
    card = json.loads((out / "tool_call_errors.card.json").read_text(encoding="utf-8"))
    assert card["prefix_tail_bytes"] == 1024 and card["call_text_bytes"] == 4096
    assert lml.main(["--claude-root", "~/.claude", "--out", str(out), "--progress", "0", "--call-text-bytes", "0"]) == 0
    rows = [json.loads(x) for x in (out / "tool_call_errors.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all("call_text" not in r and "prefix_tail" in r for r in rows)
    assert lml.main(["--claude-root", "~/.claude", "--out", str(out), "--call-text-bytes", "-1"]) == 2


def test_help_is_short_and_names_the_command(capsys):
    with pytest.raises(SystemExit):
        lml.main(["--help"])
    text = capsys.readouterr().out
    head = text.split("options:")[0]
    description = head.split("\n\n", 1)[1]                                 # after the usage lines
    assert text.startswith("usage: agent-logs ") and len(description.strip().splitlines()) <= 12
    assert "agent-logs --out my_labels" in head and "write nothing" in head and "[--out OUT]" in head
    flat = " ".join(text.split())
    assert "earlier versions used 4096" in flat and "--floor-rows" in flat and "--summary-only" in flat
    assert "--details" in flat and "not for sharing" in flat
    assert "label_my_logs.py" not in text and "archive_snapshot.py" not in text
    main_block, advanced = text.split("\noptions:\n")[1].split("\nexit status:")[0].split("\nchecks (advanced):\n")
    knobs = ("--marker-check", "--control-rule", "--ceiling-fraction", "--se-allowance", "--control-bar")
    assert all(k in advanced and k not in main_block for k in knobs)
    assert all(k in main_block and k not in advanced for k in ("--out", "--floor", "--check", "--progress", "--limit"))


def test_the_advanced_group_changes_no_flag():
    p = lml.argparse.ArgumentParser()
    lml.derive_labels.add_label_options(p)
    args = p.parse_args([])
    assert (args.marker_check, args.control_rule, args.ceiling_fraction, args.se_allowance, args.control_bar) == \
        ("lenient", "ceiling", 0.98, 2.0, 0.95)
    args = p.parse_args(["--marker-check", "strict", "--control-rule", "fixed", "--control-bar", "0.9"])
    assert lml.derive_labels.options_from_args(args)["control_rule"] == "fixed" and args.control_bar == 0.9


@pytest.mark.parametrize("flag, value", [("--ceiling-fraction", "-1"), ("--ceiling-fraction", "0"),
                                         ("--ceiling-fraction", "1.5"), ("--ceiling-fraction", "nan"),
                                         ("--se-allowance", "-1"), ("--se-allowance", "1000"),
                                         ("--se-allowance", "nan"), ("--control-bar", "5"),
                                         ("--control-bar", "0.5"), ("--progress", "-1")])
def test_a_setting_of_the_checks_out_of_its_range_is_refused(flag, value, tmp_path, capsys):
    """Found by an outside tester, 2026-11-30: --ceiling-fraction -1 ran and printed "needed -24.494"."""
    p = lml.argparse.ArgumentParser()
    lml.derive_labels.add_label_options(p)
    with pytest.raises(ValueError, match=flag):
        lml.derive_labels.options_from_args(p.parse_args([flag, value]))
    (tmp_path / "projects").mkdir()                                  # and the command says so in one line
    assert lml.main(["--claude-root", str(tmp_path), flag, value]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and flag in err and "Traceback" not in err


def test_the_checks_settings_at_their_edges_are_taken():
    p = lml.argparse.ArgumentParser()
    lml.derive_labels.add_label_options(p)
    for argv in (["--ceiling-fraction", "1"], ["--se-allowance", "0"], ["--se-allowance", "10"],
                 ["--control-bar", "1"], ["--control-bar", "0.51"], ["--progress", "0"]):
        lml.derive_labels.options_from_args(p.parse_args(argv))


@pytest.mark.parametrize("module, prog", [("archive_snapshot", "python -m agent_logs.archive_snapshot"),
                                          ("derive_labels", "python -m agent_logs.derive_labels"),
                                          ("cc_events", "python -m agent_logs.cc_events"),
                                          ("codex_events", "python -m agent_logs.codex_events"),
                                          ("convert_real_traces", "python -m agent_logs.convert_real_traces")])
def test_every_command_names_itself_as_it_is_run(module, prog, capsys):
    import importlib
    mod = importlib.import_module(f"agent_logs.{module}")
    with pytest.raises(SystemExit):
        mod.main(["--help"])
    text = capsys.readouterr().out
    assert text.startswith(f"usage: {prog} ") and "label_my_logs.py" not in text


def test_codex_turns_are_in_the_summary(home, tmp_path, capsys):
    out = tmp_path / "both"
    assert lml.main(["--claude-root", "~/.claude", "--codex-root", "~/.codex", "--out", str(out), "--progress", "0"]) == 0
    printed = capsys.readouterr().out
    n_rollouts = 2 if snap.zstd_available() else 1
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["aborted_turns"] == {"turns": 2 * n_rollouts, "aborted": n_rollouts, "rate": 0.5,
                                  "rollouts": n_rollouts, "root_threads": n_rollouts}
    assert f"Codex turns that ended: {2 * n_rollouts}, aborted {n_rollouts} (50.00 %)" in printed
    codex_only = tmp_path / "codex_only"
    assert lml.main(["--codex-root", "~/.codex", "--out", str(codex_only), "--progress", "0"]) == 0
    capsys.readouterr()
    assert lml.main(["--out", str(codex_only), "--summary-only"]) == 0
    assert "Codex turns that ended" in capsys.readouterr().out and not (codex_only / "tool_call_errors.jsonl").exists()
