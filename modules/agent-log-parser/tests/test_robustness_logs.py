"""Regression tests for odd and malformed log inputs (an adversarial test round, 2026-11-24). Synthetic records and
tmp_path folders only; no real log is read. Each test names the item it pins."""

import gzip
import json
import sys

import pytest

from agent_logs import archive_snapshot as snap
from agent_logs import cc_events as ce
from agent_logs import codex_events as cx
from agent_logs import derive_labels as dl
from agent_logs import label as lml

RID = "eeeeeeee-eeee-eeee-eeee-00000000100b"
PARENT = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"


def sid(k):
    return f"aaaaaaaa-aaaa-aaaa-aaaa-{k:012d}"


def _rec(typ, content, n, **extra):
    r = {"type": typ, "uuid": f"u{n}", "timestamp": f"2026-01-01T00:00:{n % 60:02d}Z",
         "message": {"role": typ, "content": content}}
    if typ == "assistant":
        r["message"]["id"] = extra.pop("msg_id", f"m{n}")
    r.update(extra)
    return r


def _use(tid, cmd, n, name="Bash", **extra):
    return _rec("assistant", [{"type": "tool_use", "id": tid, "name": name, "input": {"command": cmd}}], n, **extra)


def _res(tid, text, err, n, **extra):
    b = {"type": "tool_result", "tool_use_id": tid, "content": text}
    if err is not None:
        b["is_error"] = err
    return _rec("user", [b], n, **extra)


def _session(k, n_calls=4, marker=True):
    recs = [_rec("user", "tidy up", 0)]
    for j in range(1, n_calls + 1):
        err = (j + k) % 3 == 0
        txt = ("Exit code 1\nno such file" if marker else "Permission denied by rule") if err else "ok"
        recs.append(_use(f"t{k}_{j}", f"cat f{j}", 2 * j))
        recs.append(_res(f"t{k}_{j}", txt, err, 2 * j + 1))
    return recs


def _lines(records):
    return "".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in records)


def _write(claude, rel, records=None, gz=False, raw=None):
    p = claude / "projects" / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    data = raw if raw is not None else _lines(records).encode("utf-8")
    p.write_bytes(gzip.compress(data) if gz else data)
    return p


def _home(tmp_path, n=6, **kw):
    claude = tmp_path / "home" / ".claude"
    for k in range(n):
        _write(claude, f"C--proj/{sid(k)}.jsonl", _session(k, **kw))
    return claude


def _main(capsys, *args):
    rc = lml.main([*map(str, args), "--progress", "0"])
    return rc, capsys.readouterr().out


def _rows(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _card(out, name="tool_call_errors.card.json"):
    return json.loads((out / name).read_text(encoding="utf-8"))


def _cr(typ, payload):
    return {"type": typ, "timestamp": "2026-01-01T00:00:00Z", "payload": payload}


def _msg(role, text, turn=None):
    p = {"type": "message", "role": role, "content": [{"type": "input_text", "text": text}]}
    if turn:
        p["internal_chat_message_metadata_passthrough"] = {"turn_id": turn}
    return _cr("response_item", p)


# ---------------------------------------------------------------- 1. the Codex turn request


def test_turn_request_stops_at_a_message_of_another_turn():
    recs = [_cr("session_meta", {"id": "th-1", "source": "cli"}),
            _cr("event_msg", {"type": "task_started", "turn_id": "A"}),
            _msg("user", "do X", "A"),
            _msg("user", "no wait, do Y instead", "B"),         # the NEXT turn's request, logged before A's abort
            _cr("event_msg", {"type": "turn_aborted", "turn_id": "A", "reason": "interrupted"}),
            _cr("event_msg", {"type": "task_started", "turn_id": "B"}),
            _msg("assistant", "ok", "B"),
            _cr("event_msg", {"type": "task_complete", "turn_id": "B"})]
    se = cx.parse_records(recs, session_id="th-1")
    rows, cnt = dl.turn_rows(se, tail_bytes=4096)
    a, b = rows
    assert a["turn_id"] == "A" and a["label"] is True and a["prefix_tail"] == "[user] do X"
    assert a["prefix_len_events"] == 2 and cnt["request_stopped_at_another_turn"] == 1
    assert b["turn_id"] == "B" and "do Y instead" in b["prefix_tail"]       # B's history: it was logged before B began


def test_turn_request_never_includes_an_interrupt_notice():
    recs = [_cr("session_meta", {"id": "th-1", "source": "cli"}),
            _cr("event_msg", {"type": "task_started", "turn_id": "A"}),
            _msg("user", "do X", "A"),
            _cr("response_item", {"type": "reasoning", "summary": []}),          # dropped: never an event
            _msg("user", "<turn_aborted>The user interrupted the previous turn.</turn_aborted>", "A"),
            _cr("event_msg", {"type": "turn_aborted", "turn_id": "A", "reason": "interrupted"}),
            _cr("event_msg", {"type": "task_started", "turn_id": "B"}),
            _msg("user", "do Y", "B"),
            _msg("assistant", "done", "B"),
            _cr("event_msg", {"type": "task_complete", "turn_id": "B"})]
    se = cx.parse_records(recs, session_id="th-1")
    assert se.stats["interrupt_notices"] == 1 and cx.is_interrupt_notice("  <turn_aborted>x")
    rows, cnt = dl.turn_rows(se, tail_bytes=4096)
    a, b = rows
    assert a["prefix_tail"] == "[user] do X" and "turn_aborted" not in a["prefix_tail"]
    assert cnt["request_stopped_at_interrupt_notice"] == 1 and cnt["request_stopped_at_another_turn"] == 0
    assert b["prefix_tail"].endswith("[user] do Y")             # the notice is B's history, which is fine


def test_turn_request_keeps_every_message_of_its_own_turn_tagged_or_not():
    recs = [_cr("session_meta", {"id": "th-1", "source": "cli"}),
            _cr("event_msg", {"type": "task_started", "turn_id": "A"}),
            _msg("developer", "rules", "A"), _msg("user", "do X"), _msg("user", "and Z", "A"),
            _cr("response_item", {"type": "custom_tool_call", "name": "shell", "call_id": "c1", "input": "ls"}),
            _cr("event_msg", {"type": "task_complete", "turn_id": "A"})]
    se = cx.parse_records(recs, session_id="th-1")
    rows, cnt = dl.turn_rows(se, tail_bytes=4096)
    assert rows[0]["prefix_tail"] == "[user] rules\n[user] do X\n[user] and Z" and rows[0]["prefix_len_events"] == 4
    assert cnt["request_stopped_at_another_turn"] == 0 and cnt["request_stopped_at_interrupt_notice"] == 0


def test_turn_rows_end_to_end_count_the_stopped_requests(tmp_path, capsys):
    claude = _home(tmp_path)
    cxd = tmp_path / "home" / ".codex" / "sessions" / "2026" / "01" / "01"
    cxd.mkdir(parents=True)
    recs = [_cr("session_meta", {"id": "th-1", "source": "cli"}), _cr("event_msg", {"type": "task_started", "turn_id": "A"}),
            _msg("user", "do X", "A"), _msg("user", "<turn_aborted>interrupted</turn_aborted>", "A"),
            _cr("event_msg", {"type": "turn_aborted", "turn_id": "A", "reason": "interrupted"})]
    (cxd / f"rollout-2026-01-01T00-00-00-{RID}.jsonl").write_text(_lines(recs), encoding="utf-8")
    out = tmp_path / "out"
    rc, printed = _main(capsys, "--claude-root", claude, "--codex-root", tmp_path / "home" / ".codex", "--out", out)
    assert rc == 0
    (turn,) = _rows(out / "aborted_turns.jsonl")
    assert turn["prefix_tail"] == "[user] do X"
    c = _card(out, "aborted_turns.card.json")["counts"]
    assert c["request_stopped_at_interrupt_notice"] == 1 and c["interrupt_notices"] == 1
    assert "1 at an interrupt notice" in printed


# ---------------------------------------------------------------- 2. the planted control's informativeness rule


def test_planted_control_without_markers_is_uninformative_never_passed():
    no_marker = {"auroc": 0.5, "binary_marker_auroc_ceiling": 0.5, "marker_rate_negatives": 0.0,
                 "marker_recall_positives": 0.0, "n": 72, "n_pos": 24}
    verdict, desc = dl.planted_control_verdict(no_marker)
    assert verdict == "uninformative" and "coin flip" in desc
    assert dl.judge_planted_control(no_marker)[0] is False
    low = dict(no_marker, binary_marker_auroc_ceiling=0.542, marker_recall_positives=0.083)
    assert dl.planted_control_verdict(low)[0] == "uninformative"
    # two failed calls against six: a coin flip orders both on top 1 time in 28, so even 1.000 tests nothing
    tiny = {"auroc": 1.0, "binary_marker_auroc_ceiling": 1.0, "marker_rate_negatives": 0.0,
            "marker_recall_positives": 1.0, "n": 8, "n_pos": 2}
    assert dl.planted_control_verdict(tiny)[0] == "uninformative"
    # on a handful of calls two standard errors above one half pass 1 (1.040, 1.245, 1.316 here): the line said so,
    # and an AUROC cannot be above 1. It is cut there
    assert dl.planted_control_verdict(tiny)[1].endswith("a coin flip reaches 1.000 by chance here")
    for n, n_pos in ((6, 2), (4, 1), (3, 1)):
        verdict, desc = dl.planted_control_verdict(dict(tiny, n=n, n_pos=n_pos))
        assert verdict == "uninformative" and desc.endswith("a coin flip reaches 1.000 by chance here")
    assert dl.planted_control_verdict(dict(tiny, n_pos=3))[0] == "passed"
    assert dl.planted_control_verdict(dict(tiny, n_pos=3, auroc=0.6))[0] == "did not pass"
    assert dl.planted_control_verdict(None) == ("not run", "not run: no rows")


def test_planted_control_at_the_real_logs_scale_still_passes():
    # the reading on the record's logs: AUROC 0.878 against a bar of 0.861 (counts as in test_judge_planted_control_rules)
    real = {"auroc": 0.878, "binary_marker_auroc_ceiling": 0.8786, "marker_rate_negatives": 1.6e-5,
            "marker_recall_positives": 0.757, "n_pos": 4415, "n": 193481}
    verdict, desc = dl.planted_control_verdict(real)
    assert verdict == "passed" and "needed 0.861" in desc and "coin flip" not in desc


def test_check_exits_3_and_says_why_when_the_control_is_uninformative(tmp_path, capsys):
    claude = tmp_path / "home" / ".claude"
    for k in range(12):
        _write(claude, f"C--proj/{sid(k)}.jsonl", _session(k, n_calls=6, marker=False))
    out = tmp_path / "out"
    rc, printed = _main(capsys, "--claude-root", claude, "--out", out, "--check")
    assert rc == 3
    assert "planted control: uninformative" in printed and "planted control: passed" not in printed
    assert "not a pass" in printed and "A control far below its ceiling" not in printed
    assert "--check failed: the planted control was uninformative" in printed
    ck = _card(out)["checks"]
    assert ck["planted_control_verdict"] == "uninformative" and ck["planted_control_pass"] is False


# ---------------------------------------------------------------- 3. compression twins


def test_a_log_kept_as_jsonl_and_jsonl_gz_is_pinned_and_labelled_once(tmp_path, capsys):
    claude = _home(tmp_path)
    _write(claude, f"C--proj/{sid(0)}.jsonl.gz", _session(0), gz=True)
    _write(claude, f"C--proj/{sid(0)}/subagents/agent-a1.jsonl", _session(5))
    _write(claude, f"C--proj/{sid(0)}/subagents/agent-a1.jsonl.gz", _session(5), gz=True)
    rows, stats, _cat, _src = snap.scan_claude(claude)
    paths = [r["rel_path"] for r in rows]
    assert f"projects/C--proj/{sid(0)}.jsonl" in paths and not any(p.endswith(".gz") for p in paths)
    assert stats["compression_twins_skipped"] == 2 and stats["kinds"] == {"main": 6, "subagent": 1}
    out = tmp_path / "out"
    rc, printed = _main(capsys, "--claude-root", claude, "--out", out)
    rows = _rows(out / "tool_call_errors.jsonl")
    assert rc == 0 and len(rows) == 24 + 4 and len({r["transcript"] for r in rows}) == 7
    c = _card(out)["counts"]
    assert c["main_files_parsed"] == 6 and c["subagent_files_parsed"] == 1 and c["compression_twins_skipped"] == 2
    assert "also kept as .jsonl, skipped" in printed
    assert "skipped because the plain .jsonl" in snap.summarize(snap.load_snapshot(out / "snapshot.json"))


# ---------------------------------------------------------------- 4. sub-agent logs whose main log is missing


def test_orphan_subagent_logs_are_counted_and_reported_not_labelled(tmp_path, capsys):
    claude = _home(tmp_path)
    sub = _session(9)
    for x in sub:
        x["isSidechain"] = True
    _write(claude, f"C--proj/{PARENT}/subagents/agent-a1.jsonl", sub)
    out = tmp_path / "out"
    rc, printed = _main(capsys, "--claude-root", claude, "--out", out)
    assert rc == 0 and not any(r["source"] == "subagent" for r in _rows(out / "tool_call_errors.jsonl"))
    assert _card(out)["counts"]["subagent_logs_without_main_session"] == 1
    assert "sub-agent logs whose main session is missing: 1, not labelled" in printed


# ---------------------------------------------------------------- 5. one odd record must not lose a session


ODD_RECORDS = {
    "null_text_in_result": {"type": "user", "uuid": "x", "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "tX", "content": [{"type": "text", "text": None}], "is_error": False}]}},
    "number_as_text": {"type": "assistant", "uuid": "x", "message": {"id": "mx", "role": "assistant",
                                                                     "content": [{"type": "text", "text": 7}]}},
    "list_tool_use_id": {"type": "user", "uuid": "x", "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": ["a"], "content": "x"}]}},
    "list_call_id": {"type": "assistant", "uuid": "x", "message": {"id": "mx", "role": "assistant", "content": [
        {"type": "tool_use", "id": ["a"], "name": "Bash", "input": {}}]}},
    "list_message_id": {"type": "assistant", "uuid": "x", "message": {"id": ["m"], "role": "assistant",
                                                                      "content": [{"type": "text", "text": "hi"}]}},
    "dict_origin_kind": {"type": "user", "uuid": "x", "origin": {"kind": {"a": 1}}, "message": {"role": "user",
                                                                                              "content": "hi"}},
    "deep_nesting": "[" * 100000 + "]" * 100000,
    "huge_int": '{"type": "user", "message": {"content": "hi"}, "n": ' + "9" * 5000 + "}",
}


@pytest.mark.parametrize("name", sorted(ODD_RECORDS))
def test_one_odd_record_is_skipped_and_counted_not_the_whole_session(tmp_path, capsys, name):
    claude = _home(tmp_path)
    recs = _session(0)
    _write(claude, f"C--proj/{sid(0)}.jsonl", recs[:3] + [ODD_RECORDS[name]] + recs[3:])
    out = tmp_path / "out"
    rc, _printed = _main(capsys, "--claude-root", claude, "--out", out, "--check")
    card = _card(out)
    assert rc == 0 and len(_rows(out / "tool_call_errors.jsonl")) == 24
    assert card["files_failed"] == [] and card["files_failed_to_parse"] == [] and card["counts"]["bad_lines"] == 1
    se = ce.parse_file(claude / "projects" / "C--proj" / f"{sid(0)}.jsonl")      # the single-file path too
    assert se.stats["bad_lines"] == 1 and se.stats["tool_uses"] == 4 and se.stats["tool_results"] == 4


def _listing(folder):
    return {q.name: q.read_bytes() for q in sorted(folder.iterdir())}


def _run_err(capsys, *args):
    rc = lml.main([*map(str, args), "--progress", "0"])
    return rc, capsys.readouterr().err


def test_out_refuses_a_folder_that_holds_files_under_its_names_that_it_did_not_write(tmp_path, capsys):
    """Found by an outside tester, 2026-11-30: --out replaced or removed a user's own files, known by name alone
    (texts.jsonl, details.txt and aborted_turns.* were removed, summary.txt was replaced)."""
    claude = _home(tmp_path)
    busy = tmp_path / "busy"
    busy.mkdir()
    for name in ("texts.jsonl", "details.txt", "summary.txt", "aborted_turns.card.json", "notes.txt",
                 "snapshot.json.sha256", "tool_call_errors.jsonl.partial"):
        (busy / name).write_text("my own file\n", encoding="utf-8")
    (busy / "snapshot.json").write_text('{"schema": "somebody-else", "rows": []}', encoding="utf-8")
    before = _listing(busy)
    rc, err = _run_err(capsys, "--claude-root", claude, "--out", busy)
    assert rc == 2 and _listing(busy) == before                      # nothing replaced, removed or added
    assert "Nothing was written" in err and "notes.txt" not in err
    for name in before:
        assert (name in err) == (name != "notes.txt"), name          # every file it could have touched is named
    with pytest.raises(ValueError, match="do not read as files this tool wrote"):
        lml.label_my_logs(busy, claude_root=claude, log=lambda *a, **k: None)
    assert _listing(busy) == before


def test_one_file_of_the_tool_s_does_not_speak_for_another_beside_it(tmp_path, capsys):
    """Found by an outside reviewer the same day: the first guard took a folder as its own when one file in it was,
    so a copied summary.json let a user's texts.jsonl and details.txt be removed."""
    claude = _home(tmp_path)
    out = tmp_path / "out"
    assert _main(capsys, "--claude-root", claude, "--out", out, "--details", "--write-texts")[0] == 0
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    (mixed / "summary.json").write_bytes((out / "summary.json").read_bytes())
    (mixed / "texts.jsonl").write_text("my own notes, one per line\n", encoding="utf-8")
    (mixed / "details.txt").write_text("my own details\n", encoding="utf-8")
    before = _listing(mixed)
    rc, err = _run_err(capsys, "--claude-root", claude, "--out", mixed)
    assert rc == 2 and _listing(mixed) == before
    assert "texts.jsonl, details.txt, which do not read" in err and "summary.json" not in err
    # what an earlier run left is known file by file, so a folder that kept only some of it is written into again
    for keep in sorted(p.name for p in out.iterdir()):
        alone = tmp_path / ("alone_" + keep)
        alone.mkdir()
        (alone / keep).write_bytes((out / keep).read_bytes())
        assert dl.reads_as_own(alone, keep), keep
        dl.check_out_folder(alone, dl.OWN_NAMES)
    part = tmp_path / "killed"                                       # a run that was killed while it wrote its rows
    part.mkdir()
    (part / "tool_call_errors.jsonl.partial").write_bytes((out / "tool_call_errors.jsonl").read_bytes()[:3000])
    dl.check_out_folder(part, dl.OWN_NAMES)
    (part / "tool_call_errors.card.json.partial").write_bytes((out / "tool_call_errors.card.json").read_bytes()[:40])
    with pytest.raises(ValueError, match="tool_call_errors.card.json.partial, which does not read as a file"):
        dl.check_out_folder(part, dl.OWN_NAMES)                      # cut off inside its JSON: not known as its own


def test_out_writes_into_a_folder_of_other_names_and_into_its_own_again(tmp_path, capsys):
    claude = _home(tmp_path)
    out = tmp_path / "shared"
    out.mkdir()
    (out / "notes.txt").write_text("mine", encoding="utf-8")
    (out / "summary.txt").write_bytes(b"")                           # an empty file under its name: nothing to lose
    assert _main(capsys, "--claude-root", claude, "--out", out, "--details")[0] == 0     # only other names: fine
    assert (out / "notes.txt").read_text(encoding="utf-8") == "mine" and (out / "details.txt").is_file()
    assert all(dl.reads_as_own(out, p.name) for p in out.iterdir() if p.name != "notes.txt")
    rc, _printed = _main(capsys, "--claude-root", claude, "--out", out)       # its own folder: replaced as before
    assert rc == 0 and not (out / "details.txt").exists() and (out / "notes.txt").is_file()


def test_the_guard_looks_only_at_the_files_a_run_can_touch(tmp_path, capsys):
    """Found by the same reviewer: with --snapshot the pin is not written, yet a user's snapshot.json in the folder
    refused the run; and a second check inside the run could refuse after the summary files had been removed."""
    claude = _home(tmp_path)
    first = tmp_path / "first"
    assert _main(capsys, "--claude-root", claude, "--out", first)[0] == 0
    theirs = tmp_path / "theirs"
    theirs.mkdir()
    (theirs / "snapshot.json").write_text('{"my": "own pin of something else"}', encoding="utf-8")
    rc, err = _run_err(capsys, "--claude-root", claude, "--snapshot", first / "snapshot.json", "--out", theirs)
    assert rc == 0, err                                              # a given pin is not rewritten: not its business
    assert (theirs / "snapshot.json").read_text(encoding="utf-8") == '{"my": "own pin of something else"}'
    rc, err = _run_err(capsys, "--claude-root", claude, "--out", theirs)       # without --snapshot it would be
    assert rc == 2 and "snapshot.json, which does not read as a file this tool wrote" in err
    hand = tmp_path / "hand"                                         # rows somebody made, then --summary-only on them
    hand.mkdir()
    (hand / "tool_call_errors.jsonl").write_text('{"label": true, "tool_name": "Bash"}\n', encoding="utf-8")
    (hand / "snapshot.json").write_text("not this tool's", encoding="utf-8")
    assert lml.main(["--out", str(hand), "--summary-only"]) == 0     # it reads the rows; the pin is not its business
    capsys.readouterr()
    assert dl.reads_as_own(hand, "summary.json") and dl.reads_as_own(hand, "summary.txt")
    before = _listing(hand)
    rc, err = _run_err(capsys, "--claude-root", claude, "--snapshot", first / "snapshot.json", "--out", hand)
    assert rc == 2 and "tool_call_errors.jsonl, which does not read" in err
    assert _listing(hand) == before                                  # refused before the summary files were removed
    (hand / "summary.txt").write_text("my own summary\n", encoding="utf-8")
    assert lml.main(["--out", str(hand), "--summary-only"]) == 2     # a file of its own that mode rewrites
    assert "summary.txt, which does not read" in capsys.readouterr().err
    assert (hand / "summary.txt").read_text(encoding="utf-8") == "my own summary\n"
    (hand / "summary.txt").unlink()
    (hand / "details.txt").write_text("my own details\n", encoding="utf-8")   # and one it removes without --details
    assert lml.main(["--out", str(hand), "--summary-only"]) == 2
    assert "details.txt, which does not read" in capsys.readouterr().err
    assert (hand / "details.txt").read_text(encoding="utf-8") == "my own details\n"
    (hand / "details.txt").unlink()
    # derive alone writes the rows, the cards and the texts: a summary.txt of somebody's is not its business
    dl.check_out_folder(hand, ("texts.jsonl",))
    with pytest.raises(ValueError, match="tool_call_errors.jsonl"):
        dl.check_out_folder(hand)


def test_a_run_checks_its_folder_once_and_before_it_writes(tmp_path, capsys, monkeypatch):
    claude = _home(tmp_path)
    out = tmp_path / "out"
    calls = []
    real = dl.check_out_folder

    def counted(folder, names=dl.OUTPUT_FILES):
        calls.append((sorted(p.name for p in folder.iterdir()) if folder.exists() else None, tuple(names)))
        return real(folder, names)
    monkeypatch.setattr(dl, "check_out_folder", counted)
    assert _main(capsys, "--claude-root", claude, "--out", out)[0] == 0
    assert calls == [(None, dl.OWN_NAMES)]                           # once, on every name, before the folder exists
    del calls[:]
    assert _main(capsys, "--claude-root", claude, "--snapshot", out / "snapshot.json", "--out", out)[0] == 0
    assert len(calls) == 1 and not set(dl.PIN_NAMES) & set(calls[0][1])       # a given pin is not its business
    del calls[:]
    assert lml.main(["--out", str(out), "--summary-only"]) == 0
    assert [c[1] for c in calls] == [("summary.txt", "summary.json", "details.txt")]
    del calls[:]
    cfg = snap.roots_config(claude, None)
    dl.derive(snap.load_snapshot(out / "snapshot.json"), cfg, out, log=lambda *a, **k: None)
    assert [c[1] for c in calls] == [dl.OUTPUT_FILES]                # called alone, derive checks what it writes


def test_the_out_guard_s_edges(tmp_path, capsys):
    claude = _home(tmp_path)
    dl.check_out_folder(tmp_path / "not_there_yet", dl.OWN_NAMES)     # a folder that does not exist, or is empty
    (tmp_path / "empty").mkdir()
    dl.check_out_folder(tmp_path / "empty", dl.OWN_NAMES)
    a_file = tmp_path / "a_file"
    a_file.write_text("x", encoding="utf-8")
    rc, err = _run_err(capsys, "--claude-root", claude, "--out", a_file)
    assert rc == 2 and "is a file: name a folder" in err and a_file.read_text() == "x"
    folder = tmp_path / "junk"
    folder.mkdir()
    for name in dl.OWN_NAMES:
        for junk in ("not json", "[1, 2]", '{"schema": 7}', "{}", "What did not fail\n", '{"label": 1}\n',
                     '{"text": "mine"}\n', '{"transcript": "mine"}\n', '{"counts": {}}', '{"created_utc": "x"}',
                     '{"label_side": {}}\n', "a" * 64 + "  snapshot.json and then some words of mine\n"):
            (folder / name).write_text(junk, encoding="utf-8")       # a file under its name that is not its own
            assert not dl.reads_as_own(folder, name), (name, junk)
        (folder / name).write_bytes(b"")
        assert dl.reads_as_own(folder, name)                         # empty: nothing in it to lose
        (folder / name).unlink()
        (folder / name).mkdir()
        assert not dl.reads_as_own(folder, name)                     # a folder under a file's name
        (folder / name).rmdir()
    assert not dl.reads_as_own(folder, "notes.txt") and not dl.reads_as_own(folder, "snapshot.json")   # not there


def test_log_lines_that_cannot_be_read_as_json_are_counted_in_what_is_printed(tmp_path, capsys):
    """Found by an outside tester, 2026-11-30: such lines were counted in the card only, so a run without --out
    skipped them without a word."""
    claude = _home(tmp_path)
    recs = _session(0)
    _write(claude, f"C--proj/{sid(0)}.jsonl", recs[:3] + ['{"type": "user", "mess', "not json at all"] + recs[3:])
    rc, printed = _main(capsys, "--claude-root", claude)
    assert rc == 0 and "log lines that could not be read as JSON (cut off or damaged), skipped: 2" in printed
    assert "could not be turned into events" not in printed          # those are counted apart, and there are none
    _write(claude, f"C--proj/{sid(0)}.jsonl", recs)
    rc, printed = _main(capsys, "--claude-root", claude)
    assert rc == 0 and "read as JSON" not in printed                 # clean logs print no such line


def test_log_lines_that_hold_json_other_than_an_object_are_counted_in_what_is_printed(tmp_path, capsys):
    """Found by the check of 2026-11-30: a list, a number or a string on a line was counted in the card only, and a
    line that held null was passed over like a blank one."""
    claude = _home(tmp_path)
    recs = _session(0)
    _write(claude, f"C--proj/{sid(0)}.jsonl", recs[:3] + ["null", "[1, 2]", "123", '"a string"', ""] + recs[3:])
    out = tmp_path / "out"
    rc, printed = _main(capsys, "--claude-root", claude, "--out", out)
    assert rc == 0 and "JSON other than an object (a list, a number, null), skipped: 4" in printed
    assert "could not be read as JSON" not in printed                # they are JSON; the blank line is no record
    assert _card(out)["dropped_by_type"]["(not an object)"] == 4 and len(_rows(out / "tool_call_errors.jsonl")) == 24


def test_a_malformed_record_is_dropped_whole_before_anything_is_counted():
    rec = _rec("assistant", [{"type": "tool_use", "id": "ok1", "name": "Bash", "input": {"command": "ls"}},
                             {"type": "text", "text": ["not", "a", "string"]}], 1)
    se = ce.parse_records([_rec("user", "go", 0), rec, _use("t2", "pwd", 2), _res("t2", "ok", False, 3)])
    assert se.stats["malformed_records"] == 1 and se.stats["bad_lines"] == 1
    assert se.stats["tool_uses"] == 1 and se.stats["kept_records"] == {"user": 2, "assistant": 1}   # not 'ok1'
    assert [e.tool_use_id for e in se.events if e.kind == "tool_use"] == ["t2"] and se.spans_round_trip()


def test_odd_codex_records_are_skipped_and_counted():
    recs = [_cr("session_meta", {"id": "th-1", "source": "cli"}), _cr("event_msg", {"type": "task_started", "turn_id": "A"}),
            _cr("response_item", {"type": "message", "role": "user", "content": [{"type": "input_text", "text": None}]}),
            _cr("response_item", {"type": "function_call", "name": "x", "call_id": ["c"], "arguments": "{}"}),
            _cr("response_item", {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}],
                                  "internal_chat_message_metadata_passthrough": "not a dict"}),
            _cr(["odd"], {"type": "x"}),
            _msg("user", "do X", "A"), _cr("event_msg", {"type": "task_complete", "turn_id": "A"})]
    se = cx.parse_records(recs, session_id="th-1")
    assert se.stats["malformed_records"] == 4 and se.stats["bad_lines"] == 4
    assert [e.kind for e in se.events] == ["turn_start", "text", "turn_end"] and se.spans_round_trip()


def test_open_jsonl_collects_a_too_deep_line_and_a_too_long_integer(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n' + "[" * 100000 + "]" * 100000 + "\n" + '{"n": ' + "9" * 5000 + "}\n" + '{"b": 2}\n',
                 encoding="utf-8")
    bad = []
    assert list(snap.open_jsonl(p, bad_lines=bad)) == [{"a": 1}, {"b": 2}] and [b[0] for b in bad] == [2, 3]
    with pytest.raises(ValueError, match="x.jsonl:2"):
        list(snap.open_jsonl(p))


def test_a_session_that_still_fails_is_reported_as_failed_to_parse(tmp_path, capsys, monkeypatch):
    claude = _home(tmp_path)
    real = dl.tool_call_rows

    def flaky(se, **kw):
        if kw.get("transcript", "").endswith(f"{sid(0)}.jsonl"):
            raise TypeError("an odd shape")
        return real(se, **kw)
    monkeypatch.setattr(dl, "tool_call_rows", flaky)
    out = tmp_path / "out"
    rc, printed = _main(capsys, "--claude-root", claude, "--out", out, "--check")
    card = _card(out)
    assert rc == 3 and card["files_failed"] == [] and len(_rows(out / "tool_call_errors.jsonl")) == 20
    assert card["files_failed_to_parse"] == [{"transcript": f"projects/C--proj/{sid(0)}.jsonl",
                                              "error": "TypeError: an odd shape"}]
    assert "failed to parse (TypeError), not labelled: 1" in printed and "could not be read as pinned" not in printed
    assert "1 Claude Code log file failed to parse" in printed


# ---------------------------------------------------------------- 6. --sources, and a control that did not run


@pytest.mark.parametrize("value", ["mian", "main,subagents", ",", "main;subagent"])
def test_sources_outside_main_and_subagent_is_an_argparse_error(tmp_path, capsys, value):
    claude = _home(tmp_path)
    with pytest.raises(SystemExit) as e:
        lml.main(["--claude-root", str(claude), "--out", str(tmp_path / "o"), "--sources", value])
    assert e.value.code == 2 and "--sources" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()
    cfg = snap.roots_config(claude)
    with pytest.raises(ValueError, match="unknown sources"):
        dl.derive(snap.build_snapshot(cfg), cfg, tmp_path / "o2", sources=("mian",), progress=0)


def test_a_control_that_did_not_run_fails_check_and_says_why(tmp_path, capsys):
    claude = _home(tmp_path)
    _write(claude, f"C--proj/{sid(0)}/subagents/agent-a1.jsonl", _session(9))
    out = tmp_path / "out"
    rc, printed = _main(capsys, "--claude-root", claude, "--out", out, "--sources", "subagent", "--check")
    assert rc == 3 and len(_rows(out / "tool_call_errors.jsonl")) == 4
    assert "planted control: not run: main sessions were not labelled" in printed
    assert "A control far below its ceiling" not in printed and "planted control: did not pass" not in printed
    assert "--check failed: the planted control did not run (main sessions were not labelled" in printed
    one = tmp_path / "one"
    _write(one, f"C--proj/{sid(0)}.jsonl", _session(0))
    rc, printed = _main(capsys, "--claude-root", one, "--out", tmp_path / "out1", "--check")
    assert rc == 3 and "--check failed: the planted control did not run (a training fold holds one class" in printed


def test_check_help_documents_the_control_that_did_not_run(capsys):
    with pytest.raises(SystemExit):
        lml.main(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "did not run" in text and "uninformative" in text and "0 = no limit" in text


# ---------------------------------------------------------------- 7. files that fit no known layout


def test_unrecognised_jsonl_files_are_reported_in_the_card_and_summary(tmp_path, capsys):
    claude = _home(tmp_path)
    _write(claude, "C--proj/agent-a1b2c3d4.jsonl", _session(7))
    _write(claude, f"C--proj/{sid(8).upper()}.jsonl", _session(8))
    out = tmp_path / "out"
    rc, printed = _main(capsys, "--claude-root", claude, "--out", out)
    assert rc == 0 and _card(out)["counts"]["unrecognised_jsonl_files"] == 2
    assert ".jsonl files under projects/ that fit no known log layout, not labelled: 2" in printed
    assert "found and not pinned" not in printed            # the pin's own line is for a run that pinned nothing


def test_unrecognised_jsonl_files_are_counted_when_nothing_was_pinned(tmp_path, capsys):
    """Until 2026-12-02 whole logs kept under other names gave "Pinned 0 ..." and "No logs found to label." alone."""
    hint = "no known log layout (a session's log is read at <project folder>/<session id>.jsonl or .jsonl.gz, " \
           "the id a lower-case UUID)."
    two = tmp_path / "two" / ".claude"
    _write(two, "C--proj/session1.jsonl", _session(7))
    _write(two, f"C--proj/{sid(8).upper()}.jsonl", _session(8))
    line = f"  2 .jsonl files were found and not pinned: they fit {hint}"
    for extra in ([], ["--out", tmp_path / "out"]):
        rc, printed = _main(capsys, "--claude-root", two, *extra)
        lines = printed.splitlines()
        assert rc == 0 and line in lines and "No logs found to label." in lines, printed
        assert lines.index(line) == lines.index("Pinned 0 Claude Code log files (0.00 GB) in 0 project folders.") + 1
    rc, printed = _main(capsys, "--claude-root", two, "--check")
    assert rc == 3 and line in printed.splitlines() and printed.rstrip().endswith("--check failed: nothing was labelled.")
    one = tmp_path / "one" / ".claude"
    _write(one, "session1.jsonl", _session(7))               # not inside a project folder
    rc, printed = _main(capsys, "--claude-root", one)
    assert rc == 0 and f"  1 .jsonl file was found and not pinned: it fits {hint}" in printed.splitlines(), printed
    none = tmp_path / "none" / ".claude"
    (none / "projects" / "C--proj").mkdir(parents=True)
    (none / "projects" / "C--proj" / "notes.txt").write_text("not a log\n", encoding="utf-8")
    rc, printed = _main(capsys, "--claude-root", none)
    assert rc == 0 and "found and not pinned" not in printed and "No logs found to label." in printed


# ---------------------------------------------------------------- 8. a reused --out folder


def test_a_reused_out_folder_loses_only_this_tools_stale_outputs(tmp_path, capsys):
    claude = _home(tmp_path)
    codex = tmp_path / "home" / ".codex"
    d = codex / "sessions" / "2026" / "01" / "01"
    d.mkdir(parents=True)
    recs = [_cr("session_meta", {"id": "th", "source": "cli"}), _cr("event_msg", {"type": "task_started", "turn_id": "A"}),
            _msg("user", "do X", "A"), _cr("event_msg", {"type": "task_complete", "turn_id": "A"})]
    (d / f"rollout-2026-01-01T00-00-00-{RID}.jsonl").write_text(_lines(recs), encoding="utf-8")
    out = tmp_path / "out"
    assert _main(capsys, "--claude-root", claude, "--codex-root", codex, "--out", out, "--write-texts")[0] == 0
    (out / "notes.txt").write_text("mine", encoding="utf-8")
    (out / "texts.jsonl.bak").write_text("mine too", encoding="utf-8")
    rc, printed = _main(capsys, "--claude-root", claude, "--out", out)
    assert rc == 0
    assert sorted(p.name for p in out.iterdir()) == ["notes.txt", "snapshot.json", "snapshot.json.sha256",
                                                     "summary.json", "summary.txt",
                                                     "texts.jsonl.bak", "tool_call_errors.card.json",
                                                     "tool_call_errors.jsonl"]
    assert ("Removed files that carry this tool's output names and that this run does not rewrite: "
            "aborted_turns.jsonl, aborted_turns.card.json, texts.jsonl") in printed
    assert _card(out)["stale_outputs_removed"] == ["aborted_turns.jsonl", "aborted_turns.card.json", "texts.jsonl"]
    rc, printed = _main(capsys, "--claude-root", claude, "--out", out)          # nothing stale the second time
    assert rc == 0 and "Removed files" not in printed and _card(out)["stale_outputs_removed"] == []


# ---------------------------------------------------------------- 9. a marker inside a tool's name


def test_a_marker_inside_a_tool_name_is_not_a_frame_hit(tmp_path, capsys):
    recs = _session(0) + [_use("tm", "x", 40, name="mcp__lint__report_is_error"), _res("tm", "fine", False, 41)]
    se = ce.parse_records(recs, session_id=sid(0))
    classes = {(name, cls) for _p, name, _h, cls in dl.marker_hits(se)}
    assert ("is_error", "tool_name") in classes and not any(cls == "frame" for _n, cls in classes)
    claude = _home(tmp_path)
    _write(claude, f"C--proj/{sid(0)}.jsonl", recs)
    out = tmp_path / "out"
    rc, printed = _main(capsys, "--claude-root", claude, "--out", out, "--check")
    cc = _card(out)["cut_check"]
    assert rc == 0 and cc["lenient_pass"] is True and cc["rows_with_marker_in_frame_or_outside"] == 0
    assert cc["rows_with_marker_in_a_tool_name"] == 1 and cc["strict_pass"] is False
    assert "1 more has one inside a tool's name" in printed


def test_a_marker_in_frame_text_outside_any_event_is_still_caught():
    ev = ce.Event(idx=0, record_idx=0, role="user", kind="text")
    lines = ["[user] hi"]
    se = ce.SessionEvents(session_id="s", source="main", events=[ev], lines=lines,
                          rendered="is_error\n[user] hi", spans=[(9, 18)])
    assert [(name, cls) for _p, name, _h, cls in dl.marker_hits(se)] == [("is_error", "frame")]
    ev2 = ce.Event(idx=0, record_idx=0, role="assistant", kind="tool_use", tool_name="Bash")
    se2 = ce.SessionEvents(session_id="s", source="main", events=[ev2], lines=["[tool_use:Bash] {}"],
                           rendered="is_error[tool_use:Bash] {}", spans=[(0, 26)])
    assert [cls for _p, _n, _h, cls in dl.marker_hits(se2)] == ["frame"]     # in the tag, not in the name


# ---------------------------------------------------------------- 10. lone surrogates outside text, partial files


@pytest.mark.parametrize("field", ["timestamp", "origin", "toolDenialKind"])
def test_a_lone_surrogate_outside_text_fields_is_replaced_and_counted(tmp_path, capsys, field):
    claude = _home(tmp_path)
    recs = _session(2)
    if field == "origin":
        recs[0]["origin"] = {"kind": "hum\ud83dan"}
    elif field == "timestamp":
        recs[3]["timestamp"] = "2026-01-01T00:00:03\ud83d"
    else:
        recs[4]["toolDenialKind"] = "deny\ud83d"          # on the result record, which is where it is read
    _write(claude, f"C--proj/{sid(2)}.jsonl", recs)
    out = tmp_path / "out"
    rc, _printed = _main(capsys, "--claude-root", claude, "--out", out)
    rows = _rows(out / "tool_call_errors.jsonl")
    card = _card(out)
    assert rc == 0 and len(rows) == 24 and not list(out.glob("*.partial"))
    assert "�" in json.dumps(rows, ensure_ascii=False) + json.dumps(card, ensure_ascii=False)
    assert card["counts"]["surrogates_replaced_in_output"] >= 1


def test_a_run_that_fails_while_writing_leaves_no_partial_file(tmp_path, monkeypatch):
    claude = _home(tmp_path)
    cfg = snap.roots_config(claude)
    manifest = snap.build_snapshot(cfg)
    out = tmp_path / "out"

    def boom(self, rows):
        raise RuntimeError("disk full")
    monkeypatch.setattr(dl._Writer, "rows", boom)
    with pytest.raises(RuntimeError):
        dl.derive(manifest, cfg, out, progress=0, write_texts=True)
    assert sorted(p.name for p in out.iterdir()) == []
    snap.write_snapshot(manifest, tmp_path / "pin" / "snapshot.json")
    assert sorted(p.name for p in (tmp_path / "pin").iterdir()) == ["snapshot.json", "snapshot.json.sha256"]


# ---------------------------------------------------------------- 11. a file that cannot be opened while pinning


def test_a_file_that_cannot_be_read_while_pinning_is_listed_and_the_run_goes_on(tmp_path, capsys, monkeypatch):
    claude = _home(tmp_path)
    real = snap.sha256_file

    def locked(path, *a, **kw):
        if str(path).endswith(f"{sid(3)}.jsonl"):
            raise PermissionError(13, "Permission denied", str(path))
        return real(path, *a, **kw)
    monkeypatch.setattr(snap, "sha256_file", locked)
    out = tmp_path / "out"
    rc, printed = _main(capsys, "--claude-root", claude, "--out", out, "--check")
    stats = snap.load_snapshot(out / "snapshot.json")["archives"]["claude"]["stats"]
    assert stats["unreadable_files"] == 1
    assert stats["unreadable"] == [{"rel_path": f"projects/C--proj/{sid(3)}.jsonl", "kind": "main",
                                    "error": "PermissionError: Permission denied"}]
    assert str(tmp_path) not in json.dumps(stats)                      # the reason carries no path
    assert rc == 3 and len(_rows(out / "tool_call_errors.jsonl")) == 20
    assert _card(out)["counts"]["files_unreadable_at_pin"] == 1
    assert "files that could not be read when pinning, not labelled: 1" in printed
    assert "1 Claude Code log file could not be read when pinning" in printed


def test_an_unreadable_or_not_gzip_rollout_is_listed_and_counted(tmp_path, capsys, monkeypatch):
    d = tmp_path / "codex" / "sessions"
    d.mkdir(parents=True)
    recs = [_cr("session_meta", {"id": "th", "source": "cli"}), _cr("event_msg", {"type": "task_started", "turn_id": "A"}),
            _msg("user", "do X", "A"), _cr("event_msg", {"type": "task_complete", "turn_id": "A"})]
    rid2, rid3 = RID[:-1] + "c", RID[:-1] + "d"
    (d / f"rollout-2026-01-01T00-00-00-{RID}.jsonl").write_text(_lines(recs), encoding="utf-8")
    (d / f"rollout-2026-01-01T00-00-01-{rid2}.jsonl").write_text(_lines(recs), encoding="utf-8")
    (d / f"rollout-2026-01-01T00-00-02-{rid3}.jsonl.gz").write_bytes(_lines(recs).encode("utf-8"))     # not gzip
    real = snap.sha256_file

    def locked(path, *a, **kw):
        if rid2 in str(path):
            raise PermissionError(13, "Permission denied")
        return real(path, *a, **kw)
    monkeypatch.setattr(snap, "sha256_file", locked)
    out = tmp_path / "o"
    rc, printed = _main(capsys, "--codex-root", tmp_path / "codex", "--out", out, "--check")
    stats = snap.load_snapshot(out / "snapshot.json")["archives"]["codex"]["stats"]
    assert stats["unreadable_files"] == 2 and stats["rollout_ids"] == 1
    assert rc == 3 and _card(out, "aborted_turns.card.json")["counts"]["files_unreadable_at_pin"] == 2
    assert "rollouts that could not be read when pinning, not labelled: 2" in printed and len(_rows(out / "aborted_turns.jsonl")) == 1


def test_stale_output_removal_never_touches_a_folder_or_another_name(tmp_path):
    (tmp_path / "texts.jsonl").mkdir()
    (tmp_path / "aborted_turns.jsonl").write_text("old", encoding="utf-8")
    (tmp_path / "my_aborted_turns.jsonl").write_text("mine", encoding="utf-8")
    assert dl.remove_stale_outputs(tmp_path, keep={"tool_call_errors.jsonl"}) == ["aborted_turns.jsonl"]
    assert (tmp_path / "texts.jsonl").is_dir() and (tmp_path / "my_aborted_turns.jsonl").exists()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows share-mode lock")
def test_a_file_locked_by_another_program_on_windows(tmp_path, capsys):
    import ctypes
    from ctypes import wintypes
    claude = _home(tmp_path)
    p = _write(claude, f"C--proj/{sid(9)}.jsonl", _session(9))
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    h = k32.CreateFileW(str(p), 0x80000000, 0, None, 3, 0x80, None)        # GENERIC_READ, no sharing
    try:
        rc, printed = _main(capsys, "--claude-root", claude, "--out", tmp_path / "out")
    finally:
        k32.CloseHandle(h)
    assert rc == 0 and "1 file could not be read" in printed
    assert len(_rows(tmp_path / "out" / "tool_call_errors.jsonl")) == 24


# ---------------------------------------------------------------- 12. a catalog line that is not an object


def test_catalog_lines_that_are_not_objects_are_skipped_and_counted(tmp_path, capsys):
    claude = _home(tmp_path)
    (claude / "index.jsonl").write_text('{"archivePath": "x"}\n[1, 2]\n"text"\nnot json\n', encoding="utf-8")
    rows, _stats, cat, src = snap.scan_claude(claude)
    assert src == "catalog" and cat["records"] == 1 and cat["skipped_lines"] == 3 and len(rows) == 6
    assert _main(capsys, "--claude-root", claude, "--out", tmp_path / "out")[0] == 0


# ---------------------------------------------------------------- 13. the small ones


@pytest.mark.parametrize("value", ["-1", "-5", "two"])
def test_limit_must_be_a_whole_number_0_or_more(tmp_path, capsys, value):
    claude = _home(tmp_path)
    with pytest.raises(SystemExit) as e:
        lml.main(["--claude-root", str(claude), "--out", str(tmp_path / "o"), "--limit", value])
    assert e.value.code == 2 and "--limit" in capsys.readouterr().err


def test_limit_0_is_no_limit(tmp_path, capsys):
    claude = _home(tmp_path)
    assert _main(capsys, "--claude-root", claude, "--out", tmp_path / "o", "--limit", "0")[0] == 0
    assert _card(tmp_path / "o")["counts"]["main_files_parsed"] == 6


def test_a_jsonl_gz_that_is_not_gzip_is_unreadable_not_read(tmp_path, capsys):
    claude = _home(tmp_path)
    _write(claude, f"C--proj/{sid(8)}.jsonl.gz", raw=_lines(_session(8)).encode("utf-8"))   # plain text, .gz name
    rows, stats, _c, _s = snap.scan_claude(claude)
    assert len(rows) == 6 and stats["unreadable"][0]["error"].startswith("NotCompressed: not gzip data")
    out = tmp_path / "out"
    rc, printed = _main(capsys, "--claude-root", claude, "--out", out)
    assert rc == 0 and _card(out)["counts"]["main_files_parsed"] == 6
    assert "files that could not be read when pinning, not labelled: 1" in printed
    assert snap.scan_claude(claude, hash_files=False)[1]["unreadable_files"] == 0    # a dry run reads nothing


def test_images_redacted_thinking_and_server_tool_use_are_counted_in_the_card(tmp_path, capsys):
    claude = _home(tmp_path)
    recs = _session(0)
    recs.insert(1, _rec("user", [{"type": "image", "source": {"type": "base64", "data": "AAAA"}}], 90))
    recs.insert(2, _rec("assistant", [{"type": "redacted_thinking", "data": "zz"},
                                      {"type": "server_tool_use", "id": "srv1", "name": "web_search", "input": {}},
                                      {"type": "web_search_tool_result", "tool_use_id": "srv1", "content": {}}], 91))
    _write(claude, f"C--proj/{sid(0)}.jsonl", recs)
    out = tmp_path / "out"
    rc, printed = _main(capsys, "--claude-root", claude, "--out", out)
    assert rc == 0 and _card(out)["message_blocks_dropped"] == {
        "image": 1, "redacted_thinking": 1, "server_tool_use": 1, "web_search_tool_result": 1}
    assert "other content blocks not rendered" in printed and len(_rows(out / "tool_call_errors.jsonl")) == 24


def test_codex_dropped_items_are_counted_in_the_turn_card(tmp_path, capsys):
    d = tmp_path / "codex" / "sessions"
    d.mkdir(parents=True)
    recs = [_cr("session_meta", {"id": "th", "source": "cli"}), _cr("event_msg", {"type": "task_started", "turn_id": "A"}),
            _cr("response_item", {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "look"}, {"type": "input_image", "image_url": "data:"}]}),
            _cr("event_msg", {"type": "task_complete", "turn_id": "A"})]
    (d / f"rollout-2026-01-01T00-00-00-{RID}.jsonl").write_text(_lines(recs), encoding="utf-8")
    assert _main(capsys, "--codex-root", tmp_path / "codex", "--out", tmp_path / "o")[0] == 0
    assert _card(tmp_path / "o", "aborted_turns.card.json")["items_dropped"] == {"message:input_image": 1}


def test_a_snapshot_that_is_not_json_is_named_in_the_error(tmp_path, capsys):
    claude = _home(tmp_path)
    bad = tmp_path / "not_a_pin.txt"
    bad.write_text("hello", encoding="utf-8")
    assert lml.main(["--snapshot", str(bad), "--claude-root", str(claude), "--out", str(tmp_path / "o")]) == 2
    assert "not_a_pin.txt" in capsys.readouterr().err
    lst = tmp_path / "list.json"
    lst.write_text("[1]", encoding="utf-8")
    with pytest.raises(ValueError, match="list.json: not a snapshot file"):
        snap.load_snapshot(lst)


def test_a_call_with_two_results_keeps_the_last_and_is_counted(tmp_path, capsys):
    recs = [_rec("user", "go", 0), _use("t1", "make", 1), _res("t1", "ok", False, 2), _res("t1", "Exit code 2", True, 3)]
    se = ce.parse_records(recs, session_id=sid(0))
    rows, cnt = dl.tool_call_rows(se, group_id=sid(0), source="main")
    assert len(rows) == 1 and rows[0]["label"] is True and rows[0]["label_side"]["result_idx"] == 3
    assert cnt["calls_with_several_results"] == 1
    claude = _home(tmp_path)
    _write(claude, f"C--proj/{sid(0)}.jsonl", _session(0) + recs[1:])
    out = tmp_path / "out"
    rc, printed = _main(capsys, "--claude-root", claude, "--out", out)
    assert rc == 0 and _card(out)["counts"]["main_calls_with_several_results"] == 1
    assert "calls answered by more than one result (the last result is used): 1" in printed


def test_the_dangling_call_statistic_counts_calls_not_ids():
    recs = [_rec("user", "go", 0), _use("dup", "a", 1), _use("dup", "b", 2), _res("dup", "ok", False, 3),
            _rec("assistant", [{"type": "tool_use", "name": "Bash", "input": {}}], 4)]           # no id at all
    assert ce.parse_records(recs).stats["dangling_tool_uses"] == 2           # the first 'dup' and the id-less call
    crecs = [_cr("session_meta", {"id": "th"}),
             _cr("response_item", {"type": "function_call", "name": "x", "call_id": "c", "arguments": "{}"}),
             _cr("response_item", {"type": "function_call", "name": "x", "call_id": "c", "arguments": "{}"}),
             _cr("response_item", {"type": "function_call_output", "call_id": "c", "output": "o"})]
    assert cx.parse_records(crecs).stats["dangling_tool_uses"] == 1


def test_a_manifest_holding_a_file_name_that_is_not_utf8_round_trips():
    import json as _json
    m = {"files": [{"path": "projects/caf\udce9/x.jsonl", "bytes": 1}]}
    blob = snap.manifest_bytes(m)
    assert _json.loads(blob.decode("utf-8")) == m                     # the lone surrogate reads back unchanged
    plain = {"files": [{"path": "projects/café/x.jsonl", "bytes": 1}]}
    old = (_json.dumps(plain, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    assert snap.manifest_bytes(plain) == old                          # every other manifest is byte-for-byte as before


def test_type_names_from_the_logs_are_not_printed(tmp_path, capsys):
    """Found by an outside tester, 2026-12-02: the line on non-text items dropped from results printed their type
    names, which come from the logs, as a Python dict."""
    claude = _home(tmp_path)
    recs = _session(0)
    recs[2]["message"]["content"][0]["content"] = [{"type": "text", "text": "ok"}, {"type": "zzsecrettype", "data": "x"},
                                                   {"type": "image", "source": {}}]
    _write(claude, f"C--proj/{sid(0)}.jsonl", recs)
    rc, printed = _main(capsys, "--claude-root", claude)
    assert rc == 0 and "zzsecrettype" not in printed and "{'" not in printed
    assert ("  non-text items dropped from results: 2 (with --out DIR, by type under result_items_dropped in the card)"
            in printed.splitlines())
    out = tmp_path / "out"
    rc, printed = _main(capsys, "--claude-root", claude, "--out", out)
    assert rc == 0 and "zzsecrettype" not in printed
    assert ("  non-text items dropped from results: 2 (by type under result_items_dropped in the card)"
            in printed.splitlines())
    assert _card(out)["result_items_dropped"] == {"zzsecrettype": 1, "image": 1}


def test_side_chain_records_inside_a_main_log_are_said(tmp_path, capsys):
    """Found by an outside tester, 2026-12-02: records marked isSidechain in a main log are dropped, their calls
    with them, and only the card counted them."""
    claude = _home(tmp_path)
    recs = _session(0)
    side = [_use("side1", "rm -r build", 40, isSidechain=True),
            _res("side1", "Exit code 1\nno", True, 41, isSidechain=True)]
    other = [_rec("system", "a note", 42, isSidechain=True),         # records of other types are dropped by their
             _rec("summary", "a summary", 43, isSidechain=True)]     # type before this count: it stays at 2
    _write(claude, f"C--proj/{sid(0)}.jsonl", recs + side + other)
    out = tmp_path / "out"
    rc, printed = _main(capsys, "--claude-root", claude, "--out", out)
    assert rc == 0 and _card(out)["counts"]["sidechain_dropped"] == 2
    assert ("  user and assistant records marked as a side chain inside main logs (isSidechain), dropped: 2; a tool "
            "call in them is not labelled or counted") in printed.splitlines()
    assert "24 calls with a result" in printed and len(_rows(out / "tool_call_errors.jsonl")) == 24
    rc, printed = _main(capsys, "--claude-root", claude)             # and in a run that writes nothing
    assert rc == 0 and "inside main logs (isSidechain), dropped: 2" in printed
    _write(claude, f"C--proj/{sid(0)}.jsonl", recs)
    rc, printed = _main(capsys, "--claude-root", claude)
    assert rc == 0 and "side chain" not in printed                   # clean logs print no such line


def test_no_line_points_at_a_snapshot_or_a_card_that_was_not_written(tmp_path, capsys, monkeypatch):
    """Found by an outside tester, 2026-12-02: a run without --out said of a file it could not read that "it is
    listed in the snapshot" and "listed under files_unreadable_at_pin in the card", and then that nothing was
    written."""
    claude = _home(tmp_path)
    real = snap.sha256_file

    def locked(path, *a, **kw):
        if str(path).endswith(f"{sid(3)}.jsonl"):
            raise PermissionError(13, "Permission denied", str(path))
        return real(path, *a, **kw)
    monkeypatch.setattr(snap, "sha256_file", locked)
    rc, printed = _main(capsys, "--claude-root", claude)
    assert rc == 0 and "Nothing was written" in printed
    assert "snapshot" not in printed and "name says) and was not pinned." in printed
    assert ("  files that could not be read when pinning, not labelled: 1 (with --out DIR, listed under "
            "files_unreadable_at_pin in the card)") in printed.splitlines()
    rc, printed = _main(capsys, "--claude-root", claude, "--out", tmp_path / "out")
    assert rc == 0 and "and was not pinned; it is listed in the snapshot." in printed
    assert ("  files that could not be read when pinning, not labelled: 1 (listed under files_unreadable_at_pin in the "
            "card)") in printed.splitlines()


def test_a_run_that_labels_nothing_and_writes_nothing_names_no_rows_file(tmp_path, capsys):
    """Found by an outside tester, 2026-12-02: with no tool call in the logs and no --out the line read "rows
    written: 0 (every session) -> tool_call_errors.jsonl"."""
    claude = tmp_path / "home" / ".claude"
    _write(claude, f"C--proj/{sid(0)}.jsonl", [_rec("user", "hello", 0), _rec("assistant", [{"type": "text", "text": "hi"}], 1)])
    rc, printed = _main(capsys, "--claude-root", claude)
    assert rc == 0 and "  rows: 0 (every session), not written (no --out folder was given)" in printed.splitlines()
    assert "tool_call_errors.jsonl" not in printed and "rows written" not in printed
    out = tmp_path / "out"
    rc, printed = _main(capsys, "--claude-root", claude, "--out", out)
    assert rc == 0 and f"  rows written: 0 (every session) -> {out / 'tool_call_errors.jsonl'}" in printed.splitlines()


def test_summary_only_names_the_file_and_the_line_of_a_damaged_row(tmp_path, capsys):
    """Found by an outside tester, 2026-12-02: a rows file with a damaged line ended --summary-only with an error
    that named neither the file nor the line. A line holding bytes that are not UTF-8 did the same until a check of
    the changed sentences found it."""
    claude = _home(tmp_path)
    out = tmp_path / "out"
    assert _main(capsys, "--claude-root", claude, "--out", out)[0] == 0
    rows = out / "tool_call_errors.jsonl"
    lines = rows.read_text(encoding="utf-8").splitlines()

    def put(fifth):
        rows.write_text("\n".join(lines[:4] + [fifth] + lines[5:]) + "\n", encoding="utf-8", newline="\n")
    put(lines[4][:37])
    assert lml.main(["--out", str(out), "--summary-only"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: tool_call_errors.jsonl, line 5: cannot be read as JSON (") and "damaged" in err
    put("[1, 2]")
    assert lml.main(["--out", str(out), "--summary-only"]) == 2
    assert "error: tool_call_errors.jsonl, line 5: holds JSON that is not an object" in capsys.readouterr().err
    before, after = ("".join(x + "\n" for x in part).encode("utf-8") for part in (lines[:4], lines[5:]))
    rows.write_bytes(before + lines[4].encode("utf-8")[:20] + b"\xff\xfe\n" + after)
    assert lml.main(["--out", str(out), "--summary-only"]) == 2
    assert "error: tool_call_errors.jsonl, line 5: holds bytes that are not UTF-8 text (" in capsys.readouterr().err
    put(lines[4])
    assert lml.main(["--out", str(out), "--summary-only"]) == 0
    capsys.readouterr()
    card = out / "tool_call_errors.card.json"
    card.write_text(card.read_text(encoding="utf-8")[:50], encoding="utf-8")
    assert lml.main(["--out", str(out), "--summary-only"]) == 2
    assert "error: tool_call_errors.card.json: cannot be read as JSON (" in capsys.readouterr().err


def test_the_help_of_check_says_what_a_damaged_line_does(capsys):
    """Found by an outside tester, 2026-12-02: the help said --check exits 3 unless every file could be read and
    parsed, and a run with damaged lines in a file exits 0 (they are skipped and counted, which
    test_one_odd_record_is_skipped_and_counted_not_the_whole_session holds)."""
    with pytest.raises(SystemExit):
        lml.main(["-h"])
    flat = " ".join(capsys.readouterr().out.split())
    assert ("a line that cannot be read as JSON, inside a file that was read, is skipped and counted, and does not "
            "fail the check") in flat
    assert ("a compressed file whose data ends early, or holds damage that the decompressor finds, fails it, and so "
            "does a Codex rollout kept as .jsonl.zst that is skipped because the zstandard package was missing") in flat


BROKEN = "1 Claude Code log file is a compressed file that ends early or holds damaged data"
BROKEN_LINE = "  compressed files that end early or hold damaged data: 1 (rows of theirs may be missing or wrong)"


def _flipped(data, at):
    return data[:at] + bytes([data[at] ^ 0x55]) + data[at + 1:]


def test_check_fails_when_a_compressed_log_ends_early_or_is_damaged(tmp_path, capsys):
    """Found by an outside tester, 2026-12-02: a .jsonl.gz log whose data cannot be decompressed, or stops half
    way, was counted as a session that was read, and --check exited 0. Where the break falls between two lines,
    no line counted as unreadable spoke of it either. The check of that fix found that a log with one changed
    byte gives fewer rows than "read up to the break" said: a small one of one member gives none; a member that
    ended before the damaged one is read whole (rows: 6 sessions of 4 calls, and what the added log gives)."""
    recs = _session(8)
    packed = gzip.compress(_lines(recs).encode("utf-8"))
    first, rest = gzip.compress(_lines(recs[:5]).encode("utf-8")), gzip.compress(_lines(recs[5:]).encode("utf-8"))
    cases = {"garbage": (bytes([0x1F, 0x8B, 8, 0, 0, 0, 0, 0, 0, 0xFF]) + b"not compressed data " * 40, 24),
             "cut": (packed[:len(packed) // 2], None),
             "between_lines": (first + packed[:12], 26),    # whole lines, a cut
             "one_byte_changed": (_flipped(packed, len(packed) // 2), 24),
             "checksum_changed": (_flipped(packed, len(packed) - 6), 24),
             "second_member_checksum_changed": (first + _flipped(rest, len(rest) - 6), 26),   # the first member's two calls
             "other_bytes_after": (packed + b"these bytes follow the member", 28)}
    for name, (data, n_rows) in cases.items():
        claude = _home(tmp_path / name)
        _write(claude, f"C--proj/{sid(8)}.jsonl.gz", raw=data)
        out = tmp_path / name / "out"
        rc, printed = _main(capsys, "--claude-root", claude, "--out", out, "--check")
        card = _card(out)
        assert rc == 3, name
        assert card["counts"]["compressed_files_cut_or_damaged"] == 1 and card["files_failed"] == [], name
        assert BROKEN_LINE in printed.splitlines(), name
        assert f"--check failed: {BROKEN}." in printed.splitlines(), name
        if n_rows is not None:
            assert len(_rows(out / "tool_call_errors.jsonl")) == n_rows, name
        if name == "between_lines":                         # two whole calls were read, and nothing else told of the cut
            assert card["counts"].get("bad_lines", 0) == 0 and "could not be read as JSON" not in printed
        rc, printed = _main(capsys, "--claude-root", claude, "--out", tmp_path / name / "no_check")
        assert rc == 0 and BROKEN_LINE in printed.splitlines() and "--check failed" not in printed, name


def test_check_passes_a_whole_compressed_log_and_a_plain_log_cut_off(tmp_path, capsys):
    """The second and third case were found by the check of the fix above: zero bytes after a gzip member are
    padding (Python's gzip reads such a file whole), and where they ran past the 1 MiB read in which the member
    ended, the file was counted as one that ends early; a member after the padding was not read."""
    recs = _session(8)
    whole = _lines(recs).encode("utf-8")
    two = gzip.compress(_lines(recs[:5]).encode("utf-8")) + bytes(50) + gzip.compress(_lines(recs[5:]).encode("utf-8"))
    assert gzip.decompress(two) == whole and gzip.decompress(gzip.compress(whole) + bytes(2 << 20)) == whole
    for name, rel, data in (("whole_gz", f"C--proj/{sid(8)}.jsonl.gz", gzip.compress(whole)),
                            ("zeros_after", f"C--proj/{sid(8)}.jsonl.gz", gzip.compress(whole) + bytes(2 << 20)),
                            ("zeros_between", f"C--proj/{sid(8)}.jsonl.gz", two),
                            ("plain_cut", f"C--proj/{sid(8)}.jsonl", whole[:-40])):
        claude = _home(tmp_path / name)
        _write(claude, rel, raw=data)
        out = tmp_path / name / "out"
        rc, printed = _main(capsys, "--claude-root", claude, "--out", out, "--check")
        assert rc == 0, name
        assert _card(out)["counts"].get("compressed_files_cut_or_damaged", 0) == 0, name
        assert "hold damaged data" not in printed and "--check failed" not in printed, name
        assert ("could not be read as JSON (cut off or damaged), skipped: 1" in printed) == (name == "plain_cut")
        assert len(_rows(out / "tool_call_errors.jsonl")) == (27 if name == "plain_cut" else 28), name


def test_zero_bytes_after_a_compressed_member_are_padding_across_reads(tmp_path):
    """The reader takes the file in reads of ``chunk`` bytes: padding that begins in one read and ends in a later
    one, and a member that starts in a later read, are read as within one read."""
    a, b = b'{"n": 1}\n' * 40, b'{"n": 2}\n' * 40
    first, second = gzip.compress(a), gzip.compress(b)

    def content(data, chunk):
        p = tmp_path / "x.jsonl.gz"
        p.write_bytes(data)
        return b"".join(snap.iter_content(p, chunk=chunk))

    for chunk in (7, 64, 1 << 20):
        assert content(first + bytes(300), chunk) == a
        assert content(first + bytes(300) + second, chunk) == a + b
        assert content(first + second + bytes(1), chunk) == a + b
        with pytest.raises(snap.TruncatedStream):
            content(first + bytes(300) + second[:20], chunk)
        with pytest.raises(snap.TruncatedStream):
            content(first + bytes(300) + b"not a member", chunk)


def test_content_from_after_a_damaged_byte_can_be_wrong(tmp_path):
    """What "missing or wrong" in the count line stands on: gzip compares its checksum at the end, so what a
    changed byte decompresses to is yielded by the reads before the one in which the damage is reported."""
    content = b'{"n": 1}\n' * 200
    packed = gzip.compress(content, 0)                      # stored: one changed byte changes one byte of content
    p = tmp_path / "x.jsonl.gz"
    p.write_bytes(_flipped(packed, len(packed) // 2))

    def read(chunk):
        got = []
        with pytest.raises(snap.TruncatedStream):
            for piece in snap.iter_content(p, chunk=chunk):
                got.append(piece)
        return b"".join(got)

    early = read(64)
    assert len(early) > len(content) // 2 and not content.startswith(early)
    assert sum(a != b for a, b in zip(early, content)) == 1
    assert read(1 << 20) == b""                             # the whole file in one read: nothing before the report


def test_check_fails_on_a_cut_compressed_rollout_and_on_a_skipped_zstd_rollout(tmp_path, capsys, monkeypatch):
    """Found by a check of the help's sentences and by an outside tester, 2026-12-02: a rollout that was skipped
    because the zstandard package was missing, or that ends early, did not fail --check; and the note that zstd
    rollouts were skipped was printed where there was none."""
    recs = _rollout_records()
    packed = gzip.compress(_lines(recs).encode("utf-8"))
    second = f"rollout-2026-01-01T00-00-01-{RID[:-1] + 'c'}.jsonl"
    note = ZSTD_NOTE
    monkeypatch.setattr(snap, "_zstd", None)                # as on a machine without the zstandard package

    def run(name, extra=None, data=None, check=True):
        d = tmp_path / name / "sessions"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"rollout-2026-01-01T00-00-00-{RID}.jsonl").write_text(_lines(recs), encoding="utf-8")
        if extra:
            (d / extra).write_bytes(data)
        out = tmp_path / name / ("out" if check else "no_check")
        rc, printed = _main(capsys, "--codex-root", tmp_path / name, "--out", out, *(["--check"] if check else []))
        return rc, printed, _card(out, "aborted_turns.card.json")["counts"]

    rc, printed, counts = run("plain")
    assert rc == 0 and note not in printed and "--check failed" not in printed

    rc, printed, counts = run("cut", second + ".gz", packed[:len(packed) // 2])
    assert rc == 3 and note not in printed and counts["compressed_files_cut_or_damaged"] == 1
    assert BROKEN_LINE.replace("files", "rollouts") in printed.splitlines()
    assert f"--check failed: {BROKEN.replace('Claude Code log file', 'Codex rollout')}." in printed.splitlines()
    assert run("cut", check=False)[0] == 0

    rc, printed, counts = run("zst", second + ".zst", ZSTD_MAGIC + b"not read")
    assert rc == 3 and note in printed and counts["rollouts_unreadable_without_zstandard"] == 1
    assert f"--check failed: 1 {ZSTD_REASON}." in printed.splitlines()
    assert "is not installed" not in printed                # the run does not say what is installed: a pin may be older
    rc, printed, _counts = run("zst", check=False)
    assert rc == 0 and note in printed


ZSTD_MAGIC = bytes([0x28, 0xB5, 0x2F, 0xFD])
ZSTD_NOTE = "Note: zstd-compressed Codex rollouts were skipped: reading them needs the zstandard package."
ZSTD_REASON = "zstd-compressed Codex rollout was skipped (reading it needs the zstandard package)"
ZSTD_LINE = ("  zstd-compressed rollouts skipped: 1 (reading them needs the zstandard package: python -m pip install "
             "zstandard, then run again without --snapshot)")


def _rollout_records(thread="th"):
    return [_cr("session_meta", {"id": thread, "source": "cli"}), _cr("event_msg", {"type": "task_started", "turn_id": "A"}),
            _msg("user", "do X", "A"), _cr("event_msg", {"type": "task_complete", "turn_id": "A"})]


def _codex_root(root, files):
    """``files``: (letter, suffix, bytes) in path order; the rollouts' names differ in the last letter of the id."""
    d = root / "sessions"
    d.mkdir(parents=True, exist_ok=True)
    for letter, suffix, data in files:
        (d / f"rollout-2026-01-01T00-00-00-{RID[:-1] + letter}.jsonl{suffix}").write_bytes(data)
    return root


def _aborts(out):
    return _card(out, "aborted_turns.card.json")


def test_the_count_of_skipped_zstd_rollouts_ends_at_the_last_rollout_a_limited_run_reads(tmp_path, capsys, monkeypatch):
    """Found by a check of the fix above, 2026-12-02: a run from a pin with --limit counted every zstd rollout
    the pin lists, also those after the last rollout the run reads, and --check named that number."""
    monkeypatch.setattr(snap, "_zstd", None)
    plain = lambda t: _lines(_rollout_records(t)).encode("utf-8")       # noqa: E731
    root = _codex_root(tmp_path / "codex", [("a", ".zst", ZSTD_MAGIC + b"not read"), ("b", "", plain("th-b")),
                                            ("c", ".zst", ZSTD_MAGIC + b"not read"), ("d", "", plain("th-d"))])
    rc, printed = _main(capsys, "--codex-root", root, "--out", tmp_path / "whole", "--check")
    assert rc == 3 and _aborts(tmp_path / "whole")["counts"]["rollouts_unreadable_without_zstandard"] == 2
    assert ("--check failed: 2 zstd-compressed Codex rollouts were skipped (reading them needs the zstandard package)."
            in printed.splitlines())
    for limit, n in ((1, 1), (2, 2), (5, 2)):               # one zstd rollout lies before the first plain one
        out = tmp_path / f"limit_{limit}"
        rc, printed = _main(capsys, "--snapshot", tmp_path / "whole" / "snapshot.json", "--codex-root", root,
                            "--out", out, "--check", "--limit", str(limit))
        assert rc == 3 and _aborts(out)["counts"]["rollouts_unreadable_without_zstandard"] == n, limit
        assert f"  zstd-compressed rollouts skipped: {n} " in printed, limit

    # a zstd rollout after the last rollout a limited run reads is not that run's: from a whole pin as from a new one
    root = _codex_root(tmp_path / "after", [("a", "", plain("th-a")), ("b", ".zst", ZSTD_MAGIC + b"not read")])
    rc, printed = _main(capsys, "--codex-root", root, "--out", tmp_path / "after_whole", "--check")
    assert rc == 3 and ZSTD_NOTE in printed.splitlines()
    for name, args in (("after_pin", ["--snapshot", tmp_path / "after_whole" / "snapshot.json"]), ("after_new", [])):
        out = tmp_path / name
        rc, printed = _main(capsys, *args, "--codex-root", root, "--out", out, "--check", "--limit", "1")
        assert rc == 0 and _aborts(out)["counts"].get("rollouts_unreadable_without_zstandard", 0) == 0, name
        assert ZSTD_NOTE not in printed and "zstd-compressed rollouts skipped" not in printed, name


def test_a_zstd_rollout_pinned_with_the_package_and_read_without_it_is_a_skip(tmp_path, capsys, monkeypatch):
    """Found by the same check: such a rollout was listed as one that "could not be read as pinned" (changed or
    damaged since the pin), and the note that names the package was not printed."""
    zstandard = pytest.importorskip("zstandard")
    plain = _lines(_rollout_records("th-a")).encode("utf-8")
    frame = zstandard.ZstdCompressor().compress(_lines(_rollout_records("th-b")).encode("utf-8"))
    root = _codex_root(tmp_path / "codex", [("a", "", plain), ("b", ".zst", frame)])
    rc, printed = _main(capsys, "--codex-root", root, "--out", tmp_path / "pin", "--check")
    assert rc == 0 and ZSTD_NOTE not in printed and "rollouts: 2 read" in printed
    monkeypatch.setattr(snap, "_zstd", None)                # the package is gone when the pin is read
    out = tmp_path / "later"
    rc, printed = _main(capsys, "--snapshot", tmp_path / "pin" / "snapshot.json", "--codex-root", root, "--out", out,
                        "--check")
    card = _aborts(out)
    assert rc == 3 and card["files_failed"] == [] and card["counts"]["rollouts_unreadable_without_zstandard"] == 1
    assert ZSTD_NOTE in printed.splitlines() and ZSTD_LINE in printed.splitlines()
    assert f"--check failed: 1 {ZSTD_REASON}." in printed.splitlines()
    assert "could not be read as pinned" not in printed


def test_a_pin_made_without_the_package_is_not_said_to_show_what_is_installed_now(tmp_path, capsys, monkeypatch):
    """Found by the same check: a run from a pin made without the zstandard package said "the zstandard package
    is not installed" on a machine that has it. The pin marks the rollout as not read, and the run skips it."""
    zstandard = pytest.importorskip("zstandard")
    plain = _lines(_rollout_records("th-a")).encode("utf-8")
    frame = zstandard.ZstdCompressor().compress(_lines(_rollout_records("th-b")).encode("utf-8"))
    root = _codex_root(tmp_path / "codex", [("a", "", plain), ("b", ".zst", frame)])
    with monkeypatch.context() as m:
        m.setattr(snap, "_zstd", None)
        rc, printed = _main(capsys, "--codex-root", root, "--out", tmp_path / "pin")
        assert rc == 0 and ZSTD_NOTE in printed.splitlines()
    out = tmp_path / "later"                                # the package is back; the pin still marks the rollout
    rc, printed = _main(capsys, "--snapshot", tmp_path / "pin" / "snapshot.json", "--codex-root", root, "--out", out,
                        "--check")
    assert rc == 3 and _aborts(out)["counts"]["rollouts_unreadable_without_zstandard"] == 1
    assert ZSTD_LINE in printed.splitlines() and "is not installed" not in printed
    rc, printed = _main(capsys, "--codex-root", root, "--out", tmp_path / "again", "--check")   # without --snapshot
    assert rc == 0 and "rollouts: 2 read" in printed and ZSTD_NOTE not in printed


def test_a_claude_log_compressed_since_the_pin_is_not_called_a_codex_rollout(tmp_path, capsys, monkeypatch):
    """Found by a check of the fix above, 2026-12-02: a Claude Code log that was pinned as a plain file and is
    there now only as .jsonl.zst, read from the pin without the zstandard package, failed --check as "1
    zstd-compressed Codex rollout was skipped" on a run that named no Codex root, and without --check no line
    spoke of it. The skip that names the package is for Codex rollouts; such a log is a file that could not be
    read as pinned, and the card's entry for it names the package."""
    claude = _home(tmp_path)
    rc, printed = _main(capsys, "--claude-root", claude, "--out", tmp_path / "pin", "--check")
    assert rc == 0 and "main sessions: 6 read" in printed
    plain = claude / "projects" / "C--proj" / f"{sid(3)}.jsonl"
    plain.with_name(plain.name + ".zst").write_bytes(ZSTD_MAGIC + b"not read: the package is missing")
    plain.unlink()
    monkeypatch.setattr(snap, "_zstd", None)                # as on a machine without the zstandard package
    for name, flag in (("checked", ["--check"]), ("plain", [])):
        out = tmp_path / name
        rc, printed = _main(capsys, "--snapshot", tmp_path / "pin" / "snapshot.json", "--claude-root", claude,
                            "--out", out, *flag)
        card, lines = _card(out), printed.splitlines()
        assert rc == (3 if flag else 0), name
        assert "Codex" not in printed and "main sessions: 5 read" in printed, name
        assert "rollouts_unreadable_without_zstandard" not in card["counts"], name
        assert [f["error"].split(":")[0] for f in card["files_failed"]] == ["CodecMissing"], name
        assert "needs the zstandard package" in card["files_failed"][0]["error"], name
        assert ("  files skipped because they could not be read as pinned: 1 (listed under files_failed in the "
                "card)") in lines, name
        assert "  log files changed or unreadable since the pin, so not read: 1" in lines, name
        assert ("--check failed: 1 Claude Code log file could not be read as pinned." in lines) == bool(flag), name


def test_a_rollout_compressed_since_the_pin_is_a_skip_without_the_package(tmp_path, capsys, monkeypatch):
    """The same state for a Codex rollout: it is counted with the zstd rollouts that were skipped, with and
    without --check, and the note names the package."""
    files = [(letter, "", _lines(_rollout_records(f"th-{letter}")).encode("utf-8")) for letter in "ab"]
    root = _codex_root(tmp_path / "codex", files)
    rc, printed = _main(capsys, "--codex-root", root, "--out", tmp_path / "pin", "--check")
    assert rc == 0 and "rollouts: 2 read" in printed
    plain = root / "sessions" / f"rollout-2026-01-01T00-00-00-{RID[:-1] + 'b'}.jsonl"
    plain.with_name(plain.name + ".zst").write_bytes(ZSTD_MAGIC + b"not read: the package is missing")
    plain.unlink()
    monkeypatch.setattr(snap, "_zstd", None)
    for name, flag in (("checked", ["--check"]), ("plain", [])):
        out = tmp_path / name
        rc, printed = _main(capsys, "--snapshot", tmp_path / "pin" / "snapshot.json", "--codex-root", root,
                            "--out", out, *flag)
        card, lines = _aborts(out), printed.splitlines()
        assert rc == (3 if flag else 0), name
        assert card["files_failed"] == [] and card["counts"]["rollouts_unreadable_without_zstandard"] == 1, name
        assert "rollouts: 1 read" in printed and ZSTD_NOTE in lines and ZSTD_LINE in lines, name
        assert (f"--check failed: 1 {ZSTD_REASON}." in lines) == bool(flag), name
        assert "could not be read as pinned" not in printed, name


def test_a_member_before_a_damaged_one_is_read_whole(tmp_path):
    """Found by the same check: "a damaged file smaller than the read yields nothing" is true of a file whose
    one member is damaged. A member that ended before the damaged one is yielded, also inside one read."""
    a, b = b'{"n": 1}\n' * 50, b'{"n": 2}\n' * 50
    second = gzip.compress(b)
    p = tmp_path / "x.jsonl.gz"
    p.write_bytes(gzip.compress(a) + _flipped(second, len(second) - 6))    # a byte of the second member's checksum
    got = []
    with pytest.raises(snap.TruncatedStream):
        for piece in snap.iter_content(p):
            got.append(piece)
    assert b"".join(got) == a
    p.write_bytes(_flipped(second, len(second) - 6))                       # the damaged member alone
    with pytest.raises(snap.TruncatedStream):
        for piece in snap.iter_content(p):
            raise AssertionError(piece)


def test_a_session_id_with_two_main_log_files_is_said_in_what_is_printed(tmp_path, capsys):
    """Found by an outside tester, 2026-12-02: a session's log copied into a second project folder was read as
    one more main session and its calls were counted a second time, and no line said so."""
    from agent_logs.summary import SEVERAL_LOGS, SEVERAL_LOGS_MEANS
    key = "session_ids_with_several_main_logs"
    line = f"  {SEVERAL_LOGS}: 1 ({SEVERAL_LOGS_MEANS})"
    claude = _home(tmp_path)
    out = tmp_path / "plain"
    rc, printed = _main(capsys, "--claude-root", claude, "--out", out)
    assert rc == 0 and SEVERAL_LOGS not in printed and "main sessions: 6 read" in printed
    assert key not in _card(out)["counts"] and key not in (out / "summary.json").read_text(encoding="utf-8")

    _write(claude, f"C--other/{sid(2)}.jsonl", _session(2))             # the same bytes under a second folder
    assert (claude / "projects" / "C--other" / f"{sid(2)}.jsonl").read_bytes() == \
        (claude / "projects" / "C--proj" / f"{sid(2)}.jsonl").read_bytes()
    out = tmp_path / "twin"
    rc, printed = _main(capsys, "--claude-root", claude, "--out", out)
    assert rc == 0 and printed.splitlines().count(line) == 2            # the labelling block and the summary
    assert "main sessions: 7 read" in printed and "  main sessions read: 7; 7 made a tool call that has a result" in printed
    assert _card(out)["counts"][key] == 1 and len(_rows(out / "tool_call_errors.jsonl")) == 28
    assert line in (out / "summary.txt").read_text(encoding="utf-8").splitlines()
    assert f'"{key}": 1' in (out / "summary.json").read_text(encoding="utf-8")
    rc, printed = _main(capsys, "--summary-only", "--out", out)
    assert rc == 0 and printed.splitlines().count(line) == 1

    rc, printed = _main(capsys, "--claude-root", claude, "--out", tmp_path / "limited", "--limit", "2")
    assert rc == 0 and SEVERAL_LOGS not in printed                      # the two files of that id are not both read
