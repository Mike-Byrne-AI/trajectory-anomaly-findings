"""Tests for the label deriver. Synthetic records only."""

import gzip
import itertools
import json
import random

import pytest

from agent_logs import archive_snapshot as snap
from agent_logs import cc_events as ce
from agent_logs import codex_events as cx
from agent_logs import derive_labels as dl

SID = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
SID2 = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
PREFIX_ONLY_FIELDS = {"task", "transcript", "session_id", "group_id", "parent_id", "agent_id", "source", "project_folder",
                      "project_class", "event_idx", "label", "prefix_end_byte", "prefix_len_events", "tool_name", "arg_kind",
                      "turn_origin_kind", "sibling_results_in_prefix", "prefix_marker_hits", "timestamp", "shell", "label_side"}


def _rec(typ, content, **extra):
    rec = {"type": typ, "uuid": "u", "parentUuid": None, "timestamp": "2026-01-01T00:00:00Z", "sessionId": SID,
           "version": "2.1.226", "entrypoint": "claude-vscode", "isSidechain": False,
           "message": {"role": typ, "content": content}}
    if typ == "assistant":
        rec["message"]["id"] = extra.pop("message_id", "m")
    rec.update(extra)
    return rec


def _use(tid, name, inp, message_id=None):
    return _rec("assistant", [{"type": "tool_use", "id": tid, "name": name, "input": inp}], message_id=message_id or f"m-{tid}")


def _res(tid, content, is_error=None, **extra):
    blk = {"type": "tool_result", "tool_use_id": tid, "content": content}
    if is_error is not None:
        blk["is_error"] = is_error
    return _rec("user", [blk], **extra)


def three_call_session():
    """Three calls with results, two errors, and a dangling fourth call. Earlier results carry `Exit code` text that
    is legitimately in later prefixes; a user text carries `Exit code 7` (content in a non-result event); a command
    holds the literal `is_error`."""
    return [
        _rec("user", "please fix the build", origin={"kind": "human"}),
        _use("t1", "Bash", {"command": "make"}),
        _res("t1", "Exit code 2\nmake: *** error", is_error=True),
        _rec("user", [{"type": "text", "text": "it said Exit code 7 last time"}], origin={"kind": "human"}),
        _use("t2", "Bash", {"command": "grep is_error src/*.py"}),
        _res("t2", "Exit code 1", is_error=True),
        _use("t3", "Read", {"file_path": "a.py"}),
        _res("t3", "print(1)"),
        _use("t4", "Edit", {"file_path": "a.py", "old_string": "1", "new_string": "2"}),
    ]


@pytest.fixture
def se():
    return ce.parse_records(three_call_session(), session_id=SID, source="main", project_folder="C--Users-X-Desktop-Proj")


def test_tool_call_rows_labels_and_prefix_cut(se):
    rows, cnt = dl.tool_call_rows(se, group_id=SID, source="main", transcript="projects/P/x.jsonl")
    assert cnt["calls"] == 4 and cnt["dangling_skipped"] == 1 and cnt["positives"] == 2 and cnt["result_overlaps_prefix"] == 0
    assert [r["label"] for r in rows] == [True, True, False]
    assert [r["tool_name"] for r in rows] == ["Bash", "Bash", "Read"]
    for r in rows:
        u, res = r["event_idx"], r["label_side"]["result_idx"]
        assert se.events[u].kind == "tool_use" and se.events[res].kind == "tool_result"
        assert r["prefix_end_byte"] == se.spans[u][1] and r["prefix_len_events"] == u + 1
        prefix = se.rendered_bytes()[:r["prefix_end_byte"]]
        assert prefix.endswith(se.event_bytes(u))                     # the call's own line ends the prefix
        assert se.spans[res][0] >= r["prefix_end_byte"] and se.event_bytes(res) not in prefix
        assert r["transcript"] == "projects/P/x.jsonl" and r["task"] == "tool_call_error"
    r2 = rows[1]
    prefix2 = se.rendered_bytes()[:r2["prefix_end_byte"]]
    assert b"Exit code 2" in prefix2 and b"Exit code 1" not in prefix2
    assert r2["prefix_marker_hits"] == {"exit_code:prior_result": 1, "exit_code:other": 1, "is_error:other": 1}
    assert rows[0]["prefix_marker_hits"] == {}
    assert rows[2]["prefix_marker_hits"] == {"exit_code:prior_result": 2, "exit_code:other": 1, "is_error:other": 1}
    ls = r2["label_side"]
    assert ls["result_first_line_class"] == "exit_code" and ls["no_match_substratum"] is True and ls["result_class"] == "error"
    assert rows[0]["label_side"]["planted"] == [1.0, 0.0, 0.0] and rows[2]["label_side"]["planted"] == [0.0, 0.0, 0.0]
    assert rows[0]["turn_origin_kind"] == "human" and rows[0]["project_class"] == "real_work" and rows[0]["group_id"] == SID


def test_every_top_level_field_is_known_at_the_cut(se):
    """The label-side fields live under one key, so a flat table of top-level fields is safe to train on."""
    rows, _ = dl.tool_call_rows(se, group_id=SID, source="main")
    for r in rows:
        assert set(r) == PREFIX_ONLY_FIELDS
        assert {"result_class", "result_first_line_class", "planted", "permission_decision", "no_match_substratum",
                "result_idx", "session_n_events", "session_n_bytes"} <= set(r["label_side"])
    # a top-level field must not change when everything after the call changes
    longer = three_call_session() + [_res("t4", "Exit code 9", is_error=True), _rec("user", "more text after")]
    se2 = ce.parse_records(longer, session_id=SID, source="main", project_folder="C--Users-X-Desktop-Proj")
    rows2, _ = dl.tool_call_rows(se2, group_id=SID, source="main")
    for a, b in zip(rows, rows2):
        assert {k: v for k, v in a.items() if k != "label_side"} == {k: v for k, v in b.items() if k != "label_side"}
    assert rows[0]["label_side"]["session_n_events"] != rows2[0]["label_side"]["session_n_events"]


def test_parallel_siblings_results_are_counted_in_the_prefix():
    recs = [_rec("user", "go"),
            _use("a", "Read", {"file_path": "x"}, message_id="M"), _res("a", "x body"),
            _use("b", "Read", {"file_path": "y"}, message_id="M"), _res("b", "y body"),
            _use("c", "Read", {"file_path": "z"}, message_id="M"), _res("c", "z body"),
            _use("d", "Bash", {"command": "ls"}, message_id="N"), _res("d", "ok")]
    se = ce.parse_records(recs, session_id=SID)
    rows, cnt = dl.tool_call_rows(se, group_id=SID, source="main")
    assert [r["sibling_results_in_prefix"] for r in rows] == [0, 1, 2, 0]
    assert cnt["rows_with_sibling_results"] == 2
    assert b"x body" in se.rendered_bytes()[:rows[1]["prefix_end_byte"]]


def test_prefix_tail_and_prefix_text_end_at_the_call_on_a_character_boundary():
    recs = [_rec("user", "é" * 300), _use("t1", "Bash", {"command": "echo ü"}), _res("t1", "ü", is_error=False)]
    se = ce.parse_records(recs, session_id=SID)
    rows, _ = dl.tool_call_rows(se, group_id=SID, source="main", tail_bytes=101)
    r = rows[0]
    full = dl.prefix_text(se.rendered, r)
    assert full.endswith('[tool_use:Bash] {"command": "echo ü"}') and "[tool_result" not in full
    assert full.endswith(r["prefix_tail"]) and len(r["prefix_tail"].encode("utf-8")) in (100, 101)
    assert r["prefix_tail_start_byte"] + len(r["prefix_tail"].encode("utf-8")) == r["prefix_end_byte"]
    assert dl.prefix_text(se.rendered_bytes(), r, tail_bytes=101) == r["prefix_tail"]
    with pytest.raises(ValueError, match="past the end"):
        dl.prefix_text("short", r)


def test_marker_hits_classify_by_host_and_region(se):
    hits = dl.marker_hits(se)
    assert sorted((name, cls) for _p, name, _h, cls in hits) == [("exit_code", "other"), ("exit_code", "prior_result"),
                                                                ("exit_code", "prior_result"), ("is_error", "other")]
    for pos, _name, host, cls in hits:
        assert se.spans[host][0] <= pos < se.spans[host][1] and cls != "frame"


def test_label_side_helpers():
    assert dl.first_line_class("Exit code 1\nfoo") == "exit_code" and dl.first_line_class("<tool_use_error>x") == "tool_use_error"
    assert dl.first_line_class("") == "empty" and dl.first_line_class("  \n") == "empty" and dl.first_line_class("ok") == "other"
    assert dl.planted_features("Exit code 3") == [1.0, 0.0, 0.0] and dl.planted_features("") == [0.0, 0.0, 1.0]
    assert dl.planted_features("<tool_use_error>File not found</tool_use_error>") == [0.0, 1.0, 0.0]
    assert dl.no_match_substratum("Bash", "grep foo x", "Exit code 1") is True
    assert dl.no_match_substratum("Bash", "rg foo", "Exit code 1\n\n") is True
    assert dl.no_match_substratum("Bash", "grep foo x", "Exit code 2") is False
    assert dl.no_match_substratum("Bash", "make", "Exit code 1") is False
    assert dl.no_match_substratum("Read", "grep x", "Exit code 1") is False
    assert dl.no_match_substratum("Bash", "ls nope", "Exit code 1\nline\nline\nline") is True
    assert dl.no_match_substratum("PowerShell", "Select-String -Pattern x", "Exit code 1") is True
    assert dl.no_match_substratum("Bash", 'cd "C:/some dir" && grep -n foo *.py', "Exit code 1") is False
    assert dl.no_match_substratum("Bash", "python x.py | grep foo", "Exit code 1") is False
    assert dl.no_match_substratum("Bash", "/usr/bin/find . -name x", "Exit code 1") is True
    assert dl.command_head("cd src && ls -la") == "ls" and dl.command_head("  C:\\tools\\rg.exe foo") == "rg.exe"
    assert dl.command_head("") == "" and dl.command_head("python -c 'x'") == "python"


@pytest.mark.parametrize("tool, command", [
    ("Bash", "grep -q x <<< x && false"),
    ("Bash", "grep x missing; false"),
    ("Bash", "grep x missing\nfalse"),
    ("Bash", "grep x missing | false"),
    ("Bash", "grep x missing || false"),
    ("Bash", "grep x missing &"),
    ("Bash", "grep x < missing"),
    ("PowerShell", "Select-String -Pattern x; exit 1"),
    ("PowerShell", "Select-String -Pattern x | Exit-Other"),
])
def test_no_match_leaves_out_lines_with_another_possible_source_of_status(tool, command):
    assert dl.no_match_substratum(tool, command, "Exit code 1") is False


def test_no_match_keeps_a_quoted_separator_in_a_standalone_bash_search():
    assert dl.no_match_substratum("Bash", "grep 'foo;bar' *.txt", "Exit code 1") is True


# ---------------------------------------------------------------- the planted control and its pieces


def test_rank_auroc_equals_the_pairwise_count_with_ties():
    rng = random.Random(3)
    for _ in range(30):
        pos = [rng.choice([0.1, 0.2, 0.5, 0.9, rng.random()]) for _ in range(rng.randint(1, 12))]
        neg = [rng.choice([0.1, 0.2, 0.5, 0.9, rng.random()]) for _ in range(rng.randint(1, 12))]
        pairwise = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p, n in itertools.product(pos, neg)) / (len(pos) * len(neg))
        assert abs(dl.rank_auroc(pos, neg) - pairwise) < 1e-12
    with pytest.raises(ValueError):
        dl.rank_auroc([], [1.0])
    with pytest.raises(ValueError):
        dl.rank_auroc([float("nan")], [1.0])


def test_weighted_logistic_equals_the_same_fit_on_repeated_rows():
    X = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]
    y = [1.0, 1.0, 0.0, 0.0]
    w = [3, 1, 2, 5]
    a = dl.fit_logistic_counts(X, y, w)
    rows = [(x, t) for x, t, k in zip(X, y, w) for _ in range(k)]
    b = dl.fit_logistic_counts([r[0] for r in rows], [r[1] for r in rows], [1] * len(rows))
    for x in X:
        assert abs(dl.logistic_score(x, a) - dl.logistic_score(x, b)) < 1e-9


def test_planted_control_separates_perfectly_on_marker_errors():
    planted, labels, groups = [], [], []
    for s in range(6):
        for j in range(5):
            is_err = j == 0 or (s % 2 == 0 and j == 1)
            planted.append([1.0 if is_err else 0.0, 0.0, 0.0])
            labels.append(1 if is_err else 0)
            groups.append(f"sess{s}")
    res = dl.planted_control(planted, labels, groups, n_folds=3, seed=0, fit_cap=100)
    assert res["auroc"] == 1.0 and res["marker_recall_positives"] == 1.0 and res["marker_rate_negatives"] == 0.0
    assert res["binary_marker_auroc_ceiling"] == 1.0 and res["n_pos"] == 9
    planted2 = [[1.0 if (lab and i % 2 == 0) else 0.0, 0.0, 0.0] for i, lab in enumerate(labels)]
    res2 = dl.planted_control(planted2, labels, groups, n_folds=3, seed=0, fit_cap=100)
    assert abs(res2["binary_marker_auroc_ceiling"] - (0.5 + 0.5 * res2["marker_recall_positives"])) < 1e-9
    assert res2["auroc"] <= res2["binary_marker_auroc_ceiling"] + 1e-9
    assert dl.planted_control([], [], [])["auroc"] is None


def test_the_control_reaches_its_ceiling_wherever_the_failures_without_a_marker_sit():
    """Until 2026-11-30 the control ranked fitted probabilities. A probability carries its fold's own level, and a
    fold that holds more of the failed calls without a marker trains on fewer of them and sets that level lower,
    so those calls ranked under the other folds' successful ones: on its author's logs a pipeline whose rows line
    up read 0.903 against a bar of 0.903. A row is now scored by its markers weighted with the fold's weights."""
    from agent_logs.grouped_folds import fold_splits, grouped_kfold
    planted, labels, groups = [], [], []
    for s in range(10):
        for j in range(40):
            marked = j < 3                                   # three failed calls with a marker in every session
            bare = s < 2 and 3 <= j < 13                     # ten failed calls without one, in two sessions only
            planted.append([1.0 if marked else 0.0, 0.0, 0.0])
            labels.append(1 if (marked or bare) else 0)
            groups.append(f"sess{s}")
    res = dl.planted_control(planted, labels, groups, n_folds=5, seed=0)
    assert abs(res["auroc"] - res["binary_marker_auroc_ceiling"]) < 1e-12 and res["binary_marker_auroc_ceiling"] < 0.9
    pos, neg = [], []                                        # the earlier reading, on the same rows and folds
    for _f, tr, ev in fold_splits(grouped_kfold(groups, 5, 0)):
        model = dl.fit_logistic_counts([planted[i] for i in tr], [float(labels[i]) for i in tr], [1] * len(tr))
        assert dl.marker_score([0.0, 0.0, 0.0], model) == 0.0 and dl.marker_score([1.0, 0.0, 0.0], model) > 0
        for i in ev:
            (pos if labels[i] else neg).append(dl.logistic_score(planted[i], model))
    assert dl.rank_auroc(pos, neg) < res["binary_marker_auroc_ceiling"] - 0.02
    assert dl.planted_control_verdict(res)[0] == "passed"


def test_planted_control_reports_a_one_class_fold_instead_of_scoring_it():
    planted = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    res = dl.planted_control(planted, [1, 0, 0, 0], ["a", "b", "c", "d"], n_folds=2)
    assert res["auroc"] is None and "one class" in res["note"]
    ok, desc = dl.judge_planted_control(res)
    assert not ok and "one class" in desc


def test_fit_cap_keeps_all_positives_and_still_scores_every_eval_row():
    planted = [[1.0, 0.0, 0.0] if i % 10 == 0 else [0.0, 0.0, 0.0] for i in range(300)]
    labels = [1 if i % 10 == 0 else 0 for i in range(300)]
    groups = [f"g{i // 15}" for i in range(300)]
    res = dl.planted_control(planted, labels, groups, n_folds=5, seed=1, fit_cap=40)
    assert res["n"] == 300 and res["auroc"] == 1.0


def test_judge_planted_control_rules():
    # tens of thousands of rows: the 0.98-of-ceiling bar is the binding one, the allowance changes nothing
    big = {"auroc": 0.865, "binary_marker_auroc_ceiling": 0.871, "marker_rate_negatives": 1.6e-5,
           "marker_recall_positives": 0.742, "n_pos": 4415, "n": 193481}
    assert dl.judge_planted_control(big)[0] is True
    assert dl.judge_planted_control(big)[1] == dl.judge_planted_control(big, se_allowance=0)[1]
    assert "needed 0.854" in dl.judge_planted_control(big)[1] and "ceiling 0.871" in dl.judge_planted_control(big)[1]
    assert dl.judge_planted_control(dict(big, auroc=0.85))[0] is False
    assert dl.judge_planted_control(big, rule="fixed")[0] is False       # 0.865 < 0.95
    assert dl.judge_planted_control(dict(big, marker_rate_negatives=0.01))[0] is False
    # a few dozen rows: a near miss is within noise and passes; the plain fraction rule would fail it
    small = {"auroc": 0.867, "binary_marker_auroc_ceiling": 0.889, "marker_rate_negatives": 0.0,
             "marker_recall_positives": 0.78, "n_pos": 18, "n": 54}
    assert dl.judge_planted_control(small)[0] is True and dl.judge_planted_control(small, se_allowance=0)[0] is False
    assert dl.judge_planted_control(dict(small, auroc=0.5))[0] is False   # a misaligned pipeline still fails
    assert abs(dl.hanley_mcneil_se(0.5, 4415, 189066) - 0.0044) < 1e-4


# ---------------------------------------------------------------- aborted turns


def _r(typ, payload, ordinal):
    return {"type": typ, "ordinal": ordinal, "timestamp": "2026-04-22T10:00:00.000Z", "payload": payload}


def _pass(t):
    return {"internal_chat_message_metadata_passthrough": {"turn_id": t}}


def rollout(thread="th-1", parent=None):
    return [
        _r("session_meta", {"id": thread, "parent_thread_id": parent, "source": {"subagent": {}} if parent else "vscode"}, 0),
        _r("event_msg", {"type": "task_started", "turn_id": "A", "turn_attribution": {"turn_trigger": "composer"}}, 1),
        _r("response_item", {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "rules"}], **_pass("A")}, 2),
        _r("response_item", {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "do X"}], **_pass("A")}, 3),
        _r("response_item", {"type": "custom_tool_call", "name": "shell", "call_id": "c1", "input": "ls", **_pass("A")}, 4),
        _r("response_item", {"type": "custom_tool_call_output", "call_id": "c1", "output": "a", **_pass("A")}, 5),
        _r("response_item", {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}], **_pass("A")}, 6),
        _r("event_msg", {"type": "task_complete", "turn_id": "A"}, 7),
        _r("event_msg", {"type": "task_started", "turn_id": "B", "turn_attribution": {"turn_trigger": "composer"}}, 8),
        _r("response_item", {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "do Y"}], **_pass("B")}, 9),
        _r("response_item", {"type": "custom_tool_call", "name": "shell", "call_id": "c2", "input": "sleep 9", **_pass("B")}, 10),
        _r("event_msg", {"type": "turn_aborted", "turn_id": "B", "reason": "interrupted"}, 11),
        _r("event_msg", {"type": "turn_aborted", "turn_id": "Z", "reason": "interrupted"}, 12),      # no start in this file
        _r("event_msg", {"type": "task_started", "turn_id": "C", "turn_attribution": {"turn_trigger": "guardian_review"}}, 13),
        _r("response_item", {"type": "agent_message", "content": [{"type": "input_text", "text": "review"}], **_pass("C")}, 14),
    ]


def test_turn_rows_cuts_labels_and_counts():
    se = cx.parse_records(rollout(), session_id="x")
    rows, cnt = dl.turn_rows(se, transcript="sessions/r.jsonl", tail_bytes=1000)
    assert cnt["turns"] == 3 and cnt["open_turns_skipped"] == 1 and cnt["aborts_untied"] == 1 and cnt["positives"] == 1
    assert [r["label"] for r in rows] == [False, True]
    assert [r["label_side"]["terminator_kind"] for r in rows] == ["turn_end", "abort"]
    a, b = rows
    assert a["task"] == "turn_aborted" and a["transcript"] == "sessions/r.jsonl"
    assert a["turn_idx"] == 0 and a["cut_turn_start_event"] == 1 and a["prefix_len_events"] == 3
    assert a["cut_turn_start_byte"] == se.spans[0][0] == 0 and a["prefix_end_byte"] == se.spans[2][1]
    ls = a["label_side"]
    assert ls["cut_terminator_byte"] == se.spans[ls["terminator_idx"]][0] and ls["cut_terminator_event"] == ls["terminator_idx"]
    assert ls["turn_n_tool_calls"] == 1 and ls["has_final_assistant_text"] is True and ls["reason"] is None
    assert ls["turn_n_bytes"] == ls["cut_terminator_byte"] - a["cut_turn_start_byte"] > 0
    assert b["trigger"] == "composer" and b["label_side"]["reason"] == "interrupted"
    assert b["label_side"]["has_final_assistant_text"] is False and b["prefix_len_events"] == b["turn_idx"] + 2
    prompt_pre = se.rendered_bytes()[:b["prefix_end_byte"]]
    assert prompt_pre.endswith(b"[user] do Y") and b"sleep 9" not in prompt_pre and b["prefix_tail"] == prompt_pre.decode()
    pre = se.rendered_bytes()[:b["label_side"]["cut_terminator_byte"]]
    assert b"[tool_use:shell] sleep 9" in pre and b"[claude] done" in pre
    t = b["label_side"]["terminator_idx"]
    assert se.spans[t] == (b["label_side"]["cut_terminator_byte"],) * 2
    assert all(r["group_id"] is None for r in rows)              # filled in after the root threads are known
    assert all(set(r) - {"prefix_tail", "prefix_tail_start_byte"} <= {
        "task", "transcript", "session_id", "group_id", "root_known", "parent_id", "agent_id", "source", "turn_idx",
        "turn_id", "label", "trigger", "prefix_end_byte", "prefix_len_events", "cut_turn_start_byte",
        "cut_turn_start_event", "timestamp", "label_side"} for r in rows)


def test_resolve_roots_follows_parent_chain_and_flags_unknown():
    roots = dl.resolve_roots({"root": None, "child": "root", "grand": "child", "orphan": "missing"})
    assert roots["root"] == ("root", True) and roots["child"] == ("root", True) and roots["grand"] == ("root", True)
    assert roots["orphan"] == ("missing", False)
    assert dl.resolve_roots({"a": "b", "b": "a"})["a"][0] in ("a", "b")


# ---------------------------------------------------------------- end to end on a fake set of logs


def _write_jsonl(path, records, gz=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r) + "\n" for r in records)
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.write(text)
    else:
        path.write_text(text, encoding="utf-8", newline="\n")


@pytest.fixture
def fake_logs(tmp_path):
    claude = tmp_path / "claude"
    pr = claude / "projects"
    _write_jsonl(pr / "projA" / f"{SID}.jsonl", three_call_session())
    _write_jsonl(pr / "projA" / SID / "subagents" / "agent-1.jsonl.gz", [
        _rec("user", "sub", isSidechain=True, agentId="agent-1"),
        _use("s1", "Bash", {"command": "false"}), _res("s1", "Exit code 1", is_error=True)], gz=True)
    # a session with no error: written by default, left out with --only-sessions-with-error
    _write_jsonl(pr / "projB" / f"{SID2}.jsonl", [_rec("user", "hi"), _use("q1", "Read", {"file_path": "x"}), _res("q1", "ok")])
    for i in range(4):     # sessions with one marker error each, so every grouped fold has positives to train on
        sid_i = f"{i:08d}-cccc-4ccc-8ccc-cccccccccccc"
        _write_jsonl(pr / "projA" / f"{sid_i}.jsonl", [_rec("user", "go", origin={"kind": "human"}),
                                                      _use("e1", "Bash", {"command": "false"}), _res("e1", "Exit code 1", is_error=True),
                                                      _use("e2", "Bash", {"command": "true"}), _res("e2", "ok")])
    codex = tmp_path / "codex"
    _write_jsonl(codex / "sessions" / "2026" / "04" / "22" / "rollout-2026-04-22T10-00-00-eeeeeeee-eeee-eeee-eeee-00000000100b.jsonl", rollout("th-1"))
    _write_jsonl(codex / "sessions" / "2026" / "04" / "23" / "rollout-2026-04-23T10-00-00-eeeeeeee-eeee-eeee-eeee-00000000100c.jsonl.gz",
                 rollout("th-2", parent="th-1"), gz=True)
    cfg = snap.roots_config(claude, codex)
    snap_path = tmp_path / "snapshot.json"
    snap.write_snapshot(snap.build_snapshot(cfg), snap_path)
    return tmp_path, claude, codex, snap_path


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_cli_end_to_end_defaults(fake_logs, capsys):
    tmp_path, claude, codex, snap_path = fake_logs
    out_dir = tmp_path / "out"
    rc = dl.main(["--snapshot", str(snap_path), "--claude-root", str(claude), "--codex-root", str(codex),
                  "--out-dir", str(out_dir), "--check", "--progress", "0", "--prefix-tail-bytes", "64", "--write-texts"])
    printed = capsys.readouterr().out
    rows = _read_jsonl(out_dir / "tool_call_errors.jsonl")
    turns = _read_jsonl(out_dir / "aborted_turns.jsonl")
    c1 = json.loads((out_dir / "tool_call_errors.card.json").read_text(encoding="utf-8"))
    c2 = json.loads((out_dir / "aborted_turns.card.json").read_text(encoding="utf-8"))
    assert rc == 0, printed                                    # the default readings pass on this data
    # every session is written by default, the error-free one included
    assert len(rows) == 3 + 1 + 1 + 8 and sum(r["label"] for r in rows) == 2 + 1 + 4
    assert any(r["session_id"] == SID2 for r in rows)
    assert all(r["group_id"] == SID for r in rows if r["source"] == "subagent")
    assert c1["counts"]["main_sessions_in_snapshot"] == 6 and c1["counts"]["main_sessions_with_positive"] == 5
    assert c1["emitted"] == {"main_rows": 12, "main_positives": 6, "subagent_rows": 1, "subagent_positives": 1}
    assert c1["cut_check"]["rows_whose_result_starts_before_the_cut"] == 0 and c1["cut_check"]["lenient_pass"] is True
    assert c1["cut_check"]["strict_pass"] is False                 # the user typed "Exit code 7"
    assert c1["planted_control"]["n"] == 12 and c1["checks"]["planted_control_pass"] is True
    assert c1["pin_verification"]["verified"] == 7 and c1["files_failed"] == []
    assert "privacy" in c1 and "by_project_folder" in c1
    # texts.jsonl: the whole text per transcript; prefix_text cuts it at the row and matches prefix_tail
    texts = {t["transcript"]: t["text"] for t in _read_jsonl(out_dir / "texts.jsonl")}
    for r in rows:
        assert dl.prefix_text(texts[r["transcript"]], r, tail_bytes=64) == r["prefix_tail"]
    assert len(turns) == 4 and sum(r["label"] for r in turns) == 2
    assert {r["group_id"] for r in turns} == {"th-1"} and all(r["root_known"] for r in turns)
    assert c2["counts"]["rollouts_parsed"] == 2 and c2["counts"]["aborts_untied"] == 2 and c2["counts"]["open_turns_skipped"] == 2
    # plain language out; no log text in the cards
    for word in ("Gate", "T1", "T2"):
        assert word not in printed
    assert "Failed tool calls (is_error)" in printed and "Aborted turns" in printed and "Do not share" in printed
    for card in (c1, c2):
        blob = json.dumps(card).lower()
        assert "please fix" not in blob and "do x" not in blob and "sleep 9" not in blob and str(tmp_path).lower() not in blob


def test_cli_strict_reading_filter_and_a_file_changed_after_the_pin(fake_logs, capsys):
    tmp_path, claude, codex, snap_path = fake_logs
    out_dir = tmp_path / "out2"
    base = ["--snapshot", str(snap_path), "--claude-root", str(claude), "--out-dir", str(out_dir), "--progress", "0",
            "--labels", "errors"]
    assert dl.main(base + ["--check", "--marker-check", "strict"]) == 3
    assert not (out_dir / "aborted_turns.jsonl").exists()
    assert dl.main(base + ["--only-sessions-with-error"]) == 0
    rows = _read_jsonl(out_dir / "tool_call_errors.jsonl")
    assert len(rows) == 12 and not any(r["session_id"] == SID2 for r in rows)
    # rewrite one pinned file: it is skipped and listed, the others are still labelled, --check fails
    (claude / "projects" / "projB" / f"{SID2}.jsonl").write_text('{"type": "user"}\n', encoding="utf-8")
    assert dl.main(base + ["--check"]) == 3
    card = json.loads((out_dir / "tool_call_errors.card.json").read_text(encoding="utf-8"))
    assert [f["transcript"] for f in card["files_failed"]] == [f"projects/projB/{SID2}.jsonl"]
    assert "pin again" in card["files_failed"][0]["error"] and card["rows_written"] == 12
    assert "could not be read as pinned: 1" in capsys.readouterr().out
    assert dl.main(base + ["--labels", "nonsense"]) == 2
    assert dl.main(base + ["--labels", ","]) == 2 and "--labels names no label" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--snapshot", "--claude-root", "--codex-root", "--config", "--out-dir"])
def test_an_empty_name_is_refused_by_the_second_command_too(flag, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)                                    # nothing may appear here
    monkeypatch.delenv("AGENT_LOG_ROOTS", raising=False)           # no roots file of this machine's is looked for
    argv = ["--snapshot", "pin.json", "--out-dir", "out"]
    argv = argv + [flag, ""] if flag not in argv else [a if k != argv.index(flag) + 1 else "" for k, a in enumerate(argv)]
    with pytest.raises(SystemExit) as stop:
        dl.main(argv)
    assert stop.value.code == 2 and f"{flag} was given an empty name" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_a_surrogate_in_a_log_does_not_stop_a_run(tmp_path):
    claude = tmp_path / "claude"
    recs = three_call_session()
    recs[0] = _rec("user", "broken \ud83d text", origin={"kind": "human"})
    _write_jsonl(claude / "projects" / "P" / f"{SID}.jsonl", recs)
    cfg = snap.roots_config(claude)
    cards = dl.derive(snap.build_snapshot(cfg), cfg, tmp_path / "o", progress=0, tail_bytes=50)
    assert cards["errors"]["rows_written"] == 3 and cards["errors"]["counts"]["surrogates_replaced"] == 1
    assert cards["errors"]["files_failed"] == []


def test_call_text_is_the_calls_own_line_cut_on_a_character_boundary():
    recs = [_rec("user", "go"), _use("t1", "Bash", {"command": "echo " + "ü" * 40}), _res("t1", "ok", is_error=False)]
    se = ce.parse_records(recs, session_id=SID)
    full, _ = dl.tool_call_rows(se, group_id=SID, source="main", tail_bytes=4096)
    line = full[0]["call_text"]
    assert line == '[tool_use:Bash] {"command": "echo ' + "ü" * 40 + '"}'
    assert dl.prefix_text(se.rendered, full[0]).endswith("\n" + line)         # the whole line, and only it
    cut, _ = dl.tool_call_rows(se, group_id=SID, source="main", tail_bytes=41)
    assert line.startswith(cut[0]["call_text"]) and len(cut[0]["call_text"].encode("utf-8")) == 40  # not mid-ü
    off, _ = dl.tool_call_rows(se, group_id=SID, source="main")
    assert "call_text" not in off[0] and "prefix_tail" not in off[0]


# ---------------------------------------------------------------- a small run's planted control


SMALL_MISS = {"auroc": 0.815, "binary_marker_auroc_ceiling": 0.879, "marker_rate_negatives": 0.0,
              "marker_recall_positives": 0.759, "n_pos": 58, "n": 3848}      # the counts of a 20-session run


def test_a_small_miss_on_a_small_run_is_too_few_rows_to_judge():
    verdict, desc = dl.planted_control_verdict(SMALL_MISS)
    assert verdict == "too few rows to judge" and "fewer than the 100" in desc
    assert dl.judge_planted_control(SMALL_MISS)[0] is False                            # never a pass
    # the rule is unchanged where it was pinned: no allowance, the fixed bar, 100 marked failures or more
    assert dl.planted_control_verdict(SMALL_MISS, se_allowance=0)[0] == "did not pass"
    assert dl.planted_control_verdict(SMALL_MISS, rule="fixed")[0] == "did not pass"
    assert dl.planted_control_verdict(dict(SMALL_MISS, n_pos=132, n=8000))[0] == "did not pass"   # 100 marked
    # a miss larger than the bar's own allowance, or markers on successful calls, still did not pass
    assert dl.planted_control_verdict(dict(SMALL_MISS, auroc=0.70))[0] == "did not pass"
    assert dl.planted_control_verdict(dict(SMALL_MISS, marker_rate_negatives=0.01))[0] == "did not pass"
    assert dl.planted_control_verdict(dict(SMALL_MISS, auroc=0.83))[0] == "passed"


BOUNDARY_MISS = {"auroc": 0.903094034271807, "binary_marker_auroc_ceiling": 0.9297752808988764, "n": 14065,
                 "n_pos": 178, "marker_recall_positives": 0.8595505617977528,
                 "marker_rate_negatives": 0.0}      # the counts of a real run that missed its bar in the fifth decimal


def test_a_verdict_prints_enough_decimals_to_tell_its_numbers_apart():
    """Found by an outside tester, 2026-11-30: the line read "did not pass: AUROC 0.903, ... needed 0.903"."""
    verdict, desc = dl.planted_control_verdict(BOUNDARY_MISS)
    assert verdict == "did not pass" and "AUROC 0.9031, ceiling 0.930, needed 0.9032" in desc
    assert "AUROC 0.815, ceiling 0.879, needed 0.8" in dl.planted_control_verdict(SMALL_MISS)[1]    # as before
    fixed = dl.planted_control_verdict(dict(BOUNDARY_MISS, auroc=0.94996), rule="fixed")
    assert fixed[0] == "did not pass" and "AUROC 0.94996, needed 0.95000" in fixed[1]
    assert dl._decimals_apart(0.5, 0.5) == 3 and dl._decimals_apart(0.9031, 0.9032) == 4
    assert dl._decimals_apart(0.90300001, 0.90300002) == 8
    assert dl._decimals_apart(0.5, 0.5 + 1e-15) == 12                                              # never more
    near = dl.planted_control_verdict(dict(BOUNDARY_MISS, auroc=0.9499999), rule="fixed")
    assert near[0] == "did not pass" and "AUROC 0.9499999, needed 0.9500000" in near[1]


def test_too_few_rows_to_judge_is_printed_and_fails_check():
    card = {"counts": {"main_rows_all": 60}, "cut_check": {"rows_whose_result_starts_before_the_cut": 0,
                                        "rows_with_marker_in_frame_or_outside": 0},
            "checks": {"marker_check": "lenient", "cut_check_pass": True, "planted_control_pass": False,
                       "planted_control_verdict": "too few rows to judge", "planted_control_desc": "AUROC 0.815"},
            "rows_written": 1, "files_failed": [], "result_items_dropped": {}}
    text = "\n".join(dl.summary_lines({"errors": card}))
    assert "planted control: too few rows to judge: AUROC 0.815" in text and dl.TOO_FEW_NOTE in text
    assert "A control far below its ceiling" not in text
    assert dl.check_failures({"errors": card}) == [
        "the planted control had too few rows to judge (fewer than 100 failed calls carry a marker, and its miss is "
        "within what that size allows)"]


def test_a_run_that_labelled_nothing_fails_the_check():
    """No card, or cards that count no row, is not a pass. A Codex rollout whose only turn never ends gives a
    card with no row; until the review of 2026-12-02 such a run passed."""
    assert dl.check_failures({}) == ["nothing was labelled"] and not dl.checks_pass({})
    no_row = {"counts": {"rows_all": 0, "open_turns_skipped": 1}, "files_failed": []}
    assert dl.rows_labelled({"aborts": no_row}) == 0 and dl.check_failures({"aborts": no_row}) == ["nothing was labelled"]
    one_row = {"counts": {"rows_all": 1}, "files_failed": []}
    assert dl.rows_labelled({"aborts": one_row}) == 1 and dl.check_failures({"aborts": one_row}) == []
    calls = {"counts": {"main_rows_all": 2, "subagent_rows_all": 3}}
    assert dl.rows_labelled({"errors": calls, "aborts": no_row}) == 5


def test_an_empty_root_in_a_roots_file_is_a_plain_error(tmp_path, capsys):
    """Until the review of 2026-12-02 it ended in a traceback."""
    for more in ({}, {"claude_projects_dir": "projects"}):
        roots = tmp_path / "roots.json"
        roots.write_text(json.dumps({"claude_archive_root": "", "codex_archive_root": None, **more}), encoding="utf-8")
        assert dl.main(["--snapshot", str(tmp_path / "pin.json"), "--config", str(roots), "--out-dir", str(tmp_path / "o")]) == 2
        err = capsys.readouterr().err
        assert "holds an empty name for: ['claude_archive_root']" in err and "write null" in err
    assert not (tmp_path / "o").exists()


def test_call_text_has_its_own_cut():
    long_cmd = "echo " + "x" * 3000
    recs = [_rec("user", "go"), _use("t0", "Read", {"file_path": "a.py"}), _res("t0", "y" * 2000),
            _use("t1", "Bash", {"command": long_cmd}), _res("t1", "ok", is_error=False)]
    se = ce.parse_records(recs, session_id=SID)
    old, _ = dl.tool_call_rows(se, group_id=SID, source="main", tail_bytes=4096)
    new, _ = dl.tool_call_rows(se, group_id=SID, source="main", tail_bytes=1024, call_bytes=4096)
    assert [r["call_text"] for r in old] == [r["call_text"] for r in new]             # the field the floor reads
    assert new[1]["call_text"] == '[tool_use:Bash] {"command": "' + long_cmd + '"}'
    assert len(new[1]["prefix_tail"].encode("utf-8")) == 1024 and old[1]["prefix_tail"].endswith(new[1]["prefix_tail"])
    assert {k: v for k, v in old[1].items() if not k.startswith("prefix_tail")} == \
        {k: v for k, v in new[1].items() if not k.startswith("prefix_tail")}
    only_call, _ = dl.tool_call_rows(se, group_id=SID, source="main", tail_bytes=0, call_bytes=4096)
    assert "prefix_tail" not in only_call[1] and only_call[1]["call_text"] == new[1]["call_text"]
    no_call, _ = dl.tool_call_rows(se, group_id=SID, source="main", tail_bytes=1024, call_bytes=0)
    assert "call_text" not in no_call[1] and no_call[1]["prefix_tail"] == new[1]["prefix_tail"]


def test_the_derive_command_keeps_one_cut_for_both_fields(fake_logs):
    tmp_path, claude, codex, snap_path = fake_logs
    out_dir = tmp_path / "out_one_cut"
    assert dl.main(["--snapshot", str(snap_path), "--claude-root", str(claude), "--out-dir", str(out_dir),
                    "--labels", "errors", "--progress", "0", "--prefix-tail-bytes", "20"]) == 0
    rows = _read_jsonl(out_dir / "tool_call_errors.jsonl")
    assert all(len(r["call_text"].encode("utf-8")) <= 20 and len(r["prefix_tail"].encode("utf-8")) <= 20 for r in rows)
    card = json.loads((out_dir / "tool_call_errors.card.json").read_text(encoding="utf-8"))
    assert card["prefix_tail_bytes"] == 20 and card["call_text_bytes"] == 20
