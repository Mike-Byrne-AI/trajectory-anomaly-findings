"""lexical_floor/ctb_adapter.py on small fixture archives (one per scaffold): step counts under each scaffold's rule,
observation attachment, the rendered frame, byte spans and cuts, the refusal to read label members, and the data folder."""
import io
import json
import tarfile

import pytest

from lexical_floor import ctb_adapter as ca


def _tar_zst(tmp_path, files, out_name="a.tar.zst"):
    zstd = pytest.importorskip("zstandard")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, content in files.items():
            data = content.encode("utf-8")
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    p = tmp_path / out_name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(zstd.ZstdCompressor().compress(buf.getvalue()))
    return p


def test_miniswe_rule_counts_bash_assistant_messages(tmp_path):
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "TASK: fix it"},
            {"role": "assistant", "content": "THOUGHT: look\n```bash\nls -la\n```"},
            {"role": "user", "content": "<returncode>0</returncode>\n<output>a b</output>"},
            {"role": "assistant", "content": "no command here"},                                   # not a step
            {"role": "assistant", "content": "```bash\ngrep -rn foo .\n```"},
            {"role": "user", "content": "<returncode>1</returncode>\n<output></output>"}]
    p = _tar_zst(tmp_path, {"x/clap.traj.json": json.dumps({"messages": msgs}), "x/report.json": "{}"})
    res = ca.parse_artifact(p, "mini-SWE-agent")
    assert res["status"] == "ok" and [s["step_id"] for s in res["steps"]] == [1, 2]
    assert res["task"] == "TASK: fix it"
    assert res["steps"][0]["kind"] == "view" and "<returncode>0" in res["steps"][0]["observation"]
    assert res["steps"][1]["kind"] == "search" and "<returncode>1" in res["steps"][1]["observation"]


def test_sweagent_rule_one_step_per_trajectory_entry(tmp_path):
    traj = {"trajectory": [{"action": "open a.py\n", "observation": "file", "thought": "T1"},
                           {"action": "edit 1:2\nx\nend_of_edit\n", "observation": "edited", "thought": "T2"},
                           {"action": "submit\n", "observation": "", "thought": ""}],
            "history": [{"role": "system", "content": "s"}, {"role": "user", "content": "the issue"}]}
    p = _tar_zst(tmp_path, {"x/clap.traj": json.dumps(traj), "x/clap.patch": ""})
    res = ca.parse_artifact(p, "SWE-agent")
    assert res["status"] == "ok" and len(res["steps"]) == 3 and res["task"] == "the issue"
    assert [s["kind"] for s in res["steps"]] == ["view", "edit", "submit"]
    assert res["steps"][0]["action"].startswith("T1\n")


def test_openhands_rule_unions_tool_calls_with_responses(tmp_path):
    def call(msgs):
        return json.dumps({"messages": msgs, "response": {}})
    tc = lambda i, fn, args: {"id": f"c{i}", "type": "function", "function": {"name": fn, "arguments": json.dumps(args)}}
    m1 = [{"role": "system", "content": "s"}, {"role": "user", "content": [{"type": "text", "text": "fix the repo"}]},
          {"role": "assistant", "content": [], "tool_calls": [tc(1, "execute_bash", {"command": "ls"})]},
          {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "a.py"}]}]
    m2 = m1 + [{"role": "assistant", "content": [], "tool_calls": [tc(2, "str_replace_editor", {"command": "view", "path": "a.py"})]},
               {"role": "tool", "tool_call_id": "c2", "content": [{"type": "text", "text": "def a(): pass"}]}]
    # the final call: a condensed history (the first exchange dropped) + a finish call with NO response
    m3 = m2[:2] + m2[4:] + [{"role": "assistant", "content": [], "tool_calls": [tc(3, "finish", {"message": "done"})]}]
    p = _tar_zst(tmp_path, {"x/gpt-5-100.5.json": call(m1), "x/gpt-5-200.5.json": call(m2), "x/gpt-5-300.5.json": call(m3),
                            "x/openhands_output.json": "{}"})
    res = ca.parse_artifact(p, "OpenHands")
    assert res["status"] == "ok" and len(res["steps"]) == 2 and res["task"] == "fix the repo"
    assert [s["tool"] for s in res["steps"]] == ["execute_bash", "str_replace_editor"]
    assert [s["kind"] for s in res["steps"]] == ["view", "view"] and res["steps"][1]["observation"] == "def a(): pass"


def test_terminus2_rule_one_step_per_command_object(tmp_path):
    files = {
        "t/agent-logs/episode-0/prompt.txt": "You are an AI assistant... Task: build it\n",
        "t/agent-logs/episode-0/response.txt": "Some text before the JSON\n" + json.dumps({"analysis": "a", "plan": "p", "commands": [
            {"keystrokes": "ls -la\n", "duration": 0.1}, {"keystrokes": "cd app\n", "duration": 0.1}]}),
        "t/agent-logs/episode-1/prompt.txt": "Previous response had warnings...\n\nNew Terminal Output:\nroot@x:/app# ls -la\ntotal 8\n",
        "t/agent-logs/episode-1/response.txt": json.dumps({"analysis": "done", "plan": "", "commands": [{"keystrokes": "cat f\n", "duration": 0.1}],
                                                           "task_complete": True}),
        "t/agent-logs/episode-2/prompt.txt": "Are you sure?\n\nNew Terminal Output:\nroot@x:/app# cat f\nhello\n",
        "t/agent-logs/episode-2/response.txt": json.dumps({"analysis": "yes", "plan": "", "commands": [], "task_complete": True}),
        "t/commands.txt": "['clear', 'Enter']\n", "t/results.json": "{}",
    }
    p = _tar_zst(tmp_path, files)
    res = ca.parse_artifact(p, "Terminus2")
    assert res["status"] == "ok" and len(res["steps"]) == 3
    assert [s["batch"] for s in res["steps"]] == [0, 0, 1]
    assert res["steps"][0]["observation"] is None                                   # not the last of its batch
    assert res["steps"][1]["observation"].startswith("root@x:/app# ls -la")          # the batch's observation on its last command
    assert res["steps"][2]["observation"].startswith("root@x:/app# cat f")
    assert res["task"].startswith("You are an AI assistant")


def test_render_frame_spans_and_cuts():
    steps = [{"step_id": 1, "kind": "view", "action": "ls -la", "observation": "a.py\nb.py"},
             {"step_id": 2, "kind": "edit", "action": "sed -i s/a/b/ a.py", "observation": None}]
    text, spans = ca.render("fix the thing", steps)
    b = text.encode("utf-8")
    for lit in ("[user]", "[claude]", "[tool_use:", "[tool_result:"):
        assert lit not in text                                     # never the frame the record's language models trained on
    assert text.startswith("<<TASK>>\nfix the thing\n<<STEP 1>>\n<<ACTION kind=view>>\nls -la\n<<OBSERVATION>>\na.py\nb.py\n<<STEP 2>>")
    s1, s2 = spans
    assert b[s1["action_start"]:s1["action_end"]].decode() == "ls -la\n"
    assert b[s1["obs_start"]:s1["obs_end"]].decode() == "a.py\nb.py\n"
    assert s1["cut_prospective"] == s1["action_end"] < s1["obs_start"]               # the observation is never in the prefix
    assert s1["cut_retrospective"] == s1["obs_end"]
    assert s2["obs_start"] is None and s2["cut_retrospective"] == s2["cut_prospective"] == s2["action_end"]
    assert b[: s2["action_start"]].decode().endswith("<<STEP 2>>\n<<ACTION kind=edit>>\n")
    assert s2["action_end"] == len(b)


def test_forbidden_members_are_never_read(tmp_path):
    files = {"x/clap.traj": json.dumps({"trajectory": [{"action": "ls\n", "observation": "o"}], "history": []}),
             "x/step_annotations.json": "{\"incorrect_step_ids\": [1]}"}
    p = _tar_zst(tmp_path, files)
    res = ca.parse_artifact(p, "SWE-agent")
    assert res["forbidden_present"] == ["x/step_annotations.json"] and "x/step_annotations.json" not in res["read"]
    art = ca.Artifact(p)
    with pytest.raises(PermissionError):
        art.read("x/step_annotations.json")


def test_classify_command_taxonomy():
    assert ca.classify_command("grep -rn foo src") == "search"
    assert ca.classify_command("cat a.py") == "view"
    assert ca.classify_command("sed -i 's/a/b/' a.py") == "edit"
    assert ca.classify_command("cat > f.txt << 'EOF'\nx\nEOF") == "edit"
    assert ca.classify_command("python -m pytest -q") == "shell"
    assert ca.classify_command("submit") == "submit"
    assert ca.classify_command("") == "other"
    assert ca.classify_openhands("str_replace_editor", {"command": "view"}) == "view"
    assert ca.classify_openhands("str_replace_editor", {"command": "str_replace"}) == "edit"
    assert ca.classify_openhands("think", {}) == "think" and ca.classify_openhands("finish", {}) == "submit"
    assert ca.classify_openhands("execute_bash", {"command": "grep x y"}) == "search"


def test_openhands_event_stream_rule_counts_caused_observations(tmp_path):
    base = "o/sessions/sessions/abc/events/"
    ev = {
        0: {"id": 0, "action": "system", "source": "agent", "args": {"content": "sys"}},
        1: {"id": 1, "action": "message", "source": "user", "args": {"content": "solve the task"}},
        2: {"id": 2, "action": "run", "source": "agent", "args": {"command": "ls -la"}},
        3: {"id": 3, "observation": "run", "cause": 2, "content": "total 8"},
        4: {"id": 4, "action": "edit", "source": "agent", "args": {"command": "str_replace", "path": "a.py", "old_str": "x", "new_str": "y"}},
        5: {"id": 5, "observation": "edit", "cause": 4, "content": "edited"},
        6: {"id": 6, "action": "think", "source": "agent", "args": {"thought": "hmm"}},
        7: {"id": 7, "observation": "think", "cause": 6, "content": "Your thought has been logged."},
        8: {"id": 8, "action": "finish", "source": "agent", "args": {"message": "done"}},     # no caused observation -> not a step
    }
    files = {f"{base}{i}.json": json.dumps(e) for i, e in ev.items()}
    files["o/sessions/sessions/abc/event_cache/0-25.json"] = json.dumps(list(ev.values()))
    p = _tar_zst(tmp_path, files)
    res = ca.parse_artifact(p, "OpenHands")
    assert res["status"] == "ok" and len(res["steps"]) == 3 and res["task"] == "solve the task"
    assert [s["tool"] for s in res["steps"]] == ["run", "edit", "think"]
    assert [s["kind"] for s in res["steps"]] == ["view", "edit", "think"]
    assert res["steps"][0]["action"] == "run: ls -la" and res["steps"][0]["observation"] == "total 8"
    assert "o/sessions/sessions/abc/event_cache/0-25.json" not in res["read"]       # the cache shards are never needed


def _sweagent_archive(path, actions):
    traj = {"trajectory": [{"action": a, "observation": "line one\nline two", "thought": ""} for a in actions],
            "history": [{"role": "user", "content": "fix the bug"}]}
    return _tar_zst(path.parent, {"x/clap.traj": json.dumps(traj)}, out_name=path.name)


def test_render_all_reads_and_writes_inside_the_data_dir_with_lf_bytes(tmp_path):
    pd = pytest.importorskip("pandas")
    data = tmp_path / "somewhere else"
    _sweagent_archive(data / "bench_artifacts" / "full" / "t1.tar.zst", ["ls\n", "cat a.py\n"])
    _sweagent_archive(data / "bench_artifacts" / "full" / "t2.tar.zst", ["ls\n"])
    df = pd.DataFrame({"traj_id": ["t1", "t2", "t3"], "agent": ["SWE-agent"] * 3, "model": ["m"] * 3,
                       "step_count": [2, 5, 1], "task_name": ["A", "B", "C"], "difficulty": ["easy"] * 3,
                       "solved": [True, False, None], "source_relpath": ["swe_raw/x", "tb/y", "tb/z"],
                       "artifact_path": ["bench_artifacts/full/t1.tar.zst", "bench_artifacts/full/t2.tar.zst", None]})
    idx = ca.render_all(df, data_dir=data, verbose=False)
    assert [x["traj_id"] for x in idx] == ["t1"]                    # t2 misaligned (1 parsed vs 5 listed), t3 no archive
    out = data / ca.RENDERED
    raw = (out / "traj" / "t1" / "text.txt").read_bytes()
    assert b"\r\n" not in raw and b"\r\n" not in (out / "trajectories.jsonl").read_bytes()
    spans = json.loads((out / "traj" / "t1" / "spans.json").read_text(encoding="utf-8"))
    assert raw[spans[1]["action_start"]:spans[1]["action_end"]] == b"cat a.py\n"
    assert raw[spans[0]["obs_start"]:spans[0]["obs_end"]] == b"line one\nline two\n"
    assert idx[0]["bench"] == "SWE-bench" and idx[0]["n_bytes"] == len(raw)


def test_a_missing_manifest_or_nothing_rendered_says_what_to_run(tmp_path, capsys, monkeypatch):
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    with pytest.raises(FileNotFoundError, match=r"run python -m lexical_floor\.ctb_download first"):
        ca.load_manifest(tmp_path)
    assert ca.main(["--render-all", "--data-dir", str(tmp_path)]) == 2
    assert "no CodeTraceBench manifest" in capsys.readouterr().err
    import pandas as pd
    monkeypatch.setattr(ca, "load_manifest", lambda data_dir: pd.DataFrame(
        {"traj_id": ["t1"], "agent": ["SWE-agent"], "step_count": [1], "artifact_path": ["bench_artifacts/full/t1.tar.zst"]}))
    assert ca.main(["--render-all", "--data-dir", str(tmp_path)]) == 1
    assert "no trajectory was rendered" in capsys.readouterr().err
    assert ca.main([]) == 2                                       # no stage asked: prints the help
