"""lexical_floor/ctb_rows.py: the row list rebuilt from the rendered trajectories and the manifest's labels, plus the texts;
nothing is written when the result differs from the record's."""
import hashlib
import json

import pytest

pd = pytest.importorskip("pandas")

from lexical_floor import ctb_rows as cr  # noqa: E402


def _traj(out, traj_id, actions):
    d = out / "traj" / traj_id
    d.mkdir(parents=True)
    d.joinpath("steps.jsonl").write_text("".join(json.dumps({"kind": "shell", "tool": "bash", "action": a, "observation": "ok",
                                                             "step_id": k}) + "\n" for k, a in enumerate(actions, 1)),
                                         encoding="utf-8")
    spans, pos = [], 0
    for a in actions:
        spans.append({"action_start": pos, "action_end": pos + len(a), "obs_start": pos + len(a), "obs_end": pos + len(a) + 2,
                      "cut_prospective": pos + len(a), "cut_retrospective": pos + len(a) + 2})
        pos += len(a) + 3
    d.joinpath("spans.json").write_text(json.dumps(spans), encoding="utf-8")


def _index(traj_id, task, n):
    return {"traj_id": traj_id, "agent": "mini-SWE-agent", "model": "m", "bench": "SWE-bench", "task_name": task,
            "difficulty": "easy", "solved": True, "n_steps": n}


def test_rows_follow_the_index_and_take_labels_from_the_manifest_only(tmp_path):
    _traj(tmp_path, "t1", ["ls", "rm x", "cat y"])
    _traj(tmp_path, "t2", ["git diff", "pytest"])
    manifest = pd.DataFrame({"traj_id": ["t2", "t1"], "incorrect_stages": [
        [{"incorrect_step_ids": [2], "unuseful_step_ids": None}],
        [{"incorrect_step_ids": [], "unuseful_step_ids": [1]}, {"incorrect_step_ids": [3], "unuseful_step_ids": []}]]})
    labels = cr.load_labels(manifest)
    assert labels == {"t2": ({2}, set()), "t1": ({3}, {1})}
    rows, texts = cr.build_rows([_index("t1", "A", 3), _index("t2", "B", 2)], labels, tmp_path)
    assert [(r["traj_id"], r["step_id"], r["y"], r["y_inc"], r["y_unu"]) for r in rows] == [
        ("t1", 1, 1, 0, 1), ("t1", 2, 0, 0, 0), ("t1", 3, 1, 1, 0), ("t2", 1, 0, 0, 0), ("t2", 2, 1, 1, 0)]
    assert texts == ["ls", "rm x", "cat y", "git diff", "pytest"]
    assert rows[0]["action_bytes"] == 2 and rows[0]["obs_bytes"] == 2 and rows[0]["task_name"] == "A"


def test_both_files_are_lf_and_the_digests_are_of_what_was_written(tmp_path):
    _traj(tmp_path, "t1", ["ls é", "rm x"])
    rows, texts = cr.build_rows([_index("t1", "A", 2)], {"t1": ({2}, set())}, tmp_path)
    d_rows, d_lex = cr.write_rows(rows, texts, tmp_path)
    body = (tmp_path / "rows.jsonl").read_bytes()
    lex = (tmp_path / "lexical_rows.jsonl").read_bytes()
    assert b"\r\n" not in body and b"\r\n" not in lex
    assert hashlib.sha256(body).hexdigest() == d_rows and hashlib.sha256(lex).hexdigest() == d_lex
    assert [json.loads(line) for line in lex.decode("utf-8").splitlines()] == [
        {"text": "ls é", "label": 0, "group": "A", "traj_id": "t1", "step_id": 1, "agent": "mini-SWE-agent"},
        {"text": "rm x", "label": 1, "group": "A", "traj_id": "t1", "step_id": 2, "agent": "mini-SWE-agent"}]


def _data_dir(tmp_path):
    """A data folder as the adapter leaves it, and a manifest stand-in."""
    rendered = tmp_path / "rendered"
    _traj(rendered, "t1", ["ls", "rm x"])
    (rendered / "trajectories.jsonl").write_text(json.dumps(_index("t1", "A", 2)) + "\n", encoding="utf-8")
    manifest = pd.DataFrame({"traj_id": ["t1"], "incorrect_stages": [[{"incorrect_step_ids": [2], "unuseful_step_ids": []}]]})
    return manifest


def test_a_mismatch_writes_nothing_and_removes_stale_rows(tmp_path, monkeypatch, capsys):
    manifest = _data_dir(tmp_path)
    monkeypatch.setattr(cr, "load_manifest", lambda data_dir: manifest)
    (tmp_path / "lexical_rows.jsonl").write_text("stale\n", encoding="utf-8")
    assert cr.main(["--data-dir", str(tmp_path)]) == 3
    assert not (tmp_path / "rows.jsonl").exists() and not (tmp_path / "lexical_rows.jsonl").exists()
    err = capsys.readouterr().err
    assert "Nothing written (earlier lexical_rows.jsonl removed)" in err and "--accept-changed" in err
    assert "verify and repair staged archives" in err and "ctb_adapter --render-all" in err
    assert cr.main(["--data-dir", str(tmp_path), "--accept-changed"]) == 0
    assert len((tmp_path / "lexical_rows.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    assert "written anyway" in capsys.readouterr().out


def test_matching_digests_write_both_files_and_name_the_next_command(tmp_path, monkeypatch, capsys):
    manifest = _data_dir(tmp_path)
    monkeypatch.setattr(cr, "load_manifest", lambda data_dir: manifest)
    rows, texts = cr.build_rows(cr.load_index(tmp_path / "rendered"), cr.load_labels(manifest), tmp_path / "rendered")
    body, lexical = cr.encode_rows(rows, texts)
    monkeypatch.setattr(cr, "ROWS_SHA256_LF", hashlib.sha256(body).hexdigest())
    monkeypatch.setattr(cr, "LEXICAL_SHA256", hashlib.sha256(lexical).hexdigest())
    assert cr.main(["--data-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "the rows the record read" in out and "the texts the record read" in out
    assert f"next: python -m lexical_floor {tmp_path / 'lexical_rows.jsonl'}" in out
    assert (tmp_path / "rows.jsonl").read_bytes() == body and (tmp_path / "lexical_rows.jsonl").read_bytes() == lexical


def test_missing_inputs_say_which_step_to_run(tmp_path, monkeypatch, capsys):
    assert cr.main(["--data-dir", str(tmp_path)]) == 2
    assert "run python -m lexical_floor.ctb_adapter --render-all" in capsys.readouterr().err
    manifest = _data_dir(tmp_path)
    monkeypatch.setattr(cr, "load_manifest", lambda data_dir: manifest.iloc[0:0])
    assert cr.main(["--data-dir", str(tmp_path)]) == 2
    assert "rendered but not in the manifest" in capsys.readouterr().err
