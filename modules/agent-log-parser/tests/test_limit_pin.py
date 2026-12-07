"""--limit pins only the sessions it reads: what is hashed, what the manifest holds, and that the rows are the same as
those of a full pin read with the same limit. Synthetic folders only."""

import json

import pytest

from agent_logs import archive_snapshot as snap
from agent_logs import derive_labels as dl
from agent_logs import label as lml


def sid(k):
    return f"aaaaaaaa-aaaa-aaaa-aaaa-{k:012d}"


RID = "eeeeeeee-eeee-eeee-eeee-000000001{:03d}"


def _rec(typ, content, n, **extra):
    r = {"type": typ, "uuid": f"u{n}", "timestamp": "2026-01-01T00:00:00Z", "message": {"role": typ, "content": content}}
    if typ == "assistant":
        r["message"]["id"] = f"m{n}"
    r.update(extra)
    return r


def _session(k, sidechain=False):
    recs = [_rec("user", "go", 0, isSidechain=sidechain)]
    for j in range(1, 5):
        err = (j + k) % 3 == 0
        recs.append(_rec("assistant", [{"type": "tool_use", "id": f"t{j}", "name": "Bash", "input": {"command": f"cat {k} {j}"}}],
                         2 * j, isSidechain=sidechain))
        recs.append(_rec("user", [{"type": "tool_result", "tool_use_id": f"t{j}", "content": "Exit code 1" if err else "ok",
                                   "is_error": err}], 2 * j + 1, isSidechain=sidechain))
    return recs


def _write(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8", newline="\n")


@pytest.fixture
def claude(tmp_path):
    root = tmp_path / ".claude"
    pr = root / "projects"
    for k in range(10):
        folder = "projB" if k % 2 else "projA"
        _write(pr / folder / f"{sid(k)}.jsonl", _session(k))
        if k in (0, 3, 8):
            _write(pr / folder / sid(k) / "subagents" / "agent-a1.jsonl", _session(k + 20, sidechain=True))
    _write(pr / "projA" / sid(9) / "subagents" / "agent-orphan.jsonl", _session(30, sidechain=True))   # no main log
    return root


def _hashed(monkeypatch):
    seen = []
    real = snap.sha256_file

    def counting(path, *a, **kw):
        seen.append(str(path))
        return real(path, *a, **kw)
    monkeypatch.setattr(snap, "sha256_file", counting)
    return seen


def test_a_limited_pin_hashes_only_the_first_sessions_and_their_sub_agents(claude, monkeypatch):
    seen = _hashed(monkeypatch)
    cfg = snap.roots_config(claude)
    m = snap.build_snapshot(cfg, limit=3)
    n_hashed = len(seen)
    rows = m["archives"]["claude"]["rows"]
    mains = sorted(r["rel_path"] for r in rows if r["kind"] == "main")
    every_main = sorted(r["rel_path"] for r in snap.build_snapshot(cfg)["archives"]["claude"]["rows"] if r["kind"] == "main")
    assert mains == every_main[:3]                                         # path order, as derive reads them
    assert m["limit"] == 3 and n_hashed == len(rows) == 4                 # three mains, one sub-agent log: nothing else
    chosen = {(r["project_folder"], r["session_id"]) for r in rows if r["kind"] == "main"}
    subs = [r for r in rows if r["kind"] != "main"]
    assert subs and all((r["project_folder"], r["parent_id"]) in chosen for r in subs)
    stats = m["archives"]["claude"]["stats"]
    assert stats["files_not_pinned_by_limit"] == 14 - len(rows) and stats["kinds"]["main"] == 3


def test_without_a_limit_the_manifest_is_what_it_was(claude):
    cfg = snap.roots_config(claude)
    plain, zero = snap.build_snapshot(cfg), snap.build_snapshot(cfg, limit=0)
    for m in (plain, zero):
        assert "limit" not in m and "files_not_pinned_by_limit" not in m["archives"]["claude"]["stats"]
        assert len(m["archives"]["claude"]["rows"]) == 14          # 10 mains, 3 sub-agent logs, 1 orphan
    plain["created_utc"] = zero["created_utc"]
    assert snap.manifest_bytes(plain) == snap.manifest_bytes(zero)
    with pytest.raises(ValueError, match="limit"):
        snap.build_snapshot(cfg, limit=-1)


@pytest.mark.parametrize("limit", [1, 3, 9, 50])
def test_rows_of_a_limited_pin_equal_a_full_pin_read_with_the_same_limit(claude, tmp_path, limit):
    cfg = snap.roots_config(claude)
    a, b = tmp_path / f"full{limit}", tmp_path / f"lim{limit}"
    full = dl.derive(snap.build_snapshot(cfg), cfg, a, limit=limit, progress=0, tail_bytes=1024, call_bytes=4096)
    lim = dl.derive(snap.build_snapshot(cfg, limit=limit), cfg, b, limit=limit, progress=0, tail_bytes=1024, call_bytes=4096)
    assert (a / "tool_call_errors.jsonl").read_bytes() == (b / "tool_call_errors.jsonl").read_bytes()
    assert full["errors"]["planted_control"] == lim["errors"]["planted_control"]
    assert full["errors"]["rows_written"] == lim["errors"]["rows_written"] > 0


def test_an_unreadable_session_does_not_count_towards_the_limit(claude, monkeypatch):
    real = snap.sha256_file
    first = sorted(p for p in (claude / "projects").glob("*/*.jsonl"))[0]

    def locked(path, *a, **kw):
        if str(path) == str(first):
            raise PermissionError(13, "Permission denied")
        return real(path, *a, **kw)
    monkeypatch.setattr(snap, "sha256_file", locked)
    m = snap.build_snapshot(snap.roots_config(claude), limit=2)
    stats = m["archives"]["claude"]["stats"]
    assert stats["kinds"]["main"] == 2 and stats["unreadable_files"] == 1


def test_a_limited_codex_pin_counts_readable_rollouts_only(tmp_path, monkeypatch):
    d = tmp_path / "codex" / "sessions" / "2026" / "01" / "01"
    d.mkdir(parents=True)
    rec = [{"type": "session_meta", "payload": {"id": "th"}}]
    for k in range(5):
        name = f"rollout-2026-01-01T00-00-0{k}-{RID.format(k)}.jsonl" + (".zst" if k == 1 else "")
        (d / name).write_bytes(b"x" if k == 1 else (json.dumps(rec[0]) + "\n").encode("utf-8"))
    monkeypatch.setattr(snap, "_zstd", None)                                 # the .zst one is pinned but not readable
    m = snap.build_snapshot(snap.roots_config(None, tmp_path / "codex"), limit=2)
    rows = m["archives"]["codex"]["rows"]
    assert [r["session_id"][-3:] for r in rows] == ["000", "001", "002"]
    assert sum(r["readable"] for r in rows) == 2 and m["archives"]["codex"]["stats"]["files_not_pinned_by_limit"] == 2


def test_the_command_pins_only_the_limited_sessions(claude, tmp_path, capsys):
    out = tmp_path / "out"
    assert lml.main(["--claude-root", str(claude), "--out", str(out), "--limit", "2", "--progress", "0"]) == 0
    printed = capsys.readouterr().out
    m = snap.load_snapshot(out / "snapshot.json")
    assert m["limit"] == 2 and sum(r["kind"] == "main" for r in m["archives"]["claude"]["rows"]) == 2
    assert "the first 2 sessions with their sub-agent logs (--limit)" in printed
    assert "other log files were found and not pinned (--limit)" in printed
    assert "limited to the first 2 sessions" in snap.summarize(m)
