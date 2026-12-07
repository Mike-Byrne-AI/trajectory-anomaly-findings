"""Tests for the snapshot pin and the pinned reader. Synthetic folders throughout: no real log, no config file read."""

import gzip
import hashlib
import io
import json
from pathlib import Path

import pytest

from agent_logs import archive_snapshot as snap

UUID_A = "11111111-1111-1111-1111-111111111111"
UUID_B = "22222222-2222-2222-2222-222222222222"
UUID_C = "33333333-3333-3333-3333-333333333333"   # sub-agent file whose parent has no main log
UUID_D = "44444444-4444-4444-4444-444444444444"   # catalogued but missing on disk
RID_1 = "eeeeeeee-eeee-eeee-eeee-00000000100b"
RID_2 = "eeeeeeee-eeee-eeee-eeee-000000002000"
RID_3 = "eeeeeeee-eeee-eeee-eeee-000000003000"


def _text(records):
    return "".join(json.dumps(r) + "\n" for r in records)


def _write_jsonl(path, records, gz=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.write(_text(records))
    else:
        path.write_text(_text(records), encoding="utf-8", newline="\n")
    return path


def _zstd_bytes(data: bytes) -> bytes:
    zstandard = pytest.importorskip("zstandard")
    return zstandard.ZstdCompressor().compress(data)


def _cat(archive_path, is_sub, **extra):
    rec = {"archivePath": archive_path, "isSubagent": is_sub, "sessionId": None if is_sub else archive_path.split("\\")[-1].split(".")[0],
           "title": "SECRET TITLE", "cwd": "X:\\secret\\cwd", "lines": 3, "bytes": 99, "userMessages": 1,
           "assistantMessages": 1, "firstTimestamp": "2026-01-01T00:00:00Z", "lastTimestamp": "2026-01-01T00:01:00Z",
           "cliVersion": "2.1.0", "gitBranch": "main", "archivedAt": "2026-01-02T00:00:00-05:00",
           "compressed": archive_path.endswith(".gz")}
    rec.update(extra)
    return rec


@pytest.fixture
def claude_root(tmp_path):
    root = tmp_path / "claude"
    pr = root / "projects"
    _write_jsonl(pr / "projA" / f"{UUID_A}.jsonl", [{"type": "user", "i": 0}, {"type": "assistant", "i": 1}, {"type": "summary"}])
    _write_jsonl(pr / "projA" / UUID_A / "subagents" / "agent-abc.jsonl.gz", [{"type": "user"}, {"type": "assistant"}], gz=True)
    _write_jsonl(pr / "projA" / UUID_A / "subagents" / "workflows" / "wf_1" / "agent-def.jsonl.gz", [{"type": "user"}], gz=True)
    _write_jsonl(pr / "projA" / UUID_A / "subagents" / "workflows" / "wf_1" / "journal.jsonl.gz", [{"ev": 1}], gz=True)
    (pr / "projA" / UUID_A / "tool-results").mkdir(parents=True)
    (pr / "projA" / UUID_A / "tool-results" / "x.txt").write_text("tool output", encoding="utf-8")
    _write_jsonl(pr / "projB" / f"{UUID_B}.jsonl.gz", [{"type": "user", "b": 1}, {"type": "assistant", "b": 2}], gz=True)
    _write_jsonl(pr / "projB" / UUID_C / "subagents" / "agent-zzz.jsonl", [{"type": "user"}])
    cat = [_cat(f"projA\\{UUID_A}.jsonl", False),
           _cat(f"projA\\{UUID_A}\\subagents\\agent-abc.jsonl.gz", True),
           _cat(f"projA\\{UUID_A}\\subagents\\workflows\\wf_1\\agent-def.jsonl.gz", True),
           _cat(f"projA\\{UUID_A}\\subagents\\workflows\\wf_1\\journal.jsonl.gz", True),
           _cat(f"projB\\{UUID_C}\\subagents\\agent-zzz.jsonl", True),
           _cat(f"projB\\{UUID_D}.jsonl.gz", False)]
    _write_jsonl(root / "index.jsonl", cat)
    return root


@pytest.fixture
def codex_root(tmp_path):
    """A mirror layout: sessions/ and archived_sessions/ under current/."""
    root = tmp_path / "codex"
    cur = root / "current"
    d1 = cur / "sessions" / "2026" / "04" / "22"
    _write_jsonl(d1 / f"rollout-2026-04-22T10-00-00-{RID_1}.jsonl", [{"type": "session_meta"}, {"type": "turn_aborted"}])
    (d1 / f"rollout-2026-04-22T10-00-00-{RID_1}.jsonl.zst").write_bytes(b"not-really-zstd")
    (d1 / "notes.txt").write_text("ignored", encoding="utf-8")
    _write_jsonl(cur / "sessions" / "2026" / "04" / "23" / f"rollout-2026-04-23T11-00-00-{RID_2}.jsonl.gz", [{"type": "session_meta"}], gz=True)
    d3 = cur / "archived_sessions" / "2026" / "05" / "01"
    d3.mkdir(parents=True)
    (d3 / f"rollout-2026-05-01T00-00-00-{RID_3}.jsonl.zst").write_bytes(b"zst-only")
    _write_jsonl(cur / "session_index.jsonl", [{"id": RID_1, "thread_name": "t", "updated_at": "x"}, {"id": RID_2, "thread_name": "u", "updated_at": "y"}])
    (root / "manifest.json").write_text(json.dumps({"artifacts": {"a": {"kind": "transcript"}, "b": {"kind": "database"}},
                                                    "last_success": "2026-11-07T20:02:42+00:00"}), encoding="utf-8")
    return root


@pytest.fixture
def cfg(claude_root, codex_root):
    return {"claude_archive_root": str(claude_root), "codex_archive_root": str(codex_root)}


@pytest.fixture
def cfg_file(tmp_path, cfg):
    p = tmp_path / "archives.local.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    return p


def _row(manifest, rel_suffix):
    rows = snap.snapshot_rows(manifest, "claude") + snap.snapshot_rows(manifest, "codex")
    return next(r for r in rows if r["rel_path"].endswith(rel_suffix))


# ---------------------------------------------------------------- classification


def test_classify_claude_path_four_kinds_and_backslashes():
    k, f = snap.classify_claude_path(f"projA\\{UUID_A}.jsonl.gz")
    assert k == "main" and f["session_id"] == UUID_A and f["gz"] and f["parent_id"] is None
    k, f = snap.classify_claude_path(f"projA/{UUID_A}/subagents/agent-abc.jsonl")
    assert k == "subagent" and f["parent_id"] == UUID_A and f["agent_id"] == "agent-abc" and not f["gz"]
    k, f = snap.classify_claude_path(f"projA/{UUID_A}/subagents/workflows/wf_9/agent-x.jsonl.gz")
    assert k == "workflow_agent" and f["workflow_id"] == "wf_9" and f["parent_id"] == UUID_A
    k, f = snap.classify_claude_path(f"projA/{UUID_A}/subagents/workflows/wf_9/journal.jsonl.gz")
    assert k == "workflow_journal" and f["agent_id"] is None
    assert snap.classify_claude_path("projA/not-a-uuid.jsonl") == (None, {})
    assert snap.classify_claude_path(f"projA/{UUID_A}/tool-results/x.jsonl") == (None, {})


# ---------------------------------------------------------------- reading content


def test_open_jsonl_raw_and_gz_roundtrip_skips_blank_lines_and_a_bom(tmp_path):
    recs = [{"a": 1}, {"b": [1, 2]}, {"c": "ü"}]
    raw = tmp_path / "x.jsonl"
    raw.write_text("\n" + "\n\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n\n", encoding="utf-8")
    assert list(snap.open_jsonl(raw)) == recs
    gz = _write_jsonl(tmp_path / "y.jsonl.gz", recs, gz=True)
    assert list(snap.open_jsonl(gz)) == recs
    bom = tmp_path / "bom.jsonl"
    bom.write_bytes(b"\xef\xbb\xbf" + _text(recs).encode("utf-8"))
    assert list(snap.open_jsonl(bom)) == recs
    crlf = tmp_path / "crlf.jsonl"
    crlf.write_bytes(_text(recs).replace("\n", "\r\n").encode("utf-8"))
    assert list(snap.open_jsonl(crlf)) == recs


def test_open_jsonl_bad_line_raises_or_is_collected(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"ok": 1}\n{"truncated": \n{"ok": 2}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        list(snap.open_jsonl(p))
    bad = []
    assert list(snap.open_jsonl(p, bad_lines=bad)) == [{"ok": 1}, {"ok": 2}]
    assert len(bad) == 1 and bad[0][0] == 2


def test_open_jsonl_reads_every_gzip_member(tmp_path):
    p = tmp_path / "multi.jsonl.gz"
    p.write_bytes(gzip.compress(b'{"a": 1}\n') + gzip.compress(b'{"b": 2}\n'))
    assert list(snap.open_jsonl(p)) == [{"a": 1}, {"b": 2}]


def test_a_truncated_gz_honours_the_bad_line_collector(tmp_path):
    data = _text([{"i": i, "pad": "x" * 40} for i in range(3000)]).encode("utf-8")
    full = gzip.compress(data)
    p = tmp_path / "cut.jsonl.gz"
    p.write_bytes(full[:len(full) // 2])
    with pytest.raises(ValueError, match="ends before"):
        list(snap.open_jsonl(p))
    bad = []
    recs = list(snap.open_jsonl(p, bad_lines=bad))
    assert 0 < len(recs) < 3000 and [r["i"] for r in recs] == list(range(len(recs)))
    assert any("ends before" in msg for _n, msg in bad)
    # the same damaged file always yields the same content
    assert list(snap.open_jsonl(p, bad_lines=[])) == recs
    n, digest, truncated = snap._content_digest(p)
    assert truncated and n == snap._content_digest(p)[0] and digest == snap._content_digest(p)[1]


def test_zst_is_read_with_the_codec_and_counted_without_it(tmp_path, monkeypatch):
    recs = [{"a": 1}, {"b": 2}]
    p = tmp_path / "r.jsonl.zst"
    p.write_bytes(_zstd_bytes(_text(recs).encode("utf-8")))
    assert list(snap.open_jsonl(p)) == recs
    cut = tmp_path / "cut.jsonl.zst"
    cut.write_bytes(_zstd_bytes(_text([{"i": i} for i in range(5000)]).encode("utf-8"))[:-20])
    bad = []
    got = list(snap.open_jsonl(cut, bad_lines=bad))
    assert len(got) < 5000 and any("ends before" in m for _n, m in bad)      # a cut zstd file is not read as whole
    monkeypatch.setattr(snap, "_zstd", None)
    assert not snap.zstd_available()
    with pytest.raises(snap.CodecMissing, match="zstandard"):
        list(snap.open_jsonl(p))


def test_open_jsonl_rejects_other_files(tmp_path):
    t = tmp_path / "r.txt"
    t.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="not a .jsonl"):
        list(snap.open_jsonl(t))


def test_open_jsonl_limit_bytes_reads_exactly_the_prefix(tmp_path):
    p = tmp_path / "live.jsonl"
    p.write_text('{"a": 1}\n{"b": 2}\n{"c": 3}\n', encoding="utf-8", newline="\n")
    assert list(snap.open_jsonl(p, limit_bytes=18)) == [{"a": 1}, {"b": 2}]
    bad = []
    assert list(snap.open_jsonl(p, limit_bytes=22, bad_lines=bad)) == [{"a": 1}, {"b": 2}]
    assert len(bad) == 1


# ---------------------------------------------------------------- roots


def test_roots_config_expands_home_and_accepts_the_projects_folder(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".claude" / "projects").mkdir(parents=True)
    (home / ".codex" / "sessions").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    cfg = snap.roots_config("~/.claude", "~/.codex")
    assert cfg == {"claude_archive_root": str(home / ".claude"), "codex_archive_root": str(home / ".codex")}
    assert snap.roots_config("~/.claude/projects")["claude_archive_root"] == str(home / ".claude")
    assert snap.roots_config(codex_root="~/.codex")["claude_archive_root"] is None
    with pytest.raises(FileNotFoundError, match="projects/"):
        snap.roots_config(str(home))
    with pytest.raises(FileNotFoundError, match="Codex root"):
        snap.roots_config(codex_root=str(home / "nope"))
    with pytest.raises(ValueError, match="at least one"):
        snap.roots_config()


def test_load_archives_config_file_env_and_failures(tmp_path, cfg, cfg_file, monkeypatch):
    assert snap.load_archives_config(cfg_file) == cfg
    monkeypatch.setenv(snap.CONFIG_ENV, str(cfg_file))
    assert snap.load_archives_config() == cfg
    monkeypatch.setenv(snap.CONFIG_ENV, str(tmp_path / "nope.json"))
    with pytest.raises(FileNotFoundError, match="roots file not found"):
        snap.load_archives_config()
    unfilled = tmp_path / "unfilled.json"
    unfilled.write_text(json.dumps({"claude_archive_root": "<absolute path>", "codex_archive_root": None}), encoding="utf-8")
    with pytest.raises(ValueError, match="placeholder"):
        snap.load_archives_config(unfilled)
    broken = tmp_path / "broken.json"
    broken.write_text("# a comment\n{}", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        snap.load_archives_config(broken)
    no_codex = tmp_path / "no_codex.json"
    no_codex.write_text(json.dumps({"claude_archive_root": cfg["claude_archive_root"], "codex_archive_root": None}), encoding="utf-8")
    assert snap.load_archives_config(no_codex)["codex_archive_root"] is None


def test_the_shipped_example_roots_file_is_valid_json():
    example = Path(snap.__file__).resolve().parents[1] / "config" / "archives.local.json.example"
    data = json.loads(example.read_text(encoding="utf-8"))
    assert set(data) == set(snap.ROOT_KEYS)


# ---------------------------------------------------------------- Claude Code scan


def test_scan_claude_with_catalog_records_content_digests(claude_root):
    rows, stats, cat, source = snap.scan_claude(claude_root)
    assert source == "catalog" and cat["records"] == 6 and cat["sha256"] == snap.sha256_file(claude_root / "index.jsonl")
    assert stats["kinds"] == {"main": 2, "subagent": 2, "workflow_agent": 1, "workflow_journal": 1}
    assert stats["gz"] == 4 and stats["raw"] == 2
    assert stats["disk_not_in_catalog"] == 1 and stats["catalog_missing_on_disk"] == 1
    assert stats["subagent_parents"] == 2 and stats["orphan_parents"] == 1 and stats["project_folders"] == 2
    assert stats["skipped_non_jsonl_by_suffix"] == {".txt": 1}
    main_a = next(r for r in rows if r["kind"] == "main" and r["session_id"] == UUID_A)
    data = (claude_root / main_a["rel_path"]).read_bytes()
    assert main_a["sha256"] == main_a["content_sha256"] == hashlib.sha256(data).hexdigest()
    assert main_a["content_size"] == main_a["size"] == len(data) and main_a["compression"] == "none"
    assert main_a["catalog"]["lines"] == 3 and "title" not in main_a["catalog"] and "cwd" not in main_a["catalog"]
    main_b = next(r for r in rows if r["kind"] == "main" and r["session_id"] == UUID_B)
    gz_bytes = (claude_root / main_b["rel_path"]).read_bytes()
    content = gzip.decompress(gz_bytes)
    assert main_b["sha256"] == hashlib.sha256(gz_bytes).hexdigest()
    assert main_b["content_sha256"] == hashlib.sha256(content).hexdigest() and main_b["content_size"] == len(content)
    assert main_b["compression"] == "gzip" and main_b["catalog"] is None and not main_b["content_truncated"]
    assert not any(str(claude_root) in json.dumps(r) for r in rows)


def test_scan_claude_without_catalog_and_without_hashing(claude_root):
    (claude_root / "index.jsonl").unlink()
    rows, stats, cat, source = snap.scan_claude(claude_root, hash_files=False)
    assert source == "walk" and cat is None and stats["disk_not_in_catalog"] == 0
    assert all(r["catalog"] is None and r["sha256"] is None and r["content_sha256"] is None for r in rows)


def test_scan_claude_requires_projects_and_allows_no_root(tmp_path):
    with pytest.raises(FileNotFoundError, match="projects/"):
        snap.scan_claude(tmp_path)
    rows, stats, cat, source = snap.scan_claude(None)
    assert rows == [] and source == "absent"


# ---------------------------------------------------------------- Codex scan


def test_scan_codex_mirror_layout_one_row_per_rollout(codex_root):
    rows, stats, cat, sidx = snap.scan_codex(codex_root)
    assert stats["layout"] == "mirror" and stats["files_seen"] == 4 and stats["rollout_ids"] == 3
    assert stats["skipped_non_jsonl"] == 1 and stats["unmatched_filenames"] == 0
    assert stats["by_subdir"] == {"sessions": 3, "archived_sessions": 1}
    assert stats["variant_combos"] == {".jsonl,.zst": 1, ".gz": 1, ".zst": 1}
    by_id = {r["session_id"]: r for r in rows}
    r1 = by_id[RID_1]
    assert r1["rel_path"].endswith(f"{RID_1}.jsonl") and r1["variants"] == [".jsonl", ".zst"] and not r1["zst_only"]
    assert r1["sha256"] == snap.sha256_file(codex_root / r1["rel_path"])
    r2 = by_id[RID_2]
    assert r2["gz"] and r2["compression"] == "gzip" and r2["content_sha256"]
    r3 = by_id[RID_3]
    assert r3["zst_only"] and r3["compression"] == "zstd" and r3["subdir"] == "archived_sessions"
    if snap.zstd_available():                       # b"zst-only" is not a zstd stream: read as damaged, nothing in it
        assert r3["readable"] and r3["content_truncated"] and r3["content_size"] == 0
    else:
        assert not r3["readable"] and stats["unreadable_zst"] == 1
    assert cat["transcript_artifacts"] == 1 and sidx["records"] == 2 and sidx["rel_path"] == "current/session_index.jsonl"
    assert all(r["rel_path"].startswith("current/") for r in rows)
    assert not any(str(codex_root) in json.dumps(r) for r in rows)


def test_scan_codex_plain_codex_home_and_a_sessions_folder(tmp_path):
    home = tmp_path / ".codex"
    _write_jsonl(home / "sessions" / "2026" / "01" / "02" / f"rollout-2026-01-02T00-00-00-{RID_1}.jsonl", [{"type": "session_meta"}])
    _write_jsonl(home / "archived_sessions" / f"rollout-2026-01-03T00-00-00-{RID_2}.jsonl.gz", [{"type": "session_meta"}], gz=True)
    _write_jsonl(home / "session_index.jsonl", [{"id": RID_1}])
    _write_jsonl(home / "other" / f"rollout-2026-01-04T00-00-00-{RID_3}.jsonl", [{"type": "session_meta"}])   # not searched
    rows, stats, cat, sidx = snap.scan_codex(home)
    assert stats["layout"] == "codex_home" and {r["session_id"] for r in rows} == {RID_1, RID_2}
    assert stats["by_subdir"] == {"sessions": 1, "archived_sessions": 1} and sidx["records"] == 1 and cat is None
    rows2, stats2, _c, _s = snap.scan_codex(home / "sessions")
    assert stats2["layout"] == "folder" and [r["session_id"] for r in rows2] == [RID_1]
    assert rows2[0]["rel_path"] == f"2026/01/02/rollout-2026-01-02T00-00-00-{RID_1}.jsonl"
    with pytest.raises(FileNotFoundError):
        snap.scan_codex(tmp_path / "missing")
    assert snap.scan_codex(None)[0] == []


def test_scan_codex_pins_zst_content_when_the_codec_is_there(tmp_path):
    data = _text([{"type": "session_meta", "payload": {"id": "t"}}]).encode("utf-8")
    home = tmp_path / ".codex"
    p = home / "sessions" / f"rollout-2026-01-02T00-00-00-{RID_1}.jsonl.zst"
    p.parent.mkdir(parents=True)
    p.write_bytes(_zstd_bytes(data))
    rows, stats, _c, _s = snap.scan_codex(home)
    assert rows[0]["readable"] and rows[0]["content_sha256"] == hashlib.sha256(data).hexdigest()
    assert rows[0]["content_size"] == len(data) and stats["unreadable_zst"] == 0


# ---------------------------------------------------------------- manifest round trip


def test_build_write_load_snapshot_and_row_helpers(tmp_path, cfg):
    manifest = snap.build_snapshot(cfg)
    assert manifest["schema"] == snap.SCHEMA and manifest["hashed"] is True and "privacy" in manifest
    out = tmp_path / "out" / "snapshot_test.json"
    digest = snap.write_snapshot(manifest, out)
    assert digest == hashlib.sha256(out.read_bytes()).hexdigest() == snap.manifest_sha256(manifest)
    assert (tmp_path / "out" / "snapshot_test.json.sha256").read_text(encoding="utf-8").split()[0] == digest
    text = out.read_text(encoding="utf-8")
    assert str(tmp_path) not in text and "SECRET TITLE" not in text and "secret\\\\cwd" not in text.lower()
    loaded = snap.load_snapshot(out)
    mains = snap.snapshot_rows(loaded, "claude", "main")
    assert {r["session_id"] for r in mains} == {UUID_A, UUID_B}
    assert len(snap.snapshot_rows(loaded, "claude", snap.SUBAGENT_KINDS)) == 3
    for r in snap.snapshot_rows(loaded, "claude") + snap.snapshot_rows(loaded, "codex"):
        assert snap.row_path(cfg, loaded, r).is_file()


def test_build_snapshot_with_one_root_only(claude_root):
    manifest = snap.build_snapshot({"claude_archive_root": str(claude_root), "codex_archive_root": None})
    assert manifest["archives"]["codex"]["present"] is False and manifest["archives"]["codex"]["rows"] == []
    assert len(manifest["archives"]["claude"]["rows"]) == 6
    assert "Codex: no root given" in snap.summarize(manifest)


def test_load_snapshot_rejects_another_schema(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"schema": "other"}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        snap.load_snapshot(p)


# ---------------------------------------------------------------- pinned reads


def test_read_pinned_raw_reads_up_to_the_pin_and_refuses_rewrites(cfg):
    manifest = snap.build_snapshot(cfg)
    row = _row(manifest, f"{UUID_A}.jsonl")
    p = snap.row_path(cfg, manifest, row)
    pinned = list(snap.read_pinned(cfg, manifest, row))
    assert [r.get("type") for r in pinned] == ["user", "assistant", "summary"]
    before = snap.PIN_STATS["read_up_to_pin"]
    with open(p, "a", encoding="utf-8", newline="\n") as f:          # a live session keeps appending
        f.write('{"type": "assistant", "late": true}\n')
    assert list(snap.read_pinned(cfg, manifest, row)) == pinned
    assert snap.PIN_STATS["read_up_to_pin"] == before + 1
    data = p.read_bytes()
    p.write_bytes(b'{"type": "USER", "i": 0}' + data[len(b'{"type": "user", "i": 0}'):])
    with pytest.raises(ValueError, match="rewritten"):
        list(snap.read_pinned(cfg, manifest, row))
    assert len(list(snap.read_pinned(cfg, manifest, row, verify=False))) == len(pinned) + 1
    p.write_bytes(data[:10])
    with pytest.raises(ValueError, match="fewer than"):
        list(snap.read_pinned(cfg, manifest, row))


def test_read_pinned_gz_checks_content_not_size(cfg):
    manifest = snap.build_snapshot(cfg)
    row = _row(manifest, f"{UUID_B}.jsonl.gz")
    p = snap.row_path(cfg, manifest, row)
    pinned = list(snap.read_pinned(cfg, manifest, row))
    content = gzip.decompress(p.read_bytes())
    # recompressed at another level: other bytes on disk, same content -> read
    p.write_bytes(gzip.compress(content, compresslevel=1))
    assert list(snap.read_pinned(cfg, manifest, row)) == pinned
    # different content padded to the pinned compressed size -> refused (a size check would have passed it)
    other = gzip.compress(content.replace(b'"b": 1', b'"b": 7'))
    assert len(other) <= row["size"]
    p.write_bytes(other + b"\0" * (row["size"] - len(other)))
    assert p.stat().st_size == row["size"]
    with pytest.raises(ValueError, match="rewritten"):
        list(snap.read_pinned(cfg, manifest, row))
    # a gzip member appended after the pin -> read up to the pinned content
    p.write_bytes(gzip.compress(content) + gzip.compress(b'{"type": "late"}\n'))
    assert list(snap.read_pinned(cfg, manifest, row)) == pinned


def test_compression_twins_are_verified_both_ways(cfg):
    manifest = snap.build_snapshot(cfg)
    raw_row = _row(manifest, f"{UUID_A}.jsonl")
    p_raw = snap.row_path(cfg, manifest, raw_row)
    assert snap.resolve_row_path(cfg, manifest, raw_row) == p_raw
    pinned_raw = list(snap.read_pinned(cfg, manifest, raw_row))
    # pinned while live, then grew, then was gzipped: the twin is read up to the pinned content
    grown = p_raw.read_bytes() + b'{"type": "late"}\n'
    with gzip.open(str(p_raw) + ".gz", "wb") as f:
        f.write(grown)
    p_raw.unlink()
    before = len(snap.TWIN_SUBSTITUTIONS)
    assert list(snap.read_pinned(cfg, manifest, raw_row)) == pinned_raw
    assert len(snap.TWIN_SUBSTITUTIONS) == before + 1
    assert snap.resolve_row_path(cfg, manifest, raw_row).name.endswith(".jsonl.gz")
    with gzip.open(str(p_raw) + ".gz", "wb") as f:                   # a twin with other content is refused
        f.write(b'{"type": "other"}\n' * 5)
    with pytest.raises(ValueError, match="rewritten"):
        list(snap.read_pinned(cfg, manifest, raw_row))
    with pytest.raises(ValueError, match="rewritten"):
        snap.resolve_row_path(cfg, manifest, raw_row)
    assert snap.resolve_row_path(cfg, manifest, raw_row, verify=False).name.endswith(".gz")

    gz_row = _row(manifest, f"{UUID_B}.jsonl.gz")
    p_gz = snap.row_path(cfg, manifest, gz_row)
    pinned_gz = list(snap.read_pinned(cfg, manifest, gz_row))
    plain = Path(str(p_gz)[:-3])
    plain.write_bytes(gzip.decompress(p_gz.read_bytes()))            # decompressed copy: verified, served
    p_gz.unlink()
    assert list(snap.read_pinned(cfg, manifest, gz_row)) == pinned_gz
    plain.write_text('{"type": "unrelated"}\n' * 9, encoding="utf-8")   # an unrelated file under that name: refused
    with pytest.raises(ValueError, match="rewritten"):
        list(snap.read_pinned(cfg, manifest, gz_row))
    plain.unlink()
    with pytest.raises(FileNotFoundError, match="pin again"):
        list(snap.read_pinned(cfg, manifest, gz_row))


def test_a_live_log_that_grows_while_it_is_hashed_is_pinned_at_its_stat_size(tmp_path):
    p = tmp_path / "live.jsonl"
    p.write_bytes(b'{"a": 1}\n{"b": 2}\n')
    size = 9                                            # what stat() saw before the second line was appended
    fields = snap._hash_fields(p, size, True)
    assert fields["content_size"] == size and fields["sha256"] == fields["content_sha256"]
    assert fields["content_sha256"] == hashlib.sha256(b'{"a": 1}\n').hexdigest()
    assert snap.sha256_file(p, limit=size) == fields["sha256"] and snap.sha256_file(p) != fields["sha256"]


def test_read_pinned_refuses_a_row_without_a_digest(cfg):
    manifest = snap.build_snapshot(cfg, hash_files=False)
    row = _row(manifest, f"{UUID_A}.jsonl")
    with pytest.raises(ValueError, match="no content digest"):
        list(snap.read_pinned(cfg, manifest, row))
    assert len(list(snap.read_pinned(cfg, manifest, row, verify=False))) == 3


# ---------------------------------------------------------------- CLI


def test_main_dry_run_prints_counts_and_writes_nothing(tmp_path, cfg_file, capsys):
    out = tmp_path / "never" / "snap.json"
    assert snap.main(["--dry-run", "--config", str(cfg_file), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "Claude Code: 6 log files" in text and "Codex: 3 rollouts" in text and "dry run" in text
    assert not out.exists() and not out.parent.exists()


def test_main_with_roots_on_the_command_line(tmp_path, claude_root, codex_root, capsys):
    out = tmp_path / "pins" / "snap.json"
    assert snap.main(["--claude-root", str(claude_root), "--codex-root", str(codex_root), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert out.is_file() and (tmp_path / "pins" / "snap.json.sha256").is_file()
    assert hashlib.sha256(out.read_bytes()).hexdigest() in text and "do not share" in text
    assert snap.main(["--claude-root", str(tmp_path / "nowhere"), "--out", str(out)]) == 2
    assert "projects/" in capsys.readouterr().err
    assert snap.main(["--claude-root", str(claude_root)]) == 2


def test_counts_name_their_noun_in_the_right_number():
    assert snap.count(1, "session") == "1 session" and snap.count(0, "session") == "0 sessions"
    assert snap.count(3, "copy", "copies") == "3 copies" and snap.count(1, "copy", "copies") == "1 copy"
    assert snap.count(1234, "row", comma=True) == "1,234 rows"
    assert snap.the_first(1, "session") == "the first session" and snap.the_first(4, "session") == "the first 4 sessions"


def test_the_summary_of_a_pin_limited_to_one_session(tmp_path):
    m = {"schema": snap.SCHEMA, "created_utc": "x", "hashed": True, "limit": 1,
         "archives": {"claude": {"present": False, "stats": {"files_not_pinned_by_limit": 1}},
                      "codex": {"present": False, "stats": {}}}}
    text = snap.summarize(m)
    assert "limited to the first session (and rollout): 1 file found was not pinned" in text


def test_say_flushes_each_line():
    class Stream:
        def __init__(self):
            self.events = []

        def write(self, s):
            self.events.append(("write", s))

        def flush(self):
            self.events.append(("flush", None))
    s = Stream()
    snap.say("one line", file=s)
    assert s.events[-1] == ("flush", None) and ("write", "one line") in s.events


def test_say_escapes_what_the_stream_cannot_encode():
    """Found by an outside tester, 2026-12-02: with the output sent to a file on Windows (code page 1252), a line
    that held a name in Cyrillic letters ended the run with a UnicodeEncodeError."""
    raw = io.BytesIO()
    out = io.TextIOWrapper(raw, encoding="cp1252", errors="strict", newline="\n")
    snap.say("  \u0442\u0435\u0441\u0442.sh   24   caf\u00e9", file=out)
    snap.say("a plain line", file=out)
    assert raw.getvalue() == b"  \\u0442\\u0435\\u0441\\u0442.sh   24   caf\xe9\na plain line\n"   # what it can encode stays
    raw = io.BytesIO()
    out = io.TextIOWrapper(raw, encoding="utf-8", errors="strict", newline="\n")
    snap.say("reading \udcff/ as the folder", file=out)    # a file name that is not valid text, as Linux hands it over
    snap.say("\u0442\u0435\u0441\u0442", file=out)
    assert raw.getvalue() == b"reading \\udcff/ as the folder\n" + "\u0442\u0435\u0441\u0442\n".encode("utf-8")
