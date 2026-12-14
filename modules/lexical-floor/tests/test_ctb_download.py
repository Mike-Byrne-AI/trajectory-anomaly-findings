"""lexical_floor/ctb_download.py, offline: a stand-in for huggingface_hub writes the files, so no network is touched."""
import hashlib
import io
import sys
import types

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from lexical_floor import ctb_download as cd  # noqa: E402


def _fake_hub(monkeypatch, root, artifacts, calls, fail=None, revisions=None):
    manifest = io.BytesIO()
    pd.DataFrame({"traj_id": [f"t{i}" for i in range(len(artifacts))] + ["none"],
                  "artifact_path": artifacts + [None]}).to_parquet(manifest)
    content = {cd.MANIFEST_NAME: manifest.getvalue(), **{a: b"artifact " + a.encode() for a in artifacts}}
    state = types.SimpleNamespace(content=content, metadata_calls=[], force=[], corrupt={},
                                  metadata_fail={}, commit="b" * 40, etag_kind="sha256")

    def hf_hub_url(dataset, name, repo_type, revision):
        assert dataset == cd.DATASET and repo_type == "dataset"
        return revision, name

    def get_hf_file_metadata(url):
        revision, name = url
        state.metadata_calls.append((revision, name))
        if state.metadata_fail.get(name):
            raise state.metadata_fail[name].pop(0)
        blob = state.content[name]
        etag = (hashlib.sha256(blob).hexdigest() if state.etag_kind == "sha256" else
                hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest())
        return types.SimpleNamespace(commit_hash=revision if len(revision) == 40 else state.commit,
                                     etag=etag, size=len(blob))

    def hf_hub_download(dataset, name, repo_type, local_dir, revision=None, force_download=False):
        assert dataset == cd.DATASET and repo_type == "dataset"
        calls.append(name)
        state.force.append(force_download)
        if revisions is not None:
            revisions.append(revision)
        if fail and fail.get(name):
            raise fail[name].pop(0)
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(state.corrupt.get(name, state.content[name]))
        return str(dest)
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(
        hf_hub_download=hf_hub_download, hf_hub_url=hf_hub_url, get_hf_file_metadata=get_hf_file_metadata))
    return state


def test_sha256_file_reads_in_blocks(tmp_path):
    p = tmp_path / "x"
    p.write_bytes(b"a" * (3 << 20))
    assert cd.sha256_file(p) == hashlib.sha256(b"a" * (3 << 20)).hexdigest()


def test_a_changed_manifest_stops_the_download(tmp_path, monkeypatch, capsys):
    calls = []
    _fake_hub(monkeypatch, tmp_path, ["bench_artifacts/full/a.tar.zst"], calls)
    assert cd.main(["--data-dir", str(tmp_path)]) == 3
    assert calls == [cd.MANIFEST_NAME] and "the dataset has changed" in capsys.readouterr().out


def test_valid_cache_is_reused_only_after_each_revision_hash_is_checked(tmp_path, monkeypatch):
    arts = ["bench_artifacts/full/a.tar.zst", "bench_artifacts/full/b.tar.zst"]
    calls = []
    state = _fake_hub(monkeypatch, tmp_path, arts, calls)
    assert cd.main(["--data-dir", str(tmp_path), "--accept-changed"]) == 0
    assert calls == [cd.MANIFEST_NAME] + arts and all((tmp_path / a).is_file() for a in arts)
    calls.clear()
    state.metadata_calls.clear()
    assert cd.main(["--data-dir", str(tmp_path), "--accept-changed"]) == 0
    assert calls == []
    assert state.metadata_calls == [(cd.REVISION, name) for name in [cd.MANIFEST_NAME] + arts]


def test_the_default_data_folder_is_the_one_the_other_steps_read():
    from lexical_floor import ctb_adapter as ca
    assert cd.DATA_DIR == ca.DATA_DIR and cd.MANIFEST_NAME == ca.MANIFEST_NAME


def test_the_default_data_folder_is_under_the_current_folder_not_the_package(tmp_path, monkeypatch, capsys):
    """Installed, the package sits in site-packages: the default must follow the folder the command runs in."""
    from lexical_floor import ctb_adapter as ca
    from lexical_floor import ctb_rows as cr
    assert not cd.DATA_DIR.is_absolute() and cd.DATA_DIR.parts == ("data", "codetracebench")
    monkeypatch.chdir(tmp_path)
    assert ca.manifest_path().resolve() == tmp_path / "data" / "codetracebench" / ca.MANIFEST_NAME
    for mod in (cd, ca, cr):
        with pytest.raises(SystemExit):
            mod.main(["--help"])
        out = capsys.readouterr().out
        assert out.startswith(f"usage: python -m lexical_floor.{mod.__name__.split('.')[-1]}")
        assert "data/codetracebench under the current folder" in " ".join(out.split())


def test_a_missing_package_is_named_with_the_install_line(monkeypatch, capsys, tmp_path):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)            # import fails as if not installed
    assert cd.main(["--data-dir", str(tmp_path)]) == 2
    assert "pip install huggingface_hub" in capsys.readouterr().err


class _Answer(Exception):
    """An error that carries an HTTP answer, as the hub's own do."""
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.response = types.SimpleNamespace(status_code=status)


def test_network_errors_are_told_from_answers():
    class Timeout(OSError):                      # as requests names its own, outside the builtins
        pass

    class LocalEntryNotFoundError(FileNotFoundError):
        pass

    class OfflineModeIsEnabled(ConnectionError):
        pass

    for e in (ConnectionResetError("reset"), TimeoutError("slow"), Timeout("slow"), LocalEntryNotFoundError("no route"),
              _Answer(500), _Answer(503), _Answer(429), _Answer(408)):
        assert cd.network_error(e), e
    for e in (_Answer(404), _Answer(401), _Answer(403), ValueError("bad"), FileNotFoundError("gone"), KeyError("x"),
              OfflineModeIsEnabled("offline")):
        assert not cd.network_error(e), e


def test_the_download_names_the_records_commit_and_another_when_asked(tmp_path, monkeypatch):
    calls, revisions = [], []
    _fake_hub(monkeypatch, tmp_path, ["bench_artifacts/full/a.tar.zst"], calls, revisions=revisions)
    assert cd.main(["--data-dir", str(tmp_path), "--accept-changed"]) == 0
    assert revisions == [cd.REVISION, cd.REVISION] and len(cd.REVISION) == 40
    revisions.clear()
    head = tmp_path / "head"
    state = _fake_hub(monkeypatch, head, ["bench_artifacts/full/a.tar.zst"], calls, revisions=revisions)
    assert cd.main(["--data-dir", str(head), "--accept-changed", "--revision", "main"]) == 0
    assert revisions == [state.commit, state.commit]
    assert state.metadata_calls == [("main", cd.MANIFEST_NAME), (state.commit, "bench_artifacts/full/a.tar.zst")]


def test_only_a_network_error_is_tried_again(tmp_path, monkeypatch, capsys):
    arts = ["bench_artifacts/full/a.tar.zst", "bench_artifacts/full/b.tar.zst", "bench_artifacts/full/c.tar.zst"]
    calls, naps = [], []
    fail = {arts[0]: [ConnectionResetError("reset"), _Answer(503)],          # two network errors, then it comes
            arts[1]: [_Answer(404)],                                         # not held: no second try
            arts[2]: [TimeoutError("slow")] * cd.TRIES}                      # the network never mends
    _fake_hub(monkeypatch, tmp_path, arts, calls, fail=fail)
    monkeypatch.setattr(cd.time, "sleep", naps.append)
    assert cd.main(["--data-dir", str(tmp_path), "--accept-changed"]) == 1
    out = capsys.readouterr().out
    assert calls.count(arts[0]) == 3 and calls.count(arts[1]) == 1 and calls.count(arts[2]) == cd.TRIES
    assert (tmp_path / arts[0]).is_file() and not (tmp_path / arts[1]).exists() and not (tmp_path / arts[2]).exists()
    assert "1 staged, 2 failed" in out and f"FAILED {arts[1]} (_Answer: HTTP 404)" in out
    assert naps == [5, 10, 5, 10, 15]            # two pauses for the first file, three for the last, none for the 404


def test_a_manifest_that_cannot_be_fetched_ends_in_one_line(tmp_path, monkeypatch, capsys):
    calls = []
    _fake_hub(monkeypatch, tmp_path, [], calls, fail={cd.MANIFEST_NAME: [_Answer(404)]})
    assert cd.main(["--data-dir", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert calls == [cd.MANIFEST_NAME] and "could not fetch the manifest" in err and "Traceback" not in err


@pytest.mark.parametrize("etag_kind", ["sha256", "git-sha1"])
@pytest.mark.parametrize("same_size", [False, True])
def test_nonempty_corrupt_cache_is_forced_and_verified(tmp_path, monkeypatch, etag_kind, same_size):
    name = "bench_artifacts/full/a.tar.zst"
    calls = []
    state = _fake_hub(monkeypatch, tmp_path, [name], calls)
    state.etag_kind = etag_kind
    monkeypatch.setattr(cd, "MANIFEST_SHA256", hashlib.sha256(state.content[cd.MANIFEST_NAME]).hexdigest())
    dest = tmp_path / name
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"!" * (len(state.content[name]) if same_size else 3))
    assert cd.main(["--data-dir", str(tmp_path)]) == 0
    assert dest.read_bytes() == state.content[name]
    assert calls == [cd.MANIFEST_NAME, name] and state.force == [False, True]


def test_a_different_revision_revalidates_and_replaces_existing_archive(tmp_path, monkeypatch):
    name = "bench_artifacts/full/a.tar.zst"
    calls, revisions = [], []
    state = _fake_hub(monkeypatch, tmp_path, [name], calls, revisions=revisions)
    monkeypatch.setattr(cd, "MANIFEST_SHA256", hashlib.sha256(state.content[cd.MANIFEST_NAME]).hexdigest())
    assert cd.main(["--data-dir", str(tmp_path)]) == 0
    state.content[name] = b"!" * len(state.content[name])  # new bytes at the other commit, same length
    calls.clear()
    revisions.clear()
    state.metadata_calls.clear()
    assert cd.main(["--data-dir", str(tmp_path), "--revision", "main"]) == 0
    assert state.metadata_calls == [("main", cd.MANIFEST_NAME), (state.commit, name)]
    assert calls == [name] and revisions == [state.commit]
    assert (tmp_path / name).read_bytes() == state.content[name]


def test_invalid_download_gets_one_forced_replacement_then_retry_can_repair(tmp_path, monkeypatch, capsys):
    name = "bench_artifacts/full/a.tar.zst"
    calls = []
    state = _fake_hub(monkeypatch, tmp_path, [name], calls)
    state.corrupt[name] = b"broken download"
    assert cd.main(["--data-dir", str(tmp_path), "--accept-changed"]) == 1
    assert calls == [cd.MANIFEST_NAME, name, name] and state.force == [False, False, True]
    out = capsys.readouterr().out
    assert "0 staged, 1 failed" in out and "content does not match" in out
    assert "mismatched files are refreshed" in out
    state.corrupt.clear()
    calls.clear()
    state.force.clear()
    assert cd.main(["--data-dir", str(tmp_path), "--accept-changed"]) == 0
    assert calls == [name] and state.force == [True]
    assert (tmp_path / name).read_bytes() == state.content[name]


def test_failed_forced_replacement_is_reported_and_next_run_retries(tmp_path, monkeypatch, capsys):
    name = "bench_artifacts/full/a.tar.zst"
    calls = []
    state = _fake_hub(monkeypatch, tmp_path, [name], calls, fail={name: [_Answer(404)]})
    dest = tmp_path / name
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"invalid original")
    assert cd.main(["--data-dir", str(tmp_path), "--accept-changed"]) == 1
    assert state.force == [False, True] and dest.read_bytes() == b"invalid original"
    assert "0 staged, 1 failed" in capsys.readouterr().out
    assert cd.main(["--data-dir", str(tmp_path), "--accept-changed"]) == 0
    assert state.force[-1] is True and dest.read_bytes() == state.content[name]


def test_corrupt_manifest_is_repaired_before_the_record_digest_gate(tmp_path, monkeypatch):
    calls = []
    state = _fake_hub(monkeypatch, tmp_path, [], calls)
    monkeypatch.setattr(cd, "MANIFEST_SHA256", hashlib.sha256(state.content[cd.MANIFEST_NAME]).hexdigest())
    (tmp_path / cd.MANIFEST_NAME).write_bytes(b"broken manifest")
    assert cd.main(["--data-dir", str(tmp_path)]) == 0
    assert calls == [cd.MANIFEST_NAME] and state.force == [True]


def test_metadata_failure_cannot_count_cached_archive_as_staged(tmp_path, monkeypatch, capsys):
    name = "bench_artifacts/full/a.tar.zst"
    calls = []
    state = _fake_hub(monkeypatch, tmp_path, [name], calls)
    assert cd.main(["--data-dir", str(tmp_path), "--accept-changed"]) == 0
    capsys.readouterr()
    calls.clear()
    state.metadata_fail[name] = [_Answer(404)]
    assert cd.main(["--data-dir", str(tmp_path), "--accept-changed"]) == 1
    assert calls == [] and "0 staged, 1 failed" in capsys.readouterr().out


def test_network_metadata_errors_use_the_same_bounded_retry_policy(tmp_path, monkeypatch):
    calls, naps = [], []
    state = _fake_hub(monkeypatch, tmp_path, [], calls)
    state.metadata_fail[cd.MANIFEST_NAME] = [TimeoutError("slow")] * cd.TRIES
    monkeypatch.setattr(cd.time, "sleep", naps.append)
    assert cd.main(["--data-dir", str(tmp_path)]) == 1
    assert len(state.metadata_calls) == cd.TRIES and calls == [] and naps == [5, 10, 15]


@pytest.mark.parametrize("metadata", [types.SimpleNamespace(),
    types.SimpleNamespace(commit_hash=cd.REVISION, etag="opaque", size=4),
    types.SimpleNamespace(commit_hash="b" * 40, etag="c" * 64, size=4)])
def test_unknown_metadata_or_wrong_commit_is_refused(metadata):
    got, error = cd.metadata_for(lambda _: metadata, lambda *a, **k: "url", "archive", cd.REVISION)
    assert got is None and isinstance(error, ValueError)


def test_manifest_cannot_stage_a_path_outside_the_data_folder(tmp_path, monkeypatch):
    calls = []
    _fake_hub(monkeypatch, tmp_path, ["../outside.tar.zst"], calls)
    assert cd.main(["--data-dir", str(tmp_path), "--accept-changed"]) == 1
    assert calls == [cd.MANIFEST_NAME] and not (tmp_path.parent / "outside.tar.zst").exists()
