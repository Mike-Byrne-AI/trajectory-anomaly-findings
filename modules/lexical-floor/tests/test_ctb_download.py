"""lexical_floor/ctb_download.py, offline: a stand-in for huggingface_hub writes the files, so no network is touched."""
import hashlib
import sys
import types

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from lexical_floor import ctb_download as cd  # noqa: E402


def _fake_hub(monkeypatch, root, artifacts, calls, fail=None, revisions=None):
    def hf_hub_download(dataset, name, repo_type, local_dir, revision=None):
        assert dataset == cd.DATASET and repo_type == "dataset"
        calls.append(name)
        if revisions is not None:
            revisions.append(revision)
        if fail and fail.get(name):
            raise fail[name].pop(0)
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if name == cd.MANIFEST_NAME:
            pd.DataFrame({"traj_id": [f"t{i}" for i in range(len(artifacts))] + ["none"],
                          "artifact_path": artifacts + [None]}).to_parquet(dest)
        else:
            dest.write_bytes(b"artifact " + name.encode())
        return str(dest)
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=hf_hub_download))


def test_sha256_file_reads_in_blocks(tmp_path):
    p = tmp_path / "x"
    p.write_bytes(b"a" * (3 << 20))
    assert cd.sha256_file(p) == hashlib.sha256(b"a" * (3 << 20)).hexdigest()


def test_a_changed_manifest_stops_the_download(tmp_path, monkeypatch, capsys):
    calls = []
    _fake_hub(monkeypatch, tmp_path, ["bench_artifacts/full/a.tar.zst"], calls)
    assert cd.main(["--data-dir", str(tmp_path)]) == 3
    assert calls == [cd.MANIFEST_NAME] and "the dataset has changed" in capsys.readouterr().out


def test_accepted_it_stages_every_listed_artifact_and_skips_them_the_second_time(tmp_path, monkeypatch):
    arts = ["bench_artifacts/full/a.tar.zst", "bench_artifacts/full/b.tar.zst"]
    calls = []
    _fake_hub(monkeypatch, tmp_path, arts, calls)
    assert cd.main(["--data-dir", str(tmp_path), "--accept-changed"]) == 0
    assert calls == [cd.MANIFEST_NAME] + arts and all((tmp_path / a).is_file() for a in arts)
    calls.clear()
    assert cd.main(["--data-dir", str(tmp_path), "--accept-changed"]) == 0
    assert calls == [cd.MANIFEST_NAME]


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
    _fake_hub(monkeypatch, head, ["bench_artifacts/full/a.tar.zst"], calls, revisions=revisions)
    assert cd.main(["--data-dir", str(head), "--accept-changed", "--revision", "main"]) == 0
    assert revisions == ["main", "main"]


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
