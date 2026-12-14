"""binding_backbone/registry.py: the rows of models.json, and the files of the models inside the package.

The tests that read a checkpoint or a corpus are skipped when those files are not inside the package."""
import hashlib
import json

import pytest
import torch

from binding_backbone import registry
from binding_backbone.registry import default_model, model_file, model_row, models, record_file, sha256_of

INSIDE = models(in_package=True)
OUTSIDE = models(in_package=False)
PRESENT = all((registry.HERE / r["checkpoint"]).is_file() and (registry.HERE / r["corpus"]).is_file() for r in INSIDE)
needs_files = pytest.mark.skipif(not PRESENT, reason="the models and corpora are not inside the package")


def test_the_registry_lists_every_model_once_with_the_default_first():
    rows = models()
    names = [r["name"] for r in rows]
    assert len(names) == len(set(names)) == len(INSIDE) + len(OUTSIDE)
    assert names[0] == default_model() == "mix/1337" and model_row()["name"] == "mix/1337"
    assert [r["name"] for r in INSIDE] == ["mix/1337", "mix/1338", "mix/1339", "one-gap-55/1337", "one-gap-55/1338",
                                           "one-gap-55/1339"]
    for r in rows:
        assert {"name", "recipe", "what", "arm", "seed", "in_package", "checkpoint", "sha256", "bytes", "corpus",
                "corpus_sha256_lf", "gaps", "training", "record", "claim"} <= set(r)
        assert len(r["sha256"]) == 64 and r["name"].startswith(r["recipe"] + "/" + str(r["seed"]))
        if r["run_manifest"]:
            assert len(r["run_manifest_sha256_lf"]) == 64
        else:
            assert r["run_manifest_sha256_lf"] is None
    rows[0]["name"] = "changed"                          # a caller gets copies
    assert models()[0]["name"] == "mix/1337"


def test_the_claims_of_the_six_models_inside_the_package():
    alone = {r["name"]: {gap: c["necessary_alone"] for gap, c in r["claim"]["every_head_alone"].items()} for r in INSIDE}
    assert {r["name"]: r["claim"]["route"] for r in INSIDE} == {
        "mix/1337": "relay", "mix/1338": "relay", "mix/1339": "relay",
        "one-gap-55/1337": "direct", "one-gap-55/1338": "direct", "one-gap-55/1339": "direct"}
    assert alone["one-gap-55/1338"] == {"55": ["L0H1", "L0H2"]}            # two heads, each necessary alone
    assert alone["one-gap-55/1337"] == {"55": ["L0H1"]} and alone["one-gap-55/1339"] == {"55": ["L0H5"]}
    assert set(alone["mix/1337"]) == {"23", "55", "119", "167", "235"}
    assert all(heads == ["L3H5"] for heads in alone["mix/1337"].values())  # one reader carries every gap
    assert all(heads == ["L3H1"] for heads in alone["mix/1338"].values())
    assert alone["mix/1339"] == {"23": [], "55": ["L2H0"], "119": ["L2H0"], "167": ["L2H0"], "235": ["L2H0"]}
    assert all(c["learned"] for r in INSIDE for c in r["claim"]["every_head_alone"].values())


def test_a_wrong_name_or_part_is_refused_with_the_choices():
    with pytest.raises(ValueError, match="one-gap-55/1338"):
        model_row("mix/1")
    with pytest.raises(ValueError, match="run_manifest"):
        model_file(part="weights")
    with pytest.raises(ValueError, match=r"\[55\] only"):
        record_file("one-gap-55/1338", 235)
    with pytest.raises(ValueError, match="no result file"):
        record_file(OUTSIDE[0]["name"], 55)


def test_a_model_outside_the_package_says_what_to_put_where(monkeypatch):
    row = OUTSIDE[0]
    monkeypatch.delenv(registry.ENV, raising=False)
    with pytest.raises(FileNotFoundError) as e:
        model_file(row["name"])
    assert row["sha256"] in str(e.value) and registry.ENV in str(e.value) and row["checkpoint"] in str(e.value)


def test_a_file_from_elsewhere_is_checked_against_the_row(tmp_path, monkeypatch):
    row = OUTSIDE[0]
    with pytest.raises(FileNotFoundError, match="no file at"):
        model_file(row["name"], folder=tmp_path)
    for part in ("checkpoint", "corpus", "run_manifest"):
        target = tmp_path / row[part]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"not the file\r\n")
        with pytest.raises(ValueError, match="sha256"):
            model_file(row["name"], part, folder=tmp_path)
    # a file with the right bytes is taken, from folder= or from the environment variable
    good = b"line one\nline two\n"
    digest = hashlib.sha256(good).hexdigest()
    fake = dict(row, sha256=digest, corpus_sha256_lf=digest, run_manifest_sha256_lf=digest)
    monkeypatch.setattr(registry, "model_row", lambda name=None: dict(fake))
    (tmp_path / row["checkpoint"]).write_bytes(good)
    (tmp_path / row["corpus"]).write_bytes(good.replace(b"\n", b"\r\n"))       # a Windows checkout of the corpus
    assert model_file(row["name"], folder=tmp_path) == tmp_path / row["checkpoint"]
    monkeypatch.setenv(registry.ENV, str(tmp_path))
    assert model_file(row["name"], "corpus") == tmp_path / row["corpus"]
    manifest = tmp_path / row["run_manifest"]
    manifest.write_bytes(good.replace(b"\n", b"\r\n"))
    assert model_file(row["name"], "run_manifest") == manifest


def test_sha256_with_lf_endings_is_the_same_for_both_checkouts(tmp_path):
    (tmp_path / "lf").write_bytes(b"a\nb\n")
    (tmp_path / "crlf").write_bytes(b"a\r\nb\r\n")
    assert sha256_of(tmp_path / "lf", lf=True) == sha256_of(tmp_path / "crlf", lf=True) == sha256_of(tmp_path / "lf")
    assert sha256_of(tmp_path / "crlf") != sha256_of(tmp_path / "lf")


@needs_files
@pytest.mark.parametrize("row", INSIDE, ids=[r["name"] for r in INSIDE])
def test_a_model_inside_the_package_is_the_file_its_row_names(row):
    name, training = row["name"], row["training"]
    path = model_file(name)
    assert sha256_of(path) == row["sha256"] and path.stat().st_size == row["bytes"]
    assert sha256_of(model_file(name, "corpus"), lf=True) == row["corpus_sha256_lf"]
    assert sorted(int(s) for s in row["record"]) == ([55, 235] if row["recipe"] == "mix" else [55])
    assert all(record_file(name, int(s)).is_file() for s in row["record"])
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    assert len(checkpoint["val_session_ids"]) == training["held_out_documents"]
    assert len(checkpoint["train_session_ids"]) == training["trained_on_documents"]
    assert checkpoint["best_val_step"] == training["best_val_step"]
    if row["run_manifest"] is None:
        assert training["settings_from"] == "loss log" and "provenance" in row
        with pytest.raises(FileNotFoundError, match="no run manifest"):
            model_file(name, "run_manifest")
        return
    manifest = json.loads(model_file(name, "run_manifest").read_text(encoding="utf-8"))
    assert sha256_of(model_file(name, "run_manifest"), lf=True) == row["run_manifest_sha256_lf"]
    assert manifest["seeds"]["args_seed"] == row["seed"] and manifest["seeds"]["split_seed"] == training["split_seed"]
    assert {k: manifest["training"][k] for k in ("steps", "batch_size", "lr", "grad_clip", "val_fraction")} == \
           {k: training[k] for k in ("steps", "batch_size", "lr", "grad_clip", "val_fraction")}
    assert manifest["timestamp"][:10] == training["trained"]
    crlf = model_file(name, "corpus").read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    assert hashlib.sha256(crlf).hexdigest() == manifest["data"][0]["sha256"]     # the run's digest, a CRLF checkout
