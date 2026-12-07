"""binding_backbone/files.py: the paths of the shipped files, load(), Documents and its donor rules.

The donor rules run on small hand-made Documents; the tests that read the shipped model and corpus are skipped when
those files are not inside the package."""
from pathlib import Path

import pytest
import torch

from binding_backbone import files
from binding_backbone.registry import models
from binding_backbone.files import (Documents, checkpoint_path, corpus_matches_training_run, corpus_path, load,
                                    read_corpus, read_record, record_path, run_manifest_path)

PRESENT = all(p.is_file() for p in (checkpoint_path(), run_manifest_path(), corpus_path(), record_path(235),
                                    record_path(55)))
needs_files = pytest.mark.skipif(not PRESENT, reason="the model, corpus and record files are not inside the package")


def docs_of(tags, length=6, query=3):
    n = len(tags)
    ids = torch.arange(n * length).reshape(n, length) % 250
    return Documents(separation=query - 8, query=query, ids=ids, tags=tuple(tags), texts=("",) * n,
                     names=tuple(str(i) for i in range(n)))


def test_donor_rules_pick_the_right_tags():
    d = docs_of("AABBCCDDAB")
    for rule, want in (("next", dict(zip("ABCD", "BCDA"))), ("previous", dict(zip("ABCD", "DABC")))):
        donors = d.donors(rule)
        assert donors.dtype == torch.long and donors.shape == (10,)
        assert [d.tags[j] for j in donors.tolist()] == [want[t] for t in d.tags]
    assert all(d.tags[j] != t for t, j in zip(d.tags, d.donors("other", seed=3).tolist()))
    assert all(d.tags[j] == t and j != i for i, (t, j) in enumerate(zip(d.tags, d.donors("same").tolist())))
    chosen = d.donors({"A": "D"})
    assert all(d.tags[j] == "D" if t == "A" else j == i for i, (t, j) in enumerate(zip(d.tags, chosen.tolist())))


def test_donor_draws_follow_the_seed():
    d = docs_of("ABCD" * 6)
    assert torch.equal(d.donors("other", seed=1), d.donors("other", seed=1))
    assert any(not torch.equal(d.donors("next", seed=s), d.donors("next", seed=0)) for s in range(1, 6))
    assert d.donors("same").tolist() != list(range(24))


def test_donor_refusals():
    d = docs_of("AABB")
    for rule in ("sideways", {"A": "C"}, {"E": "A"}):
        with pytest.raises(ValueError):
            d.donors(rule)


def test_documents_know_their_answer_and_tags():
    d = docs_of("BAB", length=8, query=5)
    assert len(d) == 3 and d.answer_pos == 6
    assert torch.equal(d.answers, d.ids[:, 6])
    assert d.by_tag() == {"A": [1], "B": [0, 2]}
    assert d.tag_pos == 8


def test_paths_point_inside_the_package():
    package = Path(files.__file__).resolve().parent
    for path in (checkpoint_path(), run_manifest_path(), corpus_path(), record_path(235), record_path(55)):
        assert package in path.parents


def test_refusals(tmp_path):
    with pytest.raises(FileNotFoundError, match="no file"):
        read_corpus(tmp_path / "nothing.jsonl")
    with pytest.raises(ValueError):
        record_path(99)
    with pytest.raises(ValueError):
        load(split="validation")


@pytest.fixture(scope="module")
def loaded():
    return load()


@needs_files
def test_load_returns_the_model_and_the_held_out_documents(loaded):
    model, tokenizer, documents = loaded
    assert not model.training and model.config["n_layers"] == 4
    assert sorted(documents) == [23, 55, 119, 167, 235]
    held_out = set(torch.load(checkpoint_path(), map_location="cpu", weights_only=True)["val_session_ids"])
    assert sum(len(d) for d in documents.values()) == len(held_out)
    for sep, d in documents.items():
        assert d.separation == sep and d.query == sep + 8 and d.ids.shape[1] == d.query + 4
        assert set(d.names) <= held_out
        assert d.ids[:, d.tag_pos].tolist() == [ord(t) for t in d.tags]
        assert d.answers.tolist() == [ord(t.lower()) for t in d.tags]
        assert tokenizer.decode(d.ids[0].tolist()) == d.texts[0]
        assert sorted(d.by_tag()) == ["A", "B", "C", "D"]


@needs_files
def test_the_splits_cover_the_corpus(loaded):
    totals = {split: sum(len(d) for d in load(split=split)[2].values()) for split in ("trained_on", "all")}
    held_out = sum(len(d) for d in loaded.documents.values())
    assert held_out + totals["trained_on"] == totals["all"] == len(read_corpus()) == 6000


@needs_files
def test_the_shipped_files_read():
    assert corpus_matches_training_run()
    assert read_record(235)["n_docs"] == 241 and read_record(55)["n_docs"] == 259


# ------------------------------------------------------------------------------------ models by name (0.4.0)

INSIDE = models(in_package=True)
ALL_PRESENT = all((files.HERE / r["checkpoint"]).is_file() and (files.HERE / r["corpus"]).is_file() for r in INSIDE)
needs_models = pytest.mark.skipif(not ALL_PRESENT, reason="the models and corpora are not inside the package")


def test_the_first_argument_of_load_is_a_name_not_a_split():
    with pytest.raises(ValueError, match=r"load\(split='trained_on'\)"):
        load("trained_on")
    with pytest.raises(ValueError, match="one-gap-55/1338"):          # an unknown name lists the names
        load("mix")


def test_paths_follow_the_name():
    package = Path(files.__file__).resolve().parent
    assert checkpoint_path() == checkpoint_path("mix/1337") == package / "backbone" / "checkpoint.pt"
    assert package in checkpoint_path("one-gap-55/1338").parents
    assert corpus_path("one-gap-55/1338").name == "binding_rigid_v1.jsonl" != corpus_path().name
    assert corpus_path("mix/1339") == corpus_path()                    # the three mix models share one corpus
    assert record_path(55, "one-gap-55/1338").name == "a55_s1338.json"
    assert record_path(235, "mix/1338").name == "c235_s1338.json"
    with pytest.raises(ValueError, match=r"\[55\] only"):
        record_path(235, "one-gap-55/1338")
    with pytest.raises(FileNotFoundError, match="no run manifest"):
        run_manifest_path("one-gap-55/1338")
    outside = models(in_package=False)[0]["name"]
    with pytest.raises(FileNotFoundError, match="not inside this package"):
        checkpoint_path(outside)
    with pytest.raises(ValueError, match="no result file"):
        record_path(55, outside)


@needs_models
@pytest.mark.parametrize("row", INSIDE, ids=[r["name"] for r in INSIDE])
def test_every_model_inside_the_package_loads_with_its_own_documents(row):
    model, tokenizer, documents = load(row["name"])
    assert not model.training and sorted(documents) == row["gaps"]
    assert sum(len(d) for d in documents.values()) == row["training"]["held_out_documents"]
    stored = torch.load(checkpoint_path(row["name"]), map_location="cpu", weights_only=True)
    for sep, d in documents.items():
        assert d.query == sep + 8 and set(d.names) <= set(stored["val_session_ids"])
        assert d.answers.tolist() == [ord(t.lower()) for t in d.tags]
    rows = read_corpus(name=row["name"])
    assert len(rows) == row["training"]["held_out_documents"] + row["training"]["trained_on_documents"]
    # a checkpoint that does not carry its split is split the way the run was
    held, trained = files._split_ids(row, {}, rows)
    assert held == set(stored["val_session_ids"]) and trained == set(stored["train_session_ids"])


@needs_models
def test_each_manifest_inside_the_package_names_its_corpus(monkeypatch):
    with_manifest = [r["name"] for r in INSIDE if r["run_manifest"]]
    assert with_manifest == ["mix/1337", "mix/1338", "mix/1339", "one-gap-55/1337"]
    for name in with_manifest:
        assert corpus_matches_training_run(name=name)
        assert files.read_run_manifest(name)["seeds"]["args_seed"] == int(name.split("/")[1])   # the record's key
    assert not corpus_matches_training_run(corpus_path("one-gap-55/1337"))        # another corpus than the default's
    # a manifest written by this package's trainer holds the digest of the file with LF line endings
    from binding_backbone.registry import sha256_of
    lf = sha256_of(corpus_path(), lf=True)
    monkeypatch.setattr(files, "read_run_manifest", lambda name=None, folder=None: {"data": {"sha256_lf": lf}})
    assert corpus_matches_training_run()
    monkeypatch.setattr(files, "read_run_manifest", lambda name=None, folder=None: {"data": {"sha256_lf": "0" * 64}})
    assert not corpus_matches_training_run()


# ------------------------------------------------------------------------------------ documents moved k bytes later

def text_docs(per_tag=3, query=20):
    tags = tuple(t for t in "ABCD" for _ in range(per_tag))
    texts = tuple("." * 8 + t + str(i % 10) * (query - 8) + t.lower() + "!!" for i, t in enumerate(tags))
    ids = torch.tensor([[ord(c) for c in t] for t in texts], dtype=torch.long)
    return Documents(separation=query - 8, query=query, ids=ids, tags=tags, texts=texts,
                     names=tuple(f"d{i}" for i in range(len(tags))))


@pytest.mark.parametrize("k", [0, 1, 7, 30])
def test_a_moved_document_is_the_same_document_k_bytes_later(k):
    d = text_docs()
    s = d.shifted(k)
    assert (s.query, s.tag_pos, s.separation, s.tags, s.names) == (d.query + k, 8 + k, d.separation, d.tags, d.names)
    assert s.ids.shape == (len(d), k + d.query + 2)                 # the filler after the answer is cut
    assert torch.equal(s.ids[:, k:], d.ids[:, :d.query + 2]) and torch.equal(s.answers, d.answers)
    assert s.ids[:, s.tag_pos].tolist() == [ord(t) for t in d.tags]
    assert all(text == "".join(chr(c) for c in row) for text, row in zip(s.texts, s.ids.tolist()))
    assert torch.equal(d.ids, text_docs().ids)                      # the documents moved are left as they were


def test_what_goes_in_front_is_the_end_of_the_documents_that_follow():
    d = text_docs()
    n, one = len(d), len(d.texts[0]) + 2
    for i in (0, 5, n - 1):
        stream = "\n\n".join(d.texts[(i + j) % n] for j in range(1, 6)) + "\n\n"
        for k in (3, one, 5 * one):
            assert d.shifted(k).texts[i][:k] == stream[-k:]
    assert d.shifted(2).texts[0][:2] == "\n\n"                       # the blank line the stream puts between documents
    # longer than five documents: further documents go before the five, which stay where they were
    far = d.shifted(5 * one + 30)
    assert far.ids.shape[1] == 5 * one + 30 + d.query + 2
    assert torch.equal(far.ids[:, 30:], d.shifted(5 * one).ids)
    assert far.texts[0][:30] == (d.texts[7 % n] + "\n\n" + d.texts[6 % n] + "\n\n")[-30:]    # the 7th, then the 6th
    spaces = d.shifted(9, fill="spaces")
    assert (spaces.ids[:, :9] == 32).all() and torch.equal(spaces.ids[:, 9:], d.ids[:, :d.query + 2])


def test_moving_refusals():
    d = text_docs()
    for k in (-1, 1.5, True, "3"):
        with pytest.raises(ValueError, match="whole number"):
            d.shifted(k)
    with pytest.raises(ValueError, match="fill"):
        d.shifted(3, fill="zeros")
    with pytest.raises(ValueError, match="do not carry their texts"):
        docs_of("ABCD").shifted(3)


@needs_files
def test_a_moved_document_fits_the_models_window(loaded):
    """The longest move leaves the model exactly its 256 bytes to read, and the knock-outs run on it."""
    from binding_backbone import KnockOuts
    model, _, documents = loaded
    d = documents[23]
    assert d.shifted(0).ids.shape[1] == d.query + 2
    s = d.shifted(255 - d.query)
    probe = KnockOuts(model, s.ids, s.query)
    assert probe.x.shape[1] == s.query + 1 == 256 and probe.shortcut
    assert 0.0 <= probe.surprisal() < 20.0
