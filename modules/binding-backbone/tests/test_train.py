"""binding_backbone/train.py on a model small enough for a test: the split, the windows, the loop and what it saves.

Whether this loop gives the weights of the research record's loop is tested in the record, which has both."""
import json
import random

import pytest
import torch

from binding_backbone import generate, registry, train as trainer
from binding_backbone.model import TinyTransformer
from binding_backbone.registry import model_file, models
from binding_backbone.train import split, train, Windows

SMALL = {"d_model": 32, "n_layers": 2, "n_heads": 2, "seq_len": 32}
PRESENT = all((registry.HERE / r["checkpoint"]).is_file() for r in models(in_package=True))
needs_files = pytest.mark.skipif(not PRESENT, reason="the models are not inside the package")


def small_docs(n=14):
    return generate.make(n, 1, seed=5)


def quiet(*_):
    pass


def test_the_split_holds_out_a_fifth_by_its_own_seed():
    docs = generate.make(37, 1, seed=2)
    trained_on, held_out = split(docs)
    order = list(range(37))
    random.Random(42).shuffle(order)
    assert [d["id"] for d in held_out] == [docs[i]["id"] for i in sorted(order[:7])]
    assert len(trained_on) == 30 and not {d["id"] for d in trained_on} & {d["id"] for d in held_out}
    assert len(split(docs[:2])[1]) == 1                   # never nothing


def test_windows_are_every_stretch_of_the_joined_stream():
    docs = small_docs(3)
    stream = "\n\n".join(d["tokens"] for d in docs).encode()
    w = Windows(docs, seq_len=10)
    assert len(w) == len(stream) - 10 and w.names == [d["id"] for d in docs]
    x, y = w[4]
    assert x.dtype == torch.long and x.tolist() == list(stream[4:14]) and y.tolist() == list(stream[5:15])
    with pytest.raises(ValueError, match="not more than one window"):
        Windows(docs[:1], seq_len=500)


def test_a_run_is_fixed_by_its_seed_and_saves_the_lowest_validation(tmp_path):
    docs = small_docs()
    a = train(docs, seed=7, steps=130, device="cpu", batch_size=4, val_every=20, model_settings=SMALL, log=quiet)
    b = train(docs, seed=7, steps=130, device="cpu", batch_size=4, val_every=20, model_settings=SMALL, log=quiet)
    c = train(docs, seed=8, steps=130, device="cpu", batch_size=4, val_every=20, model_settings=SMALL, log=quiet)
    assert all(torch.equal(a["model_state"][k], b["model_state"][k]) for k in a["model_state"])
    assert any(not torch.equal(a["model_state"][k], c["model_state"][k]) for k in a["model_state"])
    assert a["val_session_ids"] == c["val_session_ids"]   # the seed does not move the split

    summary = train(docs, seed=7, steps=130, out=tmp_path, device="cpu", batch_size=4, val_every=20,
                    model_settings=SMALL, log=quiet, recipe="a test")
    saved = torch.load(tmp_path / "checkpoint.pt", map_location="cpu", weights_only=True)
    losses = json.loads((tmp_path / "losses.json").read_text(encoding="utf-8"))
    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert all(torch.equal(saved["model_state"][k], a["model_state"][k]) for k in a["model_state"])
    assert [s for s, _ in losses["val_losses"]] == [20, 40, 60, 80, 100, 120, 130] and len(losses["train_losses"]) == 130
    lowest = min(losses["val_losses"], key=lambda sv: sv[1])
    assert saved["best_val_step"] == summary["best_val_step"] == lowest[0] and saved["best_val_loss"] == lowest[1]
    assert saved["final_step"] == 130 and saved["config"]["d_model"] == 32
    assert manifest["seeds"]["seed"] == 7 and manifest["seeds"]["split_seed"] == 42
    assert manifest["data"] == {"documents": len(docs), "sha256_lf": generate.sha256(docs)}
    model = TinyTransformer(**saved["config"])            # the layout load() reads
    model.load_state_dict(saved["model_state"])
    assert losses["train_losses"][-1] < losses["train_losses"][0]


def test_a_shorter_validation_changes_no_training_step():
    docs = small_docs()
    kw = dict(seed=3, steps=100, device="cpu", batch_size=4, val_every=10, model_settings=SMALL, log=quiet)
    full, capped = train(docs, **kw), train(docs, val_batches=1, **kw)
    assert full["train_losses"] == capped["train_losses"] and len(full["train_losses"]) == 100
    assert [s for s, _ in full["val_losses"]] == [s for s, _ in capped["val_losses"]]
    assert [v for _, v in full["val_losses"]] != [v for _, v in capped["val_losses"]]   # it read fewer windows
    # a run that validates at other steps is another run: each validation takes a draw from the random stream
    other = train(docs, **dict(kw, val_every=7))
    assert other["train_losses"] != full["train_losses"]


def test_the_command_line_names_the_recipes_and_refuses_a_full_folder(tmp_path):
    (tmp_path / "kept.txt").write_text("x")
    with pytest.raises(SystemExit):
        trainer.main(["mix", "--seed", "1", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        trainer.main(["one-gap-235", "--seed", "1", "--out", str(tmp_path / "new")])
    assert trainer.STEPS["mix"] == 6000 and trainer.STEPS["one-gap-55"] == 2000
    assert set(trainer.STEPS) <= set(generate.recipe_names())


@needs_files
@pytest.mark.parametrize("row", [r for r in models(in_package=True) if r["run_manifest"]],
                         ids=lambda r: r["name"])
def test_the_recipe_is_the_one_a_shipped_models_manifest_records(row):
    manifest = json.loads(model_file(row["name"], "run_manifest").read_text(encoding="utf-8"))
    assert manifest["training"]["steps"] == trainer.STEPS[row["recipe"]]
    assert (manifest["training"]["batch_size"], manifest["training"]["lr"], manifest["training"]["grad_clip"]) == \
           (16, 3e-4, 1.0)
    assert manifest["training"]["val_fraction"] == trainer.VAL_FRACTION
    assert manifest["seeds"]["split_seed"] == trainer.SPLIT_SEED
    assert {k: manifest["config"][k] for k in trainer.MODEL} == trainer.MODEL
    checkpoint = torch.load(model_file(row["name"]), map_location="cpu", weights_only=True)
    trained_on, held_out = split(generate.documents(row["recipe"]))
    assert checkpoint["val_session_ids"] == [d["id"] for d in held_out]
    assert checkpoint["train_session_ids"] == [d["id"] for d in trained_on]


def test_a_run_is_read_back_with_its_own_held_out_documents(tmp_path, monkeypatch):
    """`load_run` on the folder a training run wrote: the model, and the documents the run held out, grouped as
    `load` groups them, ready for a knock-out."""
    from binding_backbone import KnockOuts, load_run
    docs = generate.documents("one-gap-55")
    wide = dict(SMALL, seq_len=96)                        # a window that holds a 55 byte document whole
    train(docs, seed=3, steps=6, out=tmp_path, device="cpu", batch_size=4, val_every=3, val_batches=1,
          model_settings=wide, log=quiet, recipe="one-gap-55")
    saved = torch.load(tmp_path / "checkpoint.pt", map_location="cpu", weights_only=True)
    model, tokenizer, documents = load_run(tmp_path)
    assert list(documents) == [55] and set(documents[55].names) == set(saved["val_session_ids"])
    assert len(documents[55]) == 600 and len(load_run(tmp_path, split="trained_on")[2][55]) == 2400
    assert all(torch.equal(model.state_dict()[k], saved["model_state"][k]) for k in saved["model_state"])
    d = documents[55]
    probe = KnockOuts(model, d.ids, d.query)
    assert 0.0 < probe.surprisal() < 10.0 and len(probe.sweep()) == 4
    with pytest.raises(ValueError, match="split must be one of"):
        load_run(tmp_path, split="validation")
    with pytest.raises(FileNotFoundError, match="no run_manifest.json"):
        load_run(tmp_path / "nothing")
    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(generate, "sha256", lambda docs: "0" * 64)
    with pytest.raises(ValueError, match="is not the one the run"):
        load_run(tmp_path)
    changed = dict(manifest, recipe="mix-keyg")
    (tmp_path / "run_manifest.json").write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="run metadata differs"):
        load_run(tmp_path)


def test_swapped_runs_and_unbound_legacy_pairs_are_refused(tmp_path):
    from binding_backbone import load_run
    first, second = tmp_path / "first", tmp_path / "second"
    docs = small_docs()
    renamed = [dict(d, tokens=d["tokens"].replace("f", "g")) for d in docs]
    assert generate.sha256(renamed) != generate.sha256(docs)
    for out, corpus, recipe in ((first, docs, "mix"), (second, renamed, "mix-keyg")):
        train(corpus, seed=3, steps=1, out=out, device="cpu", batch_size=4, val_every=1, val_batches=1,
              model_settings=SMALL, log=quiet, recipe=recipe)
    (first / "run_manifest.json").write_bytes((second / "run_manifest.json").read_bytes())
    with pytest.raises(ValueError, match="checkpoint sha256 differs"):
        load_run(first)
    # Even copying the checkpoint digest into the swapped manifest does not bind its training metadata.
    manifest_path = first / "run_manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["checkpoint_sha256"] = registry.sha256_of(first / "checkpoint.pt")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="run metadata differs"):
        load_run(first)
    del manifest["checkpoint_sha256"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="unbound.*original trainer version"):
        load_run(first)


def test_a_negative_step_count_is_refused_and_nothing_is_written(tmp_path, capsys):
    """A negative `--steps` once ended with exit 0 and left a checkpoint that `load_run` could not read."""
    out = tmp_path / "run"
    with pytest.raises(SystemExit) as stop:
        trainer.main(["one-gap-55", "--seed", "3", "--out", str(out), "--steps", "-5", "--device", "cpu"])
    assert stop.value.code == 2 and "--steps is -5" in capsys.readouterr().err and not out.exists()


def test_the_docstrings_window_counts_are_those_of_the_held_out_streams():
    for recipe, count in (("mix", "155,650"), ("mix-loose", "155,650"), ("one-gap-55", "41,142"),
                          ("one-gap-55-loose", "41,142")):
        assert f"{len(Windows(split(generate.documents(recipe))[1])):,}" == count and count in trainer.__doc__
