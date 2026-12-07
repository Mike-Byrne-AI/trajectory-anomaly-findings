"""binding_backbone/generate.py: the corpora made again from their seeds, held to the digests in models.json."""
import json

import pytest

from binding_backbone import generate, registry
from binding_backbone.generate import as_text, documents, gap_of, make, recipe_names, recorded, sha256, write
from binding_backbone.registry import models

IN_PACKAGE = {row["recipe"]: row["corpus"] for row in models(in_package=True)}


def test_the_filler_counts_give_the_five_gaps():
    assert [gap_of(n) for n in generate.MIX_FILLERS] == [23, 55, 119, 167, 235]
    assert gap_of(14, key_letter="g") == 235 and gap_of(3) == 55


@pytest.mark.parametrize("recipe", recipe_names())
def test_a_recipe_gives_the_corpus_its_models_were_trained_on(recipe):
    docs = documents(recipe)
    assert sha256(docs) == recorded()[recipe]
    n = generate.RECIPES[recipe.removesuffix("-loose")]["n"]
    assert len(docs) == n and len({d["id"] for d in docs}) == n


def test_every_recipe_in_the_registry_can_be_made():
    assert set(recorded()) == set(recipe_names())


def test_a_document_has_its_tag_at_byte_8_and_its_answer_after_the_gap():
    docs = documents("mix")
    assert {d["ref_pos"] - d["tag_pos"] for d in docs} == {23, 55, 119, 167, 235}
    for d in docs[:200]:
        text = d["tokens"]
        assert d["tag_pos"] == 8 and text[8] == d["tag"] and text[d["ref_pos"]] == '"'
        assert text[d["ref_pos"] + 1] == d["payload"] == d["tag"].lower()
        assert len(text) == d["ref_pos"] + 4 and d["sep"] == d["ref_pos"] - 8
        assert json.loads(text)["v"] == d["payload"]


def test_a_loose_corpus_differs_from_its_rigid_twin_in_the_answer_byte_alone():
    for recipe in generate.LOOSE:
        rigid, loose = documents(recipe), documents(recipe + "-loose")
        assert len(rigid) == len(loose)
        differ = 0
        for r, l in zip(rigid, loose):
            a, b = r["tokens"], l["tokens"]
            assert len(a) == len(b) and r["tag"] == l["tag"] and r["ref_pos"] == l["ref_pos"]
            assert a[:r["ref_pos"] + 1] == b[:r["ref_pos"] + 1] and a[r["ref_pos"] + 2:] == b[r["ref_pos"] + 2:]
            differ += r["payload"] != l["payload"]
        assert 0.70 < differ / len(rigid) < 0.80         # the loose answer is one of four letters at random
        same = sum(l["payload"] == l["tag"].lower() for l in loose) / len(loose)
        assert 0.20 < same < 0.30


def test_the_renamed_key_corpus_is_the_mix_with_one_letter_changed():
    mix, keyg = documents("mix"), documents("mix-keyg")
    for a, b in zip(mix[:300], keyg[:300]):
        assert len(a["tokens"]) == len(b["tokens"]) and a["tag"] == b["tag"]
        changed = [i for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"])) if x != y]
        assert len(changed) == a["n_filler"] and all(a["tokens"][i] == "f" and b["tokens"][i] == "g" for i in changed)


def test_make_is_fixed_by_its_seed_and_takes_other_shapes():
    assert make(5, 2, seed=3) == make(5, 2, seed=3) != make(5, 2, seed=4)
    docs = make(40, (0, 2), seed=1)
    assert {d["n_filler"] for d in docs} == {0, 2} and "sep" in docs[0] and "sep" not in make(1, 2, seed=1)[0]
    assert {d["ref_pos"] - d["tag_pos"] for d in docs} == {gap_of(0), gap_of(2)}


def test_a_written_file_is_the_recorded_file(tmp_path):
    recipe = "one-gap-55"
    path = tmp_path / "corpus.jsonl"
    assert write(documents(recipe), path) == recorded()[recipe]
    assert b"\r" not in path.read_bytes() and path.read_text(encoding="utf-8") == as_text(documents(recipe))
    for recipe, corpus in IN_PACKAGE.items():             # the corpora that sit inside the package
        inside = registry.HERE / corpus
        if not inside.is_file():
            pytest.skip("the corpora are not inside the package")
        assert inside.read_bytes().replace(b"\r\n", b"\n") == as_text(documents(recipe)).encode("utf-8")


def test_the_command_line_checks_and_writes(tmp_path, capsys):
    assert generate.main(["--check"]) == 0
    assert capsys.readouterr().out.count("is the recorded corpus") == len(recipe_names())
    assert generate.main(["one-gap-55-loose", "--out", str(tmp_path / "l.jsonl")]) == 0
    assert "3000 documents" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        generate.main(["mix"])
    with pytest.raises(ValueError, match="mix-loose"):
        documents("mix-keyg-loose")
