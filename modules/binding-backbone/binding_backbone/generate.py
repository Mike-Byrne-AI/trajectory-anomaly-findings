"""The synthetic corpora of this release, made again from their seeds.

    python -m binding_backbone.generate mix --out mix.jsonl          # the corpus of the mix models
    python -m binding_backbone.generate one-gap-55-loose --out loose.jsonl
    python -m binding_backbone.generate --check                      # every recipe against the digest in models.json

A document is one line of JSON text that opens with a tag and ends with its answer:

    {"tag":"B","f0":"kqzvyamw","f1":"pfhjxnod","f2":"uwlgreic","v":"b"}

The tag is one of the letters A to D at byte 8. Between tag and answer are filler fields of eight random lower-case
letters each; their number sets the gap: 1, 3, 7, 10 or 14 fillers put the byte before the answer 23, 55, 119, 167 or
235 bytes after the tag. In a corpus named `-loose` the answer is drawn at random and the tag says nothing about it:
the same tags and fillers, byte for byte, with nothing to learn. That is the null arm.

Every draw comes from Python's `random.Random` with a fixed seed, so a recipe gives the same bytes on every machine;
`--check` and the tests hold each one to the sha256 that `models.json` records for the corpus a model was trained on.
"""
import argparse
import hashlib
import json
import random
import string
import sys

from binding_backbone.registry import models

TAGS = "ABCD"
FILLER_LEN = 8
MIX_FILLERS = (1, 3, 7, 10, 14)                     # gaps of 23, 55, 119, 167 and 235 bytes
RECIPES = {
    "mix": {"n": 6000, "fillers": MIX_FILLERS, "seed": 1337},
    "one-gap-55": {"n": 3000, "fillers": 3, "seed": 1337},
    "mix-keyg": {"n": 6000, "fillers": MIX_FILLERS, "seed": 1337, "key_letter": "g"},
    "one-gap-235": {"n": 30000, "fillers": 14, "seed": 9001},
}
LOOSE = ("mix", "one-gap-55")                       # the recipes that have a `-loose` twin in this release


def recipe_names():
    return sorted(list(RECIPES) + [name + "-loose" for name in LOOSE])


def gap_of(fillers, key_letter="f"):
    """The gap in bytes that a number of filler fields gives: the byte before the answer minus the tag's byte."""
    text = "".join(f',"{key_letter}{i}":"{"x" * FILLER_LEN}"' for i in range(fillers))
    return len('{"tag":"A"' + text + ',"v":"') - 1 - 8


def make(n, fillers, seed, loose=False, key_letter="f"):
    """`n` documents as dicts with the keys id, tokens (the text), tag, payload (the answer), tag_pos and ref_pos (the
    byte before the answer); with several filler counts also n_filler and sep (the gap).

    `fillers` is one number of filler fields, or a sequence from which each document draws its own. The tag and the
    fillers come from one random stream and a loose answer from another, so the loose corpus of a seed differs from
    the rigid one in the answer byte alone."""
    mixed = not isinstance(fillers, int)
    structure, answer = random.Random(seed), random.Random(seed + 7919)
    mode = "loose" if loose else "rigid"
    out = []
    for i in range(n):
        count = structure.choice(list(fillers)) if mixed else fillers
        tag = structure.choice(TAGS)
        fields = ["".join(structure.choice(string.ascii_lowercase) for _ in range(FILLER_LEN)) for _ in range(count)]
        payload = answer.choice(TAGS.lower()) if loose else tag.lower()
        prefix = '{"tag":"' + tag + '"' + "".join(f',"{key_letter}{j}":"{f}"' for j, f in enumerate(fields)) + ',"v":"'
        doc = {"id": f"{mode}_{i:05d}", "tokens": prefix + payload + '"}', "tag": tag, "payload": payload,
               "tag_pos": 8, "ref_pos": len(prefix) - 1}
        if mixed:
            doc["n_filler"], doc["sep"] = count, doc["ref_pos"] - doc["tag_pos"]
        out.append(doc)
    return out


def documents(recipe="mix"):
    """The documents of a named recipe: "mix", "one-gap-55", "mix-keyg", "one-gap-235", or "mix-loose" and
    "one-gap-55-loose"."""
    loose = recipe.endswith("-loose")
    base = recipe[:-len("-loose")] if loose else recipe
    if base not in RECIPES or (loose and base not in LOOSE):
        raise ValueError(f"no recipe named {recipe!r}; the recipes are: {', '.join(recipe_names())}")
    return make(loose=loose, **RECIPES[base])


def as_text(docs):
    """The corpus file's text: one JSON document per line, LF line endings."""
    return "".join(json.dumps(d) + "\n" for d in docs)


def sha256(docs):
    return hashlib.sha256(as_text(docs).encode("utf-8")).hexdigest()


def write(docs, path):
    """Write a corpus file with LF line endings and return its sha256."""
    data = as_text(docs).encode("utf-8")
    with open(path, "wb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def recorded():
    """{recipe: the sha256 that models.json records for the corpus of the models trained with it}."""
    return {row["recipe"]: row["corpus_sha256_lf"] for row in models()}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Make one of this release's synthetic corpora again from its seed.")
    ap.add_argument("recipe", nargs="?", choices=recipe_names())
    ap.add_argument("--out", help="the file to write (one JSON document per line, LF line endings)")
    ap.add_argument("--check", action="store_true",
                    help="make every recipe and compare its sha256 with the one in models.json")
    a = ap.parse_args(argv)
    if a.check:
        want, bad = recorded(), 0
        for name in recipe_names():
            same = sha256(documents(name)) == want[name]
            bad += not same
            print(f"{name:18s} {'is the recorded corpus' if same else 'DIFFERS from the recorded corpus'}")
        return 1 if bad else 0
    if not a.recipe or not a.out:
        ap.error("name a recipe and --out FILE, or pass --check")
    docs = documents(a.recipe)
    digest = write(docs, a.out)
    gaps = sorted({d["ref_pos"] - d["tag_pos"] for d in docs})
    print(f"wrote {len(docs)} documents to {a.out} (gaps {gaps}); sha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
