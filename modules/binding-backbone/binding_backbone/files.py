"""The files of this release's models, and one call that loads a model with its documents.

    from binding_backbone import load, KnockOuts
    model, tokenizer, documents = load()       # the default model; documents: {separation: Documents}, held out
    d = documents[235]                         # every document with 235 bytes between its tag and its answer
    probe = KnockOuts(model, d.ids, d.query)
    probe.surprisal((3, 5))                    # one head knocked out
    probe.log_probs((0, 1), at=12, donors=d.donors("next"))   # a swap from documents with the next tag

    model, tokenizer, documents = load("one-gap-55/1338")     # another model of the release, by its name in models()

Every corpus is synthetic. Every document opens with a tag, one of the letters A to D at byte 8, and its answer, the
byte after `query`, is the same letter in lower case. In between is random filler, so the byte before the answer
(`query`) sits 23, 55, 119, 167 or 235 bytes after the tag: that distance is the document's separation. A "mix" model
was trained on a corpus that holds all five separations, a "one-gap-55" model on a corpus that holds 55 only. Every
training run held out a fifth of its documents (its `val_session_ids`); `load()` returns those unless told otherwise.

The files sit inside the package folder, so they are found wherever the package is, run from its folder or
installed, as long as the copy kept its data files. Every function here that takes `name` takes a name from
`models()`; None is the default model.
"""
import hashlib
import io
import json
import random
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

import torch

from binding_backbone import registry
from binding_backbone.model import TinyTransformer
from binding_backbone.tokenizer import CharTokenizer

HERE = Path(__file__).resolve().parent
TAG_POS = 8                                         # the tag's byte in every document
SPLITS = ("held_out", "trained_on", "all")
DONOR_RULES = ("next", "previous", "other", "same")
SEPARATOR = "\n\n"                                  # what the training stream puts between two documents
SHIFT_DOCUMENTS = 5                                 # how many following documents `Documents.shifted` starts from


def _path(name, part, folder):
    row = registry.model_row(name)
    if row[part] is not None and row["in_package"]:
        return HERE / row[part]
    return registry.model_file(row["name"], part, folder)     # outside the package, or a file this model never had


def checkpoint_path(name=None, folder=None):
    """A model's weights and settings. For a model inside the package this is a path inside it, whether or not the
    file is there; for one outside it, the file under `folder` (see `binding_backbone.registry`), sha256 checked."""
    return _path(name, "checkpoint", folder)


def run_manifest_path(name=None, folder=None):
    """What the model's training run wrote about itself (settings, seeds, the corpus's digest). The one-gap models
    of seeds 1338 and 1339 were trained before the trainer wrote one; asking for theirs raises FileNotFoundError."""
    return _path(name, "run_manifest", folder)


def corpus_path(name=None, folder=None):
    """The synthetic corpus the model was trained on, one JSON document per line."""
    return _path(name, "corpus", folder)


def record_path(separation, name=None):
    """One stored result file of the research record for a model inside the package: the record's own knock-out
    measurements on that model at that separation (235 or 55 bytes for a mix model, 55 for a one-gap model).
    `record/README.md` beside them explains their keys."""
    row = registry.model_row(name)
    stored = row["record"]
    if str(separation) not in stored:
        have = sorted(int(k) for k in stored)
        raise ValueError(f"result files of {row['name']!r} are stored for separations {have} only; got {separation!r}"
                         if have else f"no result file of {row['name']!r} is inside this package")
    return HERE / stored[str(separation)]


def _need(path):
    path = Path(path)
    if not path.is_file():
        inside = HERE in path.resolve().parents
        raise FileNotFoundError(f"no file at {path}" + (": this copy of the package was made without its data files"
                                                        if inside else ""))
    return path


def read_corpus(path=None, name=None, folder=None):
    """Every document of a corpus, in file order, as dicts with keys id, tokens (the text), tag, payload (the
    answer), tag_pos, ref_pos (the byte before the answer), sep (the separation) and n_filler. With no `path` it is
    the corpus the model `name` was trained on."""
    text = _need(path or corpus_path(name, folder)).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def read_record(separation, name=None):
    """One stored result file as a dict (see `record_path`)."""
    return json.loads(_need(record_path(separation, name)).read_text(encoding="utf-8"))


def read_run_manifest(name=None, folder=None):
    """A model's run manifest as a dict (see `run_manifest_path`)."""
    path = _need(run_manifest_path(name, folder))
    return json.loads(registry.checked_manifest_bytes(path, registry.model_row(name)))


def corpus_matches_training_run(path=None, name=None, folder=None):
    """Whether the corpus is byte for byte the one the model's training run names in its manifest. The research
    record's runs took the digest on a Windows checkout, with CRLF line endings, and this package's trainer takes
    it with LF line endings; the file is compared in the form the manifest used, whatever its own line endings."""
    manifest = read_run_manifest(name, folder)
    data = _need(path or corpus_path(name, folder)).read_bytes().replace(b"\r\n", b"\n")
    if isinstance(manifest["data"], dict):                           # written by binding_backbone.train
        return hashlib.sha256(data).hexdigest() == manifest["data"]["sha256_lf"]
    return hashlib.sha256(data.replace(b"\n", b"\r\n")).hexdigest() == manifest["data"][0]["sha256"]


@dataclass(frozen=True, eq=False)
class Documents:
    """The documents of one separation, all the same length, in corpus order.

    `ids` (documents, length) token ids; `tags` each document's tag; `texts` the documents; `names` their ids in the
    corpus; `query` the byte before the answer, where the model's prediction is read; `answer_pos` = query + 1."""
    separation: int
    query: int
    ids: torch.Tensor
    tags: tuple
    texts: tuple
    names: tuple
    tag_pos: int = TAG_POS

    @property
    def answer_pos(self):
        return self.query + 1

    @property
    def answers(self):
        """Each document's answer byte, (documents,) token ids."""
        return self.ids[:, self.answer_pos]

    def __len__(self):
        return int(self.ids.shape[0])

    def by_tag(self):
        """{tag: [document indices]}, tags in alphabetical order."""
        out = {}
        for i, tag in enumerate(self.tags):
            out.setdefault(tag, []).append(i)
        return dict(sorted(out.items()))

    def donors(self, rule="next", seed=0):
        """For each document, the index of another document of this separation to take a head's output from in a swap
        (`KnockOuts(..., donors=...)`): a (documents,) tensor of indices.

        `rule` decides the donor's tag: "next" (A takes from a B document, B from C, C from D, D from A), "previous"
        (A from D, B from A, ...), "other" (one of the other tags, drawn at random for each document), "same"
        (another document with the same tag: a swap that should change little), or a dict {tag: donor tag} for
        chosen pairs, in which a tag left out is its own donor and so stays as it is. The donor document is drawn
        at random among those with that tag; `seed` fixes every draw."""
        groups = self.by_tag()
        letters = list(groups)
        if isinstance(rule, dict):
            unknown = sorted(set(rule) - set(letters)) + sorted(set(rule.values()) - set(letters))
            if unknown:
                raise ValueError(f"no documents with tag {unknown[0]!r} at this separation; tags are {letters}")
        elif rule not in DONOR_RULES:
            raise ValueError(f"rule must be one of {DONOR_RULES} or a dict {{tag: donor tag}}; got {rule!r}")
        rng = random.Random(seed)
        out = []
        for i, tag in enumerate(self.tags):
            if isinstance(rule, dict):
                if tag not in rule:
                    out.append(i)
                    continue
                want = rule[tag]
            elif rule == "same":
                want = tag
            elif rule == "other":
                want = rng.choice([t for t in letters if t != tag])
            else:
                want = letters[(letters.index(tag) + (1 if rule == "next" else -1)) % len(letters)]
            pool = [j for j in groups[want] if j != i] or groups[want]
            out.append(rng.choice(pool))
        return torch.tensor(out, dtype=torch.long, device=self.ids.device)

    def shifted(self, k, fill="documents"):
        """These documents moved `k` bytes later: a new Documents whose rows begin with `k` bytes of other text and
        end at the answer's byte, with `query` and `tag_pos` moved by `k`. A model that finds the tag by its place
        in the window then has to find it somewhere else.

        `fill="documents"` puts in front what a training window would hold there: the last `k` bytes of the
        documents that follow this one in this group (the next five, wrapping round, joined by the blank line the
        training stream puts between documents and followed by it; further documents go before those five when `k`
        is longer than they are). `fill="spaces"` puts `k` spaces, text no model here was trained on. The filler
        after the answer is cut, so a row is `k + query + 2` bytes. The models read at most 256 bytes and the
        answer's own byte is not read, so `k` can be at most `255 - query`."""
        if fill not in ("documents", "spaces"):
            raise ValueError(f'fill must be "documents" or "spaces"; got {fill!r}')
        if not isinstance(k, int) or isinstance(k, bool) or k < 0:
            raise ValueError(f"k must be a whole number of bytes, 0 or more; got {k!r}")
        keep = self.query + 2
        if any(len(t) < keep or not t.isascii() for t in self.texts):
            raise ValueError("these documents do not carry their texts, so they cannot be moved")
        n, length = len(self), len(self.texts[0]) + len(SEPARATOR)
        count = max(SHIFT_DOCUMENTS, -(-k // length))
        order = list(range(count, SHIFT_DOCUMENTS, -1)) + list(range(1, SHIFT_DOCUMENTS + 1))
        texts = []
        for i, text in enumerate(self.texts):
            if fill == "spaces":
                front = " " * k
            else:
                stream = SEPARATOR.join(self.texts[(i + j) % n] for j in order) + SEPARATOR
                front = stream[len(stream) - k:]
            texts.append(front + text[:keep])
        ids = torch.tensor([[ord(c) for c in t] for t in texts], dtype=torch.long, device=self.ids.device)
        if ids.shape != (n, k + keep) or not torch.equal(ids[:, k:], self.ids[:, :keep]):
            raise ValueError("the documents' texts are not the texts their ids were made from")
        return replace(self, query=self.query + k, tag_pos=self.tag_pos + k, ids=ids, texts=tuple(texts))


class Backbone(NamedTuple):
    """What `load()` returns; unpack it as `model, tokenizer, documents = load()`."""
    model: TinyTransformer
    tokenizer: CharTokenizer
    documents: dict


def _group(separation, rows, tokenizer, device):
    queries = {d["ref_pos"] for d in rows}
    lengths = {len(d["tokens"].encode("utf-8")) for d in rows}
    if len(queries) != 1 or len(lengths) != 1 or {d["tag_pos"] for d in rows} != {TAG_POS}:
        raise ValueError(f"the documents at separation {separation} do not share one layout")
    ids = torch.tensor([tokenizer.encode(d["tokens"]) for d in rows], dtype=torch.long, device=device)
    return Documents(separation=separation, query=queries.pop(), ids=ids, tags=tuple(d["tag"] for d in rows),
                     texts=tuple(d["tokens"] for d in rows), names=tuple(d["id"] for d in rows))


def _split_ids(row, checkpoint, rows):
    """(the ids of the documents the run held out, the ids of those it trained on). A checkpoint saved by a training
    loop that did not store them is split here the way every run of this release was: the documents' order shuffled
    with the split seed, the first fifth held out."""
    if "val_session_ids" in checkpoint and "train_session_ids" in checkpoint:
        return set(checkpoint["val_session_ids"]), set(checkpoint["train_session_ids"])
    order = list(range(len(rows)))
    random.Random(row["training"]["split_seed"]).shuffle(order)
    held = set(order[:max(1, int(round(len(rows) * row["training"]["val_fraction"])))])
    return ({d["id"] for i, d in enumerate(rows) if i in held}, {d["id"] for i, d in enumerate(rows) if i not in held})


def load(name=None, split="held_out", device="cpu", folder=None):
    """A model of the release (weights loaded with `weights_only=True`, in eval mode, on `device`), the tokenizer,
    and the documents of `split` from the corpus it was trained on, grouped by separation: {separation: Documents},
    smallest separation first.

    `name` is a name from `models()`; None is the default model, the one the quick start reads. `split` is
    "held_out" (the default: the documents the training run never trained on), "trained_on" or "all". `folder` is
    where to look for a model that is not inside the package (see `binding_backbone.registry`)."""
    if name in SPLITS:
        raise ValueError(f"the first argument of load() is a model's name; for the split write load(split={name!r})")
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}; got {split!r}")
    row = registry.model_row(name)
    path = registry.model_file(row["name"], "checkpoint", folder)
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = TinyTransformer(**checkpoint["config"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    tokenizer = CharTokenizer()
    rows = read_corpus(registry.model_file(row["name"], "corpus", folder))
    held_out, trained_on = _split_ids(row, checkpoint, rows)
    keep = {"held_out": held_out, "trained_on": trained_on}.get(split)
    groups = {}
    for d in rows:
        if keep is None or d["id"] in keep:
            groups.setdefault(d["ref_pos"] - d["tag_pos"], []).append(d)
    documents = {sep: _group(sep, group, tokenizer, device) for sep, group in sorted(groups.items())}
    return Backbone(model, tokenizer, documents)


def load_run(folder, split="held_out", device="cpu"):
    """A model trained with `python -m binding_backbone.train`, returned as `load` returns a model of the release:
    the model, the tokenizer and the documents of `split`, grouped by separation. `folder` is the run's `--out`.

    The corpus is made again from the recipe the run's manifest names, and has to have the sha256 the manifest
    records; the split is the one the run stored in its checkpoint. The manifest and checkpoint must carry
    matching digests. Earlier package trainers wrote unbound pairs; use those trainers' matching loaders to
    inspect archived runs whose provenance you can establish independently."""
    from binding_backbone import generate           # here, so that reading a shipped model imports no generator
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}; got {split!r}")
    folder = Path(folder)
    for needed in ("run_manifest.json", "checkpoint.pt"):
        if not (folder / needed).is_file():
            raise FileNotFoundError(f"no {needed} in {folder}: load_run reads the folder a training run wrote "
                                    f"(`python -m binding_backbone.train RECIPE --seed N --out FOLDER`)")
    manifest = json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))
    expected_checkpoint = manifest.pop("checkpoint_sha256", None)
    if not expected_checkpoint:
        raise ValueError(f"unbound run manifest in {folder}: restore the original bound pair, or use the original "
                         "trainer version to inspect a legacy run with independently verified provenance")
    checkpoint_bytes = (folder / "checkpoint.pt").read_bytes()
    if hashlib.sha256(checkpoint_bytes).hexdigest() != expected_checkpoint:
        raise ValueError(f"checkpoint sha256 differs from the run manifest in {folder}: restore the matching pair")
    checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location=device, weights_only=True)
    if checkpoint.get("run_metadata_sha256") != registry.run_metadata_sha256(manifest):
        raise ValueError(f"run metadata differs from the checkpoint in {folder}: restore the matching bound pair")
    recipe = manifest.get("recipe")
    if recipe not in generate.recipe_names():
        raise ValueError(f"the run in {folder} names the recipe {recipe!r}; load_run can make the corpus again only "
                         f"for one of: {', '.join(generate.recipe_names())}")
    rows = generate.documents(recipe)
    if generate.sha256(rows) != manifest.get("data", {}).get("sha256_lf"):
        raise ValueError(f"the corpus of the recipe {recipe!r} made here is not the one the run in {folder} records")
    model = TinyTransformer(**checkpoint["config"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    tokenizer = CharTokenizer()
    keep = {"held_out": set(checkpoint["val_session_ids"]), "trained_on": set(checkpoint["train_session_ids"])}.get(split)
    groups = {}
    for d in rows:
        if keep is None or d["id"] in keep:
            groups.setdefault(d["ref_pos"] - d["tag_pos"], []).append(d)
    documents = {sep: _group(sep, group, tokenizer, device) for sep, group in sorted(groups.items())}
    return Backbone(model, tokenizer, documents)
