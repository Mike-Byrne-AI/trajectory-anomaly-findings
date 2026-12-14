"""The models of this release, by name.

    from binding_backbone import models, load
    for row in models():
        print(row["name"], row["in_package"], row["claim"]["route"], row["claim"]["every_head_alone"])
    model, tokenizer, documents = load("one-gap-55/1338")

`models.json` beside this file has one row for each model: its name, the recipe it was trained with, its seed, its
checkpoint's sha256, its corpus, the gaps in that corpus, its training settings, the research record's result files,
and `claim`: the route the record classed it as and what a knock-out of every head alone found at each gap.

A model whose row says `in_package` has its files inside the package. The others are named so that a copy from
elsewhere can be checked: put the files under one folder at the paths the row gives, name the folder with `folder=`
or the environment variable BINDING_BACKBONE_MODELS, and a file whose sha256 is not the row's is refused.
"""
import copy
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV = "BINDING_BACKBONE_MODELS"
PARTS = ("checkpoint", "run_manifest", "corpus")


@lru_cache(maxsize=1)
def _registry():
    return json.loads((HERE / "models.json").read_text(encoding="utf-8"))


def default_model():
    """The name `load()` uses when it is given none."""
    return _registry()["default"]


def models(in_package=None):
    """The rows of `models.json` as a list of dicts, the default model first. `in_package=True` keeps the models whose
    files are inside the package, `in_package=False` the others."""
    rows = _registry()["models"]
    return [copy.deepcopy(r) for r in rows if in_package is None or r["in_package"] == bool(in_package)]


def model_row(name=None):
    """One model's row. `name` is a name from `models()`; None is the default model."""
    name = default_model() if name is None else name
    for row in _registry()["models"]:
        if row["name"] == name:
            return copy.deepcopy(row)
    known = ", ".join(r["name"] for r in _registry()["models"])
    raise ValueError(f"no model named {name!r}; the names are: {known}")


def sha256_of(path, lf=False):
    """The file's sha256. `lf=True` hashes it with LF line endings whatever its own are (a text file checked out on
    Windows has CRLF)."""
    data = Path(path).read_bytes()
    if lf:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def run_metadata_sha256(manifest):
    """Hash the training metadata before the digest of the finished checkpoint is added."""
    data = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def checked_manifest_bytes(path, row):
    """Read the registered manifest and verify the same LF-normalized bytes the caller can parse."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != row["run_manifest_sha256_lf"]:
        raise ValueError(f"{path} is not the run manifest of {row['name']!r}: its LF-normalized sha256 is not "
                         f"{row['run_manifest_sha256_lf']}")
    return data


def _outside(row, part, folder):
    folder = folder or os.environ.get(ENV)
    rel = row[part]
    size = f"{row['bytes'] / 1e6:.1f} MB"
    if not folder:
        raise FileNotFoundError(
            f"the model {row['name']!r} is not inside this package ({size}). Its row in models() names its files: "
            f"{row['checkpoint']} (sha256 {row['sha256']}) and {row['corpus']}. Put them under one folder at those "
            f"paths and name the folder with folder= or the environment variable {ENV}.")
    path = Path(folder) / rel
    if not path.is_file():
        raise FileNotFoundError(f"no file at {path} for the model {row['name']!r}")
    if part == "checkpoint" and sha256_of(path) != row["sha256"]:
        raise ValueError(f"{path} is not the checkpoint of {row['name']!r}: its sha256 is not {row['sha256']}")
    if part == "run_manifest":
        checked_manifest_bytes(path, row)
    if part == "corpus" and sha256_of(path, lf=True) != row["corpus_sha256_lf"]:
        raise ValueError(f"{path} is not the corpus of {row['name']!r}: with LF line endings its sha256 is not "
                         f"{row['corpus_sha256_lf']}")
    return path


def model_file(name=None, part="checkpoint", folder=None):
    """The path of one of a model's files: `part` is "checkpoint", "run_manifest" or "corpus". For a model outside the
    package the file is looked for under `folder` (or the environment variable BINDING_BACKBONE_MODELS) and its
    sha256 is checked; a model trained before the trainer wrote run manifests has none, and asking for it says so."""
    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}; got {part!r}")
    row = model_row(name)
    if row[part] is None:
        raise FileNotFoundError(f"the model {row['name']!r} has no run manifest: {row.get('provenance', 'none was kept')}")
    if not row["in_package"]:
        return _outside(row, part, folder)
    path = HERE / row[part]
    if not path.is_file():
        raise FileNotFoundError(f"no file at {path}: this copy of the package was made without its data files")
    return path


def record_file(name=None, separation=235):
    """One stored result file of the research record for a model inside the package: the record's own knock-out
    measurements at that separation. `record/README.md` explains their keys."""
    row = model_row(name)
    files = row["record"]
    if str(separation) not in files:
        have = sorted(int(k) for k in files)
        raise ValueError(f"result files of {row['name']!r} are stored for separations {have} only; got {separation!r}"
                         if have else f"no result file of {row['name']!r} is inside this package")
    path = HERE / files[str(separation)]
    if not path.is_file():
        raise FileNotFoundError(f"no file at {path}: this copy of the package was made without its data files")
    return path
