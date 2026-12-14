# Modules

3 tools made from the record's code, each a Python package in a folder that runs alone.

| Folder | What it is | Needs | Tests, folder alone |
|---|---|---|---|
| [`lexical-floor`](lexical-floor/README.md) | Lexical floor: a grouped text baseline, and how much a careless split inflates it | `python>=3.11` and `numpy>=1.23.2`, the oldest numpy with a wheel for Python 3.11 (the folder's tests pass on it, with warnings as errors). The benchmark steps also need pandas with pyarrow, zstandard and huggingface_hub, which `python -m pip install ".[benchmark]"` adds. torch is optional: `--backend torch` runs the fit the record's numbers came from, and `python -m pip install ".[torch]"` adds it | 281 passed, 1 skipped |
| [`agent-log-parser`](agent-log-parser/README.md) | Agent log parser: what your agent's tool calls failed at, and what the logs could not record | `python>=3.11` and the standard library. zstandard is optional and reads Codex rollouts kept as `.jsonl.zst` (without it they are counted and skipped, which fails `--check`); `--floor` needs the lexical floor tool, which needs numpy | 699 passed |
| [`binding-backbone`](binding-backbone/README.md) | Binding backbone: one copying task, two routes, in six small transformers to knock out and patch | `python>=3.11`, `torch>=2.0` and NumPy: the model's optional fused attention, which the shipped model does not use and the tests exercise, calls `torch.nn.functional.scaled_dot_product_attention`, and torch warns at import when NumPy is missing, which the CPU build of torch does not bring. The CPU build is enough: `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu` first | 255 passed |

## Use one

From inside a folder, with Python 3.11 or later (each zip was installed and its tests run on Python 3.11 to 3.15, on
Windows and on Ubuntu):

    python -m pip install ".[test]"
    python -m pytest
    python quickstart.py

The first line installs the package with what it needs and pytest; pip also installs a module's zip directly.
Nothing has to be installed to try one: `quickstart.py` and the tests run on the files as they are, once the
packages the README names are present. `quickstart.py` needs no data of yours; the folder's `README.md` shows
a part of what it prints and its `NOTES.md` all of it.

## What a folder holds

- The module's code, as a package with a name of its own (`lexical_floor`, `agent_logs`,
  `binding_backbone`): some files hold the record's bytes, some were changed to make the module a better tool,
  and some are new. Inside its package, the binding backbone holds 19 run outputs, which git does not track: six
  checkpoints, four run manifests and nine result files. They sit under `binding_backbone/backbone/`,
  `binding_backbone/models/` and `binding_backbone/record/`, the thirteen text files among them with LF line
  endings, and that folder's `NOTES.md` names them.
- `quickstart.py`, written for the folder: the shortest honest use of the module.
- `README.md`: what the tool shows, how to install it and use it, and a part of what the quick start prints.
- `NOTES.md`: the rest, among it how to run the tests, all of what the quick start prints, and what to know
  before relying on the tool.
- `CHANGES.md`: what was changed since the code was forked from the record.
- `pyproject.toml`, so pip can install the folder or its zip.
- `MANIFEST.json`: every file with its path, its size and its sha256, and for each code file the record path
  it came from and whether it is `as in the record`, `changed` or `new`.
- `pytest.ini`, so the tests run against the files in the folder.

## What was checked

Each folder was packed into a zip, unpacked into an empty temporary folder, and run there with `python -I`, so
nothing outside it could be imported. Its tests passed and its quick start ran, and the run left no file
behind. The same zip was then installed with pip into a second empty folder, with no package index and none of its dependencies, built by the build machine's own setuptools, and the package was imported from there with its dependencies taken from that machine. The count in the table above is that run, on a Windows
machine with CUDA. `python verify.py --run`, in
the repository root, runs each folder's tests and quick start in place on this copy and checks that they exit
cleanly; it does not unpack the zips or isolate the run. Each zip was also installed by pip into a new environment that held only what the module requires, and its tests run, on Windows (Python 3.11.9, 3.12.14, 3.13.15, 3.14.7 and 3.15.2) and on Ubuntu 24.04 (Python 3.11.18, 3.12.3, 3.13.18, 3.14.10 and 3.15.2). The lexical floor passed 201 tests and skipped 30 on each, tests that need a package it does not require; with every optional package it passed 244 and skipped none (Windows, Python 3.11.9 to 3.14.7; Ubuntu, 3.12.3). The log parser passed 657 and skipped 6 on Windows, the six that need zstandard, and passed 655 and skipped 8 on Ubuntu, those six and two that only Windows can run; with its optional packages it passed 663 on Windows and 661 on Ubuntu. Those runs made every warning an error. The binding backbone requires torch and NumPy, and pip brings NumPy when it installs the zip. With the CPU build of torch 2.15.0 it passed 254 on each; its quick start printed what the build's printed, apart from the very small differences from the record's numbers that it prints in e-notation, and its check against the record's nine result files passed. Those runs made every warning an error too. At the lowest versions its folder names, torch 2.0.0 and NumPy 1.23.2, it was run once, on Windows with Python 3.11.9: the tests, the quick start and the check pass, and with every warning an error the quick start and the check stop where a model is loaded, at a deprecation warning that torch 2.0.0 raises inside its own loading code, and 72 of the 254 tests fail or error. Elsewhere the log parser skips four tests that ask a bash of version 5 or later where none is found, and the floor's tests that read compressed or parquet files skip when zstandard, pandas or pyarrow is missing.

A module is maintained as a tool. Where its code differs from the record's, the folder's `CHANGES.md` lists
the change; a file marked `as in the record` holds the bytes the record's git stores, though it may have moved.
