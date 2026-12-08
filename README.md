# Can a small model's surprise flag an agent going wrong?

A small research record on whether surprisal from a tiny byte model can flag an AI coding agent's session going wrong. The answer was no: on real logs a simple classifier over counts of character patterns in a tool call's own line predicted which calls were recorded as failed better than the language models tried against it, none of them fine tuned on the label. With a study of how a small transformer carries a long range link.

This repository is the public cut of a private research record, `trajectory-anomaly`. It holds three things: the
record's findings, as a small static site; the 86 record files those pages quote, whole, in `record/`;
and 3 pieces of its code that are useful on their own.

Nothing else from the record is here. Its experiment code, its training code, the finding files the pages do
not quote and the real agent session logs it measured are not in this repository. Trained weights, with the synthetic corpora they were trained on, are here only inside `binding-backbone`; the record's other models and data are not.

## The findings

Read them at https://mike-byrne-ai.github.io/trajectory-anomaly-findings/, or open `docs/index.html` in a browser. 37 of the record's 126 findings are on the pages, in the record's own
words, with the addenda filed under them. Each quoted passage carries a label with the file it was copied from,
the line, and the first twelve hex digits of that file's sha256. Every file a label names is in `record/`, at
the same path, as the record's git stores it at commit `161e8cb25c68`, so a label can be followed to the line.
`docs/quotes.json` lists every quote with its file, its lines and its text, and `verify.py` checks each one.
A file named inside quoted text that is not in `record/` is a file of the private record. In `FINDINGS.md`, which no label names, a link to a file that is not in `record/` is reduced to its text; nothing else in it differs from the record.

The Limits page says who made and checked the work, and what the record never tested.

## Reading the record

The files in `record/` are the project's working notebook, published as written. A finding's body is not
rewritten once filed: a later correction is a new finding, an addendum filed under it, or a dated note at the end
of the file it corrects, so read a finding to its end. The status line at the top of an early finding was updated
in place when its standing changed. A finding cited but not on the pages has no file in `record/`; its row in
`FINDINGS.md` says what it found. A few words carry the record's own sense:

- *The owner* (in older files *the user*) is Michael Byrne. In the record's files, *the author*, *the agent* and
  *the session* that did the work are the Claude sessions that ran it; in the data, a *session* is one agent
  conversation. The modules' "author's logs" are the owner's own session logs.
- Where the record says an *outside reader*, *outside check* or *reviewer* read the work, that was a separate
  Claude session. No person other than the owner reviewed it.
- A *pre-registered* or *frozen* rule, class or file was committed to the private record, or where a file says so
  written to disk, before the run it decides; the timing rests on the private record's history. A *frozen* model
  is one whose weights were not trained further.
- *Zero-parameter* is the record's own name for a floor with no neural network and no learned representation. It
  does have fitted weights: rules and hashed n-gram TF-IDF bags (the idf fitted per fold) read by a logistic
  regression fitted per fold, or an n-gram model's surprisal used as the score.
- TP-N (task packs), D-N (decisions) and G-N (experiment designs) name working files that are not published.

The project is closed: an open question in a finding stays open unless a later finding answers it.

## The modules

| Folder | What it is | Needs | Tests, folder alone |
|---|---|---|---|
| [`lexical-floor`](modules/lexical-floor/README.md) | Lexical floor: a grouped text baseline, and how much a careless split inflates it | `python>=3.11` and `numpy>=1.23.2`, the oldest numpy with a wheel for Python 3.11 (the folder's tests pass on it, with warnings as errors). The benchmark steps also need pandas with pyarrow, zstandard and huggingface_hub, which `python -m pip install ".[benchmark]"` adds. torch is optional: `--backend torch` runs the fit the record's numbers came from, and `python -m pip install ".[torch]"` adds it | 244 passed |
| [`agent-log-parser`](modules/agent-log-parser/README.md) | Agent log parser: what your agent's tool calls failed at, and what the logs could not record | `python>=3.11` and the standard library. zstandard is optional and reads Codex rollouts kept as `.jsonl.zst` (without it they are counted and skipped, which fails `--check`); `--floor` needs the lexical floor tool, which needs numpy | 663 passed |
| [`binding-backbone`](modules/binding-backbone/README.md) | Binding backbone: one copying task, two routes, in six small transformers to knock out and patch | `python>=3.11`, `torch>=2.0` and NumPy: the model's optional fused attention, which the shipped model does not use and the tests exercise, calls `torch.nn.functional.scaled_dot_product_attention`, and torch warns at import when NumPy is missing, which the CPU build of torch does not bring. The CPU build is enough: `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu` first | 254 passed |

Each folder is a Python package that installs with pip or runs from the folder as it is. It needs
Python 3.11 or later (each zip was installed and its tests run on Python 3.11 to 3.15, on Windows and on Ubuntu).
From inside one:

    python -m pip install ".[test]"
    python -m pytest
    python quickstart.py

The first line installs the package with what it needs and pytest, and puts the module's command on the path
where it has one (the binding backbone has none). Each folder's `README.md` is short: what the tool shows, how
to install it and use it, and a part of what its quick start prints. Its `NOTES.md` has the rest, among it what
to know before relying on the tool. The folders of `lexical-floor` and `agent-log-parser` are also in `docs/modules/` as zips, which is what the pages link. The zip of `binding-backbone` is a file of this repository's release `v1.0.0`, not of this tree, so its model files are stored here once, in its folder; the pages link that file. pip installs a zip directly.

Each module has a package name of its own, so they can be used together (for example
`from lexical_floor import lexical_floor`). The modules are maintained as tools: each folder's `MANIFEST.json` gives every code
file's digest and the record path it came from, and marks it `as in the record`, `changed` or `new`; its
`CHANGES.md` lists each change. A file marked `as in the record` holds the bytes the record's git stores, though
it may have moved. The binding backbone also holds 19 run outputs that the record's git does not track: six
checkpoints, copied untouched, and thirteen text files with their line endings changed to LF; that folder's
`NOTES.md` names them.

## Check this copy

    python verify.py          # every file against SNAPSHOT.json, every zip against its folder,
                              # every quote and label on the pages against record/
    python verify.py --run    # and run each module's tests and quick start

`SNAPSHOT.json` also lists `binding-backbone.zip`, the release file the pages link, with its size and sha256. `python verify.py --asset FILE` checks a downloaded copy against that listing and against its folder under `modules/`.

`SNAPSHOT.json` lists every file here with its size and sha256, and names the record commit this cut was
made from. `verify.py` shows that this copy matches that list, with nothing missing, added or altered, and that
every quote on the pages stands at the lines of the file its label names. The list
sits in the same repository, so anyone who changes a file can change it too: it does not show who made the copy.
`--run` runs each module's tests and quick start in place and checks that they exit cleanly. Each zip was also installed by pip into a new environment that held only what the module requires, and its tests run, on Windows (Python 3.11.9, 3.12.14, 3.13.15, 3.14.7 and 3.15.2) and on Ubuntu 24.04 (Python 3.11.18, 3.12.3, 3.13.18, 3.14.10 and 3.15.2). The lexical floor passed 201 tests and skipped 30 on each, tests that need a package it does not require; with every optional package it passed 244 and skipped none (Windows, Python 3.11.9 to 3.14.7; Ubuntu, 3.12.3). The log parser passed 657 and skipped 6 on Windows, the six that need zstandard, and passed 655 and skipped 8 on Ubuntu, those six and two that only Windows can run; with its optional packages it passed 663 on Windows and 661 on Ubuntu. Those runs made every warning an error. The binding backbone requires torch and NumPy, and pip brings NumPy when it installs the zip. With the CPU build of torch 2.15.0 it passed 254 on each; its quick start printed what the build's printed, apart from the very small differences from the record's numbers that it prints in e-notation, and its check against the record's nine result files passed. Those runs made every warning an error too. At the lowest versions its folder names, torch 2.0.0 and NumPy 1.23.2, it was run once, on Windows with Python 3.11.9: the tests, the quick start and the check pass, and with every warning an error the quick start and the check stop where a model is loaded, at a deprecation warning that torch 2.0.0 raises inside its own loading code, and 72 of the 254 tests fail or error. Elsewhere the log parser skips four tests that ask a bash of version 5 or later where none is found, and the floor's tests that read compressed or parquet files skip when zstandard, pandas or pyarrow is missing.

## How this was made

A script in the private record builds the pages, copies the quoted files and the module folders, writes this file and
`SNAPSHOT.json`, and runs `verify.py` on the result. This repository is that script's output and is not
edited by hand: a correction is made in the record and the repository is cut again.

Made on 2026-12-07 from record commit `161e8cb25c68`. Built with the help of Claude.

Michael Byrne's website: https://michaelbyrne.dev

## Cite

`CITATION.cff` holds the citation; GitHub shows it under Cite this repository. DOI: 10.5281/zenodo.24928601.

## Licence

See `LICENSE`. The two typefaces under `docs/fonts/`, STIX Two Text and Source Code Pro, are under the SIL Open Font License; their licence files sit beside them.
