# The binding backbone's zip on every Python it names, Windows and Ubuntu (2026-12-03)

At the owner's word ("test the backbone on the missing pythons"), the same day the owner moved the backbone into
the release ("add the backbone to the ship"; `docs/LAUNCH_PLAN_2026-11-30.md`, the log). No build was made: the
zip read is build 3's, sha256 `a2e69b7f38a6`, the one the site links and `modules/TEST_RESULTS.json` names. Each
output below names the zip it read.

**Why.** Up to this run the backbone's 0.4.0 had been run on Windows with Python 3.11 only (the builder's proof
on the build box, and F-1 of `docs/BACKBONE_PLAN_2026-11-28.md`), while the classifiers in its `pyproject.toml`
name Python 3.11 to 3.15, Windows and Linux (they come from the spec's `metadata`, which the three modules share).
The release texts said "run on the Windows build machine only". F-2's hiring lead and the break-it read of build 1
both named the gap (the backbone plan, section 6).

## What ran

`python_matrix.py` (its docstring is the specification) makes, on each Python, the install a stranger makes as
the folder's README gives it: a new environment by `uv`, the CPU build of torch from its own index, then the zip
by pip itself. It reads the install back (version, classifiers, requirements, torch, whether NumPy is present),
adds pytest, unpacks the zip, and runs two legs of three runs each:

- the folder's tests, `python -I -B -m pytest -q -W error`, in the unpacked folder;
- `quickstart.py` under `python -I -B -W error`, its stdout compared line by line with the stdout the build
  stored; lines that differ only in numbers written in e-notation are counted apart from any other difference;
- `python -I -B -W error -m binding_backbone.contrast` from an empty folder, so it reads the INSTALLED package
  (it compares the models' numbers with all nine of the record's result files).

A run that fails under `-W error` is run once more without it, and both are recorded.

- Leg **bare**: the environment as pip left it. The CPU build of torch brings no NumPy and warns at import that
  it has none.
- Leg **with_numpy**: NumPy added by pip, so `-W error` tests the backbone's own warnings on that Python.

**Anchor.** Windows, Python 3.11.9 had to reproduce the build's own result (F-1: the tests pass, and the quick
start's stdout differs from the stored one in 12 e-notation lines and no other) before any other row was read.
It did.

`linux_matrix.sh` runs the same script under Ubuntu 24.04 in WSL, with `uv` installed by pip into a folder of its
own under the WSL home and removed afterwards. The Windows rows used a `uv` newer than the box's (the box's 0.12.5
does not know Python 3.15.2), installed into the git-ignored `outputs/backbone_python_matrix/`; the box's own
`uv` was not touched.

## What it read

torch 2.15.0+cpu and pytest 9.2.0 on every row; NumPy, where added, 2.4.6 on 3.11 and 2.5.5 on the others. Every
install exited 0 with no line that speaks of a warning, and read back version 0.4.0, `Requires-Python >=3.11`,
`torch>=2.0` as its only requirement, and the classifiers as above.

| System | Python | with NumPy: tests under `-W error` | with NumPy: quick start, contrast under `-W error` | bare: the same runs without `-W error` | quick start's lines that differ from the stored ones |
|---|---|---|---|---|---|
| Windows 11 | 3.11.9 (the anchor) | 254 passed | exit 0, exit 0 | 254 passed; exit 0, exit 0 | 12, each in e-notation numbers only |
| Windows 11 | 3.12.14 | 254 passed | exit 0, exit 0 | 254 passed; exit 0, exit 0 | 12, the same |
| Windows 11 | 3.13.15 | 254 passed | exit 0, exit 0 | 254 passed; exit 0, exit 0 | 12, the same |
| Windows 11 | 3.14.7 | 254 passed | exit 0, exit 0 | 254 passed; exit 0, exit 0 | 12, the same |
| Windows 11 | 3.15.2 | 254 passed | exit 0, exit 0 | 254 passed; exit 0, exit 0 | 12, the same |
| Ubuntu 24.04 (WSL) | 3.11.18 | 254 passed | exit 0, exit 0 | 254 passed; exit 0, exit 0 | 14, each in e-notation numbers only |
| Ubuntu 24.04 (WSL) | 3.12.3 (the system's own) | 254 passed | exit 0, exit 0 | 254 passed; exit 0, exit 0 | 14, the same |
| Ubuntu 24.04 (WSL) | 3.13.18 | 254 passed | exit 0, exit 0 | 254 passed; exit 0, exit 0 | 14, the same |
| Ubuntu 24.04 (WSL) | 3.14.10 | 254 passed | exit 0, exit 0 | 254 passed; exit 0, exit 0 | 14, the same |
| Ubuntu 24.04 (WSL) | 3.15.2 | 254 passed | exit 0, exit 0 | 254 passed; exit 0, exit 0 | 14, the same |

The contrast's last line reads "every comparison with the record's files above holds (within 1e-5 nats, or 1e-5
relative above one nat): True" on every row and in both legs. The quick start's 252 lines are the stored 252
everywhere but in its column of differences from the record (`+9.7e-09`, `-4.1e-08`, ... at most `6.6e-07`) and its
"largest gap" / "largest difference" lines: those residuals depend on the machine and the build of torch, and every
other line, every number in nats among them, is the stored one.

**The bare leg under `-W error`.** It fails on every row, on both systems, and for one reason: torch's
`UserWarning: Failed to initialize NumPy: No module named 'numpy'`, raised while torch is imported. The tests stop at
collection (9 errors, one per test file), and the quick start and the contrast stop at `import torch`. Without
`-W error` every run passes and prints that warning (two lines) on stderr. The folder's own `pytest.ini` ignores
that one warning, so `pytest` run as the folder ships passes with or without NumPy; a `-W error` given to pytest on
the command line outranks the ini, and one given to Python does not. Measured once more, collection only, in a new
Windows environment on Python 3.11.9 with the same zip and no NumPy: `python -W error -m pytest --co` collected 254
tests (exit 0), `python -m pytest -W error --co` stopped at 9 errors (exit 2). F-1 gave the flag to Python, on the
build box, which has NumPy. No
number depends on NumPy. Whether the package should ask for NumPy, or its notes say why the warning appears, is the
open item of the backbone plan's section 6 ("From F-1"), and either needs a build.

## Errors of the instrument, each fixed before the row it touched was kept

1. The first Windows run was given a relative `--zips`; the script runs pip from the environment's own folder, so
   every install of the zip failed (no row was read). Paths are resolved before use.
2. The box's `uv` 0.12.5 could not make a 3.15.2 environment ("may require an update to install new versions"). A
   newer `uv` (0.13.12) in a throwaway environment under `outputs/backbone_python_matrix/` made it.
3. The first run of the anchor ran only under `-W error` and read 9 collection errors; reading them showed torch's
   NumPy warning, and the script was split into the two legs above. That run is kept as
   `python_matrix_windows_first_run.json`.
4. The first WSL launch from Git Bash had its `/mnt/c/...` argument rewritten to a Windows path; it ran nothing.
   `MSYS_NO_PATHCONV=1` before `wsl` passes it as written.

## Files

| File | What it is |
|---|---|
| `python_matrix.py` | the script, for either system |
| `linux_matrix.sh` | the Ubuntu launcher: `bash linux_matrix.sh <folder holding binding-backbone.zip>` |
| `python_matrix_windows.json` | the five Windows rows |
| `python_matrix_linux.json` | the five Ubuntu rows |
| `python_matrix_windows_first_run.json` | the anchor's first run (error 3 above) |

In the three result files the home-folder prefix of the paths in captured warnings and tracebacks was replaced by
`~` on 2026-12-05, before they were committed (42 paths in the two Windows files, 34 in the Ubuntu one); nothing
else in them changed.

What was not run: a Mac, a Python older than 3.11 (the package refuses it), a GPU build of torch (the build box's
proof ran torch 2.6.0+cu124; every row here is 2.15.0+cpu, so these rows are also the package's first runs on a
torch other than 2.6), a torch between those two, and `python -m binding_backbone.figure` as a command (it writes
into the package folder; the test that holds the figure to the models ran on every row).

**Dated note — 2026-12-07 (before publication): a later build.** This README reads build 3's zip (`a2e69b7f38a6`). The
release ships the backbone from the last build, made at commit `d830e7b` (zip `17c5015e8ace`), which lists NumPy among
its requirements (since build 4), so the NumPy question above is settled that way. That zip was installed by pip and
its tests run with every warning an error on Python 3.11 to 3.15, on Windows and on Ubuntu 24.04, all passing with
torch 2.15.0+cpu (`docs/last_pass_2026-12-06/README.md`, `matrix_windows.json`, `matrix_linux.json`). At the lowest
versions its folder names, torch 2.0.0 and NumPy 1.23.2, run once on Windows, the tests, the quick start and the check
pass, and with every warning an error 72 of the 254 tests fail or error. F-1 and F-2 above are items of the backbone
plan's phase F (F-2: two cold reads, each a new Claude session), not findings F1 and F2.
