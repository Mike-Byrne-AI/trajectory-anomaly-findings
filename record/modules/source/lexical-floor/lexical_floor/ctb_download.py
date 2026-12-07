"""Download CodeTraceBench's verified split: its manifest and the 992 trajectory archives the manifest lists (about
0.15 GB), from the Hugging Face dataset `NJU-LINK/CodeTraceBench` (MIT licence), into the data folder. Files
already there are skipped, so a second run only fills gaps.

    python -m lexical_floor.ctb_download            # needs huggingface_hub, pandas and pyarrow; network access

The data folder is data/codetracebench under the folder you run the command in, unless --data-dir names
another; give the adapter and the rows step the same --data-dir (or run all three from the same folder).
Rendering adds about 0.25 GB more.

The files are read at the data set's commit the research record read (`REVISION`, its head since 2026-04-14),
so a later change to the data set does not reach this download; --revision names another commit, or `main` for
the head. The manifest's sha256 is then checked against the record's (`MANIFEST_SHA256`). A different manifest
means the data is not what the record read: the script stops before downloading any archive (exit status 3),
and --accept-changed goes on anyway, in which case `python -m lexical_floor.ctb_rows` will report whether the
rows and texts still match the record's.

Only a network error is tried again (a connection that failed or timed out, a server error, a rate limit), four
times in all. Anything else, such as a file the data set does not hold, fails at once with its message. Exit
status 1 means the manifest or some archives could not be fetched; run it again.
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path

DATA_DIR = Path("data") / "codetracebench"      # relative: resolved against the current folder when used
PROG = "python -m lexical_floor.ctb_download"
DATASET = "NJU-LINK/CodeTraceBench"
MANIFEST_NAME = "bench_manifest.verified.parquet"
MANIFEST_SHA256 = "ae5926b496f2f7f4c3f6337c0ad6150311d3650c5f3bd00660556b3e41739505"
REVISION = "aa213b84ffb6690fc37ca15766d6ca174ec36d4d"      # the data set's commit the record read
TRIES = 4
_NETWORK_NAMES = {"ConnectionError", "Timeout", "TimeoutError", "TimeoutException", "TransportError",
                  "ChunkedEncodingError", "IncompleteRead", "ProtocolError", "LocalEntryNotFoundError"}


def sha256_file(path):
    """The sha256 of a file, read in 1 MiB blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def network_error(e) -> bool:
    """True when another try can mend the error: a connection that failed, broke or timed out, a server error
    (HTTP 5xx), a request timeout or a rate limit (408, 429). An answer such as 404 or 401 is not, and neither is
    the hub's offline mode. Classes are read by name, so neither requests nor httpx needs to be importable."""
    names = {c.__name__ for c in type(e).__mro__}
    if "OfflineModeIsEnabled" in names:
        return False
    status = getattr(getattr(e, "response", None), "status_code", None)
    if isinstance(status, int):
        return status >= 500 or status in (408, 429)
    return bool(names & _NETWORK_NAMES)


def fetch(download, name, root, revision, tries=TRIES):
    """(path, None) of one file of the data set under `root`, or (None, the error): a network error is tried
    again, up to `tries` times with a growing pause; any other error ends the tries at once."""
    for attempt in range(1, tries + 1):
        try:
            return download(DATASET, name, repo_type="dataset", local_dir=str(root), revision=revision), None
        except Exception as e:               # the hub raises many kinds; network_error sorts them
            if not network_error(e) or attempt == tries:
                return None, e
            print(f"  try {attempt} of {tries} failed for {name} ({type(e).__name__}: {str(e)[:120]}); trying again")
            time.sleep(5 * attempt)
    return None, None


def main(argv=None):
    ap = argparse.ArgumentParser(prog=PROG, description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(DATA_DIR), metavar="DIR",
                    help="where to put the data (default: data/codetracebench under the current folder)")
    ap.add_argument("--accept-changed", action="store_true",
                    help="go on when the manifest is not the one the record read")
    ap.add_argument("--revision", default=REVISION, metavar="REV",
                    help="the data set's commit to read (default: the one the record read; main reads its head)")
    a = ap.parse_args(argv)
    try:
        import pandas as pd
        import pyarrow  # noqa: F401  (pandas reads the parquet manifest through it)
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        print(f"{PROG}: error: {e}; python -m pip install huggingface_hub pandas pyarrow", file=sys.stderr)
        return 2

    root = Path(a.data_dir)
    root.mkdir(parents=True, exist_ok=True)
    got, err = fetch(hf_hub_download, MANIFEST_NAME, root, a.revision)
    if got is None:
        print(f"{PROG}: error: could not fetch the manifest at revision {a.revision} ({type(err).__name__}: "
              f"{str(err)[:300]})", file=sys.stderr)
        return 1
    manifest = Path(got)
    digest = sha256_file(manifest)
    if digest != MANIFEST_SHA256:
        print(f"the manifest's sha256 is {digest[:16]}, not the record's {MANIFEST_SHA256[:16]}: the dataset has changed")
        if not a.accept_changed:
            print("stopped before downloading any archive; pass --accept-changed to go on anyway")
            return 3
    paths = [p for p in pd.read_parquet(manifest).artifact_path.dropna().tolist()]
    print(f"manifest {manifest.name}: {len(paths)} archives listed")
    ok = failed = 0
    for i, p in enumerate(paths, 1):
        dest = root / p
        if dest.exists() and dest.stat().st_size > 0:
            ok += 1
            continue
        got, err = fetch(hf_hub_download, p, root, a.revision)
        if got is not None:
            ok += 1
        else:
            failed += 1
            print(f"  FAILED {p} ({type(err).__name__}: {str(err)[:200]})")
        if i % 100 == 0:
            print(f"  {i}/{len(paths)}: {ok} staged, {failed} failed", flush=True)
    print(f"done: {ok} staged, {failed} failed, under {root.resolve()}")
    if failed:
        print("run it again to fetch the failed archives (staged files are skipped)")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
