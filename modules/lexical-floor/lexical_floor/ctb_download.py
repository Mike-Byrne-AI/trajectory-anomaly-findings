"""Download CodeTraceBench's verified split: its manifest and the 992 trajectory archives the manifest lists (about
0.15 GB), from the Hugging Face dataset `NJU-LINK/CodeTraceBench` (MIT licence), into the data folder. Files
already there are reused only when their size and content hash match the requested revision's Hub metadata.
A corrupt or stale local file is downloaded again; a second run verifies the cache and fills gaps.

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
status 1 means the manifest or some archives could not be fetched or verified; run it again. A file whose
downloaded bytes do not match gets at most one forced replacement, then fails. Metadata must be reachable;
an offline cache alone cannot establish the requested revision. A branch or tag is resolved to the manifest's
commit once, and every archive is checked and fetched at that same commit.
"""
import argparse
import hashlib
import re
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


def retry(operation, name, tries=TRIES):
    """(value, None) or (None, error), with the same bounded retries for metadata and file requests."""
    for attempt in range(1, tries + 1):
        try:
            return operation(), None
        except Exception as e:               # the hub raises many kinds; network_error sorts them
            if not network_error(e) or attempt == tries:
                return None, e
            print(f"  try {attempt} of {tries} failed for {name} ({type(e).__name__}: {str(e)[:120]}); trying again")
            time.sleep(5 * attempt)
    return None, None


def fetch(download, name, root, revision, tries=TRIES, *, force_download=False):
    """Fetch a file; force a replacement only when cached or downloaded bytes fail verification."""
    return retry(lambda: download(DATASET, name, repo_type="dataset", local_dir=str(root), revision=revision,
                                  force_download=force_download), name, tries)


def metadata_for(lookup, url_for, name, revision):
    """Read the requested revision's identity and hash before trusting any local file."""
    metadata, error = retry(lambda: lookup(url_for(DATASET, name, repo_type="dataset", revision=revision)), name)
    if metadata is None:
        return None, error
    commit, etag, size = (getattr(metadata, field, None) for field in ("commit_hash", "etag", "size"))
    if (not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit)
            or not isinstance(etag, str) or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", etag)
            or not isinstance(size, int) or isinstance(size, bool) or size < 0):
        return None, ValueError(f"incomplete or unsupported Hub integrity metadata for {name}")
    if re.fullmatch(r"[0-9a-f]{40}", revision) and commit != revision:
        return None, ValueError(f"Hub metadata for {name} names commit {commit}, not requested commit {revision}")
    return metadata, None


def matches_metadata(path, metadata):
    """Hub ETags name Git blobs (SHA1, with the blob header) or LFS content (SHA256)."""
    if not path.is_file() or path.stat().st_size != metadata.size:
        return False
    h = hashlib.sha1() if len(metadata.etag) == 40 else hashlib.sha256()
    if len(metadata.etag) == 40:
        h.update(f"blob {metadata.size}\0".encode("ascii"))
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest() == metadata.etag


def verified_fetch(download, name, root, metadata):
    """Reuse matching bytes, otherwise fetch and verify; allow at most one forced replacement."""
    dest = root / name
    try:
        if not dest.resolve().is_relative_to(root.resolve()) or dest.resolve() == root.resolve():
            return None, ValueError(f"archive path leaves the data folder: {name}")
        if matches_metadata(dest, metadata):
            return str(dest), None
        force = dest.exists()
        for forced in ([True] if force else [False, True]):
            got, error = fetch(download, name, root, metadata.commit_hash, force_download=forced)
            if got is None:
                return None, error
            if Path(got).resolve() == dest.resolve() and matches_metadata(dest, metadata):
                return str(dest), None
        return None, ValueError(f"content does not match Hub size and hash for {name} at {metadata.commit_hash}")
    except OSError as error:
        return None, error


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
        from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url
    except ImportError as e:
        print(f"{PROG}: error: {e}; python -m pip install huggingface_hub pandas pyarrow", file=sys.stderr)
        return 2

    root = Path(a.data_dir)
    root.mkdir(parents=True, exist_ok=True)
    metadata, err = metadata_for(get_hf_file_metadata, hf_hub_url, MANIFEST_NAME, a.revision)
    got = None
    if metadata is not None:
        got, err = verified_fetch(hf_hub_download, MANIFEST_NAME, root, metadata)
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
    revision = metadata.commit_hash
    paths = [p for p in pd.read_parquet(manifest).artifact_path.dropna().tolist()]
    print(f"manifest {manifest.name}: {len(paths)} archives listed")
    ok = failed = 0
    for i, p in enumerate(paths, 1):
        metadata, err = metadata_for(get_hf_file_metadata, hf_hub_url, p, revision)
        got = None
        if metadata is not None:
            got, err = verified_fetch(hf_hub_download, p, root, metadata)
        if got is not None:
            ok += 1
        else:
            failed += 1
            print(f"  FAILED {p} ({type(err).__name__}: {str(err)[:200]})")
        if i % 100 == 0:
            print(f"  {i}/{len(paths)}: {ok} staged, {failed} failed", flush=True)
    print(f"done: {ok} staged, {failed} failed, under {root.resolve()}")
    if failed:
        print("run it again to verify staged files and retry failed archives (mismatched files are refreshed)")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
