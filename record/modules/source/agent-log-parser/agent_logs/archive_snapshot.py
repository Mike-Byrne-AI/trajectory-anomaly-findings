"""Pin a set of agent log files by digest, and read them back exactly as pinned.

Two kinds of logs are understood.

Claude Code session logs, the JSONL files under ``~/.claude/projects/``. Pass the folder that holds
``projects/`` (usually ``~/.claude``; ``~/.claude/projects`` itself is accepted too)::

    projects/<project-folder>/<session-uuid>.jsonl[.gz]                        kind = main
    projects/<project-folder>/<parent-uuid>/subagents/agent-*.jsonl[.gz]       kind = subagent
    projects/<project-folder>/<parent-uuid>/subagents/workflows/wf_*/agent-*   kind = workflow_agent
    projects/<project-folder>/<parent-uuid>/subagents/workflows/wf_*/journal   kind = workflow_journal

An ``index.jsonl`` beside ``projects/``, if there is one, is read as a catalog of extra metadata; its
session titles and working directories are never copied, and lines that are not JSON objects are skipped and
counted. When one Claude Code log is kept both as ``x.jsonl`` and ``x.jsonl.gz``, one row is kept, the ``.jsonl``;
the skipped copies are counted (``compression_twins_skipped``).

A file that cannot be read while pinning (another program holds it locked, it vanished, or a ``.jsonl.gz`` is
not gzip data) gets no row: it is listed under ``stats["unreadable"]`` with the reason and counted in
``stats["unreadable_files"]``, and the pin goes on.

Codex rollouts, ``rollout-<timestamp>-<uuid>.jsonl[.gz|.zst]``. The Codex root may be ``~/.codex`` (which
holds ``sessions/`` and ``archived_sessions/``), one of those folders itself, or a mirror that keeps those
two folders under ``current/``. When one rollout exists in several compressed forms, one row is kept,
preferring ``.jsonl`` over ``.gz`` over ``.zst``. Reading ``.jsonl.zst`` needs the optional ``zstandard``
package; without it those rollouts are listed, counted and skipped.

The manifest has one row per file: its path relative to the root, its size and sha256 on disk, and the
size and sha256 of its content (the decompressed bytes, for a compressed file). No log text is copied.
``read_pinned`` reads exactly the pinned content or refuses:

* a file that has grown since the pin (a live session keeps appending) is read only up to its pinned
  content;
* a file whose pinned content changed is refused;
* a file that was compressed or decompressed since the pin (``x.jsonl`` became ``x.jsonl.gz``, or the
  reverse) is read from the new copy only if its content matches the pinned digest.

Claude Code names project folders after the working directory, so the folder names usually contain your
user name and paths. They are written into the manifest as they are: do not share a manifest as is.

Usage::

    python -m agent_logs.archive_snapshot --claude-root ~/.claude --codex-root ~/.codex --out snapshot.json
    python -m agent_logs.archive_snapshot --claude-root ~/.claude --dry-run          # counts only, nothing written
    python -m agent_logs.archive_snapshot --config roots.json --out snapshot.json

A roots file is JSON: ``{"claude_archive_root": "~/.claude", "codex_archive_root": "~/.codex"}``; either
value may be ``null``.
"""

import argparse
import collections
import hashlib
import json
import os
import re
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import List

try:                                   # optional: only needed to read .jsonl.zst rollouts
    import zstandard as _zstd
except ImportError:                    # pragma: no cover - depends on the environment
    _zstd = None

SCHEMA = "agent-log-snapshot-v2"
CONFIG_ENV = "AGENT_LOG_ROOTS"
ROOT_KEYS = ("claude_archive_root", "codex_archive_root")

_UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_JSONL = r"\.jsonl(?P<gz>\.gz)?"
_RE_MAIN = re.compile(rf"^(?P<proj>[^/]+)/(?P<sid>{_UUID}){_JSONL}$")
_RE_SUB = re.compile(rf"^(?P<proj>[^/]+)/(?P<parent>{_UUID})/subagents/(?P<agent>agent-[^/]+){_JSONL}$")
_RE_WF_AGENT = re.compile(
    rf"^(?P<proj>[^/]+)/(?P<parent>{_UUID})/subagents/workflows/(?P<wf>[^/]+)/(?P<agent>agent-[^/]+){_JSONL}$")
_RE_WF_JOURNAL = re.compile(
    rf"^(?P<proj>[^/]+)/(?P<parent>{_UUID})/subagents/workflows/(?P<wf>[^/]+)/journal{_JSONL}$")
_RE_ROLLOUT = re.compile(
    rf"^rollout-(?P<ts>\d{{4}}-\d{{2}}-\d{{2}}T\d{{2}}-\d{{2}}-\d{{2}})-(?P<rid>{_UUID})\.jsonl(?P<ext>\.gz|\.zst)?$")

CLAUDE_KINDS = ("main", "subagent", "workflow_agent", "workflow_journal")
SUBAGENT_KINDS = ("subagent", "workflow_agent")
CODEX_SUBDIRS = ("sessions", "archived_sessions")
_CODEX_PREF = {".jsonl": 0, ".gz": 1, ".zst": 2}
_COMPRESSION = {".gz": "gzip", ".zst": "zstd"}
# Catalog fields copied through (metadata only). `title` and `cwd` are deliberately NOT copied.
_CATALOG_FIELDS = ("lines", "bytes", "userMessages", "assistantMessages", "firstTimestamp",
                   "lastTimestamp", "cliVersion", "gitBranch", "archivedAt", "compressed", "isSubagent")


class TruncatedStream(Exception):
    """A compressed file ended early or holds damaged data. Everything readable before that point was read."""


class CodecMissing(Exception):
    """A .jsonl.zst file was asked for and the optional ``zstandard`` package is not installed."""


class NotCompressed(ValueError):
    """A file named as compressed (``.jsonl.gz``) does not start like one."""


_MAGIC = {"gzip": b"\x1f\x8b"}


def _check_magic(path, kind):
    """Raise ``NotCompressed`` when a non-empty ``.jsonl.gz`` does not start with the gzip header."""
    want = _MAGIC.get(kind)
    if want is None:
        return
    with open(path, "rb") as fh:
        head = fh.read(len(want))
    if head and head != want[:len(head)]:
        raise NotCompressed(f"not {kind} data (the file does not start with a {kind} header)")


def _reason(exc) -> str:
    """A short reason for a file that could not be read, without its path (paths live only in the roots config)."""
    if isinstance(exc, OSError) and exc.strerror:
        return f"{type(exc).__name__}: {exc.strerror}"
    return f"{type(exc).__name__}: {str(exc)[:200]}"


def partial_path(path) -> Path:
    """The temporary name an output is written under before it is renamed into place."""
    path = Path(path)
    return path.with_name(path.name + ".partial")


def replace_file(src, dst, tries: int = 5):
    """``os.replace`` with a few retries: on Windows a rename over a file another reader holds open fails briefly."""
    for k in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if k == tries - 1:
                raise
            time.sleep(0.2 * (k + 1))


def remove_quietly(path):
    try:
        Path(path).unlink()
    except OSError:
        pass


def atomic_write(path, data, text: bool = False):
    """Write ``data`` to a temporary name beside ``path`` and rename it over ``path``, so a failure leaves no partial
    file. ``text=True`` writes a str in text mode (UTF-8, the platform's line endings, as ``Path.write_text``)."""
    path = Path(path)
    tmp = partial_path(path)
    try:
        if text:
            tmp.write_text(data, encoding="utf-8")
        else:
            tmp.write_bytes(data)
        replace_file(tmp, path)
    except BaseException:
        remove_quietly(tmp)
        raise


def zstd_available() -> bool:
    return _zstd is not None


def count(n, one, many=None, comma=False) -> str:
    """A count with its noun in the right number: ``count(1, "session")`` is "1 session", ``count(3, "session")``
    "3 sessions"; ``many`` for a plural that is not ``one`` + "s"; ``comma`` writes 1,234."""
    word = one if n == 1 else (many if many is not None else one + "s")
    return f"{n:,} {word}" if comma else f"{n} {word}"


def the_first(n, one, many=None) -> str:
    """The first ``n`` of something: "the first session", "the first 3 sessions"."""
    return f"the first {one}" if n == 1 else f"the first {count(n, one, many)}"


def say(line="", file=None):
    """Print one line and flush it, so progress shows at once when the output goes to a file or a pipe. A line
    the stream cannot encode (a name from a log or of a folder, on a file or a pipe whose encoding is not UTF-8)
    is printed with those characters as backslash escapes."""
    out = file or sys.stdout
    try:
        print(line, file=out, flush=True)
    except UnicodeEncodeError:
        encoding = getattr(out, "encoding", None) or "ascii"
        print(str(line).encode(encoding, "backslashreplace").decode(encoding), file=out, flush=True)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- roots


def _expand(value):
    return None if value in (None, "") else Path(os.path.expandvars(os.path.expanduser(str(value))))


def names_nothing(value) -> bool:
    """Whether a folder or file name given as text is empty or blank, as written or once ``~`` and the variables
    in it are expanded (``$LOGS`` with ``LOGS`` set to nothing). An empty ``Path`` is ``.`` and is not caught."""
    text = str(value)
    return not text.strip() or not os.path.expandvars(os.path.expanduser(text)).strip()


PROJECTS_DIR = "projects"
PROJECTS_KEY = "claude_projects_dir"             # in a roots config: the folder of project folders, when not projects/


def holds_project_folders(path) -> bool:
    """Whether ``path`` looks like Claude Code's ``projects/`` under another name: a folder with at least one
    subfolder that holds a ``.jsonl`` file (plain, gzip or zstd) directly."""
    try:
        for child in sorted(Path(path).iterdir()):
            if child.is_dir() and any(f.is_file() and ".jsonl" in f.name for f in child.iterdir()):
                return True
    except OSError:
        pass
    return False


def claude_root_and_dir(path) -> tuple:
    """(the root, the name of the folder of project folders under it). ``~/.claude`` and ``~/.claude/projects``
    both give (``~/.claude``, ``projects``). A folder of project folders under another name, as an export or a
    published data set keeps them (``transcripts/<project>/<session>.jsonl``), gives (its parent, its name)."""
    p = _expand(path)
    if (p / PROJECTS_DIR).is_dir():
        return p, PROJECTS_DIR
    if p.name == PROJECTS_DIR and p.is_dir():
        return p.parent, PROJECTS_DIR
    if p.is_dir() and holds_project_folders(p):
        return p.parent, p.name
    raise FileNotFoundError(f"no projects/ folder under {p}. Pass the folder that holds Claude Code's projects/ "
                            f"folder, usually ~/.claude. For logs kept elsewhere (an export, a data set), pass the "
                            f"folder whose subfolders hold the session .jsonl files.")


def claude_root_of(path) -> Path:
    """The folder that holds ``projects/``. ``~/.claude`` and ``~/.claude/projects`` both resolve to ``~/.claude``."""
    return claude_root_and_dir(path)[0]


def roots_config(claude_root=None, codex_root=None) -> dict:
    """A roots config from two folder names; either may be None. Checks that each given folder exists."""
    if claude_root is None and codex_root is None:
        raise ValueError("give at least one folder: a Claude Code root (usually ~/.claude) or a Codex root (~/.codex)")
    for what, value in (("Claude Code root", claude_root), ("Codex root", codex_root)):
        if value is not None and names_nothing(value):
            raise ValueError(f"the {what} is an empty name ({str(value)!r}): name the folder, or leave that root out")
    cfg = {"claude_archive_root": None, "codex_archive_root": None}
    if claude_root is not None:
        root, name = claude_root_and_dir(claude_root)
        cfg["claude_archive_root"] = str(root)
        if name != PROJECTS_DIR:
            cfg[PROJECTS_KEY] = name
    if codex_root is not None:
        p = _expand(codex_root)
        if not p.is_dir():
            raise FileNotFoundError(f"Codex root does not exist: {p}")
        cfg["codex_archive_root"] = str(p)
    return cfg


def default_config_path() -> Path:
    env = os.environ.get(CONFIG_ENV)
    if env:
        return Path(env)
    return repo_root() / "config" / "archives.local.json"


def load_archives_config(path=None) -> dict:
    """Load a roots file (JSON with ``claude_archive_root`` and ``codex_archive_root``; either may be null).

    Without a path, reads the file named by the ``AGENT_LOG_ROOTS`` environment variable, else
    ``config/archives.local.json`` in this folder. ``~`` is expanded. Fails with a plain message when the file
    is missing, is not JSON, still holds the template's placeholders, or names a folder that does not exist.
    """
    cfg_path = Path(path) if path else default_config_path()
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"roots file not found: {cfg_path}. Copy config/archives.local.json.example to that name and fill it in, "
            f"set {CONFIG_ENV} to a roots file, or pass the folders on the command line.")
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    except ValueError as e:
        raise ValueError(f"roots file {cfg_path} is not valid JSON: {e}") from e
    if not isinstance(raw, dict):
        raise ValueError(f"roots file {cfg_path} must hold a JSON object")
    unfilled = [k for k in ROOT_KEYS if isinstance(raw.get(k), str) and raw[k].startswith("<")]
    if unfilled:
        raise ValueError(f"roots file {cfg_path} still holds the template's placeholder for: {unfilled}")
    empty = [k for k in ROOT_KEYS if isinstance(raw.get(k), str) and names_nothing(raw[k])]
    if empty:
        raise ValueError(f"roots file {cfg_path} holds an empty name for: {empty}. Name the folder, or write null "
                         f"for a root that is not read")
    claude = raw.get("claude_archive_root")
    if claude is not None and isinstance(raw.get(PROJECTS_KEY), str):          # a folder of project folders by name
        claude = _expand(claude) / raw[PROJECTS_KEY]
    return roots_config(claude, raw.get("codex_archive_root"))


# ---------------------------------------------------------------- reading content


def compression_of(name: str):
    """'none' for .jsonl, 'gzip' for .jsonl.gz, 'zstd' for .jsonl.zst, None for anything else."""
    if name.endswith(".jsonl"):
        return "none"
    for suffix, kind in _COMPRESSION.items():
        if name.endswith(".jsonl" + suffix):
            return kind
    return None


def _decompressor(kind):
    if kind == "gzip":
        return zlib.decompressobj(16 + zlib.MAX_WBITS)
    return _zstd.ZstdDecompressor().decompressobj()


def _decompress_errors():
    return (zlib.error,) + ((_zstd.ZstdError,) if _zstd is not None else ())


def iter_content(path, limit=None, chunk: int = 1 << 20):
    """Yield the content of a ``.jsonl`` / ``.jsonl.gz`` / ``.jsonl.zst`` file in chunks: the decompressed bytes
    for a compressed file, at most ``limit`` bytes in all.

    A compressed file may hold several members (gzip) or frames (zstd); all are read, and zero bytes after one
    are passed over as padding, however many there are. A compressed stream that ends early or holds damaged data
    raises ``TruncatedStream``, so the same damaged file always yields the same content: for a stream that ends
    early, what its bytes decompress to (for zstd, whole blocks); for damaged data, the members or frames that
    ended before the damaged one, and of that one what the reads (``chunk`` bytes of the file each) gave before
    the read in which the decompressor reported it, so a file smaller than ``chunk`` whose one member or frame
    is damaged yields nothing. The report can come well after the damaged byte (a checksum is compared at the
    end), and what is yielded from after that byte can be wrong; a zstd frame written without a checksum can hold
    damage that is never reported.
    """
    path = Path(path)
    kind = compression_of(path.name)
    if kind is None:
        raise ValueError(f"{path}: not a .jsonl, .jsonl.gz or .jsonl.zst file")
    if kind == "zstd" and _zstd is None:
        raise CodecMissing(f"{path}: reading .jsonl.zst needs the zstandard package (python -m pip install zstandard)")
    remaining = None if limit is None else int(limit)

    def take(block):
        nonlocal remaining
        if remaining is None:
            return block
        block = block[:remaining]
        remaining -= len(block)
        return block

    with open(path, "rb") as fh:
        if kind == "none":
            while remaining is None or remaining > 0:
                block = fh.read(chunk if remaining is None else min(chunk, remaining))
                if not block:
                    return
                yield take(block)
            return
        errors = _decompress_errors()
        d, fed, ended = _decompressor(kind), False, False   # ended: a member or frame has ended
        while True:
            raw = fh.read(chunk)
            if not raw:
                break
            while raw:
                if ended and not fed:                       # zero padding after a member, also across reads
                    raw = raw.lstrip(b"\0")
                    if not raw:
                        break
                try:
                    out = d.decompress(raw)
                except errors as e:
                    raise TruncatedStream(f"{path.name}: damaged compressed data ({e})") from e
                fed = True
                if out:
                    out = take(out)
                    if out:
                        yield out
                    if remaining == 0:
                        return
                if d.eof:
                    raw = d.unused_data
                    d, fed, ended = _decompressor(kind), False, True
                else:
                    raw = b""
        if fed:
            raise TruncatedStream(f"{path.name}: the compressed file ends before its end marker")


def _content_digest(path, limit=None):
    """(content size, content sha256, truncated) of a file's content, at most ``limit`` bytes."""
    h, n, truncated = hashlib.sha256(), 0, False
    try:
        for block in iter_content(path, limit=limit):
            h.update(block)
            n += len(block)
    except TruncatedStream:
        truncated = True
    return n, h.hexdigest(), truncated


def _parse_lines(blocks, path, bad_lines):
    """Parse JSONL from an iterable of byte blocks. See ``open_jsonl`` for the bad-line rule."""
    buf, lineno, skip = b"", 0, object()            # skip: a blank line, or a bad one that was collected

    def parse(line_bytes):
        line = line_bytes.decode("utf-8", errors="replace").strip()
        if lineno == 1:
            line = line.lstrip("\ufeff")
        if not line:
            return skip
        try:
            return json.loads(line)                 # a line that holds null is a record (None), not a blank line
        except (ValueError, RecursionError) as e:   # bad JSON, an integer past Python's digit limit, too deep a line
            if bad_lines is None:
                raise ValueError(f"{path}:{lineno}: {e}") from e
            bad_lines.append((lineno, str(e)))
            return skip

    try:
        for block in blocks:
            buf += block
            *lines, buf = buf.split(b"\n")
            for line in lines:
                lineno += 1
                rec = parse(line)
                if rec is not skip:
                    yield rec
    except TruncatedStream as e:
        if bad_lines is None:
            raise ValueError(str(e)) from e
        if buf.strip():
            bad_lines.append((lineno + 1, "partial last line of a compressed file that ends early"))
        bad_lines.append((lineno + 1, str(e)))
        return
    if buf.strip():
        lineno += 1
        rec = parse(buf)
        if rec is not skip:
            yield rec


def open_jsonl(path, bad_lines=None, limit_bytes=None):
    """Yield the parsed records of a ``.jsonl``, ``.jsonl.gz`` or ``.jsonl.zst`` file; blank lines are skipped.

    A malformed line raises ``ValueError`` unless ``bad_lines`` is a list, in which case ``(line_number,
    message)`` is appended there and the line is skipped (a live log can be caught mid-write, so its LAST line
    may be cut off). A compressed file that ends early is handled the same way: with ``bad_lines`` the records
    before the break are yielded and the break is recorded; without it, ``ValueError``.

    ``limit_bytes`` reads only the first N bytes of content; a partial trailing line then counts as bad.
    """
    path = Path(path)
    yield from _parse_lines(iter_content(path, limit=limit_bytes), path, bad_lines)


# ---------------------------------------------------------------- pinned reads


PIN_STATS = collections.Counter()   # per process: rows verified / read up to the pin / served from a twin / unverified
TWIN_SUBSTITUTIONS: List[str] = []   # rel_paths served from a compression twin in this process


def row_path(cfg: dict, manifest: dict, row: dict) -> Path:
    """Resolve a manifest row to a path on disk using the roots config (the only place paths live)."""
    root_key = manifest["archives"][row["archive"]]["root_key"]
    root = cfg.get(root_key)
    if not root:
        raise ValueError(f"{row['rel_path']}: the roots config has no {root_key}")
    return Path(root) / row["rel_path"]


def _twins(p: Path):
    name = p.name
    base = name[:name.rindex(".jsonl") + len(".jsonl")]
    return [p.with_name(base + s) for s in ("", ".gz", ".zst") if base + s != name]


def _locate(cfg, manifest, row):
    """(path, is_twin): the pinned path when it exists, else the first compression twin that does."""
    p = row_path(cfg, manifest, row)
    if p.exists():
        return p, False
    for twin in _twins(p):
        if twin.exists():
            return twin, True
    raise FileNotFoundError(f"{row['rel_path']}: the pinned file is gone and no compressed or decompressed copy of "
                            f"it exists; pin again")


def _check_content(row, content_size, content_digest, rel):
    want, digest = row.get("content_size"), row.get("content_sha256")
    if want is None or digest is None:
        raise ValueError(f"{rel}: this row has no content digest (pinned without hashing, or unreadable then); "
                         f"pin again with hashing on")
    if content_size < want:
        raise ValueError(f"{rel}: the file now holds {content_size} bytes of content, fewer than the {want} pinned; "
                         f"pin again")
    if content_digest != digest:
        raise ValueError(f"{rel}: the first {want} bytes of content no longer match the pin (the file was rewritten, "
                         f"not appended to); pin again")


def resolve_row_path(cfg: dict, manifest: dict, row: dict, verify: bool = True) -> Path:
    """``row_path``, falling back to a compressed or decompressed copy of the file when the pinned one is gone.

    A copy is returned only if its content matches the pinned content digest (``verify=False`` skips the check).
    Every substitution is appended to ``TWIN_SUBSTITUTIONS``.
    """
    p, twin = _locate(cfg, manifest, row)
    if twin:
        if verify:
            n, digest, _trunc = _content_digest(p, limit=row.get("content_size"))
            _check_content(row, n, digest, row["rel_path"])
        TWIN_SUBSTITUTIONS.append(row["rel_path"])
    return p


def read_pinned(cfg: dict, manifest: dict, row: dict, verify: bool = True, bad_lines=None):
    """Yield the records of a snapshot row, reading exactly the pinned content.

    The content (decompressed, for a compressed file) is read up to its pinned length and must hash to the
    pinned content digest: a file that grew since the pin is read only up to the pin (counted in
    ``PIN_STATS['read_up_to_pin']``); a rewritten or shortened one raises ``ValueError``. A compression twin
    is used when the pinned file is gone, on the same check. ``verify=False`` reads whatever is there now.
    """
    rel = row["rel_path"]
    if verify and (row.get("content_size") is None or row.get("content_sha256") is None):
        _check_content(row, 0, None, rel)                  # raises: nothing to verify against
    p, twin = _locate(cfg, manifest, row)
    want = row.get("content_size") if verify else None
    blocks, note = [], None
    try:
        for block in iter_content(p, limit=want):
            blocks.append(block)
    except TruncatedStream as e:
        note = e
    content = b"".join(blocks)
    if verify:
        _check_content(row, len(content), hashlib.sha256(content).hexdigest(), rel)
        PIN_STATS["verified"] += 1
        if compression_of(p.name) == "none" and p.stat().st_size > want:
            PIN_STATS["read_up_to_pin"] += 1
    else:
        PIN_STATS["unverified"] += 1
    if twin:
        PIN_STATS["served_from_twin"] += 1
        TWIN_SUBSTITUTIONS.append(rel)

    def replay():
        yield content
        if note is not None:
            raise note
    yield from _parse_lines(replay(), p, bad_lines)


def sha256_file(path, chunk=1 << 20, limit=None) -> str:
    """sha256 of a file's bytes on disk (only the first ``limit`` bytes, when given)."""
    h = hashlib.sha256()
    remaining = limit
    with open(path, "rb") as f:
        while remaining is None or remaining > 0:
            block = f.read(chunk if remaining is None else min(chunk, remaining))
            if not block:
                break
            h.update(block)
            if remaining is not None:
                remaining -= len(block)
    return h.hexdigest()


def _hash_fields(p: Path, size: int, hash_files: bool) -> dict:
    """sha256 on disk + content size / sha256 / truncated flag / readable flag for one file."""
    kind = compression_of(p.name)
    out = {"compression": kind, "sha256": None, "content_size": size if kind == "none" else None,
           "content_sha256": None, "content_truncated": False, "readable": kind != "zstd" or _zstd is not None}
    if not hash_files:
        return out
    _check_magic(p, kind)
    if kind == "none":
        # exactly the `size` bytes seen by stat(): a live log may grow while it is being hashed
        out["sha256"] = out["content_sha256"] = sha256_file(p, limit=size)
        return out
    out["sha256"] = sha256_file(p)
    if out["readable"]:
        n, digest, truncated = _content_digest(p)
        out.update(content_size=n, content_sha256=digest, content_truncated=truncated)
    return out


def _mtime_utc(st) -> str:
    return datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(timespec="seconds")


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


# ---------------------------------------------------------------- Claude Code logs


def classify_claude_path(rel_under_projects: str):
    """Classify a path relative to ``projects/`` -> (kind, fields), or (None, {}) when it is not a session log."""
    rel = rel_under_projects.replace("\\", "/")
    m = _RE_MAIN.match(rel)
    if m:
        return "main", {"project_folder": m["proj"], "session_id": m["sid"], "parent_id": None,
                        "agent_id": None, "workflow_id": None, "gz": bool(m["gz"])}
    m = _RE_SUB.match(rel)
    if m:
        return "subagent", {"project_folder": m["proj"], "session_id": None, "parent_id": m["parent"],
                            "agent_id": m["agent"], "workflow_id": None, "gz": bool(m["gz"])}
    m = _RE_WF_AGENT.match(rel)
    if m:
        return "workflow_agent", {"project_folder": m["proj"], "session_id": None, "parent_id": m["parent"],
                                  "agent_id": m["agent"], "workflow_id": m["wf"], "gz": bool(m["gz"])}
    m = _RE_WF_JOURNAL.match(rel)
    if m:
        return "workflow_journal", {"project_folder": m["proj"], "session_id": None, "parent_id": m["parent"],
                                    "agent_id": None, "workflow_id": m["wf"], "gz": bool(m["gz"])}
    return None, {}


def _walk_files(base: Path):
    for dirpath, _dirnames, filenames in os.walk(base):
        for fname in filenames:
            yield Path(dirpath) / fname


def _empty_claude(source="absent"):
    return [], {"kinds": {}, "gz": 0, "raw": 0, "unrecognised_jsonl": 0, "skipped_non_jsonl_by_suffix": {},
                "catalog_missing_on_disk": 0, "disk_not_in_catalog": 0, "catalog_flag_disagreements": 0,
                "bytes_on_disk": 0, "by_project_folder": {}, "subagent_parents": 0, "orphan_parents": 0,
                "project_folders": 0, "truncated_compressed": 0, "compression_twins_skipped": 0,
                "unreadable_files": 0, "unreadable": []}, None, source


def _first_sessions(found, limit, pin):
    """The files a run limited to ``limit`` sessions reads: main logs in path order, pinned one by one until
    ``limit`` of them could be pinned (one that cannot be read is listed by ``pin`` and does not count), then the
    sub-agent and workflow files of those sessions. Returns the files that were not pinned, as a count."""
    mains = sorted((f for f in found if f[2] == "main"), key=lambda f: f[1])
    chosen = set()
    for p, key, kind, fields in mains:
        if len(chosen) >= limit:
            break
        if pin(p, key, kind, fields):
            chosen.add((fields["project_folder"], fields["session_id"]))
    pinned = len(chosen)
    for p, key, kind, fields in found:
        if kind != "main" and (fields["project_folder"], fields["parent_id"]) in chosen:
            pinned += bool(pin(p, key, kind, fields))
    return len(found) - pinned


def scan_claude(root, hash_files=True, limit=None, projects_dir=PROJECTS_DIR):
    """Pin a Claude Code root (the folder that holds ``projects/``, or the folder of project folders named
    ``projects_dir``). Returns (rows, stats, catalog_info, source).

    The files on disk are the truth; an ``index.jsonl`` catalog, when present, only adds metadata. Catalog
    entries with no file on disk are counted and dropped; files absent from the catalog are kept and counted.

    ``limit`` (a whole number > 0) pins only what a run limited to that many sessions reads: the first ``limit``
    main logs by path that can be read, and their sub-agent and workflow files. Every file is still found and
    classified, but only those are hashed; ``stats["files_not_pinned_by_limit"]`` counts the rest. Without a
    limit the result is what it always was.
    """
    if root is None:
        return _empty_claude()
    root = Path(root)
    projects = root / projects_dir
    if not projects.is_dir():
        raise FileNotFoundError(f"no {projects_dir}/ folder under {root}")

    catalog = {}
    catalog_info = None
    index_path = root / "index.jsonl"
    source = "walk"
    if index_path.exists():
        source = "catalog"
        n, not_objects, bad = 0, 0, []
        for rec in open_jsonl(index_path, bad_lines=bad):
            if not isinstance(rec, dict):
                not_objects += 1
                continue
            n += 1
            key = str(rec.get("archivePath", "")).replace("\\", "/")
            catalog[key] = rec
        catalog_info = {"rel_path": "index.jsonl", "sha256": sha256_file(index_path),
                        "size": index_path.stat().st_size, "records": n, "skipped_lines": not_objects + len(bad)}

    stats = {"kinds": collections.Counter(), "gz": 0, "raw": 0, "unrecognised_jsonl": 0,
             "skipped_non_jsonl_by_suffix": collections.Counter(), "catalog_missing_on_disk": 0,
             "disk_not_in_catalog": 0, "catalog_flag_disagreements": 0, "bytes_on_disk": 0,
             "by_project_folder": collections.defaultdict(collections.Counter), "truncated_compressed": 0,
             "compression_twins_skipped": 0, "unreadable_files": 0, "unreadable": []}
    rows = []
    seen_keys = set()
    found = []
    for p in _walk_files(projects):
        if not (p.name.endswith(".jsonl") or p.name.endswith(".jsonl.gz")):
            stats["skipped_non_jsonl_by_suffix"]["".join(p.suffixes)[-16:]] += 1
            continue
        key = _rel(p, projects)
        seen_keys.add(key)
        kind, fields = classify_claude_path(key)
        if kind is None:
            stats["unrecognised_jsonl"] += 1
            continue
        found.append((p, key, kind, fields))
    plain = {key for _p, key, _k, f in found if not f["gz"]}

    def pin(p, key, kind, fields):
        """Hash one file and add its row; False (and the file listed as unreadable) when it cannot be read."""
        try:
            st = p.stat()
            hashed = _hash_fields(p, st.st_size, hash_files)
        except (OSError, NotCompressed) as e:            # locked by another program, vanished, not gzip data
            stats["unreadable"].append({"rel_path": projects_dir + "/" + key, "kind": kind, "error": _reason(e)})
            return False
        cat = catalog.get(key)
        if cat is None and source == "catalog":
            stats["disk_not_in_catalog"] += 1
        if cat is not None and bool(cat.get("isSubagent")) != (kind != "main"):
            stats["catalog_flag_disagreements"] += 1
        row = {"archive": "claude", "kind": kind, "rel_path": projects_dir + "/" + key, "size": st.st_size,
               "mtime_utc": _mtime_utc(st)}
        row.update(hashed)
        row.update(fields)
        row["catalog"] = {k: cat.get(k) for k in _CATALOG_FIELDS} if cat is not None else None
        rows.append(row)
        stats["kinds"][kind] += 1
        stats["gz" if fields["gz"] else "raw"] += 1
        stats["truncated_compressed"] += bool(row["content_truncated"])
        stats["bytes_on_disk"] += st.st_size
        stats["by_project_folder"][fields["project_folder"]][kind] += 1
        return True

    kept = []
    for p, key, kind, fields in found:
        if fields["gz"] and key[:-len(".gz")] in plain:     # x.jsonl.gz beside x.jsonl: one log, keep the .jsonl
            stats["compression_twins_skipped"] += 1
            continue
        kept.append((p, key, kind, fields))
    if limit:
        stats["files_not_pinned_by_limit"] = _first_sessions(kept, limit, pin) - len(stats["unreadable"])
    else:
        for item in kept:
            pin(*item)
    stats["catalog_missing_on_disk"] = sum(1 for k in catalog if k not in seen_keys)

    mains = {(r["project_folder"], r["session_id"]) for r in rows if r["kind"] == "main"}
    parents = {(r["project_folder"], r["parent_id"]) for r in rows if r["kind"] != "main"}
    stats["subagent_parents"] = len(parents)
    stats["orphan_parents"] = len(parents - mains)
    stats["project_folders"] = len(stats["by_project_folder"])
    stats["unreadable"].sort(key=lambda u: u["rel_path"])
    stats["unreadable_files"] = len(stats["unreadable"])
    stats["kinds"] = dict(stats["kinds"])
    stats["skipped_non_jsonl_by_suffix"] = dict(stats["skipped_non_jsonl_by_suffix"])
    stats["by_project_folder"] = {k: dict(v) for k, v in sorted(stats["by_project_folder"].items())}
    rows.sort(key=lambda r: r["rel_path"])
    return rows, stats, catalog_info, source


# ---------------------------------------------------------------- Codex rollouts


def codex_layout(root: Path):
    """The folders to search under a Codex root, as (label, path) pairs, and the layout's name."""
    if (root / "current").is_dir():
        return [(s, root / "current" / s) for s in CODEX_SUBDIRS if (root / "current" / s).is_dir()], "mirror"
    found = [(s, root / s) for s in CODEX_SUBDIRS if (root / s).is_dir()]
    if found:
        return found, "codex_home"
    return [(root.name or ".", root)], "folder"


def _empty_codex():
    return [], {"files_seen": 0, "unmatched_filenames": 0, "skipped_non_jsonl": 0, "by_subdir": {},
                "variant_combos": {}, "zst_only": 0, "gz": 0, "raw": 0, "zst": 0, "bytes_on_disk": 0,
                "rollout_ids": 0, "unreadable_zst": 0, "truncated_compressed": 0, "layout": "absent",
                "unreadable_files": 0, "unreadable": []}, None, None


def scan_codex(root, hash_files=True, limit=None):
    """Pin the Codex rollouts under a root: one row per rollout id, its preferred form. See ``codex_layout``.

    ``limit`` (a whole number > 0) pins only the rollouts a run limited to that many reads: in path order, until
    ``limit`` readable ones are pinned (a zstd rollout without the zstandard package is pinned, as always, but
    is not read, so it does not count). ``stats["files_not_pinned_by_limit"]`` counts the rollouts left out."""
    if root is None:
        return _empty_codex()
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Codex root does not exist: {root}")
    dirs, layout = codex_layout(root)

    by_id = collections.defaultdict(list)
    stats = {"files_seen": 0, "unmatched_filenames": 0, "skipped_non_jsonl": 0,
             "by_subdir": collections.Counter(), "variant_combos": collections.Counter(),
             "zst_only": 0, "gz": 0, "raw": 0, "zst": 0, "bytes_on_disk": 0, "unreadable_zst": 0,
             "truncated_compressed": 0, "layout": layout, "unreadable_files": 0, "unreadable": []}
    for label, base in dirs:
        for p in _walk_files(base):
            m = _RE_ROLLOUT.match(p.name)
            if not m:
                if ".jsonl" in p.name:
                    stats["unmatched_filenames"] += 1   # jsonl-like but not a rollout name
                else:
                    stats["skipped_non_jsonl"] += 1
                continue
            stats["files_seen"] += 1
            stats["by_subdir"][label] += 1
            by_id[m["rid"]].append((m["ext"] or ".jsonl", label, m["ts"], p))

    rows = []
    items = list(by_id.items())
    for _rid, variants in items:
        variants.sort(key=lambda v: (_CODEX_PREF[v[0]], v[1], str(v[3])))
    if limit:
        items.sort(key=lambda kv: _rel(kv[1][0][3], root))       # the order rows are kept in, and read in
    readable_pinned = 0
    for n_done, (rid, variants) in enumerate(items):
        if limit and readable_pinned >= limit:
            stats["files_not_pinned_by_limit"] = len(items) - n_done
            break
        ext, label, ts, p = variants[0]
        exts = sorted({v[0] for v in variants}, key=_CODEX_PREF.get)
        try:
            st = p.stat()
            hashed = _hash_fields(p, st.st_size, hash_files)
        except (OSError, NotCompressed) as e:            # locked by another program, vanished, not gzip data
            stats["unreadable"].append({"rel_path": _rel(p, root), "kind": "rollout", "error": _reason(e)})
            continue
        stats["variant_combos"][",".join(exts)] += 1
        zst_only = exts == [".zst"]
        stats["zst_only"] += zst_only
        stats[{".gz": "gz", ".jsonl": "raw", ".zst": "zst"}[ext]] += 1
        stats["bytes_on_disk"] += st.st_size
        row = {"archive": "codex", "kind": "rollout", "rel_path": _rel(p, root), "size": st.st_size,
               "mtime_utc": _mtime_utc(st)}
        row.update(hashed)
        row.update({"gz": ext == ".gz", "zst_only": zst_only, "variants": exts, "subdir": label,
                    "file_timestamp": ts, "project_folder": None, "session_id": rid, "parent_id": None,
                    "agent_id": None, "workflow_id": None, "catalog": None})
        stats["unreadable_zst"] += not row["readable"]
        stats["truncated_compressed"] += bool(row["content_truncated"])
        rows.append(row)
        readable_pinned += bool(row["readable"])
    else:
        if limit:
            stats["files_not_pinned_by_limit"] = 0
    stats["rollout_ids"] = len(rows)
    stats["unreadable"].sort(key=lambda u: u["rel_path"])
    stats["unreadable_files"] = len(stats["unreadable"])
    stats["by_subdir"] = dict(stats["by_subdir"])
    stats["variant_combos"] = dict(stats["variant_combos"])
    rows.sort(key=lambda r: r["rel_path"])

    catalog_info = None
    mpath = root / "manifest.json"
    if layout == "mirror" and mpath.exists():
        try:
            m = json.loads(mpath.read_text(encoding="utf-8"))
            n_tr = sum(1 for a in m.get("artifacts", {}).values() if a.get("kind") == "transcript")
            last = m.get("last_success")
        except (ValueError, AttributeError):
            n_tr, last = None, None
        catalog_info = {"rel_path": "manifest.json", "sha256": sha256_file(mpath), "size": mpath.stat().st_size,
                        "transcript_artifacts": n_tr, "last_success": last}
    sidx = (root / "current" / "session_index.jsonl") if layout == "mirror" else (root / "session_index.jsonl")
    session_index = None
    if sidx.exists():
        session_index = {"rel_path": _rel(sidx, root), "sha256": sha256_file(sidx),
                         "records": sum(1 for _ in open_jsonl(sidx, bad_lines=[]))}
    return rows, stats, catalog_info, session_index


# ---------------------------------------------------------------- manifest


def build_snapshot(cfg, hash_files=True, limit=None) -> dict:
    """Pin every log file under the roots in ``cfg`` (either root may be None). Returns the manifest.

    ``limit`` (a whole number > 0) pins only what a run limited to that many sessions (and that many Codex
    rollouts) reads, so a quick try does not hash every log; see ``scan_claude`` and ``scan_codex``. The manifest
    then carries ``"limit"``; a later run on it reads those sessions only. Without a limit (None or 0) the
    manifest is what it always was."""
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
        raise ValueError(f"limit must be a whole number, 0 or more (0 = no limit), not {limit!r}")
    limit = limit or None
    c_rows, c_stats, c_cat, c_src = scan_claude(cfg.get("claude_archive_root"), hash_files=hash_files, limit=limit,
                                                projects_dir=cfg.get(PROJECTS_KEY) or PROJECTS_DIR)
    x_rows, x_stats, x_cat, x_sidx = scan_codex(cfg.get("codex_archive_root"), hash_files=hash_files, limit=limit)
    manifest = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hashed": bool(hash_files),
        "zstandard_available": zstd_available(),
        "privacy": "project_folder values are Claude Code's folder names, which encode your paths and user name; "
                   "do not share this file as is",
        "archives": {
            "claude": {"root_key": "claude_archive_root", "present": cfg.get("claude_archive_root") is not None,
                       "source": c_src, "catalog": c_cat, "stats": c_stats, "rows": c_rows},
            "codex": {"root_key": "codex_archive_root", "present": cfg.get("codex_archive_root") is not None,
                      "source": "walk", "catalog": x_cat, "session_index": x_sidx, "stats": x_stats, "rows": x_rows},
        },
    }
    if limit:
        manifest["limit"] = limit
    return manifest


def manifest_bytes(manifest: dict) -> bytes:
    # backslashreplace writes a lone surrogate (a file name that is not UTF-8, as Python decodes it on Linux) as a
    # JSON escape, which reads back to the same string; every other manifest is byte-for-byte what it was
    return (json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8", "backslashreplace")


def manifest_sha256(manifest: dict) -> str:
    return hashlib.sha256(manifest_bytes(manifest)).hexdigest()


def write_snapshot(manifest: dict, out) -> str:
    """Write the manifest and a ``<out>.sha256`` file beside it; return the manifest's sha256 (of the file bytes)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = manifest_bytes(manifest)
    atomic_write(out, data)
    digest = hashlib.sha256(data).hexdigest()
    atomic_write(Path(str(out) + ".sha256"), f"{digest}  {out.name}\n", text=True)
    return digest


def load_snapshot(path) -> dict:
    try:
        m = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as e:                     # not JSON, or not UTF-8 text at all
        raise ValueError(f"{path}: not a snapshot file (not valid JSON: {str(e)[:200]})") from e
    if not isinstance(m, dict):
        raise ValueError(f"{path}: not a snapshot file (it holds JSON, but not an object)")
    if m.get("schema") != SCHEMA:
        raise ValueError(f"{path}: not a snapshot written by this version (schema {m.get('schema')!r}, want {SCHEMA}); "
                         f"pin again")
    return m


def snapshot_rows(manifest: dict, archive: str, kinds=None):
    """Rows of one archive ('claude' or 'codex'), optionally only the given kind or kinds."""
    rows = manifest["archives"][archive]["rows"]
    if kinds is None:
        return list(rows)
    if isinstance(kinds, str):
        kinds = (kinds,)
    return [r for r in rows if r["kind"] in kinds]


# ---------------------------------------------------------------- report


def summarize(manifest: dict, top=0) -> str:
    """Plain-language counts. ``top`` > 0 also lists the largest project folders by name (private: names encode
    your paths)."""
    c = manifest["archives"]["claude"]
    x = manifest["archives"]["codex"]
    cs, xs = c["stats"], x["stats"]
    out = [f"snapshot {manifest['schema']}, made {manifest['created_utc']}, "
           f"{'files hashed' if manifest['hashed'] else 'counts only (no hashing)'}"]
    if manifest.get("limit"):
        lim = manifest["limit"]
        missed = cs.get('files_not_pinned_by_limit', 0) + xs.get('files_not_pinned_by_limit', 0)
        out.append(f"limited to {the_first(lim, 'session')} (and {'rollout' if lim == 1 else 'rollouts'}): "
                   f"{count(missed, 'file')} found {'was' if missed == 1 else 'were'} not pinned")
    if c.get("present", True):
        out += [f"Claude Code: {count(sum(cs['kinds'].values()), 'log file')} in "
                f"{count(cs['project_folders'], 'project folder')} "
                f"({cs['bytes_on_disk'] / 1e9:.2f} GB on disk): {cs['kinds']}",
                f"  gzip-compressed {cs['gz']}, plain {cs['raw']}; sub-agent parents {cs['subagent_parents']} "
                f"(with no main log: {cs['orphan_parents']}); other .jsonl files not recognised as logs: "
                f"{cs['unrecognised_jsonl']}"]
        if c["source"] == "catalog":
            out.append(f"  catalog index.jsonl: {c['catalog']['records']} entries; missing on disk "
                       f"{cs['catalog_missing_on_disk']}, on disk but not in it {cs['disk_not_in_catalog']}")
        if cs.get("truncated_compressed"):
            out.append(f"  compressed files that end early or hold damaged data: {cs['truncated_compressed']}")
        if cs.get("compression_twins_skipped"):
            out.append(f"  .jsonl.gz copies skipped because the plain .jsonl of the same log was pinned: "
                       f"{cs['compression_twins_skipped']}")
        if cs.get("unreadable_files"):
            out.append(f"  files that could not be read, not pinned: {cs['unreadable_files']} (listed under "
                       f"unreadable in the manifest)")
        if c.get("catalog") and c["catalog"].get("skipped_lines"):
            out.append(f"  catalog lines that are not JSON objects, skipped: {c['catalog']['skipped_lines']}")
        if top:
            out.append(f"  largest {top} project folders by file count (raw folder names: private, do not share):")
            folders = sorted(cs["by_project_folder"].items(), key=lambda kv: -sum(kv[1].values()))
            for name, kinds in folders[:top]:
                out.append(f"    {sum(kinds.values()):5d}  {name}")
    else:
        out.append("Claude Code: no root given")
    if x.get("present", True):
        out += [f"Codex: {count(xs['rollout_ids'], 'rollout')} ({xs['bytes_on_disk'] / 1e9:.2f} GB on disk, layout "
                f"{xs.get('layout')}): plain {xs['raw']}, gzip {xs['gz']}, zstd {xs['zst']}"]
        if xs.get("unreadable_zst"):
            out.append(f"  zstd rollouts that cannot be read without the zstandard package: {xs['unreadable_zst']} "
                       f"(python -m pip install zstandard, then pin again)")
        if xs.get("truncated_compressed"):
            out.append(f"  compressed rollouts that end early or hold damaged data: {xs['truncated_compressed']}")
        if xs.get("unreadable_files"):
            out.append(f"  rollouts that could not be read, not pinned: {xs['unreadable_files']} (listed under "
                       f"unreadable in the manifest)")
        if xs["unmatched_filenames"]:
            out.append(f"  .jsonl files not named like a rollout, skipped: {xs['unmatched_filenames']}")
    else:
        out.append("Codex: no root given")
    return "\n".join(out)


def _limit_arg(value: str) -> int:
    """argparse type for ``--limit``: a whole number, 0 or more (0 = no limit)."""
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {value!r}") from None
    if n < 0:
        raise argparse.ArgumentTypeError(f"must be 0 or more (0 = no limit), not {n}")
    return n


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m agent_logs.archive_snapshot", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--claude-root", default=None, help="the folder that holds Claude Code's projects/ (usually ~/.claude)")
    p.add_argument("--codex-root", default=None, help="optional: ~/.codex, a Codex sessions folder, or a mirror with current/")
    p.add_argument("--config", default=None, help=f"a roots file instead of the two folders (default: ${CONFIG_ENV}, "
                                                  f"then config/archives.local.json in this folder)")
    p.add_argument("--out", default=None, help="where to write the manifest (required unless --dry-run)")
    p.add_argument("--dry-run", action="store_true", help="print counts only; hash no files; write nothing")
    p.add_argument("--limit", type=_limit_arg, default=None,
                   help="pin only the first N sessions by path, with their sub-agent logs, and the first N Codex "
                        "rollouts (0 = no limit, the same as leaving it out)")
    p.add_argument("--top", type=int, default=0, help="also list this many project folders by name (private)")
    args = p.parse_args(argv)
    for flag, value in (("--claude-root", args.claude_root), ("--codex-root", args.codex_root),
                        ("--config", args.config), ("--out", args.out)):
        if value is not None and not value.strip():          # as bash gives for an unset variable: --out "$PIN"
            p.error(f"{flag} was given an empty name: name the folder or file, or leave the option out")

    try:
        if args.claude_root or args.codex_root:
            cfg = roots_config(args.claude_root, args.codex_root)
        else:
            cfg = load_archives_config(args.config)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not args.dry_run and not args.out:
        print("error: --out is required (or pass --dry-run)", file=sys.stderr)
        return 2
    manifest = build_snapshot(cfg, hash_files=not args.dry_run, limit=args.limit)
    print(summarize(manifest, top=args.top))
    if args.dry_run:
        print("\ndry run: nothing written, no file hashed")
        return 0
    out = Path(args.out)
    digest = write_snapshot(manifest, out)
    print(f"\nmanifest written: {out}")
    print(f"manifest sha256: {digest}")
    print("The manifest holds your project-folder names, which encode your paths and user name: do not share it as is.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
