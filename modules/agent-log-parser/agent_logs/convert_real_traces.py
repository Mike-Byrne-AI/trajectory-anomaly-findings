"""Convert Claude Code session logs into a simple trace file: one JSON line per session,
``{"id": <str>, "tokens": <the session's rendered text>}``.

The text uses the same frame as ``agent_logs/cc_events.py``: ``[user] ...``, ``[claude] ...``,
``[tool_use:NAME] <json input>``, ``[tool_result:NAME] <text>``, one line per content block. Tool names
are kept as they are (Bash, Read, Edit, ...), thinking blocks and side-chain (sub-agent) records are
left out, and only the main session logs directly inside each project folder are read.

This is a smaller, separate renderer: it shares no code with ``agent_logs/cc_events.py``, which is why the
tests use it as an independent check of that parser's text. For labelled rows use
``agent-logs`` (``python -m agent_logs``) instead.

Nothing is sent anywhere; the logs are only read. The ``id`` holds the project folder's name, which
encodes your path and user name, and ``tokens`` holds your session text: do not share the output as is.

Usage::

    python -m agent_logs.convert_real_traces --out traces.jsonl                    # a mixed sample of 20 sessions
    python -m agent_logs.convert_real_traces --project myrepo --n 50 --out traces.jsonl
    python -m agent_logs.convert_real_traces --exclude scratch --exclude tmp --out traces.jsonl
    python -m agent_logs.convert_real_traces --list-projects
"""

import argparse
import ast
import json
import random
import re
import sys
from pathlib import Path

DEFAULT_ROOT = Path.home() / ".claude" / "projects"
BLOCK_USER = "[user]"
BLOCK_CLAUDE = "[claude]"
_SURROGATE = re.compile("[\ud800-\udfff]")


def _stringify_input(raw):
    """A tool_use input as compact JSON (a Python-repr string is parsed first)."""
    if isinstance(raw, dict):
        try:
            return json.dumps(raw, ensure_ascii=False)
        except Exception:
            return str(raw)
    if isinstance(raw, str):
        try:
            return json.dumps(ast.literal_eval(raw), ensure_ascii=False)
        except Exception:
            return raw
    return json.dumps(raw, ensure_ascii=False)


def _result_text(content):
    """A tool_result's text: a string, or the text items of a list joined by newlines."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict) and b.get("type") == "text":
                parts.append(b.get("text", ""))
            elif isinstance(b, str):
                parts.append(b)
        return "\n".join(parts)
    return "" if content is None else str(content)


def render_session(records):
    """Render one session's records as the tagged trace text. Returns (text, number of tool blocks)."""
    id_to_name = {}
    for o in records:
        if not isinstance(o, dict) or o.get("isSidechain"):
            continue
        msg = o.get("message") if isinstance(o.get("message"), dict) else {}
        content = msg.get("content")
        if isinstance(content, list):
            for b in content:
                if isinstance(b, dict) and b.get("type") == "tool_use":
                    tid = b.get("id")
                    if tid:
                        id_to_name[tid] = str(b.get("name", "unknown"))

    lines = []
    n_tool = 0
    for o in records:
        if not isinstance(o, dict) or o.get("isSidechain"):
            continue
        typ = o.get("type")
        if typ not in ("user", "assistant"):
            continue
        msg = o.get("message") if isinstance(o.get("message"), dict) else {}
        content = msg.get("content")
        tag = BLOCK_CLAUDE if typ == "assistant" else BLOCK_USER

        if isinstance(content, str):
            text = content.strip()
            if text:
                lines.append(f"{tag} {text}")
            continue
        if not isinstance(content, list):
            continue
        for b in content:
            if not isinstance(b, dict):
                continue
            bt = b.get("type")
            if bt == "text":
                text = (b.get("text") or "").strip()
                if text:
                    lines.append(f"{tag} {text}")
            elif bt == "tool_use":
                name = str(b.get("name", "unknown"))
                lines.append(f"[tool_use:{name}] {_stringify_input(b.get('input'))}")
                n_tool += 1
            elif bt == "tool_result":
                name = id_to_name.get(b.get("tool_use_id"), "unknown")
                lines.append(f"[tool_result:{name}] {_result_text(b.get('content'))}")
                n_tool += 1

    return _SURROGATE.sub("\ufffd", "\n".join(lines)), n_tool


def load_records(path):
    """The records of one .jsonl file; malformed lines are skipped."""
    recs = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            try:
                recs.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
    return recs


def project_dirs(root, project=None, exclude=()):
    """Project folders under root whose name contains `project` (when given) and none of `exclude`."""
    out = []
    for d in sorted(Path(root).iterdir()):
        name = d.name.lower()
        if not d.is_dir():
            continue
        if project and project.lower() not in name:
            continue
        if any(x.lower() in name for x in exclude):
            continue
        out.append(d)
    return out


def candidate_files(root, project=None, exclude=()):
    files = []
    for d in project_dirs(root, project, exclude):
        files.extend(sorted(d.glob("*.jsonl")))
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m agent_logs.convert_real_traces", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(DEFAULT_ROOT),
                    help="Claude Code's projects folder (default ~/.claude/projects; ~/.claude works too)")
    ap.add_argument("--project", default=None, help="only project folders whose name contains this text")
    ap.add_argument("--exclude", action="append", default=[],
                    help="leave out project folders whose name contains this text (repeatable)")
    ap.add_argument("--n", type=int, default=20, help="number of sessions to write (default 20)")
    ap.add_argument("--min-tool-blocks", type=int, default=4, help="skip sessions with fewer tool blocks (default 4)")
    ap.add_argument("--min-bytes", type=int, default=2000, help="skip sessions whose text is shorter (default 2000)")
    ap.add_argument("--max-bytes", type=int, default=50000, help="skip sessions whose text is longer (default 50000)")
    ap.add_argument("--seed", type=int, default=42, help="sampling seed (default 42)")
    ap.add_argument("--out", default=None, help="the output .jsonl file (required unless --list-projects)")
    ap.add_argument("--list-projects", action="store_true", help="list the project folders and their log counts")
    args = ap.parse_args(argv)

    root = Path(args.root).expanduser()
    if (root / "projects").is_dir():
        root = root / "projects"
    if not root.is_dir():
        print(f"no Claude Code projects folder at {root}", file=sys.stderr)
        return 1

    if args.list_projects:
        for d in project_dirs(root, args.project, args.exclude):
            print(f"{len(list(d.glob('*.jsonl'))):5d}  {d.name}")
        return 0
    if not args.out:
        ap.error("--out is required")

    files = candidate_files(root, args.project, args.exclude)
    rng = random.Random(args.seed)
    rng.shuffle(files)

    emitted = []
    scanned = 0
    skipped = {"unreadable": 0, "ineligible": 0, "too_short": 0, "too_long": 0, "empty": 0}
    for f in files:
        if len(emitted) >= args.n:
            break
        scanned += 1
        try:
            tokens, n_tool = render_session(load_records(f))
        except Exception:
            skipped["unreadable"] += 1
            continue
        if not tokens:
            skipped["empty"] += 1
            continue
        if n_tool < args.min_tool_blocks:
            skipped["ineligible"] += 1
            continue
        nbytes = len(tokens.encode("utf-8"))
        if nbytes < args.min_bytes:
            skipped["too_short"] += 1
            continue
        if nbytes > args.max_bytes:
            skipped["too_long"] += 1
            continue
        emitted.append({"id": f"real_{f.parent.name}_{f.stem[:8]}", "tokens": tokens})

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        for rec in emitted:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"read {scanned} session file(s); wrote {len(emitted)} trace(s) to {out}")
    print(f"  skipped: {skipped}")
    if emitted:
        sizes = sorted(len(r["tokens"].encode("utf-8")) for r in emitted)
        print(f"  text size range: {sizes[0]} .. {sizes[-1]} bytes (median {sizes[len(sizes) // 2]})")
    if len(emitted) < args.n:
        print(f"  wanted {args.n} but found only {len(emitted)} that qualify "
              f"(loosen --min-bytes / --max-bytes / --min-tool-blocks, or widen --project)")
    print("The output holds your project-folder names and session text: do not share it as is.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
