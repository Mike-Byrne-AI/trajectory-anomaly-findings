"""CodeTraceBench adapter: each trajectory's archive (bench_artifacts/full/<traj_id>.tar.zst) -> numbered steps
(one executed command = one step, the benchmark's own unit) -> a rendered text with byte spans for every step.

    python -m lexical_floor.ctb_adapter --render-all       aligned trajectories -> <data-dir>/rendered/
    python -m lexical_floor.ctb_adapter --align-check      parsed step counts vs the manifest's, per agent scaffold

<data-dir> is data/codetracebench under the folder you run the command in, unless --data-dir names another;
`python -m lexical_floor.ctb_download` puts the data there and `python -m lexical_floor.ctb_rows` reads it from
there, and all three take the same --data-dir. Needs pandas with pyarrow (the manifest is parquet) and
zstandard (the archives). About half a minute of CPU.

How steps are counted, per agent scaffold. The rules were fixed by matching the parsed count to the manifest's
step_count on every archive before any label was read; a trajectory whose count differs is left out and
counted, never renumbered:
  mini-SWE-agent  *.traj.json -> messages; a step = an assistant message whose content holds a ```bash block;
                  its observation = the next user message containing <returncode>.
  SWE-agent       *.traj -> trajectory[]; a step = one entry (thought + action; observation).
  OpenHands       the per-call *-<timestamp>.json logs read in timestamp order, where a step = a tool call (by
                  tool_call_id, first appearance) that has a `tool` response somewhere ("think" included,
                  "finish" has none); or, when the archive holds an event stream (.../events/N.json), a step = an
                  observation event that names its cause, in cause order.
  Terminus2       agent-logs/episode-N/response.txt (lenient JSON) -> each command object is a step, in episode
                  and list order; the next episode's prompt.txt after "New Terminal Output:" is the observation
                  of the batch's last command.

The adapter never reads a label: an archive member whose name holds annotation, label, codetracer or steps.json
is never opened (`Artifact.read` refuses it), and only lexical_floor.ctb_rows reads the manifest's label column. The
rendered frame (<<TASK>>, <<STEP k>>, <<ACTION kind=K>>, <<OBSERVATION>>) shares no marker with the [user] /
[claude] / [tool_use:NAME] / [tool_result:NAME] frame the research record's language models were trained on.

Output, per aligned trajectory, under <data-dir>/rendered/traj/<traj_id>/: steps.jsonl (one step per line),
text.txt (the rendered text, UTF-8 with LF line endings) and spans.json (for every step, byte offsets into
text.txt of its action and observation, the prospective cut right after the action and the retrospective cut
after the observation). <data-dir>/rendered/trajectories.jsonl lists the trajectories, one per line, without
labels.
"""
import argparse
import collections
import io
import json
import re
import sys
import tarfile
import time
from pathlib import Path

if not __package__:                      # run as a file, not with -m or as an installed command
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# the default --data-dir of all three CodeTraceBench steps: relative, so resolved against the current folder
DATA_DIR = Path("data") / "codetracebench"
PROG = "python -m lexical_floor.ctb_adapter"
MANIFEST_NAME = "bench_manifest.verified.parquet"
RENDERED = "rendered"                              # the adapter's output folder inside the data folder
KINDS = ("shell", "edit", "view", "search", "submit", "think", "other")
FORBIDDEN = ("annotation", "label", "codetracer", "steps.json")
TASK_TAG, OBS_TAG = "<<TASK>>", "<<OBSERVATION>>"


def step_tag(k):
    return f"<<STEP {k}>>"


def action_tag(kind):
    return f"<<ACTION kind={kind}>>"


# ---------------------------------------------------------------- artifact access


class Artifact:
    """A tar.zst artifact held in memory; members are read lazily and FORBIDDEN names are never read."""

    def __init__(self, path):
        import zstandard as zstd
        with open(path, "rb") as fh:
            data = zstd.ZstdDecompressor().stream_reader(fh).read()
        self.tf = tarfile.open(fileobj=io.BytesIO(data))
        self.members = {m.name: m for m in self.tf.getmembers() if m.isfile()}
        self.forbidden_present = sorted(n for n in self.members if any(f in Path(n).name.lower() for f in FORBIDDEN))
        self.read_names = []

    def names(self):
        return sorted(self.members)

    def read(self, name, errors="replace"):
        if any(f in Path(name).name.lower() for f in FORBIDDEN):
            raise PermissionError(f"refusing to read a label-side member: {name}")
        self.read_names.append(name)
        return self.tf.extractfile(self.members[name]).read().decode("utf-8", errors)


def lenient_json(txt):
    try:
        return json.loads(txt)
    except Exception:
        pass
    i, j = txt.find("{"), txt.rfind("}")
    if i >= 0 and j > i:
        try:
            return json.loads(txt[i:j + 1])
        except Exception:
            return None
    return None


def _text_of(content):
    """OpenAI-style message content: str, or a list of {type: text, text} parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
    return "" if content is None else str(content)


# ---------------------------------------------------------------- action kinds (the first word of the command decides)

_VIEW = re.compile(r"^(cat|head|tail|less|more|ls|tree|pwd|stat|wc|file|which|type|nl|od|du|df|env|printenv|open|goto|scroll_up|scroll_down)\b")
_SEARCH = re.compile(r"^(grep|rg|ag|find|fd|locate|search_file|search_dir|find_file|ack)\b")
_EDIT = re.compile(r"^(sed\s+-i|tee|cp|mv|mkdir|touch|rm|patch|git\s+apply|apply_patch|edit|create|insert|str_replace|chmod|chown|ln)\b"
                   r"|^(cat|printf|echo)\b.*(>>?|<<)\s*\S|^python3?\s+-\s*<<|^(python3?|node)\s+-c\b.*open\(")
_SUBMIT = re.compile(r"^(submit|exit|git\s+diff\s*>|finish)\b")


def classify_command(cmd):
    c = (cmd or "").strip()
    if not c:
        return "other"
    first = c.split("\n", 1)[0].strip()
    if _SUBMIT.match(first):
        return "submit"
    if _SEARCH.match(first):
        return "search"
    if _EDIT.match(first):
        return "edit"
    if _VIEW.match(first):
        return "view"
    return "shell"


def classify_openhands(fn, args):
    if fn in ("execute_bash", "execute_ipython_cell"):
        return classify_command(args.get("command") or args.get("code") or "") if isinstance(args, dict) else "shell"
    if fn == "str_replace_editor":
        sub = (args.get("command") or "") if isinstance(args, dict) else ""
        return "view" if sub == "view" else ("edit" if sub in ("create", "str_replace", "insert", "undo_edit") else "other")
    if fn == "think":
        return "think"
    if fn == "finish":
        return "submit"
    return "other"


# ---------------------------------------------------------------- per-scaffold parsers -> (task_text, steps)


def parse_miniswe(art):
    srcs = sorted(n for n in art.names() if n.endswith(".traj.json"))
    if not srcs:
        return None, [], "no_source"
    d = json.loads(art.read(srcs[0]))
    msgs = d.get("messages") or []
    task = next((_text_of(m.get("content")) for m in msgs if m.get("role") == "user"), "")
    steps = []
    for i, m in enumerate(msgs):
        c = m.get("content")
        if m.get("role") != "assistant" or not isinstance(c, str) or "```bash" not in c:
            continue
        obs = None
        for m2 in msgs[i + 1:]:
            c2 = m2.get("content")
            if m2.get("role") == "user" and isinstance(c2, str) and "<returncode>" in c2:
                obs = c2
                break
        mm = re.search(r"```bash\s*\n(.*?)\n?```", c, re.DOTALL)
        cmd = mm.group(1).strip() if mm else c
        steps.append({"kind": classify_command(cmd), "tool": "bash", "action": c, "observation": obs, "batch": None})
    return task, steps, "ok" if steps else "no_steps"


def parse_sweagent(art):
    srcs = sorted(n for n in art.names() if n.endswith(".traj"))
    if not srcs:
        return None, [], "no_source"
    d = json.loads(art.read(srcs[0]))
    traj = d.get("trajectory") or []
    hist = d.get("history") or []
    task = next((_text_of(h.get("content")) for h in hist if h.get("role") == "user"), "")
    steps = []
    for e in traj:
        act = e.get("action") or ""
        thought = e.get("thought") or e.get("response") or ""
        steps.append({"kind": classify_command(act), "tool": "bash", "action": (thought.rstrip() + "\n" + act) if thought else act,
                      "observation": e.get("observation"), "batch": None})
    return task, steps, "ok" if steps else "no_steps"


_TS = re.compile(r"-(\d+\.\d+)\.json$")
_EV = re.compile(r"/events/(\d+)\.json$")


def _openhands_event_action(a):
    """(kind, tool, action text) for one OpenHands event-stream ACTION event."""
    act = a.get("action") or ""
    args = a.get("args") if isinstance(a.get("args"), dict) else {}
    if act in ("run", "run_ipython"):
        cmd = args.get("command") or args.get("code") or ""
        if not cmd and isinstance(a.get("message"), str) and a["message"].startswith("Running command:"):
            cmd = a["message"][len("Running command:"):].strip()
        return classify_command(cmd), act, f"{act}: {cmd}"
    if act == "edit":
        sub = args.get("command") or ""
        return ("view" if sub == "view" else "edit"), act, f"edit: {json.dumps(args, ensure_ascii=False)}"
    if act == "read":
        return "view", act, f"read: {json.dumps(args, ensure_ascii=False)}"
    if act == "think":
        return "think", act, f"think: {args.get('thought') or ''}"
    if act == "finish":
        return "submit", act, f"finish: {json.dumps(args, ensure_ascii=False)}"
    return "other", act or "event", f"{act}: {json.dumps(args, ensure_ascii=False) if args else (a.get('message') or '')}"


def parse_openhands_events(art, ev_names):
    """The OpenHands event-stream layout (TerminalBench runs: sessions/sessions/<id>/events/N.json). One step = an observation event
    carrying an int `cause`, in cause (action id) order; the action is the caused event (run, edit, read, think, recall and so on),
    the observation is the event's content. CodeTracer, the benchmark authors' tool, seeds steps from run / run_ipython events
    only; matching the manifest's step counts showed that every caused observation is a step here."""
    events = []
    for n in ev_names:
        try:
            ev = json.loads(art.read(n))
        except Exception:
            continue
        if isinstance(ev, dict) and isinstance(ev.get("id"), int):
            events.append(ev)
    events.sort(key=lambda e: e["id"])
    by_id = {e["id"]: e for e in events}
    obs = {}
    for e in events:
        if "observation" in e and isinstance(e.get("cause"), int):
            obs.setdefault(e["cause"], e)
    task = ""
    for e in events:
        if e.get("action") == "message" and e.get("source") == "user":
            task = _text_of((e.get("args") or {}).get("content")) or (e.get("message") or "")
            break
    steps = []
    for aid in sorted(obs):
        a = by_id.get(aid, {})
        o = obs[aid]
        kind, tool, text = _openhands_event_action(a)
        content = o.get("content")
        steps.append({"kind": kind, "tool": tool, "action": text,
                      "observation": content if isinstance(content, str) else _text_of(content if content is not None else o.get("message")),
                      "batch": None})
    return task, steps, "ok" if steps else "no_steps"


def parse_openhands(art):
    ev_names = [n for n in art.names() if _EV.search(n)]
    if ev_names:
        return parse_openhands_events(art, ev_names)
    calls = sorted((n for n in art.names() if _TS.search(n)), key=lambda n: float(_TS.search(n).group(1)))
    if not calls:
        return None, [], "no_source"
    seen, order, task = {}, [], ""
    for cf in calls:
        d = json.loads(art.read(cf))
        msgs = d.get("messages") or []
        if not task:
            task = next((_text_of(m.get("content")) for m in msgs if m.get("role") == "user"), "")
        resp = {m.get("tool_call_id"): _text_of(m.get("content")) for m in msgs if m.get("role") == "tool"}
        for m in msgs:
            if m.get("role") != "assistant":
                continue
            for tc in (m.get("tool_calls") or []):
                tid = tc.get("id")
                fn = (tc.get("function") or {}).get("name", "")
                arg_s = (tc.get("function") or {}).get("arguments", "")
                if tid not in seen:
                    seen[tid] = {"fn": fn, "args": arg_s, "obs": None}
                    order.append(tid)
                if tid in resp and seen[tid]["obs"] is None:
                    seen[tid]["obs"] = resp[tid]
    steps = []
    for tid in order:
        s = seen[tid]
        if s["obs"] is None:
            continue
        try:
            args = json.loads(s["args"]) if isinstance(s["args"], str) else (s["args"] or {})
        except Exception:
            args = {}
        steps.append({"kind": classify_openhands(s["fn"], args), "tool": s["fn"], "action": f"{s['fn']}({s['args']})",
                      "observation": s["obs"], "batch": None})
    return task, steps, "ok" if steps else "no_steps"


def parse_terminus2(art):
    eps = sorted({int(m.group(1)) for n in art.names() for m in [re.search(r"episode-(\d+)/", n)] if m})
    if not eps:
        return None, [], "no_source"
    by_ep = {}
    for n in art.names():
        m = re.search(r"episode-(\d+)/(response|prompt)\.txt$", n)
        if m:
            by_ep.setdefault(int(m.group(1)), {})[m.group(2)] = n
    task = art.read(by_ep[eps[0]]["prompt"]) if "prompt" in by_ep.get(eps[0], {}) else ""
    steps = []
    for e in eps:
        if "response" not in by_ep.get(e, {}):
            continue
        obj = lenient_json(art.read(by_ep[e]["response"]))
        cmds = (obj.get("commands") or []) if isinstance(obj, dict) else []
        obs = None
        if "prompt" in by_ep.get(e + 1, {}):
            p = art.read(by_ep[e + 1]["prompt"])
            k = p.find("New Terminal Output:")
            obs = p[k + len("New Terminal Output:"):].strip() if k >= 0 else p.strip()
        for j, c in enumerate(cmds):
            ks = c.get("keystrokes", "") if isinstance(c, dict) else str(c)
            steps.append({"kind": classify_command(ks), "tool": "keystrokes", "action": ks,
                          "observation": obs if j == len(cmds) - 1 else None, "batch": e})
    return task, steps, "ok" if steps else "no_steps"


PARSERS = {"mini-SWE-agent": parse_miniswe, "SWE-agent": parse_sweagent, "OpenHands": parse_openhands, "Terminus2": parse_terminus2}


def parse_artifact(path, agent):
    art = Artifact(path)
    task, steps, status = PARSERS[agent](art)
    for k, s in enumerate(steps, 1):
        s["step_id"] = k
    return {"task": task or "", "steps": steps, "status": status, "forbidden_present": art.forbidden_present, "read": art.read_names}


# ---------------------------------------------------------------- render (never-trained frame) + byte spans


def render(task, steps):
    """-> (text, spans). spans[i] = {step_id, action_start, action_end, obs_start, obs_end, cut_prospective, cut_retrospective}; all
    byte offsets into text.encode('utf-8'). The prospective cut is right after the action text's newline (the observation is never in
    the prefix); the retrospective cut is after the observation (or equals the prospective cut when the step has none)."""
    parts, spans, pos = [], [], 0

    def emit(s):
        nonlocal pos
        parts.append(s)
        pos += len(s.encode("utf-8"))

    emit(TASK_TAG + "\n" + (task or "").rstrip("\n") + "\n")
    for s in steps:
        emit(step_tag(s["step_id"]) + "\n" + action_tag(s["kind"]) + "\n")
        a0 = pos
        emit((s["action"] or "").rstrip("\n") + "\n")
        a1 = pos
        o0 = o1 = None
        if s.get("observation") is not None:
            emit(OBS_TAG + "\n")
            o0 = pos
            emit((s["observation"] or "").rstrip("\n") + "\n")
            o1 = pos
        spans.append({"step_id": s["step_id"], "action_start": a0, "action_end": a1, "obs_start": o0, "obs_end": o1,
                      "cut_prospective": a1, "cut_retrospective": o1 if o1 is not None else a1})
    return "".join(parts), spans


# ---------------------------------------------------------------- stages


def manifest_path(data_dir=DATA_DIR):
    return Path(data_dir) / MANIFEST_NAME


def load_manifest(data_dir=DATA_DIR):
    """The verified manifest as a pandas DataFrame. Raises FileNotFoundError, saying what to run, when it is absent."""
    try:
        import pandas as pd
        import pyarrow  # noqa: F401  (pandas reads parquet through it)
    except ImportError as e:
        raise ImportError(f"reading the CodeTraceBench manifest needs pandas and pyarrow ({e}); "
                          f"python -m pip install pandas pyarrow") from None
    p = manifest_path(data_dir)
    if not p.is_file():
        raise FileNotFoundError(f"no CodeTraceBench manifest at {p}: run python -m lexical_floor.ctb_download first, "
                                f"or pass the --data-dir it staged the data in (the default, data/codetracebench, is "
                                f"read from the folder you run the command in)")
    return pd.read_parquet(p)


def _write_lines(path, items):
    """One JSON object per line, UTF-8, LF line endings on every platform."""
    Path(path).write_bytes("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items).encode("utf-8"))


def align_check(df, out_path=None, verbose=True, data_dir=DATA_DIR):
    """Parsed step count vs the manifest's step_count for every trajectory -> a summary dict (and JSON at out_path)."""
    data_dir = Path(data_dir)
    rows, t0 = [], time.time()
    for _, r in df.iterrows():
        rec = {"traj_id": r.traj_id, "agent": r.agent, "model": r.model, "step_count": int(r.step_count)}
        if not isinstance(r.artifact_path, str):
            rec.update(parsed=None, reason="artifact_missing")
        else:
            p = data_dir / r.artifact_path
            if not p.exists():
                rec.update(parsed=None, reason="artifact_not_staged")
            else:
                try:
                    res = parse_artifact(p, r.agent)
                    n = len(res["steps"])
                    rec.update(parsed=n, reason="ok" if (res["status"] == "ok" and n == int(r.step_count)) else
                               (res["status"] if res["status"] != "ok" else "mismatch"), forbidden_present=res["forbidden_present"])
                except Exception as e:  # noqa: BLE001
                    rec.update(parsed=None, reason="error", error=repr(e)[:200])
        rows.append(rec)
    per = collections.defaultdict(lambda: collections.Counter())
    for x in rows:
        per[x["agent"]][x["reason"]] += 1
    summary = {a: dict(c) for a, c in per.items()}
    out = {"n": len(rows), "aligned": sum(1 for x in rows if x["reason"] == "ok"), "per_scaffold": summary, "rows": rows,
           "elapsed_s": round(time.time() - t0, 1), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if verbose:
        for a, c in summary.items():
            print(f"  {a:16s} " + ", ".join(f"{k} {v}" for k, v in sorted(c.items(), key=lambda kv: -kv[1])))
        print(f"  aligned {out['aligned']} / {out['n']}  [{out['elapsed_s']}s]")
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_bytes((json.dumps(out, indent=1) + "\n").encode("utf-8"))
    return out


def render_all(df, out_dir=None, verbose=True, data_dir=DATA_DIR):
    """Aligned trajectories -> out_dir/traj/<traj_id>/{steps.jsonl, text.txt, spans.json} and the label-free index
    out_dir/trajectories.jsonl; returns the index. out_dir defaults to <data_dir>/rendered."""
    data_dir = Path(data_dir)
    out_dir = Path(out_dir) if out_dir is not None else data_dir / RENDERED
    out_dir.mkdir(parents=True, exist_ok=True)
    idx, n_ok, t0 = [], 0, time.time()
    n_missing = n_misaligned = 0
    for _, r in df.iterrows():
        if not isinstance(r.artifact_path, str) or not (data_dir / r.artifact_path).exists():
            n_missing += 1
            continue
        res = parse_artifact(data_dir / r.artifact_path, r.agent)
        if res["status"] != "ok" or len(res["steps"]) != int(r.step_count):
            n_misaligned += 1
            continue
        text, spans = render(res["task"], res["steps"])
        d = out_dir / "traj" / r.traj_id
        d.mkdir(parents=True, exist_ok=True)
        _write_lines(d / "steps.jsonl", res["steps"])
        (d / "text.txt").write_bytes(text.encode("utf-8"))          # bytes, so spans.json's offsets hold everywhere
        (d / "spans.json").write_bytes(json.dumps(spans).encode("utf-8"))
        bench = "SWE-bench" if str(r.source_relpath or "").startswith("swe_raw") else "TerminalBench"
        idx.append({"traj_id": r.traj_id, "agent": r.agent, "model": r.model, "bench": bench, "task_name": r.task_name,
                    "difficulty": r.difficulty, "solved": None if r.solved is None else bool(r.solved), "n_steps": int(r.step_count),
                    "n_bytes": len(text.encode("utf-8")), "kinds": dict(collections.Counter(s["kind"] for s in res["steps"]))})
        n_ok += 1
        if verbose and n_ok % 100 == 0:
            print(f"  rendered {n_ok} [{time.time() - t0:.0f}s]", flush=True)
    _write_lines(out_dir / "trajectories.jsonl", idx)
    if verbose:
        print(f"  rendered {n_ok} of {len(df)} trajectories -> {out_dir}  [{time.time() - t0:.0f}s]")
        print(f"  left out: {n_misaligned} whose parsed step count differs from the manifest's, "
              f"{n_missing} without an archive under {data_dir}")
    return idx


def main(argv=None):
    ap = argparse.ArgumentParser(prog=PROG, description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--render-all", action="store_true", help="render every aligned trajectory into <data-dir>/rendered")
    ap.add_argument("--align-check", action="store_true",
                    help="count parsed vs listed steps per scaffold -> <data-dir>/rendered/alignment.json")
    ap.add_argument("--data-dir", default=str(DATA_DIR), metavar="DIR",
                    help="where python -m lexical_floor.ctb_download staged the data (default: data/codetracebench "
                         "under the current folder)")
    a = ap.parse_args(argv)
    if not (a.align_check or a.render_all):
        ap.print_help()
        return 2
    data_dir = Path(a.data_dir)
    try:
        df = load_manifest(data_dir)
    except (FileNotFoundError, ImportError) as e:
        print(f"{PROG}: error: {e}", file=sys.stderr)
        return 2
    if a.align_check:
        align_check(df, data_dir / RENDERED / "alignment.json", data_dir=data_dir)
    if a.render_all:
        if not render_all(df, data_dir=data_dir):
            print(f"{PROG}: error: no trajectory was rendered; are the archives under {data_dir}/bench_artifacts? "
                  f"Run python -m lexical_floor.ctb_download (it fills gaps on a second run).", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
