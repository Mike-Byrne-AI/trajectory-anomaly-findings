"""CodeTraceBench rows for the lexical floor: every step of every rendered trajectory, labelled 1 when the
benchmark's annotators marked it incorrect or unuseful, with its own action text and its task as the group.

    python -m lexical_floor.ctb_download               # manifest and archives -> data/codetracebench/
    python -m lexical_floor.ctb_adapter --render-all   # -> data/codetracebench/rendered/
    python -m lexical_floor.ctb_rows                   # -> data/codetracebench/rows.jsonl and lexical_rows.jsonl
    python -m lexical_floor data/codetracebench/lexical_rows.jsonl --l2 1e-4   # its pooled line: 0.7744
                                                       # (with --backend torch: the record's 0.7743)

All three CodeTraceBench steps take the same --data-dir (default: data/codetracebench under the folder you run
the command in).

Rows follow the rendered index's order, each trajectory's steps in order. The label comes from the manifest's
`incorrect_stages` column and nowhere else: 1 when the step's id is in a stage's incorrect_step_ids or
unuseful_step_ids. Two files are written into the data folder:
  rows.jsonl          one row per step, without text: ids, labels, agent, model, task, step kind, byte counts
  lexical_rows.jsonl  per step: text (the action), label, group (the task name), traj_id, step_id, agent;
                      the input of the floor (python -m lexical_floor, or lexical-floor)

Both are checked against the digests of the research record's files BEFORE anything is written: equal digests
mean the floor will read exactly the rows and texts the record read (853 trajectories, 39,145 steps, 1,628
labelled 1). If either differs (a changed dataset, a partial download), nothing is written, earlier copies of
the two files are removed so that a following command cannot read stale rows, and the exit status is 3;
--accept-changed writes the new rows anyway. Needs pandas with pyarrow.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

if not __package__:                      # run as a file, not with -m or as an installed command
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lexical_floor.ctb_adapter import DATA_DIR, RENDERED, load_manifest  # noqa: E402

PROG = "python -m lexical_floor.ctb_rows"

ROWS_SHA256_LF = "6077d402f13a6761986ba86c6f3905b52b39e53a873086c14f995c97de8ba02e"   # the record's rows.jsonl, LF
LEXICAL_SHA256 = "0acf822b55bf8df9ba579e48a6c36edb337073b598bc0ed048efdd564ec629fd"   # the record's lexical_rows.jsonl
OUTPUTS = ("rows.jsonl", "lexical_rows.jsonl")


def _ids(st, key):
    v = st.get(key) if hasattr(st, "get") else st[key]
    if v is None:
        return []
    return [int(x) for x in (v.tolist() if hasattr(v, "tolist") else v)]      # parquet yields numpy arrays


def load_labels(df):
    """traj_id -> (incorrect step ids, unuseful step ids), from the manifest's `incorrect_stages` only."""
    out = {}
    for _, r in df.iterrows():
        inc, unu = set(), set()
        for st in (r.incorrect_stages if r.incorrect_stages is not None else []):
            inc.update(_ids(st, "incorrect_step_ids"))
            unu.update(_ids(st, "unuseful_step_ids"))
        out[r.traj_id] = (inc, unu)
    return out


def load_index(rendered_dir):
    """The adapter's trajectories.jsonl, in order."""
    p = Path(rendered_dir) / "trajectories.jsonl"
    if not p.is_file():
        raise FileNotFoundError(f"no rendered trajectories at {p}: run python -m lexical_floor.ctb_adapter --render-all "
                                f"with the same --data-dir first (or from the same folder)")
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_traj(traj_id, rendered_dir):
    """(steps, spans) of one rendered trajectory."""
    d = Path(rendered_dir) / "traj" / traj_id
    if not d.is_dir():
        raise FileNotFoundError(f"the index lists {traj_id} but {d} is missing: run python -m lexical_floor.ctb_adapter "
                                f"--render-all again with the same --data-dir")
    steps = [json.loads(line) for line in (d / "steps.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return steps, json.loads((d / "spans.json").read_text(encoding="utf-8"))


def build_rows(index, labels, rendered_dir):
    """The rows (dicts, without text) and, beside each, the step's action text."""
    rows, texts = [], []
    for t in index:
        if t["traj_id"] not in labels:
            raise ValueError(f"{t['traj_id']} is rendered but not in the manifest: render again from this manifest")
        inc, unu = labels[t["traj_id"]]
        steps, spans = load_traj(t["traj_id"], rendered_dir)
        for s, sp in zip(steps, spans):
            k = s["step_id"]
            rows.append({"traj_id": t["traj_id"], "step_id": k, "y": int(k in inc or k in unu), "y_inc": int(k in inc),
                         "y_unu": int(k in unu), "agent": t["agent"], "model": t["model"], "bench": t["bench"],
                         "task_name": t["task_name"], "difficulty": t["difficulty"], "solved": t["solved"],
                         "n_steps": t["n_steps"], "kind": s["kind"], "tool": s.get("tool"),
                         "cut_pro": sp["cut_prospective"], "cut_retro": sp["cut_retrospective"],
                         "action_bytes": sp["action_end"] - sp["action_start"],
                         "obs_bytes": (sp["obs_end"] - sp["obs_start"]) if sp["obs_start"] is not None else 0})
            texts.append(s["action"])
    return rows, texts


def encode_rows(rows, texts):
    """(rows.jsonl bytes, lexical_rows.jsonl bytes), UTF-8 with LF line endings, exactly as written."""
    body = "".join(json.dumps(r) + "\n" for r in rows).encode("utf-8")
    lexical = "".join(json.dumps({"text": text, "label": r["y"], "group": r["task_name"], "traj_id": r["traj_id"],
                                  "step_id": r["step_id"], "agent": r["agent"]}, ensure_ascii=False) + "\n"
                      for r, text in zip(rows, texts)).encode("utf-8")
    return body, lexical


def write_rows(rows, texts, out_dir):
    """Write rows.jsonl and lexical_rows.jsonl into out_dir; returns the sha256 of each."""
    body, lexical = encode_rows(rows, texts)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / OUTPUTS[0]).write_bytes(body)
    (out_dir / OUTPUTS[1]).write_bytes(lexical)
    return hashlib.sha256(body).hexdigest(), hashlib.sha256(lexical).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(prog=PROG, description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(DATA_DIR), metavar="DIR",
                    help="the folder the download and the adapter used (default: data/codetracebench under the "
                         "current folder)")
    ap.add_argument("--accept-changed", action="store_true",
                    help="write the rows even when they differ from the record's (a changed dataset)")
    a = ap.parse_args(argv)
    data_dir = Path(a.data_dir)
    try:
        index = load_index(data_dir / RENDERED)
        rows, texts = build_rows(index, load_labels(load_manifest(data_dir)), data_dir / RENDERED)
    except (FileNotFoundError, ImportError, ValueError) as e:
        print(f"{PROG}: error: {e}", file=sys.stderr)
        return 2
    body, lexical = encode_rows(rows, texts)
    digest, lexical_digest = hashlib.sha256(body).hexdigest(), hashlib.sha256(lexical).hexdigest()
    same, same_text = digest == ROWS_SHA256_LF, lexical_digest == LEXICAL_SHA256
    n_pos = sum(r["y"] for r in rows)
    print(f"{len(index)} trajectories, {len(rows)} steps, {n_pos} labelled incorrect or unuseful")
    print(f"rows.jsonl sha256 {digest[:16]}: {'the rows the record read' if same else 'NOT the rows the record read'}")
    print(f"lexical_rows.jsonl sha256 {lexical_digest[:16]}: "
          f"{'the texts the record read' if same_text else 'NOT the texts the record read'}")
    if not (same and same_text) and not a.accept_changed:
        removed = [name for name in OUTPUTS if (data_dir / name).is_file()]
        for name in removed:
            (data_dir / name).unlink()
        print("Nothing written" + (f" (earlier {' and '.join(removed)} removed)" if removed else "") +
              ": the data differs from the record's, so the floor would not reproduce its number. Re-run "
              "python -m lexical_floor.ctb_download to verify and repair staged archives, then rerun "
              "python -m lexical_floor.ctb_adapter --render-all and this rows step, or pass --accept-changed to write these "
              "rows anyway.",
              file=sys.stderr)
        return 3
    (data_dir / OUTPUTS[0]).write_bytes(body)
    (data_dir / OUTPUTS[1]).write_bytes(lexical)
    out = data_dir / OUTPUTS[1]
    if not (same and same_text):
        print("written anyway (--accept-changed): the floor will not be the record's number")
    print(f"wrote {data_dir / OUTPUTS[0]} and {out}")
    print(f"next: python -m lexical_floor {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
