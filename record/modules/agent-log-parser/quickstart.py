"""Quick start for the agent log parser.

Run it from anywhere:  python quickstart.py   (a few seconds, standard library only)

It writes 400 made-up Claude Code session logs into a temporary folder
laid out like ~/.claude and runs the one-step command on them: pin the
files by digest, parse each session, write one labelled row per tool
call with the text cut at the call, check the rows with the planted
control, and summarise what failed. It prints that summary, one row as
a model may see it, and the check in one line. The logs are made up,
so the numbers it prints mean nothing about real use.

For your own logs, one command does all of it and writes nothing;
with --out it keeps the rows in a folder you name (your logs are only
read; --floor needs the lexical-floor tool):

    agent-logs
    agent-logs --out my_labels --floor
"""
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent_logs import label_my_logs
from agent_logs.summary import summarize_out, summary_lines

N_SESSIONS = 400
FAIL_RATE = 0.03          # the share of calls that fail, on average over sessions


def record(kind, content, session_id, n, **extra):
    rec = {"type": kind, "uuid": f"u{n}", "parentUuid": None, "timestamp": "2026-01-01T00:00:00Z",
           "sessionId": session_id, "isSidechain": False, "message": {"role": kind, "content": content}}
    if kind == "assistant":
        rec["message"]["id"] = f"msg{n}"
    rec.update(extra)
    return rec


def ordinary_call(rng, k):
    """A call that works: (tool name, input, result text)."""
    f = f"src/file_{rng.randint(1, 30)}.py"
    roll = rng.random()
    if roll < 0.40:
        command, text = rng.choice([("git status", "On branch main\nnothing to commit, working tree clean"),
                                    ("git diff --stat", " 2 files changed, 14 insertions(+), 3 deletions(-)"),
                                    ("ls src", "file_1.py\nfile_2.py\nfile_3.py"),
                                    ("python -m pytest -q", "........ 8 passed in 0.41s"),
                                    ("grep -rn TODO src", f"{f}:12: # TODO tidy"),
                                    (f"cat {f}", "def main(): ..."), (f"cat {f}", "def main(): ..."),
                                    # three whose exit status is not their command's: recorded as working whatever
                                    # the command did (here the piped test run did fail)
                                    ("python -m pytest -q 2>&1 | tail -3", "FAILED tests/test_a.py::test_x\n1 failed, 7 passed"),
                                    ("git log --oneline | head -5", "a1b2c3d tidy"),
                                    ("make build; echo done", "done")])
        return "Bash", {"command": command}, text
    if roll < 0.65:
        return "Read", {"file_path": f}, "def main(): ..."
    if roll < 0.75:
        return "Edit", {"file_path": f, "old_string": "x = 1", "new_string": "x = 2"}, f"The file {f} has been updated."
    if roll < 0.85:
        return "Grep", {"pattern": "TODO", "path": "src"}, f"{f}:12: # TODO tidy"
    if roll < 0.90:
        return "Glob", {"pattern": "**/*.py"}, "src/file_1.py\nsrc/file_2.py"
    return "mcp__docs__search", {"query": "tidy"}, "3 pages found"


def failed_call(rng, k):
    """A call that fails, of one of five kinds: (tool name, input, result text, extra fields of the result record).
    A shell command on a missing file exits non-zero, so does a test run, a search can match nothing, a Read can be
    refused by the client, and now and then a permission rule denies a call (flagged as an error, with no exit code).
    Most of these
    calls look like ones that work: the file was there in other sessions, the same search matched elsewhere."""
    f = f"src/file_{rng.randint(1, 40)}.py"
    roll = rng.random()
    if roll < 0.40:
        return "Bash", {"command": f"cat {f}"}, f"Exit code 1\ncat: {f}: No such file or directory", {}
    if roll < 0.50:                      # a bare test run that fails is recorded; the piped one above never is
        return ("Bash", {"command": "python -m pytest -q"},
                "Exit code 1\nFAILED tests/test_a.py::test_x\n1 failed, 7 passed", {})
    if roll < 0.70:
        return "Bash", {"command": rng.choice(["grep -rn TODO src", "grep -rn FIXME src"])}, "Exit code 1", {}
    if roll < 0.88:
        return "Read", {"file_path": f}, "<tool_use_error>File does not exist.</tool_use_error>", {}
    return ("Bash", {"command": "rm -r build"}, "Permission to use Bash has been denied.",
            {"toolDenialKind": "permission-rule"})


def synthetic_session(rng, session_id, sidechain=False):
    """A user turn, then 3 to 30 tool calls, some after a line of text. Failures are more common in some sessions
    than in others (each session draws its own rate, FAIL_RATE on average). Two calls issued in one message
    (parallel calls) are logged one after the other, each followed by its result."""
    recs = [record("user", "please tidy the project", session_id, 0, isSidechain=sidechain)]
    rate = min(1.0, FAIL_RATE * rng.expovariate(1.0))
    n = 1
    for k in range(1, rng.randint(4, 31)):
        if rng.random() < 0.3:
            recs.append(record("assistant", [{"type": "text", "text": "Let me look at that."}], session_id, n,
                               isSidechain=sidechain))
            n += 1
        if rng.random() < rate:
            name, inp, text, extra = failed_call(rng, k)
            err = True
        else:
            (name, inp, text), err, extra = ordinary_call(rng, k), False, {}
        result = {"type": "tool_result", "tool_use_id": f"t{k}", "content": text, "is_error": err}
        call = record("assistant", [{"type": "tool_use", "id": f"t{k}", "name": name, "input": inp}], session_id,
                      n, isSidechain=sidechain)
        if recs[-1]["type"] == "user" and k > 1 and rng.random() < 0.2:   # issued in the same message as the call before it
            call["message"]["id"] = recs[-2]["message"]["id"]
        recs.append(call)
        recs.append(record("user", [result], session_id, n + 1, isSidechain=sidechain, **extra))
        n += 2
    return recs


print(f"These logs are made up by this script ({N_SESSIONS} sessions): every number below means nothing about real "
      f"use.")
print()
with tempfile.TemporaryDirectory() as tmp:
    home, rng = Path(tmp), random.Random(0)
    project = home / ".claude" / "projects" / "demo-project"
    project.mkdir(parents=True)
    for k in range(N_SESSIONS):
        session_id = f"00000000-0000-0000-0000-{k:012d}"
        lines = [json.dumps(r) for r in synthetic_session(rng, session_id)]
        (project / f"{session_id}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        if k % 4 == 0:                                     # a sub-agent this session started
            sub = project / session_id / "subagents" / "agent-a1.jsonl"
            sub.parent.mkdir(parents=True)
            sub_lines = [json.dumps(r) for r in synthetic_session(rng, session_id, sidechain=True)]
            sub.write_text("\n".join(sub_lines) + "\n", encoding="utf-8", newline="\n")

    # pin, parse, label, check and summarise: what `agent-logs --claude-root ... --out ...` does
    out = home / "my_labels"
    cards = label_my_logs(out, claude_root=home / ".claude", progress=0, tail_bytes=1024, call_bytes=4096,
                          log=lambda *_: None)

    # 1. what failed: the block agent-logs prints at the end, also in my_labels/summary.txt (counts only)
    for line in summary_lines(summarize_out(out)):
        print(line)

    # 2. one row: the text a model may see ends with the call; what it returned is not in it
    rows = [json.loads(line) for line in (out / "tool_call_errors.jsonl").read_text(encoding="utf-8").splitlines()]
    row = next((r for r in rows if r["label"] and r["prefix_len_events"] >= 6), rows[0])
    print()
    print("One row of my_labels/tool_call_errors.jsonl: prefix_tail, the text a model may see, ends with the call:")
    for line in row["prefix_tail"].splitlines()[-5:]:
        print("    " + line)
    print(f"  label {json.dumps(row['label'])} (the call returned an error); call_text is the call's own line; the fields")
    print("  under label_side read the result or the whole session, so they are never inputs")

    # 3. the planted control: markers copied from each call's own result must be found again out of fold
    ck, ctl = cards["errors"]["checks"], cards["errors"]["planted_control"]
    print()
    if ck["planted_control_pass"]:
        print("alignment check passed: a small model fitted on markers copied from each call's own result found")
        print(f"them again out of fold (AUROC {ctl['auroc']:.3f}; the ceiling of the two failure markers is "
              f"{ctl['binary_marker_auroc_ceiling']:.3f}),")
        print("so rows, labels and folds line up")
    else:
        print(f"alignment check {ck['planted_control_verdict']}: {ck['planted_control_desc']}")
print()
print("For your own logs (only read, nothing written; the summary it prints is safe to share):")
print("    agent-logs")
print("To keep the rows, and to test how predictable the failures were (--floor needs the lexical-floor tool):")
print("    agent-logs --out my_labels --floor")
