# Agent log parser: what your agent's tool calls failed at, and what the logs could not record

One command reads your own Claude Code logs where they are, prints what your agent's tool calls failed at, and writes nothing. It also counts the shell calls in which a command's failure could not have been recorded: Claude Code marks a shell call as failed by the exit status of the whole command line (exit code `1` from a lone `grep`, `rg`, `find`, `diff`, `test` and a few others aside), and a line such as `pytest | tail` reports `tail`'s. That reading assumes a bash that starts with default options; the command tests the logs for `set -e` and for `pipefail` already on, and withdraws its conclusion when either shows in three calls or more that make up one in a hundred or more of their kind. On its author's logs (`55` sessions), the failure of every command it counts could reach the call's exit status in `6,976` of `29,982` shell calls (`23.3 %`), and of none in `12,609` (`42.1 %`).

## Install

    python -m pip install .

Or give pip the zip itself: `python -m pip install agent-log-parser.zip`. It needs `python>=3.11` and the standard library, and puts the command `agent-logs` on the path. `NOTES.md` has the lines that run the tests, and what `--floor` and Codex rollouts kept as `.jsonl.zst` need.

## Use it

    agent-logs
    agent-logs --details
    agent-logs --floor
    agent-logs --out my_labels

The first reads the Claude Code logs under `~/.claude` (`--claude-root` names another folder), prints what failed and, as counts, whose exit status the shell calls reported, and writes nothing. `--details` adds the shell calls by program and up to six programs whose lines Claude Code refused to run most often: names from your logs, for your own eyes. `--floor` also measures how predictable the failures were, on every call (up to `250,000`; above that, whole sessions drawn at random) and again on the Bash calls in which every counted command's status reaches the call's. It needs the lexical floor tool installed beside this one, and without it the command stops before reading any log and prints the line that installs it. `--out my_labels` keeps the rows, the pin and the summary in that folder, which should be a folder of its own (the command stops, writing nothing, when the folder holds a file under one of its output names that does not read as one it wrote), and `agent-logs --summary-only --out my_labels` prints the summary again from those rows, without reading a log, and writes `summary.txt` and `summary.json` again. For Codex rollouts as well, name both roots, `--claude-root ~/.claude --codex-root ~/.codex`: with only `--codex-root`, no Claude Code log is read. Without installing, from inside this folder, `python -m agent_logs` is the same command.

## What it prints

    Exit status of shell calls (Bash; PowerShell calls are counted as not read), read from each call's own
    text. A shell reports the status of the last stage of the last command it ran, so a failure can go
    unrecorded: `pytest | tail` reports tail's status. (Counted: the command each pipeline starts with,
    or the next stage when the first only feeds it (echo, cat, ...), unless it only sets up, reports or
    tests, such as cd, echo and [ ], or is a fallback to the right of ||. In `pytest | tail` that is
    pytest. A command inside bash -c "...", a function or a $(...) argument is not read.)
      shell calls                                           3,343
        every counted command's status reaches the call's   2,411   72.1 %   failed    186   7.71 %
        no counted command's does                             932   27.9 %   failed      0   0.00 %

Part of what `python quickstart.py` printed on the build box on 2026-12-06; `NOTES.md` has all of it. The last digits may differ on another machine.

The logs are made up by the quick start, so these numbers mean nothing about real use. `measured/author_logs.txt` holds the same lines for its author's logs.

## More

`NOTES.md` has the rest, under these headings: The counts on its author's logs; With `--floor`, on its author's logs; From Python; What it does; Install and test; What the quick start prints; Good to know; What is in the folder; Where this comes from; Tests, as run on 2026-12-06. `CHANGES.md` lists what changed since the code was forked from the research record.

## Licence

See `LICENSE` in this folder.
