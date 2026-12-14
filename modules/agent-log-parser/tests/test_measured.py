"""The shipped example in measured/: what the command printed on its author's own Claude Code logs.

Those logs are private and are not in this folder, so no test can run the command on them again. These tests
hold the file to what it says it is: counts and scores only, consistent with itself, naming no tool outside
Claude Code's built-in list, and worded as the command words its output today."""
import math
import re
from pathlib import Path

from agent_logs.floor_check import RISKIEST_FRACTION
from agent_logs.summary import BUILTIN_TOOLS, FAILURE_KINDS, OTHER_TOOLS

TXT = Path(__file__).resolve().parents[1] / "measured" / "author_logs.txt"


def _text():
    return TXT.read_text(encoding="utf-8")


def _num(s):
    return int(s.replace(",", ""))


def test_the_counts_agree_with_each_other():
    text = _text()
    calls, failed, rate = re.search(r"tool calls with a result\s+([\d,]+)\s+failed\s+([\d,]+)\s+([\d.]+) %", text).groups()
    calls, failed = _num(calls), _num(failed)
    assert f"{100 * failed / calls:.2f}" == rate
    main = re.search(r"in main sessions\s+([\d,]+)\s+failed\s+([\d,]+)", text).groups()
    sub = re.search(r"in sub-agents\s+([\d,]+)\s+failed\s+([\d,]+)", text).groups()
    assert _num(main[0]) + _num(sub[0]) == calls and _num(main[1]) + _num(sub[1]) == failed
    used, of, floor_failed = re.search(r"rows used: ([\d,]+) of ([\d,]+) .*?, ([\d,]+) failed", text).groups()
    assert (_num(used), _num(of), _num(floor_failed)) == (calls, calls, failed)       # the floor read every row
    k, share, times, overall = re.search(
        r"the riskiest 1 % of calls by the text's score \(([\d,]+) calls\) failed ([\d.]+) % of the time, "
        r"(\d+) times the overall rate \(([\d.]+) %\)", text).groups()
    assert _num(k) == math.ceil(RISKIEST_FRACTION * calls) and overall == rate
    assert abs(float(share) / (100 * failed / calls) - int(times)) <= 0.51             # the share is printed rounded
    text_auroc = float(re.search(r"the call's own text\s+AUROC ([\d.]+)", text).group(1))
    tool_auroc = float(re.search(r"which tool it was, alone\s+AUROC ([\d.]+)", text).group(1))
    adds = float(re.search(r"what the text adds\s+\+([\d.]+)", text).group(1))
    assert abs((text_auroc - tool_auroc) - adds) <= 0.0011                             # three rounded numbers


def test_it_names_only_built_in_tools_and_the_commands_own_kinds_of_failure():
    lines = _text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().startswith("tool ") and "share of failures" in l)
    named = []
    for line in lines[start + 1:]:
        if not line.strip():
            break
        named.append(re.match(r"\s+(.*?)\s{2,}[\d,]+\s", line).group(1))
    assert named and all(n in BUILTIN_TOOLS or n == OTHER_TOOLS or re.fullmatch(r"\d+ more built-in tools?", n)
                         for n in named), named
    start = next(i for i, l in enumerate(lines) if l.strip().startswith("kind of failure"))
    kinds = {text for _key, text in FAILURE_KINDS}
    # The frozen author run used this label before new summaries qualified the inference.
    kinds.add("a search that matched nothing (grep, ls, find, ... exit code 1)")
    for line in lines[start + 1:]:
        if not line.strip():
            break
        assert re.match(r"\s+(.*?)\s{2,}[\d,]+\s", line).group(1) in kinds, line


def test_it_holds_no_path_no_server_name_and_no_log_text():
    text = _text()
    assert not re.search(r"[A-Za-z]:[\\/]|\\\\|mcp__|/home/|/Users/", text)
    body = text.split("\n", 3)[3]                         # after the three heading lines, which name the command
    assert "/" not in body.replace("%", "").replace("grep, ls, find, ... exit code 1", "")
    assert len(text.splitlines()) < 100
    assert "Details:" not in text and "status seen: all" not in text      # the by-program block is never shipped


def test_the_exit_status_block_agrees_with_itself_and_with_the_floor():
    text = _text()
    shell = _num(re.search(r"^  shell calls\s+([\d,]+)$", text, re.M).group(1))
    classes = re.findall(r"^    (every counted command's status reaches the call's|some counted commands' do, some do "
                         r"not|no counted command's does|run in the background \(the tool's own flag\)|not read)\s+"
                         r"([\d,]+)\s+([\d.]+) %\s+failed\s+([\d,]+)\s+([\d.]+) %$", text, re.M)
    assert len(classes) >= 3 and sum(_num(c[1]) for c in classes) == shell
    for _name, calls, share, failed, rate in classes:
        assert f"{100 * _num(calls) / shell:.1f}" == share and f"{100 * _num(failed) / _num(calls):.2f}" == rate
    every = classes[0]
    assert every[0].startswith("every counted command")
    assert re.search(r"So for shell calls a failed command can go unrecorded: every counted command's status\s+"
                     r"reaches the call's in " + re.escape(every[2]) + r" % of them\.", text)
    seen, seen_failed, seen_rate = re.search(
        r"^    status seen\s+([\d,]+) calls\s+([\d,]+) failed by exit status\s+([\d.]+) %$", text, re.M).groups()
    hidden, recorded, expected = re.search(
        r"^    status not seen\s+([\d,]+) calls\s+([\d,]+) recorded as failed by exit status; at each program's seen "
        r"rate, ([\d,]+) would be$", text, re.M).groups()
    assert f"{100 * _num(seen_failed) / _num(seen):.2f}" == seen_rate and _num(recorded) < _num(expected) < _num(hidden)
    # the second floor block reads exactly the Bash calls of the first class
    used, bash, failed = re.search(r"rows used: ([\d,]+) of ([\d,]+) Bash calls \(.*?\), ([\d,]+) failed", text).groups()
    assert (used, failed) == (every[1], every[3])
    assert _num(bash) == _num(re.search(r"^    Bash\s+[\d,]+\s+([\d,]+)", text, re.M).group(1))
    on_these = float(re.search(r"the text, on these calls\s+AUROC ([\d.]+)", text).group(1))
    program = float(re.search(r"which program it ran, alone\s+AUROC ([\d.]+)", text).group(1))
    adds = float(re.search(r"what the text adds there\s+\+([\d.]+)", text).group(1))
    assert abs((on_these - program) - adds) <= 0.0011


def test_the_floor_blocks_are_printed_today_as_the_file_holds_them():
    """Every line that `floor_lines` prints from the file's own numbers is a line of the file, space for space (the
    lines that hold a time aside; the file's warnings are not asked for). The file is made only from a run on its
    author's logs, so a change to a printed line of either floor block must fail here, not pass unseen: on
    2026-12-02 an edit beside one of these lines dropped a space from it, every test passed, and two stored
    outputs held side by side showed it."""
    from agent_logs import floor_check as fc
    held = _text().splitlines()
    seen = {"status": "done", "rows": 6976, "bash_rows": 29979, "sessions": 53, "positives": 172, "auroc": 0.761,
            "interval_95": [0.633, 0.889], "program_auroc": 0.592, "program_interval_95": [0.479, 0.705],
            "text_minus_program": 0.169, "text_minus_program_interval_95": [0.055, 0.283]}
    result = {"status": "done", "rows": 45635, "rows_in_file": 45635, "sessions": 55, "sessions_in_file": 55,
              "positives": 730, "seed": 0, "auroc": 0.805, "interval_95": [0.733, 0.877], "tool_name_auroc": 0.613,
              "tool_name_interval_95": [0.581, 0.645], "text_minus_tool_name": 0.192,
              "text_minus_tool_name_interval_95": [0.114, 0.270], "permuted_control_auroc": 0.842, "n_folds": 5,
              "seconds": 1.0, "status_seen": seen}
    printed = [x for x in fc.floor_lines(result) if x and "took" not in x]
    assert [x for x in printed if x not in held] == []
    for start in ("Lexical floor on", "  rows used: 45,635", "  the call's own text ", "  which tool it was, alone ",
                  "  what the text adds  ", "  careless split (control) ", "The same test on the Bash calls",
                  "  rows used: 6,976", "  the text, on these calls ", "  which program it ran, alone ",
                  "  what the text adds there "):
        assert sum(x.startswith(start) for x in printed) == 1 == sum(x.startswith(start) for x in held), start


AUTHOR_SECTIONS = ("The counts on its author's logs\n", "With `--floor`, on its author's logs\n")


def numbers_not_in_the_block(readme, notes, block):
    """The numbers the README's opening and the notes' two sections on the author's logs give in backticks, as
    two lists, and those of them that the block does not hold."""
    lead = readme.split("\n## ", 1)[0]
    told = [s for s in notes.split("\n## ") if s.startswith(AUTHOR_SECTIONS)]
    assert len(told) == len(AUTHOR_SECTIONS)
    found = [re.findall(r"`(\d[\d,.]*(?: %)?)`", part) for part in (lead, "\n".join(told))]
    return found, [n for part in found for n in part if n not in block]


def test_every_number_the_folder_gives_for_its_authors_logs_is_in_the_block():
    """The README and the notes are written when the folder is built, so this runs there (and is skipped in the
    source tree)."""
    import pytest
    readme, notes = TXT.parents[1] / "README.md", TXT.parents[1] / "NOTES.md"
    if not readme.is_file():
        pytest.skip("no README beside the package: it is generated when the folder is built")
    (lead, told), missing = numbers_not_in_the_block(readme.read_text(encoding="utf-8"),
                                                     notes.read_text(encoding="utf-8"), _text())
    assert len(lead) >= 6 and len(told) >= 12 and not missing, missing


def test_the_shell_of_these_logs_passed_the_check_the_block_rests_on():
    text = _text()
    n0, n1 = re.search(r"check of the shell's options: ([\d,]+) calls end in echo or true after other commands, and "
                       r"([\d,]+) end in\s+one pipeline into a filter", text).groups()
    k0, k1 = re.search(r"status 0; ([\d,]+) of the first kind and ([\d,]+) of the second were recorded with a failing "
                       r"exit\s+code", text).groups()
    # the options check prints its WARNING inside the exit-status block; the floor's blocks below may warn of
    # other things (one large session, unequal folds), and those are the command's own words on these logs
    status_block, floor_blocks = text.split("Lexical floor on each call's own text", 1)
    assert _num(n0) >= 30 and _num(n1) >= 30 and _num(k0) == 0 and _num(k1) == 0 and "WARNING" not in status_block
    assert "the logs show nothing against it" in text and "If the shell starts with default options" not in text
    assert floor_blocks.count("AUROC") >= 5
