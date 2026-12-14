"""The exit-status reader: fixed cases, and the same rules checked against a real bash on generated lines."""

import os
import random
import shutil
import subprocess

import pytest

from agent_logs import shell_status
from agent_logs.shell_status import parse, program_of, read_command, read_commands, shell_field

# (command line, seen, why, the program the call is named by)
CASES = [
    ("pytest -q", "all", [], "pytest"),
    ("cd repo && pytest -q", "all", [], "pytest"),
    ("git add -A && git commit -m x && git push", "all", [], "git"),
    ("pytest -q | tail -5", "none", ["filter"], "pytest"),
    ("pytest -q 2>&1 | tail -5", "none", ["filter"], "pytest"),
    ("cd repo && pytest -q 2>&1 | tail -20", "none", ["filter"], "pytest"),
    ("pytest -q |& tee log.txt", "none", ["filter"], "pytest"),
    ("npm test | grep -c fail", "none", ["pipe"], "npm"),
    ("cat log.txt | grep ERROR | head -3", "none", ["filter"], "grep"),
    # a first stage that only feeds the pipeline (echo, printf, cat) is not the work: the stage after it is
    ("echo '{\"a\":1}' | python -m json.tool | head", "none", ["filter"], "python"),
    ("cat data.json | python process.py", "all", [], "python"),
    ("echo 'a | b; c && d' | wc -c", "all", [], "wc"),
    # after tests only, the right side of || is the work, not a fallback
    ("[ -d build ] || make | tail", "none", ["filter"], "make"),
    ("test -f out || make", "all", [], "make"),
    ("command -v uv >/dev/null || pip install uv | tail", "none", ["filter"], "pip"),
    # an assignment takes the status of its command substitution
    ("out=$(make 2>&1); echo \"$out\" | tail", "some", ["sequence"], "make"),
    ("out=$(make 2>&1) || { echo \"$out\"; exit 1; }", "all", [], "make"),
    ("x=$(pwd); make", "all", [], "make"),
    ("time -p make | tail", "none", ["filter"], "make"),
    ("((cd . && make) | tail)", "none", ["filter"], "make"),
    ("(( n++ )); make", "all", [], "make"),
    ("set -- -e; make; echo done", "none", ["sequence"], "make"),
    ("make build; echo done", "none", ["sequence"], "make"),
    ("make build; echo \"exit=$?\"", "none", ["sequence"], "make"),
    ("make build > log.txt 2>&1; tail -5 log.txt", "some", ["sequence"], "make"),
    ("make build || true", "none", ["fallback"], "make"),
    ("make build || echo failed", "none", ["fallback"], "make"),
    ("make build || exit 1", "all", [], "make"),
    ("make build || exit 1; echo done", "all", [], "make"),
    ("make build || false", "all", [], "make"),
    # every exit but `exit 0` passes the failure on, and so does a group that ends in one (bash asked)
    ("make build || exit", "all", [], "make"),
    ("make build || exit $?; echo done", "all", [], "make"),
    ("make build || { echo failed; exit 1; }; echo done", "all", [], "make"),
    ("make build || ( echo failed; exit 1 ); echo done", "none", ["sequence"], "make"),
    ("make build || ( echo failed; exit 1 )", "all", [], "make"),
    ("make build || exit 0; echo done", "none", ["fallback"], "make"),
    ("make build || { echo failed; exit 0; }; echo done", "none", ["fallback"], "make"),
    # `exit` with no number keeps the status of what ran before it: echo's 0 here, the failure itself when first
    ("make build || { echo failed; exit; }", "none", ["fallback"], "make"),
    ("make build || { echo failed; exit $?; }", "none", ["fallback"], "make"),
    ("make build || { exit; }", "all", [], "make"),
    ("make build || { echo failed; false; }", "all", [], "make"),
    ("make build || ! true", "all", [], "make"),
    ("set -e; make build || ! true; echo done", "none", ["sequence"], "make"),      # set -e does not act on a `!`
    ("set -e; make build || false; echo done", "all", [], "make"),
    ("make build || exit 256", "none", ["fallback"], "make"),
    ("make build; exit", "all", [], "make"),
    ("{ make build; exit; }; echo done", "all", [], "make"),
    # the test of an if: the branch that runs on failure decides
    ("if ! make; then echo failed; exit 1; fi", "all", [], "make"),
    ("if make; then echo ok; else echo failed; exit 1; fi", "all", [], "make"),
    ("if make; then :; else false; fi", "all", [], "make"),
    ("if make; then :; else false; fi; echo done", "none", ["condition"], "make"),
    ("if make; then :; elif true; then :; else exit 1; fi", "none", ["condition"], "make"),
    ("set -e; { make; } || false; echo done", "all", [], "make"),
    # in the then branch of `if ! cmd` the status is the test's own, 0: a bare exit there passes nothing on
    ("if ! make; then exit; fi", "none", ["condition"], "make"),
    ("if ! make; then exit $?; fi; echo done", "none", ["condition"], "make"),
    ("if make; then :; else exit; fi", "all", [], "make"),
    ("if ! make; then echo failed && exit 1; fi", "all", [], "make"),
    ("make || { echo failed && exit 1; }", "all", [], "make"),
    ("make || { echo failed && exit; }", "none", ["fallback"], "make"),
    ("set -e; if make; then :; else false; fi; echo done", "all", [], "make"),
    # a test anywhere in the run of && before || makes the right side the work
    ("[ -d build ] && echo yes || make", "all", [], "make"),
    ("command -v uv >/dev/null && uv sync || pip install uv | tail", "none", ["filter", "fallback"], "uv"),
    # an assignment reports the last command substitution in it, read as a line of its own
    ("out=$(make 2>&1 | tail -20)", "none", ["filter"], "make"),
    ("out=$(make 2>&1 | tail -20); echo \"$out\"", "none", ["filter"], "make"),
    ("out=$(make 2>&1 || true)", "none", ["fallback"], "make"),
    ("out=$(cd sub && make)", "all", [], "make"),
    ("x=$(FOO=1 timeout 5 make)", "all", [], "make"),
    ("a=$(make a)$(make b)", "all", [], "make"),
    ("set -e; out=$(make a; make b); echo done", "some", ["sequence"], "make"),
    ("n=$((n+1)); make", "all", [], "make"),
    ("set - -e; make; echo done", "none", ["sequence"], "make"),
    ("set -oe pipefail; make | tail; echo done", "all", [], "make"),
    ("make build && echo ok", "all", [], "make"),
    ("make build && echo ok || echo failed", "none", ["fallback"], "make"),
    ("make a && make b | tail -3", "some", ["filter"], "make"),
    ("make a | tail -3 && make b", "some", ["filter"], "make"),
    ("make a | tail -3; make b | head", "none", ["filter"], "make"),
    ("make a; make b", "some", ["sequence"], "make"),
    ("make a\nmake b\n", "some", ["sequence"], "make"),
    ("nohup server > log 2>&1 &", "none", ["background"], "server"),
    ("server & sleep 2; curl localhost", "some", ["background"], "server"),
    ("set -o pipefail; pytest | tail -5", "all", [], "pytest"),
    ("set -euo pipefail\nmake a\nmake b | tail", "all", [], "make"),
    ("set -e; make a; make b", "all", [], "make"),
    ("set -e; make a | tail; make b", "some", ["filter"], "make"),
    ("set -e; make a && make b; make c", "some", ["sequence"], "make"),
    ("make a; exit 0", "none", ["sequence"], "make"),
    ("make a; exit $?", "all", [], "make"),
    ("sleep 5; curl -s localhost | head -3", "none", ["filter"], "curl"),
    ("FOO=1 BAR=2 make", "all", [], "make"),
    ("timeout 30 pytest -q | tail", "none", ["filter"], "pytest"),
    ("git commit -m \"$(cat <<'EOF'\nfix: don't | break; ok (really)\nEOF\n)\"", "all", [], "git"),
    ("python - <<'PY'\nimport os; print(os.sep | 1)\nPY", "all", [], "python"),
    ("python - <<'PY' | tail -3\nprint('a; b')\nPY", "none", ["filter"], "python"),
    ("cat <<EOF > out.txt\na && b | c\nEOF\nmake", "some", ["sequence"], "cat"),
    ("make # then | tail", "all", [], "make"),
    ("echo $(( 1 << 2 )) && make", "all", [], "make"),
    ("diff <(sort a) <(sort b)", "all", [], "diff"),
    ("make 2>&1 >/dev/null", "all", [], "make"),
    ("make &> log.txt", "all", [], "make"),
    ("make >&2", "all", [], "make"),
    ("[[ -f a && -f b ]] && make", "all", [], "make"),
    ("make \\\n  --flag | tail", "none", ["filter"], "make"),
    ("arr=(a b c); make", "all", [], "make"),
    ("args=(); for f in a b; do args+=(\"$f\"); done; make \"${args[@]}\" | tail", "none", ["filter"], "make"),
    ("ls `which python` | head", "none", ["filter"], "ls"),
    ("! grep -q x file", "none", ["negated"], "grep"),
    # loops, conditions, groups
    ("for f in *.py; do python $f; done", "none", ["loop"], "python"),
    ("for f in a b; do make $f || exit 1; done", "all", [], "make"),
    ("set -e; for f in a b; do make $f; done", "all", [], "make"),
    ("for ((i=0;i<3;i++)); do make; done | tail", "none", ["loop"], "make"),
    ("for f in a b; do make $f | tail -1; done", "none", ["filter"], "make"),
    ("if make; then echo ok; else echo failed; fi", "none", ["condition"], "make"),
    ("if [ -f x ]; then make; fi", "all", [], "make"),
    ("if [ -f x ]; then make | tail; else make; fi", "some", ["filter"], "make"),
    ("if [ -f x ]; then make; fi; echo done", "none", ["sequence"], "make"),
    ("until curl -s localhost; do sleep 1; done", "none", ["condition"], "curl"),
    ("while ! nc -z localhost 80; do sleep 1; done; make", "some", ["condition"], "nc"),
    ("case $x in a) make;; b|c) make | tail;; *) echo no;; esac", "some", ["filter"], "make"),
    ("(cd repo && make)", "all", [], "make"),
    ("(cd repo && make) | tail", "none", ["filter"], "make"),
    ("(make; exit 0)", "none", ["sequence"], "make"),
    ("(make || exit 1); echo done", "none", ["sequence"], "make"),
    ("{ make || exit 1; }; echo done", "all", [], "make"),
    ("{ make; echo done; } | tail", "none", ["sequence"], "make"),
    ("{ make a && make b; } 2>&1 | tee log", "none", ["filter"], "make"),
    ("set -e; { make a; make b; }; echo done", "all", [], "make"),
    ("set -e; { make a; make b; } || true; echo done", "none", ["fallback", "sequence"], "make"),
    # set -e does not end the line for a failure that a group, an if or a loop only passes on (bash 5.2, asked)
    ("set -e; if true; then make a && make b; fi; echo done", "some", ["sequence"], "make"),
    ("set -e; { make a && make b; }; echo done", "some", ["sequence"], "make"),
    ("set -e; ( make a && make b ); echo done", "all", [], "make"),
    ("set -e; true | { make a && make b; }; echo done", "all", [], "make"),
    ("set -e; for x in 1 2; do make a && make b; done; echo done", "some", ["loop"], "make"),
    ("f() { make | tail; }; f", "all", [], "f"),
    ("function g {\n make\n}\ng a; g b", "some", ["sequence"], "g"),
    # found by the second reader of the text: `yes` only feeds its pipeline, and a `set -e` written inside a
    # substitution acts there (the line's own is not inherited)
    ("yes | pip uninstall x", "all", [], "pip"),
    ("x=$(set -e; make a; make b)", "all", [], "make"),
    ("set -e; x=$(make a; make b); echo done", "some", ["sequence"], "make"),
    # a stated limit: a line that leaves early with `exit 0` and ends with `exit 1` follows make, and is read by its
    # last list like any other
    ("make && exit 0; exit 1", "none", ["sequence"], "make"),
    # another stated limit: a loop is taken to make more than one pass, so in a loop that makes exactly one the
    # failure reaches the status in bash and is read as lost (a sweep found it in two loops that shared a counter)
    ("for f in only; do make $f; done", "none", ["loop"], "make"),
    # found by the third reader: the last substitution of the whole command, not of its last word
    ("x=$(make) y=1", "all", [], "make"),
    ("x=$(make) y=$((1+2))", "all", [], "make"),
    ("x=$(make a) y=$(make b | tail)", "none", ["filter"], "make"),
]

# calls with no work command: nothing whose failure could go unseen
NO_WORK = [
    ("echo hi", "echo"),
    ("cd /tmp", "cd"),
    ("echo \"a | b; c && d\"", "echo"),
    ("echo \"$(make | tail)\"", "echo"),
    ("while read l; do echo $l; done < f", "read"),
    ("sleep 30", "sleep"),
    ("for f in a b; do n=$((n+1)); done; echo $n", ""),
    ("c=$(<file.txt); echo \"$c\"", ""),
    ("x=$((1+2))", ""),
    ("[ -d build ] && echo yes || echo no", "["),
]

NOT_READ = [
    ("echo 'unterminated", "syntax"),
    ("echo \"unterminated", "syntax"),
    ("echo $(unterminated", "syntax"),
    ("make &&", "syntax"),
    ("| tail", "syntax"),
    ("make )", "syntax"),
    ("(make", "syntax"),
    ("if make; then echo", "syntax"),
    ("for f in a; do make", "syntax"),
    ("make; fi", "syntax"),
    ("make; ; done", "syntax"),
    ("case x in a) make", "syntax"),
    ("", "empty"),
    ("   \n  ", "empty"),
    ("# only a comment", "empty"),
    ("f() { make; }", "empty"),
    ("make &; make test", "syntax"),
    ("make | ! tail", "syntax"),
    ("{ }; make", "syntax"),
    ("if make; then fi", "syntax"),
    ("for f in a; do done", "syntax"),
    # the line passes an exit status on through a variable: what it reports depends on what the variable holds
    ("make | tail; exit ${PIPESTATUS[0]}", "status_used"),
    ("make; rc=$?; echo \"rc=$rc\"; exit $rc", "status_used"),
    ("make; [ $? -eq 0 ]", "status_used"),
    ("make; if [ $? -ne 0 ]; then exit 1; fi", "status_used"),
    ("make & wait $!", "status_used"),
    ("make; [[ $? -eq 0 ]]", "status_used"),
    ("make; if [[ $? -ne 0 ]]; then exit 1; fi", "status_used"),
    ("make; (( $? == 0 ))", "status_used"),
    ("make; case $? in 0) echo ok;; *) exit 1;; esac", "status_used"),
    ("case a in a) make ;& b) true ;; esac", "unsupported"),
    ("case a in a) make ;;& *) true ;; esac", "unsupported"),
    ("coproc make", "unsupported"),
]


@pytest.mark.parametrize("command,seen,why,program", CASES)
def test_cases(command, seen, why, program):
    got = read_command(command)
    assert (got["seen"], got["why"], got["not_read"]) == (seen, why, None), got
    assert got["program"] == program
    assert 0 < got["work_commands"] and got["work_commands_seen"] <= got["work_commands"]


@pytest.mark.parametrize("command,program", NO_WORK)
def test_a_call_with_no_work_command_hides_nothing(command, program):
    got = read_command(command)
    assert (got["seen"], got["why"], got["not_read"], got["work_commands"]) == ("all", [], None, 0), got
    assert got["program"] == program


@pytest.mark.parametrize("command,reason", NOT_READ)
def test_not_read(command, reason):
    got = read_command(command)
    assert (got["seen"], got["not_read"]) == ("not_read", reason), got
    assert got["why"] == [] and got["work_commands"] == 0


def test_the_fields_and_their_values():
    got = read_command("cd a && pytest -q | tail")
    assert set(got) == {"seen", "why", "not_read", "work_commands", "work_commands_seen", "program", "subcommand",
                        "first_program", "always_zero", "filter_status"}
    assert (got["program"], got["first_program"]) == ("pytest", "cd")
    assert read_command("sleep 30; make | tail")["first_program"] == "sleep"
    assert set(read_command("make &&")) == set(got)
    assert got["seen"] in shell_status.SEEN and all(w in shell_status.WHY for w in got["why"])
    assert {reason for _c, reason in NOT_READ} <= set(shell_status.NOT_READ)
    assert {w for _c, _s, why, _p in CASES for w in why} == set(shell_status.WHY)


def test_never_raises_on_a_string():
    rng = random.Random(0)
    alphabet = ["a", "b", " ", " ", "|", "&", ";", "(", ")", "<", ">", '"', "'", "`", "$", "\\", "\n", "{", "}", "[",
                "]", "#", "!", "=", "-", " if ", " then ", " fi ", " for ", " do ", " done ", " case ", " in ",
                " esac ", ";;", "<<E", "$("]
    for _ in range(20000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 20)))
        assert read_command(text)["seen"] in shell_status.SEEN
    assert read_command(None)["not_read"] == "no_command"
    assert read_command("a" + "$(" * 5000)["seen"] == "not_read"
    assert read_command("(" * 5000)["seen"] == "not_read"
    assert read_command("{ " * 5000)["seen"] == "not_read"


def test_program_of():
    assert program_of(["git", "status"]) == ("git", "status")
    assert program_of(["FOO=1", "sudo", "-u", "bob", "make", "install"]) == ("make", "install")
    assert program_of(["timeout", "-s", "KILL", "30", "pytest", "-q"]) == ("pytest", "")
    assert program_of(['"C:/Program Files/Git/bin/bash.exe"', "-lc", "x"]) == ("bash", "")
    assert program_of(["python3.11", "-B", "-m", "pytest", "-q"]) == ("python", "-m pytest")
    assert program_of([".venv\\Scripts\\python.exe", "-X", "utf8", "tools/run.py"]) == ("python", "(a script)")
    assert program_of(["python", "-c", "print(1)"]) == ("python", "-c")
    assert program_of(["python", "-"]) == ("python", "-")
    assert program_of(["FOO=1"]) == ("", "")
    assert program_of(["./Run_Tests.sh", "--fast"]) == ("run_tests.sh", "")


def test_the_tree_and_the_roles():
    lists = parse("a | b && c || d; e &")
    assert [len(x["pipes"]) for x in lists] == [3, 1] and lists[0]["ops"] == [None, "&&", "||"]
    assert [x["background"] for x in lists] == [False, True]
    assert [len(p["stages"]) for p in lists[0]["pipes"]] == [2, 1, 1]
    kinds = [parse(text)[0]["pipes"][0]["stages"][0]["kind"] for text in
             ("a", "( a )", "{ a; }", "if a; then b; fi", "for x in 1; do a; done", "while a; do b; done",
              "case x in a) b;; esac", "f() { a; }")]
    assert kinds == ["simple", "subshell", "group", "if", "loop", "loop", "case", "funcdef"]
    cmds = read_commands("cd x && FOO=1 make | tail || echo no; [ -f a ] && echo done")
    assert [(c["program"], c["role"], c["seen"], c["why"]) for c in cmds] == [
        ("cd", "setup", False, "fallback"), ("make", "work", False, "filter"), ("tail", "downstream", False, "fallback"),
        ("[", "test", True, None), ("echo", "reporter", True, None)]


def test_shell_field():
    assert shell_field("Read", {"file_path": "a"}) is None
    assert shell_field("Bash", {"command": "make | tail"})["why"] == ["filter"]
    bg = shell_field("Bash", {"command": "make", "run_in_background": True})
    assert (bg["seen"], bg["why"], bg["work_commands_seen"], bg["program"]) == ("background", ["background"], 0, "make")
    assert shell_field("Bash", {"command": "make", "run_in_background": False})["seen"] == "all"
    assert shell_field("Bash", {})["not_read"] == "no_command"
    assert shell_field("Bash", None)["not_read"] == "no_command"
    assert shell_field("PowerShell", {"command": "Get-ChildItem | Select-Object -First 3"})["not_read"] == "powershell"
    assert shell_field("Bash", {"command": "make &&", "run_in_background": True})["seen"] == "not_read"


# ---------------------------------------------------------------- the same rules, asked of a real bash

STUBS = 8
PREAMBLE = "\n".join(
    ['D=$(mktemp -d) || exit 9', 'trap \'rm -rf "$D"\' EXIT', "N=0"]
    # a stub reads its input to the end (so nothing upstream dies of a closed pipe), notes that it ran, and fails
    # the first time it runs in the job that names it
    + ['drain() { while IFS= read -r _; do :; done; }']
    + [f'w{k}() {{ drain; echo {k} >> "$L"; if [ "$F" = {k} ] && [ ! -e "$M" ]; then : > "$M"; return 7; fi; '
       f'return 0; }}' for k in range(STUBS)]
    + [f"{name}() {{ drain; return 0; }}" for name in ("tail", "head", "grep", "cat", "wc", "sort")]
    + ['run() { N=$((N+1)); L="$D/l$N"; M="$D/m$N"; : > "$L"',
       '  ( F="$1"; eval "$2"; s=$?; wait; exit $s ) >/dev/null 2>&1 </dev/null; s=$?',
       '  ran=$(<"$L"); echo "$s ${ran//$\'\\n\'/,}"; }', ""])
SET_LINES = ("set -e", "set -o pipefail", "set -eo pipefail", "set -euo pipefail", "set -e; set +e")
EXTRAS = ("", "", "", " 2>&1", " > /dev/null", " 2>/dev/null", ' "a | b && c; d"', " 'x; y | z'", ' "$(echo a | cat)"',
          " # | tail && w9", " &> /dev/null", " >&2")
LATER_STAGES = ("tail -n 2", "head -1", "grep x", "cat", "wc -l", "sort", None)


def generated_line(rng):
    """One command line built from stub commands w0..w7, real operators, filters, redirections, quotes, comments,
    here-documents, groups, subshells, conditions and loops; returns (line, number of stubs)."""
    k = [0]

    def stub():
        if k[0] >= STUBS:
            return "echo x"
        k[0] += 1
        return f"w{k[0] - 1}"

    def inner(depth):
        """A short list for the inside of a compound command, on one line."""
        parts = [and_or(depth, one_line=True) for _ in range(rng.choice([1, 1, 2]))]
        return "; ".join(parts)

    def compound(depth):
        r = rng.random()
        if r < 0.2:
            return f"( {inner(depth)} )"
        if r < 0.4:
            return f"{{ {inner(depth)}; }}"
        if r < 0.6:
            test = rng.choice(["true", "false", "[ 1 = 1 ]", "[[ a = b || a = a ]]", "!", None]) or stub()
            test = "! " + stub() if test == "!" else test          # a negated test: the only place `!` is generated
            if test.startswith("! ") and rng.random() < 0.5:       # the branch that runs on failure passes it on
                return f"if {test}; then echo failed; {rng.choice(['exit 3', 'false', 'true'])}; fi"
            others = ["", f" else {inner(depth)};", f" elif true; then {inner(depth)};"]
            if test in ("true", "[ 1 = 1 ]") or test.startswith("w"):     # the else branch runs only on a failure
                others += [" else echo failed; exit 3;", " else false;", " else echo failed;"]
            return f"if {test}; then {inner(depth)};{rng.choice(others)} fi"
        if r < 0.8:
            return f"for x in 1 2; do {inner(depth)}; done"
        if r < 0.9:                 # a counter of its own per depth: a loop inside this one must not use it up, or
            v = f"n{depth}"         # this loop makes one pass, and the reader takes a loop to make more than one
            return f"{{ {v}=0; while [ ${v} -lt 2 ]; do {v}=$(({v}+1)); {inner(depth)}; done; }}"
        return f"case b in a) {inner(depth)};; b|c) {inner(depth)};; *) {inner(depth)};; esac"

    def head(depth):
        r = rng.random()
        if r < 0.16 and depth < 2:
            return compound(depth + 1)
        if r < 0.7:
            return stub() + rng.choice(EXTRAS[:9]) + (" <<EOF" if rng.random() < 0.1 else "")
        if r < 0.8:
            return rng.choice(["echo x", "true", "printf x", ":"]) + rng.choice(EXTRAS[:6])
        if r < 0.86:
            return rng.choice(["cd .", "export A=1", "A=1", "sleep 0"])
        if r < 0.9:                                  # after a test that fails, the right side of || is the work
            return "[ 1 = 2 ] || " + stub()
        return rng.choice(["time ", "B=2 "]) + stub() + rng.choice(EXTRAS[:9])

    def pipe(depth, one_line):
        parts = [head(depth)]
        for _ in range(rng.choice([0, 0, 0, 1, 1, 2])):
            # a later stage must read its input, or under pipefail the stage before it dies of a closed pipe
            parts.append(rng.choice(LATER_STAGES) or (stub() if k[0] < STUBS else "cat"))
        return rng.choice([" | ", " |& "] + ([] if one_line else [" |\n"])).join(parts)

    def and_or(depth, one_line=False):
        parts = [pipe(depth, one_line)]
        for _ in range(rng.choice([0, 0, 1, 1, 2])):
            joiner = rng.choice(["&&", "||"])
            if joiner == "||" and rng.random() < 0.5:
                right = rng.choice(["true", "echo failed", "exit 3", "false", "exit 0", "exit", "exit $?",
                                    "{ echo failed; exit 3; }", "( echo failed; exit 3 )", "{ echo failed; exit 0; }",
                                    "{ echo failed; exit; }", "{ echo failed; false; }", "{ exit 3; echo no; }",
                                    "! true", "exit 256"])
            else:
                right = pipe(depth, one_line)
            parts += [joiner + (" " if one_line else rng.choice([" ", "\n"])), right]
        return " ".join(parts)

    lists = [rng.choice(SET_LINES)] if rng.random() < 0.25 else []
    for _ in range(rng.choice([1, 1, 2, 3])):
        lists.append(and_or(0) + rng.choice(EXTRAS[9:] + ("",) * 6))
    line = ""
    for text in lists:
        if line:
            line += "\n" if " #" in line.split("\n")[-1] else rng.choice(["; ", "\n", " ;\n"])
        line += text
    tail = rng.random()
    if tail < 0.08 and " #" not in line.split("\n")[-1]:
        line += " &"
    elif tail < 0.14:
        line += "\nexit 0"
    elif tail < 0.2:
        line += "\nexit $?"
    elif tail < 0.24:
        line += "\nexit"
    physical = []
    for part in line.split("\n"):                # a here-document's body follows the line that opens it
        physical += [part] + ["body | w9 && w9; (", "EOF"] * part.count("<<EOF")
    return "\n".join(physical), k[0]


def find_bash():
    """A bash to ask, or None: the one AGENT_LOGS_BASH names if it runs, else the `bash` on the path if it runs
    and is version 5 or later. On Windows, `bash` on the path can be a launcher with nothing behind it. macOS
    ships bash 3.2 as /bin/bash; its `set -e` is older than the rules read here and it was never asked, so it is
    not asked by default."""
    named = os.environ.get("AGENT_LOGS_BASH")
    path = named or shutil.which("bash")
    if not path:
        return None
    try:
        probe = subprocess.run([path, "-c", "echo ok ${BASH_VERSINFO[0]}"], capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    words = probe.stdout.split()
    if words[:1] != [b"ok"]:
        return None
    return path if named or (len(words) == 2 and words[1].isdigit() and int(words[1]) >= 5) else None


def bash_runs(bash, jobs):
    """(exit status, set of stubs that ran), in order, for ``jobs`` = [(the stub that fails once, or -1; line)],
    each run in a subshell of one bash."""
    script = PREAMBLE + "".join("run %d '%s'\n" % (f, line.replace("'", "'\\''")) for f, line in jobs)
    done = subprocess.run([bash, "-s"], input=script.encode("utf-8"), capture_output=True, timeout=3600)
    out = [x.split(" ") for x in done.stdout.decode("ascii", "replace").splitlines()]
    assert len(out) == len(jobs), (len(out), len(jobs), done.stderr[-400:])
    return [(int(status), {int(x) for x in ran.split(",") if x}) for status, ran in out]


def disagreements(bash, n_lines, seed, read=read_commands, lines=None):
    """Generated lines on which the reader and bash disagree about some stub that runs: [(line, stub, bash,
    reader)]; the number of stubs compared; and the lines that fail with no stub failing (the generator's own
    mistakes, never compared)."""
    rng = random.Random(seed)
    lines = [generated_line(rng) for _ in range(n_lines)] if lines is None else lines
    runs = iter(bash_runs(bash, [(f, line) for line, k in lines for f in range(-1, k)]))
    bad, compared, invalid = [], 0, []
    for line, k in lines:
        base, ran = next(runs)
        failing = [next(runs)[0] for _ in range(k)]
        if base != 0:
            invalid.append(line)
            continue
        try:
            seen = {c["program"]: c["seen"] for c in read(line) if c["program"].startswith("w")}
        except shell_status.NotRead as e:
            bad.append((line, "not read", e.reason, None))
            continue
        for f in sorted(ran):                    # a stub that never runs (a fallback, a branch not taken) says nothing
            compared += 1
            if (failing[f] != 0) != seen.get(f"w{f}", False):
                bad.append((line, f"w{f}", failing[f] != 0, seen.get(f"w{f}")))
    return bad, compared, invalid


def test_the_reader_agrees_with_bash_on_generated_lines():
    """For every stub command that runs in a generated line: when its first run fails and everything else
    succeeds, bash's exit status is non-zero exactly when the reader says the command is seen.
    AGENT_LOGS_SHELL_LINES sets how many lines (default 25, which a slow shell on Windows runs in some seconds; the
    release was checked on many more)."""
    bash = find_bash()
    if bash is None:
        pytest.skip("no bash of version 5 or later that runs was found (set AGENT_LOGS_BASH to name one)")
    bad, compared, invalid = disagreements(bash, int(os.environ.get("AGENT_LOGS_SHELL_LINES", "25")), seed=0)
    assert not invalid, invalid[:2]
    assert compared > 20 and not bad, bad[:5]


def test_an_old_bash_is_not_asked_unless_it_is_named(monkeypatch):
    class Done:
        def __init__(self, out):
            self.stdout = out
    monkeypatch.delenv("AGENT_LOGS_BASH", raising=False)
    monkeypatch.setattr(shutil, "which", lambda name: "/bin/bash")
    for out, want in ((b"ok 3\n", None), (b"ok 5\n", "/bin/bash"), (b"ok\n", None), (b"", None)):
        monkeypatch.setattr(subprocess, "run", lambda *a, _out=out, **k: Done(_out))
        assert find_bash() == want, out
    monkeypatch.setenv("AGENT_LOGS_BASH", "/opt/other/shell")        # a shell named on purpose is asked as it is
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Done(b"ok\n"))
    assert find_bash() == "/opt/other/shell"


def test_generated_lines_cover_the_rules():
    rng = random.Random(0)
    lines = [generated_line(rng)[0] for _ in range(600)]
    reasons = set()
    for line in lines:
        reasons.update(c["why"] for c in read_commands(line))
    # `!` is generated inside tests only (there the reason is `condition`): a `!` pipeline fails when its command
    # succeeds, which a line that must pass with no stub failing cannot hold. The fixed cases cover `negated`.
    assert reasons == (set(shell_status.WHY) - {"negated"}) | {None}
    for needle in ("set -e", "pipefail", "<<EOF", "exit $?", "|&", " #", "exit 3", "false", "2>&1", "time ", "! w",
                   "for x", "while [", "if ", "elif", "else", "case b", "( ", "{ "):
        assert any(needle in line for line in lines), needle


# ---------------------------------------------------------------- the premise: a shell with default options

ALWAYS_ZERO = ["make; echo done", "make | tail; echo \"exit=$?\"", "make\ntrue", "make; :",
               "cd x && make; echo done", "for f in a b; do make $f; done; echo ok"]
NOT_ALWAYS_ZERO = ["make", "make && echo ok", "make || true && make test", "make; echo done > out.txt",
                   "make; echo done >&2", "make; echo done &", "make | true", "make; printf x", "make; exit 1",
                   "make; exit $?", "(make; echo done)", "if make; then echo ok; fi", "make &&", "", "echo done",
                   # a fallback ends with 0 under every option: it tests nothing
                   "make || true", "make && make test || echo failed", "cd x && make || :",
                   # lines that can end the shell before their last command, or change its options: left out
                   "make || exit 1; echo done", "set -e; make; echo done", "exit 3; echo done", "make; exit 0",
                   "exec make; echo done", "echo ${X:?missing}", "make; echo $((1/0))", "trap \"exit 3\" EXIT; echo done",
                   "source env.sh; echo done", "eval \"$x\"; echo done", "f() { exit 1; }; f; echo done",
                   "make; sudo true", "make; /bin/echo done", "make; FOO=1 true", "make; echo ${x:}", "make; echo $[1/0]",
                   "make || ex\\it 1; echo done", "make; SHELLOPTS=x; echo done",
                   "echo() { false; }; make; echo done", "function true { false; }; make; true", "X=exit; make; $X 3; echo done",
                   "readonly X=1; X=2; echo done", "make; declare -i n=1/0; echo done", "make; arr[1/0]=1; echo done",
                   "if make; then exit 1; fi; echo done", "(( n++ )); echo done",
                   # lines on which `set -e` could not show: nothing before the last command can fail the line
                   "true; echo done", "echo a; echo done", "make & echo done", "make || true; echo done",
                   "make || echo failed\necho done",
                   # nor here: these setup commands are taken not to fail
                   "sleep 1; echo done", "pwd; echo done", "export A=1; echo done", "X=1; echo done",
                   "unset A; echo done", "make & wait; echo done"]
# lines on which it could: a work command, a test, or a setup command that does fail
CAN_SHOW_SET_E = ["make; echo done", "cd x; echo done", "read x; echo done", "[ -f x ]; echo done",
                  "make | tail; echo done", "cd x && make; echo done"]
FILTER_STATUS = ["make | tail -5", "make 2>&1 | tail -5", "cd x; make | sort | head", "make test |& wc -l",
                 "echo start\nmake | cat", "make | head -n 20", "make | tail -n +3", "make | sort -u | uniq -c | head -20"]
NOT_FILTER_STATUS = ["make", "make | grep x", "make | tee log", "make | sed s/a/b/", "make | tail > out.txt",
                     "cd x && make | tail", "make | tail || true", "make | tail &", "! make | tail",
                     "set -o pipefail; make | tail", "make | tail; echo done", "(make | tail)", "make | (tail)",
                     # a filter that is not on every machine, or is given something that can fail it
                     "make | more", "make | rev", "make | tail -n 5 notes.txt", "make | head -n $N", "make | cut -d: -f1",
                     "make | wc -l missing", "make | /usr/bin/tail",
                     # a bare number is a file to read; an option without its value, or one that does not exist
                     "make | head 20", "make | sort -n 1", "make | head -n", "make | sort -k2", "make | tail -q -5",
                     "make | head -x", "make | tr -d x", "tail() { false; }; make | tail",
                     # lines fed by a feeder only are left out (`cat` can fail on a missing file, and is left out
                     # with the others; a filter after a feeder is not a command that can fail), and so is a filter
                     # that a minimal machine does not have
                     "echo x | tail -1", "cat notes.txt | head -5", "printf 'a\\nb\\n' | sort", "make | column -t",
                     "echo \"$out\" | sort | uniq -c", "printf '%s\\n' a b | sort | head -3"]


# zsh gives an error of its own, status 1, where bash goes on: a pattern that matches nothing, a word that starts
# with `=` and names no command, `~name`, an assignment to one of its special parameters. In the words of a builtin
# it ends the line. A shell cannot parse some long here-documents, and zsh then gives status 1 where bash gives 2.
# Lines with these shapes are left out of the check, whatever command they stand in.
QUOTED_IS_SAFE = ["python -c 'print(\"a*b?\")'; echo done", "grep -c \"a.*b\" f; echo done", "make; echo \"=== done ===\"",
                  "make; echo 'a [b] c'", "[ -f x ] && make; echo done", "[[ -f x ]] && make; echo done",
                  "make; echo exit=$?", "ls ~/x; echo done", "echo $HOME; make; echo done", "make X=1; echo done"]
ZSH_STOPS = ["ls *.txt; echo done", "ls a?.txt; echo done", "ls file[12].txt; echo done", "[ a == b ]; echo done",
             "echo ===; make; echo done", "cat <<EOF\nx\nEOF\necho done", "ls ~bob; echo done", "make; echo [done]",
             "curl http://x/y?z=1; echo done", "grep -r --include=*.py x .; echo done",
             "echo \"n: $(ls *.py | wc -l)\"; echo done", "for f in *.txt; do cat $f; done; echo done",
             "make # isn't done\necho done",
             # found by the third reader of the text: zsh 5.9 ends each of these with an error
             "status=$(git status --porcelain); echo done", "pip install numpy>=1.20; echo done",
             "x=~bob/bin; make; echo done", "cd ~1; make; echo done", "for path in a b; do make $path; done; echo done"]
ZSH_STOPS_A_FILTER_LINE = ["ls *.py | head", "cat a?.txt | wc -l", "find . -name *.py | head", "ls [a-c]* | tail -3",
                           "cat <<EOF | wc -l\nx\nEOF", "echo ==== | cat", "path=src; make | tail -3"]


@pytest.mark.parametrize("command", QUOTED_IS_SAFE + CAN_SHOW_SET_E)
def test_a_quoted_pattern_does_not_take_a_line_out_of_the_check(command):
    assert read_command(command)["always_zero"] is True


@pytest.mark.parametrize("command", ZSH_STOPS)
def test_lines_zsh_can_end_early_are_left_out_of_the_check(command):
    assert read_command(command)["always_zero"] is False


@pytest.mark.parametrize("command", ZSH_STOPS_A_FILTER_LINE)
def test_filter_lines_zsh_can_end_early_are_left_out_of_the_check(command):
    assert read_command(command)["filter_status"] is False
    assert read_command("make | tail -5")["filter_status"] is True


@pytest.mark.parametrize("command", ALWAYS_ZERO)
def test_lines_that_end_with_status_zero_whatever_they_run(command):
    assert read_command(command)["always_zero"] is True


@pytest.mark.parametrize("command", NOT_ALWAYS_ZERO)
def test_lines_that_do_not(command):
    assert read_command(command)["always_zero"] is False


@pytest.mark.parametrize("command", FILTER_STATUS)
def test_lines_whose_status_is_a_filters(command):
    got = read_command(command)
    assert got["filter_status"] is True and got["always_zero"] is False


@pytest.mark.parametrize("command", NOT_FILTER_STATUS)
def test_lines_whose_status_is_not(command):
    assert read_command(command)["filter_status"] is False


def test_a_shell_that_starts_with_its_options_on():
    """`set -e` and `pipefail` already on, as a profile or a wrapper can leave them: the same lines read differently."""
    assert read_command("make | tail -3")["seen"] == "none"
    assert read_command("make | tail -3", pipefail=True)["seen"] == "all"
    assert read_command("make; echo done")["seen"] == "none"
    assert read_command("make; echo done", errexit=True)["seen"] == "all"
    assert read_command("make | tail; echo done", errexit=True)["why"] == ["filter"]
    assert read_command("make | tail; echo done", errexit=True, pipefail=True)["seen"] == "all"
    assert read_command("make || true", errexit=True, pipefail=True)["why"] == ["fallback"]
    assert [c["seen"] for c in read_commands("a; b | c", errexit=True)] == [True, False, True]
    assert shell_field("Bash", {"command": "make; echo done", "run_in_background": True})["always_zero"] is False


def test_bash_agrees_about_the_lines_that_end_with_zero():
    """Each such line, run in bash with every command failing, still ends with status 0; with `set -e` on, most do
    not."""
    bash = find_bash()
    if bash is None:
        pytest.skip("no bash of version 5 or later that runs was found (set AGENT_LOGS_BASH to name one)")
    stubs = "make() { return 3; }\ncd() { return 3; }\n" + "".join(
        f"{name}() {{ while IFS= read -r _; do :; done; return 0; }}\n" for name in ("tail", "sort", "head", "wc", "cat"))

    def statuses(lines, options):
        script = stubs + "".join("( %s eval '%s' ) >/dev/null 2>&1 </dev/null; echo $?\n" % (options, c.replace("'", "'\\''"))
                                 for c in lines)
        done = subprocess.run([bash, "-s"], input=script.encode("utf-8"), capture_output=True, timeout=300)
        out = [int(x) for x in done.stdout.split()]
        assert len(out) == len(lines), done.stderr[-300:]
        return out
    assert statuses(ALWAYS_ZERO, "") == [0] * len(ALWAYS_ZERO)               # a default shell: always 0
    # with set -e on, most of them end with make's status (not the piped one, nor the one whose cd fails in an && list)
    assert statuses(ALWAYS_ZERO, "set -e;") == [3, 0, 3, 3, 0, 3]
    assert statuses(ALWAYS_ZERO, "set -eo pipefail;") == [3, 3, 3, 3, 0, 3]
    assert statuses(ALWAYS_ZERO, "set -o pipefail;") == [0] * len(ALWAYS_ZERO)   # pipefail alone does not show here
    assert statuses(FILTER_STATUS, "") == [0] * len(FILTER_STATUS)           # the filter's status: 0
    assert statuses(FILTER_STATUS, "set -o pipefail;") == [3] * len(FILTER_STATUS)   # with pipefail, make's own


@pytest.mark.parametrize("options, expected", [
    ("fold -w 0", False),
    ("fold -w0", False),
    ("fold -w +000", False),
    ("fold -w 0\u0661", False),
    ("fold '-w1\"'", False),
    ("fold -w 0001", True),
    ("fold -w1", True),
    ("sort -nh", False),
    ("sort -n -h", False),
    ("sort -dn", False),
    ("sort -d -g", False),
    ("sort -dh", False),
    ("sort -M -d", False),
    ("sort -du", True),
    ("sort -nu", True),
    ("head -5 -2", False),
    ("head -c4 -2", False),
    ("head -n 4 -2", False),
    ("tail -5 -2", False),
    ("tail -c4 -2", False),
    ("tail -n 4 -2", False),
    ("tail -5 -n 0", False),
    ("tail -5", True),
])
def test_filter_control_requires_operands_and_flag_combinations_the_filter_accepts(options, expected):
    assert read_command(f"make | {options}")["filter_status"] is expected


def _filter_status_in_bash(bash, command, pipefail=False):
    mode = "-o" if pipefail else "+o"
    script = f"set +e; set {mode} pipefail; make() {{ return 3; }}; {command}"
    return subprocess.run([bash, "--noprofile", "--norc", "-c", script],
                          capture_output=True, timeout=30).returncode


def test_default_options_control_against_real_filters():
    bash = find_bash()
    if bash is None:
        pytest.skip("no bash of version 5 or later that runs was found (set AGENT_LOGS_BASH to name one)")
    invalid = "make | fold -w 0"
    valid = "make | fold -w 1"
    assert _filter_status_in_bash(bash, invalid) != 0
    assert read_command(invalid)["filter_status"] is False
    assert _filter_status_in_bash(bash, valid) == 0
    assert _filter_status_in_bash(bash, valid, pipefail=True) == 3
    assert read_command(valid)["filter_status"] is True


def test_default_options_control_against_gnu_option_errors():
    bash = find_bash()
    if bash is None:
        pytest.skip("no bash of version 5 or later that runs was found (set AGENT_LOGS_BASH to name one)")
    versions = subprocess.run([bash, "--noprofile", "--norc", "-c",
                               "sort --version && head --version && tail --version"],
                              capture_output=True, timeout=30)
    if versions.returncode != 0 or versions.stdout.count(b"GNU coreutils") < 3:
        pytest.skip("GNU sort, head and tail are required for the option-error oracle")

    for invalid, valid in [
        ("make | sort -dn", "make | sort -du"),
        ("make | sort -d -n", "make | sort -n -u"),
        ("make | head -n 4 -2", "make | head -2"),
        ("make | tail -5 -n 0", "make | tail -5"),
    ]:
        assert _filter_status_in_bash(bash, invalid) != 0
        assert read_command(invalid)["filter_status"] is False
        assert _filter_status_in_bash(bash, valid) == 0
        assert _filter_status_in_bash(bash, valid, pipefail=True) == 3
        assert read_command(valid)["filter_status"] is True


def test_grep_chain_does_not_turn_a_later_bash_failure_into_no_match(tmp_path):
    from agent_logs.derive_labels import no_match_substratum

    bash = find_bash()
    if bash is None:
        pytest.skip("no bash of version 5 or later that runs was found (set AGENT_LOGS_BASH to name one)")
    (tmp_path / "input.txt").write_text("x\n", encoding="utf-8")
    for command, expected in (("grep -q z input.txt", True), ("grep -q x input.txt && false", False)):
        done = subprocess.run([bash, "--noprofile", "--norc", "-c", command],
                              cwd=tmp_path, capture_output=True, timeout=30)
        assert done.returncode == 1
        assert no_match_substratum("Bash", command, f"Exit code {done.returncode}") is expected


# lines an outside tester found the reader wrong on (2026-11-29), with stubs for the commands
ONCE_WRONG = [
    "if ! w0; then echo failed; exit 1; fi", "if w0; then echo ok; else echo failed; exit 1; fi",
    "if w0; then :; else false; fi", "if w0; then :; else false; fi; echo done", "w0; exit",
    "{ w0; exit; }; echo done", "if true; then w0; exit; fi; echo done", "w0 || { echo failed; exit; }",
    "w0 || { echo failed; exit $?; }", "w0 || (echo failed; exit)", "w0 || { echo failed; false; }",
    "w0 || { exit 1; echo unreachable; }", "w0 || ! true", "w0 || exit 256", "set -e; { w0; } || false; w1",
    "set -e; if true; then w0; fi || false; w1", "set -e; { w0 && w1; } || false; w2", "((cd . && w0) 2>&1)",
    "((cd . && w0) | tail)", "set -- -e; w0; w1", "[ 1 = 2 ] || w0 | tail", "[ 1 = 2 ] || w0", "echo x | w0 | tail",
    "cat /dev/null | w0", "out=$(w0); echo done", "out=$(w0) || { echo failed; exit 1; }", "time -p w0 | tail",
    "w0 || exit", "w0 || exit $?; echo done", "w0 || { echo failed; exit 1; }; echo done",
    # found by the sweep of 5,000 lines that followed: `set -e` does not act on a failure that comes through `!`
    "set -e; w0 || ! true; w1", "set -e; w0 || false; w1", "set -e; w0 || { echo failed; ! true; }; w1",
    # found by a second outside tester, in the code written in answer to the first
    "if ! w0; then exit; fi", "if ! w0; then exit $?; fi; w1", "if ! w0; then { exit; }; fi",
    "for f in a b; do if ! w0; then exit; fi; done", "if w0; then :; else exit; fi", "x=$(w0 | cat)",
    "x=$(w0 | cat) || exit 1", "x=$(w0 || true)", "x=$(w0)$(w1)", "x=$(cd . && w0)", "x=pre$(w0)", "x=$(true)$(w0)",
    "x=$(FOO=1 w0)", "set -e; x=$(w0 | cat); w1", "set -e; x=$(w0; w1); w2", "set -o pipefail; x=$(w0 | cat)",
    "set - -e; w0; w1", "set -oe pipefail; w0 | cat; w1", "n=0; n=$((n+1)); w0", "set -e; if w0; then :; else false; fi; w1",
    "set -e; if ! w0; then echo failed; false; fi; echo done", "[ 1 = 2 ] && echo yes || w0", "[ 1 = 1 ] && w0 || w1",
    "w0 || { echo failed && exit 1; }", "w0 || ( echo failed && exit 1 )", "if ! w0; then echo failed && exit 1; fi",
    "w0 || { echo failed && exit; }",
    # found by the second reader of the text
    "x=$(set -e; w0; w1)", "x=$(set -e; w0; w1); w2", "set -e; x=$(w0; w1); w2; w3",
    # found by the third reader of the text
    "x=$(w0) y=1", "x=$(w0) y=$((1+2))", "x=$(w0) y=$(w1 | cat)", "x=$(w0) y=$(w1)",
]


def test_bash_agrees_on_the_lines_an_outside_tester_found():
    bash = find_bash()
    if bash is None:
        pytest.skip("no bash of version 5 or later that runs was found (set AGENT_LOGS_BASH to name one)")
    lines = [(line, 1 + max(int(d) for d in __import__("re").findall(r"w([0-7])", line))) for line in ONCE_WRONG]
    bad, compared, invalid = disagreements(bash, 0, 0, lines=lines)
    assert not invalid, invalid[:2]
    assert compared >= len(lines) and not bad, bad[:5]


def test_the_exception_read_commands_raises_can_be_imported_from_the_package():
    """Found by an outside tester, 2026-11-30: `read_commands` raised a class the package did not export."""
    import agent_logs
    assert agent_logs.NotRead is shell_status.NotRead and "NotRead" in agent_logs.__all__
    for line, reason in (("rc=$?; exit $rc", "status_used"), ("make |", "syntax")):
        assert read_command(line)["not_read"] == reason
        with pytest.raises(agent_logs.NotRead) as raised:
            read_commands(line)
        assert raised.value.reason == reason
    deep = "$(" * 2000 + "make" + ")" * 2000                 # nested too deep to follow: the same class both ways
    assert read_command(deep)["not_read"] == "unsupported"
    with pytest.raises(agent_logs.NotRead) as raised:
        read_commands(deep)
    assert raised.value.reason == "unsupported"


REFUSED_BY_BASH = [                       # bash -n refuses each (bash 5.2.37); several were once given a class
    "make; ; npm test", "; make", "make ;\n; ls", ";", "if make; then ; fi", "for f in a; do ; done", "make & ; ls",
    "make >", "make <", "make 2>", "make >>", "make &> ", "make > ; ls", "make > | tail", "make 2> && ls",
    "make > # comment", "make >\nlog", "make |", "make &&", "| make", "make | | tail", "{ make }", "(make",
]
STILL_READ = [                            # bash -n accepts each, and the two rules above must leave them readable
    "make;", "make ;\n ls", "make; \n\n ls", "make &\n ls", "(make; ls)", "make ; ls ; ", "if make; then ls; fi",
    "for f in a b; do make; done", "case $x in a) make;; b) ;; esac", "f() { make; }; f", "make; # a comment",
    "make > out; ls", "make >out 2>&1; ls", "make 2>&1 | tail", "make >&2", "make >&-", "make &>log", "make >|log",
    "make <>f", "make >$(mktemp)", "make > >(tee log)", "make <<<x", "cat > f <<EOF\nhi\nEOF", "make >\\\n log",
    "exec 3>&1", "make 3>&1 1>&2 2>&3", "make > f # comment", "while true; do make; done > log", "make >'a b'",
    # a command that is only a redirection, then `;`: the first build of the rule called these syntax (an outside
    # reviewer found it the same day); and a line continuation inside a redirection operator
    "> out; make", "2>/dev/null; make", "< f; make", "make; > out; ls", "{ > out; make; }", "( > out; make )",
    "2>&1; make", ">&2; make", "<<<x; make", "make >f ; >g ; ls", "make 2>\\\n&1", "make 2>\\\n&1 | tail",
]


def test_a_semicolon_with_no_command_and_a_redirection_with_no_target_are_syntax():
    """Found by an outside tester, 2026-11-30: `make; ; npm test` and `make >` were given a class as if they ran,
    though bash runs nothing and exits with 2. A `;` now needs a command before it and a redirection a target."""
    for line in REFUSED_BY_BASH:
        assert read_command(line)["not_read"] == "syntax", line
    for line in STILL_READ:
        assert read_command(line)["not_read"] is None, line
    assert read_command("> out")["not_read"] == "empty"              # a redirection alone: nothing runs
    assert read_command("> a; > b; > c")["not_read"] == "empty"
    assert read_command("> out; make")["seen"] == "all" and read_command("make; > out; ls")["seen"] == "some"
    assert read_command("make 2>\\\n&1 | tail")["seen"] == "none"    # the continuation does not hide the pipe
    assert read_command("make 2>\\\r\n&1 | tail")["seen"] == "none"  # nor one that ends in CR LF
    assert read_command("make 2>\\\r\n&1")["not_read"] is None
    # stated limits of the redirection that stands alone: at the end of a line its status is the line's (0 for a
    # failing make), and the reader still says make is seen; elsewhere than between `;` the line is not read
    assert read_command("make; > out")["seen"] == "all"
    for line in ("make & > out; ls", "> out & make", "{ > out; }", "( > out )", "if > out; then make; fi"):
        assert read_command(line)["not_read"] == "syntax", line


def test_bash_agrees_on_which_of_those_lines_it_refuses(tmp_path):
    bash = find_bash()
    if bash is None:
        pytest.skip("no bash of version 5 or later that runs was found (set AGENT_LOGS_BASH to name one)")
    script = tmp_path / "line.sh"
    for line, refused in [(x, True) for x in REFUSED_BY_BASH] + [(x, False) for x in STILL_READ]:
        script.write_text(line + "\n", encoding="utf-8", newline="\n")
        ran = subprocess.run([bash, "--norc", "--noprofile", "-n", script.as_posix()], capture_output=True)
        assert (ran.returncode != 0) == refused, line


def test_valid_lines_the_reader_is_known_to_call_syntax():
    """A stated limit, pinned so that the text and the code move together: bash accepts a `case` inside `$(...)`,
    a `!` or a `time` with no command after it, and a command that is only a redirection where it is joined by
    `&&`, `||` or `|` or is the whole body of an `if` or a loop; the reader calls each syntax."""
    assert read_command("echo $(case x in x) echo y;; esac); make")["not_read"] == "syntax"
    assert [read_command(line)["not_read"] for line in ("!", "make; !", "make && !", "time")] == ["syntax"] * 4
    for line in ("> out && make", "> out | cat", "make && > out", "make | > out", "if true; then > out; fi",
                 "for f in a b; do > \"$f\"; done"):
        assert read_command(line)["not_read"] == "syntax", line
