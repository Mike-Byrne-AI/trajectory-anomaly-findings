"""Whose exit status a shell call reports.

    from agent_logs.shell_status import read_command
    read_command("cd repo && pytest -q 2>&1 | tail -5")
    # {'seen': 'none', 'why': ['filter'], 'not_read': None, 'work_commands': 1, 'work_commands_seen': 0,
    #  'program': 'pytest', 'subcommand': '', 'first_program': 'cd', 'always_zero': False, 'filter_status': False}

Claude Code marks a Bash call as failed (``is_error``) from the exit status of the whole command line, and a shell
reports only part of what ran:

* a pipeline reports the status of its LAST stage, so ``pytest | tail -5`` reports ``tail``'s;
* ``a ; b`` (or ``a`` and ``b`` on two lines) reports ``b``'s; ``a && b`` stops at a failing ``a`` and reports it;
  ``a || b`` runs ``b`` when ``a`` fails and reports ``b``'s;
* a list ended with ``&`` reports 0;
* a loop reports its last pass only, and the command an ``if``, ``while`` or ``until`` tests only picks the branch;
* ``set -o pipefail`` makes a pipeline report its last failing stage, and ``set -e`` ends the line at the first
  failing command that is not being tested (the test of an ``if``, ``while`` or ``until``, a ``!`` pipeline and
  every member of an ``&&`` / ``||`` list but the last are tested); a group, an ``if`` or a loop that fails only
  through such a tested command does not end it either.

So a command that failed inside such a call can be recorded as a success. This module reads a command line and
says, for every command it reads, whether its failure can reach the call's exit status. It never runs anything.

One exception to the first sentence, from Claude Code's tools reference (read 2026-11-29): exit code 1 from
``grep``, ``rg``, ``egrep``, ``fgrep``, ``find``, ``diff``, ``test``, ``[``, ``git diff`` and ``git grep`` counts as
a valid result, not as a failure. So a search that is the one command of its line is not in the failed counts
when it matched nothing, whatever this reader says of its status; the page does not say how a line that holds
more than the search is judged. (On the author's logs, 0 of 523 calls whose one counted command is one of these
programs were recorded with exit code 1.)

**The premise.** All of this holds for a bash that starts with its default options. Claude Code applies the options
the shell's rc file sets, and a wrapper script or ``BASH_ENV`` can set them too: a shell started with ``set -e`` or
``pipefail`` already on reports differently, and a log does not say which it was. ``read_command(line,
errexit=True, pipefail=True)`` reads a line for such a shell. The logs can be asked instead, two ways.
``always_zero`` marks lines that end with status 0 in a default shell whatever their commands do, and that would
not with ``set -e`` on (``make; echo done``; not ``true; echo done``, on which it could not show): a failing exit
code recorded on such a line suggests ``set -e``. ``filter_status`` marks lines that end with one pipeline into
filters that do not fail on their own (``make | tail -5``): there the status is the filter's, and a failing exit
code suggests ``pipefail``. Lines that can end the shell themselves or change its options, and lines with one of
the shapes found so far at which zsh gives an error of its own, are left out of both (``plain_line``). ``agent_logs.summary``
runs both checks and withdraws its conclusion when either fails. They can show that a shell did not report like a
default bash; they cannot prove that one did.

**Which shell.** The rules are bash's (checked against bash 5.2 on Windows and on Linux; the bash 3.2 that macOS
ships as ``/bin/bash``, whose ``set -e`` is older, was not asked). Claude Code runs zsh where that is the user's
shell, and the logs read so far do not say which shell ran. zsh 5.9, asked lines from the same generator and
short lines by hand, reports differently in these, none of which is followed here: a list ended with ``&`` that
joins pipelines with ``&&`` or ``||`` (zsh sends only the last pipeline to the background, so ``make && ./run &``
reports a failing ``make``); under ``pipefail``, a stage whose piped output is also redirected (``make > log |
tail`` loses ``make``'s status); under ``set -e``, a command substitution (it inherits the option in zsh) and a
group or an ``if`` followed by ``|| false`` (it does not end the line there); an ``exit`` in the last stage of a
pipeline, which ends the line in zsh unless that stage is a subshell; and a pattern that matches nothing, a word
that starts with ``=`` and names no command, or an unknown ``~name``. At those zsh gives status 1 where bash goes
on: in the words of a builtin, a function or a ``for`` list it ends the line, and at a pattern an external
command is skipped. zsh also gives 1, where bash gives 2, for a line it cannot parse.

A command is **seen** when every failure of it makes the line's exit status non-zero, provided every other command
succeeds and every test gives the answer under which the command runs. The reader parses the line as a shell does
(lists, pipelines, ``( ... )``, ``{ ...; }``, ``if``, ``for``, ``while``, ``until``, ``case``; quotes, ``$(...)``,
``<(...)``, backticks, here-documents and comments are skipped over and not read as commands, except the last
``$(...)`` of a command of assignments only, below) and applies the rules above.

**Work commands** are the commands that start a pipeline, at any depth (a later stage that is a group or a loop
holds pipelines of its own: ``make | while read l; do python x.py; done`` has two), less ``SETUP`` commands
(``cd``, ``export``, ``set``, ``source``, ``read``, ``sleep``, ``pwd``, ...), ``REPORTERS`` (``echo``, ``printf``,
``:``, ``exit``) and ``TESTS`` (``[``, ``test``, ``[[ ]]``, ``(( ))``, ``true``, ``false``, ``command -v``,
``which``, ``type``). Three refinements:

* a first stage that only feeds its pipeline (``FEEDERS``: ``echo``, ``printf``, ``cat``, ``yes``) is not the
  work; the stage after it is (``echo '{...}' | python -m json.tool | head``: ``python``);
* the right side of ``||`` is a fallback, not a work command, unless it follows a test: in ``[ -d build ] || make``
  the test's failure is an answer and ``make`` is the work;
* a command of assignments only takes the status of its last command substitution, which is read as a command
  line of its own: ``out=$(make 2>&1)`` holds the work command ``make``, and in ``out=$(make 2>&1 | tail -20)``
  its failure is lost to ``tail``. A substitution does not inherit ``set -e``; one written inside it acts there.

``seen`` for the call is ``all``, ``some`` or ``none`` of its work commands; a call with no work command (``echo
hi``, ``cd dir``) is ``all`` with ``work_commands`` 0. So ``all`` means every work command's failure reaches the
call's status: a failing ``cd`` before the last list of such a call does not, and neither does a command this
reader does not read (inside ``bash -c "..."``, in a function's body, in a ``$(...)`` that is an argument).

``why`` lists the reasons of the work commands that are not seen, one each (in ``WHY``'s order):

    background   the list ends with ``&``
    negated      the pipeline starts with ``!``
    filter       the pipeline's last stage is on ``FILTERS`` (tail, head, cat, sort, wc, sed, ...)
    pipe         the pipeline's last stage is any other command (its status means something else: grep's, a script's)
    fallback     a later ``||`` swallows the failure (``|| true``, ``|| echo failed``, ``|| exit 0``, and
                 ``|| { echo failed; exit; }``, which ends with echo's status). A fallback that passes it on does
                 not: ``|| exit``, ``|| exit 1``, ``|| exit $?``, ``|| false``, ``|| { echo failed; exit 1; }``
    condition    it is the test of an ``if``, ``while`` or ``until``. For an ``if``, the branch that runs on the
                 failure can pass it on, and then the command is seen: ``if ! make; then echo failed; exit 1; fi``,
                 ``if make; then ...; else exit 1; fi``
    loop         it is in the body of a loop: a failure in any pass but the last is lost
    sequence     another list runs after it (``cmd; echo done``, ``cmd > log; tail log``)

``not_read`` is set, and ``seen`` is ``not_read``, for a line this reader does not settle:

    syntax       a quote or bracket left open, ``|``, ``&&`` or ``||`` with nothing beside it, a ``;`` with no
                 command before it (``make; ; npm test``), a redirection with no target (``make >``), a keyword
                 out of place, an empty ``{ }`` or ``then fi``. Not every line bash refuses is caught (a fault
                 inside ``$(...)``, an operator such as ``>||``). Valid shapes can be called ``syntax`` too, among
                 them a ``case`` inside ``$(...)``, a ``!`` or a ``time`` with no command after it, and a command
                 that is only a redirection where it is joined by ``&&``, ``||``, ``|`` or ``&``, or is a
                 condition or the whole body of a group, an ``if`` or a loop (``> out && make``). At the start of
                 a line, or after ``;`` or a new line, and followed by ``;`` and another command, such a command
                 is passed over (``> out; make`` is read as ``make``); at the end of a line it is passed over as
                 well, though its status is then the line's (``make; > out`` ends with 0 whatever ``make`` does)
    empty        no command that runs (blanks, comments, function definitions or redirections only)
    status_used  the line reads a saved exit status, which this reader cannot follow: ``$?`` or ``PIPESTATUS``
                 outside ``echo`` and ``printf`` (``rc=$?``, ``[ $? -eq 0 ]``, ``[[ $? -ne 0 ]]``, ``exit
                 ${PIPESTATUS[0]}``), ``exit $rc``, or ``wait $!``. What such a line reports depends on what the
                 variable holds. Some such lines end with 0 whatever happens (``make; rc=$?; echo done``); they are
                 not told apart
    unsupported  a ``case`` branch that falls through (``;&``, ``;;&``), ``coproc``, or nesting too deep to follow

Limits, by design. Commands run inside ``bash -c "..."``, ``ssh host "..."``, ``eval`` or ``xargs`` are one
command to this reader: a pipe inside the quotes is not seen by it. A function's body is not followed: each call of
the function is one command. A loop is assumed to make more than one pass. A ``!`` pipeline is taken to succeed
like any other, so what follows it with ``||`` is read as a fallback. A ``set`` inside a branch or a loop is applied
as if it ran. A branch or a fallback is judged by a plain ``exit`` in it (alone, or after ``&&``) and by its last
command when that is ``false``, ``! true``, a group or a subshell; anything else is taken to succeed, so an
``exit`` after a command that fails, or inside a nested ``if``, is not read. A line that leaves early with ``exit
0`` when its command succeeds and ends with a failing ``exit`` (``make && exit 0; exit 1``) follows ``make``, and
is read by its last list like any other. The branch rule is for ``if`` only:
the test of a ``while`` or ``until`` is always ``condition``. A negated test is recognised when the test is one
bare ``! cmd``, and an ``elif`` test is taken to choose its own branch. A status copied into a variable other than
through ``$?`` (``cmd || failed=1; [ -z "$failed" ]``) is not noticed. ``trap``, ``exec``, ``return``, ``shopt``
and ``export x=$(cmd)`` (which reports ``export``'s status) are not modelled, and an expansion that stops the
shell (``${name:?}``) is not seen. Carriage returns are dropped, as Git Bash drops them.

``shell_field`` is the row field: ``read_command`` for a Bash call, ``background`` when the call carries Claude
Code's own background flag, ``not_read`` with ``powershell`` for a PowerShell call (its rules differ and are not
read), None for any other tool. It reads the call's input only, so it is known before the call runs.
"""

import bisect
import re

FILTERS = frozenset({"tail", "head", "cat", "tac", "sort", "uniq", "wc", "cut", "tr", "tee", "column", "nl", "fold",
                     "fmt", "rev", "less", "more", "sed", "awk", "gawk", "mawk"})
SETUP = frozenset({"cd", "pushd", "popd", "export", "set", "unset", "source", ".", "shopt", "ulimit", "umask", "alias",
                   "declare", "local", "readonly", "typeset", "trap", "hash", "read", "sleep", "wait", "break", "continue",
                   "pwd", "date", "dirname", "basename", "realpath", "readlink", "cygpath"})
REPORTERS = frozenset({"echo", "printf", ":", "exit"})
ALWAYS_SUCCEED = frozenset({"echo", "true", ":"})        # with no redirection, these end a line with status 0
_SETUP_THAT_FAILS = frozenset({"cd", "pushd", "popd", "read"})      # setup commands that fail often enough to count
# filters that read what they are given and do not fail on their own (sed, awk and tee can: a bad script, a file),
# and that every machine has (column is not on a minimal Linux image, where it would end with 127)
PURE_FILTERS = frozenset({"tail", "head", "cat", "wc", "sort", "uniq", "nl", "fold", "fmt"})
# first stages that only feed a pipeline: the work command is the stage after them
FEEDERS = frozenset({"echo", "printf", "cat", "yes"})
TESTS = frozenset({"[", "test", "[[ ]]", "(( ))", "true", "false", "command", "which", "type"})
WRAPPERS = frozenset({"sudo", "nohup", "env", "command", "exec", "builtin", "stdbuf", "nice", "ionice", "winpty",
                      "timeout", "xvfb-run", "setsid", "unbuffer", "caffeinate"})
SEEN = ("all", "some", "none", "background", "not_read")
WHY = ("background", "negated", "filter", "pipe", "fallback", "condition", "loop", "sequence")
NOT_READ = ("syntax", "empty", "status_used", "unsupported", "powershell", "no_command")
SHELL_TOOLS = ("Bash", "PowerShell")

_STAY_AT_COMMAND = frozenset({"if", "then", "else", "elif", "do", "while", "until", "{", "!", "time"})
_CLOSERS = frozenset({"then", "else", "elif", "fi", "do", "done", "esac", "}", "in"})
_WRAPPER_VALUE_FLAGS = frozenset({"-u", "-n", "-s", "-k", "-g", "-C"})
_NOT_PLAIN = frozenset({"exit", "exec", "trap", "return", "set", "shopt", "source", ".", "eval", "kill", "readonly",
                        "declare", "typeset", "local", "let"})
# arithmetic, or a ${...} that is more than a plain name: an error there can end the shell
_STOPS_THE_SHELL = re.compile(r"\$\[|\(\(|\(\)|\bfunction\b|\$\{(?![A-Za-z_][A-Za-z0-9_]*\})")
# outside quotes: a pattern (but not the test commands `[` and `[[`), or `=word` / `~name` where a word can start
# (after a blank, an operator, a redirection, or the `=` or `:` of an assignment)
_EXPANDS = re.compile(r"[*?]|\[(?!\[?(?:\s|$))|(?:^|[\s;&|(<>=:])(?:=[^\s;&|)]|~[A-Za-z_0-9+-])")
# parameters that are special in zsh: assigning to one fails there (`status` is read-only) or changes the shell
# (`path` is tied to PATH)
_ZSH_SPECIAL = frozenset({"status", "path", "cdpath", "fpath", "manpath", "mailpath", "module_path", "fignore", "argv",
                          "pipestatus", "signals", "prompt", "psvar", "watch", "histchars", "options", "commands",
                          "functions", "aliases", "parameters", "modules", "builtins", "dirstack", "history",
                          "nameddirs", "userdirs", "funcstack", "zsh_eval_context"})
_ZSH_ASSIGNS = re.compile(r"(?:^|[\s;&|(])(?:for\s+)?(?:" + "|".join(sorted(_ZSH_SPECIAL)) + r")(?:\+?=|\[|\s+in\b)")
_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\[[^\]]*\])?\+?=")
_SUBCOMMAND = re.compile(r"^[a-z][a-z0-9_-]{1,15}$")
_PYTHON = re.compile(r"python[0-9.]*|py|pythonw")
_PYTHON_FLAGS_WITH_VALUE = ("-X", "-W")
_WORD_BREAK = " \t\n;|&()<>"


def _names_function(word) -> bool:
    """``name()``: the head of a function definition (``args=()`` is an empty array, not one)."""
    return word.endswith("()") and len(word) > 2 and not _ASSIGN.match(word)


class NotRead(Exception):
    """The line cannot be parsed; ``reason`` is one of ``NOT_READ``."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


# ---------------------------------------------------------------- words and operators


class _Lexer:
    """Tokens of a shell line: ("w", word, at a command's start) and ("op", operator). Quotes, substitutions,
    here-documents and comments are skipped whole; a redirection and its target give no token."""

    def __init__(self, s):
        self.s, self.n = s, len(s)
        self.redirects = []                      # the number of tokens before each redirection or here-document
        self.uses_status = False                 # $? or PIPESTATUS read inside [[ ]] or (( ))
        self._arith_close = {}                   # where each bracket of an arithmetic scan closes

    # each skipper takes the index just past an opener and returns the index just past its closer

    def single(self, i):
        j = self.s.find("'", i)
        if j < 0:
            raise NotRead("syntax")
        return j + 1

    def _escaped_until(self, i, closer):
        s, n = self.s, self.n
        while i < n:
            if s[i] == "\\":
                i += 2
            elif s[i] == closer:
                return i + 1
            else:
                i += 1
        raise NotRead("syntax")

    def ansi(self, i):
        return self._escaped_until(i, "'")

    def backtick(self, i):
        return self._escaped_until(i, "`")

    def _dollar(self, i):
        """The index past the ``$(``, ``${`` or ``$'`` construct that starts at ``i`` (a ``$``), or None."""
        nxt = self.s[i + 1:i + 2]
        if nxt == "(":
            return self.paren(i + 2)
        if nxt == "{":
            return self.brace(i + 2)
        if nxt == "'":
            return self.ansi(i + 2)
        return None

    def double(self, i):
        s, n = self.s, self.n
        while i < n:
            c = s[i]
            if c == "\\":
                i += 2
            elif c == '"':
                return i + 1
            elif c == "`":
                i = self.backtick(i + 1)
            elif c == "$" and s[i + 1:i + 2] in ("(", "{"):
                i = self._dollar(i)
            else:
                i += 1
        raise NotRead("syntax")

    def brace(self, i):
        s, n = self.s, self.n
        while i < n:
            c = s[i]
            if c == "\\":
                i += 2
            elif c == "}":
                return i + 1
            elif c == "'":
                i = self.single(i + 1)
            elif c == '"':
                i = self.double(i + 1)
            elif c == "`":
                i = self.backtick(i + 1)
            elif c == "$" and s[i + 1:i + 2] in ("(", "{"):
                i = self._dollar(i)
            else:
                i += 1
        raise NotRead("syntax")

    def paren(self, i, arith=None):
        """Past the ``)`` that closes the ``(`` before ``i``: shell text, with its own quotes, here-documents and
        comments. Arithmetic (``$((`` or ``arith=True``) has neither here-documents nor comments."""
        s, n = self.s, self.n
        if arith is None:
            arith = s[i:i + 1] == "(" and s[i - 2:i] == "$("
        if arith and i in self._arith_close:
            return self._arith_close[i]
        depth, pending, opened = 1, [], [i]
        while i < n:
            c = s[i]
            if c == "\\":
                i += 2
            elif c == "'":
                i = self.single(i + 1)
            elif c == '"':
                i = self.double(i + 1)
            elif c == "`":
                i = self.backtick(i + 1)
            elif c == "$" and s[i + 1:i + 2] in ("(", "{", "'"):
                i = self._dollar(i)
            elif c == "(":
                depth += 1
                i += 1
                opened.append(i)
            elif c == ")":
                depth -= 1
                i += 1
                if arith:
                    self._arith_close[opened.pop()] = i
                if depth == 0:
                    return i
            elif c == "<" and not arith and s.startswith("<<", i) and not s.startswith("<<<", i):
                i, item = self.heredoc_start(i + 2)
                pending.append(item)
            elif c == "\n" and pending:
                i = self.heredoc_bodies(i + 1, pending)
                pending = []
            elif c == "#" and not arith and s[i - 1] in " \t\n;(|&":
                j = s.find("\n", i)
                i = n if j < 0 else j
            else:
                i += 1
        raise NotRead("syntax")

    def conditional(self, i):
        """Past the ``]]`` that closes a ``[[`` conditional (its ``&&``, ``||``, ``<`` and ``>`` are not operators)."""
        s, n = self.s, self.n
        while i < n:
            c = s[i]
            if c == "\\":
                i += 2
            elif c == "'":
                i = self.single(i + 1)
            elif c == '"':
                i = self.double(i + 1)
            elif c == "`":
                i = self.backtick(i + 1)
            elif c == "$" and s[i + 1:i + 2] in ("(", "{", "'"):
                i = self._dollar(i)
            elif s.startswith("]]", i) and s[i - 1] in " \t\n" and s[i + 2:i + 3] in ("", " ", "\t", "\n", ";", "&", "|", ")"):
                return i + 2
            else:
                i += 1
        raise NotRead("syntax")

    def heredoc_start(self, i):
        """``i`` is just past ``<<``. Returns (index past the delimiter word, (delimiter, strip leading tabs))."""
        s, n = self.s, self.n
        strip = s[i:i + 1] == "-"
        if strip:
            i += 1
        while i < n and s[i] in " \t":
            i += 1
        out = []
        while i < n and s[i] not in _WORD_BREAK:
            c = s[i]
            if c == "\\":
                out.append(s[i + 1:i + 2])
                i += 2
            elif c in "'\"":
                k = s.find(c, i + 1)
                if k < 0:
                    raise NotRead("syntax")
                out.append(s[i + 1:k])
                i = k + 1
            else:
                out.append(c)
                i += 1
        if not out:
            raise NotRead("syntax")
        return i, ("".join(out), strip)

    def heredoc_bodies(self, i, pending):
        """``i`` starts the line after the one that opened the here-documents; returns the index past the last
        delimiter line (the end of the text when a delimiter never comes, as a shell reads it)."""
        s, n = self.s, self.n
        for delim, strip in pending:
            while i < n:
                j = s.find("\n", i)
                line = (s[i:] if j < 0 else s[i:j]).rstrip("\r")
                i = n if j < 0 else j + 1
                if (line.lstrip("\t") if strip else line) == delim:
                    break
        return i

    def tokens(self):
        s, n = self.s, self.n
        out, word, pending = [], [], []
        state = {"at_cmd": True, "drop": False, "function": False}    # drop: the next word is a redirection's target

        def end_word():
            if not word:
                return
            text = "".join(word)
            del word[:]
            if state["drop"]:
                state["drop"] = False
                return
            at_cmd = state["at_cmd"]
            named = state["function"] or _names_function(text)       # a function's body starts a command
            state["function"] = at_cmd and text == "function"
            state["at_cmd"] = named or (at_cmd and (text in _STAY_AT_COMMAND or bool(_ASSIGN.match(text))))
            out.append(("w", text, at_cmd))

        def op(text):
            end_word()
            if state["drop"]:                                # `make > ; ls`, `make 2>` and a new line: no target
                raise NotRead("syntax")
            out.append(("op", text))
            state["at_cmd"] = True

        i = 0
        while i < n:
            c = s[i]
            if c in " \t":
                end_word()
                i += 1
            elif c == "\n":
                op("\n")
                i = self.heredoc_bodies(i + 1, pending) if pending else i + 1
                pending = []
            elif c == "\r":
                i += 1
            elif c == "\\":
                if s[i + 1:i + 2] == "\n":
                    i += 2
                elif s[i + 1:i + 3] == "\r\n":
                    i += 3
                else:
                    word.append(s[i:i + 2])
                    i += 2
            elif c == "'":
                j = self.single(i + 1)
                word.append(s[i:j])
                i = j
            elif c == '"':
                j = self.double(i + 1)
                word.append(s[i:j])
                i = j
            elif c == "`":
                j = self.backtick(i + 1)
                word.append(s[i:j])
                i = j
            elif c == "$":
                j = self._dollar(i)
                if j is None and s[i + 1:i + 2] == '"':
                    j = self.double(i + 2)
                if j is None:
                    j = i + 1
                word.append(s[i:j])
                i = j
            elif c == "#" and not word:
                j = s.find("\n", i)
                i = n if j < 0 else j
            elif (c == "[" and not word and state["at_cmd"] and s.startswith("[[", i)
                  and s[i + 2:i + 3] in (" ", "\t", "\n")):
                j = self.conditional(i + 2)
                self.uses_status = self.uses_status or bool(_STATUS_WORD.search(s[i:j]))
                i = j
                word.append("[[ ]]")
                end_word()
            elif c in "<>":
                if s[i + 1:i + 2] == "(":                    # <( ... ) or >( ... ): part of a word
                    j = self.paren(i + 2)
                    word.append(s[i:j])
                    i = j
                    continue
                if word and "".join(word).isdigit():        # the file descriptor of 2> or 0<
                    del word[:]
                else:
                    end_word()
                self.redirects.append(len(out))
                if s.startswith("<<<", i):
                    i += 3
                    state["drop"] = True
                elif s.startswith("<<", i):
                    i, item = self.heredoc_start(i + 2)
                    pending.append(item)
                else:
                    i += 1
                    while i < n:                             # the rest of the operator: >>, >&, >|, <>, ...
                        if s[i] in "<>&|":
                            i += 1
                        elif s.startswith("\\\n", i):        # a line continuation inside it: 2>\ then &1
                            i += 2
                        elif s.startswith("\\\r\n", i):
                            i += 3
                        else:
                            break
                    state["drop"] = True
            elif c == "&":
                if s[i + 1:i + 2] == "&":
                    op("&&")
                    i += 2
                elif s[i + 1:i + 2] == ">":                  # &> file, &>> file
                    end_word()
                    self.redirects.append(len(out))
                    i += 2
                    if s[i:i + 1] == ">":
                        i += 1
                    state["drop"] = True
                else:
                    op("&")
                    i += 1
            elif c == "|":
                if s[i + 1:i + 2] == "|":
                    op("||")
                    i += 2
                else:
                    op("|")
                    i += 2 if s[i + 1:i + 2] == "&" else 1
            elif c == ";":
                if s[i + 1:i + 2] == "&" or s[i + 1:i + 3] == ";&":      # ;& ;;& run the next branch too
                    raise NotRead("unsupported")
                if s[i + 1:i + 2] == ";":                    # ;; ends a case branch
                    op(";;")
                    i += 2
                else:
                    op(";")
                    i += 1
            elif c == "(":
                if word:
                    text = "".join(word)
                    if text.endswith("=") or text[-1] in "!@?*+":      # an array value or an extended glob
                        j = self.paren(i + 1)
                        word.append(s[i:j])
                        i = j
                    elif s[i + 1:i + 2] == ")":                        # name() { ...; }
                        word.append("()")
                        i += 2
                        end_word()
                    else:
                        raise NotRead("syntax")
                elif s[i + 1:i + 2] == "(" and (out and out[-1][:2] == ("w", "for")
                                                or (state["at_cmd"] and s[self.paren(i + 2, arith=True):][:1] == ")")):
                    j = self.paren(i + 2, arith=True) + 1              # (( arithmetic )): the two close together
                    self.uses_status = self.uses_status or bool(_STATUS_WORD.search(s[i:j]))
                    i = j
                    word.append("(( ))")
                    end_word()
                else:
                    op("(")
                    i += 1
            elif c == ")":
                op(")")
                i += 1
            else:
                word.append(c)
                i += 1
        end_word()
        if state["drop"]:                                    # the line ends at a redirection: `make >`
            raise NotRead("syntax")
        return out


# ---------------------------------------------------------------- the grammar


class _Parser:
    """A shell line as a tree. A list is ``[and_or, ...]``; an and-or list ``{"pipes", "ops", "background"}``; a
    pipeline ``{"stages", "negated"}``; a stage one of ``simple`` (``words``), ``subshell`` / ``group`` (``body``),
    ``if`` (``conds``, ``bodies``), ``loop`` (``conds``, ``body``), ``case`` (``bodies``), ``funcdef`` (``body``, a
    stage)."""

    def __init__(self, tokens, redirects=()):
        self.t, self.i, self.redirects = tokens, 0, redirects
        self.uses_status = False                 # $? as the word a `case` chooses by

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def is_op(self, *ops):
        tok = self.peek()
        return tok is not None and tok[0] == "op" and tok[1] in ops

    def is_kw(self, *words):
        tok = self.peek()
        return tok is not None and tok[0] == "w" and tok[2] and tok[1] in words

    def expect_kw(self, word):
        if not self.is_kw(word):
            raise NotRead("syntax")
        self.i += 1

    def skip_newlines(self):
        while self.is_op("\n"):
            self.i += 1

    def parse_list(self, stop_kw=(), stop_op=()):
        lists = []
        while True:
            self.skip_newlines()
            if self.is_op(";"):                              # `; make`, `make; ; ls`, `then ; fi`: a `;` ends a
                if self.i not in self.redirects:             # command, and bash refuses one that ends nothing
                    raise NotRead("syntax")
                self.i += 1                                  # `> out; make`: a redirection alone is a command to
                continue                                     # bash (it gave no token here), and the `;` ends it
            if self.peek() is None or self.is_kw(*stop_kw) or self.is_op(*stop_op):
                return lists
            and_or = self.parse_and_or()
            if self.is_op("&"):
                self.i += 1
                and_or["background"] = True
                if self.is_op(";"):                          # `a &; b` is not a line a shell runs
                    raise NotRead("syntax")
            elif self.is_op(";"):
                self.i += 1
            elif not (self.peek() is None or self.is_op("\n") or self.is_kw(*stop_kw) or self.is_op(*stop_op)):
                raise NotRead("syntax")
            lists.append(and_or)

    def parse_and_or(self):
        pipes, ops = [self.parse_pipeline()], [None]
        while self.is_op("&&", "||"):
            ops.append(self.t[self.i][1])
            self.i += 1
            self.skip_newlines()
            pipes.append(self.parse_pipeline())
        return {"pipes": pipes, "ops": ops, "background": False}

    def parse_pipeline(self):
        negated = False
        while self.is_kw("!", "time"):
            negated ^= self.t[self.i][1] == "!"
            self.i += 1
            if self.t[self.i - 1][1] == "time" and self.peek() is not None and self.peek()[:2] == ("w", "-p"):
                self.i += 1
        stages = [self.parse_command()]
        while self.is_op("|"):
            self.i += 1
            self.skip_newlines()
            stages.append(self.parse_command())
        return {"stages": stages, "negated": negated}

    def parse_command(self):
        tok = self.peek()
        if tok is None:
            raise NotRead("syntax")
        if tok[0] == "op":
            if tok[1] != "(":
                raise NotRead("syntax")
            self.i += 1
            body = self.parse_list(stop_op=(")",))
            if not self.is_op(")") or not body:
                raise NotRead("syntax")
            self.i += 1
            return {"kind": "subshell", "body": body}
        text = tok[1]
        if tok[2]:
            if text == "{":
                self.i += 1
                body = self.some(self.parse_list(stop_kw=("}",)))
                self.expect_kw("}")
                return {"kind": "group", "body": body}
            if text == "if":
                return self.parse_if()
            if text in ("while", "until"):
                self.i += 1
                cond = self.some(self.parse_list(stop_kw=("do",)))
                return {"kind": "loop", "conds": [cond], "body": self.parse_do()}
            if text in ("for", "select"):
                self.i += 1
                while self.peek() is not None and self.peek()[0] == "w" and not self.is_kw("do"):
                    self.i += 1
                return {"kind": "loop", "conds": [], "body": self.parse_do()}
            if text == "case":
                return self.parse_case()
            if text == "function":
                self.i += 1
                if self.peek() is None or self.peek()[0] != "w":
                    raise NotRead("syntax")
                self.i += 1
                if self.is_op("("):
                    self.i += 1
                    if not self.is_op(")"):
                        raise NotRead("syntax")
                    self.i += 1
                return self.parse_funcdef()
            if text == "coproc":
                raise NotRead("unsupported")
            if text in _CLOSERS or text == "!":              # a `!` stands only at the start of a pipeline
                raise NotRead("syntax")
            if _names_function(text):
                self.i += 1
                return self.parse_funcdef()
        words, start = [], self.i
        while self.peek() is not None and self.peek()[0] == "w":
            words.append(self.t[self.i][1])
            self.i += 1
        if len(words) == 1 and self.is_op("(") and self.i + 1 < len(self.t) and self.t[self.i + 1] == ("op", ")"):
            self.i += 2                                      # name () { ...; }
            return self.parse_funcdef()
        at = bisect.bisect_left(self.redirects, start)       # the redirections stand in order
        return {"kind": "simple", "words": words,
                "redirected": at < len(self.redirects) and self.redirects[at] <= self.i}

    def parse_funcdef(self):
        self.skip_newlines()
        return {"kind": "funcdef", "body": self.parse_command()}     # the body is parsed, never followed

    def parse_do(self):
        while self.is_op(";", "\n"):
            self.i += 1
        self.expect_kw("do")
        body = self.some(self.parse_list(stop_kw=("done",)))
        self.expect_kw("done")
        return body

    @staticmethod
    def some(lists):
        """A list that must hold a command (`{ }`, `then fi` and `do done` are not lines a shell runs)."""
        if not lists:
            raise NotRead("syntax")
        return lists

    def parse_if(self):
        self.i += 1
        conds, bodies = [self.some(self.parse_list(stop_kw=("then",)))], []
        self.expect_kw("then")
        bodies.append(self.some(self.parse_list(stop_kw=("elif", "else", "fi"))))
        while self.is_kw("elif"):
            self.i += 1
            conds.append(self.some(self.parse_list(stop_kw=("then",))))
            self.expect_kw("then")
            bodies.append(self.some(self.parse_list(stop_kw=("elif", "else", "fi"))))
        if self.is_kw("else"):
            self.i += 1
            bodies.append(self.some(self.parse_list(stop_kw=("fi",))))
        self.expect_kw("fi")
        return {"kind": "if", "conds": conds, "bodies": bodies}

    def parse_case(self):
        self.i += 1
        while self.peek() is not None and self.peek()[:2] != ("w", "in"):
            if self.peek()[0] != "w":
                raise NotRead("syntax")
            self.uses_status = self.uses_status or bool(_STATUS_WORD.search(self.peek()[1]))
            self.i += 1
        if self.peek() is None:
            raise NotRead("syntax")
        self.i += 1
        bodies = []
        while True:
            self.skip_newlines()
            tok = self.peek()
            if tok is None:
                raise NotRead("syntax")
            if tok[:2] == ("w", "esac"):
                self.i += 1
                return {"kind": "case", "bodies": bodies}
            if self.is_op("("):
                self.i += 1
            while not self.is_op(")"):                       # the pattern: words and |
                if self.peek() is None or not (self.peek()[0] == "w" or self.is_op("|")):
                    raise NotRead("syntax")
                self.i += 1
            self.i += 1
            bodies.append(self.parse_list(stop_kw=("esac",), stop_op=(";;",)))
            if self.is_op(";;"):
                self.i += 1


def parse(command) -> list:
    """The tree of a shell line (see ``_Parser``). Raises ``NotRead``."""
    return _parse(command)[0]


def _parse(command, *, allow_redirects=True) -> tuple:
    """(the tree, whether a saved exit status is read inside ``[[ ]]``, ``(( ))`` or a ``case`` word)."""
    lexer = _Lexer(command)
    tokens = lexer.tokens()
    if not allow_redirects and lexer.redirects:
        raise NotRead("unsupported")
    parser = _Parser(tokens, lexer.redirects)
    lists = parser.parse_list()
    if parser.peek() is not None:
        raise NotRead("syntax")
    return lists, lexer.uses_status or parser.uses_status


# ---------------------------------------------------------------- programs


def _plain(word) -> str:
    """A word without its quote characters (rough: enough to name a program or a flag)."""
    return word.replace('"', "").replace("'", "")


def _basename(word) -> str:
    name = re.split(r"[\\/]", _plain(word))[-1].lower()
    return name[:-4] if name.endswith(".exe") else name


def program_of(words) -> tuple:
    """(program, subcommand) of one command's words: assignments and ``WRAPPERS`` (sudo, env, timeout N, ...) are
    stepped over, the program is its file name in lower case without ``.exe``, and the subcommand is the first
    argument when it looks like one (``git status``, ``npm run``); for python, ``-m name``, ``-c``, ``-`` or ``(a
    script)``. A command of assignments only has no program."""
    w = list(words)
    i = 0
    while i < len(w):
        name = _basename(w[i])
        if _ASSIGN.match(w[i]):
            i += 1
        elif name == "command" and i + 1 < len(w) and _plain(w[i + 1]) in ("-v", "-V"):
            return "command", ""
        elif name in WRAPPERS:
            i += 1
            while i < len(w) and (_plain(w[i]).startswith("-") or _ASSIGN.match(w[i])):
                i += 2 if _plain(w[i]) in _WRAPPER_VALUE_FLAGS else 1
            if name == "timeout":
                i += 1
        else:
            break
    if i >= len(w):
        return "", ""
    prog, rest = _basename(w[i]), [_plain(x) for x in w[i + 1:]]
    sub = ""
    if _PYTHON.fullmatch(prog):
        prog = "python"
        j = 0
        while j < len(rest) and rest[j].startswith("-") and rest[j] not in ("-m", "-c", "-"):
            j += 2 if rest[j] in _PYTHON_FLAGS_WITH_VALUE else 1
        rest = rest[j:]
        if rest[:1] == ["-m"] and len(rest) > 1:
            sub = "-m " + _basename(rest[1])
        elif rest[:1] == ["-c"]:
            sub = "-c"
        elif rest[:1] == ["-"]:
            sub = "-"
        elif rest:
            sub = "(a script)"
    elif rest and _SUBCOMMAND.match(rest[0]):
        sub = rest[0]
    return prog, sub


def _role(prog) -> str:
    if prog in SETUP or not prog:
        return "setup"
    if prog in REPORTERS:
        return "reporter"
    if prog in TESTS:
        return "test"
    return "work"


# ---------------------------------------------------------------- which failures reach the exit status

_PASSES_STATUS_ON = ([], ["$?"], ["${?}"])       # the arguments of an `exit` that keeps the status it finds
_READONLY = frozenset({"SHELLOPTS", "BASHOPTS", "BASH_VERSINFO", "EUID", "UID", "PPID"})
# what each pure filter may be given and still not fail on its own: options that take no file and no pattern
_FOLD_WIDTH = r"(?=[0-9]{1,6}$)0*[1-9][0-9]*"            # GNU fold refuses zero, including all-zero spellings
_LEGACY_COUNT = r"-[0-9]{1,9}"                            # head and tail accept this form as a standalone option
_FILTER_OPTIONS = {"tail": r"-[nc]\+?[0-9]{1,9}", "head": r"-[nc][0-9]{1,9}",
                   "wc": r"-[lwcmL]+",
                   "sort": r"-[bdfghMnRrVu]+", "uniq": r"-[cdiu]+", "cat": r"-[nbs]+", "nl": None,
                   "fold": rf"-s|-w{_FOLD_WIDTH}", "fmt": None}
_FILTER_VALUES = {"tail": ("-n", "-c"), "head": ("-n", "-c"), "fold": ("-w",)}     # options followed by a number
_SORT_ORDERS = frozenset("ghMnRV")                        # GNU sort refuses two distinct ordering modes
_SORT_DICTIONARY_CONFLICTS = frozenset("ghMn")            # GNU sort also refuses -d with any of these modes
_STATUS_WORD = re.compile(r"\$\?|\$\{\?\}|PIPESTATUS|pipestatus")
_HIDDEN = {name: (False, name) for name in WHY}
_REACHES = (True, None)


def _set_flags(words, flags):
    """Apply one ``set`` command's options to ``flags`` (errexit, pipefail)."""
    args = [_plain(w) for w in words[1:]]
    k = 0
    while k < len(args):
        a = args[k]
        if a in ("--", "-"):                     # what follows are positional parameters, not options
            break
        if a in ("-o", "+o") and k + 1 < len(args):
            if args[k + 1] in flags:
                flags[args[k + 1]] = a == "-o"
            k += 2
            continue
        if len(a) > 1 and a[0] in "-+" and a[1:].isalpha():
            if "e" in a[1:]:
                flags["errexit"] = a[0] == "-"
            if "o" in a[1:] and k + 1 < len(args):
                if args[k + 1] in flags:
                    flags[args[k + 1]] = a[0] == "-"
                k += 1
        k += 1


def _only_simple(pipe, name=None):
    """The words of a pipeline that is one simple command (named ``name`` when given), else None."""
    if len(pipe["stages"]) != 1 or pipe["stages"][0]["kind"] != "simple" or pipe["negated"]:
        return None
    words = pipe["stages"][0]["words"]
    return words if name is None or program_of(words)[0] == name else None


def is_standalone_command(command) -> bool:
    """Whether one simple command supplies the line's status, with no redirection that can fail first."""
    try:
        lists, _ = _parse(command, allow_redirects=False)
    except (NotRead, RecursionError, IndexError):
        return False
    return (len(lists) == 1 and not lists[0]["background"] and len(lists[0]["pipes"]) == 1
            and _only_simple(lists[0]["pipes"][0]) is not None)


def _describe(words) -> tuple:
    """(program, subcommand, role) of one simple command; a command of assignments only is setup."""
    prog, sub = program_of(words)
    return (prog, sub, _role(prog)) if prog else ("", "", "setup")


def _last_substitution(word):
    """The text inside the last ``$( ... )`` of a word (not inside single quotes, not ``$(( ... ))``), or None."""
    lexer, n, i, double, last = _Lexer(word), len(word), 0, False, None
    while i < n:
        c = word[i]
        if c == "\\":
            i += 2
        elif c == "'" and not double:
            i = lexer.single(i + 1)
        elif c == '"':
            double = not double
            i += 1
        elif word.startswith("$(", i):
            j = lexer.paren(i + 2)
            if not (word.startswith("$((", i) and word[j - 2:j] == "))"):
                last = word[i + 2:j - 1]
            i = j
        else:
            i += 1
    return last


def _substituted(words):
    """The tree of the command line whose status a command of assignments only takes: what stands inside its last
    ``$( ... )`` (``out=$(make 2>&1 | tail -20)`` reports ``tail``'s; ``x=$(make) y=1`` reports ``make``'s). None
    for any other command, for assignments with no substitution, and for a substitution this reader cannot parse."""
    if not words or program_of(words)[0]:
        return None
    try:
        for word in reversed(words):
            inner = _last_substitution(word)
            if inner is not None:
                return parse(inner) or None
        return None
    except NotRead:
        return None


def _is_test(pipe) -> bool:
    """Whether a pipeline is one test (``[ -d x ]``, ``test -f y``, ``command -v z``): its failure is an answer."""
    words = _only_simple(pipe)
    return words is not None and _describe(words)[2] == "test"


def _exit_args(lst):
    """The arguments of an and-or list that is one plain ``exit``, else None."""
    if len(lst["pipes"]) != 1 or lst["background"]:
        return None
    words = _only_simple(lst["pipes"][0], "exit")
    return None if words is None else [_plain(w) for w in words[1:]]


def _ending_exit(lst):
    """(arguments, whether other commands run before it) of an and-or list that is a plain ``exit`` or reaches one
    through ``&&`` alone (``echo failed && exit 1``), else None."""
    if lst["background"] or any(op != "&&" for op in lst["ops"][1:]):
        return None
    words = _only_simple(lst["pipes"][-1], "exit")
    return None if words is None else ([_plain(w) for w in words[1:]], len(lst["pipes"]) > 1)


def _is_number(text) -> bool:
    return text.isascii() and text.lstrip("-").isdigit() and len(text.lstrip("-")) < 12


def _consequence(lists, entry_fails=True) -> str:
    """What a list does when it runs because something failed: ``exit`` (it ends the shell with a failure),
    ``false`` (it ends failing itself), ``negated`` (it ends failing through a ``!``, which ``set -e`` does not act
    on: ``|| ! true``) or ``other`` (it is taken to succeed, which swallows the failure).

    ``exit`` with no number, or ``exit $?``, keeps the status of what ran before it: the failure itself only when
    nothing in the list ran first (``|| exit``, but not ``|| { echo failed; exit; }``, which ends with echo's 0)
    and the list was entered with a failing status (``entry_fails``: not so in the ``then`` branch of ``if !
    cmd``, where the test just succeeded). ``exit 256`` is ``exit 0``. A group is read by its own list; a subshell
    that ends the same way only fails."""
    for j, lst in enumerate(lists):
        ending = _ending_exit(lst)
        if ending is None:
            continue
        args, after_others = ending
        if args in _PASSES_STATUS_ON:
            return "exit" if entry_fails and j == 0 and not after_others else "other"
        return "other" if len(args) == 1 and _is_number(args[0]) and int(args[0]) % 256 == 0 else "exit"
    if not lists or lists[-1]["background"] or len(lists[-1]["pipes"]) != 1:
        return "other"
    pipe = lists[-1]["pipes"][0]
    if len(pipe["stages"]) != 1:
        return "other"
    stage = pipe["stages"][0]
    if stage["kind"] == "simple":
        prog = program_of(stage["words"])[0]
        if pipe["negated"]:
            return "negated" if prog in ALWAYS_SUCCEED else "other"
        return "false" if prog == "false" else "other"
    if pipe["negated"]:
        return "other"
    alone = entry_fails and len(lists) == 1                  # nothing ran before it in this list
    if stage["kind"] == "group":
        return _consequence(stage["body"], alone)
    if stage["kind"] == "subshell":
        return "other" if _consequence(stage["body"], alone) == "other" else "false"
    return "other"


def _fallback_kind(pipe) -> str:
    """What the right side of ``||`` does with a failure (``_consequence`` of that one pipeline)."""
    return _consequence([{"pipes": [pipe], "ops": [None], "background": False}])


def _survival(lst) -> list:
    """For each pipeline of an and-or list, (verdict, at): whether its failure is still a failure when the list
    ends (``"exit"`` when a fallback ends the shell with it, else True or False), and the index of the pipeline that
    is failing then (its own, or the last ``|| false`` that ran). One pass from the right."""
    pipes, ops = lst["pipes"], lst["ops"]
    out, nearest, kind = [None] * len(pipes), None, None     # nearest: the first || to the right, and what it does
    for i in range(len(pipes) - 1, -1, -1):
        if nearest is None:
            out[i] = (True, i)
        else:
            if kind == "exit":
                out[i] = ("exit", nearest)
            elif kind == "false":
                out[i] = out[nearest]
            elif kind == "negated":                          # failing, but not a failure `set -e` acts on
                verdict, at = out[nearest]
                out[i] = (verdict, -1 if at == nearest else at)
            else:
                out[i] = (False, nearest)
        if ops[i] == "||":
            nearest, kind = i, _fallback_kind(pipes[i])
    return out


def _test_tail(cond, k, n_conds, bodies, child):
    """What becomes of a failure of the command an ``if`` tests. The branch that runs then decides: the ``else``
    branch (the ``then`` branch of ``if ! cmd``). ``if ! make; then echo failed; exit 1; fi`` passes it on."""
    negated = bool(cond) and len(cond[-1]["pipes"]) == 1 and cond[-1]["pipes"][0]["negated"]
    if negated:
        branch = bodies[k]
    elif k == n_conds - 1 and len(bodies) > n_conds:
        branch = bodies[-1]
    else:
        return _HIDDEN["condition"]
    kind = _consequence(branch, entry_fails=not negated)
    if kind == "exit" or (kind == "false" and child["flags"]["errexit"] and child["live"]):
        passed_on = child["abort"]                           # `set -e` acts on the branch's failing command
    elif kind in ("false", "negated"):
        passed_on = child["tail"]
    else:
        return _HIDDEN["condition"]
    return passed_on if passed_on[0] else _HIDDEN["condition"]


def _visit(lists, env, out):
    """Append to ``out`` one dict per simple command of ``lists``.

    ``env``: ``tail`` is what becomes of a failure that is this list's own status, ``abort`` what becomes of one
    that ends the shell this list runs in (``set -e``, ``|| exit N``); each is (reaches the call's status, the
    reason when it does not). ``flags`` holds errexit and pipefail; ``live`` is False where ``set -e`` is ignored
    (a test, a ``!`` pipeline, any member of an && || list but the last); ``test`` marks the list an ``if``,
    ``while`` or ``until`` tests."""
    passes = False
    for j, lst in enumerate(lists):                          # nothing runs after a plain `exit`
        args = _exit_args(lst)
        if args is not None:
            passes = args in _PASSES_STATUS_ON               # `exit` or `exit $?`: the status of the list before it
            lists = lists[:j] if passes else lists[:j + 1]
            break
    flags, last = env["flags"], len(lists) - 1
    for j, lst in enumerate(lists):
        n_pipes = len(lst["pipes"])
        survival = _survival(lst)
        tested = False                                       # a test stands in the run of && that leads here
        for i, pipe in enumerate(lst["pipes"]):
            if i and lst["ops"][i] == "||":
                reached, tested = tested, tested and _is_test(pipe)
                if not reached:
                    continue                                 # a fallback: not reached when everything succeeds
            else:                                            # `[ -d x ] || make`, `[ -d x ] && echo yes || make`:
                tested = tested or _is_test(pipe)            # after a test, || leads to the work, not to a fallback
            survives, at = survival[i]
            errexit = flags["errexit"] and env["live"] and at == n_pipes - 1
            # `status`: what becomes of this pipeline's failure by its exit status alone. `ctx`: the same with
            # `set -e`, which ends the shell at a failing simple command or pipeline. `set -e` does not end the shell
            # for a failure that a group, an if or a loop only passes on, so their bodies get `status`; a subshell
            # and a stage of a pipeline run in a shell of their own, whose failure counts like any pipeline's.
            if lst["background"]:
                status = ctx = _HIDDEN["background"]
            elif pipe["negated"]:
                status = ctx = env["tail"] if env.get("test") else _HIDDEN["negated"]
            elif survives == "exit":
                status = ctx = env["abort"]
            elif not survives:
                status = ctx = _HIDDEN["fallback"]
            else:
                status = (env["abort"] if passes else env["tail"]) if j == last else _HIDDEN["sequence"]
                ctx = env["abort"] if errexit and env["abort"][0] and not status[0] else status
            stages = pipe["stages"]
            owner = program_of(stages[-1]["words"])[0] if stages[-1]["kind"] == "simple" else ""
            own_shell = len(stages) > 1 or lst["background"]         # each stage then runs in a shell of its own
            fed = True                                               # every stage so far only feeds the next
            for t, stage in enumerate(stages):
                s_ctx, s_status = ctx, status
                if t < len(stages) - 1 and not flags["pipefail"] and ctx[1] not in ("background", "negated"):
                    s_ctx = s_status = _HIDDEN["filter" if owner in FILTERS else "pipe"]
                kind = stage["kind"]
                inner = _substituted(stage["words"]) if kind == "simple" else None
                if inner is not None:                        # a shell of its own: `set -e` is not inherited, but
                    fed = False                              # one written inside it (`x=$(set -e; a; b)`) acts there
                    _visit(inner, {"tail": s_ctx, "abort": s_ctx, "live": True,
                                   "flags": {"errexit": False, "pipefail": flags["pipefail"]}}, out)
                    continue
                if kind == "simple":
                    prog, sub, role = _describe(stage["words"])
                    feeds = prog in FEEDERS and t < len(stages) - 1  # echo x | ..., cat f | ...: the work is after it
                    if t and not fed:
                        role = "downstream"
                    elif feeds:
                        role = "reporter"
                    fed = fed and feeds
                    out.append({"program": prog, "subcommand": sub, "role": role, "seen": s_ctx[0], "why": s_ctx[1]})
                    if prog == "set" and not own_shell:
                        _set_flags(stage["words"], flags)
                    continue
                fed = False
                if kind == "funcdef":
                    continue
                apart = own_shell or kind == "subshell"              # the body runs in a shell of its own
                # at != i: a later `|| false` is what fails under `set -e`, so the body's failure is not just passed on
                child = {"tail": s_ctx if apart or at != i else s_status,
                         "abort": s_ctx if apart else env["abort"], "flags": dict(flags) if apart else flags,
                         "live": env["live"] and i == n_pipes - 1 and not pipe["negated"]}
                if kind in ("subshell", "group"):
                    _visit(stage["body"], child, out)
                elif kind == "if":
                    conds, bodies = stage["conds"], stage["bodies"]
                    for k, cond in enumerate(conds):
                        tail = _test_tail(cond, k, len(conds), bodies, child)
                        _visit(cond, dict(child, tail=tail, live=False, test=True), out)
                    for body in bodies:
                        _visit(body, child, out)
                elif kind == "loop":
                    for cond in stage["conds"]:
                        _visit(cond, dict(child, tail=_HIDDEN["condition"], live=False, test=True), out)
                    _visit(stage["body"], dict(child, tail=_HIDDEN["loop"]), out)
                elif kind == "case":
                    for body in stage["bodies"]:
                        _visit(body, child, out)


def _simple_commands(lists):
    """The words of every simple command of a tree, at any depth: fallbacks, tests, bodies and function bodies."""
    for lst in lists:
        for pipe in lst["pipes"]:
            for stage in pipe["stages"]:
                yield from _stage_commands(stage)


def _stage_commands(stage):
    kind = stage["kind"]
    if kind == "simple":
        yield stage["words"]
    elif kind == "funcdef":
        yield from _stage_commands(stage["body"])
    else:
        for part in stage.get("conds", []) + stage.get("bodies", []) + ([stage["body"]] if "body" in stage else []):
            yield from _simple_commands(part)


def uses_status(lists) -> bool:
    """Whether a line carries an exit status somewhere this reader does not follow: ``$?`` or ``PIPESTATUS`` in a
    command other than ``echo`` or ``printf`` (``rc=$?``, ``[ $? -eq 0 ]``, ``exit ${PIPESTATUS[0]}``), ``exit``
    with a variable (``exit $rc``), or ``wait`` with a job to wait for (``wait $!`` reports that job's status).
    Such a line is not read: what its exit status is depends on what the variable holds."""
    for words in _simple_commands(lists):
        prog = program_of(words)[0]
        args = [_plain(w) for w in words[1:]]
        if prog == "exit":
            if args not in _PASSES_STATUS_ON and not (len(args) == 1 and _is_number(args[0])):
                return True
        elif prog == "wait":
            if args:
                return True
        elif prog not in ("echo", "printf") and any(_STATUS_WORD.search(w) for w in words):
            return True
    return False


def _bare(word) -> str:
    """A word without quotes, backslashes or a leading ``$`` (of ``$'...'``): what the shell would run."""
    return re.sub(r"""[\\'"]|^\$""", "", word)


def _unquoted(command) -> str:
    """The text of a line outside its quotes, where a shell expands patterns: single-quoted and ``$'...'`` spans
    and escaped characters are dropped, a double-quoted span is dropped unless it holds a command substitution (the
    command inside it is still expanded), and so are the special parameters (``$?``, ``$*``, ``$#``, ``$@``)."""
    lex, out, i, n = _Lexer(command), [], 0, len(command)
    while i < n:
        c, nxt = command[i], command[i + 1:i + 2]
        if c == "\\":
            i += 2
        elif c == "'":
            i = lex.single(i + 1)
        elif c == "$" and nxt == "'":
            i = lex.ansi(i + 2)
        elif c == '"':
            j = lex.double(i + 1)
            if "$(" in command[i:j] or "`" in command[i:j]:
                out.append(command[i:j])
            i = j
        elif c == "$" and nxt and nxt in "?*#@$!-":
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def plain_line(command, lists) -> bool:
    """Whether nothing on a line can end the shell early or change its options: no word ``exit``, ``exec``,
    ``trap``, ``return``, ``set``, ``shopt``, ``source``, ``eval`` or ``kill`` in any command (as its program or as
    an argument: this errs on the side of leaving a line out), no assignment to a read-only shell variable, no
    expansion that can stop the shell (arithmetic, or any ``${...}`` that is more than a plain name), no
    here-document, and none of the shapes at which zsh gives an error of its own where bash goes on: outside
    quotes, a pattern (``*``, ``?``, ``[a-z]``: an error in zsh when nothing matches), a word that starts with
    ``=`` (``[ a == b ]``, ``echo ===``, ``pip install x>=1.2``) or ``~name``; and an assignment to a parameter
    that is special in zsh (``status=...``, ``path=...``). The list holds the shapes found so far, not every one
    zsh has. Only such lines are used to test the shell's options."""
    if _STOPS_THE_SHELL.search(command) or "<<" in command:
        return False
    try:
        bare = _unquoted(command)
    except NotRead:                                          # a quote left open in a comment: leave the line out
        return False
    if _EXPANDS.search(bare) or _ZSH_ASSIGNS.search(bare):
        return False
    for words in _simple_commands(lists):
        named = False                                        # the command's own word has been passed
        for word in words:
            if _basename(_bare(word)) in _NOT_PLAIN:
                return False
            assigned = _ASSIGN.match(word)
            if assigned and (assigned.group(1) or re.split(r"[+=]", word, maxsplit=1)[0] in _READONLY):
                return False                                 # an array subscript, or a read-only shell variable
            if not assigned and not named:
                named = True
                if "$" in word or "`" in word:               # a command named by an expansion
                    return False
    return True


def always_zero(lists, command="") -> bool:
    """Whether a parsed line has the shape that ends with status 0 whatever its commands do, in a shell that
    starts with default options: its last list is ``echo``, ``true`` or ``:`` alone (written as that bare word: no
    path, no wrapper, no assignment before it), after at least one other list (``make; echo done``), and the line
    is a ``plain_line``. A last command with a redirection is left out (a file that cannot be opened fails it), and
    so is a last list sent to the background. A line that ends in a fallback (``make || true``) also ends with 0,
    but under every option, so it tests nothing and is left out. ``read_command`` sets its ``always_zero`` field
    only when, besides, ``set -e`` could show on the line, alone or together with ``pipefail``: with both on, the
    failure of some work command (not one of the check's filters), test, ``cd``, ``pushd``, ``popd`` or ``read``
    before the last command would end the line (not ``true; echo done``, ``sleep 1; echo done``, ``make || true;
    echo done`` or ``make & echo done``; ``make | tail; echo done`` is counted, and shows only with both options
    on)."""
    if len(lists) < 2 or lists[-1]["background"] or len(lists[-1]["pipes"]) != 1 or not plain_line(command, lists):
        return False
    pipe = lists[-1]["pipes"][0]
    words = _only_simple(pipe)
    return words is not None and not pipe["stages"][0].get("redirected") and _bare(words[0]) in ALWAYS_SUCCEED


def filter_status(lists, command="") -> bool:
    """Whether a parsed line has the shape whose exit status is a filter's, in a shell that starts with default
    options: its last list is one pipeline of two stages or more, every stage after the first is one of
    ``PURE_FILTERS`` written as that bare word, with options and numbers only (no file to read, no pattern, no
    variable) and no redirection (``make 2>&1 | tail -5``, ``cd x; make | sort | head``), and the line is a
    ``plain_line``. Such a line ends with the filter's status, 0, unless the shell runs with ``pipefail`` (or with
    ``set -e``, when a list before the last fails). ``read_command`` sets its ``filter_status`` field only when,
    besides, ``pipefail`` could show on the line: a work command, a test, ``cd``, ``pushd``, ``popd`` or ``read``
    that is not itself one of these filters feeds them. A feeder does not count (``echo x | sort | uniq -c``; nor
    ``cat f | head``, though ``cat`` can fail on a missing file)."""
    if not lists or lists[-1]["background"] or len(lists[-1]["pipes"]) != 1 or not plain_line(command, lists):
        return False
    pipe = lists[-1]["pipes"][0]
    stages = pipe["stages"]
    if len(stages) < 2 or pipe["negated"]:
        return False
    return all(st["kind"] == "simple" and not st.get("redirected") and _pure_filter(st["words"]) for st in stages[1:])


def _pure_filter(words) -> bool:
    """One of ``PURE_FILTERS`` as a bare word, given only options that cannot make it fail: no file to read, no
    pattern, no variable (``tail -5``, ``head -n 20``, ``sort -u``, ``wc -l``; not ``head 20``, ``sort -k2``)."""
    name = words[0]
    if name not in PURE_FILTERS:
        return False
    args, k = words[1:], 0
    if name in ("head", "tail") and len(args) == 1 and re.fullmatch(_LEGACY_COUNT, args[0]):
        return True
    if name == "sort":
        flags = set("".join(args))
        if len(_SORT_ORDERS & flags) > 1 or ("d" in flags and _SORT_DICTIONARY_CONFLICTS & flags):
            return False
    while k < len(args):
        if args[k] in _FILTER_VALUES.get(name, ()) and k + 1 < len(args):
            value = args[k + 1]
            pattern = rf"\+?{_FOLD_WIDTH}" if name == "fold" else r"\+?[0-9]{1,9}"
            if not re.fullmatch(pattern, value):
                return False
            k += 2
            continue
        if not _FILTER_OPTIONS[name] or not re.fullmatch(_FILTER_OPTIONS[name], args[k]):
            return False
        k += 1
    return True


def _read(command, errexit, pipefail):
    lists, in_test = _parse(command)
    if in_test or uses_status(lists):
        raise NotRead("status_used")
    def visit(errexit, pipefail):
        out = []
        _visit(lists, {"tail": _REACHES, "abort": _REACHES, "live": True,
                       "flags": {"errexit": bool(errexit), "pipefail": bool(pipefail)}}, out)
        return out

    def shows(errexit, pipefail):
        """Whether the option would show on this line: some command that can fail is seen with it on and is not
        without it. A work command or a test can fail, and so can ``cd``, ``pushd``, ``popd`` and ``read``; the
        other setup commands, the reporters and the filters of the check, wherever they stand (``sort`` after
        ``echo x |``, and ``cat f`` alone), are taken not to."""
        def can_fail(c):
            if c["program"] in ALWAYS_SUCCEED or c["program"] in PURE_FILTERS:
                return False
            return c["role"] in ("work", "test") or c["program"] in _SETUP_THAT_FAILS
        return any(on["seen"] and not off["seen"] and can_fail(on) for off, on in zip(plain, visit(errexit, pipefail)))
    out = visit(errexit, pipefail)
    if not out:
        raise NotRead("empty")
    plain = visit(False, False) if errexit or pipefail else out
    # a line tests an option only if the option could show on it: `true; echo done` and `make || true; echo done`
    # end with 0 under `set -e` too, and `echo x | tail` under `pipefail`
    zero = always_zero(lists, command) and shows(True, True)
    filtered = filter_status(lists, command) and shows(False, True)
    return out, zero, filtered


def read_commands(command, errexit=False, pipefail=False) -> list:
    """Every simple command of a shell line that this reader reads, in order, as dicts: ``program``,
    ``subcommand``, ``role`` (``work``, ``setup``, ``reporter``, ``test``, or ``downstream`` for a stage after the
    pipeline's work command), ``seen`` (every failure of it makes the line's exit status non-zero) and ``why``
    (None when seen, else one of ``WHY``). Every branch of an ``if`` or a ``case`` is listed. The right side of
    ``||`` is left out unless it follows a test (``[ -d x ] || make``), and so are a bare ``exit`` and whatever
    follows an ``exit``. ``errexit`` and ``pipefail`` say the shell starts with ``set -e`` or ``set -o pipefail``
    already on. Raises ``NotRead`` for a line that ``read_command`` reports as not read."""
    try:
        return _read(command, errexit, pipefail)[0]
    except RecursionError:                                   # nested too deep to follow
        raise NotRead("unsupported") from None
    except IndexError:
        raise NotRead("syntax") from None


def _not_read(reason) -> dict:
    return {"seen": "not_read", "why": [], "not_read": reason, "work_commands": 0, "work_commands_seen": 0,
            "program": "", "subcommand": "", "first_program": "", "always_zero": False, "filter_status": False}


def read_command(command, errexit=False, pipefail=False) -> dict:
    """Whose exit status one shell line reports, as a dict: ``seen`` (``all``, ``some`` or ``none`` of its work
    commands, or ``not_read``), ``why`` (the reasons of the work commands not seen, in ``WHY``'s order),
    ``not_read`` (None or the reason), ``work_commands``, ``work_commands_seen``, the ``program`` and
    ``subcommand`` of the first work command (of the first command when there is none), and ``first_program``,
    the program of the line's first command whatever it is (``sleep`` in ``sleep 5; make``), ``always_zero`` (in
    a default shell the line's exit status is 0 whatever its commands do) and ``filter_status`` (in a default shell
    it is the status of a filter that does not fail on its own; see the functions of those names). ``errexit``
    and ``pipefail`` read the line for a shell that starts with those options on. Never raises on a string."""
    if not isinstance(command, str):
        return _not_read("no_command")
    try:
        commands, zero, filtered = _read(command, errexit, pipefail)
    except NotRead as e:
        return _not_read(e.reason)
    except RecursionError:                                   # nested too deep to follow
        return _not_read("unsupported")
    except IndexError:
        return _not_read("syntax")
    work = [c for c in commands if c["role"] == "work"]
    k = sum(1 for c in work if c["seen"])
    first = (work or [c for c in commands if c["role"] != "downstream"] or commands)[0]
    return {"seen": "all" if k == len(work) else "none" if k == 0 else "some",
            "why": sorted({c["why"] for c in work if not c["seen"]}, key=WHY.index), "not_read": None,
            "work_commands": len(work), "work_commands_seen": k,
            "program": first["program"], "subcommand": first["subcommand"],
            "first_program": commands[0]["program"], "always_zero": zero, "filter_status": filtered}


def shell_field(tool_name, tool_input):
    """The ``shell`` field of a row: None for a tool that is not a shell; for Bash, ``read_command`` of its
    command (``seen`` = ``background`` when the call carries Claude Code's own ``run_in_background`` flag, which
    returns before the command ends); for PowerShell, ``not_read`` with ``powershell``."""
    if tool_name not in SHELL_TOOLS:
        return None
    if tool_name == "PowerShell":
        return _not_read("powershell")
    if not isinstance(tool_input, dict) or not isinstance(tool_input.get("command"), str):
        return _not_read("no_command")
    out = read_command(tool_input["command"])
    if tool_input.get("run_in_background") is True and out["seen"] != "not_read":
        out.update(seen="background", why=["background"], work_commands_seen=0, always_zero=False,
                   filter_status=False)
    return out
