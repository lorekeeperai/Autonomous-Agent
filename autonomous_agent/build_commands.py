"""What a shell command line builds, what it asks Maven to do, and the same two questions for Node
and where a Node build runs.

A leaf: `os`, `re`, `shlex` and the project file's loader (`project_config`, itself stdlib only;
the word tables are `[guardrails.commands]`) only, because two modules that must not import each
other both need the
answer - `roles/sandbox.BuildLockedSandbox` (take the run's build lock around a build command) and
`guardrails/hooks.Guardrail` (check a story child's build command against its scope, and refuse an
install for every role). The first question is the same in both places: does some simple command of this
line run a build word - `mvn`/`mvnw` (`MAVEN_WORDS`) or `npm`/`npx`/`yarn`/`pnpm` (`NODE_WORDS`)? The
second reads on from the same word: which lifecycle phases and plugin goals does a Maven line name
(`maven_phases`), is one of them an install (`is_maven_install_command`), does a Node line publish, link or
install globally (`is_node_install_command`) - `is_install_command` is the union - and which directory does
the first build of a line run in (`build_scope_dir`: a `cd`, `--prefix`, `-C`, else `.`). Every build of a line with its
directory is `build_invocations`, which is the Node scope guard's and the Node lock key's one fact
(one key per build), read over
`commands_in_place`, the one walk of a line that follows its `cd`s. The Maven readers
(`maven_phases`, `_maven_arguments`) look at `MAVEN_WORDS` only, so a Node line names no phase.
"""

from __future__ import annotations

import os
import re
import shlex
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from typing import Any

from autonomous_agent import project_config


def effective_document(document: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The configuration the word tables are read from: `document` when one
    is given, else the project file with the operator's overlay merged over it, global scope. An
    overlay that cannot be read leaves the project file alone - `Settings.from_env` is where a
    broken operator file is reported, not an import."""
    if document is not None:
        return dict(document)
    try:
        return project_config.resolve(project_config.merged(), None)
    except ValueError, OSError:
        return project_config.resolve(project_config.load_defaults(), None)


#: `[guardrails.commands]` of the effective document: every word table below is read from it.
_COMMANDS: dict[str, Any] = effective_document()["guardrails"]["commands"]


def _configured(key: str) -> Any:
    """The `[guardrails.commands]` value at `key`: a list as a frozenset, anything else as written."""
    value = _COMMANDS[key]
    return frozenset(value) if isinstance(value, list) else value


#: The Maven command words: Maven and its wrapper, at a command position.
MAVEN_WORDS: frozenset[str] = _configured("maven_words")
#: The Node command words: the package managers and `npx`, which runs a test runner
#: (`npx jest`, `npx tape …`, `npx mocha`) from the repository's own `node_modules`.
NODE_WORDS: frozenset[str] = _configured("node_words")
#: The command words that mean "a build", at a command position: both toolchains, because the build lock
#: and the guard's first question (`is_build_command`) do not know which toolchain a run is on.
BUILD_WORDS = MAVEN_WORDS | NODE_WORDS
#: Words that run another command and are skipped to find it: `timeout 600 mvn …`, `nice mvn …`.
_COMMAND_PREFIXES: frozenset[str] = _configured("command_prefixes")
#: The shell's reserved words that open a list or negate a pipeline: the simple
#: command after one starts at the next word - `do mvn …`, `then mvn …`, `else mvn …`, `{ mvn …; }`,
#: `if mvn …`, `while ! mvn …` - so they are skipped like a prefix: in `for m in a b; do mvn -o -q
#: -pl $m test; done` the command word is `mvn`, not `do`.
_SHELL_KEYWORDS = frozenset({"do", "then", "else", "elif", "if", "while", "until", "{", "!"})
#: Where one simple command ends and the next begins: the shell's list and pipe operators, a
#: subshell's parentheses and a backtick, the other command substitution. Quoted text
#: is not honoured by this expression: a line is split by the quote-aware
#: scan (`_scan`, `_command_words`) and this is what reads a line, or a here-document's line, whose
#: quotes do not balance.
_SIMPLE_COMMAND_SPLIT = re.compile(r"&&|\|\||[;|\n()`]")
_ENV_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")

#: The Maven options that take a *separate* value: the word after one of these is the option's
#: value, never a phase - `mvn -pl install-service test` builds a module named like the phase and runs
#: `test`. `-D` and `-P` are listed for their spaced forms (`-D skipTests`, `-P prof`); their attached
#: forms (`-DskipTests`, `-Pprof`, `--projects=a`) are option words on their own and need no entry.
VALUE_OPTIONS: frozenset[str] = _configured("maven_value_options")
#: The lifecycle phases that write into a repository: the local one (`install`) or a remote (`deploy`).
INSTALL_PHASES: frozenset[str] = _configured("install_phases")
#: The plugin prefixes under which a goal named like an install phase *is* one: `install:install`,
#: `deploy:deploy`, `org.apache.maven.plugins:maven-install-plugin:3.1.2:install`. `help:evaluate`,
#: `dependency:go-offline` and `install:help` are not.
_INSTALL_PLUGIN_PREFIXES: frozenset[str] = _configured("install_plugin_prefixes")
#: The Node options that name the directory a command runs in: npm's `--prefix`
#: and `-C`, yarn's `--cwd`, pnpm's `--dir`; each takes a separate value or, for the long forms, an `=`
#: value. `build_scope_dir` reads them; `_node_positionals` skips their values.
_NODE_DIRECTORY_OPTIONS = frozenset({"--prefix", "-C", "--cwd", "--dir"})
#: Other Node options that take a *separate* value, so the word after one is never read as the
#: subcommand: `npm --registry https://r publish`, `npm -w pkg run test`.
_NODE_VALUE_OPTIONS = _NODE_DIRECTORY_OPTIONS | frozenset(
    {"--registry", "--tag", "--access", "--otp", "--workspace", "-w", "--loglevel", "--userconfig"}
)
#: Of those, the ones that under one manager are a flag and take no value:
#: `pnpm -w` is `--workspace-root`, so in `pnpm -w test` the subcommand is `test`.
_NODE_FLAGS_BY_TOOL = {"pnpm": frozenset({"-w"})}
#: npm's and pnpm's install subcommand and its aliases; with `-g`/`--global` the install lands in the
#: image's global prefix rather than the repository's `node_modules`.
_NODE_INSTALL_SUBCOMMANDS: frozenset[str] = _configured("node_install_subcommands")
#: The flags that make an install global.
_NODE_GLOBAL_FLAGS: frozenset[str] = _configured("node_global_flags")
#: The npm/pnpm subcommands that are installs on their own: `publish` writes a registry, `link` writes the
#: global prefix (and, with an argument, reads it into the repository).
_NODE_INSTALL_ALONE: frozenset[str] = _configured("node_install_alone")

#: A shell redirection word: `>`, `>>`, `<`, `2>`, `&>`, `2>&1`, `>/tmp/log`. A bare operator (empty
#: `target`, no `dup`) takes the next word as its file; the other forms are complete in themselves.
_REDIRECTION = re.compile(r"^(?:\d+|&)?(?:>>?|<)(?P<dup>&\d+)?(?P<target>.*)$")
#: A trailing `&` backgrounds the command: the simple command ends there.
_BACKGROUND = "&"


#: A here-document's opening on a line: `<<EOF`, `<<-EOF`, `<<'EOF'`, `<< "EOF"`.
#: Not a here-string (`<<<`), not a shift inside `$(( … ))` (no word follows the operator there in the
#: shapes a role writes, and a digit is not a delimiter word).
_HEREDOC_OPEN = re.compile(
    r"(?<!<)<<(?P<dash>-?)[ \t]*(?P<quote>['\"]?)(?P<word>[A-Za-z_][\w.-]*)(?P=quote)"
)
#: The commands whose here-document body is a file's text, not a script.
HEREDOC_DATA_COMMANDS: frozenset[str] = _configured("heredoc_data_commands")
#: What replaces an elided body: one line, with the audit log's not-data guillemets.
HEREDOC_ELIDED = "«heredoc body: {lines} lines elided»"


def elide_heredocs(
    command: str,
    *,
    only_for: frozenset[str] | None = None,
    except_for: frozenset[str] | None = None,
) -> str:
    """`command` with every here-document body replaced by one `HEREDOC_ELIDED` line:
    the opening line and the terminator stay, so what the line *runs* reads as written. A
    `<<-` body's terminator may be tab-indented; a body with no terminator runs to the end. With
    `only_for`, only a here-document fed to one of those command words (`cat`, `tee`: the body is a
    file's text and runs nothing) is elided - `bash <<EOF` keeps its body, which is a script. A line
    without a here-document is returned identical.
    The command a here-document feeds is found with the shared reader
    (`_feeder`), so a quoted separator before the opening (`cat > "a;b.txt" <<EOF`) does not hide it.
    With `except_for` every body is elided but one fed to one of those command
    words, or to no command at all: the words that run a body as a script.
    A body the line pipes into a shell that reads its script from its input (`cat <<EOF | bash`;
    `_piped_into_shell`) is that shell's script whatever feeds it: with `only_for` or
    `except_for` it stays, so the rules judge it and the build lock reads it.
    """
    if "<<" not in command:
        return command
    lines = command.split("\n")
    out: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        out.append(line)
        index += 1
        for match in _HEREDOC_OPEN.finditer(line):
            word = _feeder(line[: match.start()])
            end = index
            while end < len(lines) and (
                lines[end].lstrip("\t") if match.group("dash") else lines[end]
            ) != match.group("word"):
                end += 1
            name = None if word is None else os.path.basename(word)
            if _piped_into_shell(line[match.end() :]):
                # The body is the script of the shell the line pipes it into.
                elided = only_for is None and except_for is None
            elif except_for is not None:
                elided = name is not None and name not in except_for
            else:
                elided = only_for is None or name in only_for
            if elided:
                if end > index:
                    out.append(HEREDOC_ELIDED.format(lines=end - index))
            else:
                out.extend(lines[index:end])
            if end < len(lines):
                out.append(lines[end])
            index = min(end + 1, len(lines))
    return "\n".join(out)


def _split_words(segment: str) -> list[str]:
    try:
        return shlex.split(segment, posix=True)
    except ValueError:
        return segment.split()


#: The options of a wrapping word that take a *separate* value: the word after
#: one is the option's value, never the command - `timeout -s KILL 300 npm test` runs `npm`.
#: The signal and kill-after of a time limit, the unset and chdir of an environment
#: prefix, the name of `exec`, the adjustment of a priority prefix; an attached value (`-sKILL`,
#: `--signal=KILL`, `-n5`) is one option word and needs no entry. The output file and
#: the format of a timing prefix too (`time -o <file> npm test`, `time -f '%e' mvn test`).
_PREFIX_VALUE_OPTIONS: dict[str, frozenset[str]] = {
    "time": frozenset({"-o", "--output", "-f", "--format"}),
    "timeout": frozenset({"-s", "--signal", "-k", "--kill-after"}),
    "env": frozenset({"-u", "--unset", "-C", "--chdir"}),
    "exec": frozenset({"-a"}),
    "nice": frozenset({"-n", "--adjustment"}),
}
#: The wrapping words whose first operand is not the command: a time limit's duration,
#: whatever its spelling (`300`, `1.5m`, `"$LIMIT"`).
_PREFIX_OPERANDS = {"timeout": 1}


def _prefix_of(word: str) -> str | None:
    """The wrapping word (`_COMMAND_PREFIXES`) a word of a simple command spells, or `None`: the
    word itself, or the last segment of a path to it
    (`/usr/bin/time`, `/usr/bin/env`, `/usr/bin/timeout`). The path spelling is how the program is
    run instead of the shell's own word of that name (`time`), with the same options."""
    name = os.path.basename(word) if "/" in word else word
    return name if name in _COMMAND_PREFIXES else None


#: An environment prefix's option that takes a whole command string as its separate value:
#: `env -S '<command line>'`, `env -iS '…'`, `env --split-string '…'`.
_ENV_SPLIT_OPTION = re.compile(r"^(?:-[A-Za-z0-9]*S|--split-string)$")
#: The same with the string attached: `-S'npm test'`, `--split-string='npm test'`.
_ENV_SPLIT_ATTACHED = re.compile(r"^(?:-[A-Za-z0-9]*S|--split-string=)(?P<string>.+)$", re.DOTALL)
#: Whether a line can hold one, before it is scanned for it.
_ENV_SPLIT_HINT = re.compile(r"\benv\b[^;|&\n]*?\s(?:-[A-Za-z0-9]*S|--split-string)")


def _env_split_string(values: Sequence[str]) -> tuple[int, int, str] | None:
    """The command string an environment prefix of one simple command is handed: the
    positions of the first and the last word that spell it - the option and its value, or the one
    word that holds both - and the string; `None` when the command has no `env` among its
    wrapping words or the `env` takes no string. `env` runs the words of the string, then the
    words after it: the string stands in the option's place (`_unwrap_once`)."""
    for position, value in enumerate(values):
        if _prefix_of(value) != "env":
            continue
        if _command_index(list(values[:position])) is not None:
            return None  # `env` is an argument of another command
        index = position + 1
        while index < len(values):
            word = values[index]
            if _ENV_SPLIT_OPTION.match(word):
                return (index, index + 1, values[index + 1]) if index + 1 < len(values) else None
            if word in _PREFIX_VALUE_OPTIONS["env"]:
                index += 2
                continue
            attached = _ENV_SPLIT_ATTACHED.match(word)
            if attached is not None:
                return index, index, attached.group("string")
            if not (word.startswith("-") or _ENV_ASSIGNMENT.match(word)):
                return None
            index += 1
        return None
    return None


def _command_index(words: list[str]) -> int | None:
    """The position of the word that names what one simple command runs, after the shell keyword that
    opens its list (`_SHELL_KEYWORDS`), its environment assignments and the prefixes that run
    another command - each with its flags, the values of its options that take one
    (`_PREFIX_VALUE_OPTIONS`), its own operands (`_PREFIX_OPERANDS`) and any prefix after it
    (`nohup timeout 600 mvn`); `None` for an empty segment."""
    prefix: str | None = None
    operands = 0
    value_next = False
    for index, word in enumerate(words):
        if value_next:
            value_next = False
            continue
        if _ENV_ASSIGNMENT.match(word):
            continue
        if prefix is None and word in _SHELL_KEYWORDS:
            continue
        wrapping = _prefix_of(word)
        if wrapping is not None and not operands:
            prefix = wrapping
            operands = _PREFIX_OPERANDS.get(wrapping, 0)
            continue
        if prefix is None:
            return index
        if word.startswith("-"):
            # `timeout -s KILL 600 mvn`, `nice -n 5 mvn`, `env -u CI mvn`: the flag, and its value.
            value_next = word in _PREFIX_VALUE_OPTIONS.get(prefix, frozenset())
            continue
        if operands:
            operands -= 1
            continue
        if word.isdigit() or word[:-1].isdigit():
            continue  # `nice 5 mvn`: a number belongs to the prefix
        return index
    return None


def _plain_command_index(words: list[str]) -> int | None:
    """The simpler reader, kept to tell which lines `_command_index` reads differently
    (`newly_read_build`): after a prefix every flag and number is skipped and the next word is the
    command, so an option's value or a second prefix is - and a prefix spelled with a path
    is the command itself."""
    skipping_prefix = False
    for index, word in enumerate(words):
        if _ENV_ASSIGNMENT.match(word):
            continue
        if not skipping_prefix and word in _SHELL_KEYWORDS:
            continue
        if skipping_prefix:
            if word.startswith("-") or word.isdigit() or word[:-1].isdigit():
                continue
            return index
        if word in _COMMAND_PREFIXES:
            skipping_prefix = True
            continue
        return index
    return None


def _feeder(before: str) -> str | None:
    """The command word of the last simple command of `before` - the text of a line up to a
    here-document's opening - read by the quote-aware scan (`_command_words`), or `None`."""
    commands = [
        words
        for words in _command_words(before, unwrap=False)
        if words not in ([_SUBSHELL_OPEN], [_SUBSHELL_CLOSE])
    ]
    if not commands:
        return None
    index = _command_index(commands[-1])
    return None if index is None else commands[-1][index]


def _piped_into_shell(after: str) -> bool:
    """Whether the rest of a line after a here-document's opening pipes the body into a shell that
    reads its script from its input: a later stage of the same pipeline whose
    command word is a shell (`_SHELL_WORDS`, also behind a wrapper: `sudo bash -s`) with no `-c`
    script and no script file - `cat <<EOF | bash`, `… | tee log | sh -e`. `… | bash -c 'wc -l'`,
    `… | bash count.sh` and `… ; bash` read the body as data or not at all."""
    if "|" not in after:
        return False
    stages: list[list[str]] = [[]]
    skip_target = False
    for token in _tokens(after):
        if token in ("|", "|&"):
            stages.append([])
            skip_target = False
        elif token in _OPERATORS:
            break
        elif _REDIRECT_OPERATOR.match(token):
            skip_target = True
        elif skip_target:
            skip_target = False
        else:
            stages[-1].append(token)
    for words in stages[1:]:
        index = _command_index(words)
        if index is None:
            continue
        if os.path.basename(words[index]) in _WRAPPER_WORDS:
            shell = next(
                (
                    position
                    for position in range(index + 1, len(words))
                    if os.path.basename(words[position]) in _SHELL_WORDS
                ),
                None,
            )
            if shell is None:
                continue
            words = words[shell:]
            index = 0
        if os.path.basename(words[index]) not in _SHELL_WORDS:
            continue
        arguments = words[index + 1 :]
        if _shell_script_index(arguments) is None and _script_file_run(words) is None:
            return True
    return False


#: The shells whose `-c <script>` runs another command line: the script is read as one, so
#: `nohup bash -c 'mvn test; echo $?' &` is the build it hides.
_SHELL_WORDS: frozenset[str] = _configured("shell_words")
#: The two words that run their *arguments* as a command: `eval` evaluates them a
#: second time, `xargs` appends words read from its input - either way what the tool receives is not
#: what is written on the line.
_INDIRECTION_WORDS: frozenset[str] = _configured("indirection_words")
#: A line that names none of these has no nested command to read: it is returned as written.
_NESTING_HINT = re.compile(r"\b(?:sh|bash|dash|zsh|ksh|eval|xargs)\b")
#: A shell's option cluster that ends in "the next word is the script": `-c`, `-lc`, `-ec`.
_SHELL_SCRIPT_FLAG = re.compile(r"^-[A-Za-z]*c[A-Za-z]*$")
#: A shell's options that take a separate value before the script flag: `-o pipefail`.
_SHELL_VALUE_OPTIONS = frozenset({"-o", "+o", "-O", "+O", "--rcfile", "--init-file"})
#: `xargs`' options that take a separate value: the word after one is not the command it runs.
_XARGS_VALUE_OPTIONS = frozenset(
    {
        "-I",
        "-n",
        "-P",
        "-L",
        "-d",
        "-s",
        "-a",
        "-E",
        "--max-args",
        "--max-procs",
        "--max-lines",
        "--max-chars",
        "--delimiter",
        "--arg-file",
        "--eof",
        "--process-slot-var",
    }
)
#: The interpreters a Node package manager is run through by the path of its script:
#: `node .yarn/releases/yarn-4.9.1.cjs install`, the release a repository vendors.
_INTERPRETER_WORDS = frozenset({"node", "nodejs"})
#: The interpreter's options that take a separate value: the word after one is not the script.
_INTERPRETER_VALUE_OPTIONS = frozenset({"-r", "--require", "--import", "--loader"})
#: The file name of a package manager's release: the manager's name, a version, a script suffix
#: (`yarn-4.9.1.cjs`, `pnpm-9.1.0.mjs`, `npm-10.8.2.js`). A helper named after a manager
#: (`yarn-helper.js`, `yarn-lock-check.js`) carries no version and is not one.
_MANAGER_SCRIPT = re.compile(
    r"^(?P<manager>npm|yarn|pnpm)-v?\d+(?:\.\d+)*(?:[-+.][A-Za-z0-9.+-]+)?\.(?:c?js|mjs)$"
)
#: The file name of a package manager's script that carries no version: the
#: manager's name, or its CLI entry's (`npm-cli.js`, `npx-cli.js`), and a script suffix. The name
#: alone proves nothing - `scripts/yarn.js` is anybody's - so the file is the manager's only by
#: the directory it lies in (`_manager_of_script`).
_MANAGER_ENTRY = re.compile(r"^(?P<manager>npm|npx|yarn|pnpm)(?P<cli>-cli)?\.(?:c?js|mjs)$")
#: The directory a repository vendors its manager's release in: `.yarn/releases/yarn.cjs`.
_VENDORED_RELEASES = {"yarn": (".yarn", "releases")}
#: The package whose `bin` directory holds a manager's CLI entry: `npx` ships inside `npm`.
_ENTRY_PACKAGE = {"npm": "npm", "npx": "npm", "yarn": "yarn", "pnpm": "pnpm"}
#: Whether a line can hold one, before it is scanned for it.
_MANAGER_SCRIPT_HINT = re.compile(
    r"\b(?:node|nodejs)\b[^;|&\n]*?(?:"
    r"(?:npm|yarn|pnpm)-v?\d[^;|&\s]*"
    r"|\.yarn/releases/yarn"
    r"|(?:npm|yarn|pnpm)/bin/(?:npm|npx|yarn|pnpm)(?:-cli)?"
    r")\.(?:c?js|mjs)"
)
#: How deep a nested script is read (`bash -c "sh -c '…'"`): each pass reads one level.
_MAX_NESTING = 4
#: One word of a line as the quote-aware scan reads it: where it starts and ends in the text, and
#: its value with the quotes taken off.
_Word = tuple[int, int, str]
#: What the scan puts where a subshell opens and closes - a parenthesis, a
#: command substitution, a nested script read in place - each as a command of one word no shell
#: word can equal: a `cd` inside lasts until the closing one (`build_invocations`).
_SUBSHELL_OPEN = "\x00("
_SUBSHELL_CLOSE = "\x00)"


class _Unbalanced(ValueError):
    """A quote or a command substitution of the scanned text does not close."""


def _plain_commands(text: str, start: int, end: int) -> list[list[_Word]]:
    """One stretch of text split on the separators wherever they stand, its words taken as written:
    how a here-document line whose quotes do not balance is read (a file's text with an apostrophe).
    """
    commands: list[list[_Word]] = []
    position = start
    for separator in [*_SIMPLE_COMMAND_SPLIT.finditer(text, start, end), None]:
        stop = end if separator is None else separator.start()
        words = [
            (match.start(), match.end(), match.group())
            for match in re.compile(r"\S+").finditer(text, position, stop)
        ]
        if words:
            commands.append(words)
        position = stop if separator is None else separator.end()
    return commands


def _scan_lines(text: str, position: int, end: int, commands: list[list[_Word]]) -> None:
    """`text[position:end]` read line by line: each line with the quote-aware scan, a line whose
    quotes do not balance as plain words (`_plain_commands`)."""
    while position < end:
        newline = text.find("\n", position, end)
        line_end = end if newline < 0 else newline
        try:
            found: list[list[_Word]] = []
            _scan_range(text, position, line_end, None, found, [])
        except _Unbalanced:
            found = _plain_commands(text, position, line_end)
        commands.extend(found)
        position = line_end + 1


def _scan_heredocs(
    text: str,
    position: int,
    end: int,
    pending: list[tuple[str, bool, str | None]],
    commands: list[list[_Word]],
) -> int:
    """Read the bodies of the here-documents opened on the line that just ended, in order,
    and return the position after the last terminator. A `<<-` terminator may be tab-indented; a
    body with no terminator runs to the end.

    A body fed to a shell (`bash <<EOF`, `sh -e <<'EOF'`; `_SHELL_WORDS`) is a script and is
    scanned as one: a quoted string that spans lines is one word, a build of it is found
    with the directory the script had reached. Any other body - a file's text - is read line by
    line (`_scan_lines`), so it cannot open a quote that swallows the commands after the
    terminator; a script whose quotes do not balance is read the same way."""
    for word, dash, feeder in pending:
        body = position
        while position < end:
            newline = text.find("\n", position, end)
            line_end = end if newline < 0 else newline
            line = text[position:line_end]
            if (line.lstrip("\t") if dash else line) == word:
                break
            position = min(line_end + 1, end)
        # `position` is the terminator's line, or the end; the body stops before it.
        body_end = position if position < end or text[body:end].endswith("\n") else end
        after = text.find("\n", position, end)
        script: list[list[_Word]] | None = None
        if feeder in _SHELL_WORDS:
            try:
                script = []
                _scan_range(text, body, body_end, None, script, [])
            except _Unbalanced:
                script = None
        if script is None:
            _scan_lines(text, body, body_end, commands)
        else:
            commands.append([(body, body, _SUBSHELL_OPEN)])
            commands.extend(script)
            commands.append([(body_end, body_end, _SUBSHELL_CLOSE)])
        position = end if after < 0 else after + 1
    pending.clear()
    return position


def _scan_range(
    text: str,
    position: int,
    end: int,
    closer: str | None,
    commands: list[list[_Word]],
    pending: list[tuple[str, bool, str | None]],
) -> int:
    """`_scan` over `text[position:end]`, appending each simple command to `commands`; with `closer`
    (`)` or a backtick) the stretch is a command substitution inside a double-quoted string and
    ends at its closing character. Returns the position after what was read."""
    words: list[_Word] = []
    parts: list[str] | None = None
    start = position
    depth = 0

    def end_word(at: int) -> None:
        nonlocal parts
        if parts is not None:
            words.append((start, at, "".join(parts)))
            parts = None

    def end_command(at: int) -> None:
        nonlocal words
        end_word(at)
        if words:
            commands.append(words)
            words = []

    while position < end:
        char = text[position]
        if char in " \t":
            end_word(position)
            position += 1
            continue
        if char == closer and depth == 0:
            end_command(position)
            return position + 1
        if char == "\n":
            end_command(position)
            position += 1
            if pending:
                position = _scan_heredocs(text, position, end, pending, commands)
            continue
        redirection_amp = char == "&" and (
            (position > 0 and text[position - 1] in "<>")
            or (position + 1 < end and text[position + 1] == ">")
        )
        if char in ";|()`" or (char == "&" and not redirection_amp):
            if closer == ")":
                depth += 1 if char == "(" else -1 if char == ")" else 0
            end_command(position)
            if char in "()":
                marker = _SUBSHELL_OPEN if char == "(" else _SUBSHELL_CLOSE
                commands.append([(position, position + 1, marker)])
            position += 1
            continue
        if char == "<" and (heredoc := _HEREDOC_OPEN.match(text, position, end)) is not None:
            # The opening is a redirection, not a word; the body starts after this line.
            end_word(position)
            values = [value for _start, _end, value in words]
            index = _command_index(values)
            feeder = None if index is None else os.path.basename(values[index])
            pending.append((heredoc.group("word"), bool(heredoc.group("dash")), feeder))
            position = heredoc.end()
            continue
        if char == "\\" and position + 1 < end and text[position + 1] == "\n":
            position += 2  # a line continuation: the command goes on
            continue
        if parts is None:
            parts, start = [], position
        if char == "\\" and position + 1 < end:
            parts.append(text[position + 1])
            position += 2
        elif char == "'":
            close = text.find("'", position + 1, end)
            if close < 0:
                raise _Unbalanced
            parts.append(text[position + 1 : close])
            position = close + 1
        elif char == '"':
            position += 1
            while position < end and text[position] != '"':
                current = text[position]
                substitution = (
                    ")"
                    if current == "$" and position + 1 < end and text[position + 1] == "("
                    else "`" if current == "`" else None
                )
                if substitution is not None:
                    # What a double-quoted string runs is read; the string keeps it as text.
                    inner = position + (2 if substitution == ")" else 1)
                    commands.append([(position, inner, _SUBSHELL_OPEN)])
                    closed = _scan_range(text, inner, end, substitution, commands, pending)
                    commands.append([(closed - 1, closed, _SUBSHELL_CLOSE)])
                    parts.append(text[position:closed])
                    position = closed
                    continue
                if current == "\\" and position + 1 < end and text[position + 1] in '"\\$`':
                    position += 1
                parts.append(text[position])
                position += 1
            if position >= end:
                raise _Unbalanced
            position += 1
        else:
            parts.append(char)
            position += 1
    if closer is not None:
        raise _Unbalanced
    end_command(end)
    return end


def _scan(command: str) -> list[list[_Word]] | None:
    """Every simple command of a line as its words with their positions in the text, quotes
    honoured: a quoted string is one word (or part of one) whatever it holds, so `echo "sh -c 'mvn
    test'"` is `echo` and one argument. Commands end at the shell's list and pipe operators, a
    parenthesis, a newline and a backtick; the `&` of a redirection (`2>&1`, `&>`) is part of its
    word. `None` for an unbalanced quote: such a line is read as written.

    The scan is how every line is split (`_command_words`), so it reads three more
    things. What a double-quoted string *runs* - `"$(…)"`, a backtick form - is scanned as commands
    of its own (they come before the command that holds the string), while the string keeps the
    text. A backslash before a line break continues the command. A here-document's opening
    (`<<EOF`, `<<-'EOF'`) is not a word, and its body is read line by line (`_scan_heredocs`)."""
    commands: list[list[_Word]] = []
    try:
        _scan_range(command, 0, len(command), None, commands, [])
    except _Unbalanced:
        return None
    return commands


def _shell_script_index(arguments: Sequence[str]) -> int | None:
    """The position of the `-c` script among a shell's arguments - the word after its first option
    cluster that holds `c` (`-c`, `-lc`, `-ec`), options that take a value skipped (`-o pipefail`)
    - or `None`: `bash build.sh -c x` hands `-c` to the file it runs."""
    position = 0
    while position < len(arguments):
        value = arguments[position]
        if _SHELL_SCRIPT_FLAG.match(value):
            return position + 1 if position + 1 < len(arguments) else None
        if value in _SHELL_VALUE_OPTIONS:
            position += 2
            continue
        if not value.startswith(("-", "+")):
            return None
        position += 1
    return None


def _shell_script(arguments: list[_Word]) -> _Word | None:
    """`_shell_script_index`'s word, with its place in the text."""
    index = _shell_script_index([value for _start, _end, value in arguments])
    return None if index is None else arguments[index]


def shell_script_of(words: Sequence[str]) -> str | None:
    """The script one simple command hands to a shell with `-c`, or `None`
    when its command word is no shell (`_SHELL_WORDS`, after the prefixes) or it names no script:
    the one reader of a nested shell for a rule that reads the words of a command itself - the
    background rule, the storage-mount rule - so `bash -lc '…'` and `bash -o pipefail -c '…'` are
    read wherever `bash -c '…'` is."""
    index = _command_index(list(words))
    if index is None or os.path.basename(words[index]) not in _SHELL_WORDS:
        return None
    arguments = words[index + 1 :]
    script = _shell_script_index(arguments)
    return None if script is None else arguments[script]


def _manager_of_script(path: str) -> str | None:
    """The package manager a script path is the program of, or `None`.

    Three forms, each narrow enough that a script merely named after a manager is not one:

    - a release with its version in the file name, wherever it lies (`_MANAGER_SCRIPT`):
      `.yarn/releases/yarn-4.9.1.cjs`, `/opt/tools/pnpm-9.1.0.mjs`;
    - a release with no version, inside the directory a repository
      vendors that manager's release in (`_VENDORED_RELEASES`): `.yarn/releases/yarn.cjs`;
    - a manager's CLI entry file inside the `bin` directory of the manager's own
      package (`_ENTRY_PACKAGE`): `<…>/npm/bin/npm-cli.js`, `<…>/npm/bin/npx-cli.js`,
      `<…>/yarn/bin/yarn.js`, `<…>/pnpm/bin/pnpm.cjs`.

    So `scripts/yarn.js`, `tools/npm-cli.js`, `bin/npm.js`, `.yarn/plugins/yarn.cjs` and
    `node_modules/yarn-helper/bin/yarn.js` are scripts, not builds."""
    name = os.path.basename(path)
    release = _MANAGER_SCRIPT.match(name)
    if release is not None:
        return release.group("manager")
    entry = _MANAGER_ENTRY.match(name)
    if entry is None:
        return None
    manager = entry.group("manager")
    parents = tuple(os.path.normpath(path).split("/")[-3:-1])
    if entry.group("cli") is None and parents == _VENDORED_RELEASES.get(manager):
        return manager
    plain_entry = manager in ("yarn", "pnpm") and entry.group("cli") is None
    cli_entry = manager in ("npm", "npx") and entry.group("cli") is not None
    if (plain_entry or cli_entry) and parents == (_ENTRY_PACKAGE[manager], "bin"):
        return manager
    return None


def _interpreted_manager(values: Sequence[str], index: int) -> tuple[int, str] | None:
    """The package manager one simple command runs through its interpreter by script path:
    the position of the script's word and the manager's name (`yarn`), when
    the command word at `index` is an interpreter (`_INTERPRETER_WORDS`) and the first word after
    its options is the path of a manager's release or CLI entry file (`_manager_of_script`);
    `None` otherwise - `node
    server.js`, `node -e '…'`, `node scripts/yarn-helper.js`. A repository's vendored release is
    run this way (`node .yarn/releases/yarn-<version>.cjs install --immutable`, `… run test:unit`,
    also behind `time`, `timeout <N>` and `nohup`)."""
    if os.path.basename(values[index]) not in _INTERPRETER_WORDS:
        return None
    position = index + 1
    while position < len(values):
        value = values[position]
        if value in _INTERPRETER_VALUE_OPTIONS:
            position += 2
            continue
        if value.startswith("-"):
            position += 1
            continue
        manager = _manager_of_script(value)
        return None if manager is None else (position, manager)
    return None


def _xargs_command(arguments: list[_Word]) -> int | None:
    """The position, among `xargs`' arguments, of the first word of the command it runs; `None` when
    it names none (`xargs` alone echoes)."""
    position = 0
    while position < len(arguments):
        value = arguments[position][2]
        if value in _XARGS_VALUE_OPTIONS:
            position += 2
            continue
        if not value.startswith("-"):
            return position
        position += 1
    return None


def _unwrap_once(command: str) -> tuple[str, str | None, bool]:
    """One level of `_unwrap`: the line with each nested command in the place of the words that start
    it, the first indirection word that was handed a build tool, and whether the command string
    of an environment prefix (`env -S '…'`) made a build of a command that was none - or
    a package manager run through its interpreter by script path was read as the manager."""
    scanned = _scan(command)
    if scanned is None:
        return command, None, False
    indirect: str | None = None
    split_build = False
    edits: list[tuple[int, int, str]] = []
    for words in scanned:
        values = [value for _start, _end, value in words]
        index = _command_index(values)
        split = _env_split_string(values) if _ENV_SPLIT_HINT.search(command) else None
        if split is not None:
            # `env -S 'CI=1 npm test'`: the string's words are what `env` runs - read them in
            # the option's place, on the next level like any other nested command.
            opened, closed, string = split
            start, end = words[opened][0], words[closed][1]
            edits.append((start, end, string))
            was_build = index is not None and os.path.basename(values[index]) in BUILD_WORDS
            now = command[words[0][0] : start] + string + command[end : words[-1][1]]
            split_build = split_build or (not was_build and is_build_command(now))
            continue
        if index is None:
            continue
        name = os.path.basename(words[index][2])
        arguments = words[index + 1 :]
        manager = _interpreted_manager(values, index)
        if manager is not None:
            # `node .yarn/releases/yarn-4.9.1.cjs install`: the manager's name stands for the
            # interpreter, its options and the script's path - every reader sees `yarn install`.
            edits.append((words[index][0], words[manager[0]][1], manager[1]))
            split_build = True
        elif name in _SHELL_WORDS:
            script = _shell_script(arguments)
            if script is not None:
                edits.append((words[index][0], script[1], f"( {script[2]} )"))
        elif name == "eval" and arguments:
            text = " ".join(value for _start, _end, value in arguments)
            if indirect is None and is_build_command(text):
                indirect = name
            edits.append((words[index][0], arguments[-1][1], f"( {text} )"))
        elif name == "xargs":
            first = _xargs_command(arguments)
            if first is not None:
                run = command[arguments[first][0] : arguments[-1][1]]
                if indirect is None and is_build_command(run):
                    indirect = name
                edits.append((words[index][0], arguments[first][0], ""))
    # A nested command inside a double-quoted substitution of another one's script lies
    # within that script's edit: the outer edit is made now, the inner one on the next level.
    edits.sort()
    kept: list[tuple[int, int, str]] = []
    for edit in edits:
        if not kept or edit[0] >= kept[-1][1]:
            kept.append(edit)
        elif edit[1] > kept[-1][1]:
            kept[-1] = edit
    for start, end, replacement in reversed(kept):
        command = command[:start] + replacement + command[end:]
    return command, indirect, split_build


@lru_cache(maxsize=256)
def _unwrap_all(command: str) -> tuple[str, str | None, bool]:
    """`_unwrap`, and whether some level read the command string of an environment prefix as a
    build the simpler reader does not find (`newly_read_build`)."""
    indirect: str | None = None
    split_build = False
    for _level in range(_MAX_NESTING):
        if not (
            _NESTING_HINT.search(command)
            or _ENV_SPLIT_HINT.search(command)
            or _MANAGER_SCRIPT_HINT.search(command)
        ):
            break
        unwrapped, found, split = _unwrap_once(command)
        indirect = indirect or found
        split_build = split_build or split
        if unwrapped == command:
            break
        command = unwrapped
    return command, indirect, split_build


def _unwrap(command: str) -> tuple[str, str | None]:
    """A command line with every nested command written in the place of the words that start it,
    and the indirection word (`eval`, `xargs`) through which a build tool is
    started, or `None`.

    `cd a && bash -c 'mvn -pl x test; echo $?' > log` reads as `cd a && ( mvn -pl x test; echo $? ) >
    log`: the script of a shell's `-c` (`_SHELL_WORDS`; `-lc`, `-ec` too) takes the shell's place, so
    every reader of this module - `is_build_command`, `build_invocations`, the phase, thread and
    install readers - sees the build with the directory the line had reached. `eval <words>` reads as
    its words, `xargs <options> <command>` as the command. Found through a quote-aware scan
    (`_scan`): a shell, `eval` or `xargs` has to be the command word of a simple command, so a quoted
    string that only mentions one (`echo "sh -c 'mvn test'"`, `git commit -m "… xargs mvn"`, `ssh host
    "bash -c '…'"`) is text. Up to `_MAX_NESTING` levels; a line that names none of the words, or
    whose quotes do not balance, is returned as written.

    The command string of an environment prefix is read the same way:
    `env -S 'CI=1 npm test'` and `env --split-string='mvn -o test'` read as `env CI=1 npm test`
    and `env mvn -o test` - the string in the option's place, the words after it kept. And
    a package manager run through its interpreter by script path reads as the manager:
    `node .yarn/releases/yarn-4.9.1.cjs install` as `yarn install` (`_interpreted_manager`)."""
    text, indirect, _split_build = _unwrap_all(command)
    return text, indirect


def indirect_build(command: str) -> str | None:
    """The word through which a line starts a build tool whose arguments are not the ones written on
    it - `eval` (its words are evaluated a second time) or `xargs` (it appends
    words read from its input) - or `None`. `echo a | xargs mvn -o -q test -pl` → `xargs`; `eval "mvn
    -pl $m test"` → `eval`; also inside a nested shell's script. `xargs grep -l mvn`, `eval 'echo mvn'`
    and a quoted mention are not one. The scope rule refuses such a line
    (`guardrails/hooks.scope_violation`); the build lock holds the whole tree for it."""
    return _unwrap(command)[1]


#: Words that run their arguments as a command and are not prefixes the reader skips
#: (`_COMMAND_PREFIXES`): each has an option grammar of its own, so what follows cannot be read as
#: the command it is.
_WRAPPER_WORDS: frozenset[str] = _configured("wrapper_words")
#: The runners that start one command per input, several at a time.
_PARALLEL_WORDS = frozenset({"parallel"})
#: `find`'s actions that run a command for each file found.
_FIND_EXEC_ACTIONS = frozenset({"-exec", "-execdir", "-ok", "-okdir"})
#: `command`'s options that look a name up instead of running it.
_COMMAND_LOOKUP_OPTIONS = frozenset({"-v", "-V"})
#: A word that is, or starts with, an unquoted shell variable: `$ARGS`, `${OPTS}`, `$@`, `$1`.
_VARIABLE_WORD = re.compile(r"^\$(?:\{?[A-Za-z_]|[@*0-9])")
_VARIABLE_NAME = re.compile(r"^\$\{?([A-Za-z_][A-Za-z0-9_]*)")
#: A shell variable anywhere in a word: `$D`, `"$D"`, `${REPO}/x`, `scratch/$R`.
_VARIABLE_INSIDE = re.compile(r"\$(?:\{?[A-Za-z_]|[@*0-9])")
#: How `unreadable_build` opens the name of a `cd` into a variable before a build;
#: the refusal adds how to write that line instead.
CD_INTO_VARIABLE = "a `cd` into a variable"
#: The same for a `cd` into a command substitution: `cd $(…) && mvn …`.
CD_INTO_SUBSTITUTION = "a `cd` into a command substitution"
#: The options whose value is the module list: a variable there is the Maven scope rule's to refuse.
_MODULE_LIST_OPTIONS = frozenset({"-pl", "--projects"})


def _names_build(values: Sequence[str]) -> bool:
    """Whether some word handed to a runner is a build tool's name, or a command line that runs one
    (a quoted `'mvn -pl {} test'`, the script of a shell)."""
    return any(is_build_command(value) for value in values)


def _find_exec_build(values: Sequence[str]) -> str | None:
    """The `find` action (`-exec`, `-execdir`, …) that runs a build tool - at the command position
    of what it runs, or in the script of a shell there - or `None`: `-exec grep mvn {} ;` runs none.
    """
    for position, value in enumerate(values):
        if value not in _FIND_EXEC_ACTIONS:
            continue
        run: list[str] = []
        for word in values[position + 1 :]:
            if word in (";", "+"):
                break
            run.append(word)
        index = _command_index(run)
        if index is None:
            continue
        script = shell_script_of(run)
        if os.path.basename(run[index]) in BUILD_WORDS or (
            script is not None and is_build_command(script)
        ):
            return value
    return None


def _unquoted_variable(text: str, arguments: list[_Word]) -> str | None:
    """The first word among a build's arguments that is an unquoted variable (`$ARGS`, `${OPTS}`),
    as written - not the module list's value, not a redirection's file, not a variable attached to
    an option (`-Dtest=$T`) or quoted (`"$T"`: one word whatever it holds) - or `None`."""
    skip = False
    for start, end, value in arguments:
        if skip:
            skip = False
            continue
        if value in _MODULE_LIST_OPTIONS:
            skip = True
            continue
        redirection = _REDIRECTION.match(value)
        if redirection is not None and not value.startswith("$"):
            skip = redirection.group("target") == "" and redirection.group("dup") is None
            continue
        raw = text[start:end]
        if _VARIABLE_WORD.match(raw):
            return raw
    return None


@lru_cache(maxsize=256)
def unreadable_build(command: str) -> str | None:
    """What stands between a line and a build tool it starts, when no rule can read what the tool
    receives - named for the refusal - or `None`:

    - `a script file run by `bash``: a shell runs a file (no `-c` script) and is handed a build
      tool's name - `bash retry.sh 3 mvn …`, `sh ./mvnw …`;
    - `` `find -exec` ``: a `find` action runs a build tool, directly or in a shell's script;
    - ``the parallel runner `parallel` `` and ``the wrapper `stdbuf` `` (`_WRAPPER_WORDS`): a word
      that runs its arguments, with an option grammar the reader does not know, is handed a build
      tool's name or a command line that runs one (`command -v mvn` looks a name up and is not one);
    - ``a variable holding the tool's name (`$MVN`)``: the command word is a variable the line
      itself assigns a build tool to (`MVN=mvn; $MVN …`, `RUN="mvn -o"; ${RUN} …`);
    - ``an unquoted variable among its arguments (`$ARGS`)``: a build is handed a word that is a
      variable, outside the module list (`_unquoted_variable`) - it may hold any option.
    - ``a `cd` into a variable (`cd $D`)``: a build runs after a `cd` whose directory
      holds a variable (`cd $D && mvn …`, `cd "$D"`, `cd scratch/$R`), so the directory the scope
      rule and the lock would read is a literal name. A later `cd` to an absolute directory, or
      the close of the subshell that held the `cd`, ends it.
    - ``a `cd` into a command substitution (`cd $(…)`)``: the same with a directory that
      is, or holds, what a command prints (`cd $(git rev-parse --show-toplevel) && mvn …`,
      `cd "$(dirname x)/a"`, a backtick form).

    Read from the quote-aware scan of the line with nested scripts in place, so each is a command
    word, never a quoted mention; the same indirection with no build tool on the line, a variable
    the line does not assign, and a line whose quotes do not balance are not guessed at. `eval`
    and `xargs` are `indirect_build`'s. The scope rule refuses such a line under a declared scope
    (`guardrails/hooks.indirect_build_violation`); the build lock holds the whole tree for it under
    any scope (`needs_build_lock`)."""
    text = _unwrap(command)[0]
    scanned = _scan(text)
    if scanned is None:
        return None
    assigned: dict[str, str] = {}
    for words in scanned:
        for _start, _end, value in words:
            name, equals, held = value.partition("=")
            if equals and _ENV_ASSIGNMENT.match(value):
                assigned[name] = held
    # The `cd` into a variable the line stands under, as written; one per open subshell.
    variable_cd: str | None = None
    outer: list[str | None] = []
    for words in scanned:
        values = [value for _start, _end, value in words]
        if values == [_SUBSHELL_OPEN]:
            outer.append(variable_cd)
            continue
        if values == [_SUBSHELL_CLOSE]:
            variable_cd = outer.pop() if outer else variable_cd
            continue
        index = _command_index(values)
        if index is None:
            continue
        name = os.path.basename(values[index])
        arguments = values[index + 1 :]
        raw = text[words[index][0] : words[index][1]]
        variable = _VARIABLE_NAME.match(raw)
        if values[index] == "cd":
            target = next((w for w in words[index + 1 :] if not w[2].startswith("-")), None)
            if target is None:
                # ``cd `pwd`/x``: the backtick ended the command before its directory.
                if text[words[-1][1] :].lstrip(" \t").startswith("`"):
                    variable_cd = f"{CD_INTO_SUBSTITUTION} (`cd $(…)`)"
            else:
                written = text[target[0] : target[1]]
                if not written.startswith("'") and (
                    "$(" in written
                    or "`" in written
                    or (written.endswith("$") and text[target[1] : target[1] + 1] == "(")
                ):
                    variable_cd = f"{CD_INTO_SUBSTITUTION} (`cd $(…)`)"
                elif _VARIABLE_INSIDE.search(written) and not written.startswith("'"):
                    variable_cd = f"{CD_INTO_VARIABLE} (`cd {written}`)"
                elif os.path.isabs(target[2]):
                    variable_cd = None  # an absolute directory: the line is somewhere known again
        elif variable is not None:
            if is_build_command(assigned.get(variable.group(1), "")):
                return f"a variable holding the tool's name (`{raw}`)"
        elif name in BUILD_WORDS:
            if variable_cd is not None:
                return variable_cd
            found = _unquoted_variable(text, words[index + 1 :])
            if found is not None:
                return f"an unquoted variable among its arguments (`{found}`)"
        elif name in _SHELL_WORDS:
            if _shell_script_index(arguments) is None and _names_build(arguments):
                return f"a script file run by `{name}`"
        elif name == "find":
            action = _find_exec_build(arguments)
            if action is not None:
                return f"`find {action}`"
        elif name in _PARALLEL_WORDS:
            if _names_build(arguments):
                return f"the parallel runner `{name}`"
        elif name in _WRAPPER_WORDS:
            looked_up = name == "command" and any(
                value in _COMMAND_LOOKUP_OPTIONS for value in arguments
            )
            if not looked_up and _names_build(arguments):
                return f"the wrapper `{name}`"
    return None


def hidden_build_lines(command: str) -> list[str]:
    """The build each unreadable indirection of a line starts (`unreadable_build`), written as the
    plain command line it amounts to, in order: the words from the build
    tool's name on (`bash retry.sh 3 mvn -T 1C install` → `mvn -T 1C install`; `stdbuf`, `find
    -exec`, a script file), a quoted command line handed to a runner (`parallel 'mvn -f {} install'`),
    the value of a variable the line assigns a tool to with the words after it (`MVN=mvn; $MVN
    install`). What the install rule and the parallel-build rule read of such a line. A line with
    no such indirection has none."""
    if unreadable_build(command) is None:
        return []
    text = _unwrap(command)[0]
    scanned = _scan(text)
    if scanned is None:
        return []
    assigned: dict[str, str] = {}
    for words in scanned:
        for _start, _end, value in words:
            name, equals, held = value.partition("=")
            if equals and _ENV_ASSIGNMENT.match(value):
                assigned[name] = held
    lines: list[str] = []
    for words in scanned:
        values = [value for _start, _end, value in words]
        index = _command_index(values)
        if index is None:
            continue
        name = os.path.basename(values[index])
        arguments = values[index + 1 :]
        variable = _VARIABLE_NAME.match(text[words[index][0] : words[index][1]])
        if variable is not None:
            held = assigned.get(variable.group(1), "")
            if is_build_command(held):
                lines.append(" ".join([held, *(shlex.quote(a) for a in arguments)]))
            continue
        if name == "command" and any(value in _COMMAND_LOOKUP_OPTIONS for value in arguments):
            continue
        runs_arguments = (
            (name in _SHELL_WORDS and _shell_script_index(arguments) is None)
            or name == "find"
            or name in _PARALLEL_WORDS
            or name in _WRAPPER_WORDS
        )
        if not runs_arguments:
            continue
        for position, value in enumerate(arguments):
            if os.path.basename(value) in BUILD_WORDS:
                lines.append(" ".join(shlex.quote(a) for a in arguments[position:]))
                break
            if is_build_command(value):
                lines.append(value)
                break
    return lines


@lru_cache(maxsize=256)
def _scanned_words(command: str) -> tuple[tuple[str, ...], ...]:
    scanned = _scan(command)
    if scanned is None:
        # An unbalanced quote: split on the separators wherever they stand.
        return tuple(tuple(_split_words(s)) for s in _SIMPLE_COMMAND_SPLIT.split(command))
    return tuple(tuple(value for _start, _end, value in words) for words in scanned)


def _command_words(command: str, *, unwrap: bool = True) -> list[list[str]]:
    """The simple commands of a line, each as its words, quotes honoured: what
    every reader of this module iterates - with nested scripts read in place (`_unwrap`) - and,
    with `unwrap=False`, what a rule that reads the line as written iterates. Split by the
    quote-aware scan (`_scan`), so a quoted argument that holds a separator and a tool's name (a
    commit message, an echoed sentence: `git commit -m "fix; mvn test passes"`) is one word of its
    own command."""
    text = _unwrap(command)[0] if unwrap else command
    return [list(words) for words in _scanned_words(text)]


def is_build_command(command: str) -> bool:
    """Whether a shell command line runs a build: some simple command of it - after
    `cd … &&`, after an environment assignment, under `timeout`/`nice`, inside a subshell - has `mvn` or
    `mvnw` (any path prefix) as its command word, or `npm`, `npx`, `yarn` or
    `pnpm`. `grep mvn pom.xml`, `echo mvn`, `grep npm package.json` and `cat npm.log` do not. A build
    inside a nested shell's script (`bash -c 'mvn test'`), or handed to
    `eval` or `xargs`, is one too (`_unwrap`); a quoted mention of such a line is not."""
    for words in _command_words(command):
        index = _command_index(words)
        if index is not None and os.path.basename(words[index]) in BUILD_WORDS:
            return True
    return False


def newly_read_build(command: str) -> bool:
    """Whether a line holds a build only `_command_index` finds, not the simpler reader
    (`_plain_command_index`): some simple command
    whose command word is a build word behind a wrapping word's option value, its operand or a
    second wrapping word (`timeout -s KILL 300 npm test`, `nohup timeout 600 mvn test`); a build
    behind a timing prefix's output file or format, and one in an environment prefix's command
    string; a build behind a wrapping word spelled with a path (`/usr/bin/time -v mvn test`)
    and a package manager run through its interpreter by script path (`node
    .yarn/releases/yarn-4.9.1.cjs install`). The guard keeps a build rule's refusal of such a line
    outside its bound (`guardrails.hooks.NEWLY_READ_RULES`).
    """
    read = without_data_heredocs(command)
    for words in _command_words(read):
        index = _command_index(words)
        if (
            index is not None
            and os.path.basename(words[index]) in BUILD_WORDS
            and _plain_command_index(words) != index
        ):
            return True
    # A build in the command string of an environment prefix: `env -S 'npm test'`; a
    # manager run through its interpreter by script path.
    return _unwrap_all(read)[2]


def needs_build_lock(command: str, *, cwd: str | None = None) -> bool:
    """Whether a line is a build to the run's build lock: it runs a build
    (`is_build_command`), or starts one through an indirection no reader can follow
    (`unreadable_build`: `bash retry.sh 3 mvn …`, `$MVN …`, `find -exec mvn …`, `stdbuf mvn …`);
    the lock's key readers
    hold the whole tree for such a line. The body of a here-document that is a file's text is no
    command to the lock (`without_data_heredocs`). `cwd` is the directory the shell starts in, for
    a script the line writes by one spelling of its path and runs by the other."""
    command = without_data_heredocs(command, cwd=cwd)
    return is_build_command(command) or unreadable_build(command) is not None


def lock_reason(command: str) -> str | None:
    """What makes a line a build to the lock, for the lock's trace events:
    the build word of its first build command (`mvn`, `mvnw`, `npm`, ...; no path), else what
    stands between the line and a build no reader can follow (`unreadable_build`), else `None`.
    Reads what `needs_build_lock` reads, so a tool's name in a file's text is not one."""
    read = without_data_heredocs(command)
    for words in _command_words(read):
        index = _command_index(words)
        if index is not None and os.path.basename(words[index]) in BUILD_WORDS:
            return os.path.basename(words[index])
    return unreadable_build(read)


def without_data_heredocs(command: str, *, cwd: str | None = None) -> str:
    """A line without the bodies of the here-documents that feed a file writer
    (`HEREDOC_DATA_COMMANDS`): what the guard's rules judge and what the build lock reads.
    The body of a here-document fed to anything but a word that runs it as a
    script (`HEREDOC_SCRIPT_READERS`) is a file's text or a program's input: an interpreter's
    source (`python3 - <<EOF`), another writer's text (`sed … <<EOF > file`), a loop's input - none
    of it is read line by line as commands. A script file the line writes and then runs is read
    where it is run (`with_written_scripts`, which `cwd` is handed to)."""
    return with_written_scripts(
        command, elide_heredocs(command, except_for=HEREDOC_SCRIPT_READERS), cwd=cwd
    )


#: The command words that may run a here-document's body as a script: a
#: shell, and the words that run their arguments (a wrapper around a shell, `sudo bash <<EOF`).
#: A body fed to any other word - `cat`, `tee`, an interpreter, another writer - runs no command.
HEREDOC_SCRIPT_READERS = _SHELL_WORDS | _INDIRECTION_WORDS | _WRAPPER_WORDS | _PARALLEL_WORDS


_WRITING_REDIRECT = re.compile(r"^\d*(?:>>?|>\|)$")
_SOURCE_WORDS = frozenset({".", "source"})


def _moved(current: str, outer: list[str], words: Sequence[str]) -> str:
    """The directory a line is in after one simple command (`commands_in_place`'s rule): a `cd`
    moves it, a subshell's `cd` lasts until the subshell closes (`outer`: the directories of the
    subshells still open)."""
    if list(words) == [_SUBSHELL_OPEN]:
        outer.append(current)
        return current
    if list(words) == [_SUBSHELL_CLOSE]:
        return outer.pop() if outer else current
    index = _command_index(list(words))
    if index is None or words[index] != "cd":
        return current
    targets = [word for word in words[index + 1 :] if not word.startswith("-")]
    return _join_dir(current, targets[0]) if targets else "~"


def _directory_at(text: str) -> str:
    """The directory a line has reached at the end of `text`, `.` where it starts."""
    current = "."
    if "cd" not in text:
        return current
    outer: list[str] = []
    for words in _scanned_words(text):
        current = _moved(current, outer, words)
    return current


def _script_key(path: str, current: str, cwd: str | None) -> str:
    """One name for a script file however the line spells it: `path` taken
    from the directory the line had reached (`current`, relative to where the shell starts), and
    from `cwd` - the directory the shell starts in - when the reader knows it, so `run.sh` and
    `/workspace/run.sh` are one file there. A path under `~` or a variable is kept as written: it
    equals only the same spelling from the same place."""
    full = os.path.normpath(path) if path.startswith("~") else _join_dir(current, path)
    if cwd and not os.path.isabs(full) and not full.startswith(("~", "$")):
        full = _join_dir(cwd, full)
    return full


def _written_scripts(command: str, cwd: str | None = None) -> dict[str, str]:
    """The files a line writes from a here-document (`cat > run.sh <<EOF`, `cat <<EOF > run.sh`,
    `tee run.sh <<EOF`; `HEREDOC_DATA_COMMANDS`), each with its body, by the path the
    line had reached when it wrote it (`_script_key`: every `cd` before the here-document
    moves it) - the normalised spelling for a line that changes no directory.
    """
    written: dict[str, str] = {}
    if "<<" not in command:
        return written
    lines = command.split("\n")
    before: list[str] = []  # the line so far, here-document bodies left out
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        match = _HEREDOC_OPEN.search(line)
        if match is None:
            before.append(line)
            continue
        end = index
        while end < len(lines) and (
            lines[end].lstrip("\t") if match.group("dash") else lines[end]
        ) != match.group("word"):
            end += 1
        feeder = _feeder(line[: match.start()])
        if feeder is not None and os.path.basename(feeder) in HEREDOC_DATA_COMMANDS:
            tokens = _tokens(line)
            target = next(
                (
                    tokens[position + 1]
                    for position, token in enumerate(tokens[:-1])
                    if _WRITING_REDIRECT.match(token)
                ),
                None,
            )
            if os.path.basename(feeder) == "tee":
                # `tee`'s file is its operand; a redirection beside it only takes its output
                # (`tee run.sh <<EOF >/dev/null`).
                for words, _backgrounded in _simple_commands(line):
                    position = _command_index(words)
                    if position is not None and os.path.basename(words[position]) == "tee":
                        target = next(
                            (w for w in words[position + 1 :] if not w.startswith("-")), target
                        )
            if target is not None:
                current = _directory_at("\n".join([*before, line[: match.start()]]))
                written[_script_key(target, current, cwd)] = "\n".join(lines[index:end])
        before.append(line)
        index = min(end + 1, len(lines))
    return written


def _script_file_run(words: list[str]) -> str | None:
    """The script file one simple command runs, normalised, or `None`: a shell's first operand
    (`bash -x run.sh`), what `.`/`source` reads, a command word that is a path (`./run.sh`)."""
    index = _command_index(words)
    if index is None:
        return None
    name = words[index]
    arguments = words[index + 1 :]
    if os.path.basename(name) in _SHELL_WORDS:
        if _shell_script_index(arguments) is not None:
            return None
        position = 0
        while position < len(arguments):
            if arguments[position] in _SHELL_VALUE_OPTIONS:
                position += 2
            elif arguments[position].startswith(("-", "+")):
                position += 1
            else:
                return os.path.normpath(arguments[position])
        return None
    if name in _SOURCE_WORDS:
        return os.path.normpath(arguments[0]) if arguments else None
    return os.path.normpath(name) if "/" in name else None


#: The two words that write their arguments: `echo … > file`, `printf … > file`.
_ECHO_WORDS = frozenset({"echo", "printf"})
_ECHO_OPTION = re.compile(r"^-[neE]+$")
_WRITING_WORD = re.compile(r"^\d*(?P<operator>>>?|>\|)(?P<target>.*)$")


def _echo_written(
    text: str,
    words: list[_Word],
    written: dict[str, str],
    current: str = ".",
    cwd: str | None = None,
) -> None:
    """Record what one `echo` / `printf` simple command writes to a file (`> file`, `>> file`
    appends to what the line wrote before), by its path from the directory the line is in
    (`_script_key`): its words as the text they print, a `\\n` read as the line break `printf` and
    `echo -e` make of it."""
    values = [value for _start, _end, value in words]
    index = _command_index(values)
    if index is None or values[index] not in _ECHO_WORDS:
        return
    printed: list[str] = []
    target: str | None = None
    append = False
    position = index + 1
    while position < len(words):
        start, _end, value = words[position]
        redirect = _WRITING_WORD.match(value) if text[start] not in "'\"" else None
        if redirect is not None:
            append = redirect.group("operator") == ">>"
            target = redirect.group("target")
            if not target and position + 1 < len(words):
                position += 1
                target = words[position][2]
        elif not (values[index] == "echo" and not printed and _ECHO_OPTION.match(value)):
            printed.append(value)
        position += 1
    if not target:
        return
    if values[index] == "printf" and printed:
        body = printed[0]
        for argument in printed[1:]:
            body = body.replace("%s", argument, 1)
    else:
        body = " ".join(printed)
    body = body.replace("\\n", "\n")
    path = _script_key(target, current, cwd)
    written[path] = f"{written[path]}\n{body}" if append and path in written else body


def with_written_scripts(command: str, read: str | None = None, *, cwd: str | None = None) -> str:
    """`read` - `command` as a rule reads it (some here-document bodies elided; `command` itself
    when not given) - with every script file the line writes and then runs read where it is run:
    the words that run it (`bash run.sh`, `./run.sh`, `. run.sh`;
    `_script_file_run`) replaced by the file's text in a subshell, comment lines left out. A file is
    written from a here-document fed to a file writer (`_written_scripts`) or by `echo` / `printf …
    > file` (`>>` appends). So every reader of this module, the guard's rules and the build lock
    judge `cat > run.sh <<EOF … EOF; bash run.sh` like the script's lines typed. A file that is
    written and not run stays text; a line that writes none is returned identical.

    The write and the run are matched by the file, not by its spelling
    (`_script_key`): each is placed in the directory the line had reached - every `cd` moves it, a
    subshell's `cd` ends with it - so `cd a && cat > run.sh <<EOF … EOF` then `cd .. && bash
    a/run.sh` is read, and `cat > run.sh …` then `cd b && bash run.sh` - another file of that name
    - is not. With `cwd`, the directory the shell starts in (the build lock's readers know it), an
    absolute spelling is the same file as the relative one; without it an absolute path matches
    through an absolute `cd` or its own spelling only."""
    text = command if read is None else read
    if ">" not in command:
        return text
    scanned = _scan(text)
    if scanned is None:
        return text
    cwd = os.path.normpath(cwd) if cwd else None
    written = _written_scripts(command, cwd)
    edits: list[tuple[int, int, str]] = []
    current = "."
    outer: list[str] = []
    for words in scanned:
        values = [value for _start, _end, value in words]
        _echo_written(text, words, written, current, cwd)
        here = current
        current = _moved(current, outer, values)
        if not written:
            continue
        index = _command_index(values)
        run = _script_file_run(values)
        body = None if run is None else written.get(_script_key(run, here, cwd))
        if index is None or body is None:
            continue
        lines = [line for line in body.split("\n") if not line.lstrip().startswith("#")]
        edits.append((words[index][0], words[-1][1], "( " + "\n".join(lines) + "\n)"))
    for start, end, replacement in reversed(edits):
        text = text[:start] + replacement + text[end:]
    return text


#: The words that detach a command from the shell that started it: `nohup`
#: (ignores SIGHUP; a prefix, so `_command_index` already skips it), `setsid` (a new session), `disown`
#: (the builtin, after `&`). Any of them around a build is a backgrounded build whether or not `&` follows.
_BACKGROUND_WRAPPERS: frozenset[str] = _configured("background_wrappers")
#: What `shlex` with `punctuation_chars` splits one command line on: the operators it
#: emits as their own tokens. `&` alone is the background operator; `&&` is a list.
_OPERATORS = frozenset({"&&", "||", "|&", ";", ";;", "|", "&", "(", ")", "\n"})
_REDIRECT_OPERATOR = re.compile(r"^(?:\d*|&)(?:>>?|<<?|>&|<&|>\||&>>?)$")
_PUNCTUATION_RUN = re.compile(r"^[();<>|&]+$")
#: The two-character operators, read before the single characters when a punctuation run is split.
_TWO_CHAR_OPERATORS = ("&&", "||", "|&", ">>", "<<", ">&", "<&", "&>", ">|", ";;")


#: A line continuation: a backslash that is not itself escaped, then a line break.
_CONTINUATION = re.compile(r"(?<!\\)((?:\\\\)*)\\\n")


def _split_punctuation(run: str) -> list[str]:
    """`&)` → `&`, `)`; `2>&1`'s `>&` stays one; `&&` stays one."""
    out: list[str] = []
    position = 0
    while position < len(run):
        pair = run[position : position + 2]
        if pair in _TWO_CHAR_OPERATORS:
            out.append(pair)
            position += 2
        else:
            out.append(run[position])
            position += 1
    return out


def _tokens(command: str, *, newlines: bool = False) -> list[str]:
    """`command` as shell tokens with the list, pipe, background and redirection operators as tokens of
    their own and quotes honoured - `shlex` with `punctuation_chars` - so an `&` inside quotes is text and
    `2>&1` is `2`, `>&`, `1`. An unbalanced quote falls back to whitespace words with a trailing `&`
    split off, which is what `is_build_command`'s split also does with such a line. With `newlines`
    an unquoted line break is a token of its own - the operator it is - instead
    of white space, so the commands of a script of several lines are read apart. A backslash
    before a line break continues the command: the pair is taken out first, as the shell
    does, so `mvn test \\` + an indented next line is one command - `shlex` kept the escaped line
    break, as an operator between blanks or as a character of a word, and a `&` after the
    continued command belonged to its last words only."""
    if "\\\n" in command:
        command = _CONTINUATION.sub(r"\1", command)
    try:
        tokens: list[str] = []
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        if newlines:
            lexer.whitespace = " \t\r"
        for token in lexer:
            # A run of punctuation is one token to `shlex` (`&)`, `|&`, `;;`): split it into operators.
            tokens.extend(_split_punctuation(token) if _PUNCTUATION_RUN.match(token) else [token])
        return tokens
    except ValueError:
        words: list[str] = []
        for word in command.split():
            if word != "&" and word.endswith("&") and not word.endswith("&&"):
                words.extend([word[:-1], "&"])
            else:
                words.append(word)
        return words


def _simple_commands(command: str, *, newlines: bool = False) -> list[tuple[list[str], bool]]:
    """Every simple command of a line as (its words, operators and redirection targets dropped, whether
    a top-level `&` ends it); with `newlines`, a line break ends a command (`_tokens`)."""
    commands: list[tuple[list[str], bool]] = []
    words: list[str] = []
    skip_target = False
    for token in _tokens(command, newlines=newlines):
        if token in _OPERATORS:
            if words:
                commands.append((words, token == "&"))
                words = []
            elif token == "&" and commands:
                # `mvn test > log &` after the fallback split, or a `)` then `&` around a subshell.
                last_words, _ = commands[-1]
                commands[-1] = (last_words, True)
            skip_target = False
            continue
        if _REDIRECT_OPERATOR.match(token):
            skip_target = True
            continue
        if skip_target:
            skip_target = False
            continue
        words.append(token)
    if words:
        commands.append((words, False))
    return commands


def _runs_build(words: list[str]) -> bool:
    """Whether one simple command's words run a build: the command word is a build word, or it is a
    shell whose script (`shell_script_of`: `-c`, `-lc`, `-o pipefail -c`) is itself a build line
    (`bash -c 'mvn test; …'`)."""
    split = _env_split_string(words)
    if split is not None:
        # `env -S 'npm test' &`: the string's words in the option's place.
        first, last, string = split
        quoted = [shlex.quote(word) for word in words]
        return is_build_command(" ".join([*quoted[:first], string, *quoted[last + 1 :]]))
    index = _command_index(words)
    if index is None:
        return False
    if os.path.basename(words[index]) in BUILD_WORDS:
        return True
    if _interpreted_manager(words, index) is not None:
        return True  # `nohup node .yarn/releases/yarn-4.9.1.cjs install &`
    script = shell_script_of(words)
    if script is None and words[index] == "eval":
        script = " ".join(words[index + 1 :])  # `eval`'s words are a command line
    return script is not None and (is_build_command(script) or is_background_command(script))


def is_background_command(command: str) -> bool:
    """Whether a shell command line backgrounds a build or test run: some simple command of it
    runs a build - a build word (`BUILD_WORDS`) at its
    command position, or a shell's `-c` script that does - and is detached from the shell's timeout by
    `nohup`/`setsid`/`disown` or by a top-level `&` after it - or a
    foreground shell's `-c` script itself backgrounds a build (`bash -c 'mvn test &'`), or the words
    of an `eval` do (`eval 'mvn test &'`), or a script
    file the line itself writes from a here-document and then runs does (`cat > run.sh <<EOF … EOF`
    then `bash run.sh`). `&&` is a list, an `&` inside quotes is
    text, `2>&1` is a redirection. A backgrounded command that builds nothing (`sleep 5 &`, `tail -f …
    &`, `nohup sleep 60 &`) is not one, and neither is `echo nohup`. A backgrounded build runs
    outside the build lock and the tool's timeout: `nohup mvn … &`, `nohup bash -c 'mvn -o -fae test …'
    >/dev/null 2>&1 & echo started`."""
    # A line break ends a command, so a script of several lines - the body of a
    # here-document fed to a shell, a `-c` script - is read command by command; the body of a
    # here-document that is a file's text (`cat`, `tee`) runs nothing and is not read.
    script_text = without_data_heredocs(command)
    # A script file the same line writes from a here-document and then runs is read
    # where it is run; one that is written and not run stays a file's text.
    written = _written_scripts(command)
    for words, backgrounded in _simple_commands(script_text, newlines=True):
        if not words:
            continue
        if written:
            body = written.get(_script_file_run(words) or "")
            if body is not None and is_background_command(body):
                return True
        wrapped = any(
            (os.path.basename(word) if "/" in word else word) in _BACKGROUND_WRAPPERS
            for word in words[: (_command_index(words) or 0) + 1]
            if not _ENV_ASSIGNMENT.match(word)
        )
        if (backgrounded or wrapped) and _runs_build(words):
            return True
        # A shell in the foreground whose script detaches its own build: `bash -c 'mvn
        # test &'` returns at once and the build runs on, outside the lock and the timeout.
        script = shell_script_of(words)
        position = _command_index(words)
        if script is None and position is not None and words[position] == "eval":
            script = " ".join(words[position + 1 :])  # a build backgrounded inside `eval`
        if script is not None and is_background_command(script):
            return True
    return False


def _build_arguments(words: list[str], build_words: frozenset[str]) -> tuple[str, list[str]] | None:
    """The build word one simple command runs (its basename) and the words it hands to it, or `None` when
    the command runs none of `build_words`. The same command-word rule as `is_build_command`."""
    index = _command_index(words)
    if index is None:
        return None
    tool = os.path.basename(words[index])
    if tool not in build_words:
        return None
    return tool, words[index + 1 :]


def _maven_arguments(words: list[str]) -> list[str] | None:
    """The words one simple command hands to Maven - everything after its `mvn`/`mvnw` word - or `None`
    when the segment runs no Maven build (a Node build included: the Maven readers see Maven lines only).
    """
    found = _build_arguments(words, MAVEN_WORDS)
    return None if found is None else found[1]


def _node_arguments(words: list[str]) -> tuple[str, list[str]] | None:
    """`_maven_arguments`'s shape for the Node words: the tool (`npm`, `npx`, `yarn`,
    `pnpm`) and the words after it, or `None` when the segment runs no Node build."""
    return _build_arguments(words, NODE_WORDS)


def maven_phases(command: str) -> frozenset[str]:
    """The lifecycle phases and plugin goals every Maven simple command of `command` names:
    the words after a `mvn`/`mvnw` word that are not options (`-o`, `-am`, `-DskipTests`,
    `--projects=a`), not the values of the value-taking options (`VALUE_OPTIONS`: `-pl a,b`, `-T 2`,
    `-f x/pom.xml`, `-D key=value`), not a shell redirection or its file, and not past a backgrounding
    `&`. `mvn -T 2 -pl a,b -am clean test` → `{clean, test}`; `mvn -f x/pom.xml help:evaluate` →
    `{help:evaluate}`; a line that runs no build names nothing."""
    phases: set[str] = set()
    for words in _command_words(command):
        arguments = _maven_arguments(words)
        if arguments is None:
            continue
        skip_value = False
        for word in arguments:
            if skip_value:
                skip_value = False
                continue
            if word == _BACKGROUND:
                break
            if word in VALUE_OPTIONS:
                skip_value = True
                continue
            if word.startswith("-"):
                continue
            redirection = _REDIRECTION.match(word)
            if redirection is not None:
                skip_value = redirection.group("target") == "" and redirection.group("dup") is None
                continue
            phases.add(word)
    return frozenset(phases)


#: Maven's thread-count option: `-T 1C`, `-T1C`, `--threads 2`, `--threads=2`.
_MAVEN_THREADS_FLAGS = ("-T", "--threads")


def maven_threads_of(arguments: list[str]) -> str | None:
    """The value of the first `-T`/`--threads` among the words one Maven build is handed
    - `1C`, `2` - or `None` when it names none: `maven_threads`' reader for one build, so a
    rule can judge each build of a line on its own (`build_invocations`)."""
    for position, word in enumerate(arguments):
        if word == _BACKGROUND:
            break
        if word in _MAVEN_THREADS_FLAGS:
            return arguments[position + 1] if position + 1 < len(arguments) else ""
        if word.startswith("--threads="):
            return word.split("=", 1)[1]
        if word.startswith("-T") and len(word) > 2 and word[2].isdigit():
            return word[2:]
    return None


def maven_threads(command: str) -> str | None:
    """The value of the first `-T`/`--threads` a Maven simple command of `command` is handed
    - `1C`, `2` - or `None` when no Maven build of the line names one. Read from Maven's own
    words (`_maven_arguments`), so `tar -T list` and `echo mvn -T 2` name none."""
    for words in _command_words(command):
        arguments = _maven_arguments(words)
        if arguments is None:
            continue
        threads = maven_threads_of(arguments)
        if threads is not None:
            return threads
    return None


def is_maven_install_command(command: str) -> bool:
    """Whether a shell command line asks Maven to install or deploy: a phase in
    `INSTALL_PHASES`, or a goal whose last `:` segment is one under an install/deploy plugin prefix
    (`install:install`, `deploy:deploy`, `org.apache.maven.plugins:maven-install-plugin:3.1.2:install`).
    Classified through the same simple-command split as `is_build_command`, so `nohup mvn -q install &`,
    `timeout 600 mvn install`, `env FOO=1 mvn deploy:deploy` and `cd /workspace && mvn -pl x install`
    are installs, and `echo mvn install`, `grep install pom.xml`, `mvn -pl install-service test` and
    `mvn help:evaluate` are not."""
    for phase in maven_phases(command):
        if phase in INSTALL_PHASES:
            return True
        if ":" in phase:
            *prefixes, goal = phase.split(":")
            if goal in INSTALL_PHASES and any(p in _INSTALL_PLUGIN_PREFIXES for p in prefixes):
                return True
    return False


def _node_positionals(
    arguments: list[str], tool: str | None = None
) -> tuple[list[str], frozenset[str]]:
    """A Node command's positional words (the subcommand and its arguments) and its option words: the
    values of `_NODE_VALUE_OPTIONS`, a redirection and its file, and everything past a backgrounding `&`
    are neither. With the `tool`, an option that is a flag under it takes no value
    (`_NODE_FLAGS_BY_TOOL`)."""
    flags = _NODE_FLAGS_BY_TOOL.get(tool or "", frozenset())
    positionals: list[str] = []
    options: set[str] = set()
    skip_value = False
    for word in arguments:
        if skip_value:
            skip_value = False
            continue
        if word == _BACKGROUND:
            break
        if word in _NODE_VALUE_OPTIONS and word not in flags:
            options.add(word)
            skip_value = True
            continue
        if word.startswith("-"):
            options.add(word)
            continue
        redirection = _REDIRECTION.match(word)
        if redirection is not None:
            skip_value = redirection.group("target") == "" and redirection.group("dup") is None
            continue
        positionals.append(word)
    return positionals, frozenset(options)


def is_node_install_command(command: str) -> bool:
    """Whether a shell command line publishes, links or installs globally with a Node package manager:
    `npm publish`, `npm install -g|--global <pkg>` (and the install aliases, the flag
    anywhere), `npm link`, `yarn global add`, `yarn link`, `yarn npm publish` (and yarn 1's `yarn publish`),
    the same forms under `pnpm`. A local `npm install`/`ci`, a script run (`npm run publish` runs a script),
    an `npx` and a Maven line are not. The same simple-command split as `is_build_command`."""
    for words in _command_words(command):
        found = _node_arguments(words)
        if found is None:
            continue
        tool, arguments = found
        if tool == "npx":
            continue
        positionals, options = _node_positionals(arguments, tool)
        if not positionals:
            continue
        subcommand = positionals[0]
        if tool == "yarn":
            if subcommand in ("link", "publish"):
                return True
            if positionals[:2] in (["global", "add"], ["npm", "publish"]):
                return True
            continue
        if subcommand in _NODE_INSTALL_ALONE:
            return True
        if subcommand in _NODE_INSTALL_SUBCOMMANDS and options & _NODE_GLOBAL_FLAGS:
            return True
    return False


def is_install_command(command: str) -> bool:
    """Whether a shell command line installs somewhere other than the run's own tree: a Maven `install`/
    `deploy` (`is_maven_install_command`) or a Node publish/link/global install
    (`is_node_install_command`). The guardrails refuse each through its own toolchain's rule
    (`guardrails/hooks.install_violation`); this union is for a reader that asks the toolchain-free
    question."""
    return is_maven_install_command(command) or is_node_install_command(command)


def _join_dir(base: str, path: str) -> str:
    """`path` taken from `base`: itself when absolute, else joined; normalised (`./a/` → `a`, `a/../b` →
    `b`)."""
    return os.path.normpath(path if os.path.isabs(path) else os.path.join(base, path))


def _under_cwd(directory: str, cwd: str) -> str | None:
    """`directory` relative to `cwd` when both are absolute and the first lies under the second (`.` when
    they are the same directory), else `None`. Textually first -
    `/workspace/scratch/z` under `/workspace` → `scratch/z` - then with both sides
    resolved through `os.path.realpath`, so a directory quoted by its real path under a cwd that is a link
    to it reads as the workspace's: on AgentCore the session's cwd is the `/workspace` link
    while a child writes `cd /mnt/aa/runs/<inv>/wt-x-1/scratch/<repo> && npm ci …`.
    The other way round (a linked path under a
    real cwd) reads the same. A path that does not exist resolves to its normalised self; a relative
    side is never resolved (the answer would depend on the process's
    own cwd)."""
    if not (os.path.isabs(directory) and os.path.isabs(cwd)):
        return None
    for below, above in ((directory, cwd), (os.path.realpath(directory), os.path.realpath(cwd))):
        if below == above or below.startswith(above.rstrip("/") + "/"):
            return os.path.relpath(below, above)
    return None


#: A `for` loop's value that is a word written on the line: no expansion, no
#: glob, no brace list, no quote - what the shell hands the body unchanged.
_LITERAL_LOOP_VALUE = re.compile(r"^[A-Za-z0-9_./:@%+=,-]+$")
_LOOP_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
#: The most values one loop is written out for, and the longest line the writing-out may make.
_MAX_LOOP_VALUES = 32
_MAX_UNROLLED_CHARS = 20_000
#: The reserved words that may stand before `for` or `done` in one simple command (`do for …`).
_BEFORE_LOOP_WORD = frozenset({"do", "then", "else", "elif", "if", "{", "!"})
_LOOP_WORDS = frozenset({"for", "while", "until", "select"})


def _loop_word(text: str, words: list[_Word]) -> _Word | None:
    """The first word of a simple command after the reserved words that may precede a loop's
    (`_BEFORE_LOOP_WORD`), when it is written unquoted; `None` otherwise."""
    for start, end, value in words:
        if text[start:end] != value:
            return None
        if value not in _BEFORE_LOOP_WORD:
            return start, end, value
    return None


def _loop_body(text: str, scanned: list[list[_Word]], header: int) -> tuple[int, int, int] | None:
    """Where the body of the `for` loop whose header is command `header` starts and ends in the
    text, and where its `done` ends: from the first `do` after the header to the `done` that
    closes it, loops inside counted. `None` when either is missing."""
    opening = next(
        (
            position
            for position in range(header + 1, len(scanned))
            if text[scanned[position][0][0] : scanned[position][0][1]] == "do"
        ),
        None,
    )
    if opening is None:
        return None
    depth = 1
    for position in range(opening, len(scanned)):
        word = _loop_word(text, scanned[position])
        if word is None:
            continue
        if word[2] in _LOOP_WORDS:
            depth += 1
        elif word[2] == "done":
            depth -= 1
            if depth == 0:
                return scanned[opening][0][1], word[0], word[1]
    return None


def _uses(body: str, name: str) -> bool:
    return re.search(rf"\$(?:{name}(?![A-Za-z0-9_])|\{{{name}[^A-Za-z0-9_])", body) is not None


def _unroll_once(text: str, unknown: list[str] | None) -> str | None:
    """`text` with its first `for` loop over literal values written out - the body once per
    value, the variable replaced - or `None` when it holds none. With `unknown`, the variable of
    each loop left as written whose body runs a build that uses it is appended instead."""
    scanned = _scan(text)
    if scanned is None:
        return None
    for header, command in enumerate(scanned):
        # `do for t in A B`: the loop's words start after the reserved word that precedes them.
        lead = 0
        while lead < len(command) and (
            command[lead][2] in _BEFORE_LOOP_WORD
            and text[command[lead][0] : command[lead][1]] == command[lead][2]
        ):
            lead += 1
        words = command[lead:]
        raw = [text[start:end] for start, end, _value in words]
        if len(words) < 2 or raw[0] != "for" or not _LOOP_NAME.match(raw[1]):
            continue
        name = raw[1]
        found = _loop_body(text, scanned, header)
        body = text[found[0] : found[1]] if found is not None else text[words[-1][1] :]
        values = [value for _start, _end, value in words[3:]]
        literal = (
            found is not None
            and len(words) > 3
            and raw[2] == "in"
            and len(values) <= _MAX_LOOP_VALUES
            and all(_LITERAL_LOOP_VALUE.match(value) for value in raw[3:])
            # the header ends where its `do` begins: no substitution stands between them
            and header + 1 < len(scanned)
            and text[scanned[header + 1][0][0] : scanned[header + 1][0][1]] == "do"
            # the body leaves the variable as the loop set it, and uses it as `$m` or `${m}`
            and re.search(rf"(?<![\w$]){name}=|\bread\b[^;|&\n]*\b{name}\b", body) is None
            and re.search(rf"\bfor\s+{name}\s", body) is None
            and re.search(rf"\$\{{[#!]?{name}[^A-Za-z0-9_}}]", body) is None
            and re.search(rf"\$\{{[#!]{name}\}}", body) is None
        )
        if unknown is not None:
            if not literal and _uses(body, name) and is_build_command(body):
                unknown.append(name)
            continue
        if not literal or found is None:
            continue
        plain = body.strip()
        plain = plain[:-1].rstrip() if plain.endswith(";") and not plain.endswith(";;") else plain
        variable = re.compile(rf"\$(?:{name}(?![A-Za-z0-9_])|\{{{name}\}})")
        # A literal value holds no backslash (`_LITERAL_LOOP_VALUE`): it is its own replacement.
        passes = [variable.sub(value, plain) for value in values]
        return text[: words[0][0]] + "\n".join(passes) + text[found[2] :]
    return None


@lru_cache(maxsize=256)
def unrolled_loops(command: str) -> tuple[str, tuple[str, ...]]:
    """A line with each `for` loop over values written on it read as its body once per value,
    and the variables of the loops left as written whose body runs a build
    that uses them.

    `for m in mod-a mod-b; do mvn -o -q -pl $m test; done` reads as `mvn -o -q -pl mod-a test`
    then `mvn -o -q -pl mod-b test`; `for d in x y; do (cd $d && npm test); done` as the two
    subshells - so the scope rule judges every iteration's module or directory on its own
    (`guardrails/hooks.scope_violation`) instead of refusing the variable: such a line is how a
    child runs the tests of the few things it touched.

    Written out: a loop whose values are plain words (`_LITERAL_LOOP_VALUE`: no variable, glob,
    brace list, substitution or quote), at most `_MAX_LOOP_VALUES` of them, and whose body uses
    the variable as `$m` or `${m}` and does not set it; a loop inside another, innermost values
    last. Left as written - and named, when its body runs a build that uses the variable - any
    other loop: `for m in $MODS`, `for d in scratch/*/`, `for f in $(ls)`, a body that trims
    (`${d%/}`) or reassigns the variable. A line whose quotes do not balance and a line with no
    `for` are returned as written.

    A loop inside a nested shell's script is read the same way when the script is one
    single-quoted word: `bash -c 'for d in a b; do (cd $d && npm test); done'` keeps its
    shell and its quotes around the script written out, so every reader finds the iterations
    where it finds a nested build (`_unwrap`). A double-quoted script is written out too when the
    loop's variable is
    escaped in it (`bash -c "for d in a b; do (cd \\$d && npm test); done"`): the outer shell
    hands `$d` to the nested one, which sets it (`_double_quoted_script`). Any other double-quoted
    script is left as written - the outer shell expands its `$d` before the loop ever sets it."""
    if not re.search(r"\bfor\b", command):
        return command, ()
    text = command
    for _pass in range(_MAX_LOOP_VALUES):
        unrolled = _unroll_once(text, None)
        if unrolled is None or len(unrolled) > _MAX_UNROLLED_CHARS:
            break
        text = unrolled
    unknown: list[str] = []
    _unroll_once(text, unknown)
    if _NESTING_HINT.search(text):
        text = _unroll_nested(text, unknown)
    return text, tuple(dict.fromkeys(unknown))


#: What stands for a `$` the *outer* shell expands inside a double-quoted nested script while
#: the script is read as the nested shell receives it: no shell word holds it, and no
#: loop value or variable use matches it.
_OUTER_EXPANSION = "\x01"
#: What a double-quoted nested script may not hold to be read: a backslash that
#: escapes anything but `$`, a double quote, a backtick - the reader models one escape.
_UNREAD_IN_DOUBLE_QUOTES = re.compile(r'\\(?!\$)|["`\x01]')


def _double_quoted_script(written: str) -> str | None:
    """The script a nested shell receives from one double-quoted word, or
    `None` when the word is not one the reader models: each escaped `\\$` is the nested shell's
    `$`, each unescaped `$` is the outer shell's expansion and is kept opaque
    (`_OUTER_EXPANSION`) - so a loop whose variable the outer shell expands (`"for d in a b; do
    cd $d …"`) uses no variable the nested loop sets and is left as written, and one whose
    values the outer shell supplies (`for d in $REPOS`) holds no literal value. `None` too for a
    word with no escaped `$`: nothing in it is the nested shell's to set."""
    if len(written) < 2 or not (written.startswith('"') and written.endswith('"')):
        return None
    raw = written[1:-1]
    if "\\$" not in raw or _UNREAD_IN_DOUBLE_QUOTES.search(raw):
        return None
    return re.sub(
        r"\\\$|\$", lambda found: "$" if found.group() == "\\$" else _OUTER_EXPANSION, raw
    )


def _unroll_nested(text: str, unknown: list[str]) -> str:
    """`unrolled_loops` over the script of each nested shell of a line: a `-c` script
    written as one single-quoted word is replaced by itself with its literal loops written out
    (a single-quoted word holds no quote, so the result is quoted the same way); the variables
    of its unknown loops are appended to `unknown`. A script written as one double-quoted word
    whose loop variable is escaped is read the same way and written back with its escapes
    (`_double_quoted_script`). Any other spelling is left as written."""
    scanned = _scan(text)
    if scanned is None:
        return text
    edits: list[tuple[int, int, str]] = []
    for words in scanned:
        values = [value for _start, _end, value in words]
        index = _command_index(values)
        if index is None or os.path.basename(values[index]) not in _SHELL_WORDS:
            continue
        script = _shell_script(words[index + 1 :])
        if script is None:
            continue
        written = text[script[0] : script[1]]
        if written == f"'{script[2]}'":
            inner, names = unrolled_loops(script[2])
            unknown.extend(names)
            if inner != script[2] and len(inner) <= _MAX_UNROLLED_CHARS:
                edits.append((script[0], script[1], f"'{inner}'"))
            continue
        nested = _double_quoted_script(written)
        if nested is None:
            continue
        inner, names = unrolled_loops(nested)
        unknown.extend(names)
        if inner != nested and len(inner) <= _MAX_UNROLLED_CHARS:
            again = inner.replace("$", "\\$").replace(_OUTER_EXPANSION, "$")
            edits.append((script[0], script[1], f'"{again}"'))
    for start, end, replacement in reversed(edits):
        text = text[:start] + replacement + text[end:]
    return text


#: `read`'s options that take a separate value: the word after one is not a variable's name.
_READ_VALUE_OPTIONS = frozenset({"-d", "-n", "-N", "-p", "-t", "-u", "-i", "-a"})


@lru_cache(maxsize=256)
def read_loops(command: str) -> tuple[str, ...]:
    """The variables of the `while read` loops of a line whose body runs a build that uses them:
    `while read m; do mvn -o -q -pl $m test; done < modules.txt`, `cat
    dirs.txt | while IFS= read -r d; do (cd $d && npm test); done`, also inside a nested
    shell's script. The values such a loop reads come from a file or a pipe, so no reader can
    write it out (`unrolled_loops` reads a `for` loop over values written on the line) and the
    scope rule refuses the variable; the refusal names the form that is read
    (`guardrails/hooks.WHILE_READ_SENTENCE`). A loop that reads nothing (`while sleep 5`), one
    whose body runs no build or does not use the variable, and a quoted mention are not named."""
    if not re.search(r"\bwhile\b", command) or not re.search(r"\bread\b", command):
        return ()
    text = _unwrap(command)[0]
    scanned = _scan(text)
    if scanned is None:
        return ()
    found: list[str] = []
    for header, words in enumerate(scanned):
        opening = _loop_word(text, words)
        if opening is None or opening[2] != "while":
            continue
        rest = [value for start, _end, value in words if start > opening[0]]
        while rest and _ENV_ASSIGNMENT.match(rest[0]):
            rest = rest[1:]  # `while IFS= read -r line`
        if not rest or rest[0] != "read":
            continue
        names: list[str] = []
        skip = False
        for word in rest[1:]:
            if skip:
                skip = False
            elif word.startswith("-"):
                skip = word in _READ_VALUE_OPTIONS
            elif _LOOP_NAME.match(word):
                names.append(word)
        body = _loop_body(text, scanned, header)
        if body is None or not names:
            continue
        inside = text[body[0] : body[1]]
        if is_build_command(inside):
            found.extend(name for name in names if _uses(inside, name))
    return tuple(dict.fromkeys(found))


def build_scope_dir(command: str, cwd: str) -> str:
    """The directory the first build simple command of a line runs in, relative to
    `cwd`: every `cd <dir>` before it on the same line moves the directory, and the build's own
    `--prefix <dir>`/`--prefix=<dir>`, `-C <dir>`, yarn's `--cwd`, pnpm's `--dir` name it from there;
    `.` when nothing does, or when the line builds nothing. Normalised like a module - no leading `./`,
    no trailing `/`, `..` folded; an absolute directory under `cwd` is made relative to it - textually,
    or with both sides resolved through `os.path.realpath`, so a real path
    under a linked cwd (AgentCore's `/workspace` link against a child's EFS path) is the workspace's too
    (`_under_cwd`); any other path (`/tmp/x`, `..`, `~`) is returned as given, so the caller sees it is
    not the workspace's.

    `cd scratch/ml-api-adapter && npm run test:unit` → `scratch/ml-api-adapter`; `npm --prefix scratch/x
    test` → `scratch/x`; `npm test` → `.`; `cd /workspace/scratch/z && npm test` with `cwd="/workspace"`
    → `scratch/z`. This is the Node scope guard's directory (`guardrails/hooks.node_scope_violation`) and
    the Node build lock's key (`roles/sandbox.BuildLockedSandbox`).
    """
    for directory, _tool, _arguments in build_invocations(command, cwd):
        return directory
    return "."


def commands_in_place(command: str, *, unwrap: bool = True) -> list[tuple[str, list[str], int]]:
    """Every simple command of a line, in order, with the directory the line had reached when it
    runs (`.` at the start, each `cd <dir>` moving it; `~` after a bare `cd`), its words and the
    position of its command word: the one walk of a line that follows its
    `cd`s, for `build_invocations` and for the rules that place another command - the root-link
    rule, the clone rule. A `cd` inside a subshell, a command substitution or a nested script -
    read in the shell's place (`_unwrap`) - lasts until it closes; the `cd`s themselves
    are not returned."""
    current = "."
    outer: list[str] = []
    found: list[tuple[str, list[str], int]] = []
    for words in _command_words(command, unwrap=unwrap):
        if words == [_SUBSHELL_OPEN]:
            outer.append(current)
            continue
        if words == [_SUBSHELL_CLOSE]:
            current = outer.pop() if outer else current
            continue
        index = _command_index(words)
        if index is None:
            continue
        if words[index] == "cd":
            targets = [w for w in words[index + 1 :] if not w.startswith("-")]
            current = _join_dir(current, targets[0]) if targets else "~"
            continue
        found.append((current, words, index))
    return found


def build_invocations(command: str, cwd: str) -> list[tuple[str, str, list[str]]]:
    """Every build simple command of a line, in order: the directory it runs in -
    `build_scope_dir`'s rule, each `cd <dir>` before it moving the directory - the build word (its
    basename) and the words handed to it. The scope rule judges each one on its own: a second `mvn`
    borrows neither the first one's directory nor its `-pl`. A build inside a nested shell's script
    is read in the shell's place (`_unwrap`): `cd a && bash -c 'mvn test'` runs in `a`.
    A `cd` inside a subshell, a command substitution or a nested script does not outlast it.
    """
    cwd = os.path.normpath(cwd)
    found: list[tuple[str, str, list[str]]] = []
    for current, words, index in commands_in_place(command):
        word = words[index]
        if os.path.basename(word) not in BUILD_WORDS:
            continue
        directory = current
        arguments = words[index + 1 :]
        for position, argument in enumerate(arguments):
            if argument == _BACKGROUND:
                break
            if argument in _NODE_DIRECTORY_OPTIONS and position + 1 < len(arguments):
                directory = _join_dir(current, arguments[position + 1])
                break
            option, equals, value = argument.partition("=")
            if equals and option in _NODE_DIRECTORY_OPTIONS and option.startswith("--"):
                directory = _join_dir(current, value)
                break
        relative = _under_cwd(directory, cwd)
        found.append(
            (directory if relative is None else relative, os.path.basename(word), arguments)
        )
    return found


#: `find`'s options that come before its starting points; `-D` takes a value, `-O<n>` is one word.
_FIND_LEADING_OPTIONS = frozenset({"-H", "-L", "-P"})
#: The deepest `-maxdepth` under which a `find` at `/` is a listing, not a walk.
FIND_SHALLOW_MAXDEPTH: int = _configured("find_shallow_maxdepth")


def _find_roots(arguments: Sequence[str]) -> tuple[list[str], int | None]:
    """One `find`'s starting points as written, and its `-maxdepth` when it names one."""
    roots: list[str] = []
    position = 0
    while position < len(arguments):
        word = arguments[position]
        if word in _FIND_LEADING_OPTIONS or (word.startswith("-O") and not roots):
            position += 1
            continue
        if word == "-D" and not roots:
            position += 2
            continue
        if word.startswith("-") or word in ("!", ","):
            break
        roots.append(word)
        position += 1
    depth: int | None = None
    rest = list(arguments[position:])
    for index, word in enumerate(rest[:-1]):
        if word == "-maxdepth" and rest[index + 1].isdigit():
            depth = int(rest[index + 1])
    return roots, depth


def runs_filesystem_wide_search(command: str, roots: Sequence[str] = ()) -> bool:
    """Whether some simple command of a line is a `find` that walks the whole filesystem:
    its command word is `find` (any path prefix; behind a `timeout`, inside
    a subshell or a nested shell's script), one of its starting points is `/` (also `//`, `/.`)
    and it names no `-maxdepth` up to `FIND_SHALLOW_MAXDEPTH` - the reading of the guard's `find`
    rule (`guardrails/hooks.find_violation`, whose `_find_roots` this shares) less the storage
    mount, which this leaf does not know. `find .`, `find /workspace/x`, `find / -maxdepth 1` and a
    quoted mention (`echo 'find / …'`) are not one. `build_selection` gives such a line no
    selection: the line's duration is the walk's, not the build's.

    The caller may name what else is filesystem-wide - `roots`: the
    storage mount the guard knows, a directory above the workspace - and a starting point that
    is one of them or a directory above one counts as `/` does; a directory *under* one does
    not."""
    if "find" not in command:
        return False
    wide = [os.path.normpath(root) for root in roots if root.startswith("/")]
    for words in _command_words(without_data_heredocs(command)):
        index = _command_index(words)
        if index is None or os.path.basename(words[index]) != "find":
            continue
        found, depth = _find_roots(words[index + 1 :])
        if depth is not None and depth <= FIND_SHALLOW_MAXDEPTH:
            continue
        for root in found:
            if not root.startswith("/"):
                continue
            path = os.path.normpath(root)
            if path.strip("/") == "":
                return True
            if any(top == path or top.startswith(path.rstrip("/") + "/") for top in wide):
                return True
    return False


#: The Maven words that change what a run prints or logs and nothing it builds or tests:
#: two runs that differ only in these are one selection.
_MAVEN_OUTPUT_FLAGS = frozenset(
    {"-q", "--quiet", "-B", "--batch-mode", "-ntp", "--no-transfer-progress", "-e", "--errors"}
)
_MAVEN_OUTPUT_VALUE_OPTIONS = frozenset({"-l", "--log-file"})
#: The Maven properties that pick tests inside the selected modules, or only say what an empty
#: pick means: the selection says *that* a run is narrowed (`SELECTION_NARROWED`), not to what.
_MAVEN_TEST_FILTER = re.compile(
    r"^-D(?:test|it\.test|failIfNoTests|failIfNoSpecifiedTests|surefire\.failIfNoSpecifiedTests)"
    r"(?:=|$)"
)
_MAVEN_NARROWING = re.compile(r"^-D(?:test|it\.test)=")
#: The package-manager subcommands whose next word is the script or binary they run.
_NODE_RUNNERS = frozenset({"run", "run-script", "exec", "dlx"})
#: Of those, the ones that run a script of the package: `exec` and `dlx` run
#: a binary, as `npx` does.
_NODE_SCRIPT_RUNNERS = frozenset({"run", "run-script"})
#: The subcommands that are a script's shorthand under every manager: `npm test` is `npm run test`.
_NODE_SCRIPT_SHORTHANDS = {
    "test": "test",
    "t": "test",
    "tst": "test",
    "start": "start",
    "stop": "stop",
    "restart": "restart",
}
#: The words `yarn <word>` and `pnpm <word>` do not run as a script: the managers' own
#: subcommands (both generations of `yarn`). Any other first word is the script - or the
#: binary - of that name, as after `run`.
_NODE_OWN_SUBCOMMANDS: frozenset[str] = _configured("node_own_subcommands")
#: The package-manager subcommands that fetch or compile dependencies: such a run's time is the
#: network's and the cache's, not its selection's.
_NODE_FETCH_ONLY_SUBCOMMANDS = frozenset(
    {"ci", "clean-install", "rebuild", "update", "up", "upgrade", "dedupe"}
)
_NODE_FETCH_SUBCOMMANDS = _NODE_INSTALL_SUBCOMMANDS | _NODE_FETCH_ONLY_SUBCOMMANDS
#: What a selection ends with when the run names tests inside its scope (a `-Dtest=` filter, test
#: files or a pattern after the script): a narrowed run and a whole one are different selections.
SELECTION_NARROWED = "[narrowed]"
#: How a package script's run is written in a selection whichever manager runs it,
#: so a selection reads as a command.
_SCRIPT_TOOL = "npm"


def _maven_selection_words(arguments: list[str]) -> list[str]:
    """One Maven build's words as `build_selection` keeps them: sorted, the module list sorted,
    a value option joined to its value, without the output flags, the redirections, everything
    past a backgrounding `&`, and the test filter - which leaves `SELECTION_NARROWED` behind."""
    kept: list[str] = []
    narrowed = False
    index = 0
    while index < len(arguments):
        word = arguments[index]
        index += 1
        if word == _BACKGROUND:
            break
        if word in VALUE_OPTIONS and index < len(arguments):
            value = arguments[index]
            index += 1
            if word == "-D":
                word = f"-D{value}"  # the spaced form of a property, read as the attached one
            elif word in _MAVEN_OUTPUT_VALUE_OPTIONS:
                continue
            else:
                if word in _MODULE_LIST_OPTIONS:
                    modules = sorted(
                        module.strip().removeprefix("./").strip("/")
                        for module in value.split(",")
                        if module.strip()
                    )
                    word, value = "-pl", ",".join(modules)
                kept.append(f"{word} {value}")
                continue
        if not word.startswith("-"):
            redirection = _REDIRECTION.match(word)
            if redirection is not None:
                if redirection.group("target") == "" and redirection.group("dup") is None:
                    index += 1  # a bare operator takes the next word as its file
                continue
        if word in _MAVEN_OUTPUT_FLAGS:
            continue
        if _MAVEN_TEST_FILTER.match(word):
            narrowed = narrowed or _MAVEN_NARROWING.match(word) is not None
            continue
        kept.append(word)
    return [*sorted(kept), *([SELECTION_NARROWED] if narrowed else [])]


#: The test runners a script's body or a Node line names as a binary (`npx jest`, `yarn mocha`).
TEST_RUNNER_WORDS: frozenset[str] = _configured("test_runner_words")
_MANAGERS = frozenset({"npm", "yarn", "pnpm"})
_SCRIPT_BODY_SPLIT = re.compile(r"[\s;&|()]+")


def script_runs_tests(scripts: Mapping[str, str], name: str, _depth: int = 0) -> bool | None:
    """Whether the package script `name` runs tests, by what it runs: its
    body names a test runner (`TEST_RUNNER_WORDS`, also behind a path or a wrapper - `nyc
    mocha`, `./node_modules/.bin/jest`), `node --test`, or another script of the package that
    does (`npm run test:unit`, `yarn test:unit`, `npm test`; followed three deep). `None` when
    the package has no such script. A script only *named* like a test - `pretest` that lints,
    `test:lint` - is not one. Never raises."""
    body = scripts.get(name)
    if not isinstance(body, str):
        return None
    words = [word.strip("'\"") for word in _SCRIPT_BODY_SPLIT.split(body) if word]
    for index, word in enumerate(words):
        if os.path.basename(word) in TEST_RUNNER_WORDS:
            return True
        if word == "node" and "--test" in words[index + 1 :]:
            return True
    if _depth >= 3:
        return False
    for index, word in enumerate(words):
        if word not in _MANAGERS:
            continue
        positionals = [w for w in words[index + 1 : index + 4] if not w.startswith("-")]
        called = _package_script(word, positionals, scripts)
        if (
            called is not None
            and called[0] != name
            and script_runs_tests(scripts, called[0], _depth + 1)
        ):
            return True
    return False


def _package_script(
    tool: str, positionals: list[str], scripts: Mapping[str, str] | None = None
) -> tuple[str, list[str]] | None:
    """The package script one Node build runs and the words after it, or
    `None` when it runs none: `<manager> run|run-script <script>`, a shorthand (`npm test`, `npm
    t`, `yarn start`; `_NODE_SCRIPT_SHORTHANDS`), and - under `yarn` and `pnpm` - a first word
    that is not one of the manager's own subcommands (`yarn test:unit`, `pnpm lint`). `npx
    <tool>`, `<manager> exec <tool>` and `yarn|pnpm dlx <tool>` run a binary and are not one.
    With the package's `scripts` (read from its package file) a bare first word under
    `yarn` or `pnpm` is a script only when the package has it: `yarn jest` runs the binary."""
    if tool == "npx" or not positionals:
        return None
    first = positionals[0]
    if first in _NODE_SCRIPT_RUNNERS:
        return (positionals[1], positionals[2:]) if len(positionals) > 1 else None
    if first in _NODE_SCRIPT_SHORTHANDS:
        return _NODE_SCRIPT_SHORTHANDS[first], positionals[1:]
    if tool in ("yarn", "pnpm") and first not in _NODE_OWN_SUBCOMMANDS:
        if scripts is not None and first not in scripts:
            return None
        return first, positionals[1:]
    return None


def _workspace_selection_words(positionals: list[str]) -> tuple[bool, list[str] | None]:
    """`yarn workspace <pkg> <script>` and `yarn workspaces foreach … run <script>` as a
    selection keeps them: the workspace and the script, `run` before the
    script left out for one workspace, `SELECTION_NARROWED` for what follows the script. `None`
    for a workspace's install (no selection); the flag says whether the line is one of the
    two forms at all."""
    if positionals[:1] == ["workspace"] and len(positionals) >= 3:
        package, rest = positionals[1], positionals[2:]
        if rest[0] in _NODE_SCRIPT_RUNNERS and len(rest) > 1:
            rest = rest[1:]
        if rest[0] in _NODE_FETCH_SUBCOMMANDS or rest[0] in ("add", "remove", "rm"):
            return True, None
        narrowed = [SELECTION_NARROWED] if rest[1:] else []
        return True, ["yarn", "workspace", package, rest[0], *narrowed]
    if positionals[:1] == ["workspaces"]:
        for index, word in enumerate(positionals):
            if word in _NODE_SCRIPT_RUNNERS and index + 1 < len(positionals):
                narrowed = [SELECTION_NARROWED] if positionals[index + 2 :] else []
                return True, ["yarn", *positionals[: index + 2], *narrowed]
    return False, None


#: The options that name the workspaces a package manager's command runs in,
#: per manager: the ones that take a workspace (as the next word or after `=`), and the ones that
#: mean every workspace.
_WORKSPACE_NAMING = {
    "npm": frozenset({"-w", "--workspace"}),
    "npx": frozenset({"-w", "--workspace"}),
    "pnpm": frozenset({"--filter", "-F"}),
}
_WORKSPACE_ALL = {
    "npm": frozenset({"-ws", "--workspaces"}),
    "npx": frozenset({"-ws", "--workspaces"}),
    "pnpm": frozenset({"-r", "--recursive"}),
}
#: The flags that run a command at the workspace root from any directory under it:
#: they take no value, and the script is the root's, not the directory's.
_WORKSPACE_ROOT = {"pnpm": frozenset({"-w", "--workspace-root"})}
#: How a selection writes them: `workspace=<pkg>[,<pkg>…]` (sorted), `workspaces`, or
#: `workspace-root`.
SELECTION_WORKSPACE = "workspace="
SELECTION_WORKSPACES = "workspaces"
SELECTION_WORKSPACE_ROOT = "workspace-root"


def selection_workspace(words: Sequence[str]) -> str | None:
    """The workspace word of one build's selection words, `None` when it names none:
    the word `_workspace_option` wrote, or `yarn workspace <pkg> …` / `yarn workspaces …` in
    the same spelling. What tells two workspaces of one directory apart for a reader that keys
    by directory (`nodes/test_preflight._suite_key`)."""
    for word in words[1:]:
        if word.startswith(SELECTION_WORKSPACE) or word in (
            SELECTION_WORKSPACES,
            SELECTION_WORKSPACE_ROOT,
        ):
            return word
    if list(words[:2]) == ["yarn", "workspace"] and len(words) > 2:
        return f"{SELECTION_WORKSPACE}{words[2]}"
    return None


def _workspace_option(tool: str, arguments: list[str]) -> tuple[list[str], str | None]:
    """A Node command's arguments without the options that name its workspaces, and the word a
    selection keeps for them: `npm -w <pkg>`, `npm --workspace=<pkg>`, `pnpm --filter
    <pkg>` read `workspace=<pkg>` - several sorted and joined, so their order decides nothing -
    and `npm --workspaces`, `pnpm -r` read `workspaces`; `None` when the line names none. What
    follows a bare `--` is the script's own. `pnpm -w` / `--workspace-root` reads
    `workspace-root` and takes no value: the script after it is the root's."""
    naming, every = _WORKSPACE_NAMING.get(tool), _WORKSPACE_ALL.get(tool)
    if naming is None or every is None:
        return arguments, None
    root = _WORKSPACE_ROOT.get(tool, frozenset())
    kept: list[str] = []
    named: list[str] = []
    all_of_them = at_root = False
    index = 0
    while index < len(arguments):
        word = arguments[index]
        if word == "--":
            kept.extend(arguments[index:])
            break
        option, has_value, value = word.partition("=")
        if word in root:
            at_root = True
            index += 1
            continue
        if word in naming and index + 1 < len(arguments):
            named.append(arguments[index + 1])
            index += 2
            continue
        if has_value and option in naming and value:
            named.append(value)
        elif option in every:
            all_of_them = True
        else:
            kept.append(word)
        index += 1
    if named:
        return kept, SELECTION_WORKSPACE + ",".join(sorted(set(named)))
    if all_of_them:
        return kept, SELECTION_WORKSPACES
    return kept, SELECTION_WORKSPACE_ROOT if at_root else None


def _node_selection_words(
    tool: str, arguments: list[str], scripts: Mapping[str, str] | None = None
) -> list[str] | None:
    """One Node build's words as `build_selection` keeps them, the tool first: the subcommand,
    the script or binary a runner subcommand names, and `SELECTION_NARROWED` when anything is
    named after it. `None` for a run that installs: a fetch subcommand, or a bare `yarn`/`pnpm`.

    A package script's run is one selection whichever manager runs it
    (`_package_script`): `yarn run X`, `yarn X`, `pnpm run X`, `pnpm X` and `npm run-script X`
    all read `npm run X`, and the script `test` reads `npm test` however it is asked for (`npm
    run test`, `yarn test`, `npm t`) - the manager decides nothing a script does. A binary run (`npx
    jest`, `npm exec jest`, `yarn dlx jest`) and a manager's own subcommand (`npm ls`) keep the
    tool and the words they had.

    With the package's `scripts` a bare word the package has no
    script for is the binary it is (`yarn jest` reads `yarn jest`, not `npm run jest`), and a
    workspace's script keeps the workspace and the script (`_workspace_selection_words`). The same
    for a workspace named through an option (`_workspace_option`): its word follows the script
    or the binary, before `SELECTION_NARROWED`, and the directory's `scripts` then judge
    nothing - they are not the workspace's."""
    arguments, workspace = _workspace_option(tool, arguments)
    if workspace is not None:
        scripts = None  # the directory's package file is not the workspace's
    positionals, _options = _node_positionals(arguments, tool)
    if tool == "yarn":
        is_workspace, words = _workspace_selection_words(positionals)
        if is_workspace:
            return words
    if positionals[:1] and positionals[0] in _NODE_FETCH_SUBCOMMANDS and tool != "npx":
        return None
    if not positionals and tool in ("yarn", "pnpm"):
        return None
    where = [] if workspace is None else [workspace]
    script = _package_script(tool, positionals, scripts)
    if script is not None:
        name, rest = script
        spelled = ["test"] if name == "test" else ["run", name]
        return [_SCRIPT_TOOL, *spelled, *where, *([SELECTION_NARROWED] if rest else [])]
    head = 2 if positionals[:1] and positionals[0] in _NODE_RUNNERS else 1
    narrowed = [SELECTION_NARROWED] if positionals[head:] else []
    return [tool, *positionals[:head], *where, *narrowed]


def build_selection(
    command: str,
    cwd: str,
    *,
    scripts: Callable[[str], Mapping[str, str] | None] | None = None,
    search_roots: Sequence[str] = (),
) -> str | None:
    """What a build or test line selects, as one comparable text, or `None`
    when the line runs no build a reader can follow: per build of the line, in order
    (`build_invocations`, loops over written values unrolled, a file's text no command), the
    directory it runs in, the build tool, its goals or its script, the modules and the other
    options that decide what runs - and whether the run is narrowed to named tests. Not in it:
    the log redirections, the output flags (`-q`, `-B`, `-l <file>`), a `timeout` prefix, what
    the line does around the build (`grep`, `tail`, `exit $rc`) and *which* tests a narrowed run
    names. Two runs of one selection build the same thing in the same place, so the earlier one's
    duration says how long the later one may take (`roles/sandbox.BuildLockedSandbox`).

    The test filter is left out: runs of the same goal on the same module with different filters
    are one selection; a narrowed run and a whole run stay apart, so a module's whole
    suite is never bounded by one test class. A line that installs - a Maven `install`/`deploy`,
    a package manager's `install`/`ci`/`rebuild` - has no selection.

    A package script is one selection whichever manager runs it
    (`_node_selection_words`), and a line that also walks the whole filesystem
    (`runs_filesystem_wide_search`: `mvn help:evaluate …; find / -name …`) has none - its
    duration is the walk's, so it neither bounds nor is bounded as a run of the build. Such a
    line is still a build to the lock and to every build rule (`needs_build_lock`).

    The caller may hand what the line alone does not say: `scripts`,
    the reader of a directory's package scripts (`package_scripts.scripts_reader`), and
    `search_roots`, what else a search is filesystem-wide at."""
    parts = selection_parts(command, cwd, scripts=scripts, search_roots=search_roots)
    if not parts:
        return None
    return " ; ".join(" ".join([f"{directory}:", *words]) for directory, words in parts)


def selection_parts(
    command: str,
    cwd: str,
    *,
    scripts: Callable[[str], Mapping[str, str] | None] | None = None,
    search_roots: Sequence[str] = (),
) -> list[tuple[str, list[str]]] | None:
    """`build_selection` before it is joined: per build of the line, in
    order, the directory it runs in and its selection words, the tool first (`mvn`, or a Node
    tool - `npm` for a package script whichever manager runs it); `None` for a line with no
    selection (an install, a line no reader can follow, one that also walks the whole
    filesystem), `[]` for a line that runs no build. What the test preflight reads to tell
    which of its shell calls ran a suite, and where (`nodes/test_preflight.suite_seconds`)."""
    if runs_filesystem_wide_search(command, search_roots):
        return None
    command = unrolled_loops(without_data_heredocs(command, cwd=cwd))[0]
    if unreadable_build(command) is not None:
        return None
    parts: list[tuple[str, list[str]]] = []
    for directory, tool, arguments in build_invocations(command, cwd):
        words = (
            ["mvn", *_maven_selection_words(arguments)]
            if tool in MAVEN_WORDS
            else _node_selection_words(
                tool, arguments, scripts(directory) if scripts is not None else None
            )
        )
        if words is None or (tool in MAVEN_WORDS and INSTALL_PHASES & set(words)):
            return None  # an install: its time is the network's and the cache's
        parts.append((directory, words))
    return parts


#: An `echo`/`printf` whose words hold `$?`: `text` is what it prints before
#: the status, `rest` what follows it up to the end of the simple command.
_STATUS_ECHO = re.compile(r"\b(?:echo|printf)\b(?P<text>[^;&|\n]*?)\$\?(?P<rest>[^;&|\n]*)")
#: The label a status is printed after (`exit=`, `rc=`, `EXIT: `): the last plain word before `$?`,
#: with its `=` or `:` - never a variable's name (`$f`).
_STATUS_LABEL = re.compile(r"(?:^|[^$\w{])([A-Za-z_][A-Za-z0-9_]*)\s*([:=]?)\s*$")
#: What may follow the last simple command of a line: closing quotes and brackets, a loop's end.
_LINE_END = re.compile(r"[\s\"')};]*(?:\b(?:done|fi)\b)?[\s)};]*")
_BARE_STATUS = re.compile(r"\d{1,3}")


def masked_exit(command: str, stdout: str) -> int | None:
    """The exit status a command line *printed*, or `None` when it printed none.

    `<run> > log 2>&1; echo exit=$?` exits 0 whatever the run did - the shell's status is the
    echo's. Read from the output, by the label the line prints the status after (`exit=`, `rc=`,
    `EXIT: `). A bare `echo $?` has no label, so it is read only as the line's last command, from
    the last line of the output. A status inside single quotes is text; one written to a file is
    read when the line shows the file.

    A line that prints two statuses carries the **last** one it prints, as
    the shell's own status is its last command's: the last status echo on the line whose status
    the output shows.
    Echoes sharing a label are told apart by position: as many printed as written is one status
    each, and the last is read; more printed than written is a loop's rounds -
    the last one that is not zero, else 0.

    A **bare** status written to a file and printed back by the same line
    (`<run>; echo $? > /tmp/rc; …; cat /tmp/rc`) is read when it is unambiguous
    (`_filed_status`); a labelled one is read wherever the line shows the file.
    Every status a line printed is listed by `printed_exits`. Never raises."""
    try:
        echoes = _status_echoes(command, stdout)
        for key, printed in reversed(echoes):
            if not printed:
                continue  # printed into a file the line does not show
            statuses = [status for _at, status in printed]
            written = sum(1 for other, _ in echoes if other == key)
            if not isinstance(key, tuple) or len(statuses) <= written:
                return statuses[-1]
            return next((status for status in reversed(statuses) if status), 0)
        return None
    except Exception:  # noqa: BLE001 - an observer on the path of a paid call never raises
        return None


#: The most statuses one result event lists (`printed_exits`).
MAX_PRINTED_EXITS = 8


def printed_exits(command: str, stdout: str) -> tuple[int, ...]:
    """Every exit status a command line printed, in the order of its output.

    `masked_exit` is the last one, as the shell's own status is its last command's - so `<lint>;
    echo lint=$?; <tests>; echo test=$?` that printed `lint=1`, `test=0` has a masked status of 0.
    The shell tool
    puts the list on its result beside the masked status when it holds more than one
    (`activity.PRINTED_EXITS_KEY`); `ok` is not judged on it.

    At most `MAX_PRINTED_EXITS`: of a longer list (a loop's rounds) the earliest zeros are
    dropped first, so a failure and the last status printed stay. Never raises."""
    try:
        placed: dict[int, int] = {}
        for _key, printed in _status_echoes(command, stdout):
            placed.update(printed)
        statuses = [status for _at, status in sorted(placed.items())]
        position = 0
        while len(statuses) > MAX_PRINTED_EXITS and position < len(statuses) - 1:
            if statuses[position]:
                position += 1
            else:
                del statuses[position]
        return tuple(statuses[-MAX_PRINTED_EXITS:])
    except Exception:  # noqa: BLE001 - an observer on the path of a paid call never raises
        return ()


#: What follows a bare status that is written to a file: the closing quote, one `>`
#: redirection to a path written on the line, and what closes a group.
_STATUS_TO_FILE = re.compile(r"""^\s*"?\s*>\s*(?P<file>[A-Za-z0-9_./+@%-]+)[\s)}]*$""")
#: A `&` that detaches or sequences in the background - not `&&`, not a redirection's.
_CONTROL_AMPERSAND = re.compile(r"(?<![&<>])&(?![&>])")


def _filed_status(text: str, after: int, path: str, stdout: str) -> tuple[int, int] | None:
    """The status a line wrote bare to the file `path` and printed back, with its place
    in the output - or `None` when what the line shows is not unambiguously that status.

    Read when the line names the file in exactly one redirection (that write: no second write,
    no append) and prints it with exactly one `cat <path>` after the write, on its own - not
    into a pipe - and nothing on the line runs in the background (the file may not be written
    yet); and then either the `cat` is the line's last command and the output's last line is a
    bare status, or exactly one line of the whole output is a bare number (`cat rc; grep -c fail
    log` prints two: which is the status is not known)."""
    name = re.escape(path)
    if len(re.findall(rf">\s*{name}(?![\w./+@%-])", text)) != 1:
        return None
    if _CONTROL_AMPERSAND.search(text):
        return None
    shown = list(
        re.finditer(rf"(?:^|[;&(\n]|\b(?:then|do|else)\b)\s*cat\s+{name}(?=\s*(?:$|[;&)\n]))", text)
    )
    if len(shown) != 1 or shown[0].start() < after:
        return None
    lines = list(re.finditer(r"[^\n]+", stdout))
    bare = [line for line in lines if _BARE_STATUS.fullmatch(line.group().strip())]
    if _LINE_END.fullmatch(text[shown[0].end() :]):
        chosen = lines[-1] if bare and bare[-1] is lines[-1] else None
    else:
        chosen = bare[0] if len(bare) == 1 else None
    return None if chosen is None else (chosen.start(), int(chosen.group()))


_StatusKey = tuple[str, str] | str | None


def _status_echoes(command: str, stdout: str) -> list[tuple[_StatusKey, list[tuple[int, int]]]]:
    """Per status echo of a line, in the line's order: its key - the
    label it prints the status after, `None` for a bare one that is the line's last command, the
    file's path for a bare one written to a file - and what the output shows for it, each as
    its place in the output and the status. Empty for a line that prints no status."""
    if "$?" not in command or not stdout:
        return []
    echoes: list[tuple[_StatusKey, list[tuple[int, int]]]] = []
    text = without_data_heredocs(command)
    for match in _STATUS_ECHO.finditer(text):
        before = match.group("text")
        if before.count("'") % 2:
            continue  # `echo 'exit=$?'` prints the words
        label = _STATUS_LABEL.search(before.replace('"', ""))
        if label is not None:
            printed = re.compile(
                rf"(?<![\w]){re.escape(label.group(1))}\s*{re.escape(label.group(2))}"
                r"\s*(\d{1,3})\b"
            )
            echoes.append(
                (
                    (label.group(1), label.group(2)),
                    [(found.start(), int(found.group(1))) for found in printed.finditer(stdout)],
                )
            )
            continue
        if re.sub(r"\s-[neE]+\b", "", before).strip(' "'):
            continue
        rest = match.group("rest")
        filed = _STATUS_TO_FILE.match(rest)
        if filed is not None:
            status = _filed_status(text, match.end(), filed.group("file"), stdout)
            echoes.append((filed.group("file"), [] if status is None else [status]))
            continue
        lines = stdout.strip().splitlines()
        if (
            not rest.strip(' "')
            and _LINE_END.fullmatch(text[match.end() :])
            and lines
            and _BARE_STATUS.fullmatch(lines[-1].strip())
        ):
            echoes.append((None, [(len(stdout), int(lines[-1]))]))
    return echoes


#: Name -> `[guardrails.commands]` key of every table above that the project file holds.
CONFIGURED_TABLES: dict[str, str] = {
    "MAVEN_WORDS": "maven_words",
    "NODE_WORDS": "node_words",
    "_COMMAND_PREFIXES": "command_prefixes",
    "INSTALL_PHASES": "install_phases",
    "_NODE_INSTALL_SUBCOMMANDS": "node_install_subcommands",
    "_NODE_GLOBAL_FLAGS": "node_global_flags",
    "_NODE_INSTALL_ALONE": "node_install_alone",
    "HEREDOC_DATA_COMMANDS": "heredoc_data_commands",
    "_SHELL_WORDS": "shell_words",
    "_INDIRECTION_WORDS": "indirection_words",
    "_BACKGROUND_WRAPPERS": "background_wrappers",
    "TEST_RUNNER_WORDS": "test_runner_words",
    "VALUE_OPTIONS": "maven_value_options",
    "_INSTALL_PLUGIN_PREFIXES": "install_plugin_prefixes",
    "_WRAPPER_WORDS": "wrapper_words",
    "_NODE_OWN_SUBCOMMANDS": "node_own_subcommands",
    "FIND_SHALLOW_MAXDEPTH": "find_shallow_maxdepth",
}


def configure(document: Mapping[str, Any] | None = None) -> None:
    """Re-read the word tables: from `document`, a resolved configuration, or
    from the project file and the operator's overlay. The tables derived from them follow and the
    parsed-line caches are dropped. A module that copied a table by name keeps its copy -
    `guardrails.hooks.configure` re-binds its own."""
    global _COMMANDS, BUILD_WORDS, HEREDOC_SCRIPT_READERS, _NODE_FETCH_SUBCOMMANDS
    _COMMANDS = effective_document(document)["guardrails"]["commands"]
    for name, key in CONFIGURED_TABLES.items():
        globals()[name] = _configured(key)
    BUILD_WORDS = MAVEN_WORDS | NODE_WORDS
    HEREDOC_SCRIPT_READERS = _SHELL_WORDS | _INDIRECTION_WORDS | _WRAPPER_WORDS | _PARALLEL_WORDS
    _NODE_FETCH_SUBCOMMANDS = _NODE_INSTALL_SUBCOMMANDS | _NODE_FETCH_ONLY_SUBCOMMANDS
    for cached in (_unwrap_all, unreadable_build, _scanned_words, unrolled_loops, read_loops):
        cached.cache_clear()
