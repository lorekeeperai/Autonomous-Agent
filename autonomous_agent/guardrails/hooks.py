"""Backstop enforcement of the run workspace boundary and each role's tool allowlist.

Tool scoping and the fresh per-run workspace do the real work; this hook exists so that a tool
list assembled wrongly, or a path argument built by a model, cannot reach outside the workspace.

This class checks *where* a write lands, not whether the file already existed: a role cannot call
a tool outside its allowlist, and cannot touch
a path outside the run workspace.

**One scoped exception to the second half.** A tool that acts inside a
container names *container* paths, and this check runs on the host, where they mean nothing. Those
tools are named in `container_tools` and their arguments are **not path-checked** - nothing is ever
refused for them; what bounds them is the container and its mount set, not this class. See
`container_tools` in `__init__`.

Dropping the *check* is not the same as dropping the *rewrite*: for these tools a relative path under a declared path
key is still anchored to the role's configured root, **textually**, because the SDK's handler would
otherwise refuse it outright. See `_anchor_container_path`.

**Read that exception together with the roles as built, because for one role it is total.** Every tool
the Executer holds is exempt by one clause or another - its five Lorekeeper reads as `read_only_tools`,
its two sandbox tools as `container_tools`, `IntegrationReport` as its output tool - and
`grounding.lorekeeper.IMPLEMENTER_TOOLS` is a subset of `LOREKEEPER_READ_TOOLS`, with no injection seam
into that role (`build_roles`'s `extra_developer_tools` reaches the Developer only). So that role has
**no** path check at all rather than a narrowed one, and its `workspace` is inert as a jail root while
staying load-bearing as the mount target, the container's `-w` directory and the anchor above. The
exemption is nevertheless per *tool*: a host-side file tool added to that role later is still checked,
which `workspace=None` could not express - that would refuse every path rather than none.

The exempt names are also unreachable without a container, which is what keeps "with `implement_code`
off nothing changes" true here as well as in `roles/sandbox.py`. `sandbox_shell` and
`sandbox_file_editor` exist only because a `Sandbox` implementation vends them from `get_tools()`
(`strands/sandbox/docker.py`, and `ssh.py` for a class this product never builds), which
`strands/agent/agent.py` calls once per Agent at construction; an Agent built with no sandbox gets
`NotASandboxLocalEnvironment`, which does not override `Sandbox.get_tools` - "The base implementation
vends nothing" (`strands/sandbox/base.py`, `strands-agents 1.52.0`).
"""

from __future__ import annotations

import os
import posixpath
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from strands.hooks import BeforeToolCallEvent, HookProvider, HookRegistry

from autonomous_agent import build_commands, project_config
from autonomous_agent.activity import (
    PHASE_PATH_NORMALISED,
    PHASE_REFUSED,
    PHASE_RELOCATED,
    PHASE_UNKNOWN_TOOL,
    TRACE_NODE_GUARDRAIL,
    current_attempt_seq,
    log_audit_event,
    truncate,
)
from autonomous_agent.build_commands import (
    _BACKGROUND,
    _OPERATORS,
    _REDIRECT_OPERATOR,
    _REDIRECTION,
    CD_INTO_SUBSTITUTION,
    CD_INTO_VARIABLE,
    FIND_SHALLOW_MAXDEPTH,
    HEREDOC_DATA_COMMANDS,
    MAVEN_WORDS,
    _command_index,
    _find_roots,
    _join_dir,
    _simple_commands,
    _tokens,
    _under_cwd,
    build_invocations,
    commands_in_place,
    effective_document,
    elide_heredocs,
    hidden_build_lines,
    indirect_build,
    is_background_command,
    is_build_command,
    is_maven_install_command,
    is_node_install_command,
    maven_threads_of,
    newly_read_build,
    read_loops,
    shell_script_of,
    unreadable_build,
    unrolled_loops,
    with_written_scripts,
    without_data_heredocs,
)
from autonomous_agent.config import DEFAULT_INTEGRATION_SHELL_TIMEOUT_S, INTEGRATION_LABEL
from autonomous_agent.context_window import VIEW_TOOLS
from autonomous_agent.guardrails import answers
from autonomous_agent.guardrails.answers import temporary_clone_hint, temporary_path_hint
from autonomous_agent.ledger import RunLedger
from autonomous_agent.toolchain import (
    MAVEN,
    MAVEN_LITERAL_MODULES_SENTENCE,
    TOOLCHAINS,
    Toolchain,
)

#: `[guardrails]` of the effective configuration: the project file
#: (`autonomous_agent/defaults.toml`) with the operator's overlay merged over it. Every table and
#: bound below named in `CONFIGURED_TABLES` is read from it; `configure` re-reads them.
_GUARDRAILS: dict[str, Any] = effective_document()["guardrails"]


def _configured(key: str, kind: Callable[[Any], Any] | None = None) -> Any:
    """The `[guardrails]` value at `key` (a dotted `commands.<key>` reads the word tables), through
    `kind` - `tuple` where the order is the table's, `frozenset` where membership is."""
    node: Any = _GUARDRAILS
    for part in key.split("."):
        node = node[part]
    return kind(node) if kind is not None else node


_PATH_KEYS: tuple[str, ...] = _configured("path_keys", tuple)

#: Argument keys that carry a shell command line: the harness's arm-X `bash` and the SDK's
#: `sandbox_shell` both declare `command: str`. Keyed on the argument rather than the tool name, the
#: way `_PATH_KEYS` keys a path under any tool, so a shell tool this pipeline does not ship - `bash`
#: arrives through `extra_tools` - is covered when it is injected.
_COMMAND_KEYS: tuple[str, ...] = _configured("command_keys", tuple)

#: The git subcommands that move or discard the working tree. **No role may run one against the run
#: workspace**: every fan-out child writes into the same tree, the Executer's container mounts it, and
#: the run's diff is taken from it, so a `git stash` that is never popped, a `reset --hard`, a
#: `checkout -- .` or a `clean -fd` by one child loses its siblings' uncommitted work while every
#: story still reads `done` - fulfilment is self-reported. `stash list` and `stash show` inspect
#: and are allowed; every other `stash` form is not.
#: `commit`, `branch` and `worktree` move nothing in the tree and are not listed.
TREE_MUTATING_GIT: tuple[str, ...] = _configured("tree_mutating_git", tuple)

#: `git` at a command position - start of line or after a shell separator, with an optional path
#: prefix (`/usr/bin/git`) - then any global options (`-C <dir>`, `-c k=v`, `--no-pager`,
#: `--git-dir=…`, `-p`), then the subcommand and its first argument. Quoted text is not parsed: a
#: `git reset` inside an `echo` is refused too, which costs the role one rephrased turn under a soft
#: guard and is the cheaper error. The first argument is a **word** (`[\w-]+`, one pair of quotes
#: allowed around it), not `\S+`: the word ends where the shell
#: ends it, so `git stash list;`, `git stash list | head` and `git stash 'list'` are inspection and
#: `git stash;` / `git stash pop;` stay refused.
_GIT_SUBCOMMAND = re.compile(
    r"(?<![\w.-])(?:[\w./-]*/)?git"
    r"(?:\s+(?:-C\s+\S+|-c\s+\S+|--[\w-]+(?:=\S+)?|-[A-Za-z]+))*"
    r"\s+(?P<sub>[a-z][\w-]*)(?:\s+[\"']?(?P<arg>[\w-]+)[\"']?)?"
)

_STASH_INSPECTION: tuple[str, ...] = _configured("stash_inspection", tuple)


#: **Relocated reads.** When a role reaches outside its workspace to read a file, the path is
#: corrected to the file's location inside the workspace and nothing is reported as a failure; only
#: when the workspace holds no such file or directory, and no alternative inside it, is the read
#: refused.
#:
#: A *read-only operation* is a tool named in `Guardrail.relocatable_read_tools`, or a tool here with
#: its `command` argument in the named set. Keyed on the operation and not the tool, because
#: `file_editor` is both the Developer's read and its write: `view` reads; `create`, `str_replace`,
#: `insert` and `undo_edit` write, and a write relocated by basename would land content in a file the
#: model never meant. Models write absolute host paths, container paths (`/workspace/...`, the anchor
#: the prompt itself names) or a sibling trial's path when they read.
def _read_only_commands() -> dict[str, frozenset[str]]:
    return {"file_editor": _configured("read_only_file_editor_commands", frozenset)}


READ_ONLY_COMMANDS: dict[str, frozenset[str]] = _read_only_commands()
#: The container anchor as a path component: `/workspace/<tail>` means `<workspace>/<tail>`.
RELOCATION_ANCHOR: str = _configured("relocation_anchor")
#: Directories a basename search never enters: build output and dependency trees hold copies of
#: sources under the same names (`target/classes/A.java` beside `src/.../A.java`).
RELOCATION_SKIP_DIRS: frozenset[str] = _configured("relocation_skip_dirs", frozenset)
#: How many candidates an ambiguous-match refusal names, workspace-relative.
RELOCATION_CANDIDATES_NAMED: int = _configured("relocation_candidates_named")


@dataclass(frozen=True)
class Relocation:
    """One corrected read: the tool and command that asked, the path as the model wrote it (`raw`), and
    where it was read from inside the workspace (`to`, workspace-relative POSIX)."""

    tool: str | None
    command: str | None
    raw: str
    to: str


#: How much of a refused command the `refused` event keeps, after its heredoc
#: bodies are elided (`build_commands.elide_heredocs`): the whole line in the ordinary
#: case, so a refusal can be replayed, and still a cap - with `activity.truncate`'s marker -
#: because the event has no `args` for the audit log's 8 KB budget to drop.
REFUSED_COMMAND_CHARS: int = _configured("refused_command_chars")
#: The command words whose here-document is a file's text and runs nothing: the command rules
#: judge a line without those bodies, so a source file that *mentions* `mvn test` or `git checkout` is
#: not a build or a rewind. A shell's or an interpreter's here-document is a script and stays.
#: `build_commands.HEREDOC_DATA_COMMANDS` (imported above; one set for the rules and the readers).
#: Every toolchain's build-output directory names, from `Toolchain.build_output_dirs`.
BUILD_OUTPUT_DIRS = frozenset(d for t in TOOLCHAINS.values() for d in t.build_output_dirs)


@dataclass(frozen=True)
class Refusal:
    """One soft refusal: the tool and the command (heredoc bodies elided, capped) that asked, the git
    subcommand (`sub`) or the path the refusal named, this guard's running count, its bound (`None`
    unbounded), whether this one was raised hard and which rule refused it (`rule`: `git`, `scope`,
    `install`, `None` for the jail and the allowlist) - the same facts as the
    `refused` trace event, for a caller without a ledger."""

    tool: str | None
    command: str | None
    sub: str | None
    path: str | None
    count: int
    of: int | None
    hard: bool
    rule: str | None = None
    #: A build rule's refusal of a line only the indirect-build reader reads as a build: outside the bound.
    newly_read: bool = False


def _ordinal(n: int) -> str:
    """`1st`, `2nd`, `3rd`, `4th` … `11th`, `12th`, `13th`, `21st`: for the counted refusal message."""
    if 10 <= n % 100 <= 20:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def tree_mutating_git(command: str) -> str | None:
    """The first working-tree-mutating git subcommand in a shell command line, or None.

    Walks every `git …` invocation the line contains (`&&`, `;`, `|` and subshells included), so a
    line that only *ends* in a mutation is still found. `git stash list` and `git stash show …` are
    inspection and pass; every other `stash` form (`push`, `pop`, `apply`, `drop`, bare, `-q`) is a
    mutation of the tree or of stashed work and does not.
    """
    for match in _GIT_SUBCOMMAND.finditer(command):
        sub = match.group("sub")
        if sub not in TREE_MUTATING_GIT:
            continue
        if sub == "stash" and (match.group("arg") or "") in _STASH_INSPECTION:
            continue
        return sub
    return None


#: Maven's module-selection flags and the file flag: what a story child's build has to name.
_MAVEN_MODULE_FLAGS: tuple[str, ...] = _configured("commands.maven_module_flags", tuple)
_MAVEN_FILE_FLAGS: tuple[str, ...] = _configured("commands.maven_file_flags", tuple)
#: Maven invocations that build nothing and need no module: version and help.
_MAVEN_NO_BUILD: frozenset[str] = _configured("commands.maven_no_build", frozenset)


def _normalise_module(raw: str) -> str:
    text = raw.strip()
    text = text.removesuffix("pom.xml")
    text = text.strip("/")
    while text.startswith("./"):
        text = text[2:].strip("/")
    return text


#: What marks a `-pl` value the scope rule cannot read: a shell variable or a
#: command substitution - the module is known only when the line runs.
_SHELL_EXPANSION = re.compile(r"[$`]")
#: How such a value is shown when the substitution itself was cut off by the simple-command split
#: (`-pl $(cat modules)` leaves `$`, a backtick form leaves nothing after `-pl`).
_SUBSTITUTION_SHOWN = "$(…)"


def _maven_build_selection(words: Sequence[str]) -> list[tuple[str, str]] | None:
    """What one Maven build selects, from the words handed to its `mvn`, in order and as written:
    `("pl", module)` for each `-pl`/`--projects` entry (normalised), `("f", path)` for each `-f`/
    `--file`; `None` when it builds nothing (`mvn -v`). A `-pl` that ends the simple command had its
    value in a command substitution (the split cut it off): it is recorded as `_SUBSTITUTION_SHOWN`,
    so the scope rule refuses it as unreadable rather than taking the line for a whole-tree build.
    """
    if words and words[0] in _MAVEN_NO_BUILD:
        return None
    selection: list[tuple[str, str]] = []
    index = 0
    while index < len(words):
        word = words[index]
        if word in _MAVEN_MODULE_FLAGS:
            if index + 1 >= len(words):
                selection.append(("pl", _SUBSTITUTION_SHOWN))
                break
            selection += [
                ("pl", _normalise_module(m)) for m in words[index + 1].split(",") if m.strip()
            ]
            index += 2
            continue
        if word.startswith(tuple(f"{flag}=" for flag in _MAVEN_MODULE_FLAGS)):
            selection += [
                ("pl", _normalise_module(m)) for m in word.split("=", 1)[1].split(",") if m.strip()
            ]
        elif word in _MAVEN_FILE_FLAGS and index + 1 < len(words):
            selection.append(("f", words[index + 1]))
            index += 2
            continue
        index += 1
    return selection


def _maven_builds(command: str) -> list[list[tuple[str, str]]]:
    """What each Maven build of a command line selects (`_maven_build_selection`), one entry per build
    in order; a `mvn` that builds nothing (`mvn -v`) and a build of another toolchain have none.

    Read from the words each Maven simple command is handed (`build_commands.build_invocations`), never
    from the rest of the line: in `rm -f <module>/target/classes/
    X.class && mvn -o -q -pl <module> test` the `rm`'s `-f` is not Maven's `--file`. Kept per build:
    pooled over the line, a whole-tree build that follows a narrow one would borrow its `-pl`.
    """
    builds: list[list[tuple[str, str]]] = []
    for _directory, tool, arguments in build_invocations(command, "."):
        if tool not in MAVEN_WORDS:
            continue
        chosen = _maven_build_selection(arguments)
        if chosen is not None:
            builds.append(chosen)
    return builds


def _maven_file_dir(raw: str, cwd: str | None) -> str:
    """The project directory a `-f` value names: the pom's directory, an absolute one under `cwd` made
    relative to it (`-f /workspace/pom.xml` is the reactor's root, `.`); else as written."""
    directory = raw.strip().removesuffix("pom.xml") or "."
    if cwd is not None and os.path.isabs(directory):
        relative = _under_cwd(os.path.normpath(directory), os.path.normpath(cwd))
        if relative is not None:
            return relative
    return directory


def _selected_modules(selection: Sequence[tuple[str, str]], cwd: str | None) -> list[str]:
    """One build's selection as normalised module names (`maven_modules`' reading of `-f`)."""
    modules: list[str] = []
    for kind, value in selection:
        if kind == "f":
            value = _normalise_module(_maven_file_dir(value, cwd) if cwd is not None else value)
            if cwd is not None and value in ("", "."):
                continue
        modules.append(value)
    return modules


def maven_builds(command: str, *, cwd: str | None = None) -> list[list[str]]:
    """The modules each Maven build of a command line selects, one list per build
    in order: `[]` for a build that selects none - a whole-tree build. `mvn -pl a test && mvn test` is
    `[["a"], []]`: the second build is the whole tree, which a list pooled over the line cannot say.
    A `mvn -v` is no build; a line without Maven has none. `cwd` as in `maven_modules`."""
    return [_selected_modules(selection, cwd) for selection in _maven_builds(command)]


def maven_modules(command: str, *, cwd: str | None = None) -> list[str] | None:
    """The modules a Maven command line selects (`-pl a,b`, `--projects=a`, `-f a/pom.xml`), normalised;
    `[]` when it selects none - a whole-tree build; `None` when the line builds nothing (`mvn -v`) or runs
    no Maven at all (a Node line: `MAVEN_WORDS`, not `BUILD_WORDS`).

    With `cwd` an absolute `-f` under it is read relative to it, and the root pom
    (`-f /workspace/pom.xml` with `cwd="/workspace"`) names no module: it is the reactor, so the
    selection is the `-pl` list, or the whole tree without one.

    The flat list of every build of the line, in order (`maven_builds` keeps them apart, and is what
    a rule judges: a non-empty flat list does not say that every build named
    a module).
    """
    builds = maven_builds(command, cwd=cwd)
    if not builds:
        return None
    return [module for modules in builds for module in modules]


def _strip_scratch(path: str) -> str:
    """`path` without a leading `scratch/` segment (`scratch` alone is kept: it is the whole estate)."""
    return path.removeprefix("scratch/")


def _standard_layout_entry(entry: str) -> bool:
    """Whether a write-set entry is a path of Maven's standard layout with no repository prefix."""
    path = entry.strip().removeprefix("./")
    return path in ("src", "src/", "pom.xml") or path.startswith("src/")


def _module_of_build_output(module: str) -> str:
    """`module` cut at its first build-output segment (`BUILD_OUTPUT_DIRS`, the toolchains' own names)
    below the top: `a/target/classes` is module `a`'s. A path that *starts* with
    one (`target`) names no module and is returned as given."""
    parts = module.split("/")
    for position, part in enumerate(parts):
        if position and part in BUILD_OUTPUT_DIRS:
            return "/".join(parts[:position])
    return module


def module_in_scope(module: str, scope: Sequence[str]) -> bool:
    """Whether a `-pl` module falls inside a story's `writes_under`: by path - the module contains a write
    prefix or lies under one - or, for Maven's `:artifactId` form, by the artifact id naming a segment of a
    write prefix. `.` (the current directory) is in scope only when the scope names it. A path under a
    module's build output (`a/target/classes`) is judged as the module (`a`)."""
    # A clone is one repository whether named `scratch/<repo>/…` or `<repo>/…`
    # (as `scope_repositories` reads it), so a leading `scratch/` is taken off both sides.
    prefixes = [_strip_scratch(_normalise_module(p)) for p in scope if p and p.strip()]
    module = _module_of_build_output(_strip_scratch(module))
    if module.startswith(":"):
        artifact = module[1:]
        return any(artifact in prefix.split("/") for prefix in prefixes)
    if module in ("", "."):
        return any(prefix in ("", ".") for prefix in prefixes)
    return any(
        module == prefix or prefix.startswith(module + "/") or module.startswith(prefix + "/")
        for prefix in prefixes
    )


def _unreadable_module(module: str) -> bool:
    """Whether a `-pl` entry is not a literal module: it holds a shell variable or a command
    substitution (`$m`, `${m}`, `svc-$m`, `$(…)`, a backtick form), or is what the split left of one
    (`$`)."""
    return bool(_SHELL_EXPANSION.search(module))


def maven_scope_violation(
    command: str, scope: Sequence[str] | None, *, cwd: str = ".", multirepo: bool = False
) -> str | None:
    """Why a shell command may not run for a Developer with `scope` as its build scope, or
    `None` when it may.

    `None` scope - the integration pass, the whole-run Developer - is unrestricted. A story child's scope
    is its story's `writes_under`: a `mvn` that selects no module (the whole tree, the project's full test
    command) is refused with the scope in the message; one that selects a module outside the scope is
    refused naming it; an undeclared scope (`()`) still requires `-pl` and accepts any module. A line that
    runs no build, or runs Maven only to print its version, passes.

    Every `mvn` of a compound line is judged - after `do`, `then`, `else`, `{`,
    `!`, `&&`, `||`, `;`, `|`, in a subshell or a command substitution - each with its own directory
    and its own `-pl`; a `-pl` holding a shell variable or a command substitution is refused with
    `toolchain.MAVEN_LITERAL_MODULES_SENTENCE`, under an undeclared scope too.
    """
    if scope is None or not is_build_command(command):
        return None
    # Every `mvn` of the line is judged on its own - the directory it runs in and
    # the `-pl`/`-f` it is handed - and the first refusal is the line's, so `mvn -pl a test; mvn test`
    # does not pass its whole-tree second build.
    for directory, tool, arguments in build_invocations(command, cwd):
        if tool not in MAVEN_WORDS:
            continue
        selection = _maven_build_selection(arguments)
        if selection is None:
            continue
        why = _maven_build_violation(selection, directory, scope, cwd=cwd, multirepo=multirepo)
        if why is not None:
            return why
    return None


def _maven_build_violation(
    selection: Sequence[tuple[str, str]],
    directory: str,
    scope: Sequence[str],
    *,
    cwd: str,
    multirepo: bool,
) -> str | None:
    """`maven_scope_violation`'s verdict on one Maven build: what it selects (`_maven_build_selection`)
    and the directory it runs in (`build_commands.build_invocations`)."""
    modules = [value for kind, value in selection if kind == "pl"]
    files = [value for kind, value in selection if kind == "f"]
    declared = ", ".join(f"`{p}`" for p in scope) or "none declared"
    # A `-pl` holding a shell variable or a command substitution names no module the rule can
    # read - refused whatever the scope, with the brief's own sentence: `for m in a b; do mvn
    # -o -q -pl $m test; done`.
    unreadable = [_SUBSTITUTION_SHOWN if m == "$" else m for m in modules if _unreadable_module(m)]
    if unreadable:
        named = ", ".join(f"`{m}`" for m in dict.fromkeys(unreadable))
        return (
            f"may not build `-pl` {named}: the module is not written on the line, so it cannot be "
            f"checked against your story's write set ({declared}). {MAVEN_LITERAL_MODULES_SENTENCE}"
        )
    # A `mvn` run inside a directory builds the project rooted there - a module of
    # the mono reactor, or a whole repository on the multirepo layout - so its selection is that
    # directory (no `-pl`) or `-pl`/`-f` read relative to it; only at `.` does no `-pl` mean the tree.
    # On a multirepo workspace the root holds no pom - every repository is its own
    # project - so a `mvn` there cannot build whatever `-pl`/`-f` names.
    if multirepo and directory in ("", "."):
        return (
            "may not build from the workspace root: on this workspace every repository is its own "
            "Maven project and the root has no pom - build inside the repository's directory "
            f"(`cd <repo> && mvn -o -q test …`), one your story writes under ({declared})"
        )
    # `-f` names the project the line builds - its pom's directory, read from the
    # directory the `mvn` runs in, or from the container root when absolute (`-f /workspace/pom.xml`
    # after `cd /workspace/<module>` is the reactor, not a module named `workspace`) - and `-pl` is
    # read relative to it. `..` is folded, so `cd a/target && mvn -f ../pom.xml` builds `a`.
    if files:
        project = _maven_file_dir(files[-1], cwd)
        if not os.path.isabs(files[-1].strip()) and directory not in ("", "."):
            project = f"{directory}/{project}"
        directory = project if os.path.isabs(project) else os.path.normpath(project)
    if directory not in ("", "."):
        if os.path.isabs(directory) or directory.split("/")[0] in ("..", "~"):
            return (
                f"may not build in `{directory}`: it lies outside the workspace; build only the "
                f"modules your story writes under ({declared})"
            )
        # An `:artifactId` selector names an artifact, not a path: judged as written.
        modules = [
            (
                m
                if m.startswith(":")
                else _normalise_module(
                    directory if m in ("", ".") else os.path.normpath(f"{directory}/{m}")
                )
            )
            for m in modules
        ] or [_normalise_module(directory)]
    if not modules:
        return (
            "may not build the whole tree or run the project's full test command: a `mvn` here "
            "needs `-pl <module>` (`mvn -o -q -pl <module> -am test …`) naming a module your story "
            f"writes under ({declared}); the whole tree is the integration pass's, after every story"
        )
    if not scope:
        return None
    # On multirepo the start repository is the only one outside `scratch/`, so a
    # write-set entry in Maven's standard layout with no repository prefix (`src/…`, `pom.xml`) is its.
    start = directory.split("/")[0] if multirepo else ""
    if start and start not in ("", ".", "scratch"):
        scope = [*scope, *(f"{start}/{e}" for e in scope if _standard_layout_entry(e))]
    outside = [m for m in modules if not module_in_scope(m, scope)]
    if outside:
        named = ", ".join(f"`{m}`" for m in outside)
        return (
            f"may not build {named}: it lies outside your story's write set ({declared}); build only "
            "the modules your story writes under - another story's module is its Developer's, and the "
            "whole tree is the integration pass's"
        )
    return None


#: The three named rules a shell command can break, as `GuardrailViolation.rule`,
#: `Refusal.rule` and the `refused` event's `rule` key carry them - so a reader counts them apart.
RULE_GIT = "git"
RULE_SCOPE = "scope"
RULE_INSTALL = "install"
#: The fourth: a backgrounded build or test run. See `background_violation`.
RULE_BACKGROUND = "background"
#: The fifth: code, build output or a local
#: repository written under the EFS mount. See `efs_violation`.
RULE_EFS = "efs"
#: The EFS mount every AgentCore runtime shares - `extensions.agentcore.efs.EFS_ROOT`, spelled here
#: because the product package does not import `extensions` (a test pins the two equal). Under docker
#: no path is under it, so the rule never fires there.
DEFAULT_EFS_ROOT: str = project_config.default("guardrails.efs_root", "agentcore")

#: The Node options whose value is a cache or an install prefix (`efs_violation` (a)): npm's `--cache`
#: and `--prefix`, yarn's `--cache-folder`, pnpm's `--store-dir`; each takes a separate value or an `=`
#: value.
_EFS_NODE_PATH_OPTIONS: frozenset[str] = _configured("efs_node_path_options", frozenset)
#: The environment assignment that points npm's cache somewhere (`npm_config_cache=…`, any case).
_EFS_NPM_CACHE_VARIABLE: str = _configured("efs_npm_cache_variable")
#: The environment assignments Maven reads its options from (`efs_violation` (a)):
#: a `-Dmaven.repo.local=<p>` inside their
#: value is the local repository as surely as the same word on the `mvn` line.
_EFS_MAVEN_VARIABLES: frozenset[str] = _configured("efs_maven_variables", frozenset)
#: The Maven property that names the local repository, in its attached (`-Dmaven.repo.local=<p>`) and
#: spaced (`-D maven.repo.local=<p>`) forms; `maven.repo.local.tail` is a read and is not it.
_MAVEN_REPO_LOCAL: str = _configured("maven_repo_local")
#: `git clone`'s options that take a separate value, so the word after one is never the destination.
_GIT_CLONE_VALUE_OPTIONS: frozenset[str] = _configured(
    "commands.git_clone_value_options", frozenset
)
#: `git`'s global options that take a separate value (`git -C <dir> clone …`).
_GIT_GLOBAL_VALUE_OPTIONS: frozenset[str] = _configured(
    "commands.git_global_value_options", frozenset
)
#: The commands whose **destination** - the last operand, or the `-t`/`--target-directory` value - is
#: judged (`efs_violation` (c)); their other operands are sources, and a source under EFS is a read.
_EFS_DESTINATION_COMMANDS: frozenset[str] = _configured("efs_destination_commands", frozenset)
#: The commands whose **every** operand is judged: `mkdir` creates each, `mv` moves its source away,
#: `tee` writes each.
_EFS_EVERY_OPERAND_COMMANDS: frozenset[str] = _configured("efs_every_operand_commands", frozenset)
#: The redirection operators that write their target (`>`, `>>`, `&>`, `&>>`, `>|`, `2>`); `<`, `>&1`
#: and `2>&1` do not name a file.
_EFS_WRITE_REDIRECT = re.compile(r"^(?:\d*|&)(?:>>?|>\||&>>?)$")


def _normalise_efs_path(raw: str) -> str:
    """`raw` as the POSIX path it names: `..` and doubled or trailing `/` collapsed, no symlink
    resolution (the path lives in a container this process cannot see)."""
    return posixpath.normpath(raw)


def _under(path: str, root: str) -> bool:
    """Whether `path` is `root` or below it, as paths - `/mnt/aab` is not under `/mnt/aa`."""
    root = _normalise_efs_path(root)
    return path == root or path.startswith(root.rstrip("/") + "/")


def _efs_operand(raw: str, efs_root: str, allowed: Sequence[str]) -> str | None:
    """`raw` normalised when it is under `efs_root` and outside every `allowed` prefix; else `None`.
    Relative paths are never judged: the cwd is the container's and unknown here."""
    if not raw.startswith("/"):
        return None
    path = _normalise_efs_path(raw)
    if not _under(path, efs_root):
        return None
    if any(_under(path, surface) for surface in allowed if surface):
        return None
    return path


def _efs_simple_commands(command: str) -> list[tuple[list[str], list[str]]]:
    """Every simple command of a line as (its words, the targets of its *writing* redirections) -
    `build_commands._simple_commands` with the redirection targets kept instead of dropped."""
    commands: list[tuple[list[str], list[str]]] = []
    words: list[str] = []
    targets: list[str] = []
    pending: str | None = None
    for token in _tokens(command, newlines=True):  # a line break ends a command
        if token in _OPERATORS:
            if words or targets:
                commands.append((words, targets))
                words, targets = [], []
            pending = None
            continue
        if _REDIRECT_OPERATOR.match(token):
            pending = token
            continue
        if pending is not None:
            if _EFS_WRITE_REDIRECT.match(pending):
                targets.append(token)
            pending = None
            continue
        words.append(token)
    if words or targets:
        commands.append((words, targets))
    return commands


def _value_options(arguments: Sequence[str], options: frozenset[str]) -> Iterable[tuple[str, str]]:
    """Every (option, value) of `arguments` for the options in `options`, in both the separate and the
    `=` spelling."""
    for position, word in enumerate(arguments):
        name, equals, attached = word.partition("=")
        if name in options:
            if equals:
                yield name, attached
            elif position + 1 < len(arguments):
                yield name, arguments[position + 1]


def _operands(arguments: Sequence[str], value_options: frozenset[str] = frozenset()) -> list[str]:
    """The non-option words of `arguments`, the values of `value_options` skipped; `--` ends options."""
    out: list[str] = []
    skip = False
    for position, word in enumerate(arguments):
        if skip:
            skip = False
            continue
        if word == "--":
            out.extend(arguments[position + 1 :])
            break
        if word.startswith("-") and word != "-":
            if word in value_options:
                skip = True
            continue
        out.append(word)
    return out


def _git_clone_destination(arguments: Sequence[str], cwd: str | None = None) -> str | None:
    """The destination of a `git … clone …` line's arguments, or `None` when the subcommand is not
    `clone`. With one operand (the repository) the destination is implied - `<dir>/<basename of the
    repository without .git>` where `<dir>` is `git -C <dir>` when given, else `cwd` (the last absolute
    `cd` of the line); unknown when neither is, and `None` then."""
    rest = list(arguments)
    base = cwd
    while rest and rest[0].startswith("-"):
        option = rest.pop(0)
        if option in _GIT_GLOBAL_VALUE_OPTIONS and rest:
            value = rest.pop(0)
            if option == "-C":
                base = value if value.startswith("/") else None
    if not rest or rest[0] != "clone":
        return None
    operands = _operands(rest[1:], _GIT_CLONE_VALUE_OPTIONS)
    if len(operands) >= 2:
        return operands[-1]
    if len(operands) == 1 and base is not None:
        name = posixpath.basename(operands[0].rstrip("/"))
        return posixpath.join(base, name.removesuffix(".git"))
    return None


def _maven_repo_local_values(arguments: Sequence[str]) -> Iterable[str]:
    """Every `<p>` of `-Dmaven.repo.local=<p>` and `-D maven.repo.local=<p>` in `arguments` - a `mvn`
    line's words, or the whitespace-split value of a `MAVEN_OPTS=`/`MAVEN_ARGS=` assignment."""
    for position, argument in enumerate(arguments):
        if argument.startswith(f"-D{_MAVEN_REPO_LOCAL}="):
            yield argument.partition("=")[2]
        elif argument == "-D" and position + 1 < len(arguments):
            name, equals, value = arguments[position + 1].partition("=")
            if name == _MAVEN_REPO_LOCAL and equals:
                yield value


def _efs_assignment_values(word: str) -> Iterable[str]:
    """The paths one `NAME=VALUE` word points a cache or repository at: npm's cache
    (`npm_config_cache=<p>`, any case) and the Maven local repository inside `MAVEN_OPTS=`/`MAVEN_ARGS=`.
    Not an assignment: nothing."""
    name, equals, value = word.partition("=")
    if not equals:
        return
    if name.lower() == _EFS_NPM_CACHE_VARIABLE:
        yield value
    elif name in _EFS_MAVEN_VARIABLES:
        yield from _maven_repo_local_values(value.split())


def _efs_operands_of(words: list[str], cwd: str | None = None) -> Iterable[str]:
    """Every path one simple command would write to, by its shape: the Maven local repository (on the
    line or inside a `MAVEN_OPTS=`/`MAVEN_ARGS=` assignment), the Node cache or prefix, `git clone`'s
    destination (implied from `cwd`, the line's last absolute `cd`, when it has none), the
    copying/creating commands' destinations, `tar`'s `-C`/`-f`, `unzip`'s `-d`. Not yet judged against
    the root."""
    index = _command_index(words)
    for word in words[: (index if index is not None else len(words))]:
        yield from _efs_assignment_values(word)
    if index is None:
        return
    word = os.path.basename(words[index])
    arguments = words[index + 1 :]
    # (a) `-Dmaven.repo.local=<p>` on any command (`mvn`, `./mvnw`, a `java -jar` of Maven's own) and
    # its spaced form `-D maven.repo.local=<p>`; the same inside `export MAVEN_OPTS=…`.
    yield from _maven_repo_local_values(arguments)
    if word == "export":
        for argument in arguments:
            yield from _efs_assignment_values(argument)
    if word in {"npm", "npx", "yarn", "pnpm", "corepack"}:
        for _, value in _value_options(arguments, _EFS_NODE_PATH_OPTIONS):
            yield value
    # (b)
    if word == "git":
        destination = _git_clone_destination(arguments, cwd)
        if destination is not None:
            yield destination
    # (c)
    if word in _EFS_DESTINATION_COMMANDS:
        targeted = [
            value for _, value in _value_options(arguments, frozenset({"-t", "--target-directory"}))
        ]
        if targeted:
            yield from targeted
        else:
            operands = _operands(
                arguments, frozenset({"-t", "--target-directory", "-m", "--mode", "-o", "-g"})
            )
            if len(operands) >= 2 or (word == "ln" and operands):
                yield operands[-1]
    elif word in _EFS_EVERY_OPERAND_COMMANDS:
        yield from _operands(arguments, frozenset({"-m", "--mode", "-t", "--target-directory"}))
    elif word == "tar":
        for _, value in _value_options(
            arguments, frozenset({"-C", "--directory", "-f", "--file", "--one-top-level"})
        ):
            yield value
        # The bundled short form: `-xzf <archive>`, `czf <archive>` (the old style without the dash).
        for position, argument in enumerate(arguments):
            flags = (
                argument[1:]
                if argument.startswith("-") and not argument.startswith("--")
                else (argument if position == 0 and argument.isalpha() else "")
            )
            if len(flags) > 1 and flags.endswith("f") and position + 1 < len(arguments):
                yield arguments[position + 1]
    elif word == "unzip":
        for _, value in _value_options(arguments, frozenset({"-d"})):
            yield value


def _efs_cd_target(words: list[str], cwd: str | None) -> str | None:
    """The cwd after one simple command: an absolute `cd <dir>` sets it, a `cd` elsewhere (relative,
    `-`, none) makes it unknown, any other command leaves it."""
    index = _command_index(words)
    if index is None or words[index] != "cd":
        return cwd
    operands = _operands(words[index + 1 :])
    if len(operands) == 1 and operands[0].startswith("/"):
        return _normalise_efs_path(operands[0])
    return None


def efs_violation(command: str, *, efs_root: str, allowed: Sequence[str]) -> str | None:
    """Why a shell command may not run for *any* role, or `None` when it may: it writes code,
    build output or a local repository under
    `efs_root` outside the shared surface `allowed` (the run's `shared/` and the agent's own directory).

    Three shapes, read from the command line's tokens (`build_commands._tokens`, the `sh -c` script
    recursed into as `is_background_command` does): (a) a Maven local repository
    (`-Dmaven.repo.local=<p>`), an npm cache (`npm_config_cache=<p>`, `--cache <p>`) or prefix
    (`--prefix <p>`), yarn's `--cache-folder`, pnpm's `--store-dir`; (b) `git clone … <p>` with the
    destination under the root; (c) a writing redirection (`> <p>`, `>> <p>`), `tee <p>`, and the
    destination of `cp`, `rsync`, `install`, `ln`, every operand of `mkdir` and `mv`, `tar -C`/`-f <p>`,
    `unzip -d <p>`. A source under the root is a read and is not refused (`cp /mnt/aa/corpora/x/pom.xml
    .`, `git clone /mnt/aa/corpora/x.git /tmp/x`); a relative path is not judged (the cwd is the
    container's) - except that a `cd <absolute dir>` earlier in the line is remembered, so `cd <efs dir>
    && git clone <src>` is judged on its implied destination, and `-Dmaven.repo.local=<p>` is read inside
    a `MAVEN_OPTS=`/`MAVEN_ARGS=` assignment too.
    Code, build output and caches written under the shared mount dwarf the shared surface and are
    slow per file. The message names the rule, the operand and the policy in one line.
    """
    cwd: str | None = None
    for words, targets in _efs_simple_commands(command):
        candidates = list(targets)
        if words:
            candidates.extend(_efs_operands_of(words, cwd))
            cwd = _efs_cd_target(words, cwd)
            # A nested shell's script is read like the line (found by the shared reader, so
            # `-lc` and `-o pipefail -c` are read wherever `-c` is).
            script = shell_script_of(words)
            if script is not None:
                nested = efs_violation(script, efs_root=efs_root, allowed=allowed)
                if nested is not None:
                    return nested
        for raw in candidates:
            operand = _efs_operand(raw, efs_root, allowed)
            if operand is not None:
                return _efs_message(operand, efs_root)
    return None


def _efs_message(operand: str, efs_root: str) -> str:
    """The `efs` rule's one line: the rule, the operand, the policy."""
    return (
        f"writes {operand} under {efs_root} (rule `{RULE_EFS}`): code, build output and caches live on "
        "the session's local disk; publish a patch"
    )


#: The sixth rule: Maven's `-T`/`--threads` on the integration pass's whole-tree
#: run. See `threads_violation`.
RULE_THREADS = "threads"
#: The seventh: a `find` rooted at `/` or at the storage mount. See `find_violation`.
RULE_FIND = "find"
#: `find`'s starting points and the depth under which a `find` at `/` is a listing are read by
#: `build_commands` (`_find_roots`, `FIND_SHALLOW_MAXDEPTH`, so the
#: selection reader shares them) and imported above.


def _inside_workspace(directory: str) -> bool:
    """Whether a build's directory (`build_commands.build_invocations`) is one below the workspace
    root the reader can place: relative, not the root itself, not above it, not a home directory."""
    return not (
        directory in ("", ".") or os.path.isabs(directory) or directory.split("/")[0] in ("..", "~")
    )


#: The ledger key of the workspace's build roots (`resolved_build_roots`), one of
#: `agent_protocol.LEDGER_STASH_KEYS` by value.
BUILD_ROOTS_KEY = "build_roots"
#: The trace event of a resolution that changed the ledger's list: `roots`
#: (the whole list), `added` (the entries the held list lacked), `count`.
TRACE_NODE_BUILD_ROOTS = "build_roots"
PHASE_BUILD_ROOTS_RESOLVED = "resolved"
#: How deep below the workspace root a build root is looked for: `scratch/<repository>` is two.
BUILD_ROOT_DEPTH: int = _configured("build_root_depth")
#: How many directories one walk for build roots lists at most: the walk goes level by
#: level, so the shallow repositories are found before a wide tree below them spends the budget.
BUILD_ROOT_WALK_LIMIT: int = _configured("build_root_walk_limit")
#: Directories never walked for a build root: version control, build output, dependency trees.
_BUILD_ROOT_SKIP_DIRS: frozenset[str] = _configured("build_root_skip_dirs", frozenset)


def build_roots(workspace: Path | str | None) -> list[str] | None:
    """The Maven build roots below a workspace root, sorted, relative: every
    directory, up to `BUILD_ROOT_DEPTH` deep, that holds a `pom.xml` with none above it up to the
    root - the whole repositories of a workspace of repositories (`_is_build_root`'s reading, made
    once). `[]` when the root itself holds one (a single reactor: nothing below is a root) or no
    directory does; `None` when there is no tree to read. Hidden directories, build output and
    dependency trees are not walked, and nothing below a root is. The walk goes level by level
    and lists at most `BUILD_ROOT_WALK_LIMIT` directories: past the limit the roots
    found so far are the answer."""
    if workspace is None or not os.path.isdir(workspace):
        return None
    base = str(workspace)
    if os.path.isfile(os.path.join(base, "pom.xml")):
        return []
    found: list[str] = []
    level = [""]
    listed = 0
    for depth in range(BUILD_ROOT_DEPTH + 1):
        below: list[str] = []
        for relative in level:
            if listed >= BUILD_ROOT_WALK_LIMIT:
                return sorted(found)
            listed += 1
            try:
                with os.scandir(os.path.join(base, relative)) as entries:
                    files = set()
                    directories = []
                    for entry in entries:
                        if entry.is_dir(follow_symlinks=False):
                            directories.append(entry.name)
                        else:
                            files.add(entry.name)
            except OSError:
                continue
            if depth and "pom.xml" in files:
                found.append(relative)
                continue
            below.extend(
                f"{relative}/{name}" if relative else name
                for name in sorted(directories)
                if not name.startswith(".") and name not in _BUILD_ROOT_SKIP_DIRS
            )
        level = below
    return sorted(found)


def _outermost(roots: Iterable[str]) -> list[str]:
    """The entries of a list of build roots that lie below no other entry, sorted: nothing below
    a root is a root."""
    names = sorted({str(entry) for entry in roots})
    return [
        name
        for name in names
        if not any(name.startswith(f"{other}/") for other in names if other != name)
    ]


def resolved_build_roots(ledger: Any, workspace: Path | str | None) -> list[str] | None:
    """The run's build roots: the list the ledger carries (`BUILD_ROOTS_KEY` -
    resolved earlier in this process, or handed over with the ledger's stash by a process that
    could read the tree) united with `build_roots(workspace)` when this process can read a tree,
    and recorded on the ledger. Each call that has a
    readable tree reads it again, so a repository that appears in the workspace later is listed
    for the next agent built - and for every process its ledger is
    handed to; a narrower view of the tree removes nothing from the
    list, and an entry below another one is dropped (`_outermost`). Where the tree cannot be read
    the held list stands. `None` when neither exists: the rule then reads the tree it is given.
    Never raises: the list is guidance for one rule."""
    try:
        held = ledger.get(BUILD_ROOTS_KEY) if ledger is not None else None
        known = [str(entry) for entry in held] if isinstance(held, list) else None
        roots = build_roots(workspace)
        if roots is None:
            return known
        if known is not None:
            roots = _outermost([*known, *roots])
        if ledger is not None and roots != held:
            ledger[BUILD_ROOTS_KEY] = roots
            # The list a run's rule read is on the trace, once per change of it.
            log_audit_event(
                ledger,
                {
                    "node": TRACE_NODE_BUILD_ROOTS,
                    "phase": PHASE_BUILD_ROOTS_RESOLVED,
                    "roots": roots,
                    "added": [root for root in roots if root not in (known or ())],
                    "count": len(roots),
                },
            )
        return roots
    except Exception:  # noqa: BLE001 - an unreadable tree must not stop an agent being built
        return None


def _is_build_root(
    directory: str, workspace: Path | None, build_roots: Sequence[str] | None = None
) -> bool:
    """Whether a directory below the workspace root is itself a Maven build root:
    it holds a `pom.xml` and no directory above it, up to the workspace root, holds one -
    a whole repository in a workspace of repositories, not a module of a reactor. `False` without a
    workspace to read - unless `build_roots`, the list resolved where the tree was
    readable, names the directory."""
    if build_roots is not None and os.path.normpath(directory) in build_roots:
        return True
    if workspace is None or not (workspace / directory / "pom.xml").is_file():
        return False
    parts = directory.split("/")
    return not any(
        (workspace.joinpath(*parts[:depth]) / "pom.xml").is_file() for depth in range(len(parts))
    )


def threads_violation(
    command: str,
    *,
    cwd: str = ".",
    workspace: Path | None = None,
    build_roots: Sequence[str] | None = None,
) -> str | None:
    """Why the integration pass may not run a shell command, or `None` when it may:
    a Maven build of the whole tree - no `-pl`/`--projects` - with `-T`/`--threads`. The brief names the
    whole-tree run without `-T` (2 vCPU, a hard limit of 1,024 open files).
    A scoped run (`-pl <changed modules> -amd`) may be parallel. The
    guard applies it to `developer[integration]` only: a story child's build is one module's. Each
    build of a compound line is judged on its own: a parallel whole-tree build
    beside a scoped one is refused, a parallel scoped build beside a serial whole-tree one is not.
    A build that runs in a directory below the workspace root (`cd <module> &&
    mvn -T 1C test`, read from `cwd`, the guard's container anchor) builds the project rooted there,
    not the whole tree, and may be parallel like a scoped one; at the root, or in a directory the
    reader cannot place (absolute outside `cwd`, `..`, `~`), no module list is the whole tree.
    A directory that is itself a build root (`_is_build_root`, read from
    `workspace`, the guard's own view of the tree) is a whole tree too: where each top-level
    directory is a whole repository, `cd <repository> && mvn -T 1C test` is a parallel
    whole-repository build. Inside a module of a reactor, and without a workspace, it is not.
    A build the line starts through an indirection no rule can read
    (`build_commands.hidden_build_lines`: `bash retry.sh 3 mvn -T 1C test`, `$MVN -T 2 test`), or
    `build_commands.hidden_build_lines`: `bash retry.sh 3 mvn -T 1C test`, `$MVN -T 2 test`), or
    after a `cd` into a variable or a command substitution, is in no directory the reader can
    place: no module list is the whole tree. `build_roots` is the list of
    the workspace's build roots resolved where the tree was readable (`resolved_build_roots`): a
    guard whose process cannot see the workspace reads the list, so a parallel whole-repository
    build is refused there too; without a list and without a tree no directory is a build root.
    """
    # Each `mvn` of the line is judged on its own `-T` and its own `-pl`, so
    # `mvn -pl a test && mvn -T 1C test` does not pass its parallel
    # whole-tree second build.
    threads: str | None = None
    builds = build_invocations(command, cwd)
    # What an unreadable indirection starts runs where no reader can place it.
    for line in hidden_build_lines(command):
        builds.extend(
            ("$", tool, arguments) for _dir, tool, arguments in build_invocations(line, cwd)
        )
    for directory, tool, arguments in builds:
        if tool not in MAVEN_WORDS:
            continue
        placed = "$" not in directory and "`" not in directory
        if (
            placed
            and _inside_workspace(directory)
            and not _is_build_root(directory, workspace, build_roots)
        ):
            continue
        selection = _maven_build_selection(arguments)
        if selection is None or any(kind == "pl" for kind, _ in selection):
            continue
        threads = maven_threads_of(arguments)
        if threads is not None:
            break
    if threads is None:
        return None
    return (
        f"may not run the whole tree in parallel (`-T {threads}`, rule `{RULE_THREADS}`): the session "
        "has 2 vCPU and a bounded open-files limit, so the threads compete and builds fail; run the "
        "whole-tree command without `-T`, or name the changed modules (`-pl <modules> -amd`)"
    )


def find_violation(command: str, *, storage_root: str, workspace: str) -> str | None:
    """Why a shell command may not run for *any* role, or `None` when it may: a
    `find` whose starting point is `/`, the storage mount `storage_root` (the `efs` rule's root) or a
    directory above it - a walk of every mount, the network one included, which runs into the
    shell's timeout. A `find` with `-maxdepth` up to `FIND_SHALLOW_MAXDEPTH` is a listing and passes, as do
    `find .`, `find <workspace> …` and a directory *under* the mount. The hint names the workspace.
    """
    mount = _normalise_efs_path(storage_root)
    # A line break ends a command: a `find` on a later line of a script is one.
    for words, _ in _simple_commands(command, newlines=True):
        index = _command_index(words)
        if index is None or os.path.basename(words[index]) != "find":
            continue
        roots, depth = _find_roots(words[index + 1 :])
        if depth is not None and depth <= FIND_SHALLOW_MAXDEPTH:
            continue
        for root in roots:
            if not root.startswith("/"):
                continue
            path = _normalise_efs_path(root)
            if path == "/" or path == mount or _under(mount, path):
                return (
                    f"may not search the whole filesystem (`find {root}`, rule `{RULE_FIND}`): it "
                    "walks every mount, the network storage included, and runs into the shell's "
                    f"timeout; search the workspace (`find {workspace} …`) or name the directory "
                    "that holds what you look for"
                )
    return None


#: The rule of a wait loop around a process search that finds the loop itself.
#: See `wait_violation`.
RULE_WAIT = "wait"
#: The rules that read a *build* off a line: their refusal of a line that only the
#: indirect-build reader reads as a build (`build_commands.newly_read_build`) stays outside a soft
#: guard's bound.
NEWLY_READ_RULES: frozenset[str] = _configured("newly_read_rules", frozenset)
#: The words that open a shell loop; `done` closes one.
_LOOP_OPENERS: frozenset[str] = _configured("commands.loop_openers", frozenset)
#: The loops whose words up to `do` are a list the shell expands once, not a condition.
_LISTING_LOOPS: frozenset[str] = _configured("commands.listing_loops", frozenset)
#: The reserved words that may stand before a loop's opening word or before `done` in one simple
#: command (`do for …`, `then while …`, `{ done`): read past to find it.
_LIST_KEYWORDS: frozenset[str] = _configured("commands.list_keywords", frozenset)
#: `pgrep`'s options that take a value, so the value is not read as the pattern.
_PGREP_VALUE_OPTIONS: frozenset[str] = _configured("commands.pgrep_value_options", frozenset)
#: A parameter, command or arithmetic expansion in a pattern: its value is not on the line.
_PATTERN_EXPANSION = re.compile(r"\$[A-Za-z_{(]|`")


def _pgrep_full_pattern(arguments: Sequence[str]) -> str | None:
    """The pattern of a `pgrep` that matches against the full command line (`-f`, `--full`, alone
    or in a cluster such as `-af`), or `None`: a search by process name, by id or without a pattern.
    """
    full = False
    pattern: str | None = None
    skip = False
    for word in arguments:
        if skip:
            skip = False
        elif word.startswith("--"):
            full = full or word == "--full"
            skip = word in _PGREP_VALUE_OPTIONS
        elif word.startswith("-") and len(word) > 1:
            full = full or (word not in _PGREP_VALUE_OPTIONS and "f" in word[1:])
            # `-u agent`, or a cluster that ends with such an option (`-fu agent`).
            skip = f"-{word[-1]}" in _PGREP_VALUE_OPTIONS
        elif pattern is None:
            pattern = word
    return pattern if full else None


def _matches_its_own_line(pattern: str, command: str) -> bool:
    """Whether a process-search pattern finds the text of the line that spells it - what the shell
    running that line carries as its command line. A pattern holding an expansion is not judged (its
    value is not on the line); a bracketed one (`[t]ool build`) does not match its own spelling."""
    if not pattern or pattern == "$" or _PATTERN_EXPANSION.search(pattern):
        return False
    try:
        return re.search(pattern, command) is not None
    except re.error:
        return pattern in command


def wait_violation(command: str) -> str | None:
    """Why a shell command may not run for *any* role, or `None` when it may: a
    loop (`for`/`while`/`until`) polls `pgrep -f <pattern>` and the pattern matches the line itself.
    The shell that runs the loop carries the whole line - the pattern included - as its command line,
    so the search always finds a process and the loop can only end at its bound.
    Through the guard's shape - soft and bounded for the Developer
    family. Accepted: the same wait by process id (`kill -0`, `ps -p`, `pgrep -P`), a marker file, a
    bracketed pattern that cannot match its own spelling, a search by process name only (no `-f`) and
    a one-off search outside a loop. The message names the process id and the marker file.

    A search in the word list of a `for` loop is not polled: `for p in
    $(pgrep -f <pattern>); do …; done` captures the list once, before the first pass, and ends
    with it. The same loop inside a polling loop, and a
    search in the loop's own body, are still polled.
    """
    # The open loops, innermost last; `listing` while the words read are the innermost `for`
    # loop's list (from its `for` to its `do`), which the shell expands once.
    loops: list[str] = []
    listing = False
    for words, _ in _simple_commands(command, newlines=True):
        lead = 0
        while lead < len(words) and words[lead] in _LIST_KEYWORDS:
            if words[lead] == "do":
                listing = False
            lead += 1
        opener = words[lead] if lead < len(words) else None
        if opener in _LOOP_OPENERS:
            loops.append(opener)
            listing = opener in _LISTING_LOOPS
        elif opener == "done":
            if loops:
                loops.pop()
            listing = False
            continue
        polled = len(loops) - (1 if listing else 0)
        index = _command_index(words)
        if polled <= 0 or index is None or os.path.basename(words[index]) != "pgrep":
            continue
        pattern = _pgrep_full_pattern(words[index + 1 :])
        if pattern is not None and _matches_its_own_line(pattern, command):
            return (
                "may not wait in a loop on a process search by command line whose pattern the "
                f"line spells itself (`pgrep -f {pattern}`, rule `{RULE_WAIT}`): the loop's own "
                "shell carries the pattern on its command line, so the search always finds it and "
                "the loop only ends at its bound; wait on the process id (`$!` when you start the "
                "command, then `while kill -0 <pid> 2>/dev/null; do sleep 5; done`) or on a marker "
                "file the command writes when it ends"
            )
    return None


def background_violation(
    command: str, window_s: int = DEFAULT_INTEGRATION_SHELL_TIMEOUT_S
) -> str | None:
    """Why a shell command may not run for *any* role, or `None` when it may: it backgrounds a
    build or test run - `nohup`/`setsid`/`disown` around a
    build command, or a top-level `&` after one (`build_commands.is_background_command`).

    A backgrounded build (`nohup mvn … &`, then polling its log) runs outside the build lock
    (`BuildLockedSandbox` releases when the *shell's* stream ends, which is at once) and outside the
    shell's timeout, and its exit is read from a file. The message names the alternative: the foreground
    inside the shell's timeout - the integration pass's window is `window_s` (`Settings.
    integration_shell_timeout_s`) - or a `-pl`/`-am` split. One rule for every role through the guard's
    shape - soft and bounded for the Developer family, hard elsewhere. A backgrounded command that builds
    nothing (`sleep 5 &`, `tail -f … &`) is not refused.
    """
    if not is_background_command(command):
        return None
    return (
        "may not background a build or test run (`nohup … &`, `setsid`, a trailing `&`): run it in "
        f"the foreground inside the shell's timeout — the integration pass's window is {window_s} s — "
        "or split it with `-pl`/`-am`"
    )


def maven_install_violation(command: str) -> str | None:
    """Why a shell command may not run for *any* role, or `None` when it may: it asks
    Maven to `install` or `deploy`.

    A session resolves from the run's Maven snapshot (the tail of its chained local repository) and
    writes only its own `~/.m2` head; nothing it builds is for another session, and the gate's shared EFS
    repository is not its to write into. One rule for every role, through the guard's shape - soft
    and bounded for the Developer family, hard elsewhere. Maven lines only (`is_maven_install_command`):
    a Node publish is `node_install_violation`'s, under the Node toolchain.
    """
    if not is_maven_install_command(command):
        return None
    return (
        "may not run `mvn install`/`deploy`: a session resolves from the run's Maven snapshot and "
        "installs nothing into any repository — build and test with `mvn -o … test`"
    )


#: The directory of the run workspace that holds the repositories a polyrepo run clones:
#: `autonomous_agent.harness.multirepo.prepare_workspace` lays the start repository out as the workspace root
#: and every further clone under `scratch/<repo>`. The same literal as the harness's by value: the
#: product never imports the harness.
SCRATCH_DIR: str = _configured("scratch_dir")


def scope_repositories(scope: Sequence[str]) -> list[str]:
    """The cloned repositories a story's `writes_under` names, in order, once each:
    an entry `scratch/<repo>/…` or bare `scratch/<repo>` names `<repo>`; an entry `<repo>/…` or `<repo>`
    (a write set that names the repository without the `scratch/` prefix) names its first segment. An
    entry inside the start repository (`src/handlers`) contributes its first segment too, which names no
    clone and admits nothing a story could reach."""
    names: list[str] = []
    for entry in scope:
        parts = [p for p in _normalise_module(entry).split("/") if p and p != "."]
        if parts and parts[0] == SCRATCH_DIR:
            parts = parts[1:]
        if parts and parts[0] not in names:
            names.append(parts[0])
    return names


def node_scope_violation(
    command: str, scope: Sequence[str] | None, *, cwd: str = "."
) -> str | None:
    """Why a shell command may not run for a Developer with `scope` as its build scope under the Node
    toolchain, or `None` when it may.

    `None` scope - the integration pass, the whole-run Developer - is unrestricted. A story child's scope
    is its story's `writes_under`: the directory of each build of the line (`build_commands.build_invocations`,
    taken from `cwd` - the guard passes its container anchor, so `cd /workspace/scratch/x && …` reads as
    `scratch/x`) must be the start repository (the workspace root or a directory inside it) or
    `scratch/<repo>` for a repository the scope names (`scope_repositories`). `scratch/` itself is the
    whole estate - every cloned repository - and is refused as the integration pass's; another repository
    is refused naming the allowed ones; a directory above the workspace is foreign too. An undeclared
    scope (`()`) accepts the start repository and any single `scratch/<repo>` and still refuses `scratch`.
    A line that runs no build passes.
    """
    if scope is None or not is_build_command(command):
        return None
    # Every build of the line is judged on the directory it runs in, and the first
    # refusal is the line's, so `cd scratch/<own>
    # && npm test; cd ../<other> && npm test` does not pass its second build.
    for directory, _tool, _arguments in build_invocations(command, cwd):
        why = _node_directory_violation(directory, scope)
        if why is not None:
            return why
    return None


def _node_directory_violation(directory: str, scope: Sequence[str]) -> str | None:
    """`node_scope_violation`'s verdict on one build: the directory it runs in."""
    parts = [p for p in directory.split("/") if p]
    if not parts or directory == ".":
        return None
    declared = ", ".join(f"`{p}`" for p in scope) or "none declared"
    if os.path.isabs(directory) or parts[0] == "..":
        return _node_foreign_directory(directory, declared)
    if parts[0] != SCRATCH_DIR:
        return None  # inside the start repository
    if len(parts) == 1:
        return (
            "may not test the whole estate: a Node test command under `scratch/` runs every cloned "
            "repository; run `npm run test:unit` inside one repository your story writes under "
            f"({declared}) — the whole estate is the integration pass's, after every story"
        )
    if not scope or parts[1] in scope_repositories(scope):
        return None
    return _node_foreign_directory(directory, declared)


def _node_foreign_directory(directory: str, declared: str) -> str:
    return (
        f"may not run tests in `{directory}`: it lies outside your story's write set ({declared}); "
        "test only the start repository or `scratch/<repo>` for a repository your story writes under"
    )


def node_install_violation(command: str) -> str | None:
    """Why a shell command may not run for *any* role under the Node toolchain, or
    `None` when it may: it publishes, links or installs globally (`build_commands.is_node_install_command`:
    `npm publish`, `npm install -g`, `npm link`, `yarn global add`, `yarn link`, `yarn npm publish`). A
    session installs each repository's own dependencies into its `node_modules` and nothing into the
    image or any registry - the sentence `toolchain.NODE.install_sentence` states to the role."""
    if not is_node_install_command(command):
        return None
    return (
        "may not run `npm publish`, `npm link`, a global install or a yarn equivalent: a session "
        "installs into its own repository's `node_modules` only — test with `npm run test:unit`"
    )


#: How a build is written instead of through `eval` or `xargs`: the refusal's
#: closing sentence, followed by the toolchain's own example.
PLAIN_BUILD_SENTENCE = (
    "Write the build out as a plain command with every argument on the line, one command per build"
)


#: What a scope refusal of a build inside a `for` loop ends with when the loop's values are not
#: written on the line: the form the rule reads, so the next line is it.
LOOP_VALUES_SENTENCE = (
    "A build inside a `for` loop is read when the loop's values are words written on the line "
    "and its body uses the variable as `${name}` or `${{{name}}}` (`for {name} in <a> <b>; do …; "
    "done`): write the values out, or write one command per build"
)


#: What a scope refusal of a build inside a `while read` loop ends with: why
#: the loop's variable cannot be read - `build_commands.read_loops` - then the form that is.
WHILE_READ_SENTENCE = (
    "The values a `while read {name}` loop reads come from a file or a pipe, not from the line"
)
#: The form that is read, after `WHILE_READ_SENTENCE` and a colon - left out of a refusal that
#: already ends with the brief's own sentence about that form
#: (`toolchain.MAVEN_LITERAL_MODULES_SENTENCE`).
WHILE_READ_FORM = (
    "write them out in a `for` loop, whose body is read once per value (`for {name} in <a> "
    "<b>; do …; done`), or write one command per build"
)


def _loop_hint(why: str, command: str, unknown: Sequence[str]) -> str:
    """A scope refusal with what it says of the loop the refused build stands in:
    one sentence about the loop form that is read, never two.

    - a `for` loop whose values are not on the line: `LOOP_VALUES_SENTENCE` - unless the refusal
      already ends with the brief's module sentence, which names that loop itself (a module
      list with a variable: the two sentences would describe one form twice);
    - a `while read` loop around a build that uses its variable: `WHILE_READ_SENTENCE`, then
      `WHILE_READ_FORM` under the same condition."""
    names_loop = MAVEN_LITERAL_MODULES_SENTENCE in why
    if unknown:
        if names_loop:
            return why
        return f"{why.rstrip('.')}. {LOOP_VALUES_SENTENCE.format(name=unknown[0])}"
    reading = read_loops(command)
    if not reading:
        return why
    hint = WHILE_READ_SENTENCE.format(name=reading[0])
    if not names_loop:
        hint = f"{hint}: {WHILE_READ_FORM.format(name=reading[0])}"
    return f"{why.rstrip('.')}. {hint}"


def indirect_build_violation(
    command: str, scope: Sequence[str] | None, toolchain: Toolchain
) -> str | None:
    """Why a shell command may not run for a Developer with `scope` as its build scope,
    or `None` when it may: it hands a build tool to `eval` or `xargs`
    (`build_commands.indirect_build`), so the arguments the tool receives - the modules, the
    directory, the phases - are not the ones written on the line and no rule can read them. Under an
    undeclared scope (`()`) too; `None` scope - the integration pass - is unrestricted. A nested shell
    is not refused for being one: its script is read like the line itself.

    Under a declared scope only the other indirections no rule can read are refused the
    same way (`build_commands.unreadable_build`): a build tool handed to a script file run by a
    shell, to `find -exec`, to a parallel runner or to a wrapper the reader does not skip, a
    command word that is a variable the line assigns a build tool to, and a build with an unquoted
    variable among its arguments outside the module list. The same indirection without a build
    tool is not this rule's, and nothing is guessed: a script file that names no tool on the line
    passes. A build after a `cd` into a variable (`cd $D && mvn …`) is one of them: the
    directory the rule would read is a literal name, so the refusal says to name it."""
    if scope is None:
        return None
    through = indirect_build(command)
    through = f"`{through}`" if through is not None else None
    if through is None and scope:
        through = unreadable_build(command)
    if through is None:
        return None
    declared = ", ".join(f"`{p}`" for p in scope) or "none declared"
    example = (
        "`mvn -o -q -pl <module> test …`"
        if toolchain.name == MAVEN.name
        else "`cd scratch/<repo> && npm run test:unit`"
    )
    # A `cd` into a variable: the directory is what is missing from the line.
    directory = (
        ", and name the directory itself in the `cd`"
        if through.startswith((CD_INTO_VARIABLE, CD_INTO_SUBSTITUTION))
        else ""
    )
    return (
        f"may not start a build through {through}: what the build tool receives is not written on "
        f"the line, so it cannot be checked against your story's write set ({declared}). "
        f"{PLAIN_BUILD_SENTENCE}{directory} ({example})"
    )


def scope_violation(
    command: str,
    scope: Sequence[str] | None,
    toolchain: Toolchain,
    *,
    cwd: str = ".",
    multirepo: bool = False,
) -> str | None:
    """The scope rule of `toolchain`: `maven_scope_violation` - with `cwd`,
    the directory a `mvn` runs in - for Maven, `node_scope_violation` for Node. Under each, a
    line of the other toolchain is not
    scoped: there is no reactor to protect in a Node run and no clone estate in a Maven one. Before
    either, a build tool handed to `eval` or `xargs` is refused
    (`indirect_build_violation`); a build inside a nested shell's script (`bash -c '…'`) is judged
    by the toolchain's rule like any other build of the line.

    A build inside a `for` loop over values written on the line is judged once per value
    (`build_commands.unrolled_loops`): in `for m in mod-a mod-b; do mvn -o -q -pl
    $m test; done` and `for d in scratch/x scratch/y; do (cd $d && npm test); done`
    each iteration's module or directory
    is checked against the scope and the first one outside it is the refusal. A loop whose
    values are not on the line (a variable, a glob, a command's output) is refused,
    with `LOOP_VALUES_SENTENCE` after it: the form that is read.

    A refused build inside a `while read` loop is told the same
    (`WHILE_READ_SENTENCE`), and a refusal that already ends with the brief's sentence about the
    loop carries no second one (`_loop_hint`)."""
    why = _scope_violation_of(command, scope, toolchain, cwd=cwd, multirepo=multirepo)
    if why is None:
        return None
    # A refused line is read again with its literal loops written out; a line that
    # passes as written is not, so the reading only ever lifts a refusal.
    unrolled, unknown = unrolled_loops(command)
    if unrolled != command:
        why = _scope_violation_of(unrolled, scope, toolchain, cwd=cwd, multirepo=multirepo)
        if why is None:
            return None
    return _loop_hint(why, command, unknown)


def _scope_violation_of(
    command: str,
    scope: Sequence[str] | None,
    toolchain: Toolchain,
    *,
    cwd: str,
    multirepo: bool,
) -> str | None:
    """`scope_violation`'s verdict on one line as it is written."""
    why = indirect_build_violation(command, scope, toolchain)
    if why is not None:
        return why
    if toolchain.name == MAVEN.name:
        return maven_scope_violation(command, scope, cwd=cwd, multirepo=multirepo)
    return node_scope_violation(command, scope, cwd=cwd)


def _ln_links(arguments: list[str]) -> list[str] | None:
    """The link paths one `ln` creates, as written (relative to the directory it runs in), or `None`
    when it makes no symbolic link (no `-s` in a short-flag cluster, no `--symbolic`). With
    `-t DIR`/`--target-directory=DIR` each target lands in `DIR` under its basename; with two or more
    operands the link is the last operand, read textually (an existing directory there cannot be known
    from the line); with one it is the target's basename in the current directory."""
    symbolic = False
    target_dir: str | None = None
    operands: list[str] = []
    position = 0
    while position < len(arguments):
        argument = arguments[position]
        position += 1
        if argument == _BACKGROUND:
            break
        if argument == "--":
            operands.extend(arguments[position:])
            break
        if (redirection := _REDIRECTION.match(argument)) is not None:
            if not redirection.group("target") and redirection.group("dup") is None:
                position += 1  # `> file`: the next word is the redirection's, not an operand
            continue
        if argument.startswith("--"):
            option, equals, value = argument.partition("=")
            if option == "--symbolic":
                symbolic = True
            elif option in ("--target-directory", "--suffix") and not equals:
                value = arguments[position] if position < len(arguments) else ""
                position += 1
            if option == "--target-directory":
                target_dir = value
            continue
        if argument.startswith("-") and len(argument) > 1:
            cluster = argument[1:]
            for offset, flag in enumerate(cluster):
                if flag == "s":
                    symbolic = True
                elif flag in "tS":
                    rest = cluster[offset + 1 :]
                    if not rest:
                        rest = arguments[position] if position < len(arguments) else ""
                        position += 1
                    if flag == "t":
                        target_dir = rest
                    break
            continue
        operands.append(argument)
    if not symbolic:
        return None
    if target_dir is not None:
        return [os.path.join(target_dir, os.path.basename(op.rstrip("/"))) for op in operands]
    if len(operands) >= 2:
        return [operands[-1]]
    return [os.path.basename(op.rstrip("/")) for op in operands]


def root_link_violation(command: str, scope: Sequence[str] | None, *, cwd: str = ".") -> str | None:
    """A story child's symbolic link directly at the workspace root: `ln -s scratch/<clone> <clone>`
    then `cd /workspace/<clone> && mvn test` would pass the Maven scope rule,
    which reads the build directory by name. Each simple command is read as
    `build_commands.build_scope_dir` reads one, `cd <dir>` moving the current directory; an `ln` with
    `-s` whose link resolves (against that directory and the container anchor `cwd`, an absolute path
    under it made relative) to a single segment is refused. A link under `/tmp`, inside a repository
    (`a/b`) or outside the workspace (`..`) is not this rule's. `None` scope - the integration pass,
    the whole-run Developer - is unrestricted; mono and multirepo alike. The line is walked by
    `build_commands.commands_in_place`, so a `cd` ends at its subshell's close
    and an `ln` inside a nested shell's script is read in the shell's place."""
    if scope is None:
        return None
    anchor = os.path.normpath(cwd)
    for current, words, index in commands_in_place(command):
        word = words[index]
        if os.path.basename(word) != "ln":
            continue
        for link in _ln_links(words[index + 1 :]) or ():
            path = _join_dir(current, link)
            relative = _under_cwd(path, anchor) if os.path.isabs(path) else path
            if relative is None or relative in (".", "..") or relative.startswith(("../", "~")):
                continue
            if "/" not in relative:
                return (
                    f"may not create a symbolic link at the workspace root (`{relative}`): a link "
                    "there renames a repository for the build scope; build inside the repository's "
                    "own directory (`cd scratch/<repo> && …` or `cd <start_repo> && …`)"
                )
    return None


#: The eighth rule: a `git clone` on a workspace with an estate. See `clone_violation`.
RULE_CLONE = "clone"

#: Every rule this module applies to a shell line, in the order `_check_call` applies them.
RULES: tuple[str, ...] = (
    RULE_GIT,
    RULE_INSTALL,
    RULE_BACKGROUND,
    RULE_EFS,
    RULE_THREADS,
    RULE_FIND,
    RULE_WAIT,
    RULE_CLONE,
    RULE_SCOPE,
)


def _enabled_rules(names: Iterable[str]) -> frozenset[str]:
    """`[guardrails] rules` as a set; a name that is no rule is refused by name, so a typo cannot
    read as a rule that is on."""
    listed = list(names)
    unknown = [name for name in listed if name not in RULES]
    if unknown:
        raise ValueError(
            f"[guardrails] rules names {', '.join(map(repr, unknown))}: the rules are "
            f"{', '.join(RULES)}"
        )
    return frozenset(listed)


#: The rules that are applied: `[guardrails] rules`, all nine in the project
#: file. A rule an operator removes from the list is not applied - by any role, on a shell line or
#: (`efs`) on a file-editor path. The allow-list of tools and the path boundaries are not rules.
ENABLED_RULES: frozenset[str] = _configured("rules", _enabled_rules)

#: Name -> (`[guardrails]` key, the shape it is read through) of every table and bound above that
#: the project file holds; `configure` re-binds exactly these.
CONFIGURED_TABLES: dict[str, tuple[str, Callable[[Any], Any] | None]] = {
    "_PATH_KEYS": ("path_keys", tuple),
    "_COMMAND_KEYS": ("command_keys", tuple),
    "TREE_MUTATING_GIT": ("tree_mutating_git", tuple),
    "_STASH_INSPECTION": ("stash_inspection", tuple),
    "RELOCATION_ANCHOR": ("relocation_anchor", None),
    "RELOCATION_SKIP_DIRS": ("relocation_skip_dirs", frozenset),
    "RELOCATION_CANDIDATES_NAMED": ("relocation_candidates_named", None),
    "REFUSED_COMMAND_CHARS": ("refused_command_chars", None),
    "_MAVEN_MODULE_FLAGS": ("commands.maven_module_flags", tuple),
    "_MAVEN_FILE_FLAGS": ("commands.maven_file_flags", tuple),
    "_MAVEN_NO_BUILD": ("commands.maven_no_build", frozenset),
    "_EFS_NODE_PATH_OPTIONS": ("efs_node_path_options", frozenset),
    "_EFS_NPM_CACHE_VARIABLE": ("efs_npm_cache_variable", None),
    "_EFS_MAVEN_VARIABLES": ("efs_maven_variables", frozenset),
    "_MAVEN_REPO_LOCAL": ("maven_repo_local", None),
    "_GIT_CLONE_VALUE_OPTIONS": ("commands.git_clone_value_options", frozenset),
    "_GIT_GLOBAL_VALUE_OPTIONS": ("commands.git_global_value_options", frozenset),
    "_EFS_DESTINATION_COMMANDS": ("efs_destination_commands", frozenset),
    "_EFS_EVERY_OPERAND_COMMANDS": ("efs_every_operand_commands", frozenset),
    "BUILD_ROOT_DEPTH": ("build_root_depth", None),
    "BUILD_ROOT_WALK_LIMIT": ("build_root_walk_limit", None),
    "_BUILD_ROOT_SKIP_DIRS": ("build_root_skip_dirs", frozenset),
    "NEWLY_READ_RULES": ("newly_read_rules", frozenset),
    "_LOOP_OPENERS": ("commands.loop_openers", frozenset),
    "_LISTING_LOOPS": ("commands.listing_loops", frozenset),
    "_LIST_KEYWORDS": ("commands.list_keywords", frozenset),
    "_PGREP_VALUE_OPTIONS": ("commands.pgrep_value_options", frozenset),
    "SCRATCH_DIR": ("scratch_dir", None),
    "ENABLED_RULES": ("rules", _enabled_rules),
}


def configure(document: Mapping[str, Any] | None = None) -> None:
    """Re-read the allowed operations: from `document`, a resolved
    configuration, or from the project file and the operator's overlay as they are on disk now.

    Re-binds this module's tables, the command parser's (`build_commands.configure`) and the
    answers' (`answers.configure`), and the parser tables this module holds by name. The rule list is
    checked before anything is bound, so a refused document changes nothing. A `Guardrail` reads the
    tables at each call, so one built earlier follows; the toolchain records are read at import only.
    """
    global _GUARDRAILS, READ_ONLY_COMMANDS, FIND_SHALLOW_MAXDEPTH, HEREDOC_DATA_COMMANDS, MAVEN_WORDS
    effective = effective_document(document)
    _enabled_rules(effective["guardrails"]["rules"])
    build_commands.configure(effective)
    answers.configure(effective)
    _GUARDRAILS = effective["guardrails"]
    for name, (key, kind) in CONFIGURED_TABLES.items():
        globals()[name] = _configured(key, kind)
    READ_ONLY_COMMANDS = _read_only_commands()
    FIND_SHALLOW_MAXDEPTH = build_commands.FIND_SHALLOW_MAXDEPTH
    HEREDOC_DATA_COMMANDS = build_commands.HEREDOC_DATA_COMMANDS
    MAVEN_WORDS = build_commands.MAVEN_WORDS


def _clone_of(arguments: Sequence[str]) -> tuple[str | None, str, str | None] | None:
    """One `git …` line's clone as (`-C` directory or `None`, origin, destination or `None` when
    implied), or `None` when the subcommand is not `clone` or it names no origin."""
    rest = list(arguments)
    base: str | None = None
    while rest and rest[0].startswith("-"):
        option = rest.pop(0)
        if option in _GIT_GLOBAL_VALUE_OPTIONS and rest:
            value = rest.pop(0)
            if option == "-C":
                base = value
    if not rest or rest[0] != "clone":
        return None
    operands = _operands(rest[1:], _GIT_CLONE_VALUE_OPTIONS)
    if not operands:
        return None
    return base, operands[0], operands[1] if len(operands) >= 2 else None


def clone_violation(command: str, *, estate_source: str | None, cwd: str = ".") -> str | None:
    """Why a `git clone` may not run on a workspace with an estate, or `None` when
    it may. `estate_source` (`Settings.estate_source`) is the directory of the organisation's bare
    repositories; the brief names one shape, `git clone <estate>/<name>.git scratch/<name>` from the
    workspace root. A clone from a remote origin at the workspace root is a tree the run's diff does
    not read and a copy that is
    not the corpus's commit. Refused: an origin that is not a path under the estate (a URL, an `scp`
    form, another directory; `file://` is read as its path), and a destination that is not exactly
    `scratch/<name>` under the container anchor `cwd` - read as `root_link_violation` reads a link,
    `cd <dir>` and `git -C <dir>` moving the directory, an implied destination being the origin's
    basename. Both messages name the local path to clone from. Without an estate (`None`, `""`) the rule
    is off: a mono workspace has nothing to clone. Walked by `build_commands.commands_in_place`:
    a `cd` ends at its subshell's close, a clone inside a nested shell's
    script is read in the shell's place."""
    if not estate_source:
        return None
    estate = _normalise_efs_path(estate_source)
    anchor = os.path.normpath(cwd)
    for current, words, index in commands_in_place(command):
        word = words[index]
        if os.path.basename(word) != "git":
            continue
        clone = _clone_of(words[index + 1 :])
        if clone is None:
            continue
        base, origin, destination = clone
        name = posixpath.basename(origin.rstrip("/")).removesuffix(".git") or "<name>"
        brief = f"`git clone {estate}/{name}.git {SCRATCH_DIR}/{name}`"
        local = origin.removeprefix("file://")
        if not (local.startswith("/") and _under(_normalise_efs_path(local), estate)):
            return (
                f"may not clone `{origin}` (rule `{RULE_CLONE}`): this workspace's repositories are "
                f"the bare repositories under `{estate}`, at the commit the run is measured on - "
                f"clone the local one from the workspace root: {brief}"
            )
        directory = current if base is None else _join_dir(current, base)
        path = _join_dir(directory, destination if destination is not None else name)
        relative = _under_cwd(path, anchor) if os.path.isabs(path) else path
        parts = (relative or "").split("/")
        if relative is None or len(parts) != 2 or parts[0] != SCRATCH_DIR or parts[1] in ("", ".."):
            return (
                f"may not clone into `{path if relative is None else relative}` (rule "
                f"`{RULE_CLONE}`): a clone of the estate lives at `{SCRATCH_DIR}/<name>` under the "
                f"workspace root, where the run's diff reads it: {brief}"
                + temporary_clone_hint(path, name, SCRATCH_DIR)
            )
    return None


def install_violation(command: str, toolchain: Toolchain) -> str | None:
    """The install rule of `toolchain`: `maven_install_violation` for Maven,
    `node_install_violation` for Node; both are `RULE_INSTALL` to the guard. The build a line
    starts through an indirection no rule can read is judged too
    (`build_commands.hidden_build_lines`): `bash retry.sh 3 mvn install` is an install."""
    rule = maven_install_violation if toolchain.name == MAVEN.name else node_install_violation
    for line in (command, *hidden_build_lines(command)):
        why = rule(line)
        if why is not None:
            return why
    return None


class GuardrailViolation(PermissionError):
    """A tool call that would break an invariant from the requirements document.

    The message is written for a human. `tool` and `path` carry the same facts as data, so a caller
    recording the refusal builds its record from fields rather than by re-parsing an English
    sentence, which would break the first time the sentence was reworded.

    **Where a refusal goes differs by role.**

    * **In the Developer** a violation propagates out of `agent.invoke_async`, out of the node, and
      reaches `cli._drive_or_halt`, which writes a `HALT.md` quoting its message: a role that aimed
      outside its jail has produced nothing
      correctable, and a human is exactly who should see it.
    * **In the integration pass** it does not end the run.
      `nodes/integration.py` catches it, records it in `trace.jsonl` and returns a report saying the stage
      did not finish, so `run_report` still writes `status.md`. That guard is **soft and bounded** -
      the first N-1 refusals are cancelled calls carrying the message
      and a count, recorded as `guardrail`/`refused` events, and only the N-th
      (`Settings.max_soft_refusals`, default 3) takes the path this bullet describes: a refusal
      late in the stage must not cost every artifact after `task_gate`.

    **`HALT.md` names the message, not this type.** Out of a real `Agent` this exception does not arrive at the
    node frame as a `GuardrailViolation` at all: Strands' event loop wraps anything outside its own short
    list in an `EventLoopException` (`strands/event_loop/event_loop.py:398-404`), whose `__init__` does
    `super().__init__(str(original_exception))`. So the message survives verbatim, `isinstance(exc,
    GuardrailViolation)` is **False**, and this class is reachable only through `__cause__` /
    `original_exception` (**strands-agents 1.52.0**, on both refusal routes:
    `check_tool_name` and `_refuse_outside`). That is why `tool` and `path` below are fields: a caller
    recording a refusal has to reach through a wrapper to find them, and re-parsing an English sentence
    through two layers is not a thing to build on.

    `rule` names which of the shell rules refused the call - `git` (a
    tree-mutating git), `scope` (the build scope), `install` (`mvn install`/`deploy`),
    `background` (a backgrounded build), `efs` (code, build output or local repository
    under the EFS mount; the one rule the file-editor side raises too) - and is `None` for the jail, the
    allowlist and every other raise, so the `refused` event can count the rules apart without re-parsing
    the sentence either.
    """

    def __init__(
        self,
        message: str,
        *,
        tool: str | None = None,
        path: str | None = None,
        rule: str | None = None,
    ) -> None:
        super().__init__(message)
        self.tool = tool
        self.path = path
        self.rule = rule


def _iter_path_values(value: Any) -> Iterable[str]:
    """Yield every string reachable from a tool argument, at any nesting depth."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for inner in value.values():
            yield from _iter_path_values(inner)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_path_values(item)


#: `getattr`'s default for an event that carries no `selected_tool` (a test's stand-in): not `None`,
#: which is the SDK's "the lookup failed".
_NO_LOOKUP: Any = object()


class Guardrail(HookProvider):
    def __init__(
        self,
        *,
        role: str,
        allowed_tools: set[str],
        workspace: Path | None,
        output_model: type | None = None,
        output_models: Iterable[type] | None = None,
        read_only_tools: set[str] | None = None,
        container_tools: set[str] | None = None,
        soft: bool = False,
        max_soft_refusals: int | None = None,
        relocatable_read_tools: set[str] | None = None,
        ledger: RunLedger | None = None,
        container_root: str | None = None,
        build_scope: Sequence[str] | None = None,
        toolchain: Toolchain = MAVEN,
        multirepo: bool = False,
        integration_shell_timeout_s: int = DEFAULT_INTEGRATION_SHELL_TIMEOUT_S,
        efs_root: str = DEFAULT_EFS_ROOT,
        efs_allowed: Sequence[str] = (),
        sandbox_routed_tools: set[str] | None = None,
        estate_source: str | None = None,
        build_roots: Sequence[str] | None = None,
        trace_role: str | None = None,
    ) -> None:
        #: The label this role's tool events carry in the trace, where it is
        #: not `role` (the name the refusal's sentence uses): a soft refusal is recorded under it
        #: and with its attempt number, so the refusal pairs with the cancelled call's result.
        self.trace_role = trace_role or role
        #: The workspace's build roots, resolved where the tree was readable
        #: (`resolved_build_roots`): what the `threads` rule reads when this process cannot see the
        #: workspace. `None` - not resolved - leaves the rule to the tree.
        self.build_roots = list(build_roots) if build_roots is not None else None
        self.role = role
        #: The estate's bare-repository directory: `Settings.estate_source` from the
        #: Developer-family builders, `None` (the `clone` rule off) for every construction without the
        #: keyword and on a workspace with no estate. See `clone_violation`.
        self.estate_source = estate_source
        #: Host-jailed tools that *execute* in the container: the SDK's `file_editor`
        #: writes through `tool_context.agent.sandbox`, so a Developer whose agent holds the run
        #: container's `DockerSandbox` runs it there. Its paths are still jailed to the host workspace
        #: (`check_paths`), then translated to the container mount (`container_anchor`); a
        #: container-absolute path under the mount is mapped to the host first, so the jail can judge
        #: it; a relative path anchored to the host root would name a directory the container
        #: cannot write (`Read-only file system`).
        self.sandbox_routed_tools = set(sandbox_routed_tools or ())
        #: The `efs` rule's root and shared surface: a shell command or an edit that
        #: writes under `efs_root` outside `efs_allowed` is refused with `RULE_EFS`. The Developer-family
        #: builders pass `(ledger["shared"], ledger["run_dir"])`; the default surface is empty, so a guard
        #: built without the keyword refuses every write under the mount. See `efs_violation`.
        self.efs_root = efs_root
        self.efs_allowed: tuple[str, ...] = tuple(efs_allowed)
        #: The integration pass's shell window, named by the `background` rule's message:
        #: `Settings.integration_shell_timeout_s` from the Developer-family builders, the default
        #: for every construction without the keyword. The guard refuses the same shape whatever the value.
        self.integration_shell_timeout_s = integration_shell_timeout_s
        #: The toolchain whose scope and install rules a shell command is checked against:
        #: `MAVEN` by default;
        #: the Developer-family builders pass `toolchain_for(settings.toolchain)`. See
        #: `scope_violation` and `install_violation`.
        self.toolchain = toolchain
        #: The build scope a shell command's `mvn` is checked against: a story child's
        #: `writes_under` (`()` when the story declared none - `-pl` still required), `None` for the
        #: integration pass and the whole-run Developer, which build the whole tree. See
        #: `maven_scope_violation` and, under the Node toolchain, `node_scope_violation`.
        # A multirepo workspace (the trial root, every repository its own project).
        self.multirepo = multirepo
        self.build_scope: tuple[str, ...] | None = (
            tuple(build_scope) if build_scope is not None else None
        )
        # Relocated reads. Tools whose every declared path is a read, so a path
        # outside the workspace is corrected to the file's location inside it (`relocate`) rather than
        # refused; `file_editor`'s `view` is covered by `READ_ONLY_COMMANDS` without being named here.
        # Default empty: an unnamed tool's outside read is refused, so the opt-in widens reads and
        # never writes.
        self.relocatable_read_tools = set(relocatable_read_tools or ())
        #: The run ledger, only so a relocation can be written to `trace.jsonl` through the audit log's
        #: shared writer (`activity.log_audit_event`, never raises) with the recorder's own attempt
        #: number; `None` (a test, the ledger-less dry run) records on the object alone.
        self.ledger = ledger
        #: Every relocation this guardrail made, in order - the same facts as the trace events, for a
        #: caller without a ledger.
        self.relocations: list[Relocation] = []
        #: Refusal shape: False raises (the shipped default), True cancels the call with the
        #: violation's message so the model can retry. See `_before_tool_call`.
        self.soft = soft
        #: The soft shape's bound: with a
        #: bound N the first N-1 refusals are cancelled and counted, the N-th is raised hard; `None`
        #: keeps a soft guard unbounded (the A/B harness's acceptEdits parity). Meaningless
        #: on a hard guard. The integration pass's guards are built with `Settings.max_soft_refusals`.
        self.max_soft_refusals = max_soft_refusals
        #: How many refusals this guard has made softly, the N-th included.
        self.soft_refusals = 0
        #: Every soft refusal, in order - the same facts as the `refused` trace events.
        self.refusals: list[Refusal] = []
        # Tools that cannot reach the filesystem, so their arguments are not path-checked.
        #
        # Lorekeeper's
        # `get_file_components` takes a `file_path`, which is a key into a knowledge graph naming
        # a file in a repository this pipeline has no checkout of. `_PATH_KEYS` contains
        # `file_path`, so an architect's grounding query would look like an access, and
        # because authority roles carry no workspace it would raise `role architect may not touch the
        # filesystem`.
        #
        # A tool that reads files but confines every path itself is named here too, because a role
        # without a workspace could not otherwise call it: the shared-workspace tools (inside
        # `shared/`) and `source_read` (read-only, inside the working copy).
        #
        # An allowlist rather than a denylist, so the guardrail still checks by default: a
        # file-touching tool added later is covered unless someone names it exempt here.
        self.read_only_tools = set(read_only_tools or ())
        # Tools that *do* reach a filesystem, but not the one this check can see: they act inside a
        # container, whose isolation boundary is the container itself, so a path they name is a
        # **container** path that the host cannot meaningfully resolve. Their arguments are therefore
        # not path-checked at all.
        #
        # A second set rather than more names in `read_only_tools`, whose meaning is "cannot reach
        # the filesystem" - which a sandbox file editor plainly can. Two exemptions with two
        # different justifications, kept apart on purpose.
        #
        # Why the check is dropped rather than translated. `/workspace` names a directory inside the
        # container while this code runs on the host, where it usually does not exist - so
        # `Path.resolve()` degrades to text normalisation for the paths it accepts, and follows
        # *host* symlinks for the ones it rejects. There is nothing here to check against: the host
        # cannot see the container's filesystem, and asking the container would mean a `docker exec`
        # per tool call inside a hook that must never raise.
        #
        # A refusal here would enforce nothing: the same role's `sandbox_shell` declares
        # `command: str`
        # and `check_paths` scans an undeclared argument only when its value is *not* a `str`, so no
        # shell call can ever be refused on a path, and the shell can write any file the editor
        # can. A refusal would be a tool-choice penalty, not a
        # containment boundary.
        #
        # The *refusal* is what is given up, and nothing else: a relative path under a declared path key
        # is still anchored, by `_anchor_container_path` rather than by `_anchor`. Every command of
        # the vended editor calls `_validate_path`, which rejects a non-absolute path, so
        # `{"path": "pom.xml"}` unanchored
        # is a guaranteed lost turn, and the prompt points
        # the role at `/workspace`, which is also the container's `-w`, making a bare relative path
        # the likeliest thing a model writes.
        self.container_tools = set(container_tools or ())
        # The same configured root as text and **unresolved**, purely so a container tool's relative
        # path has something to be joined onto - an anchor, not a boundary. `self.workspace` below is
        # resolved, which is right for a host path and wrong here: `/workspace` names a directory
        # inside the container, and if a directory of that name happens to exist on *this* host as a
        # symlink, `resolve()` would anchor the model's write through it. Keeping the raw text is what
        # lets the anchoring be textual, which is the whole reason it is safe to do at all.
        #: Where a *relative* container path is anchored (`_anchor_container_path`): `container_root` when
        #: the caller names one (a Developer whose host jail is the run workspace and
        #: whose sandbox tools run in a container at `/workspace`), else the workspace itself.
        self.container_anchor = (
            container_root
            if container_root is not None
            else (workspace.as_posix() if workspace else None)
        )
        # A role's structured output is delivered as an injected tool named after
        # its Pydantic model, so the model's name has to be permitted or the role
        # cannot emit the artifact it exists to produce (`tool 'RequirementSet' is not
        # permitted for role business`). It is added here rather than at each call site so the allowlist and
        # the reason for the exemption stay in one place.
        #
        # **A role can be asked for more than one model, and every one is its artifact.**
        # `output_model` is the role's registered model; `output_models` are the
        # others it may be invoked with - for a segmented role, its sketch and its details model,
        # which `nodes/segments.py::_call` forces per invocation. One set, `output_tools`, so
        # the allowlist and the path-check
        # exemption below cannot disagree about which names are the role's own output.
        self.output_tools = {
            model.__name__ for model in (output_model, *(output_models or ())) if model is not None
        }
        self.allowed_tools = set(allowed_tools) | self.output_tools
        self.workspace = workspace.resolve() if workspace else None

    def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
        registry.add_callback(BeforeToolCallEvent, self._before_tool_call)

    def _before_tool_call(self, event: BeforeToolCallEvent) -> None:
        # The checked arguments are written back, because `check_call` may have anchored a relative
        # path to an absolute one and the *tool* has to receive that form. Both anchorings need this
        # write-back and for different reasons: on the host, `file_editor` resolves a relative path
        # against the process cwd rather than the workspace; in a container, the vended
        # `sandbox_file_editor` refuses a relative path outright. Strands lists `tool_use` in
        # `BeforeToolCallEvent._can_write`, so this is a supported mutation rather than a trick.
        name = event.tool_use["name"]
        arguments = event.tool_use.get("input", {}) or {}
        # A name the SDK's registry does not hold: `selected_tool` is `None` when
        # the lookup failed, so nothing could have run. A soft guard answers it - "no such tool" and the
        # role's tool list - and spends none of its bound. A hard guard raises; so does an event that does not
        # carry the lookup, and a registered tool outside the allowlist is still a refusal.
        if (
            self.soft
            and name not in self.allowed_tools
            and getattr(event, "selected_tool", _NO_LOOKUP) is None
        ):
            tools = sorted(self.allowed_tools)
            log_audit_event(
                self.ledger,
                {
                    "node": TRACE_NODE_GUARDRAIL,
                    "phase": PHASE_UNKNOWN_TOOL,
                    "role": self.trace_role,
                    "tool": truncate(str(name)),
                    "tools": tools,
                    "seq": current_attempt_seq(self.ledger, self.trace_role),
                },
            )
            event.cancel_tool = (
                f"no such tool {name!r}: the tools of role {self.role} are {', '.join(tools)} - "
                "call one of them by its exact name"
            )
            return
        try:
            event.tool_use["input"] = self.check_call(name, arguments)
        except GuardrailViolation as exc:
            # `soft` (the A/B harness's acceptEdits parity): the refusal reaches the
            # model as a cancelled tool call carrying this message - `cancel_tool` is in the
            # SDK's `_can_write` list, so this is the sanctioned shape - and the event loop
            # continues. The enforcement is identical either way; what differs is the blast
            # radius: a raise ends the run, a cancel costs the role one turn, which is what a CLI arm
            # gets from a denied edit under `--permission-mode acceptEdits`. Default hard: the
            # shipped pipeline's halt-on-violation is the traceability invariant.
            if not self.soft:
                # Recorded before it is raised, so a hard guard's refusal - a role
                # container's, a hosted session's - leaves a refusal event beside its `tool`/`attempt`.
                # The event only: `refusals` stays the soft guard's list.
                self._record_refusal(name, arguments, exc, count=1, hard=True, keep=False)
                raise
            # Bounded and recorded. The bound keeps a
            # model that loops on refused commands from spending the stage one turn at a time, and the
            # N-th refusal is the hard shape: it raises, `nodes/integration.py` records `unfinished`.
            # Recorded first, raised or cancelled second, so the N-th leaves an event too (`hard: true`).
            # A build rule's refusal of a line only the indirect-build reader reads as a build (a build
            # behind `timeout -s KILL <N>`, the prefix the toolchain note asks for) stays soft: it
            # is cancelled with the rule's message and recorded (`newly_read: true`), and spends
            # none of the bound.
            if exc.rule in NEWLY_READ_RULES and self._newly_read(arguments):
                self._record_refusal(
                    name, arguments, exc, count=self.soft_refusals, hard=False, newly_read=True
                )
                event.cancel_tool = str(exc)
                return
            self.soft_refusals += 1
            count = self.soft_refusals
            bound = self.max_soft_refusals
            hard = bound is not None and count >= bound
            self._record_refusal(name, arguments, exc, count=count, hard=hard)
            if bound is None:
                event.cancel_tool = str(exc)
                return
            if hard:
                raise GuardrailViolation(
                    f"{exc} - refusal {count} of {bound}: this stage ends here",
                    tool=exc.tool,
                    path=exc.path,
                    rule=exc.rule,
                ) from exc
            event.cancel_tool = f"{exc} - refusal {count} of {bound}; the {_ordinal(bound)} refused call ends this stage"

    def check_call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """The whole check, callable without a Strands event so a test can read it.

        Returns the arguments the tool should actually run with: the same mapping, except that a
        relative path under a declared path key is rewritten to its absolute form - against the run
        workspace for an ordinary tool, and against the container root for a `container_tools` one,
        which is the only difference the two branches below make to the arguments. A tool that is
        exempt from the path check is still not exempt from the tool-name allowlist.

        A file-editor `path` with a `..` segment is first rewritten to its normal form
        (`_normalise_editor_path`), so every check below judges the normal form; one the anchor
        made absolute is normalised and checked once more.
        """
        self.check_tool_name(name)
        asked = arguments.get("path") if isinstance(arguments, dict) else None
        normalised = self._normalise_editor_path(name, arguments)
        try:
            checked = self._check_call(name, normalised)
            renormalised = self._normalise_editor_path(name, checked)
            return checked if renormalised is checked else self._check_call(name, renormalised)
        except GuardrailViolation as violation:
            # A refusal names the path the agent asked for, not the form the check judged: the agent
            # and the audit (`arm_isolation`) recognise their own call.
            if normalised is not arguments and isinstance(asked, str):
                violation.path = asked
            raise

    def _normalise_editor_path(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """`arguments` with a file editor's `path` collapsed by `posixpath.normpath` when it holds a `..`
        segment.

        The SDK
        editor's `_validate_path` refuses any `..` segment - a lost turn on a path whose normal form is
        ordinary (`/workspace/../home/agent/.cache/…/File.java`). Normalising does not widen
        where a write may land: the anchor and the jail below judge
        the normal form, so a normal form outside the scope is refused. Only the
        editor tools (`VIEW_TOOLS`) and only their `path`; anything else is returned as is (identical).
        One `guardrail`/`path_normalised` audit event per rewrite.
        """
        raw = arguments.get("path")
        if name not in VIEW_TOOLS or not isinstance(raw, str) or ".." not in raw.split("/"):
            return arguments
        normal = posixpath.normpath(raw)
        if normal == raw:
            return arguments
        log_audit_event(
            self.ledger,
            {
                "node": TRACE_NODE_GUARDRAIL,
                "phase": PHASE_PATH_NORMALISED,
                "role": self.trace_role,
                "tool": name,
                "from": raw,
                "to": normal,
                "seq": current_attempt_seq(self.ledger, self.trace_role),
            },
        )
        return {**arguments, "path": normal}

    def _check_call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """`check_call`'s checks on arguments whose editor path is already normalised."""
        self.check_tool_name(name)
        # First, before every exemption below, because the exemptions are about *paths* and this is
        # about the tree itself: the Executer's `sandbox_shell` is a `container_tools` member whose
        # paths this process cannot judge, yet its `/workspace` is the same worktree every child
        # writes into. See `TREE_MUTATING_GIT`.
        for key in _COMMAND_KEYS:
            command = arguments.get(key)
            # The rules read the line without the bodies of here-documents that feed a file writer:
            # a source file's text runs nothing. The tool still gets the line as
            # written - `arguments` is not touched.
            # The rules that read a *build* off the line - install, parallel build, scope - read it
            # without the body of any here-document but a script's
            # (`build_commands.without_data_heredocs`, what the build lock and the background rule
            # read): an interpreter's source or another program's input is no shell
            # command, even when a source line starts with a build tool's name. The
            # other rules keep the narrower elision above.
            build_line = command
            if isinstance(command, str):
                build_line = without_data_heredocs(command)
                # A script file the line writes and then runs is read where it is run, by every
                # rule (`build_commands.with_written_scripts`).
                command = with_written_scripts(
                    command, elide_heredocs(command, only_for=HEREDOC_DATA_COMMANDS)
                )
            if (
                RULE_GIT in ENABLED_RULES
                and isinstance(command, str)
                and (sub := tree_mutating_git(command)) is not None
            ):
                raise GuardrailViolation(
                    f"role {self.role} may not rewind the run workspace: `git {sub}` moves or "
                    "discards the working tree, which every story's child shares and which the "
                    "run's diff is taken from; compare against the baseline with "
                    "`git show HEAD:<path>` or `git diff`, never by changing the tree",
                    tool=name,
                    rule=RULE_GIT,
                )
            # `mvn install`/`deploy`, on the same keys, for **every** role and before
            # the scope rule: an in-scope `mvn -pl own install` is still an install. See
            # `maven_install_violation`; under Node, `node_install_violation`.
            if (
                RULE_INSTALL in ENABLED_RULES
                and isinstance(build_line, str)
                and (why := install_violation(build_line, self.toolchain)) is not None
            ):
                raise GuardrailViolation(f"role {self.role} {why}", tool=name, rule=RULE_INSTALL)
            # A backgrounded build, on the same keys, for every role and before the
            # scope rule: `nohup mvn … &` escapes the build lock and the shell's timeout whatever module
            # it names. See `background_violation`.
            if (
                RULE_BACKGROUND in ENABLED_RULES
                and isinstance(command, str)
                and (why := background_violation(command, self.integration_shell_timeout_s))
                is not None
            ):
                raise GuardrailViolation(f"role {self.role} {why}", tool=name, rule=RULE_BACKGROUND)
            # A write under the EFS mount, on the same keys, for every role and before
            # the scope rule: an in-scope `mvn -pl own -Dmaven.repo.local=/mnt/aa/… test` still fills a
            # repository on EFS. See `efs_violation`.
            if (
                RULE_EFS in ENABLED_RULES
                and isinstance(command, str)
                and (
                    why := efs_violation(command, efs_root=self.efs_root, allowed=self.efs_allowed)
                )
                is not None
            ):
                raise GuardrailViolation(f"role {self.role} {why}", tool=name, rule=RULE_EFS)
            # The integration pass's parallel whole-tree run and a `find` over every mount,
            # on the same keys: `threads` for `developer[integration]`, `find` for every role.
            if (
                RULE_THREADS in ENABLED_RULES
                and isinstance(build_line, str)
                and self.role == INTEGRATION_LABEL
                and (
                    why := threads_violation(
                        build_line,
                        cwd=self.container_anchor or ".",
                        workspace=self.workspace,
                        build_roots=self.build_roots,
                    )
                )
                is not None
            ):
                raise GuardrailViolation(f"role {self.role} {why}", tool=name, rule=RULE_THREADS)
            if (
                RULE_FIND in ENABLED_RULES
                and isinstance(command, str)
                and (
                    why := find_violation(
                        command,
                        storage_root=self.efs_root,
                        workspace=self.container_anchor
                        or (self.workspace.as_posix() if self.workspace else "."),
                    )
                )
                is not None
            ):
                raise GuardrailViolation(f"role {self.role} {why}", tool=name, rule=RULE_FIND)
            # A wait loop around a process search that finds the loop's own shell,
            # on the same keys, for every role. See `wait_violation`.
            if (
                RULE_WAIT in ENABLED_RULES
                and isinstance(command, str)
                and (why := wait_violation(command)) is not None
            ):
                raise GuardrailViolation(f"role {self.role} {why}", tool=name, rule=RULE_WAIT)
            # A clone on a workspace with an estate: the origin is the estate's
            # bare repository and the target `scratch/<name>`. Off without an estate.
            if (
                RULE_CLONE in ENABLED_RULES
                and isinstance(command, str)
                and (
                    why := clone_violation(
                        command,
                        estate_source=self.estate_source,
                        cwd=self.container_anchor or ".",
                    )
                )
                is not None
            ):
                raise GuardrailViolation(f"role {self.role} {why}", tool=name, rule=RULE_CLONE)
            # The build scope, on the same keys and before the same exemptions: a
            # story child's `mvn` names its own modules or does not run. `None` is unrestricted. Under
            # Node the rule is the directory the build runs in, read from the container anchor
            # so `cd /workspace/scratch/<repo>` is the repository.
            if (
                RULE_SCOPE in ENABLED_RULES
                and isinstance(build_line, str)
                and (
                    why := scope_violation(
                        build_line,
                        self.build_scope,
                        self.toolchain,
                        cwd=self.container_anchor or ".",
                        multirepo=self.multirepo,
                    )
                )
                is not None
            ):
                raise GuardrailViolation(f"role {self.role} {why}", tool=name, rule=RULE_SCOPE)
            # A story child's symbolic link at the workspace root: the scope rule
            # reads a build directory by name, so `ln -s scratch/<clone> <clone>` would rename a repository
            # past it. Soft and counted like the scope refusals above. See `root_link_violation`.
            if (
                RULE_SCOPE in ENABLED_RULES
                and isinstance(command, str)
                and (
                    why := root_link_violation(
                        command, self.build_scope, cwd=self.container_anchor or "."
                    )
                )
                is not None
            ):
                raise GuardrailViolation(f"role {self.role} {why}", tool=name, rule=RULE_SCOPE)
        # The role's own structured output is its artifact, not a filesystem
        # operation, so its payload is not path-checked. This guard exists to stop a
        # role *touching* the filesystem; a requirement or design that merely names a
        # path touches nothing - a RequirementSet that quotes the workspace path is a correct
        # requirement, not an
        # access. Every other tool is still checked, including the write tool.
        if name in self.output_tools or name in self.read_only_tools:
            return arguments
        # `container_tools` is the third exemption and the only one that names a tool which really
        # does write: the path it writes to is inside a container, so this check cannot evaluate it
        # and the container bounds it instead. Per tool rather than per role, deliberately - a role
        # that also has a host-side file tool keeps the jail on that one.
        #
        # Its own branch rather than one more name in the test above, because it is the one exemption
        # that still rewrites: nothing is refused, and a relative path is anchored so the tool can
        # accept it at all.
        if name in self.container_tools:
            # The one path judgement a container tool gets: an absolute path under
            # the EFS mount means the same thing in the container and on the host, so the `efs` rule
            # can read it where the jail cannot.
            self._refuse_efs_paths(arguments, tool=name)
            return self._anchor_container_paths(arguments)
        # The tool name is threaded through so the violation can name it as data. Keyword-only and
        # defaulted, because `check_paths` is also called directly - by a caller that has arguments
        # and no tool.
        if name in self.sandbox_routed_tools and self.container_anchor is not None:
            # Jailed on the host, run in the container - see `__init__`.
            checked = self.check_paths(self._map_paths(arguments, self._from_container), tool=name)
            return self._map_paths(checked, self._to_container)
        return self.check_paths(arguments, tool=name)

    def _from_container(self, raw: str) -> str:
        """A container-absolute path under the mount, as the host path it names."""
        anchor = self.container_anchor
        if self.workspace is None or anchor is None or not posixpath.isabs(raw):
            return raw
        if raw == anchor or raw.startswith(anchor.rstrip("/") + "/"):
            return str(self.workspace / posixpath.relpath(raw, anchor))
        return raw

    def _to_container(self, raw: str) -> str:
        """A checked host path inside the workspace, as the container path the tool runs on."""
        if self.workspace is None or self.container_anchor is None:
            return raw
        path = Path(raw)
        if not path.is_absolute() or not self._inside(path):
            return raw
        relative = path.relative_to(self.workspace).as_posix()
        return (
            self.container_anchor
            if relative == "."
            else posixpath.join(self.container_anchor, relative)
        )

    def _map_paths(
        self, arguments: dict[str, Any], mapping: Callable[[str], str]
    ) -> dict[str, Any]:
        """`arguments` with every declared path (`_PATH_KEYS`) passed through `mapping`."""
        mapped = {
            raw: new
            for key, value in arguments.items()
            if key in _PATH_KEYS
            for raw in _iter_path_values(value)
            if (new := mapping(raw)) != raw
        }
        if not mapped:
            return arguments
        return {
            key: (self._rewrite(value, mapped) if key in _PATH_KEYS else value)
            for key, value in arguments.items()
        }

    def check_tool_name(self, name: str) -> None:
        if name not in self.allowed_tools:
            raise GuardrailViolation(
                f"tool {name!r} is not permitted for role {self.role}", tool=name
            )

    def _anchor(self, raw: str) -> Path:
        """Resolve `raw` the way this run means it: relative to the workspace, not the cwd.

        A relative path is the *only* form the Developer can write without reproducing an absolute
        prefix from memory, and one mis-reproduced word in that prefix ends the run, since
        an acyclic graph has nowhere to correct it. Resolution still happens, and the containment
        check below applies, so this
        widens what a role may *say* and not where a write may *land*.
        """
        path = Path(raw).expanduser()
        if not path.is_absolute() and self.workspace is not None:
            path = self.workspace / path
        # `..` is resolved *after* anchoring, so a relative path cannot use it to climb out - the
        # result is compared against the workspace like any other.
        return path.resolve()

    def _anchor_container_path(self, raw: str) -> str:
        """Anchor one *container* path to the container root: textual join, no resolution, no refusal.

        Not to a "jail root": nothing here refuses, and for the one role that has container tools
        nothing checks a path at all (see the module docstring). This is an anchor and only an anchor.

        Three properties:

        *No `Path.resolve()`.* Resolution runs on the host, where `/workspace` is at best a
        coincidence, so it could
        rewrite the model's target through a *host* symlink. `posixpath.join` against the raw,
        unresolved root cannot - it is string arithmetic in the container's own path model, which is
        POSIX whatever this host is.

        *No refusal, ever.* A container tool's arguments cannot be judged here (see
        `container_tools`), so this returns a value in every case. It widens what the role may *say*,
        exactly as `_anchor` does for the Developer, and not where anything may land.

        *Anchored precisely when the tool would otherwise have refused.* The condition is
        `posixpath.isabs`, which is the same test
        `strands/vended_tools/file_editor/file_editor.py::_validate_path` applies before every one of
        the vended editor's four commands - so a path the tool would have accepted is returned
        byte-for-byte, including an absolute container path outside the mount
        (`/tmp/ts-parent/pom.xml`), and the only form that changes is one that was a guaranteed lost
        turn. The SDK's own suggestion for the refused form is `posixpath.abspath`, computed against
        the host process cwd, which for a container is a directory that does not exist.

        `..` is not normalised *here*: `posixpath.join` leaves `/workspace/../etc` as written.
        `check_call` normalises a file editor's `path` before and after this anchor
        (`_normalise_editor_path`), because the SDK's `..` refusal costs a turn on paths whose normal
        form is ordinary; there is no containment argument either way, since the shell next to it can
        `cd ..` at will.
        """
        if self.container_anchor is None or posixpath.isabs(raw):
            return raw
        return posixpath.join(self.container_anchor, raw)

    def _anchor_container_paths(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """One container tool's arguments, with relative paths under declared keys made absolute.

        Only **declared** keys (`_PATH_KEYS`), for the reason `check_paths` gives about its two
        populations: an incidental path-looking string found by scanning a non-path argument can as
        easily be a search term or a fragment of a shell command, and rewriting one would corrupt the
        call. That is not a narrowing in practice - `sandbox_shell` declares only `command: str` and
        `timeout`, so nothing of its is ever rewritten, which is also why the shell and the editor
        still reach the same verdict for the same target.

        The mapping is returned unchanged, and identical, when nothing needed anchoring.
        """
        anchored: dict[str, str] = {}
        for key, value in arguments.items():
            if key not in _PATH_KEYS:
                continue
            for raw in _iter_path_values(value):
                replacement = self._anchor_container_path(raw)
                if replacement != raw:
                    anchored[raw] = replacement
        if not anchored:
            return arguments
        return {
            key: (self._rewrite(value, anchored) if key in _PATH_KEYS else value)
            for key, value in arguments.items()
        }

    @staticmethod
    def _rewrite(value: Any, absolute: dict[str, str]) -> Any:
        """Replace each path string with its anchored form, preserving the argument's shape."""
        if isinstance(value, str):
            return absolute.get(value, value)
        if isinstance(value, list):
            return [Guardrail._rewrite(item, absolute) for item in value]
        if isinstance(value, tuple):
            return tuple(Guardrail._rewrite(item, absolute) for item in value)
        if isinstance(value, dict):
            return {k: Guardrail._rewrite(v, absolute) for k, v in value.items()}
        return value

    def _refuse_efs_paths(self, arguments: dict[str, Any], *, tool: str | None) -> None:
        """The `efs` rule on the file-editor side: a declared path (`_PATH_KEYS`)
        of a writing call that is under `efs_root` and outside `efs_allowed` raises `RULE_EFS` with the
        path as data. A read (`_is_read_only`, or the editors' `view`) is not judged; a relative path is
        not either (`_efs_operand`)."""
        if RULE_EFS not in ENABLED_RULES:
            return
        if self._is_read_only(tool, arguments) or arguments.get("command") == "view":
            return
        for key, value in arguments.items():
            if key not in _PATH_KEYS:
                continue
            for raw in _iter_path_values(value):
                operand = _efs_operand(raw, self.efs_root, self.efs_allowed)
                if operand is not None:
                    raise GuardrailViolation(
                        f"role {self.role} {_efs_message(operand, self.efs_root)}",
                        tool=tool,
                        path=raw,
                        rule=RULE_EFS,
                    )

    def check_paths(self, arguments: dict[str, Any], *, tool: str | None = None) -> dict[str, Any]:
        self._refuse_efs_paths(arguments, tool=tool)
        declared = [
            v
            for key, value in arguments.items()
            if key in _PATH_KEYS
            for v in _iter_path_values(value)
        ]
        # also catch nested structures whose outer key is not itself a path key
        incidental: list[str] = []
        for key, value in arguments.items():
            if key not in _PATH_KEYS and not isinstance(value, str):
                incidental.extend(
                    v for v in _iter_path_values(value) if any(sep in v for sep in ("/", "\\"))
                )
        if not declared and not incidental:
            return arguments
        if self.workspace is None:
            raise GuardrailViolation(
                f"role {self.role} may not touch the filesystem",
                tool=tool,
                path=(declared or incidental)[0],
            )

        # Two populations, deliberately resolved differently. A value under a **declared** path key
        # is a path the tool's own schema names, so a relative one is anchored to the workspace and
        # handed back absolute. An **incidental** string only looks like a path - it was found by
        # scanning a non-path argument for a separator, and it can as easily be a search query or a
        # graph key - so it gets no new latitude: it is resolved and never rewritten.
        # Anchoring one would grant undeclared arguments a capability nobody asked for, and
        # rewriting one would corrupt the call.
        absolute: dict[str, str] = {}
        # Relocated reads: a declared path of a *read-only* operation that lands
        # outside the workspace is corrected to the file's location inside it when exactly one exists
        # (`relocate`), refused naming the candidates when several do, and refused as outside
        # when none does. A write is refused, whatever exists inside. Incidental
        # strings are never relocated, for the reason above: they may not be paths at all.
        read_only = self._is_read_only(tool, arguments)
        for raw in declared:
            anchored = self._anchor(raw)
            if self._inside(anchored):
                absolute[raw] = str(anchored)
                continue
            if read_only:
                candidates = self._relocation_candidates(raw)
                if len(candidates) == 1:
                    absolute[raw] = str(candidates[0])
                    self._record_relocation(tool, arguments, raw, candidates[0])
                    continue
                if len(candidates) > 1:
                    assert self.workspace is not None
                    named = ", ".join(
                        c.relative_to(self.workspace).as_posix()
                        for c in candidates[:RELOCATION_CANDIDATES_NAMED]
                    )
                    raise GuardrailViolation(
                        f"path {raw!r} is outside the run workspace and matches {len(candidates)} "
                        f"files inside it: {named} - name one of them",
                        tool=tool,
                        path=raw,
                    )
            self._refuse_outside(anchored, raw, tool)
        for raw in incidental:
            self._refuse_outside(Path(raw).expanduser().resolve(), raw, tool)

        if not absolute:
            return arguments
        return {
            key: (self._rewrite(value, absolute) if key in _PATH_KEYS else value)
            for key, value in arguments.items()
        }

    def _inside(self, resolved: Path) -> bool:
        """`_refuse_outside`'s test, as a predicate: the workspace itself or a path under it."""
        return self.workspace is not None and (
            resolved == self.workspace or self.workspace in resolved.parents
        )

    def _is_read_only(self, tool: str | None, arguments: dict[str, Any]) -> bool:
        """Whether this call only reads: a tool in `relocatable_read_tools`, or one whose `command`
        argument `READ_ONLY_COMMANDS` names. Anything else is treated as a write."""
        if tool is None:
            return False
        if tool in self.relocatable_read_tools:
            return True
        commands = READ_ONLY_COMMANDS.get(tool)
        return commands is not None and arguments.get("command") in commands

    def _existing_inside(self, parts: Sequence[str]) -> Path | None:
        """`<workspace>/<parts>` when it exists **and resolves inside the workspace** - a suffix that
        exists only through a symlink pointing out of the worktree is not a relocation."""
        if self.workspace is None or not parts:
            return None
        candidate = self.workspace.joinpath(*parts)
        if not candidate.exists():
            return None
        resolved = candidate.resolve()
        return resolved if self._inside(resolved) else None

    def _relocation_candidates(self, raw: str) -> tuple[Path, ...]:
        """Where a read of `raw` could be meant inside the workspace: `()`, one path, or several.

        Three rules, in order, each a cheaper and more specific reading than the next:

        1. **the anchor tail** - the components after the LAST `workspace` (the container anchor the
           prompt names) or after the LAST component equal to the workspace directory's own name (a
           sibling trial's `wt-x-1/...`), joined to the workspace, when that exists;
        2. **the longest existing suffix** - the parts from all-but-root down to the basename alone,
           the first that exists under the workspace;
        3. **a unique basename** - one walk of the workspace skipping `RELOCATION_SKIP_DIRS`; every
           entry named like the basename is a candidate, so two or more mean the caller must choose.

        Pure over the filesystem: nothing is written, nothing is recorded here. `..` is normalised
        before the parts are read (a `wt-x-1/../x` that *anchors* inside never reaches this method;
        `_anchor` accepts it first), and a target that resolves outside the workspace is dropped.
        """
        if self.workspace is None:
            return ()
        normalised = posixpath.normpath(raw.replace("\\", "/"))
        parts = [p for p in PurePosixPath(normalised).parts if p not in ("/", ".", "..", "~")]
        if not parts:
            return ()
        anchors = {RELOCATION_ANCHOR, self.workspace.name}
        for i in range(len(parts) - 1, -1, -1):
            if parts[i] in anchors:
                found = self._existing_inside(parts[i + 1 :])
                if found is not None:
                    return (found,)
                break
        for i in range(len(parts)):
            found = self._existing_inside(parts[i:])
            if found is not None:
                return (found,)
        name = parts[-1]
        hits: list[Path] = []
        for root, dirs, files in os.walk(self.workspace):
            dirs[:] = sorted(d for d in dirs if d not in RELOCATION_SKIP_DIRS)
            for entry in (*dirs, *files):
                if entry == name:
                    resolved = (Path(root) / entry).resolve()
                    if self._inside(resolved):
                        hits.append(resolved)
        return tuple(sorted(hits))

    def relocate(self, raw: str) -> Path | None:
        """The one place inside the workspace a read of `raw` can mean, or `None` when there is none
        or more than one. See `_relocation_candidates` for the three rules."""
        candidates = self._relocation_candidates(raw)
        return candidates[0] if len(candidates) == 1 else None

    def _record_relocation(
        self, tool: str | None, arguments: dict[str, Any], raw: str, target: Path
    ) -> None:
        """Keep the correction on the object and write it to `trace.jsonl` (never raises) with the
        recorder's attempt number, so the audit can pair it with the raw `attempt` event."""
        assert self.workspace is not None
        to = target.relative_to(self.workspace).as_posix()
        command = arguments.get("command")
        command = command if isinstance(command, str) else None
        self.relocations.append(Relocation(tool, command, raw, to))
        log_audit_event(
            self.ledger,
            {
                "node": TRACE_NODE_GUARDRAIL,
                "phase": PHASE_RELOCATED,
                "role": self.trace_role,
                "tool": tool,
                "command": command,
                "from": raw,
                "to": to,
                "seq": current_attempt_seq(self.ledger, self.trace_role),
            },
        )

    @staticmethod
    def _newly_read(arguments: dict[str, Any]) -> bool:
        """Whether the call's command holds a build only the indirect-build reader finds."""
        try:
            return any(
                isinstance(arguments.get(key), str) and newly_read_build(arguments[key])
                for key in _COMMAND_KEYS
            )
        except Exception:  # noqa: BLE001 - an unreadable line keeps the bounded shape
            return False

    def _record_refusal(
        self,
        tool: str,
        arguments: dict[str, Any],
        exc: GuardrailViolation,
        *,
        count: int,
        hard: bool,
        newly_read: bool = False,
        keep: bool = True,
    ) -> None:
        """Keep the soft refusal on the object and write it to `trace.jsonl` (never raises) with the
        recorder's attempt number - `_record_relocation`'s shape for the other thing this hook does
        instead of ending a role."""
        try:
            raw = arguments.get("command")
            command = raw if isinstance(raw, str) else None
            sub = tree_mutating_git(command) if command else None
            # The whole line with heredoc bodies elided, so it can be replayed.
            kept = (
                truncate(elide_heredocs(command), REFUSED_COMMAND_CHARS)
                if command is not None
                else None
            )
            refusal = Refusal(
                tool=tool,
                command=kept,
                sub=sub,
                path=exc.path,
                count=count,
                of=self.max_soft_refusals,
                hard=hard,
                rule=exc.rule,
                newly_read=newly_read,
            )
            if keep:
                self.refusals.append(refusal)
            log_audit_event(
                self.ledger,
                {
                    "node": TRACE_NODE_GUARDRAIL,
                    "phase": PHASE_REFUSED,
                    "role": self.trace_role,
                    "tool": tool,
                    "command": kept,
                    "sub": sub,
                    "path": exc.path,
                    # Which rule refused it: `git`, `scope`, `install`, or `None`.
                    "rule": exc.rule,
                    "count": count,
                    "of": self.max_soft_refusals,
                    "hard": hard,
                    **({"newly_read": True} if newly_read else {}),
                    # The type name, so a reader counting `GuardrailViolation` in the trace sees a soft
                    # refusal as well as the hard ones that still arrive wrapped in `EventLoopException`.
                    "cause": type(exc).__name__,
                    "seq": current_attempt_seq(self.ledger, self.trace_role),
                },
            )
        except Exception:  # noqa: BLE001 - a lost record must never become a lost turn
            return

    def _refuse_outside(self, resolved: Path, raw: str, tool: str | None) -> None:
        if resolved != self.workspace and self.workspace not in resolved.parents:
            raise GuardrailViolation(
                f"path {raw!r} resolves outside the run workspace {self.workspace}"
                + temporary_path_hint(raw, self.allowed_tools),
                tool=tool,
                path=raw,
            )
