"""The Node validation gate: per-test outcomes of a repository's own ``test`` script.

The Node counterpart of ``maven.py`` for a polyrepo corpus. The first
half is pure: ids and parsers, and ``outcomes`` choosing between them. The second half runs: ``plan``
reads a repository's manifest into its install and test commands and ``run_repo`` runs them as one
``sh -c`` in ``NODE_IMAGE`` under a container runtime, or in this process under
``maven.LOCAL_RUNTIME``, the way ``maven._mvn`` does (mirrored, not imported - the two gates share
only the runtime discovery and the sentinel). The third half is the gate:
``baseline_outcomes_node`` computes one repository's outcomes at its pin lazily and caches them,
``run_node_gate`` copies the arm's clones, runs each and fills ``maven.GateResult``, the Maven
gate's own result type, so every consumer of the Maven gate reads it. The module knows
nothing else of Maven.

**Differential, not absolute**, for the same reason as the Maven gate: a repository can ship red
at its pin, and an absolute "``npm test`` exits 0" gate would fail both arms equally and separate
nothing. What counts is whether an arm broke a test that was **passing before**, so the gate needs
*which* tests changed state, per test.

**Per-test outcomes, from the most machine-readable record the run left.** The corpus's
repositories report in three shapes: JUnit XML (jest-junit, tap-xunit, mocha-junit, the
``ts-node … --output=xunit`` runner), TAP 13 on stdout (tape), or jest's verbose text. ``outcomes``
takes them in that order of reliability - a JUnit file the run just wrote, else the JSON result a
plain ``jest`` script was asked for, else TAP in the captured stdout, else
jest's lines, else the runner's own summary line (``36 tests passed``, ``# pass 36``; counts
without ids) - and only when none of them says anything does the exit code become
one pseudo-test, ``<repo>::test::exit``, so a repository that prints nothing parseable still has one
differential outcome rather than none (its row reads ``unmeasured``, not one test). The chosen ``source`` travels with the outcomes so the gate
row can say which shape it judged by.

**The id shape is ``<repository>::<suite>::<test name>``.** The
repository is the only stable namespace across repositories whose suites repeat names (``routes``,
``handlers``); the suite is the JUnit ``classname``, else the enclosing ``testsuite`` name, else
the report's file stem, ``tap`` for stdout TAP and the test file for jest; ``#``, ``|``, ``,`` and
line breaks become a space because the journal splits ``REPAIRED_TEST`` lines on commas and the
Maven ids on ``#``, and ``::`` never appears in a Maven id, so the two shapes cannot collide.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from autonomous_agent import processes, project_config
from autonomous_agent.harness import harness_config
from autonomous_agent.harness.corpus import Member, make_clone, remove_clone
from autonomous_agent.harness.maven import (
    BUILT_FAILURE,
    BUILT_SUCCESS,
    LOCAL_RUNTIME,
    NO_SPACE,
    BaselineUnusable,
    GateResult,
    _newly_passing,
    _regressions,
    out_of_space,
)
from autonomous_agent.harness.maven import _gate_limits as gate_limits

#: The default Node for the corpus: the Debian image carries the compilers native modules need.
#: The gate's image and the default sandbox image of a Node run; the operator pulls it - the
#: suite never does.
NODE_IMAGE: str = project_config.default("toolchains.node.sandbox_image")
DEFAULT_NODE_TIMEOUT_S: int = harness_config.default("gate.node_timeout_s")

#: Where the arm images put Node 24 (``/opt/node24``): first on the PATH when the
#: runner is this process (``LOCAL_RUNTIME``), so the gate and the sandbox run the same Node.
NODE_BIN = "/opt/node24/bin"

# --- the Node a repository declares --------------------------------------------------------------
#
# A repository whose ``.nvmrc`` declares another major than the gate's can fail ``npm ci`` in a
# native module at the baseline and after the change alike. The docker-backed gate runs a
# tree under the major its own ``.nvmrc`` declares - the baseline's clone and the change's copy
# each from its own file - within ``GATE_MAJORS``; the in-process (hosted) gate has one Node and
# only records. ``engines.node`` is never read for a version: a range names none.

#: The majors a declaration may select (``[toolchains.node] gate_majors`` of the project file); a
#: declared major outside it runs under the default and the row says so (``node_fallback``).
GATE_MAJORS: tuple[int, ...] = tuple(
    int(major) for major in project_config.default("toolchains.node.gate_majors")
)
#: ``node_fallback`` under ``LOCAL_RUNTIME``: the orchestrator image carries one Node.
FALLBACK_HOSTED = "hosted gate has one Node"

_IMAGE_MAJOR = re.compile(r"^(?P<head>(?:.*/)?node:)(?P<major>\d+)(?P<tail>(?:[.-].*)?)$")
_NVMRC_VERSION = re.compile(r"^v?(\d+)(?:\.(?:\d+|x|\*))*$", re.IGNORECASE)
#: The LTS code names ``.nvmrc`` may hold as ``lts/<name>``; any other alias (``lts/*``, ``node``,
#: ``stable``) names no version the gate can pin, so it is no declaration.
LTS_MAJORS: dict[str, int] = {
    "argon": 4,
    "boron": 6,
    "carbon": 8,
    "dubnium": 10,
    "erbium": 12,
    "fermium": 14,
    "gallium": 16,
    "hydrogen": 18,
    "iron": 20,
    "jod": 22,
    "krypton": 24,
}


def default_major() -> int | None:
    """The major ``NODE_IMAGE`` names (``node:24-bookworm`` -> 24); ``None`` for an image whose
    name carries none (an operator's own image) - nothing is switched then."""
    match = _IMAGE_MAJOR.match(NODE_IMAGE)
    return int(match.group("major")) if match else None


def image_for(major: int | None) -> str:
    """``NODE_IMAGE`` with its major replaced by ``major`` (``node:18-bookworm``); ``NODE_IMAGE``
    itself for ``None``, for its own major and for an image whose name carries none."""
    match = _IMAGE_MAJOR.match(NODE_IMAGE)
    if major is None or match is None or major == int(match.group("major")):
        return NODE_IMAGE
    return f"{match.group('head')}{major}{match.group('tail')}"


def _declaration(text: str | None) -> str | None:
    """The first line of an ``.nvmrc`` that is neither blank nor a comment, stripped."""
    for line in (text or "").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            return line
    return None


def parse_nvmrc(text: str | None) -> int | None:
    """The major an ``.nvmrc`` declares: ``18``, ``v18.20.4``, ``18.x`` and ``lts/hydrogen`` are
    18; an alias outside ``LTS_MAJORS``, a range or anything else is ``None`` - no declaration."""
    line = _declaration(text)
    if line is None:
        return None
    match = _NVMRC_VERSION.match(line)
    if match:
        return int(match.group(1))
    if line.lower().startswith("lts/"):
        return LTS_MAJORS.get(line[4:].lower())
    return None


def read_nvmrc(tree: Path) -> str | None:
    """The text of ``tree/.nvmrc``; ``None`` when there is none or it cannot be read."""
    try:
        return (tree / ".nvmrc").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


@dataclass(frozen=True)
class NodeChoice:
    """Which Node one run uses: ``declared`` is the ``.nvmrc`` line as written (``None`` without
    one), ``used`` the major the run has (``None`` only when the gate's image names none) and
    ``fallback`` why a declared major was not used."""

    declared: str | None
    used: int | None
    fallback: str | None = None


def choose_node(nvmrc: str | None, runtime: str) -> NodeChoice:
    """The Node of a tree whose ``.nvmrc`` holds ``nvmrc``, under ``runtime``."""
    declared = _declaration(nvmrc)
    default = default_major()
    major = parse_nvmrc(nvmrc)
    if major is None or major == default:
        return NodeChoice(declared, default)
    if runtime == LOCAL_RUNTIME:
        return NodeChoice(declared, default, FALLBACK_HOSTED)
    if default is None:
        return NodeChoice(declared, default, f"the gate image {NODE_IMAGE} names no Node major")
    if major not in GATE_MAJORS:
        listed = ", ".join(str(m) for m in GATE_MAJORS)
        return NodeChoice(
            declared,
            default,
            f"Node {major} is not in toolchains.node.gate_majors ({listed})",
        )
    return NodeChoice(declared, major)


#: The Node each pin's baseline runs under when it is not the default: ``(repository, sha12) ->
#: major``, filled by ``pin_node``. A pin's ``.nvmrc`` never changes, so this is the memo of a pure
#: question; ``baseline_cache_path`` reads it to keep a baseline measured under one major apart
#: from the record of another.
_PIN_NODES: dict[tuple[str, str], int] = {}
_PIN_NODES_GUARD = threading.Lock()


def forget_pin_nodes() -> None:
    """Empty the memo (tests)."""
    with _PIN_NODES_GUARD:
        _PIN_NODES.clear()


def _pin_nvmrc(checkout: Path, sha: str) -> str | None:
    """``.nvmrc`` at ``sha`` of the repository at ``checkout``; ``None`` when the commit has none
    or git cannot answer (no such checkout)."""
    try:
        done = subprocess.run(
            ["git", "-C", str(checkout), "show", f"{sha}:.nvmrc"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except OSError, subprocess.SubprocessError:
        return None
    return done.stdout if done.returncode == 0 else None


def pin_node(corpus_root: Path, member: Member, runtime: str) -> NodeChoice:
    """The Node ``member``'s baseline runs under: ``choose_node`` of the ``.nvmrc`` at its pin,
    remembered for ``baseline_cache_path`` when it is not the default."""
    choice = choose_node(_pin_nvmrc(corpus_root / member.name, member.pinned_sha), runtime)
    key = (member.name, member.pinned_sha[:12])
    with _PIN_NODES_GUARD:
        if choice.used is not None and choice.used != default_major():
            _PIN_NODES[key] = choice.used
        else:
            _PIN_NODES.pop(key, None)
    return choice


def gate_majors_needed(
    corpus_root: Path, members: Iterable[Member], runtime: str
) -> dict[int, list[str]]:
    """The majors beside the default that the corpus's pins declare and the gate would run them
    under, each with its repositories - what the launch must find an image for. Empty under
    ``LOCAL_RUNTIME``."""
    needed: dict[int, list[str]] = {}
    if runtime == LOCAL_RUNTIME:
        return needed
    default = default_major()
    for member in members:
        used = pin_node(corpus_root, member, runtime).used
        if used is not None and used != default:
            needed.setdefault(used, []).append(member.name)
    return {major: sorted(needed[major]) for major in sorted(needed)}


def gate_majors_line(needed: Mapping[int, Sequence[str]]) -> str:
    """One launch line naming those majors and their repositories."""
    if not needed:
        return f"gate: every declared Node major is the default ({NODE_IMAGE})"
    parts = "; ".join(f"{major} ({', '.join(names)})" for major, names in needed.items())
    return f"gate: Node majors declared beside the default ({NODE_IMAGE}): {parts}"


def _inspect(argv: list[str]) -> int:
    try:
        return processes.run(
            argv, capture_output=True, text=True, timeout=60, check=False
        ).returncode
    except OSError, subprocess.SubprocessError:
        return 1


def gate_images_refusal(
    runtime: str,
    needed: Mapping[int, Sequence[str]],
    runner: Callable[[list[str]], int] | None = None,
) -> str:
    """``""`` unless a needed major's image is not on this box: then the refusal, naming each
    ``pull`` - inspected, never pulled (a preflight must not change machine state)."""
    if runtime == LOCAL_RUNTIME or not runtime:
        return ""
    ask = _inspect if runner is None else runner
    tool = Path(runtime).name
    missing = [
        (major, image_for(major))
        for major in needed
        if ask([runtime, "image", "inspect", image_for(major)]) != 0
    ]
    if not missing:
        return ""
    pulls = " && ".join(f"{tool} pull {image}" for _, image in missing)
    who = "; ".join(f"Node {major}: {', '.join(needed[major])}" for major, _ in missing)
    return (
        f"the Node gate runs a repository under the major its .nvmrc declares and "
        f"{len(missing)} image(s) are not present locally ({who}), so those repositories' gate "
        f"rows would fail after the arms were paid. Run `{pulls}` yourself and re-run - the "
        f"command is named, never run - or take the major out of [toolchains.node] gate_majors "
        f"to gate them under the default."
    )


#: The test script ``plan`` runs: the first of these present in ``package.json``'s ``scripts``.
#: Reporter-first - ``test:xunit``/``test:junit`` write the JUnit file ``outcomes`` prefers,
#: ``test:unit`` is what ``test`` runs nearly everywhere in the corpus and skips the suites that
#: need kafka/mysql/vault, and ``test`` is the fallback.
TEST_SCRIPTS: tuple[str, ...] = ("test:xunit", "test:junit", "test:unit", "test")

#: The folder the corpus's reporter scripts redirect into (``… | tap-xunit > ./test/results/xunit.xml``
#: in nine pinned repositories) and git-ignore (``**/test/results/*``), so a fresh clone never has it.
#: ``run_repo`` creates it before every run - the arm's gate copy and the baseline clone reach the test
#: command alike (without it the redirection fails, the run falls back to the
#: exit-code pseudo-test and the gate can flag no regression in that repository).
REPORT_DIR = Path("test/results")

#: The version of the conditions a cached baseline was computed under, in its file name
#: (``baseline_cache_path``). Raised whenever the gate's run changes what a baseline measures, so a
#: record made under other conditions is recomputed rather than read. The conditions of this
#: version: ``REPORT_DIR`` is created before the run, jest ``● Console`` blocks are not failing
#: tests, a plain ``jest`` script is asked for its JSON result, a runner's stdout summary is read
#: before the exit code (source ``summary``) and ids carry no running assertion number.
NODE_BASELINE_VERSION = 4

#: Where a plain ``jest`` test script is asked to write its JSON result, under
#: ``REPORT_DIR`` so the folder exists before the run; ``outcomes`` reads it before any text.
JEST_JSON_REPORT = REPORT_DIR / "aa-gate-jest.json"
#: The flags ``plan`` appends to such a script: jest's own reporter, no dependency of the repository.
JEST_JSON_FLAGS = f"--json --outputFile={JEST_JSON_REPORT.as_posix()}"
#: Where ``_container_argv`` mounts the repository: the prefix of every file name a containerised
#: jest writes into its JSON result, removed like the local tree's so both runners give one id.
CONTAINER_WORKDIR = "/ws"

#: The install commands. ``--immutable`` / ``--frozen-lockfile`` and ``ci`` refuse to rewrite a
#: lockfile (the pin's dependencies, not today's); ``--no-audit --no-fund`` drop two network round
#: trips and the banner.
#:
#: Yarn runs **through** ``corepack yarn …`` - never ``corepack enable``, which
#: symlinks into ``/usr/local/bin`` and fails ``EACCES`` under the gate's ``--user <uid>:<gid>``.
#: Corepack honours ``packageManager`` and needs only a writable ``COREPACK_HOME``, which both
#: runners point under the npm cache. Berry takes ``--immutable``, classic ``--frozen-lockfile``; a
#: repository whose ``.yarnrc.yml`` names a vendored ``yarnPath`` runs that file with ``node`` instead
#: (``yarn_vendored_install``), which works offline.
#:
#: Both npm commands carry ``--maxsockets`` (npm's default is 15): every parallel fetch holds a
#: socket, a tarball and cache-entry handles open, and ``npm ci`` can die with ``EMFILE`` on a
#: network-mounted npm cache under a 1,024 file-descriptor hard limit. A flag, not
#: ``NPM_CONFIG_MAXSOCKETS``, so the cap reads in
#: the gate's log; yarn's counterpart is ``YARN_NETWORK_CONCURRENCY`` in both runners' environment.
NPM_MAXSOCKETS: int = harness_config.default("npm_maxsockets")
NPM_CI = f"npm ci --no-audit --no-fund --maxsockets={NPM_MAXSOCKETS}"
NPM_INSTALL = f"npm install --no-audit --no-fund --maxsockets={NPM_MAXSOCKETS}"
YARN_BERRY_INSTALL = "corepack yarn install --immutable"
YARN_CLASSIC_INSTALL = "corepack yarn install --frozen-lockfile"
YARN_RUN = "corepack yarn"

#: Where corepack keeps the package managers it downloads: under the bind-mounted cache in the
#: container (``_container_argv``), ``<npm_cache>/_corepack`` in-process (``_local_env``) - both
#: writable by the gate's user and kept across runs. ``COREPACK_DEFAULT_TO_LATEST=0`` keeps a
#: repository without ``packageManager`` on corepack's known-good release instead of today's latest.
COREPACK_HOME_CONTAINER = "/home/node/.npm/_corepack"
COREPACK_DEFAULT_TO_LATEST = "0"
#: Yarn's parallel fetches (classic and Berry both read the variable; Berry's
#: default is 50), held to npm's ``NPM_MAXSOCKETS`` for the same file-descriptor limit.
YARN_NETWORK_CONCURRENCY = str(NPM_MAXSOCKETS)

#: The install path a run took (``RunPlan.how`` as planned, ``RepoRun.install_how`` as it went;
#: ``by_service[<repo>].install`` and the baseline's ``.install.json`` sidecar record it, so a
#: comparison can be read for the path both sides took).
HOW_CI = "ci"
HOW_CI_INSTALL = "ci\u2192install"
HOW_INSTALL = "install"
HOW_YARN = "yarn"
HOW_YARN_VENDORED = "yarn-vendored"
HOW_NONE = "none"

#: The markers ``NPM_CI_FALLBACK`` prints so ``run_repo`` can tell which path the chain took.
INSTALL_MARKER_CI = "aa-gate-install: ci"
INSTALL_MARKER_CI_INSTALL = "aa-gate-install: ci->install"
#: Printed before the one ``npm ci`` retry after an ``EMFILE``. The path stays
#: ``HOW_CI`` - the same install as a clean run, only repeated.
INSTALL_MARKER_CI_RETRY = "aa-gate-install: ci-retry (EMFILE)"

#: ``npm ci`` with its fallback: npm 11 refuses with ``EUSAGE`` a lock that is out of
#: sync with ``package.json`` (for example a macOS-only optional dependency, ``fsevents``, the
#: lock never recorded) - so the chain
#: runs ``npm ci`` into a temp file, echoes the output back, and on ``EUSAGE`` alone runs
#: ``npm install``; any other failure keeps its exit code and runs nothing more. The decision is made
#: from the repository's own files and npm's own answer, so the arm's copy and the baseline clone
#: take the same path for the same lock. It is one ``sh -c`` chain, so one cap and one runner argv
#: cover it.
#:
#: On ``EMFILE`` (too many open files - transient, see ``NPM_CI``) the chain
#: prints ``INSTALL_MARKER_CI_RETRY`` and runs ``npm ci`` once more; that run's exit code is the
#: chain's, so an ``EMFILE`` that persists fails after exactly one retry.
NPM_CI_FALLBACK = (
    'f="${TMPDIR:-/tmp}/aa-gate-install.$$"; '
    f'{NPM_CI} > "$f" 2>&1; rc=$?; cat "$f"; '
    f"if [ $rc -eq 0 ]; then rm -f \"$f\"; echo '{INSTALL_MARKER_CI}'; "
    f'elif grep -q EUSAGE "$f"; then rm -f "$f"; echo \'{INSTALL_MARKER_CI_INSTALL}\'; {NPM_INSTALL}; '
    f'elif grep -q EMFILE "$f"; then rm -f "$f"; echo \'{INSTALL_MARKER_CI_RETRY}\'; {NPM_CI}; '
    'else rm -f "$f"; exit $rc; fi'
)

_YARN_PATH = re.compile(r"^\s*yarnPath\s*:\s*[\"']?([^\"'\s#]+)[\"']?\s*(?:#.*)?$", re.MULTILINE)
_YARN_MAJOR = re.compile(r"^yarn@(\d+)")


def yarn_vendored_install(yarn_path: str) -> str:
    """The install command of a repository that vendors its yarn release (``.yarnrc.yml`` ``yarnPath``)."""
    return f"node {yarn_path} install --immutable"


def _yarn_path(repo_dir: Path) -> str | None:
    """The ``yarnPath`` of ``.yarnrc.yml`` when the file names one, else ``None`` (a named path
    that is missing fails the install either way - Berry reads the same setting)."""
    try:
        text = (repo_dir / ".yarnrc.yml").read_text(encoding="utf-8")
    except OSError:
        return None
    match = _YARN_PATH.search(text)
    if match is None:
        return None
    return match.group(1)


#: Where ``outcomes`` found what it reports, in precedence order.
SOURCES: tuple[str, ...] = (
    "junit",
    "jest_json",
    "tap",
    "jest",
    "summary",
    "junit_stdout",
    "exit_code",
)
#: The source of a JUnit document found in the run's output, and the suite of a case
#: there that names none (a file's case falls back to the file's stem).
JUNIT_STDOUT = "junit_stdout"
JUNIT_STDOUT_SUITE = "stdout"

#: The suite name of TAP read from stdout: tape names no file, only the test.
TAP_SUITE = "tap"
#: The suite of a jest line printed before any ``PASS``/``FAIL`` file header.
JEST_SUITE = "jest"
#: The suite of the ids ``summary_outcomes`` makes from a runner's counts.
SUMMARY_SUITE = "summary"

#: How the gate reports progress: ``progress(repository, phase, fields)``
#: with phase ``start`` (fields empty; ``retry: network`` on the second start of a retried run)
#: / ``end`` (``built``, ``tests``, ``elapsed_s``, ``source``)
#: around a repository's run in ``run_node_gate``, and ``baseline_start`` (empty) / ``baseline_end``
#: (``tests``, ``elapsed_s``; or ``error``, ``elapsed_s``) around a baseline computation in
#: ``baseline_outcomes_node``. ``None`` reports nothing; a cached or remembered baseline reports
#: nothing either (it ran nothing).
Progress = Callable[[str, str, Mapping[str, Any]], None]

#: Directories a report search never enters: vendored packages carry their own fixtures, and a
#: repository's ``.git`` holds no report.
_PRUNED_DIRS = frozenset({"node_modules", ".git"})

_SEPARATORS = re.compile(r"[#|,\r\n]")
_SPACES = re.compile(r"\s+")

# TAP 13: ``ok 1 - name``, ``not ok 2 name``, ``ok`` alone; the dash is optional in the protocol.
_TAP_LINE = re.compile(r"^(\s*)(not )?ok\b\s*(\d+)?\s*-?\s*(.*)$")
# A ``# SKIP``/``# TODO`` directive after the description, any case, with or without a reason.
_TAP_DIRECTIVE = re.compile(r"^(.*?)\s*#\s*(skip|todo)\b.*$", re.IGNORECASE)
# tape's footer and the summary comments other producers print - never a test's name.
_TAP_SUMMARY = re.compile(r"^\s*#\s*(tests|pass|fail|ok|skip|todo)\b", re.IGNORECASE)
_TAP_SUBTEST = re.compile(r"^(\s*)#\s*Subtest:\s*(.*)$")
_TAP_COMMENT = re.compile(r"^(\s*)#\s*(.*)$")

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_JEST_HEADER = re.compile(r"^\s*(PASS|FAIL)\s+(.+?)\s*$")
_JEST_DURATION = re.compile(r"\s*\(\d+(?:\.\d+)?\s*m?s\)\s*$")
# U+2713 check mark / U+221A square root (Windows consoles) = passed; U+2715 multiplication x /
# U+00D7 = failed; U+25CB white circle = skipped; U+25CF black circle = a failure header.
_JEST_PASS = re.compile(r"^\s*[✓√]\s+(.*)$")
_JEST_FAIL = re.compile(r"^\s*[✕×]\s+(.*)$")
_JEST_SKIP = re.compile(r"^\s*○\s+(.*)$")
_JEST_FAILURE_HEADER = re.compile(r"^\s*●\s+(.+?)\s*$")
#: jest separates the describe path from the title with U+203A in a failure header.
_JEST_PATH_SEPARATOR = "›"
#: ``●`` headers that are not a test: the buffered console output of a file
#: and jest's own notices. ``Test suite failed to run`` is not among them - that file did fail.
_JEST_NOTICE_HEADER = re.compile(
    r"^(?:Console$|Cannot log after tests are done\b|Deprecation Warning\b|Validation Warning\b)"
)
#: The title of a file jest could not run, in its text and - for the same id - from its JSON result.
JEST_SUITE_FAILED = "Test suite failed to run"
#: A plain jest invocation as a ``package.json`` script: optional ``VAR=value`` words,
#: ``cross-env`` and ``npx`` before the ``jest`` word; ``_SHELL_OPERATOR`` rules out a chain, whose
#: appended flags would reach another command.
_JEST_SCRIPT = re.compile(r"^(?:(?:[A-Za-z_][A-Za-z0-9_]*=\S*|cross-env|npx)\s+)*jest(?:\s|$)")
_SHELL_OPERATOR = re.compile(r"[;&|<>`]|\$\(")


# A runner's own closing summary, one count per line: ava's ``N tests passed`` /
# ``N tests failed``, the TAP trailer of tape and node's runner ``# pass N`` / ``# fail N``, mocha's
# ``N passing (2s)`` / ``N failing``. Whole lines only, so prose that merely holds the words is not one.
_SUMMARY_PASSED = (
    re.compile(r"^\s*(\d+) tests? passed\s*$"),
    re.compile(r"^\s*#\s*pass\s+(\d+)\s*$"),
    re.compile(r"^\s*(\d+) passing(?:\s+\(\S+\))?\s*$"),
)
_SUMMARY_FAILED = (
    re.compile(r"^\s*(\d+) tests? failed\s*$"),
    re.compile(r"^\s*#\s*fail\s+(\d+)\s*$"),
    re.compile(r"^\s*(\d+) failing\s*$"),
)
# jest's closing line holds both: ``Tests:  1 failed, 2 skipped, 5 passed, 8 total``.
_SUMMARY_JEST = re.compile(r"^Tests:\s+(.*\b\d+ total)\s*$")
_SUMMARY_JEST_PASSED = re.compile(r"\b(\d+) passed\b")
_SUMMARY_JEST_FAILED = re.compile(r"\b(\d+) failed\b")


def _clean(text: str) -> str:
    """One id component: ``#``, ``|``, ``,`` and line breaks become a space, runs collapse."""
    return _SPACES.sub(" ", _SEPARATORS.sub(" ", text)).strip()


def _key(suite: str, name: str) -> str:
    return f"{_clean(suite)}::{_clean(name)}"


def test_id(repo: str, suite: str, name: str) -> str:
    """``<repo>::<suite>::<name>`` with both components sanitised (see the module docstring)."""
    return f"{repo}::{_key(suite, name)}"


def _record(outcomes: dict[str, str], key: str, outcome: str) -> None:
    """A repeated id stays ``fail`` once any occurrence failed."""
    if outcomes.get(key) != "fail":
        outcomes[key] = outcome


# The running assertion number a TAP-to-xunit report puts before every title: ``#17 should be equal``.
_ORDINAL = re.compile(r"^#\d+\s+(?=\S)")


def _occurrence(seen: dict[str, int], key: str) -> str:
    """``key`` for its first occurrence in ``seen``, ``key @<n>`` for its n-th:
    what keeps two assertions of one title apart when the runner's running number is not in
    the id. The index counts within the same suite and title only, so a test added elsewhere moves
    no id; one added under the same title moves only the later ones of that title."""
    seen[key] = seen.get(key, 0) + 1
    return key if seen[key] == 1 else f"{key} @{seen[key]}"


def _local(tag: Any) -> str:
    """An element's local name, with the ``{namespace}`` prefix ElementTree attaches removed."""
    return str(tag).rsplit("}", 1)[-1]


def parse_junit(paths: Iterable[Path]) -> dict[str, str]:
    """JUnit XML files into ``{"<suite>::<name>": "pass" | "fail"}``.

    Every ``<testcase>``: suite = its non-empty ``classname``, else the nearest enclosing
    ``<testsuite name>``, else the file's stem; a ``<failure>``/``<error>`` child is ``fail``, a
    ``<skipped>`` child is omitted, anything else is ``pass``. That one rule reads jest-junit
    (``classname`` = the describe path), tap-xunit (no ``classname``; ``testsuite@name`` = the test
    file, names ``#N title``) and mocha-junit (``classname`` = the title, ``name`` = the full title).

    The ``#N`` of such a name is the runner's running assertion number, not
    part of the test - with it in the id, one added test would renumber every later id. It is
    removed and the id is the suite and the
    title, a repeated title taking its occurrence index (``_occurrence``). A name without that
    prefix is kept as written and a repeated one stays one id.

    A file that does not parse - an arm's half-written report, a truncated file, a missing path - is
    skipped, not raised: one bad report must not fail the gate.
    """
    # defusedxml, as maven.py's surefire read: the reports are files on disk in a tree an arm wrote
    # into, so entity expansion is reachable.
    import defusedxml.ElementTree as ET
    from defusedxml.common import DefusedXmlException

    outcomes: dict[str, str] = {}
    seen: dict[str, int] = {}
    for path in paths:
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError, DefusedXmlException, OSError:
            continue
        _junit_cases(root, Path(path).stem, outcomes, seen)
    return outcomes


def _junit_cases(root: Any, fallback: str, outcomes: dict[str, str], seen: dict[str, int]) -> None:
    """Record every ``<testcase>`` under ``root`` into ``outcomes`` by ``parse_junit``'s rule;
    ``fallback`` is the suite of a case that names none and sits in no named ``<testsuite>``."""
    parents = {child: parent for parent in root.iter() for child in parent}
    for case in root.iter():
        if _local(case.tag) != "testcase":
            continue
        name = (case.get("name") or "").strip()
        if not name:
            continue
        suite = (case.get("classname") or "").strip()
        if not suite:
            suite = _enclosing_suite_name(case, parents) or fallback
        children = {_local(child.tag) for child in case}
        if "skipped" in children and not children & {"failure", "error"}:
            continue
        if _ORDINAL.match(name):
            key = _occurrence(seen, _key(suite, _ORDINAL.sub("", name)))
        else:
            key = _key(suite, name)
        _record(outcomes, key, "fail" if children & {"failure", "error"} else "pass")


_JUNIT_ROOT = re.compile(r"<testsuites[\s>].*</testsuites\s*>", re.DOTALL)
_JUNIT_SUITE = re.compile(r"<testsuite[\s>].*?</testsuite\s*>", re.DOTALL)
# What XML 1.0 cannot carry: the control characters a captured log line brings (colour codes).
_XML_INVALID = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def parse_junit_text(text: str) -> dict[str, str]:
    """A JUnit document printed in a run's output into ``parse_junit``'s outcomes:
    a test script that pipes its results through an xunit formatter without
    redirecting them leaves no report file - the document is on stdout, after the package
    manager's own lines.

    Read: the text from the first ``<testsuites`` to the last ``</testsuites>``, else every
    ``<testsuite>…</testsuite>`` element under one root; colour codes and the control characters
    XML cannot carry are removed first (a ``<system-out>`` holds captured log lines). A case
    without a suite takes ``JUNIT_STDOUT_SUITE``. Output without such a document, a document cut
    short, one other output is interleaved with so that it no longer parses, or one without a
    case yields ``{}`` - never an exception.
    """
    if "<testcase" not in text:
        return {}
    import defusedxml.ElementTree as ET
    from defusedxml.common import DefusedXmlException

    cleaned = _XML_INVALID.sub("", _ANSI.sub("", text))
    whole = _JUNIT_ROOT.search(cleaned)
    if whole is not None:
        document = whole.group(0)
    else:
        suites = _JUNIT_SUITE.findall(cleaned)
        if not suites:
            return {}
        document = f"<testsuites>{''.join(suites)}</testsuites>"
    try:
        root = ET.fromstring(document)
    except ET.ParseError, DefusedXmlException, ValueError:
        return {}
    outcomes: dict[str, str] = {}
    _junit_cases(root, JUNIT_STDOUT_SUITE, outcomes, {})
    return outcomes


def _enclosing_suite_name(case: Any, parents: dict[Any, Any]) -> str:
    """The ``name`` of the nearest ``<testsuite>`` above ``case`` that has one, else ``""``."""
    node = parents.get(case)
    while node is not None:
        if _local(node.tag) == "testsuite" and (node.get("name") or "").strip():
            return str(node.get("name")).strip()
        node = parents.get(node)
    return ""


def parse_tap(text: str) -> dict[str, str]:
    """TAP 13 text into ``{"tap::<parent > name>": "pass" | "fail"}``.

    ``ok N - name`` is ``pass``, ``not ok N - name`` is ``fail``; a ``# SKIP``/``# TODO`` directive
    omits the line; YAML diagnostics between ``---`` and ``...`` are skipped; the plan, the version
    line and the footer comments (``# tests``, ``# pass``, ``# fail``, ``# ok``, ``# skip``,
    ``# todo``) are not tests.

    Parents: tape prints ``# <test name>`` before that test's assertions at the same indentation,
    node's ``test`` runner prints ``# Subtest: <name>`` with the subtest's assertions indented
    below it and the subtest's own ``ok`` line back at the comment's indentation. Both become
    ``parent > child`` keys: a plain comment covers assertions at its indentation or deeper, a
    ``Subtest:`` comment only deeper ones, so the subtest's result line sits under *its* parent.

    The assertion number is not in the key; repeated titles under one
    parent (tape's ``should be truthy``) each take their occurrence index
    (``_occurrence``) - every assertion counts, and inserting one elsewhere moves no id.
    """
    outcomes: dict[str, str] = {}
    seen: dict[str, int] = {}
    # (indentation, name, is_subtest) from the outermost parent inwards.
    stack: list[tuple[int, str, bool]] = []
    in_yaml = False
    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if in_yaml:
            in_yaml = stripped != "..."
            continue
        if stripped == "---":
            in_yaml = True
            continue
        if subtest := _TAP_SUBTEST.match(line):
            _push_parent(stack, len(subtest.group(1)), subtest.group(2), True)
            continue
        if _TAP_SUMMARY.match(line):
            continue
        if comment := _TAP_COMMENT.match(line):
            if comment.group(2).strip():
                _push_parent(stack, len(comment.group(1)), comment.group(2), False)
            continue
        assertion = _TAP_LINE.match(line)
        if not assertion:
            continue
        indent = len(assertion.group(1))
        description = assertion.group(4).strip()
        if _TAP_DIRECTIVE.match(description):
            continue
        if not description:
            description = assertion.group(3) or ""
            if not description:
                continue
        while stack and (stack[-1][0] > indent or (stack[-1][2] and stack[-1][0] >= indent)):
            stack.pop()
        path = [name for _, name, _ in stack] + [description]
        outcome = "fail" if assertion.group(2) else "pass"
        _record(outcomes, _occurrence(seen, _key(TAP_SUITE, " > ".join(path))), outcome)
    return outcomes


def _push_parent(stack: list[tuple[int, str, bool]], indent: int, name: str, subtest: bool) -> None:
    """A comment at ``indent`` replaces every parent at that indentation or deeper."""
    while stack and stack[-1][0] >= indent:
        stack.pop()
    stack.append((indent, name.strip(), subtest))


def parse_jest(text: str) -> dict[str, str]:
    """jest's verbose text into ``{"<file>::<title>": "pass" | "fail"}``.

    A ``PASS <file>``/``FAIL <file>`` header sets the suite (the last token of the header, so a
    project badge or a trailing duration does not become the file); ``✓`` lines are ``pass``,
    ``✕`` lines ``fail``, ``○`` (skipped) lines omitted, a trailing ``(N ms)`` stripped.
    When the text holds no verbose line at all - the default reporter - each ``● <describe
    › title>`` failure header is one ``fail`` with the suite from the describe path (the part
    before the last ``›``), else the current file, else ``jest``; beside verbose lines the
    headers add nothing.

    A ``●`` header is a failure only when it can be one. jest prints the
    console output a file buffered as a ``● Console`` block and its own notices the same way.
    A header matching
    ``_JEST_NOTICE_HEADER`` is skipped by its text, and any header under a ``PASS <file>`` line by
    its place - a passing file has no failure to head.

    Beside verbose lines one header still counts - ``Test suite failed to
    run`` under a ``FAIL <file>`` line is ``<file>::Test suite failed to run``, the id that names
    a suite that failed to run.
    """
    outcomes: dict[str, str] = {}
    headers: dict[str, str] = {}
    not_loaded: dict[str, str] = {}
    verbose_seen = False
    suite = JEST_SUITE
    passing_file = False
    for raw in _ANSI.sub("", text).splitlines():
        line = raw.rstrip()
        if header := _JEST_HEADER.match(line):
            tokens = _JEST_DURATION.sub("", header.group(2)).split()
            suite = tokens[-1] if tokens else JEST_SUITE
            passing_file = header.group(1) == "PASS"
            continue
        if passed := _JEST_PASS.match(line):
            verbose_seen = True
            _record(outcomes, _key(suite, _JEST_DURATION.sub("", passed.group(1))), "pass")
        elif failed := _JEST_FAIL.match(line):
            verbose_seen = True
            _record(outcomes, _key(suite, _JEST_DURATION.sub("", failed.group(1))), "fail")
        elif _JEST_SKIP.match(line):
            # A verbose line, so the headers add nothing - but not an outcome.
            verbose_seen = True
        elif failure := _JEST_FAILURE_HEADER.match(line):
            title = failure.group(1)
            if passing_file or _JEST_NOTICE_HEADER.match(title):
                continue
            if _JEST_PATH_SEPARATOR in title:
                describe, title = title.rsplit(_JEST_PATH_SEPARATOR, 1)
                headers[_key(describe, title)] = "fail"
            else:
                headers[_key(suite, title)] = "fail"
                if title == JEST_SUITE_FAILED:
                    # A file the runner could not load has no verbose line
                    # of its own, so beside verbose lines this header is its only outcome.
                    not_loaded[_key(suite, title)] = "fail"
    if not verbose_seen:
        return headers
    for key, outcome in not_loaded.items():
        outcomes.setdefault(key, outcome)
    return outcomes


def parse_summary(text: str) -> tuple[int, int] | None:
    """``(passed, failed)`` from a runner's own summary lines in ``text``, else ``None``.

    Recognised, colour codes removed, each as a whole line: ava (``N tests passed``, ``N tests
    failed``), the TAP trailer tape and node's ``test`` runner print (``# pass N``, ``# fail N``),
    mocha (``N passing``, ``N failing``) and jest's ``Tests: … N failed, … N passed, N total``.
    Every such line counts, so a script chaining two runs of a runner adds up. ``None`` when no line
    matched or both counts are 0 - a summary of nothing says nothing, and the exit code decides.
    """
    passed = failed = 0
    for raw in _ANSI.sub("", text).splitlines():
        line = raw.rstrip()
        if jest := _SUMMARY_JEST.match(line):
            if found := _SUMMARY_JEST_PASSED.search(jest.group(1)):
                passed += int(found.group(1))
            if found := _SUMMARY_JEST_FAILED.search(jest.group(1)):
                failed += int(found.group(1))
            continue
        for pattern in _SUMMARY_PASSED:
            if found := pattern.match(line):
                passed += int(found.group(1))
        for pattern in _SUMMARY_FAILED:
            if found := pattern.match(line):
                failed += int(found.group(1))
    if passed + failed == 0:
        return None
    return passed, failed


# Where a runner that only summarises still names its failures. ava: U+2718 and
# the ``[fail]:`` label, U+2716 alone before ava 4 - never jest's U+2715, which ``parse_jest`` reads.
_AVA_FAILED = re.compile(r"^\s*✘ \[fail\]: (.+?)\s*$")
_AVA_FAILED_OLD = re.compile(r"^\s*✖ (.+?)\s*$")
# mocha's failure list: ``1) suite`` then the nested titles, the last one ending with a colon.
_MOCHA_NUMBERED = re.compile(r"^\s*\d+\) (.+?)\s*$")
#: How many lines one mocha failure's title may span (its describe path, one line per level).
_MOCHA_TITLE_LINES = 12
#: The name prefix of a failing summary id that carries a title, beside ``failed <k>``.
SUMMARY_TITLED_PREFIX = "failed: "


def _ava_title(printed: str, lines: Collection[str]) -> str:
    """The title in ava's ``[fail]:`` line. ava appends the assertion's message to the title, and
    prints the title alone as the heading of the failure's detail block: the longest leading run of
    words of ``printed`` that is a line of its own in the output is the title.

    With no such heading the title cannot be told from the message, and a
    message is not an identity - the same test failing with another message would read as another
    test. The answer is then ``""``, which ``summary_outcomes`` does not trust: the row keeps
    positions in a count and is compared ``count-only``."""
    words = printed.split(" ")
    for end in range(len(words), 0, -1):
        candidate = " ".join(words[:end])
        if candidate in lines:
            return candidate
    return ""


def summary_failure_titles(text: str) -> list[str]:
    """The failing titles a summarising runner printed in ``text``, in order.

    Read, colour codes removed: ava's ``✘ [fail]: <title>`` (``_ava_title`` removes an appended
    message; ``""`` when the title cannot be separated from it) and ``✖ <title>``; mocha's numbered list **after** its ``N failing`` line - ``1) <suite>``
    and the indented titles below it down to the one ending with ``:``, joined by a space (the
    inline ``1) title`` marks of the spec reporter come before that line and are not read twice);
    TAP's ``not ok N - <title>`` without a ``# SKIP``/``# TODO`` directive. Whether the list can be
    trusted is the caller's question: ``summary_outcomes`` uses it only when it holds exactly one
    title per counted failure.
    """
    lines = [raw.rstrip() for raw in _ANSI.sub("", text).splitlines()]
    alone = {line.strip() for line in lines}
    titles: list[str] = []
    in_mocha_list = False
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if _SUMMARY_FAILED[2].match(line):
            in_mocha_list = True
            continue
        if _SUMMARY_PASSED[2].match(line):
            in_mocha_list = False
            continue
        if found := _AVA_FAILED.match(line):
            titles.append(_ava_title(found.group(1), alone))
        elif found := _AVA_FAILED_OLD.match(line):
            titles.append(found.group(1))
        elif in_mocha_list and (found := _MOCHA_NUMBERED.match(line)):
            parts = [found.group(1)]
            while (
                not parts[-1].endswith(":")
                and index < len(lines)
                and lines[index].strip()
                and len(parts) < _MOCHA_TITLE_LINES
            ):
                parts.append(lines[index].strip())
                index += 1
            titles.append(" ".join(parts).removesuffix(":"))
        elif (found := _TAP_LINE.match(line)) and found.group(2):
            description = found.group(4).strip()
            if not _TAP_DIRECTIVE.match(description):
                titles.append(description or found.group(3) or "")
    return titles


def summary_outcomes(passed: int, failed: int, titles: Iterable[str] = ()) -> dict[str, str]:
    """A summary's counts as outcomes, so the cache file and every reader keep their one shape:
    ``summary::passed <k>`` = ``pass`` for k in 1..passed and ``summary::failed
    <k>`` = ``fail`` for k in 1..failed. The ids name a position in a count, **not a test** - the
    comparison of such a row is ``_compare``'s count rule, never id against id.

    With ``titles`` holding exactly one non-empty title per failure
    (``summary_failure_titles``), the failing ids are ``summary::failed: <title>`` instead - a
    repeated title taking its occurrence index (``_occurrence``) - and ``_compare`` can tell which
    test fails. Any other number of titles is not trusted: the positions stay. The passing side is
    a count either way; no summarising runner lists what passed."""
    found = {_key(SUMMARY_SUITE, f"passed {k}"): "pass" for k in range(1, passed + 1)}
    cleaned = [_clean(title) for title in titles]
    if failed and len(cleaned) == failed and all(cleaned):
        seen: dict[str, int] = {}
        for title in cleaned:
            key = _key(SUMMARY_SUITE, f"{SUMMARY_TITLED_PREFIX}{title}")
            found[_occurrence(seen, key)] = "fail"
        return found
    found.update({_key(SUMMARY_SUITE, f"failed {k}"): "fail" for k in range(1, failed + 1)})
    return found


def _stdout_summary(text: str) -> dict[str, str]:
    counts = parse_summary(text)
    if counts is None:
        return {}
    # The titles are looked for only when the summary counts a failure.
    return summary_outcomes(*counts, summary_failure_titles(text) if counts[1] else ())


def _titled(repo: str, failing: Iterable[str]) -> bool:
    """Whether every id of ``failing`` is a titled summary failure; true for none."""
    prefix = f"{repo}::{SUMMARY_SUITE}::{SUMMARY_TITLED_PREFIX}"
    return all(name.startswith(prefix) for name in failing)


def _is_summary(repo: str, outcomes_: Mapping[str, str]) -> bool:
    """Whether ``outcomes_`` is a summary's counts (``summary_outcomes``), not per-test ids."""
    prefix = f"{repo}::{SUMMARY_SUITE}::"
    return bool(outcomes_) and all(name.startswith(prefix) for name in outcomes_)


def _relative_test_file(name: str, repo_dir: Path) -> str:
    """A test file's name from jest's JSON result, relative to the repository: the absolute path
    without the local tree's prefix or the container mount's, else unchanged."""
    for root in (str(repo_dir.resolve()), str(repo_dir), CONTAINER_WORKDIR):
        prefix = root.rstrip("/") + "/"
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def parse_jest_json(path: Path, repo_dir: Path) -> dict[str, str]:
    """jest's ``--json`` result file into ``{"<file>::<describe › … › title>": "pass" | "fail"}``.

    Every entry of ``testResults[*].assertionResults``: ``passed`` is ``pass``, ``failed`` is
    ``fail``, every other status (``pending``, ``skipped``, ``todo``, ``disabled``) is omitted. The
    suite is the file relative to ``repo_dir`` (``_relative_test_file``), the name the ancestor
    titles and the title joined by ``›``. A file that ``failed`` without one assertion could not be
    run: one ``fail`` named ``JEST_SUITE_FAILED``, the id the text parser gives the same file.
    A file that is missing, does not parse or is not that shape yields ``{}``, never an exception.
    """
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return {}
    files = loaded.get("testResults") if isinstance(loaded, dict) else None
    if not isinstance(files, list):
        return {}
    outcomes: dict[str, str] = {}
    for entry in files:
        if not isinstance(entry, dict):
            continue
        suite = _relative_test_file(str(entry.get("name") or JEST_SUITE), repo_dir)
        assertions = entry.get("assertionResults")
        assertions = assertions if isinstance(assertions, list) else []
        for assertion in assertions:
            if not isinstance(assertion, dict):
                continue
            status = assertion.get("status")
            if status not in ("passed", "failed"):
                continue
            ancestors = assertion.get("ancestorTitles")
            parts = [str(a) for a in ancestors] if isinstance(ancestors, list) else []
            parts.append(str(assertion.get("title") or ""))
            name = f" {_JEST_PATH_SEPARATOR} ".join(part for part in parts if part.strip())
            if not name:
                continue
            _record(outcomes, _key(suite, name), "pass" if status == "passed" else "fail")
        if not assertions and entry.get("status") == "failed":
            _record(outcomes, _key(suite, JEST_SUITE_FAILED), "fail")
    return outcomes


def _fresh_jest_json(repo_dir: Path, since: float) -> dict[str, str]:
    """``parse_jest_json`` of ``JEST_JSON_REPORT`` when the run wrote it (modified after ``since``)."""
    path = repo_dir / JEST_JSON_REPORT
    try:
        if path.stat().st_mtime <= since:
            return {}
    except OSError:
        return {}
    return parse_jest_json(path, repo_dir)


def _jest_json_flags(script: str, manager: str) -> str:
    """What ``plan`` appends to ``<runner> run <script>`` so a plain ``jest`` script writes its JSON
    result, else ``""``: npm forwards after ``--``, yarn forwards as given
    (Berry would hand jest the ``--`` itself). A chain, a pipe, a script that already asks for
    ``--json`` and every other runner are left exactly as they were."""
    if not _JEST_SCRIPT.match(script.strip()) or _SHELL_OPERATOR.search(script):
        return ""
    if "--json" in script or "--outputFile" in script:
        return ""
    return f" -- {JEST_JSON_FLAGS}" if manager == "npm" else f" {JEST_JSON_FLAGS}"


def _report_files(repo_dir: Path, since: float) -> list[Path]:
    """JUnit candidates modified after ``since``: ``test/results/**/*.xml``, ``junit.xml``,
    ``**/junit*.xml``, ``**/xunit*.xml`` - never under ``node_modules`` or ``.git``."""
    found: list[Path] = []
    results_root = repo_dir / "test" / "results"
    for dirpath, dirnames, filenames in os.walk(repo_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in _PRUNED_DIRS)
        here = Path(dirpath)
        under_results = here == results_root or results_root in here.parents
        for filename in sorted(filenames):
            lower = filename.lower()
            if not lower.endswith(".xml"):
                continue
            if not (under_results or lower.startswith(("junit", "xunit"))):
                continue
            path = here / filename
            try:
                if path.stat().st_mtime > since:
                    found.append(path)
            except OSError:
                continue
    return found


def outcomes(
    repo: str, repo_dir: Path, stdout: str, exit_code: int, since: float
) -> tuple[dict[str, str], str]:
    """The per-test outcomes of one repository's test run and the ``source`` they came from.

    Precedence: JUnit files under ``repo_dir`` modified after ``since`` (the run's start) that
    parse to at least one case - ``"junit"``; else jest's JSON result at ``JEST_JSON_REPORT``
    written by the run - ``"jest_json"``; else TAP in ``stdout`` - ``"tap"``; else jest's text -
    ``"jest"``; else the runner's own summary line (``parse_summary``) as counts without ids
    - ``"summary"``; else a JUnit document printed in ``stdout`` (``parse_junit_text``) -
    ``"junit_stdout"``; else the exit code as the one pseudo-test ``<repo>::test::exit`` - ``"exit_code"``.
    Every key is prefixed with the repository (``test_id``'s shape).
    """
    for source in SOURCES[:-1]:
        found = _read_source(source, repo_dir, stdout, since)
        if found:
            return {f"{repo}::{key}": outcome for key, outcome in found.items()}, source
    return {test_id(repo, "test", "exit"): "pass" if exit_code == 0 else "fail"}, "exit_code"


def _read_source(source: str, repo_dir: Path, stdout: str, since: float) -> dict[str, str]:
    """What one run left for one ``source`` of ``SOURCES`` (never ``exit_code``), without the
    repository prefix; ``{}`` when that artifact is absent or holds no case."""
    if source == "junit":
        return parse_junit(_report_files(repo_dir, since))
    if source == "jest_json":
        return _fresh_jest_json(repo_dir, since)
    if source == "tap":
        return parse_tap(stdout)
    if source == "jest":
        return parse_jest(stdout)
    if source == "summary":
        return _stdout_summary(stdout)
    if source == JUNIT_STDOUT:
        return parse_junit_text(stdout)
    return {}


def outcomes_as(
    source: str, repo: str, repo_dir: Path, stdout: str, since: float
) -> dict[str, str]:
    """The outcomes of a run read from **one named** ``source``, ids prefixed
    as ``outcomes`` prefixes them; ``{}`` when the run left nothing for that source. What lets a
    row be read the way its baseline was, whatever the precedence picked first."""
    found = _read_source(source, repo_dir, stdout, since)
    return {f"{repo}::{key}": outcome for key, outcome in found.items()}


# --- the runner ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class RunPlan:
    """What ``run_repo`` will run in one repository: the install command (``None`` when
    ``node_modules/`` already exists), the test command (``None`` when there is nothing to run - the
    gate records ``no-tests`` instead of calling ``run_repo``) and the package manager that decided
    both (``"npm"`` or ``"yarn"``)."""

    install: str | None
    test: str | None
    manager: str
    #: The install path as planned (``HOW_*``); ``run_repo`` refines ``HOW_CI`` to
    #: ``HOW_CI_INSTALL`` when the chain fell back.
    how: str = HOW_NONE


_NOOP_COMMAND = re.compile(r"^(?:true|:|exit(?:\s+0)?|echo(?:\s+[^;&|<>`$]*)?)$")
_NOOP_SEPARATOR = re.compile(r"\s*(?:&&|;)\s*")


def is_noop_script(script: str) -> bool:
    """Whether a ``package.json`` script runs nothing: every command of it,
    split on ``&&`` and ``;``, is ``true``, ``:``, ``exit`` / ``exit 0`` or an ``echo`` of plain
    text - no pipe, redirection, substitution or variable. A placeholder a repository keeps so a
    pipeline step passes; running it installs the repository to learn an exit code of 0."""
    commands = [part for part in _NOOP_SEPARATOR.split(script.strip()) if part]
    return bool(commands) and all(_NOOP_COMMAND.match(part) for part in commands)


def _read_manifest(repo_dir: Path) -> dict[str, Any] | None:
    """``package.json`` as a dict; ``None`` when missing, unreadable, unparseable or not an object."""
    try:
        loaded = json.loads((repo_dir / "package.json").read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    return loaded if isinstance(loaded, dict) else None


def plan(repo_dir: Path) -> RunPlan:
    """Decide the manager, the install and the test command of one repository.

    ``manager`` is ``yarn`` when a ``yarn.lock`` exists or ``packageManager`` names yarn, else
    ``npm``. ``install`` is ``None`` when ``node_modules/`` exists; for yarn the vendored
    release when ``.yarnrc.yml`` names a ``yarnPath`` (``node <yarnPath> install --immutable``),
    else ``corepack yarn install`` with ``--immutable`` for Berry (``packageManager`` yarn 2+ or a
    ``.yarnrc.yml``) and ``--frozen-lockfile`` for classic; for npm ``NPM_CI_FALLBACK`` when
    ``package-lock.json`` exists, else ``npm install``. ``test`` is ``<runner> run <script>`` for the
    first of ``TEST_SCRIPTS`` in ``scripts`` - the runner being ``npm``, ``corepack yarn`` or
    ``node <yarnPath>`` - followed by ``JEST_JSON_FLAGS`` when that script is a plain ``jest``
    invocation (``_jest_json_flags``) - or ``None`` when that script is a no-op
    (``is_noop_script``: the repository then reads ``no-tests``). ``how`` names the path. A ``package.json`` that is missing or does not parse
    decides nothing: ``RunPlan(None, None, "npm")``.
    """
    manifest = _read_manifest(repo_dir)
    if manifest is None:
        return RunPlan(install=None, test=None, manager="npm")
    declared = manifest.get("packageManager")
    declared = declared.strip() if isinstance(declared, str) else ""
    yarn = (
        (repo_dir / "yarn.lock").is_file()
        or declared.startswith("yarn")
        or (repo_dir / ".yarnrc.yml").is_file()
    )
    manager = "yarn" if yarn else "npm"
    runner = "npm"
    how = HOW_NONE
    install: str | None
    if yarn:
        yarn_path = _yarn_path(repo_dir)
        major = _YARN_MAJOR.match(declared)
        berry = (major is not None and int(major.group(1)) >= 2) or (
            major is None and (repo_dir / ".yarnrc.yml").is_file()
        )
        if yarn_path is not None:
            runner, install, how = (
                f"node {yarn_path}",
                yarn_vendored_install(yarn_path),
                HOW_YARN_VENDORED,
            )
        elif berry:
            runner, install, how = YARN_RUN, YARN_BERRY_INSTALL, HOW_YARN
        else:
            runner, install, how = YARN_RUN, YARN_CLASSIC_INSTALL, HOW_YARN
    elif (repo_dir / "package-lock.json").is_file():
        install, how = NPM_CI_FALLBACK, HOW_CI
    else:
        install, how = NPM_INSTALL, HOW_INSTALL
    if (repo_dir / "node_modules").is_dir():
        install, how = None, HOW_NONE
    scripts = manifest.get("scripts")
    test: str | None = None
    if isinstance(scripts, dict):
        for script in TEST_SCRIPTS:
            if isinstance(scripts.get(script), str):
                if is_noop_script(scripts[script]):
                    # The selected script runs nothing - nothing to run.
                    break
                # A plain jest script is asked for its JSON result as well.
                test = f"{runner} run {script}{_jest_json_flags(scripts[script], manager)}"
                break
    return RunPlan(install=install, test=test, manager=manager, how=how)


@dataclass(frozen=True)
class RepoRun:
    """One ``run_repo``: the exit code (``None`` on a timeout), the merged stdout+stderr (partial on
    a timeout), the wall time, whether ``node_modules/`` exists afterwards (true for a skipped
    install too) and whether the cap ended it."""

    exit_code: int | None
    stdout: str
    elapsed_s: float
    installed: bool
    timed_out: bool
    #: The run printed `JEST_DID_NOT_EXIT` and was ended after `LINGER_GRACE_S`;
    #: its exit code is the jest summary's (1 with a failed test, else 0).
    lingered: bool = False
    #: The install path the run took - the plan's ``how``, or ``HOW_CI_INSTALL`` when the
    #: output carries ``INSTALL_MARKER_CI_INSTALL``.
    install_how: str = HOW_NONE
    #: The tree's ``.nvmrc`` line, the major the run had and why a declared
    #: major was not used (``NodeChoice``); ``node_used`` is ``None`` only for a run that chose
    #: nothing (a canned run of a test).
    node_declared: str | None = None
    node_used: int | None = None
    node_fallback: str | None = None


#: The line jest prints one second after a finished run whose open handles keep the process alive.
JEST_DID_NOT_EXIT = "Jest did not exit one second after the test run has completed"
#: Seconds between that line and the end of the run - the reporters (jest-junit) have written by then.
LINGER_GRACE_S = 3
_JEST_FAILED = re.compile(r"^Tests:.*\b\d+ failed", re.MULTILINE)
_NAME_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def _container_name(repo_dir: Path) -> str:
    """A unique docker name for one gate run, so the cap and the linger can stop the container itself
    (killing the `docker run` client alone leaves an `--rm` container running)."""
    return f"aa-node-gate-{_NAME_UNSAFE.sub('-', repo_dir.name)[:40]}-{uuid.uuid4().hex[:8]}"


def _execute(
    argv: list[str],
    *,
    timeout: float,
    stop: Callable[[subprocess.Popen[str]], None],
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    start_new_session: bool = False,
) -> subprocess.CompletedProcess[str]:
    """`subprocess.run`'s contract for one gate run: the merged output in a `CompletedProcess`,
    `TimeoutExpired` carrying the partial output past `timeout`. The output is streamed: once a line
    holds `JEST_DID_NOT_EXIT` the run is given `LINGER_GRACE_S`, then `stop` ends it and the return
    code is the jest summary's (1 when it reports a failed test, else 0). `stop` also runs before the
    `TimeoutExpired` is raised, so a container never outlives the cap."""
    proc = processes.popen(
        argv,
        cwd=cwd,
        env=dict(env) if env is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=start_new_session,
    )
    lines: list[str] = []
    lingering = threading.Event()

    def pump() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line)
            if JEST_DID_NOT_EXIT in line:
                lingering.set()

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    deadline = time.monotonic() + timeout
    seen_at: float | None = None
    while proc.poll() is None:
        now = time.monotonic()
        if lingering.is_set() and seen_at is None:
            seen_at = now
        if seen_at is not None and now - seen_at >= LINGER_GRACE_S:
            _end(proc, stop)
            reader.join(10)
            out = "".join(lines)
            return processes.completed(argv, 1 if _JEST_FAILED.search(out) else 0, out, None)
        if now >= deadline:
            _end(proc, stop)
            reader.join(10)
            raise processes.timed_out(argv, timeout, output="".join(lines))
        time.sleep(0.2)
    reader.join(30)
    return processes.completed(argv, proc.returncode, "".join(lines), None)


def _end(proc: subprocess.Popen[str], stop: Callable[[subprocess.Popen[str]], None]) -> None:
    try:
        stop(proc)
    finally:
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=15)


def _stop_group(proc: subprocess.Popen[str]) -> None:
    """The local runner's stop: the shell's whole process group (it starts a new session)."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _stop_container(runtime: str, name: str) -> Callable[[subprocess.Popen[str]], None]:
    """The container runner's stop: `<runtime> kill <name>`, then the client."""

    def stop(proc: subprocess.Popen[str]) -> None:
        processes.run(
            [runtime, "kill", name], capture_output=True, text=True, timeout=30, check=False
        )
        proc.kill()

    return stop


def _container_argv(
    runtime: str,
    repo_dir: Path,
    npm_cache: Path,
    command: str,
    name: str | None = None,
    image: str | None = None,
) -> list[str]:
    """The container runner's argv for one command in one repository.

    ``--user <uid>:<gid>`` is the operator's identity, so everything the container writes into the
    bind-mounted copy and the cache is theirs - no ``restore_ownership`` pass as the Maven gate
    needs. ``HOME`` is the image's ``node`` user's home, where the cache mount sits; ``CI=true``
    silences the interactive prompts and progress bars of both managers.
    """
    return [
        runtime,
        "run",
        "--rm",
        # `--cpus` / `--memory` when the operator set them; nothing when unset.
        *gate_limits(),
        "--name",
        name if name is not None else _container_name(repo_dir),
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-v",
        f"{repo_dir}:/ws",
        "-w",
        "/ws",
        "-v",
        f"{npm_cache}:/home/node/.npm",
        "-e",
        "HOME=/home/node",
        "-e",
        "CI=true",
        "-e",
        "npm_config_cache=/home/node/.npm",
        "-e",
        "YARN_CACHE_FOLDER=/home/node/.npm/_yarn",
        # Corepack's managers under the mounted cache; no `corepack enable`, no /usr/local write.
        "-e",
        f"COREPACK_HOME={COREPACK_HOME_CONTAINER}",
        "-e",
        f"COREPACK_DEFAULT_TO_LATEST={COREPACK_DEFAULT_TO_LATEST}",
        # Yarn's fetch concurrency under the 1,024-fd limit.
        "-e",
        f"YARN_NETWORK_CONCURRENCY={YARN_NETWORK_CONCURRENCY}",
        # The image of the major the tree declares, when one was chosen.
        image or NODE_IMAGE,
        "sh",
        "-c",
        command,
    ]


#: Keys ``_local_env`` keeps out of the in-process run: by prefix every ``OTEL_*`` variable, by name the
#: orchestrator's ``PYTHONPATH`` and the ADOT switch - the instrumentation environment of the process
#: the gate runs in, never npm's or node-gyp's.
ENV_DROPPED_PREFIXES: tuple[str, ...] = ("OTEL_",)
ENV_DROPPED_KEYS: frozenset[str] = frozenset({"PYTHONPATH", "AGENT_OBSERVABILITY_ENABLED"})
#: What ``INSTALL`` names when the environment does not: librdkafka's ``mklove`` configure
#: asks ``which install`` and falls back to ``$INSTALL``, so the install succeeds on an image
#: without ``which``.
DEFAULT_INSTALL = "/usr/bin/install"


def _local_env(npm_cache: Path) -> dict[str, str]:
    """The in-process run's environment: this process's minus its instrumentation, with ``NODE_BIN``
    first on the ``PATH``, the shared cache as ``npm_config_cache``, ``CI=true`` and ``INSTALL``
    named when it is not.

    A gate that runs in an orchestrator session under ``opentelemetry-instrument`` would hand
    node-gyp's ``python3`` that session's ``PYTHONPATH`` and ``OTEL_*`` - the ADOT
    ``sitecustomize`` loads into an interpreter without the package and every gate output carries
    ``No module named 'opentelemetry'`` and OTel log lines. ``ENV_DROPPED_KEYS``
    and ``ENV_DROPPED_PREFIXES`` stay out; everything else of ``os.environ`` is kept. An image
    may have no ``which`` (node-rdkafka's configure calls ``which install``), so ``INSTALL``
    defaults to ``DEFAULT_INSTALL`` - a given ``INSTALL`` is kept.
    """
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in ENV_DROPPED_KEYS and not key.startswith(ENV_DROPPED_PREFIXES)
    }
    path = env.get("PATH") or os.defpath
    env["PATH"] = f"{NODE_BIN}:{path}"
    env["npm_config_cache"] = str(npm_cache)
    env["CI"] = "true"
    env.setdefault("INSTALL", DEFAULT_INSTALL)
    # The in-process counterpart of the container's two corepack variables.
    env["COREPACK_HOME"] = str(npm_cache / "_corepack")
    env["COREPACK_DEFAULT_TO_LATEST"] = COREPACK_DEFAULT_TO_LATEST
    # The container's yarn fetch concurrency, in-process.
    env["YARN_NETWORK_CONCURRENCY"] = YARN_NETWORK_CONCURRENCY
    return env


EXCERPT_HEAD = 40
EXCERPT_TAIL = 20


def _excerpt(text: str, *, head: int = EXCERPT_HEAD, tail: int = EXCERPT_TAIL) -> str:
    """``text`` when it has at most ``head + tail`` lines, else its first ``head`` and last ``tail``
    lines around one ``… n lines elided …`` line (the cause of an install failure is in
    the head - npm prints its usage text after it).
    """
    lines = text.split("\n")
    if len(lines) <= head + tail:
        return text
    elided = len(lines) - head - tail
    return "\n".join([*lines[:head], f"\u2026 {elided} lines elided \u2026", *lines[-tail:]])


#: How many closing lines of a failed run's output its gate row keeps as ``failure_tail``.
FAILURE_TAIL_LINES = 40


def _failure_tail(text: str, *, lines: int = FAILURE_TAIL_LINES) -> str:
    """The last ``lines`` lines of ``text`` without colour codes and trailing blank lines:
    where a failed test bootstrap or native build says why - ``_excerpt`` keeps the head
    for an install failure, whose cause is printed first."""
    kept = _ANSI.sub("", text).rstrip().split("\n")
    return "\n".join(kept[-lines:])


#: What a failed run's closing lines show, in the order ``classify_failure`` asks.
FAILURE_CLASSES: tuple[str, ...] = (
    NO_SPACE,
    "unavailable",
    "network",
    "native_build",
    "compile",
    "missing_file",
    "uncaught_exception",
    "other",
)

#: The classes no second attempt can change: the row is not run again and a
#: cached baseline of that class is never asked for again as a network failure.
PERMANENT_FAILURE_CLASSES: frozenset[str] = frozenset({"unavailable"})

#: What a download says when what it asks for does not exist for this platform.
_UNAVAILABLE = re.compile(
    r"version-platform combination"
    r"|no (?:prebuilt|pre-built|precompiled) binar(?:y|ies)"
    r"|unsupported (?:platform|architecture|arch)\b"
    r"|(?:does not|doesn't|do not|don't) exist for (?:this |the |your )?(?:platform|architecture)",
    re.IGNORECASE,
)
#: ... or a not-found status, when the same lines speak of a download (a test asserting on a
#: response status prints the number too). A 404 only - a 403 is also what a
#: rate limit answers, and a permanent class would stop it being asked again.
_NOT_FOUND_STATUS = re.compile(
    r"status code (?:is |was |of )?404\b|\bHTTP(?: error| status)?:? 404\b|\b404 Not Found",
    re.IGNORECASE,
)
#: A forbidden status. With the platform wording of `_UNAVAILABLE` it is a not-found said
#: as 403 (`unavailable`); without it - a rate limit, or a bare 403 - it is `network`.
_FORBIDDEN_STATUS = re.compile(
    r"status code (?:is |was |of )?403\b|\bHTTP(?: error| status)?:? 403\b|\b403 Forbidden",
    re.IGNORECASE,
)
_DOWNLOAD = re.compile(r"download", re.IGNORECASE)


def _unavailable(tail: str) -> bool:
    """Whether a failed run's closing lines say a download does not exist for this platform: the
    platform wording, whatever status it came with, or a 404 on a download."""
    if _UNAVAILABLE.search(tail):
        return True
    return bool(_NOT_FOUND_STATUS.search(tail) and _DOWNLOAD.search(tail))


def _forbidden_download(tail: str) -> bool:
    """Whether the closing lines show a 403 answer to a download: asked after
    `_unavailable`, so what is left is a rate limit or a bare 403 - transient, `network`."""
    return bool(_FORBIDDEN_STATUS.search(tail) and _DOWNLOAD.search(tail))


_FAILURE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "network",
        re.compile(
            r"ENOTFOUND|ECONNREFUSED|ECONNRESET|ETIMEDOUT|EAI_AGAIN|getaddrinfo|fetch failed"
            r"|socket hang up|socket disconnected|TLSSocket|TLSWrap"
            r"|download\w*\s+(?:failed|error)|(?:failed|unable|could not|cannot)\s+to\s+download",
            re.IGNORECASE,
        ),
    ),
    ("native_build", re.compile(r"node-gyp|gyp ERR|GLIBC|make: \*\*\*")),
    ("compile", re.compile(r"\bTS\d+\b|error TS|SyntaxError|COMPILATION ERROR")),
    # A run whose tests all pass and which still exits non-zero.
    (
        "missing_file",
        re.compile(
            r"\bENOENT\b|no such file or directory|Cannot find module|MODULE_NOT_FOUND",
            re.IGNORECASE,
        ),
    ),
    (
        "uncaught_exception",
        re.compile(
            r"uncaught exceptions?|uncaughtException|unhandled (?:promise )?rejections?"
            r"|UnhandledPromiseRejection",
            re.IGNORECASE,
        ),
    ),
)


def classify_failure(tail: str) -> str:
    """One of ``FAILURE_CLASSES`` for a row's ``failure_tail``:
    ``no_space`` - the disk was full: infrastructure, asked first because a
    full disk breaks whatever was running (an install, a native build, a download);
    ``unavailable`` - a download that does not exist for this platform (a
    not-found for a prebuilt binary of this architecture): asked first, because such a failure is
    reported as a failed download from inside an HTTP client and would read ``network``, and it is
    permanent (``PERMANENT_FAILURE_CLASSES``) - no retry, no recomputation; it is a 404 on
    a download or the platform wording, and a 403 only with that wording - a 403 without it (a
    rate limit, a bare 403) is ``network``; ``network`` - a
    lookup, a connection or a download that failed (a test that fetches a binary at run time, an
    install without a registry), ``native_build`` - node-gyp, a missing C library version, a
    ``make`` error, ``compile`` - a TypeScript or Maven compilation error, a syntax error,
    ``missing_file`` - a file or a module that is not there (``ENOENT``, ``Cannot find module``),
    ``uncaught_exception`` - the runner counted exceptions or rejections outside any test,
    else ``other``. The first class whose pattern the text holds wins, in that order: a native build
    that could not fetch its headers is a network failure, an exception about a missing file is a
    missing file. A reading aid for the row, decided
    from its closing lines alone - it changes no verdict."""
    if out_of_space(tail):
        return NO_SPACE
    return _classify_code(tail)


def _classify_code(tail: str) -> str:
    """``classify_failure`` without the infrastructure class: what a run that did report its tests
    is classed by, whatever a test about a full disk printed."""
    if _unavailable(tail):
        return "unavailable"
    if _forbidden_download(tail):
        return "network"
    for name, pattern in _FAILURE_PATTERNS:
        if pattern.search(tail):
            return name
    return FAILURE_CLASSES[-1]


def _install_how(plan: RunPlan, stdout: str) -> str:
    """The path the install took: the fallback marker wins over the plan's ``how``."""
    if INSTALL_MARKER_CI_INSTALL in stdout:
        return HOW_CI_INSTALL
    return plan.how


def _text(output: str | bytes | None) -> str:
    """``TimeoutExpired.output`` as text: ``str`` under ``text=True``, bytes defensively, or ``""``."""
    if output is None:
        return ""
    if isinstance(output, bytes):
        return output.decode("utf-8", errors="replace")
    return output


def _installed(plan: RunPlan, repo_dir: Path, exit_code: int | None) -> bool:
    """Whether the repository's dependencies are in place after a run.

    True when nothing was to install, when ``node_modules/`` is a directory after the run, or when
    the ``sh -c "<install> && <test>"`` chain exited 0 - the chain reached the test, so the install
    ran. A dependency-free manifest leaves no ``node_modules/``,
    which is why the directory alone is not the evidence. The one
    ambiguous case - a non-zero exit and no ``node_modules/`` (an install failure, or a dependency-free
    repository whose tests failed) - stays False: the gate never reads clean when it cannot tell, and
    its outcomes still carry the failing tests.
    """
    if plan.install is None:
        return True
    if (repo_dir / "node_modules").is_dir():
        return True
    return exit_code == 0


def run_repo(
    repo_dir: Path,
    plan: RunPlan,
    runtime: str,
    npm_cache: Path,
    timeout_s: int = DEFAULT_NODE_TIMEOUT_S,
    *,
    node: NodeChoice | None = None,
) -> RepoRun:
    """Run ``sh -c "<install> && <test>"`` in ``repo_dir`` and return what happened.

    Under a container runtime the image is the one of the major ``repo_dir``'s
    own ``.nvmrc`` declares (``choose_node``; ``node`` when the caller already chose - a package
    inside a repository runs under the repository's), and the run carries declared, used and
    fallback. The in-process run has one Node and only records.

    Under a container runtime (what ``maven.find_container_runtime`` returned) the argv is
    ``_container_argv``'s; under ``maven.LOCAL_RUNTIME`` the same ``sh -c`` runs in this process
    with ``cwd=repo_dir`` and ``_local_env``. Both merge stderr into stdout - jest writes its report
    to stderr, so ``outcomes`` reads one stream (unlike ``maven._mvn``, which captures them apart).
    A timeout returns ``timed_out=True``, ``exit_code=None`` and the partial output; it never
    raises. A plan without a test is a ``ValueError``: the gate records ``no-tests`` before calling.
    """
    if plan.test is None:
        raise ValueError(
            f"{repo_dir.name} ({repo_dir}): nothing to run - no package.json or none of "
            f"{', '.join(TEST_SCRIPTS)} in its scripts; the gate records no-tests instead"
        )
    npm_cache.mkdir(parents=True, exist_ok=True)
    # Both sides of a comparison reach the test command with the folder the reporters assume.
    (repo_dir / REPORT_DIR).mkdir(parents=True, exist_ok=True)
    command = " && ".join(part for part in (plan.install, plan.test) if part)
    if node is None:
        node = choose_node(read_nvmrc(repo_dir), runtime)
    cwd: Path | None = None
    env: dict[str, str] | None = None
    name = ""
    if runtime == LOCAL_RUNTIME:
        argv = ["sh", "-c", command]
        cwd, env = repo_dir, _local_env(npm_cache)
    else:
        # argv[0] is what find_container_runtime returned, so it has already executed
        # successfully, from the same literal set.
        name = _container_name(repo_dir)
        image = image_for(node.used)
        # The image is named only when it is not the gate's own.
        other: dict[str, str] = {} if image == NODE_IMAGE else {"image": image}
        argv = _container_argv(runtime, repo_dir, npm_cache, command, name=name, **other)
    if runtime == LOCAL_RUNTIME:
        stop: Callable[[subprocess.Popen[str]], None] = _stop_group
    else:
        # The name the argv carries, so the cap and the linger stop the container itself.
        stop = _stop_container(runtime, name)
    started = time.monotonic()
    try:
        proc = _execute(
            argv,
            timeout=timeout_s,
            stop=stop,
            cwd=cwd,
            env=env,
            start_new_session=runtime == LOCAL_RUNTIME,
        )
    except subprocess.TimeoutExpired as exc:
        return RepoRun(
            exit_code=None,
            stdout=_text(exc.output),
            elapsed_s=time.monotonic() - started,
            installed=_installed(plan, repo_dir, None),
            timed_out=True,
            install_how=_install_how(plan, _text(exc.output)),
            node_declared=node.declared,
            node_used=node.used,
            node_fallback=node.fallback,
        )
    stdout = proc.stdout or ""
    return RepoRun(
        exit_code=proc.returncode,
        stdout=stdout,
        elapsed_s=time.monotonic() - started,
        installed=_installed(plan, repo_dir, proc.returncode),
        timed_out=False,
        lingered=JEST_DID_NOT_EXIT in stdout,
        install_how=_install_how(plan, stdout),
        node_declared=node.declared,
        node_used=node.used,
        node_fallback=node.fallback,
    )


# --- the gate -----------------------------------------------------------------------------------

#: A repository's ``built`` in ``GateResult.by_service`` beyond ``maven.BUILT_SUCCESS`` /
#: ``maven.BUILT_FAILURE``: the cap ended the test command, or the manifest names no test script
#: (``plan().test is None`` - nothing ran, nothing to judge, and the gate stays judgeable).
BUILT_TIMEOUT = "timeout"
BUILT_NO_TESTS = "no-tests"
#: The baseline of the repository is only the failing exit-code pseudo-test -
#: its install or test bootstrap cannot be made where the gate runs - and the arm's run failed the
#: same way, so the row says nothing about the arm: no test, no failing test, no regression, outside
#: the gate's ``compiled``. Not in ``scoring._BUILT_WITH_VERDICT``, so a touched repository carrying
#: it is *unverified*, never correct.
BUILT_NOT_GATED = "not gated"

#: The packages node-gyp needs to compile a native module at install: dnf's
#: ``python3``, ``make``, a C++ compiler and ``which`` (a configure step of a vendored C library asks
#: ``which install``). Every image a Node install runs in names them - the arm image, and the
#: developer image the in-process gate's orchestrator image is a layer on - so the gate can make the
#: installs the arm can; ``tests/unit/test_aa603_images_native_toolchain.py`` pins the Dockerfiles to
#: this list and ``autonomous_agent/harness/native_module_smoke.sh`` proves it in a built image.
NATIVE_BUILD_PACKAGES: tuple[str, ...] = ("python3", "make", "gcc-c++", "which")

#: What a gate copy leaves behind: the arm's history - the clone is
#: the arm's deliverable and the copy needs no git - and whatever install the arm ran, since
#: ``npm ci`` expects a tree without one. Skipped at every depth (workspaces nest both).
GATE_COPY_SKIP: frozenset[str] = frozenset({".git", "node_modules"})

#: The ``source`` of an entry that produced no outcomes - a copy that could not be made, a
#: repository without a test script. Never one of ``SOURCES``.
NO_SOURCE = "none"

#: ``timeout(1)``'s exit status, standing in for the exit code a timed-out run never returned, so
#: the exit-code pseudo-test of such a run reads ``fail``.
_TIMEOUT_EXIT_CODE = 124


def _copy_tree(src: Path, dst: Path, *, skip: Collection[str]) -> int:
    """Copy ``src`` into ``dst`` recursively, skipping every entry named in ``skip`` at any depth and
    replicating **no** metadata. Returns the number of files copied.

    Not ``shutil.copytree``, for the reason ``abx_harness._copy_tree_without_metadata`` records: this
    tree can sit on a mount that refuses extended-attribute writes (``[Errno 524]``), and ``copytree``
    runs ``copystat`` per directory whatever ``copy_function`` is passed - it copies everything and
    raises at the end. ``shutil.copy`` moves bytes and permission bits only, which is all an install
    and a test run read. Symlinks are neither followed nor copied. The harness's copier is not
    imported because ``abx_harness`` imports this module.
    """
    copied = 0
    dst.mkdir(parents=True, exist_ok=True)
    for entry in sorted(src.iterdir()):
        if entry.name in skip or entry.is_symlink():
            continue
        target = dst / entry.name
        if entry.is_dir():
            copied += _copy_tree(entry, target, skip=skip)
        elif entry.is_file():
            shutil.copy(entry, target)
            copied += 1
    return copied


def _exit_code(run: RepoRun) -> int:
    """The exit code ``outcomes`` judges by: the run's, or ``_TIMEOUT_EXIT_CODE`` when the cap ended
    the run before the shell could return one."""
    return run.exit_code if run.exit_code is not None else _TIMEOUT_EXIT_CODE


#: The key an unusable verdict is remembered under: ``(repository, pin sha12, environment
#: fingerprint)`` - see ``BaselineMemory``.
BaselineKey = tuple[str, str, str]


def environment_fingerprint(
    runtime: str, npm_cache: Path, env: Mapping[str, str] | None = None
) -> str:
    """12 hex of a sha256 over what decides whether an install can succeed: the runtime,
    ``NODE_BIN``, the ``PATH`` and whether ``which`` resolves on it.

    The third part of a ``BaselineKey``: a verdict remembered under one fingerprint is not recalled
    under another, so a change of environment (``which`` appearing on the ``PATH``, for one) asks
    the question again instead
    of inheriting the old answer. ``env`` defaults to this process's environment, the one
    ``_local_env`` builds the in-process run from.

    ``npm_cache`` is **not** part of it (the parameter is accepted and ignored).
    An early baseline (``--early-baselines``) installs into a package cache of its own, and
    with the path in the key the verdict its worker remembers would not be the one the gate asks
    for. Where the packages are kept is not what makes an
    install impossible at a pin; one verdict per repository, pin and environment is enough.
    """
    source: Mapping[str, str] = os.environ if env is None else env
    path = source.get("PATH") or os.defpath
    which = shutil.which("which", path=path) is not None
    del npm_cache  # Not in the key
    parts = [runtime, NODE_BIN, path, str(which)]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:12]


class BaselineMemory:
    """Unusable baseline verdicts remembered for one run.

    The cache protocol never writes a verdict to ``_baselines`` (a run that tested nothing must
    not make later gates read clean), so without this every arm's gate would pay the same
    install for a repository whose baseline install cannot succeed. It is a dict behind a
    lock, keyed by ``BaselineKey``, holding the ``BaselineUnusable`` message of the first attempt.
    Per run, not per process (the long-lived orchestrator would carry a verdict into the next
    invocation) and not a file (a file would outlive the environment that produced the failure):
    the harness creates one with its ``Gate`` and passes it to every ``baseline_outcomes_node``.
    """

    def __init__(self) -> None:
        self._verdicts: dict[BaselineKey, str] = {}
        self._lock = threading.Lock()

    def remember(self, key: BaselineKey, message: str) -> None:
        """Record ``message`` as ``key``'s verdict (a later one replaces an earlier)."""
        with self._lock:
            self._verdicts[key] = message

    def recall(self, key: BaselineKey) -> str | None:
        """The remembered verdict of ``key``, or ``None`` when the question is still open."""
        with self._lock:
            return self._verdicts.get(key)

    def __len__(self) -> int:
        with self._lock:
            return len(self._verdicts)


def baseline_cache_path(cache_dir: Path, member: Member) -> Path:
    """``cache_dir/node-baseline-<repo>-<sha12>-v<NODE_BASELINE_VERSION>.json``: where
    ``baseline_outcomes_node`` keeps one repository's outcomes at its pin. Pure, so every caller
    names the file the same way. The version suffix keeps a record computed under other run
    conditions (an unsuffixed ``node-baseline-<repo>-<sha12>.json`` among them) from ever being read;
    such a file is left where it is.
    """
    sha12 = member.pinned_sha[:12]
    # A pin whose baseline runs under a major other than the default
    # (`pin_node`) has a record of its own, `…-<sha12>-node<major>-v<n>.json` - a baseline measured
    # under one Node is never read for a run under another. The default's name has no such part.
    with _PIN_NODES_GUARD:
        major = _PIN_NODES.get((member.name, sha12))
    node = f"-node{major}" if major is not None else ""
    return cache_dir / f"node-baseline-{member.name}-{sha12}{node}-v{NODE_BASELINE_VERSION}.json"


def baseline_install_path(cache_dir: Path, member: Member) -> Path:
    """``<baseline_cache_path>`` with ``.install`` for ``.json``: the sidecar that
    records the install path the baseline's run took (JSON ``{"install": <HOW_*>}``), beside the
    flat outcomes file whose shape every reader knows - not ``.json`` itself, so a ``node-baseline-*.json``
    glob still lists outcomes files only. Written only when the baseline is usable."""
    cache = baseline_cache_path(cache_dir, member)
    return cache.with_name(cache.name[: -len(".json")] + ".install")


def _sidecar(cache_dir: Path, member: Member) -> dict[str, Any]:
    """The baseline's ``.install`` sidecar as a dict; ``{}`` when missing, unreadable or not one."""
    try:
        loaded = json.loads(baseline_install_path(cache_dir, member).read_text(encoding="utf-8"))
    except OSError, ValueError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def baseline_source(cache_dir: Path, member: Member) -> str | None:
    """The ``source`` a cached baseline was read from, kept beside its install
    path in the ``.install`` sidecar; ``None`` for a sidecar written before the key, a missing or an
    unreadable one - the outcomes file keeps its flat shape, so nothing else names it."""
    source = _sidecar(cache_dir, member).get("source")
    return source if isinstance(source, str) else None


def baseline_exit_code(cache_dir: Path, member: Member) -> int | None:
    """The exit status of the run a cached baseline was read from, kept in the
    ``.install`` sidecar as ``exit_code``; ``None`` - unknown - for a sidecar written before the
    key, a missing or an unreadable one, and for a baseline that ran nothing. The outcomes file
    keeps ids only, so this is what lets a row whose run exits non-zero with every test passing say
    whether the untouched code did the same."""
    code = _sidecar(cache_dir, member).get("exit_code")
    return code if isinstance(code, int) and not isinstance(code, bool) else None


def baseline_output_tail(cache_dir: Path, member: Member) -> str | None:
    """The closing lines of a baseline run that left nothing to read: the
    sidecar's ``output_tail``, written only when the baseline's ``source`` is ``exit_code``;
    ``None`` otherwise and for a sidecar written before the key."""
    tail = _sidecar(cache_dir, member).get("output_tail")
    return tail if isinstance(tail, str) else None


def _unread_document(cache_dir: Path, member: Member) -> bool:
    """Whether a cached baseline was filed ``exit_code`` although the tail it kept closes
    a JUnit document: an older reader could not read what the current one can.
    Such a record is computed again and overwritten - one repository, not a new cache version."""
    if baseline_source(cache_dir, member) != "exit_code":
        return False
    tail = baseline_output_tail(cache_dir, member) or ""
    return "</testsuite" in tail


#: The generation of the readers a baseline was computed with, kept in its sidecar as ``reader``;
#: a sidecar without the key is generation 1. Raised when ``outcomes`` learns
#: to read what it could not: an exit-only record of an older generation is then worth asking for
#: again (``baseline_recomputable``) - one repository at a time, not a new cache version.
BASELINE_READER = 2

#: Why the gate asks for a cached baseline again (``baseline_recomputable``), and the row's
#: ``baseline_recomputed``: the record is the exit pseudo-test alone while the row was read from a
#: report.
RECOMPUTE_EXIT_ONLY = "exit-only"
#: ... the row exits non-zero with every test passing and the record's sidecar was written before
#: the exit status was stored, so nobody knows whether the untouched code does the same.
RECOMPUTE_EXIT_STATUS = "exit-status"
#: ... the record is the failing exit pseudo-test alone and its run's closing lines are classed
#: ``network``: the failure may have been transient, so each gate that meets it asks once.
RECOMPUTE_NETWORK = "network"
#: The sidecar key a ``RECOMPUTE_NETWORK`` recomputation writes, with that reason as its value, when
#: it read the same thing - the failing exit pseudo-test alone, classed ``network`` again: the
#: failure is the untouched code's own, and no later gate or run asks again.
RECOMPUTE_CONFIRMED_KEY = "recompute_confirmed"


def baseline_failure_class(cache_dir: Path, member: Member) -> str | None:
    """The class of the failure a cached exit-only baseline's run showed:
    the sidecar's ``failure_class`` - one of ``FAILURE_CLASSES``, written with a baseline whose
    run exited non-zero and left nothing to read - else, for a sidecar written before the key,
    ``classify_failure`` of the closing lines it kept (``output_tail``). ``None`` when the sidecar
    holds neither: a baseline with tests, a missing or an unreadable sidecar. A permanent class
    read from the kept lines (``PERMANENT_FAILURE_CLASSES``) wins over the stored one."""
    sidecar = _sidecar(cache_dir, member)
    stored = sidecar.get("failure_class")
    tail = sidecar.get("output_tail")
    kept = classify_failure(tail) if isinstance(tail, str) and tail.strip() else None
    if kept in PERMANENT_FAILURE_CLASSES:
        # The kept lines say the download does not exist for this platform,
        # whatever class an older writer stored (``network``) - cached as permanent.
        return kept
    if isinstance(stored, str) and stored in FAILURE_CLASSES:
        return stored
    return kept


def baseline_reader(cache_dir: Path, member: Member) -> int:
    """The reader generation a cached baseline was computed with: its sidecar's ``reader``, 1 for
    a sidecar written before the key, a missing or an unreadable one."""
    reader = _sidecar(cache_dir, member).get("reader")
    return reader if isinstance(reader, int) and not isinstance(reader, bool) else 1


def baseline_recomputable(cache_dir: Path, member: Member, why: str) -> bool:
    """Whether the cached baseline of ``member`` is worth computing again for the reason the gate
    gives. ``RECOMPUTE_EXIT_ONLY``: the record is the exit pseudo-test alone
    and an older reader generation wrote it (``baseline_reader`` below ``BASELINE_READER``) - the
    row beside it was read from a report, so the current readers may read the baseline's run too. A
    record the current readers wrote is trusted, so one repository is recomputed once, not once per
    gate. ``RECOMPUTE_EXIT_STATUS``: the record holds outcomes and its sidecar has no
    ``exit_code`` key - every newly written record stores one, so this too happens once.
    ``RECOMPUTE_NETWORK``: the record is the failing exit pseudo-test alone and the
    failure its run showed is classed ``network`` (``baseline_failure_class``) - whoever wrote it,
    until a recomputation ran: one that read something else wrote another record, one that read
    the same thing marked the sidecar (``RECOMPUTE_CONFIRMED_KEY``) and the record is
    trusted from then on; one that could not install leaves the question open. No
    cache file, an unreadable one or an unknown reason: ``False``."""
    cache = baseline_cache_path(cache_dir, member)
    try:
        kept = json.loads(cache.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return False
    if not isinstance(kept, dict):
        return False
    if why == RECOMPUTE_EXIT_ONLY:
        return (
            _exit_only(member.name, kept) is not None
            and baseline_reader(cache_dir, member) < BASELINE_READER
        )
    if why == RECOMPUTE_EXIT_STATUS:
        # The sidecar has no `exit_code` key at all - written before the key existed,
        # or missing. A stored `null` (the baseline ran nothing) is an answer and is kept.
        return bool(kept) and "exit_code" not in _sidecar(cache_dir, member)
    if why == RECOMPUTE_NETWORK:
        return (
            _exit_only(member.name, kept) == "fail"
            and baseline_failure_class(cache_dir, member) == "network"
            # A recomputation already read the same thing.
            and _sidecar(cache_dir, member).get(RECOMPUTE_CONFIRMED_KEY) != RECOMPUTE_NETWORK
        )
    return False


def recompute_baseline_node(
    corpus_root: Path,
    member: Member,
    cache_dir: Path,
    runtime: str,
    npm_cache: Path,
    timeout_s: int = DEFAULT_NODE_TIMEOUT_S,
    *,
    why: str,
    memory: BaselineMemory | None = None,
    progress: Progress | None = None,
    work_dir: Path | None = None,
) -> dict[str, str] | None:
    """Compute a cached baseline again when ``baseline_recomputable`` says it is worth it for
    ``why``, overwrite the record (same file, same version) and return the new
    outcomes; ``None`` - nothing ran, the cached record stands - otherwise. Under the baseline's
    lock, as ``baseline_outcomes_node``: a second gate asking while the first recomputes waits and
    then finds a record of the current reader. An unusable recomputation raises ``BaselineUnusable``
    and leaves the cached record where it was. A ``RECOMPUTE_NETWORK``
    recomputation whose install fails with an excerpt classed ``network`` is not put in
    ``memory`` - the network was still down, so the next gate of the run asks again; a failure of
    any other class, a timeout and every other reason's failure are remembered."""
    pin_node(corpus_root, member, runtime)  # Before the record's path is named
    with _baseline_lock(baseline_cache_path(cache_dir, member)):
        if not baseline_recomputable(cache_dir, member, why):
            return None
        return _baseline_outcomes_node(
            corpus_root,
            member,
            cache_dir,
            runtime,
            npm_cache,
            timeout_s,
            memory=memory,
            progress=progress,
            work_dir=work_dir,
            force=True,
            why=why,
        )


def baseline_record(
    repo: str,
    outcomes_: Mapping[str, str],
    *,
    source: str | None,
    elapsed_s: float,
    cached: bool,
    prewarmed: bool = False,
    output_tail: str | None = None,
) -> dict[str, Any]:
    """One repository's baseline as the gate row records it: ``tests``,
    ``failing``, ``source``, ``elapsed_s`` (0 when nothing ran) and whether the answer was ``cached``
    (read, not computed for this gate) or ``prewarmed`` (started early by this gate).

    The exit-code pseudo-test is no test here either: such a baseline is 0 tests, 0
    failing, source ``exit_code``. A ``source`` nobody named is read off the ids where they say it
    - a summary's counts, the pseudo-test, ``none`` for a repository without a test script - and
    stays ``None`` otherwise (a cache file older than the sidecar's ``source``). A baseline that
    is only the pseudo-test also carries ``output_tail`` when one is given (the closing
    lines of its run, from the sidecar)."""
    exit_only = _exit_only(repo, outcomes_) is not None
    if source is None:
        if exit_only:
            source = "exit_code"
        elif _is_summary(repo, outcomes_):
            source = "summary"
        elif not outcomes_:
            source = NO_SOURCE
    record: dict[str, Any] = {
        "tests": 0 if exit_only else len(outcomes_),
        "failing": 0 if exit_only else sum(1 for o in outcomes_.values() if o == "fail"),
        "source": source,
        "elapsed_s": round(float(elapsed_s), 3),
        "cached": cached,
        "prewarmed": prewarmed,
    }
    if exit_only and output_tail is not None:
        record["output_tail"] = output_tail
    return record


#: One lock per baseline cache file: `baseline_outcomes_node` holds it from the
#: cache check to the cache write, so two requests for one baseline - two gates of a wider gate
#: phase, or a gate and the `BaselinePrewarm` worker - make one clone, one install and one file.
_BASELINE_LOCKS: dict[str, threading.Lock] = {}
_BASELINE_LOCKS_GUARD = threading.Lock()


def _baseline_lock(cache: Path) -> threading.Lock:
    with _BASELINE_LOCKS_GUARD:
        return _BASELINE_LOCKS.setdefault(str(cache), threading.Lock())


class BaselinePrewarm:
    """Baselines started before the gate that needs them.

    Without it every first-time baseline is computed inside an arm's gate, behind that
    repository's own test run. ``submit`` hands repository names and the harness's ``baseline_for`` closure to a small
    worker pool (``workers``, default 1 - one baseline at a time) and returns at once; a name is
    taken once per instance. The worker calls the very function the gate calls, so the cache
    protocol stays the single writer path: ``baseline_outcomes_node`` computes under the baseline's
    lock and writes the file, and the gate's own request then reads the cache - or waits for the
    computation in flight instead of starting a second. Nothing is raised from the worker: an
    unusable baseline is in the run's ``BaselineMemory`` (the gate reads it there) and
    its message under ``errors``.

    The harness uses it only when the operator widened the gate phase (width > 1) under a container
    runtime: a baseline beside a running gate is one more install and test run on the same box and
    the same install cache, which the width-1 default does not allow.
    """

    def __init__(self, workers: int = 1) -> None:
        self._workers = max(1, int(workers))
        self._pool: Any = None
        self._lock = threading.Lock()
        self._asked: set[str] = set()
        self._futures: list[Any] = []
        #: ``repository -> message`` of every early computation that raised.
        self.errors: dict[str, str] = {}

    def submit(
        self, names: Iterable[str], baseline_for: Callable[[str], dict[str, str]]
    ) -> list[str]:
        """Queue the baselines of ``names`` not asked for before; returns the names queued."""
        from concurrent.futures import ThreadPoolExecutor

        queued: list[str] = []
        with self._lock:
            for name in names:
                if name in self._asked:
                    continue
                if self._pool is None:
                    self._pool = ThreadPoolExecutor(
                        max_workers=self._workers, thread_name_prefix="aa-baseline"
                    )
                self._asked.add(name)
                self._futures.append(self._pool.submit(self._one, name, baseline_for))
                queued.append(name)
        return queued

    def _one(self, name: str, baseline_for: Callable[[str], dict[str, str]]) -> None:
        try:
            baseline_for(name)
        except Exception as exc:  # noqa: BLE001 - the gate asks again and records the real answer
            with self._lock:
                self.errors[name] = f"{type(exc).__name__}: {exc}"

    def wait(self, timeout: float | None = None) -> bool:
        """Block until everything queued so far has finished; ``False`` when ``timeout`` passed."""
        from concurrent.futures import wait

        with self._lock:
            pending = list(self._futures)
        return not wait(pending, timeout=timeout).not_done


def baseline_outcomes_node(
    corpus_root: Path,
    member: Member,
    cache_dir: Path,
    runtime: str,
    npm_cache: Path,
    timeout_s: int = DEFAULT_NODE_TIMEOUT_S,
    *,
    memory: BaselineMemory | None = None,
    progress: Progress | None = None,
    work_dir: Path | None = None,
) -> dict[str, str]:
    """One repository's test outcomes on **untouched** code at its pin, computed lazily and cached.

    The Node counterpart of ``maven.baseline_outcomes``, per repository rather than per module
    set: an ``npm ci`` per repository upfront would cost an hour before any arm
    started, and only the repositories an arm touched are ever compared - so the gate asks for each
    baseline when it needs it, and the answer is cached at ``baseline_cache_path`` across trials and
    runs. The clone (``make_clone`` of ``corpus_root / <repo>`` at the pin, resolved absolute because
    the runner bind-mounts it) is removed in a ``finally``.

    Cached whatever its ``source``: the exit-code pseudo-test is a real outcome of the repository's
    own ``test`` script, and a repository without a test script has ``{}`` - asked once, then read from
    the cache. **Never cached**: a timeout or an install failure, raised as ``BaselineUnusable`` naming
    the repository, because a baseline computed from a run that never tested anything would make every
    later gate over it read clean - the asymmetry ``maven.baseline_outcomes`` keeps for its empty parse.

    **Remembered, not cached**: with a ``memory`` the verdict of such a
    failure is kept under ``(repository, sha12, environment_fingerprint(runtime, npm_cache))`` for
    the run (the fingerprint leaves the cache path out), and the next request for the same
    key - the second and third arms' gates over the same repository, or the gate after an early
    baseline on its own package cache - raises a ``BaselineUnusable`` saying so and quoting the original, before any clone or
    install. The cache file protocol is unaffected: a verdict is never written to
    ``cache_dir``, and a cached (usable) baseline answers first.

    **Reported**: with a ``progress`` callable a computation reports
    ``baseline_start`` before the clone and ``baseline_end`` (``tests``, ``elapsed_s``; ``error`` and
    ``elapsed_s`` when unusable) after it; the cache and the memory answer silently.
    ``baseline_end`` also carries ``failing`` and ``source``, and the ``.install``
    sidecar keeps the ``source`` (``baseline_source``) for the requests the cache answers.

    **Cloned where there is room**: ``work_dir`` is where the
    ``node-baseline-wt-*`` clone is made, installed, tested and removed - the harness's
    ``Gate.scratch``, the session's local disk on AgentCore - while the result file stays under
    ``cache_dir`` on the shared file system; ``None`` clones under ``cache_dir``.

    **One computation per baseline**: the whole of it - the cache check, the
    clone, the run, the write - holds ``_baseline_lock`` of the cache file, so a second request made
    while the first computes (another gate of a wider gate phase, the ``BaselinePrewarm`` worker)
    waits and then reads the cache, or the memory's verdict, instead of cloning into the same path.
    """
    pin_node(corpus_root, member, runtime)  # Before the record's path is named
    with _baseline_lock(baseline_cache_path(cache_dir, member)):
        return _baseline_outcomes_node(
            corpus_root,
            member,
            cache_dir,
            runtime,
            npm_cache,
            timeout_s,
            memory=memory,
            progress=progress,
            work_dir=work_dir,
        )


def _baseline_outcomes_node(
    corpus_root: Path,
    member: Member,
    cache_dir: Path,
    runtime: str,
    npm_cache: Path,
    timeout_s: int,
    *,
    memory: BaselineMemory | None,
    progress: Progress | None,
    work_dir: Path | None,
    force: bool = False,
    why: str | None = None,
) -> dict[str, str]:
    """``baseline_outcomes_node`` under its lock: the cache, the memory, else the computation.
    ``force`` skips the cache: the record is computed again and overwritten; ``why`` is
    the reason of that recomputation (a network one forgives a network failure)."""
    cache = baseline_cache_path(cache_dir, member)
    if not force and cache.exists() and not _unread_document(cache_dir, member):
        return dict(json.loads(cache.read_text(encoding="utf-8")))
    sha12 = member.pinned_sha[:12]
    key: BaselineKey = (member.name, sha12, environment_fingerprint(runtime, npm_cache))
    if memory is not None and (earlier := memory.recall(key)) is not None:
        raise BaselineUnusable(
            f"remembered from an earlier gate of this run - the baseline of {member.name} at "
            f"{sha12} is unusable and the install was not retried: {earlier}"
        )

    def report(phase: str, **fields: Any) -> None:
        if progress is not None:
            progress(member.name, phase, fields)

    def unusable(message: str, shown: str = "") -> BaselineUnusable:
        # A network recomputation that met the network down again is not a
        # verdict for the rest of the run - the next gate asks; anything else is remembered.
        transient = why == RECOMPUTE_NETWORK and classify_failure(shown) == "network"
        if memory is not None and not transient:
            memory.remember(key, message)
        report("baseline_end", error=message, elapsed_s=round(time.time() - started, 3))
        return BaselineUnusable(message)

    started = time.time()
    report("baseline_start")
    wt = ((work_dir or cache_dir) / f"node-baseline-wt-{member.name}-{sha12}").resolve()
    make_clone(corpus_root / member.name, wt, member.pinned_sha)
    try:
        run_plan = plan(wt)
        install_how = HOW_NONE
        source = NO_SOURCE
        exit_code: int | None = None
        output_tail: str | None = None
        node_used: int | None = None
        if run_plan.test is None:
            result: dict[str, str] = {}
        else:
            since = time.time()
            run = run_repo(wt, run_plan, runtime, npm_cache, timeout_s)
            if run.timed_out:
                raise unusable(
                    f"the baseline of {member.name} at {sha12} timed out after {timeout_s}s; "
                    f"nothing was cached"
                )
            if not run.installed:
                raise unusable(
                    f"the baseline install of {member.name} at {sha12} failed (exit {run.exit_code}); "
                    f"nothing was cached\n\n{_excerpt(run.stdout)}",
                    _excerpt(run.stdout),
                )
            result, source = outcomes(member.name, wt, run.stdout, _exit_code(run), since)
            if _exit_only(member.name, result) == "fail" and out_of_space(run.stdout):
                # The untouched code's run left nothing to read because the
                # disk was full. Cached, that record would read `not gated` for every later run.
                raise unusable(
                    f"the baseline run of {member.name} at {sha12} met no space left on the "
                    f"device (exit {run.exit_code}); nothing was cached\n\n"
                    f"{_failure_tail(run.stdout)}"
                )
            install_how = run.install_how
            exit_code = run.exit_code
            node_used = run.node_used
            if source == "exit_code":
                # What a run that left nothing to read printed last.
                output_tail = _failure_tail(run.stdout)
    finally:
        remove_clone(wt)
    report(
        "baseline_end",
        tests=len(result),
        elapsed_s=round(time.time() - started, 3),
        install=install_how,
        # What the harness records per repository beside the count.
        failing=sum(1 for outcome in result.values() if outcome == "fail"),
        source=source,
        # The run's exit status (`None` when nothing ran).
        exit_code=exit_code,
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    sidecar: dict[str, Any] = {
        "install": install_how,
        "source": source,
        "exit_code": exit_code,
        # Which reader generation read this run.
        "reader": BASELINE_READER,
    }
    if node_used is not None:
        # The Node major the baseline's run had.
        sidecar["node"] = node_used
    if output_tail is not None:
        sidecar["output_tail"] = output_tail
        if _exit_only(member.name, result) == "fail":
            # What kind of failure left nothing to read - a `network` one
            # is asked for again by the next gate (`baseline_recomputable`).
            sidecar["failure_class"] = classify_failure(output_tail)
            if why == RECOMPUTE_NETWORK and sidecar["failure_class"] == "network":
                # Asked again because of that class and read the same -
                # the failure is the code's own; `baseline_recomputable` stops asking.
                sidecar[RECOMPUTE_CONFIRMED_KEY] = RECOMPUTE_NETWORK
    baseline_install_path(cache_dir, member).write_text(json.dumps(sidecar), encoding="utf-8")
    return result


def _empty_entry(built: str, *, compiled: bool) -> dict[str, Any]:
    """A ``by_service`` entry for a repository that ran nothing: a copy that could not be made
    (``failure``, not compiled) or a repository without a test script (``no-tests``, compiled)."""
    return {
        "built": built,
        "compiled": compiled,
        "tests": 0,
        "failures": 0,
        "regressions": [],
        "newly_passing": [],
        "source": NO_SOURCE,
        "elapsed_s": 0.0,
        "install": HOW_NONE,
    }


def _pin_sha(member: Any) -> str:
    """A member's ``pinned_sha``, ``""`` for a repository without a pin."""
    sha = getattr(member, "pinned_sha", "")
    return sha if isinstance(sha, str) else ""


def added_packages(clone: Path, sha: str) -> list[str]:
    """The package directories the arm added inside ``clone``: every directory
    below the root - never under ``node_modules`` or ``.git`` - whose ``package.json`` names one of
    ``TEST_SCRIPTS`` and is not a file of the repository at ``sha`` (the pin), as sorted
    ``/``-separated paths relative to ``clone``.

    The repository's own ``test`` script does not reach such a package, so tests an arm wrote in
    a new package would neither count nor be able to fail. The pin's files come from one ``git ls-tree``; when that
    cannot answer - no pin, not a clone, an unknown commit - nothing is named as added: the gate
    never guesses a package into its totals.
    """
    if not sha:
        return []
    try:
        listed = subprocess.run(
            ["git", "-C", str(clone), "ls-tree", "-r", "--name-only", sha],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except OSError, subprocess.SubprocessError:
        return []
    if listed.returncode != 0:
        return []
    at_pin = set(listed.stdout.splitlines())
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(clone):
        dirnames[:] = sorted(d for d in dirnames if d not in _PRUNED_DIRS)
        here = Path(dirpath)
        if here == clone or "package.json" not in filenames:
            continue
        rel = here.relative_to(clone).as_posix()
        if f"{rel}/package.json" in at_pin:
            continue
        scripts = (_read_manifest(here) or {}).get("scripts")
        if isinstance(scripts, dict) and any(isinstance(scripts.get(t), str) for t in TEST_SCRIPTS):
            found.append(rel)
    return sorted(found)


def workspace_patterns(manifest: Mapping[str, Any] | None) -> list[str]:
    """The ``workspaces`` a ``package.json`` declares: the array form, or the
    ``packages`` list of the object form; each a ``/``-separated pattern without a leading ``./``
    or a trailing ``/`` (a leading ``!`` kept - it excludes). ``[]`` for anything else."""
    declared = (manifest or {}).get("workspaces")
    if isinstance(declared, dict):
        declared = declared.get("packages")
    if not isinstance(declared, list):
        return []
    found: list[str] = []
    for entry in declared:
        if not isinstance(entry, str):
            continue
        negated = entry.strip().startswith("!")
        pattern = entry.strip().lstrip("!").removeprefix("./").strip("/")
        if pattern:
            found.append(f"!{pattern}" if negated else pattern)
    return found


def _segments_match(pattern: list[str], path: list[str]) -> bool:
    """Whether ``path`` matches ``pattern`` segment by segment: ``fnmatch`` within a segment (``*``
    never crosses a ``/``, as in the managers' globs), ``**`` for any number of segments."""
    from fnmatch import fnmatchcase

    if not pattern:
        return not path
    if pattern[0] == "**":
        return any(_segments_match(pattern[1:], path[skip:]) for skip in range(len(path) + 1))
    return (
        bool(path) and fnmatchcase(path[0], pattern[0]) and _segments_match(pattern[1:], path[1:])
    )


def _in_workspaces(rel: str, patterns: Iterable[str]) -> bool:
    """Whether the directory ``rel`` is one of the workspaces ``patterns`` name: matched by a
    pattern and by no ``!`` pattern."""
    path = rel.strip("/").split("/")
    included = excluded = False
    for pattern in patterns:
        if pattern.startswith("!"):
            excluded = excluded or _segments_match(pattern[1:].split("/"), path)
        else:
            included = included or _segments_match(pattern.split("/"), path)
    return included and not excluded


# A test script that runs the repository's workspaces: npm's ``--workspaces`` / ``-ws``
# (never ``--workspace=<one>`` / ``-w <one>``), ``yarn workspaces foreach``, ``lerna run test``,
# ``nx run-many`` naming ``test``, ``turbo run test``, ``pnpm -r`` / ``--recursive``.
_RUNS_WORKSPACES = re.compile(
    r"(?<!\S)--workspaces(?![\w-])"
    r"|(?<!\S)-ws(?!\S)"
    r"|\byarn\s+workspaces\s+foreach\b"
    r"|\blerna\s+run\s+test\b"
    r"|\bnx\s+run-many\b.*\btest\b"
    r"|\bturbo\s+run\s+test\b"
    r"|\bpnpm\s+(?:-r|--recursive)(?!\S)"
)


def runs_workspaces(script: str) -> bool:
    """Whether a ``package.json`` test script runs the tests of the repository's workspaces,
    by the commands ``_RUNS_WORKSPACES`` names. Text only: a script that
    reaches the workspaces some other way is not recognised, and its added package keeps the
    ``added`` row - counted twice rather than not at all."""
    return bool(_RUNS_WORKSPACES.search(script))


def covered_by_root(repo_dir: Path, rel: str) -> bool:
    """Whether the root test run of ``repo_dir`` already runs the package directory ``rel``:
    its ``package.json`` declares ``rel`` in ``workspaces``
    (``workspace_patterns``) **and** the test script the gate runs - the first of ``TEST_SCRIPTS``,
    as ``plan`` picks it - runs the workspaces (``runs_workspaces``). The manifest read is the gate
    copy's, the arm's own: an arm that adds a package usually adds it to the workspaces too.
    False for a missing manifest, no workspaces or no such script."""
    manifest = _read_manifest(repo_dir)
    if manifest is None or not _in_workspaces(rel, workspace_patterns(manifest)):
        return False
    scripts = manifest.get("scripts")
    if not isinstance(scripts, dict):
        return False
    for script in TEST_SCRIPTS:
        if isinstance(scripts.get(script), str):
            return runs_workspaces(scripts[script])
    return False


def _run_row(
    name: str,
    copy: Path,
    runtime: str,
    npm_cache: Path,
    timeout_s: int,
    report: Callable[..., None],
    node: NodeChoice | None = None,
) -> tuple[dict[str, Any], dict[str, str], _Rereader] | None:
    """Plan, run and parse one gate copy: its ``by_service`` entry before any comparison, the
    outcomes it was made from and a reader of the same run under another source
    (``outcomes_as`` over this run's tree and output, plus the output's closing lines), or ``None``
    when the manifest names no test script. ``name`` is the row's key and the id prefix - a
    repository, or ``<repository>/<package>`` for a package the arm added."""
    run_plan = plan(copy)
    if run_plan.test is None:
        return None
    report(name, "start")
    since = time.time()
    # A package inside a repository runs under the repository's Node; a
    # repository's own row lets `run_repo` read the copy's `.nvmrc`.
    chosen: dict[str, Any] = {} if node is None else {"node": node}
    run = run_repo(copy, run_plan, runtime, npm_cache, timeout_s, **chosen)
    retried = _network_failure(run)
    if retried:
        # A lookup, a connection or a download failed - once more, in the
        # same copy; the row is made from the second run and carries both runs' time.
        report(name, "start", retry="network")
        first_elapsed = run.elapsed_s
        since = time.time()
        run = run_repo(copy, run_plan, runtime, npm_cache, timeout_s, **chosen)
        run = replace(run, elapsed_s=first_elapsed + run.elapsed_s)
    if run.timed_out:
        built = BUILT_TIMEOUT
    elif run.exit_code == 0:
        built = BUILT_SUCCESS
    else:
        built = BUILT_FAILURE
    current, source = outcomes(name, copy, run.stdout, _exit_code(run), since)
    entry: dict[str, Any] = {
        "built": built,
        "compiled": bool(current) and run.installed and not run.timed_out,
        "tests": len(current),
        # Tests only - the exit-code pseudo-test is the run's outcome (`built`), not a test.
        "failures": sum(1 for o in current.values() if o == "fail")
        - (1 if _exit_only(name, current) == "fail" else 0),
        "regressions": [],
        "newly_passing": [],
        "source": source,
        "elapsed_s": run.elapsed_s,
        # The install path taken; the failed install's output (head + tail) when it failed.
        "install": run.install_how,
    }
    if run.node_used is not None:
        # The tree's `.nvmrc` line and the major the run had; why a declared
        # major was not used, when it was not.
        entry.update(node_declared=run.node_declared, node_used=run.node_used)
        if run.node_fallback:
            entry["node_fallback"] = run.node_fallback
    if not run.installed and run_plan.install is not None:
        entry["install_error"] = _excerpt(run.stdout)
    if built != BUILT_SUCCESS:
        # Why the run did not exit 0, kept on the row. `build_failed` when it
        # left no per-test outcome to explain it - a broken install, bootstrap or native build.
        entry["failure_tail"] = _failure_tail(run.stdout)
        # What kind of failure those lines show.
        entry["failure_class"] = classify_failure(entry["failure_tail"])
        if built == BUILT_FAILURE and (source == "exit_code" or not run.installed):
            entry["build_failed"] = True
            if out_of_space(run.stdout):
                # A run that left no per-test outcome and whose output -
                # anywhere, not only its closing lines: a linker says it in the middle of a native
                # build - names a full disk. Infrastructure; the gate compares nothing for it.
                entry["failure_class"] = NO_SPACE
        if entry["failure_class"] == NO_SPACE and not entry.get("build_failed"):
            # ... and a run that did report its tests is measured, whatever one of them printed.
            entry["failure_class"] = _classify_code(entry["failure_tail"])
    if (
        built == BUILT_FAILURE
        and source != "exit_code"
        and run.installed
        and entry["failures"] == 0
    ):
        # Every test the run reported passes and it still exited non-zero.
        # The baseline's side is filled by the gate, which knows where the baseline's status is.
        entry.update(exit_nonzero=True, baseline_exit_nonzero=None)
    _name_failing(name, entry, current)
    if retried:
        entry["retried"] = True
    if run.lingered:
        # Jest finished and did not exit; the run was ended after the grace, results kept.
        entry["lingered"] = True
    if source == "exit_code":
        # The exit code is an outcome of the run, not a test that was counted.
        # With the closing lines of what it printed, whatever the exit code.
        entry.update(tests=0, unmeasured=True, output_tail=_failure_tail(run.stdout))
    report(name, "end", built=built, tests=len(current), elapsed_s=run.elapsed_s, source=source)
    reread = _Rereader(
        read=lambda wanted: outcomes_as(wanted, name, copy, run.stdout, since),
        tail=_failure_tail(run.stdout),
    )
    return entry, current, reread


def _network_failure(run: RepoRun) -> bool:
    """Whether a run is worth one more attempt: it ended by itself with a
    non-zero exit and its closing lines are classed ``network`` (``classify_failure``). A timeout
    is not retried - the cap was the answer - and neither is any other failure class: a download
    that does not exist for the platform is ``unavailable``, which no second run changes.
    """
    if run.timed_out or run.exit_code in (None, 0):
        return False
    if out_of_space(run.stdout):
        # A full disk fails a download too; a second run fills it further.
        return False
    return classify_failure(_failure_tail(run.stdout)) == "network"


@dataclass(frozen=True)
class _Rereader:
    """One finished run, readable again: ``read(<source>)`` is ``outcomes_as`` over its
    tree and output, ``tail`` the closing lines of that output."""

    read: Callable[[str], dict[str, str]]
    tail: str


#: A row's ``comparison`` when its source differs from its baseline's and the run left nothing the
#: baseline's source could be read from: no id of one side names a test of the
#: other, so nothing was compared.
COMPARISON_INCOMPARABLE = "incomparable"
#: How many of a row's failing ids it names as ``failing_ids`` (an incomparable row and
#: every row with a failing test); ``failures`` is whole.
FAILING_IDS_CAP = 50


def _name_failing(name: str, entry: dict[str, Any], outcomes_: Mapping[str, str]) -> None:
    """``failing_ids`` on a row with a failing test, whatever its source: the
    first ``FAILING_IDS_CAP`` failing ids in id order - ``failures`` stays the whole count. A JSON
    report or a JUnit file is written beside the output, so the row's ``failure_tail`` does not
    say which tests failed. The exit-code pseudo-test is no test and is never named; a row
    without a failing test carries no key."""
    pseudo = test_id(name, "test", "exit")
    failing = sorted(t for t, outcome in outcomes_.items() if outcome == "fail" and t != pseudo)
    if failing:
        entry["failing_ids"] = failing[:FAILING_IDS_CAP]
    else:
        entry.pop("failing_ids", None)


#: Sources whose ids are one family: a JUnit document reads the same from a file or
#: from the output.
_ID_FAMILY: dict[str, str] = {JUNIT_STDOUT: "junit"}


def _like_with_like(
    name: str,
    entry: dict[str, Any],
    current: dict[str, str],
    baseline_source: str | None,
    reread: _Rereader,
) -> dict[str, str] | None:
    """Make a row comparable with a baseline read from ``baseline_source``:
    the outcomes to hand ``_compare``, or ``None`` when nothing can be compared.

    Ids are a source's own - a TAP id and a JUnit id of one test differ, a summary's are positions
    in a count - so a row of one source against a baseline of another shares no id: every baseline
    id would read ``vanished`` and ``0 regressions`` would hold by construction. With both sources
    known, different and neither the exit code (those rows keep their own rules):

    * the run is read again with the baseline's source; when it left that artifact the row takes
      those outcomes (``source``, ``tests``, ``failures``), says where it came from
      (``reread_from``) and is compared as any row;
    * else the row is ``comparison: incomparable`` with ``baseline_source``, ``failing_ids`` (the
      first ``FAILING_IDS_CAP`` in id order), the output's closing lines as ``output_tail``, and
      no regression, ``newly_passing`` or ``vanished`` - nothing was compared, so none is claimed.

    Same sources (a JUnit document in a file and one in the output are one, ``_ID_FAMILY``), or a
    baseline whose source nobody knows, return ``current`` untouched.
    """
    source = entry["source"]
    if (
        baseline_source is None
        or _ID_FAMILY.get(baseline_source, baseline_source) == _ID_FAMILY.get(source, source)
        or "exit_code" in (source, baseline_source)
        or baseline_source not in SOURCES
    ):
        return current
    again = reread.read(baseline_source)
    if again:
        entry.update(
            source=baseline_source,
            reread_from=source,
            tests=len(again),
            failures=sum(1 for o in again.values() if o == "fail"),
        )
        if entry["failures"]:
            # ``exit_nonzero`` was decided on the first reading; this one reports a failing test.
            entry.pop("exit_nonzero", None)
            entry.pop("baseline_exit_nonzero", None)
        _name_failing(name, entry, again)
        return again
    failing = sorted(test for test, outcome in current.items() if outcome == "fail")
    entry.update(
        comparison=COMPARISON_INCOMPARABLE,
        baseline_source=baseline_source,
        failing_ids=failing[:FAILING_IDS_CAP],
        output_tail=reread.tail,
    )
    return None


#: A summary row's ``comparison``: failing titles on both sides, or the failing count.
COMPARISON_TITLE = "title"
COMPARISON_COUNT_ONLY = "count-only"


def _exit_only(repo: str, outcomes_: Mapping[str, str]) -> str | None:
    """The outcome of the exit-code pseudo-test when ``outcomes_`` is exactly that one id - a run that
    left nothing the parsers could read - else ``None``."""
    pseudo = test_id(repo, "test", "exit")
    if len(outcomes_) == 1 and pseudo in outcomes_:
        return outcomes_[pseudo]
    return None


#: How many of a row's ``vanished`` ids it names as ``vanished_ids``; the count is whole.
VANISHED_IDS_CAP = 20


def _vanished(current: Mapping[str, str], baseline: Mapping[str, str]) -> list[str]:
    """The ids passing at the baseline that the current run does not report at all, sorted."""
    return sorted(
        name for name, outcome in baseline.items() if outcome == "pass" and name not in current
    )


def _compare(repo: str, current: Mapping[str, str], baseline: Mapping[str, str]) -> dict[str, Any]:
    """The comparison keys of one row: ``regressions`` and ``newly_passing`` as the Maven gate
    computes them, plus what a failed run hid.

    ``maven._regressions`` blames only ids failing **now**. A run that collapsed into the failing
    exit-code pseudo-test - a broken install or test bootstrap - reports none of the baseline's ids,
    so by that rule alone an arm that broke a repository's bootstrap would pass the
    regression criterion. Such a run cannot be read per test: every id that passed at the baseline
    and vanished counts as a regression and the row carries ``unreadable: true``. When the baseline
    failed the same way it has no passing id to lose, so both sides on the pseudo-test stay at 0.

    A run that *is* readable (per-test outcomes) and no longer holds a baseline id - a renamed or
    removed test - regresses nothing; the number is recorded as ``vanished`` so the row
    shows it, with the first ``VANISHED_IDS_CAP`` of them in id order as ``vanished_ids``.
    The keys are absent when nothing vanished.

    **Counts, when a side has no ids**. A ``summary`` side (``_is_summary``)
    holds positions in a count, so id against id means nothing. With the run or the baseline being
    one - and the run not the failing pseudo-test, which stays the rule above - the row is judged on
    the failing count: the run's failing ids beyond the baseline's failing count are its regressions
    (3 failing against 1 at the baseline = 2), a count at or below it regresses nothing, and neither
    ``newly_passing`` nor ``vanished`` is named. One test fixed and another broken in the same run is
    invisible to a count; a repository that wants more must report per test.

    **Titles, when both summaries carry them**. A summary row with a failure
    says how it was compared, ``comparison``: ``title`` when the run and the baseline are both
    summaries whose failing ids are all titled (``summary_outcomes``; a baseline without a failure
    has none to title) - the regressions are then the run's failing titles the baseline did not
    fail, whatever the counts - else ``count-only``, the rule above. ``newly_passing`` stays empty
    under both: a title missing from the run's failures may have been fixed or removed, and the
    passing side is a count. A row without a failure carries no ``comparison``.
    """
    counted = _is_summary(repo, current) or (
        _is_summary(repo, baseline) and _exit_only(repo, current) is None
    )
    if counted:
        failing = [name for name, outcome in current.items() if outcome == "fail"]
        before = [name for name, outcome in baseline.items() if outcome == "fail"]
        counts: dict[str, Any] = {"regressions": failing[len(before) :], "newly_passing": []}
        if not failing:
            return counts
        by_title = (
            _is_summary(repo, current)
            and _is_summary(repo, baseline)
            and _titled(repo, failing)
            and _titled(repo, before)
        )
        if not by_title:
            return {**counts, "comparison": COMPARISON_COUNT_ONLY}
        return {
            "regressions": [name for name in failing if name not in set(before)],
            "newly_passing": [],
            "comparison": COMPARISON_TITLE,
        }
    regressions = _regressions(dict(current), dict(baseline))
    vanished = _vanished(current, baseline)
    out: dict[str, Any] = {}
    if vanished:
        out["vanished"] = len(vanished)
        # Which ones, capped.
        out["vanished_ids"] = vanished[:VANISHED_IDS_CAP]
        if _exit_only(repo, current) == "fail":
            regressions = sorted({*regressions, *vanished})
            out["unreadable"] = True
    out["regressions"] = regressions
    out["newly_passing"] = _newly_passing(dict(current), dict(baseline))
    return out


def fill_baseline_exit(
    by_service: Mapping[str, Any], cache_dir: Path, pins: Mapping[str, Member]
) -> None:
    """Fill ``baseline_exit_nonzero`` on every ``exit_nonzero`` row of a gate
    from the exit status in the repository's baseline sidecar (``baseline_exit_code``): ``True`` -
    the untouched code exits non-zero too, ``False`` - it exited 0, ``None`` - unknown (a sidecar
    written before the key, a repository without a pin or a baseline, a package the arm added).
    Never raises: a reading aid must not cost the gate."""
    for name, row in by_service.items():
        if not isinstance(row, dict) or not row.get("exit_nonzero") or row.get("added"):
            continue
        code: int | None = None
        try:
            if name in pins:
                code = baseline_exit_code(cache_dir, pins[name])
        except Exception:  # noqa: BLE001
            code = None
        row["baseline_exit_nonzero"] = None if code is None else code != 0


def _recompute_reason(
    name: str,
    entry: Mapping[str, Any],
    current: Mapping[str, str],
    base: Mapping[str, str],
    baseline_class: str | None = None,
) -> str | None:
    """Why the gate asks for a row's baseline again, or ``None``:
    ``RECOMPUTE_EXIT_ONLY`` when the baseline is the exit pseudo-test alone and the row was read
    from a report - it holds outcomes and is not itself the pseudo-test. Whether the cached record
    is old enough to be worth it is the cache's answer (``baseline_recomputable``).
    ``RECOMPUTE_EXIT_STATUS`` when the row exits non-zero with every test passing
    (``exit_nonzero``) against a baseline with outcomes: a record that does not store its run's
    exit status is computed again, so ``fill_baseline_exit`` can answer.
    ``RECOMPUTE_NETWORK``, before the others, when the baseline is the failing pseudo-test
    alone and the closing lines of its run are classed ``network`` (``baseline_class``) - unless
    the row's own run failed on the network too: asking again then would fail the same way."""
    if (
        baseline_class == "network"
        and _exit_only(name, base) == "fail"
        and entry.get("failure_class") != "network"
    ):
        return RECOMPUTE_NETWORK
    if _exit_only(name, base) is not None and current and _exit_only(name, current) is None:
        return RECOMPUTE_EXIT_ONLY
    if entry.get("exit_nonzero") and _exit_only(name, base) is None:
        # Whether the untouched code exits non-zero too is the sidecar's.
        return RECOMPUTE_EXIT_STATUS
    return None


def _baseline(
    name: str, pins: Mapping[str, Member], baseline_for: Callable[[str], dict[str, str]]
) -> dict[str, str]:
    """``baseline_for(name)``, refused as ``BaselineUnusable`` for a repository without a pin: the
    harness's closure indexes ``pins``, and a ``KeyError`` there would end the whole gate instead of
    marking one entry."""
    if name not in pins:
        raise BaselineUnusable(
            f"{name} has no pin in the corpus, so no baseline can be computed for it"
        )
    return baseline_for(name)


#: How many of a row's suites that failed to run it names; the count is whole.
SUITES_FAILED_CAP = 20
#: Why a suite that failed to run counts, in the order they are tried: it failed to run
#: at the baseline too; the arm wrote or changed the file since the pin (every file of a row the
#: arm added); a test of that file passed at the baseline; none of them.
SUITE_BASELINE_TOO = "baseline_too"
SUITE_WRITTEN = "written"
SUITE_BASELINE_PASSED = "baseline_passed"
SUITE_UNKNOWN = "unknown"
_SUITE_FAILED_END = f"::{JEST_SUITE_FAILED}"


def suites_failed(name: str, outcomes_: Mapping[str, str]) -> list[str]:
    """The files of a row's suites the runner could not run, sorted: each failing id
    ``<row>::<file>::<JEST_SUITE_FAILED>`` names a file and no test."""
    prefix = f"{name}::"
    return sorted(
        test[len(prefix) : -len(_SUITE_FAILED_END)]
        for test, outcome in outcomes_.items()
        if outcome == "fail"
        and test.startswith(prefix)
        and test.endswith(_SUITE_FAILED_END)
        and len(test) > len(prefix) + len(_SUITE_FAILED_END)
    )


#: How many ids a row's ``baseline_of`` holds; ``baseline_of_omitted`` counts the rest.
BASELINE_OF_CAP = 60
BASELINE_ABSENT = "absent"


def baseline_of(ids: Iterable[str], baseline: Mapping[str, str] | None) -> dict[str, Any]:
    """The keys a row gains for the ids it reports failing or failed to run: ``baseline_of`` - ``{id: "pass" | "fail" | "absent"}``, what each did at the
    baseline the row was compared with, the first ``BASELINE_OF_CAP`` in id order - and
    ``baseline_of_omitted`` when more exist. Not the whole baseline: enough for a recorded row
    to be judged again by another rule (a regression is an id that passed, a suite that failed
    to run at the baseline too is one that failed). ``{}`` without an id, and when no baseline
    was read (``None``) - nothing is claimed about a baseline nobody saw."""
    ordered = sorted(set(ids))
    if not ordered or baseline is None:
        return {}
    out: dict[str, Any] = {
        "baseline_of": {
            name: baseline.get(name) or BASELINE_ABSENT for name in ordered[:BASELINE_OF_CAP]
        }
    }
    if len(ordered) > BASELINE_OF_CAP:
        out["baseline_of_omitted"] = len(ordered) - BASELINE_OF_CAP
    return out


def ungated_rows(by_service: Any) -> list[str]:
    """The rows of a gate whose tests cannot run on the platform, sorted: a
    row the gate could not judge (``BUILT_NOT_GATED``) whose own run, or whose baseline's, failed
    on a download that does not exist for the platform (``PERMANENT_FAILURE_CLASSES``).
    No arm is judged on such a part. A row that fails
    that way while its baseline ran is the arm's and is not listed."""
    if not isinstance(by_service, Mapping):
        return []
    return sorted(
        str(name)
        for name, row in by_service.items()
        if isinstance(row, Mapping)
        and row.get("built") == BUILT_NOT_GATED
        and (
            row.get("failure_class") in PERMANENT_FAILURE_CLASSES
            or row.get("baseline_failure_class") in PERMANENT_FAILURE_CLASSES
        )
    )


def baseline_with_tail_suites(
    name: str, baseline: Mapping[str, str] | None, tail: str | None
) -> Mapping[str, str] | None:
    """``baseline`` with the suites its kept closing lines say failed to run:
    a baseline cached from verbose text may hold no ``<row>::<file>::Test
    suite failed to run`` id although the suite failed to load there too, and the row would read it
    as the arm's. The ids the tail names are added to a copy, never to the record; with no tail,
    or one that names none, the mapping given is returned as it is."""
    if not tail:
        return baseline
    named = {
        f"{name}::{key}": "fail"
        for key, outcome in parse_jest(tail).items()
        if outcome == "fail" and key.endswith(_SUITE_FAILED_END)
    }
    held = baseline or {}
    missing = {key: value for key, value in named.items() if key not in held}
    return {**held, **missing} if missing else baseline


#: The day that separates two readings of the many-part gate's clean cell: from it on, a suite
#: an arm wrote or changed that fails to load reads not clean, for every arm. Gate-clean counts
#: of rows gated before it and from it on are two populations.
GATE_CLEAN_READING_CHANGED = date(2026, 11, 13)
READING_EARLIER = "earlier"
READING_CURRENT = "current"
READING_MIXED = "mixed"


def _moment_date(moment: Any) -> date | None:
    """The UTC day of an epoch number, an ISO-8601 text or a ``datetime``; ``None`` for anything
    else."""
    try:
        if isinstance(moment, datetime):
            when = moment if moment.tzinfo else moment.replace(tzinfo=UTC)
        elif isinstance(moment, bool):
            return None
        elif isinstance(moment, (int, float)):
            when = datetime.fromtimestamp(float(moment), UTC)
        elif isinstance(moment, str) and moment.strip():
            when = datetime.fromisoformat(moment.strip())
            when = when if when.tzinfo else when.replace(tzinfo=UTC)
        else:
            return None
    except ValueError, OverflowError, OSError:
        return None
    return when.astimezone(UTC).date()


def gate_clean_reading(moments: Iterable[Any]) -> str | None:
    """Which reading the gate-clean cells of rows gated at ``moments`` use:
    ``READING_EARLIER`` when every one is before ``GATE_CLEAN_READING_CHANGED``,
    ``READING_CURRENT`` when none is, ``READING_MIXED`` when both are there; ``None`` when no
    moment can be read."""
    days = [day for day in map(_moment_date, moments) if day is not None]
    if not days:
        return None
    before = [day < GATE_CLEAN_READING_CHANGED for day in days]
    if all(before):
        return READING_EARLIER
    return READING_MIXED if any(before) else READING_CURRENT


def gate_clean_reading_note(reading: str | None) -> str:
    """What a reader is told about ``reading``; ``""`` for the current one and for none."""
    day = GATE_CLEAN_READING_CHANGED.strftime("%d/%m/%Y")
    change = (
        f"before {day}, AA-876: a suite the arm wrote that failed to load did not read not clean"
    )
    if reading == READING_EARLIER:
        return (
            f"these gate-clean cells use the earlier reading ({change}) - not comparable with "
            "the gate-clean counts of a run gated from that day on"
        )
    if reading == READING_MIXED:
        return (
            f"these rows were gated on both sides of {day} ({change}; from that day on it does) "
            "- their gate-clean cells are two readings and are not one count"
        )
    return ""


def row_gate_moments(rows: Iterable[Mapping[str, Any]], started_at: Any) -> list[Any]:
    """When each journal row was gated: its gate's ``gate_started_at``, else the run's
    start."""
    moments: list[Any] = []
    for row in rows:
        score = row.get("score")
        detail = score.get("detail") if isinstance(score, Mapping) else None
        gate = detail.get("gate") if isinstance(detail, Mapping) else None
        own = gate.get("gate_started_at") if isinstance(gate, Mapping) else None
        moments.append(own or started_at)
    return moments or [started_at]


def clones_without_pin(root: Path, members: Iterable[Any]) -> list[str]:
    """The members whose clone under ``root`` does not hold its pinned commit, in the order given: ``changed_since_pin`` answers nothing there, so a suite that
    failed to load is never said to be the arm's. A member without a pin or without a clone is not
    this check's to name; a clone git cannot be asked about is skipped. One ``git cat-file`` per
    clone."""
    lacking: list[str] = []
    for member in members:
        name, sha = str(getattr(member, "name", "")), _pin_sha(member)
        clone = root / name
        if not name or not sha or not clone.is_dir():
            continue
        try:
            done = subprocess.run(
                ["git", "-C", str(clone), "cat-file", "-e", f"{sha}^{{commit}}"],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except OSError, subprocess.SubprocessError:
            continue
        if done.returncode != 0:
            lacking.append(name)
    return lacking


def clones_without_pin_line(names: Sequence[str], pins: Mapping[str, str]) -> str:
    """The launch line for ``clones_without_pin``'s answer; ``""`` for none."""
    if not names:
        return ""
    plural = len(names) > 1
    listed = ", ".join(f"{name} lacks its pin {str(pins.get(name, ''))[:12]}" for name in names)
    subject = "clones of" if plural else "clone of"
    return (
        f"gate: the {subject} {listed} - the gate cannot say what an arm wrote there (a suite "
        "that failed to load reads `unknown`)"
    )


def changed_since_pin(clone: Path, sha: str, files: Collection[str]) -> set[str] | None:
    """Which of ``files`` (paths relative to ``clone``) the arm wrote or changed since the pin
    ``sha``: a file of the clone the pin does not hold, or one whose content differs
    from the pin's - committed by the arm or not. ``None`` when git cannot answer (no pin, not a
    clone, an unknown commit): nothing is then said to be the arm's. Two git calls, made only
    for a row that has a suite that failed to run."""
    if not sha or not files:
        return None if not sha else set()
    wanted = sorted(files)
    answers: list[set[str]] = []
    for command in (["ls-tree", "-r", "--name-only", sha], ["diff", "--name-only", sha]):
        try:
            done = subprocess.run(
                ["git", "-C", str(clone), *command, "--", *wanted],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        except OSError, subprocess.SubprocessError:
            return None
        if done.returncode != 0:
            return None
        answers.append(set(done.stdout.splitlines()))
    at_pin, differing = answers
    return {
        file
        for file in wanted
        if file in differing or (file not in at_pin and (clone / file).is_file())
    }


def mark_suites_failed_to_run(
    name: str,
    entry: dict[str, Any],
    current: Mapping[str, str],
    baseline: Mapping[str, str] | None,
    written: Collection[str] | None,
) -> None:
    """A row's suites that failed to run, from its outcomes alone - pure, so
    a recorded row can be re-read: ``suites_failed_to_run`` (the first ``SUITES_FAILED_CAP``
    files), ``suites_failed_to_run_count``, ``suites_failed_to_run_why`` (how many count for each
    reason, the first that holds: ``SUITE_BASELINE_TOO`` - the same id fails in ``baseline``;
    ``SUITE_WRITTEN`` - the file is in ``written``, or the row is one the arm ``added``;
    ``SUITE_BASELINE_PASSED`` - an id of that file passes in ``baseline``; ``SUITE_UNKNOWN``) and
    ``suites_failed_to_run_baseline`` (the files that failed to run at the baseline too, capped).
    ``baseline`` is ``None`` when none could be read and ``written`` when git could not answer.
    A row without such a suite gains no key."""
    files = suites_failed(name, current)
    if not files:
        return
    base = baseline or {}
    why = dict.fromkeys(
        (SUITE_BASELINE_TOO, SUITE_WRITTEN, SUITE_BASELINE_PASSED, SUITE_UNKNOWN), 0
    )
    at_baseline: list[str] = []
    for file in files:
        prefix = f"{name}::{file}::"
        if base.get(f"{prefix}{JEST_SUITE_FAILED}") == "fail":
            why[SUITE_BASELINE_TOO] += 1
            at_baseline.append(file)
        elif entry.get("added") or (written is not None and file in written):
            why[SUITE_WRITTEN] += 1
        elif any(o == "pass" and test.startswith(prefix) for test, o in base.items()):
            why[SUITE_BASELINE_PASSED] += 1
        else:
            why[SUITE_UNKNOWN] += 1
    entry["suites_failed_to_run"] = files[:SUITES_FAILED_CAP]
    entry["suites_failed_to_run_count"] = len(files)
    entry["suites_failed_to_run_why"] = why
    entry["suites_failed_to_run_baseline"] = at_baseline[:SUITES_FAILED_CAP]


def suites_failed_totals(
    by_service: Mapping[str, Mapping[str, Any]],
) -> tuple[int, list[str], int, int]:
    """``(suites that failed to run, the rows that hold one, how many are the arm's by the gate's
    own evidence, how many failed to run at the baseline too)`` over a gate's rows."""
    total = arm = at_baseline = 0
    rows: list[str] = []
    for name, row in by_service.items():
        count = int(row.get("suites_failed_to_run_count") or 0)
        if not count:
            continue
        rows.append(name)
        total += count
        why = row.get("suites_failed_to_run_why") or {}
        arm += int(why.get(SUITE_WRITTEN) or 0) + int(why.get(SUITE_BASELINE_PASSED) or 0)
        at_baseline += int(why.get(SUITE_BASELINE_TOO) or 0)
    return total, rows, arm, at_baseline


def suites_failed_clause(total: int, at_baseline: int) -> str:
    """The summary's clause: ``; <k> suite(s) failed to run``, with `` (<j> at the baseline too)``
    when some did; ``""`` for none."""
    if not total:
        return ""
    clause = f"; {total} suite{'' if total == 1 else 's'} failed to run"
    return clause + (f" ({at_baseline} at the baseline too)" if at_baseline else "")


def _mark_row_suites(
    name: str,
    entry: dict[str, Any],
    current: Mapping[str, str],
    baseline: Mapping[str, str] | None,
    clone: Path,
    sha: str,
    under: str = "",
) -> None:
    """``mark_suites_failed_to_run`` for a row of the gate: git is asked which of the row's
    suites that failed to run the arm wrote or changed (``changed_since_pin``; ``under`` is the
    row's directory inside the clone, for a package the arm added) only when there is one."""
    files = suites_failed(name, current)
    if not files:
        return
    paths = {f"{under}/{file}" if under else file: file for file in files}
    changed = changed_since_pin(clone, sha, list(paths))
    written = None if changed is None else {paths[path] for path in changed if path in paths}
    mark_suites_failed_to_run(name, entry, current, baseline, written)


def run_node_gate(
    repos: Mapping[str, Path],
    pins: Mapping[str, Member],
    baseline_for: Callable[[str], dict[str, str]],
    gate_dir: Path,
    runtime: str | None,
    npm_cache: Path,
    timeout_s: int = DEFAULT_NODE_TIMEOUT_S,
    *,
    progress: Progress | None = None,
    baseline_source_for: Callable[[str], str | None] | None = None,
    baseline_recompute: Callable[[str, str], dict[str, str] | None] | None = None,
    baseline_tail_for: Callable[[str], str | None] | None = None,
) -> GateResult:
    """Differential Node gate over the arm's clones: flag only tests that regressed, per repository.

    ``repos`` maps each repository the harness wants judged (the arm's touched set plus the start
    repository - the harness decides) to the arm's clone of it. Each is copied to ``gate_dir / <repo>``
    without ``.git`` and ``node_modules`` (the clone is the arm's deliverable and must gain neither
    an install nor a test report), planned, run, parsed and compared
    against ``baseline_for(repo)``, the harness's closure over ``baseline_outcomes_node`` and ``pins``.
    The result is a ``maven.GateResult``, so every consumer of the Maven gate reads it:
    ``by_service`` keyed by repository, each ``{"built", "compiled", "tests", "failures",
    "regressions", "newly_passing", "source", "elapsed_s"}`` plus ``"baseline_error"`` when the
    baseline could not be computed, and ``"vanished"`` / ``"unreadable"`` when baseline-passing ids
    are missing from the run (``_compare``), ``"failure_tail"`` (the last
    ``FAILURE_TAIL_LINES`` lines of the output) and ``"failure_class"`` (``classify_failure`` of
    them) on every row whose run did not exit 0 and
    ``"build_failed"`` when such a run left no per-test outcome or its install failed -
    ``"failures"`` counts tests only, never the exit-code pseudo-test; ``"built": "not gated"``
    (``BUILT_NOT_GATED``) when the baseline is only the failing pseudo-test and the run failed
    the same way - no test, no failure, no regression, outside ``compiled`` and named at the end of
    the summary (``; <k> not gated``) - and ``"baseline_exit_only": true`` on a row whose run did
    produce outcomes against such a baseline, which counts as any other row (nothing can regress);
    ``"unmeasured": true`` on a row judged by the exit code alone - neither a
    reporter nor a summary: the pseudo-test still decides its regression, but it is no test in
    ``tests`` or the totals and the summary names it (``; <k> unmeasured``), and it keeps the
    closing lines of its output as ``"output_tail"``;
    ``"exit_nonzero": true`` on a row whose run exited non-zero although
    every test it reported passes (uncaught exceptions, a failing teardown), with
    ``"baseline_exit_nonzero": null`` - the gate holds outcomes only; the harness, which knows
    where the baselines are kept, fills it with ``fill_baseline_exit`` (``true`` / ``false`` from
    the sidecar's exit status, ``null`` when nobody knows) - and the summary names
    them last (``; <k> exit non-zero``); no verdict changes with either key;
    ``"comparison"`` on a summary-read row with a failure - ``title`` when it
    was compared by failing title, ``count-only`` when only the counts could be;
    with ``baseline_source_for`` (the source each baseline was read from, asked
    after ``baseline_for``) a row whose source differs from its baseline's is read again with the
    baseline's source (``"reread_from"``) or, when the run left no such artifact, is
    ``"comparison": "incomparable"`` with ``"baseline_source"``, ``"failing_ids"`` and
    ``"output_tail"``, no regression claimed, and the summary ends ``; <k> incomparable``
    (``_like_with_like``);
    ``"retried": true`` on a row whose first run failed with closing lines
    classed ``network`` and was run once more in the same copy (``_network_failure``) - the row is
    the second run's, ``elapsed_s`` both runs' - and, with ``baseline_tail_for`` (the kept closing
    lines of each baseline's run, asked after ``baseline_for``), ``"baseline_failure_class"`` on a
    ``not gated`` row whose baseline kept a tail: when it and the row's ``failure_class`` are both
    ``network`` the summary names the row as ``; <k> not gated - network`` instead of among
    ``; <k> not gated``;
    ``"failing_ids"`` on every row with a failing test, whatever its source -
    the first ``FAILING_IDS_CAP`` in id order, ``"failures"`` being the whole count;
    with ``baseline_recompute`` (``(repository, why) -> outcomes | None``, the
    harness's closure over ``recompute_baseline_node``) a row read from a report whose baseline is
    the exit pseudo-test alone - and an ``exit_nonzero`` row whose baseline's
    sidecar stores no exit status - asks for that baseline again (``_recompute_reason``); when one was
    computed the row is compared with it and carries ``"baseline_recomputed": "<why>"``; a row with
    outcomes whose baseline is the pseudo-test alone after that - recomputed or not - carries
    ``"compared_with_nothing": true`` and the summary ends ``; <k> compared with nothing``
    (no verdict changes) (a failed
    recomputation: ``"baseline_recompute_error"``, the cached record stands), and the summary ends
    ``; <k> baseline recomputed``;
    ``"added": true`` on the row ``<repo>/<package dir>`` of a package the arm
    added inside a repository (``added_packages``), run after it from the same copy: its tests and
    failures count, no baseline is asked for so nothing in it regresses, it is outside ``compiled``
    and the summary names it (``; <k> added``) - unless the repository's root test run already
    runs that package (``covered_by_root``): it then has no row and the
    repository's row names it in ``"added_covered"``; ``ran`` once any repository ran; ``compiled`` = every repository
    compiled **and** every baseline was computable - the gate never reads as clean when it could not
    judge; the totals summed; ``summary`` as ``<n> repositories; <t> tests; <f> failing; <r>
    regressions``; ``stale_modules`` empty and ``moved_aside`` ``None`` (a fresh copy carries no
    earlier report; a gate whose rows are all ``not gated`` or ran nothing is not ``compiled``);
    ``findings`` names the copies that could not be made. Removing ``gate_dir`` is
    the caller's.
    A row with a failing id keeps ``"baseline_of"`` - what each id it
    reports failing did at the baseline it was compared with (``baseline_of``; bounded,
    ``"baseline_of_omitted"`` beside it) - absent when no baseline was read.
    A row with a suite the runner could not run carries
    ``"suites_failed_to_run"`` (files, capped), ``"suites_failed_to_run_count"``,
    ``"suites_failed_to_run_why"`` and ``"suites_failed_to_run_baseline"``
    (``mark_suites_failed_to_run``); the gate carries the total, the rows, how many are the arm's
    and how many failed at the baseline too; the summary says ``; <k> suite(s) failed to run``
    right after the regressions; and ``compiled`` is false when one is the arm's - a file the
    arm wrote or changed since the pin, or one whose tests passed at the baseline. One that
    failed to run at the baseline too, or that nothing places, leaves ``compiled`` as it was.

    Per repository: ``built`` is ``timeout`` when the cap ended the run, ``success`` on exit 0, else
    ``failure``; ``compiled`` is the run having produced outcomes with the install done and no
    timeout - a red test run on exit 1 compiled, a timeout did not. A repository whose manifest names
    no test script - or whose selected script is a no-op (``is_noop_script``) - is ``no-tests``, compiled, with no outcomes and no baseline asked for. A repository
    without a pin has no computable baseline and is recorded like a ``BaselineUnusable`` without
    calling ``baseline_for``.

    ``progress`` is told ``(repository, "start", {})`` before a repository's
    copy runs and ``(repository, "end", {built, tests, elapsed_s, source})`` after it - the harness
    prints one stderr line per event, which on AgentCore is the only live sign of a gate at work.
    """
    g = GateResult()

    def report(repository: str, phase: str, **fields: Any) -> None:
        if progress is not None:
            progress(repository, phase, fields)

    if not runtime:
        g.summary = "no container runtime - validation gate skipped"
        return g
    if not repos:
        g.summary = "no repository to test - nothing to run"
        return g

    for name in sorted(repos):
        copy = gate_dir / name
        try:
            _copy_tree(repos[name], copy, skip=GATE_COPY_SKIP)
        except OSError as exc:
            g.findings.append(f"{name}: gate copy failed: {exc}")
            g.by_service[name] = _empty_entry(BUILT_FAILURE, compiled=False)
            if exc.errno == errno.ENOSPC or out_of_space(str(exc)):
                # No room for the copy - the row measured nothing.
                g.by_service[name].update(failure_class=NO_SPACE, unmeasured=True)
            continue
        row = _run_row(name, copy, runtime, npm_cache, timeout_s, report)
        if row is None:
            g.by_service[name] = _empty_entry(BUILT_NO_TESTS, compiled=True)
        else:
            g.ran = True
            entry, current, reread = row
            base_read: dict[str, str] | None = None
            compared: Mapping[str, str] = current
            if entry.get("failure_class") == NO_SPACE:
                # The run left nothing to read because the disk was full.
                # No baseline is asked for and nothing is compared: every id of the baseline
                # would count as vanished - thousands of regressions for an infrastructure fault.
                entry.update(compiled=False, tests=0, failures=0, unmeasured=True)
                g.by_service[name] = entry
                continue
            try:
                base = _baseline(name, pins, baseline_for)
            except BaselineUnusable as exc:
                entry["baseline_error"] = str(exc)
                entry["compiled"] = False
            else:
                # A record worth less than the row is asked for again,
                # and so is one whose own run failed on the network.
                kept_tail = (
                    baseline_tail_for(name)
                    if baseline_tail_for and _exit_only(name, base) == "fail"
                    else None
                )
                why = _recompute_reason(
                    name, entry, current, base, classify_failure(kept_tail) if kept_tail else None
                )
                if why is not None and baseline_recompute is not None:
                    try:
                        again = baseline_recompute(name, why)
                    except BaselineUnusable as exc:
                        again = None
                        entry["baseline_recompute_error"] = str(exc).split("\n", 1)[0]
                    if again is not None:
                        base = again
                        entry["baseline_recomputed"] = why
                unbuilt_baseline = _exit_only(name, base) == "fail"
                if unbuilt_baseline and _exit_only(name, current) == "fail":
                    # Neither side could run the tests - the row is not gated, not a failing test.
                    entry.update(built=BUILT_NOT_GATED, compiled=False, tests=0, failures=0)
                    entry.pop("unmeasured", None)
                    # What kind of failure the baseline's own run showed.
                    tail = baseline_tail_for(name) if baseline_tail_for else None
                    if tail:
                        entry["baseline_failure_class"] = classify_failure(tail)
                else:
                    if unbuilt_baseline:
                        # The arm's run produced what the baseline could not; it counts normally.
                        entry["baseline_exit_only"] = True
                    if (
                        _exit_only(name, base) is not None
                        and current
                        and _exit_only(name, current) is None
                    ):
                        # A row read from a report against a baseline that
                        # is still the pseudo-test alone - no test of it was compared.
                        entry["compared_with_nothing"] = True
                    # A row is compared with a baseline of its own source.
                    known = baseline_source_for(name) if baseline_source_for else None
                    comparable = _like_with_like(name, entry, current, known, reread)
                    if comparable is not None:
                        # The ids a failed, unreadable run hid count as regressions.
                        entry.update(_compare(name, comparable, base))
                        compared = comparable
                    g.baseline_failures += sum(1 for o in base.values() if o == "fail")
                base_read = base
            # The suites of this row the runner could not run, and whose -
            # completed from the baseline's kept closing lines, which
            # name such a suite where a record read from verbose text may not.
            base_marked: Mapping[str, str] | None = base_read
            if suites_failed(name, current) and baseline_tail_for is not None:
                base_marked = baseline_with_tail_suites(name, base_read, baseline_tail_for(name))
            _mark_row_suites(
                name, entry, current, base_marked, repos[name], _pin_sha(pins.get(name))
            )
            # What the ids this row reports failing, and its suites that
            # failed to run, did at the baseline it was compared with - kept on the row.
            entry.update(
                baseline_of(
                    [
                        test
                        for outcomes_ in (compared, current)
                        for test, outcome in outcomes_.items()
                        if outcome == "fail"
                    ],
                    base_marked,
                )
            )
            g.by_service[name] = entry
        # The packages the arm added inside this repository, each its own row.
        for rel in added_packages(repos[name], _pin_sha(pins.get(name))):
            if row is not None and covered_by_root(copy, rel):
                # The repository's own run already ran this package's tests
                # (a workspace of a root script that runs workspaces) - no second count.
                g.by_service[name].setdefault("added_covered", []).append(rel)
                continue
            key = f"{name}/{rel}"
            # Under the repository's Node when that is not the default.
            of_repository = choose_node(read_nvmrc(copy), runtime)
            added = _run_row(
                key,
                copy / rel,
                runtime,
                npm_cache,
                timeout_s,
                report,
                node=of_repository if of_repository.used != default_major() else None,
            )
            if added is None:
                continue
            g.ran = True
            g.by_service[key] = {**added[0], "added": True}
            # A suite of a package the arm added that could not be run is the arm's.
            mark_suites_failed_to_run(key, g.by_service[key], added[1], None, None)

    return settle(g)


#: The row key of a repository that could be measured neither at the baseline nor after the
#: change, for the same class of failure.
NOT_ATTRIBUTABLE = "not_attributable"
#: From how many changed repositories a gate records its coverage: a change to one
#: repository has the row and the summary without it.
COVERAGE_MIN_REPOSITORIES = 2


def not_attributable(by_service: Mapping[str, dict[str, Any]]) -> list[str]:
    """Marks, and names in order, the rows that are not attributable to the change: the run left no outcome (``unmeasured`` with ``build_failed``), the baseline
    could not be computed either (``baseline_error``) and both failed in the same
    ``classify_failure`` class - a named one, never ``other``, never a full disk. Such a
    repository cannot be installed with or without the change, so it is outside ``compiled``
    (``settle``) and lowers the coverage; the row keeps everything it measured. A repository
    that was measurable at the baseline and is not after the change is not marked."""
    names: list[str] = []
    for name in sorted(by_service):
        entry = by_service[name]
        entry.pop(NOT_ATTRIBUTABLE, None)
        kind = entry.get("failure_class")
        base = entry.get("baseline_error")
        if (
            entry.get("added")
            or not entry.get("unmeasured")
            or not entry.get("build_failed")
            or not base
            or kind in (None, "", NO_SPACE, "other")
        ):
            continue
        if classify_failure(str(base)) == kind:
            entry[NOT_ATTRIBUTABLE] = True
            names.append(name)
    return names


def coverage_of(by_service: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """``{"changed", "verified", "unmeasured", "no_tests"}`` over a gate's rows: the changed repositories (every row but a package the arm ``added`` inside
    one), how many of them ran tests that were read (a row with tests, not ``unmeasured``, not
    ``not gated``), the names of those without a test script (``no-tests``) and the names of the
    others - the repositories the totals say nothing about. Names sorted."""
    rows = {name: e for name, e in by_service.items() if not e.get("added")}
    no_tests = sorted(name for name, e in rows.items() if e.get("built") == BUILT_NO_TESTS)
    verified = [
        name
        for name, e in rows.items()
        if int(e.get("tests") or 0) > 0
        and not e.get("unmeasured")
        and e.get("built") not in (BUILT_NOT_GATED, BUILT_NO_TESTS)
    ]
    unmeasured = sorted(set(rows) - set(verified) - set(no_tests))
    return {
        "changed": len(rows),
        "verified": len(verified),
        "unmeasured": unmeasured,
        "no_tests": no_tests,
    }


def settle(g: GateResult) -> GateResult:
    """The gate's totals, flags and summary from its rows (``run_node_gate``'s closing step; a
    function of its own, so a recorded gate's rows can be read again). Marks
    the rows that are not attributable to the change (``not_attributable``), records the
    coverage (``coverage_of``) from ``COVERAGE_MIN_REPOSITORIES`` changed repositories on and
    ends the summary ``; verified <k> of <n> changed repositories`` when k < n."""
    not_attributable(g.by_service)
    entries = list(g.by_service.values())
    g.tests_total = sum(int(e["tests"]) for e in entries)
    g.current_failures = sum(int(e["failures"]) for e in entries)
    g.regressions = [r for e in entries for r in e["regressions"]]
    g.newly_passing = [n for e in entries for n in e["newly_passing"]]
    # A `not gated` row is outside the verdict; the gate judges by its other rows, and one
    # with no row that ran and could be judged still does not read clean.
    # So is a row that could be measured neither at the baseline nor
    # now for the same reason - the estate's, not the change's; it lowers the coverage below.
    gated = [e for e in entries if e["built"] != BUILT_NOT_GATED and not e.get(NOT_ATTRIBUTABLE)]
    judged = any(e["source"] != NO_SOURCE for e in gated)
    # An `added` row has no baseline to be judged against, so it cannot unjudge the gate.
    g.compiled = g.ran and judged and all(bool(e["compiled"]) for e in gated if not e.get("added"))
    g.summary = (
        f"{len(g.by_service)} repositories; {g.tests_total} tests; "
        f"{g.current_failures} failing; {len(g.regressions)} regressions"
    )
    # A suite that failed to run is one failing id with no baseline outcome,
    # never a regression - said in its own clause, and the gate does not read clean over one the
    # arm wrote or changed or one whose tests passed at the baseline.
    (
        g.suites_failed_to_run,
        g.suites_failed_to_run_rows,
        g.suites_failed_to_run_arm,
        g.suites_failed_to_run_baseline,
    ) = suites_failed_totals(g.by_service)
    if g.suites_failed_to_run_arm:
        g.compiled = False
    g.summary += suites_failed_clause(g.suites_failed_to_run, g.suites_failed_to_run_baseline)
    # The rows that could not reach the network at the baseline nor now, said as such,
    # and those whose download does not exist for this platform.
    same_class = {
        name: sum(
            1
            for e in entries
            if e["built"] == BUILT_NOT_GATED
            and e.get("failure_class") == name
            and e.get("baseline_failure_class") == name
        )
        for name in ("network", "unavailable")
    }
    not_gated = sum(1 for e in entries if e["built"] == BUILT_NOT_GATED)
    plain = not_gated - sum(same_class.values())
    if plain:
        g.summary += f"; {plain} not gated"
    for name, count in same_class.items():
        if count:
            g.summary += f"; {count} not gated - {name}"
    # Rows judged by the exit code alone, said as such rather than as one test each;
    # those that failed for lack of disk space said apart - nothing of
    # them was measured, so the regressions above say nothing of them.
    no_space = sum(1 for e in entries if e.get("failure_class") == NO_SPACE)
    unmeasured = sum(
        1 for e in entries if e.get("unmeasured") and e.get("failure_class") != NO_SPACE
    )
    if unmeasured:
        g.summary += f"; {unmeasured} unmeasured"
    if no_space:
        g.not_measured = NO_SPACE
        g.summary += f"; {no_space} not measured - no space"
    added_rows = sum(1 for e in entries if e.get("added"))
    if added_rows:
        g.summary += f"; {added_rows} added"
    # Runs that exited non-zero with every reported test passing.
    exit_nonzero = sum(1 for e in entries if e.get("exit_nonzero"))
    if exit_nonzero:
        g.summary += f"; {exit_nonzero} exit non-zero"
    # Rows no id of which could be compared - the regressions above say nothing of them.
    incomparable = sum(1 for e in entries if e.get("comparison") == COMPARISON_INCOMPARABLE)
    if incomparable:
        g.summary += f"; {incomparable} incomparable"
    # Rows compared with a baseline this gate computed again.
    recomputed = sum(1 for e in entries if e.get("baseline_recomputed"))
    if recomputed:
        g.summary += f"; {recomputed} baseline recomputed"
    # Rows with tests whose baseline is the exit pseudo-test alone, recomputed or not.
    with_nothing = sum(1 for e in entries if e.get("compared_with_nothing"))
    if with_nothing:
        g.summary += f"; {with_nothing} compared with nothing"
    # How many of the changed repositories the totals above speak for.
    coverage = coverage_of(g.by_service)
    if coverage["changed"] >= COVERAGE_MIN_REPOSITORIES:
        g.coverage = coverage
        if coverage["verified"] < coverage["changed"]:
            g.summary += (
                f"; verified {coverage['verified']} of {coverage['changed']} changed repositories"
            )
    return g
