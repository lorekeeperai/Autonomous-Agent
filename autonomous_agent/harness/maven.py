"""The validation gate: a differential ``mvn test``, containerised.

**Differential, not absolute** - the property everything else here rests on. The corpus
ships red at the pin: `ts-station-service` alone fails one test and errors on seven, on
code no arm touched (a missing Bean Validation provider, Mockito stubs returning empty
`Optional`, a 405/200 route mismatch). An absolute "mvn test passes" gate would fail
every trial in both arms and separate nothing. What counts is whether an arm broke a
test that was **passing before**, so the gate compares against a baseline computed from
the untouched tree at the same SHA.

**Containerised**, because Train Ticket targets Java 1.8 / Spring Boot 2.3.12 and ships
no Maven wrapper. Depending on the host toolchain would make the gate's answer a
property of the machine.

**Per-test outcomes come from surefire XML, not stdout.** A differential gate needs to
know *which* tests changed state, and scraping a build log cannot tell you that
reliably.

**A gate that could not run never reads as a gate that passed.** No runtime, a timeout,
or a compile failure all leave `no_regressions` false: a skipped gate reporting
`regressions: []` would read as clean.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autonomous_agent import processes, project_config
from autonomous_agent.harness import harness_config
from autonomous_agent.harness.corpus_overlay import BuildOverlay
from autonomous_agent.harness.gate_slots import gate_container_limits

#: The gate pins its toolchain rather than borrowing the host's: a JDK 21 image. The corpus
#: targets Java 1.8, but a module's test sources use ``InputStream.readAllBytes()`` (Java 9+),
#: so the gate and the sandbox build under the one JDK that can build the tree. The corpus's
#: language level stays 1.8; the build tooling JDK 21 rejects (Lombok, Byte Buddy, jacoco) is
#: moved by the ``java21`` overlay in ``corpus_overlay``.
MAVEN_IMAGE: str = project_config.default("toolchains.maven.sandbox_image")
DEFAULT_MAVEN_TIMEOUT_S: int = harness_config.default("gate.maven_timeout_s")

#: Absolute path to a container runtime, overriding autodetection.
RUNTIME_ENV = "AA_BENCH_CONTAINER_RUNTIME"

#: The runtime sentinel that runs Maven in this process's own container. On AgentCore there is
#: no docker inside a session, so the orchestrator runs the gate itself: `_mvn` runs ``mvn`` as
#: the process user with the worktree as ``cwd`` and the repository named through
#: ``-Dmaven.repo.local``; `restore_ownership` has nothing root-owned to hand back and says so.
#: Never a path, so it cannot collide with what `find_container_runtime` returns; ``None`` still
#: means the gate is skipped.
LOCAL_RUNTIME = "local"

#: A module's ``built`` status in ``GateResult.by_service``, read from Maven's Reactor Summary.
#: Under ``-fae`` a module whose tests failed is ``FAILURE`` and its dependants ``SKIPPED``;
#: ``unknown`` is the summary having no row for it - never coerced to ``success``.
BUILT_SUCCESS = "success"
BUILT_FAILURE = "failure"
BUILT_SKIPPED = "skipped"
BUILT_UNKNOWN = "unknown"
#: Where the gate puts the surefire reports it finds before it runs Maven: every
#: `<module>/target/surefire-reports` under the worktree is renamed to `<module>/target/<this>` so the
#: reader sees only reports this invocation produced. Nothing is deleted - the earlier reports stay
#: readable here.
PRE_GATE_REPORTS = "surefire-reports.pre-gate"

#: One Reactor Summary row (Maven 3.8):
#: ``[INFO] <name> <version> ........ SUCCESS [  0.838 s]``; FAILURE rows look the same and
#: SKIPPED rows carry no timing. The label keeps its version suffix. Maven pads with dots only
#: while the label is shorter than its column, so a label wider than the column prints no dots
#: and is not a row to this regex - it reads as ``unknown`` rather than risking
#: ``[INFO] BUILD SUCCESS`` matching as a module called ``BUILD``.
_REACTOR_ROW = re.compile(r"^\[INFO\] (?P<label>.+?) \.{2,} (?P<status>SUCCESS|FAILURE|SKIPPED)\b")
_REACTOR_STATUS = {"SUCCESS": BUILT_SUCCESS, "FAILURE": BUILT_FAILURE, "SKIPPED": BUILT_SKIPPED}


#: The infrastructure class of a gate, or a gate row, that failed because the disk was full:
#: nothing was measured, so nothing regressed.
NO_SPACE = "no_space"
#: What a full disk prints: the C library's message, Node's error code, Python's errno.
_NO_SPACE = re.compile(r"no space left on device|\bENOSPC\b|\[Errno 28\]", re.IGNORECASE)


def out_of_space(text: str) -> bool:
    """Whether ``text`` - a build's output, an exception's message - names a no-space error."""
    return bool(_NO_SPACE.search(text))


class BaselineUnusable(RuntimeError):
    """The reference build produced no test outcomes, so no gate over it can mean anything.

    Raised rather than returned because the caller's only correct response is to stop: a
    baseline is computed once and cached, so accepting an empty one silently disarms the gate
    for every trial that follows.
    """


#: Probed in order. Real install paths first: `docker` on PATH is often a wrapper that
#: cannot run containers, and being on PATH is not evidence that it can.
RUNTIME_CANDIDATES: tuple[str, ...] = tuple(harness_config.default("runtime_candidates", "docker"))


def preferred_runtime() -> str:
    """The container CLI the operator prefers: `AA_BENCH_CONTAINER_RUNTIME`, else `[local.harness]
    container_runtime` of the project file under the operator's overlay; `""` when neither names
    one. A preference among `RUNTIME_CANDIDATES`, never an argv[0] of its own."""
    return os.environ.get(RUNTIME_ENV) or str(
        harness_config.value("container_runtime", "docker") or ""
    )


def find_container_runtime(explicit: str | None = None) -> str | None:
    """First candidate that actually answers `images`, or None.

    Probed by running it rather than by `which`: a name on PATH may be a shell wrapper
    no subprocess can use, and that reads as a working runtime. The environment names a
    *preference* and the value tried is always the matching literal, so nothing ambient
    ever becomes argv[0].
    """
    named = preferred_runtime()
    preferred = tuple(c for c in RUNTIME_CANDIDATES if c == named)
    seen: set[str] = set()
    for candidate in (explicit, *preferred, *RUNTIME_CANDIDATES):
        if not candidate:
            continue
        path = candidate if os.path.isabs(candidate) else shutil.which(candidate)
        if not path or path in seen:
            continue
        seen.add(path)
        try:
            probe = processes.run(
                [path, "images"],
                capture_output=True,
                text=True,
                timeout=120,
                stdin=subprocess.DEVNULL,
                check=False,
            )
        except OSError, subprocess.SubprocessError:
            continue
        if probe.returncode == 0:
            return path
    return None


@dataclass
class GateResult:
    """What the gate found. `ran` is required for any of it to mean anything.

    **``compiled`` here is NOT ``IntegrationReport.compiled``.** The name means two unrelated
    things in two namespaces:

    * **This field** is a two-state ``bool`` the *harness* computes for itself, from Maven's own output:
      surefire produced per-test results, or ``BUILD SUCCESS`` appeared in stdout (see ``_gate``). It is
      about a worktree this harness built, in a container this harness started, and the harness always
      knows the answer - hence no third state.
    * **``autonomous_agent/contracts.py::IntegrationReport.compiled``** is a *three-state self-report by the
      model* about the build it ran, with ``None`` meaning the model did not say. Nothing in that
      pipeline inspects a container to check it.

    * **``by_service[module]["compiled"]``** is the same harness-computed notion *per module*,
      read from Maven's Reactor Summary plus that module's surefire output - see the field below.

    Neither is evidence about the other: a model can self-report a failed build while this gate
    compiles the same tree with no regressions. The key is in recorded journals under
    the runs directory, which keep loading.
    """

    ran: bool = False
    compiled: bool = False
    tests_total: int = 0
    baseline_failures: int = 0
    current_failures: int = 0
    regressions: list[str] = field(default_factory=list)
    newly_passing: list[str] = field(default_factory=list)
    summary: str = ""
    #: Per module: ``{"built", "compiled", "tests", "failures", "regressions",
    #: "newly_passing"}`` for every module in ``modules`` and every module with surefire output.
    #: ``{}`` whenever no build happened (no runtime, no modules, timeout). ``compiled`` here is
    #: ``built == success``, or ``built == failure`` with surefire reports present - under
    #: ``-fae`` a module whose tests fail is FAILURE, and the corpus ships red.
    by_service: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Modules with surefire output the gate did **not** build in this invocation: reports left
    #: by an earlier run over the same tree. Named here, absent from `by_service`, never summed
    #: into the totals.
    stale_modules: list[str] = field(default_factory=list)
    #: The test cases in `stale_modules`' reports, summed - what the totals would inflate by.
    stale_reports_ignored: int = 0
    #: What `move_reports_aside` moved before Maven ran: `{"modules": n, "reports": k}` with k
    #: the `TEST-*.xml` files; `None` when the gate never ran Maven or a rename failed (then
    #: `findings` names the path and the reports that stayed are kept out of the totals as stale).
    moved_aside: dict[str, int] | None = None
    #: Non-fatal observations of the gate's own housekeeping, each one sentence; `[]` normally.
    findings: list[str] = field(default_factory=list)
    #: Modules that exist at the pin and that the arm's diff touches but neither this gate's
    #: test command nor the extra run reached: no ``by_service`` row, no Reactor Summary row -
    #: their tests are in no total and in no verdict. One the extra run ran has a ``by_service``
    #: row marked ``extra: true`` instead.
    not_run: list[str] = field(default_factory=list)
    #: ``NO_SPACE`` when the gate, or a row of it, failed for lack of disk space, else ``""``:
    #: infrastructure, not the arm's code - no regression is counted for what was not measured,
    #: the summary says so, and ``compiled`` stays false so the gate never reads clean. In
    #: ``as_dict`` only when set, so every other journal row keeps its shape.
    not_measured: str = ""
    #: The gated modules that did not compile and ran no test (``not_compiled_modules``): the
    #: reactor failed them and they left no surefire report. ``[]`` when every gated module
    #: compiled, and whenever no build happened.
    not_compiled: list[str] = field(default_factory=list)
    #: Whether every gated module compiled - ``not_compiled`` is empty. ``compiled`` says
    #: less: it stays true beside a ``not_compiled`` module that left no report at the baseline
    #: either. ``None`` until a Maven build was read (no runtime, a timeout, a full disk, the Node
    #: gate): ``not_compiled``, ``compiled_all`` and ``vanished_not_compiled`` are then absent
    #: from ``as_dict`` and the row keeps its shape.
    compiled_all: bool | None = None
    #: How many baseline-passing tests this run did not report whose test class lies in a
    #: ``not_compiled`` module of the arm's tree: in no comparison, so "0 regressions" says
    #: nothing about them. Named here and never added to ``regressions`` - this gate blames only a
    #: test failing now. ``vanished_not_compiled_ids`` names the first ``VANISHED_IDS_CAP`` in id
    #: order (in ``as_dict`` only when there is one).
    vanished_not_compiled: int = 0
    vanished_not_compiled_ids: list[str] = field(default_factory=list)
    #: How many ``not_compiled`` modules did not compile at the baseline either: the baseline's
    #: module record says ``failure`` with no report. ``None`` when the baseline has no such
    #: record (the Node gate, a cached baseline without one): absent from ``as_dict``.
    not_compiled_at_baseline: int | None = None
    #: The many-part gate only (``node_gate.suites_failed_totals``): how many
    #: suites the runner could not run over all rows, the rows that hold one, how many of them
    #: are the arm's by the gate's own evidence (a file the arm wrote or changed since the pin,
    #: or one whose tests passed at the baseline - ``compiled`` is then false) and how many
    #: failed to run at the baseline too. ``None`` on every other gate: the four keys are then
    #: absent from ``as_dict`` and the row keeps its shape.
    suites_failed_to_run: int | None = None
    suites_failed_to_run_rows: list[str] = field(default_factory=list)
    suites_failed_to_run_arm: int = 0
    suites_failed_to_run_baseline: int = 0
    #: The many-part gate only, from two changed repositories on (``node_gate.coverage_of``):
    #: ``{"changed", "verified", "unmeasured", "no_tests"}`` - how many
    #: changed repositories the totals speak for and the names of those they do not. ``None`` on
    #: every other gate: the key is then absent from ``as_dict`` and the row keeps its shape.
    coverage: dict[str, Any] | None = None

    @property
    def no_regressions(self) -> bool:
        """The pass condition: it ran, it compiled, and nothing regressed."""
        return self.ran and self.compiled and not self.regressions

    def as_dict(self) -> dict[str, Any]:
        out = {
            "ran": self.ran,
            "compiled": self.compiled,
            "tests_total": self.tests_total,
            "baseline_failures": self.baseline_failures,
            "current_failures": self.current_failures,
            "regressions": self.regressions,
            "newly_passing": self.newly_passing,
            "summary": self.summary,
            "no_regressions": self.no_regressions,
            "by_service": self.by_service,
            "stale_modules": list(self.stale_modules),
            "stale_reports_ignored": self.stale_reports_ignored,
            "moved_aside": dict(self.moved_aside) if self.moved_aside is not None else None,
            "findings": list(self.findings),
            "not_run": list(self.not_run),
        }
        if self.compiled_all is not None:
            out["not_compiled"] = list(self.not_compiled)
            out["compiled_all"] = self.compiled_all
            out["vanished_not_compiled"] = self.vanished_not_compiled
        if self.vanished_not_compiled_ids:
            out["vanished_not_compiled_ids"] = list(self.vanished_not_compiled_ids)
        if self.not_compiled_at_baseline is not None:
            out["not_compiled_at_baseline"] = self.not_compiled_at_baseline
        if self.suites_failed_to_run is not None:
            out["suites_failed_to_run"] = self.suites_failed_to_run
            out["suites_failed_to_run_rows"] = list(self.suites_failed_to_run_rows)
            out["suites_failed_to_run_arm"] = self.suites_failed_to_run_arm
            out["suites_failed_to_run_baseline"] = self.suites_failed_to_run_baseline
        if self.not_measured:
            out["not_measured"] = self.not_measured
        if self.coverage is not None:
            out["coverage"] = dict(self.coverage)
        return out


def _free_name(directory: Path, name: str) -> Path:
    """`directory/name`, or `directory/name.N` for the first N >= 1 that does not exist yet."""
    candidate = directory / name
    n = 1
    while candidate.exists():
        candidate = directory / f"{name}.{n}"
        n += 1
    return candidate


def move_reports_aside(worktree: Path) -> tuple[dict[str, int] | None, list[str]]:
    """Move every pre-existing surefire report directory out of the reader's way.

    Each ``<module>/target/surefire-reports`` under ``worktree`` - the glob :func:`parse_surefire_by_module`
    reads - is renamed to ``<module>/target/surefire-reports.pre-gate`` (:data:`PRE_GATE_REPORTS`), every
    module alike, the ones the gate is about to build included: their reports are an earlier run's,
    never this invocation's. When the destination already exists
    (a second gate over the same tree) the entries are moved into it one by one and a name that is
    already taken gets a ``.N`` suffix; nothing is overwritten and nothing is deleted.

    Returns ``({"modules": n, "reports": k}, [])`` - ``k`` counting the ``TEST-*.xml`` files moved - or,
    on the first :class:`OSError`, ``(None, [<one sentence naming the path>])``: the count would be
    partial and therefore wrong, so it is withheld, and the gate goes on - :func:`partition_by_built`
    still keeps whatever stayed behind out of the totals. Never raises.

    Moved rather than deleted: the files hold the timings of the runs that wrote them.
    """
    modules = 0
    reports = 0
    current: Path | None = None
    try:
        for source in sorted(worktree.glob("*/target/surefire-reports")):
            if not source.is_dir():
                continue
            current = source
            reports += sum(1 for _ in source.glob("TEST-*.xml"))
            destination = source.with_name(PRE_GATE_REPORTS)
            if destination.exists():
                for entry in sorted(source.iterdir()):
                    entry.rename(_free_name(destination, entry.name))
                source.rmdir()
            else:
                source.rename(destination)
            modules += 1
    except OSError as exc:
        where = current.relative_to(worktree).as_posix() if current is not None else str(worktree)
        return None, [f"surefire reports in {where} could not be moved aside: {exc}"]
    return {"modules": modules, "reports": reports}, []


def parse_surefire_by_module(worktree: Path) -> dict[str, dict[str, str]]:
    """Read surefire XML into ``{module: {"Class#method": "pass"|"fail"}}``.

    The module is the first path component of the report (``<module>/target/surefire-reports``),
    which is also the directory name ``run_gate`` is given. A module gets an entry as soon as one
    of its reports parses, even with no test cases in it: the presence of surefire output is what
    tells a ``FAILURE`` row that compiled from one that did not.

    XML rather than stdout scraping: the reports are machine-readable and give per-test
    outcomes, which is exactly what a differential gate needs.
    """
    # defusedxml: the reports are files on disk, so entity expansion is reachable.
    import defusedxml.ElementTree as ET
    from defusedxml.common import DefusedXmlException

    by_module: dict[str, dict[str, str]] = {}
    for report in sorted(worktree.glob("*/target/surefire-reports/TEST-*.xml")):
        try:
            root = ET.parse(report).getroot()
        # A refused DTD is as skippable as a truncated file: one bad report must not
        # fail the gate.
        except ET.ParseError, DefusedXmlException:
            continue
        outcomes = by_module.setdefault(report.relative_to(worktree).parts[0], {})
        for case in root.iter("testcase"):
            name = f"{case.get('classname')}#{case.get('name')}"
            bad = any(case.find(tag) is not None for tag in ("failure", "error"))
            outcomes[name] = "fail" if bad else "pass"
    return by_module


def partition_by_built(
    by_module: Mapping[str, dict[str, str]], built: Mapping[str, str]
) -> tuple[dict[str, dict[str, str]], list[str], int]:
    """Split surefire output into what this gate built and what an earlier run left behind.

    ``(counted, stale_modules, stale_cases)``: a module's reports count when ``built[module]`` is
    :data:`BUILT_SUCCESS` or :data:`BUILT_FAILURE` - the Reactor Summary said Maven built it in this
    invocation. Every other module with reports (``unknown``, ``skipped``, or absent from ``built``) is
    stale: its reports describe the tree *before* this gate ran, and reading them would inflate the
    totals.

    Pure - it reads no filesystem - so a recorded run can be re-classified from the files it kept
    (``wt-<arm>-<n>/*/target/surefire-reports`` plus the journal's ``by_service[*].built``). The reactor
    verdict, not the report's mtime, is the rule: a tree copied without metadata
    (``abx_harness._copy_tree_without_metadata``) makes every report fresh by mtime.
    """
    counted: dict[str, dict[str, str]] = {}
    stale: list[str] = []
    ignored = 0
    for module in sorted(by_module):
        if built.get(module) in (BUILT_SUCCESS, BUILT_FAILURE):
            counted[module] = by_module[module]
        else:
            stale.append(module)
            ignored += len(by_module[module])
    return counted, stale, ignored


def parse_surefire(worktree: Path) -> dict[str, str]:
    """Read surefire XML into ``{"Class#method": "pass"|"fail"}`` - the flat view.

    The union over :func:`parse_surefire_by_module`; the top-level ``regressions``,
    ``newly_passing`` and ``tests_total`` are computed from this.
    """
    outcomes: dict[str, str] = {}
    for module_outcomes in parse_surefire_by_module(worktree).values():
        outcomes.update(module_outcomes)
    return outcomes


def parse_reactor_summary(stdout: str) -> dict[str, str]:
    """Maven's Reactor Summary as ``{label: BUILT_SUCCESS | BUILT_FAILURE | BUILT_SKIPPED}``.

    The label is what Maven printed - ``<name> <version>`` - so callers match through
    :func:`reactor_status` rather than by equality. Dividers, ``BUILD FAILURE`` and every other
    line are not rows and are ignored.
    """
    summary: dict[str, str] = {}
    for line in stdout.splitlines():
        m = _REACTOR_ROW.match(line.rstrip())
        if m:
            summary[m.group("label")] = _REACTOR_STATUS[m.group("status")]
    return summary


def reactor_status(name: str, summary: dict[str, str]) -> str:
    """The row for ``name``: a label equal to it or starting with ``name + " "``.

    The space is load-bearing: ``ts-order-service`` must not match ``ts-order-other-service 1.0``,
    and a bare prefix must not match anything. No row is :data:`BUILT_UNKNOWN`, never a guess.
    """
    for label, status in summary.items():
        if label == name or label.startswith(name + " "):
            return status
    return BUILT_UNKNOWN


def _local(tag: str) -> str:
    """An element's local name, with the ``{namespace}`` prefix ElementTree attaches removed."""
    return tag.rsplit("}", 1)[-1]


def _own_child_text(root: Any, tag: str) -> str | None:
    """Text of ``root``'s *direct* child ``tag``, or None. Never descends into ``<parent>``."""
    for child in root:
        if _local(child.tag) == tag and child.text and child.text.strip():
            return str(child.text.strip())
    return None


def module_reactor_names(worktree: Path, modules: tuple[str, ...]) -> dict[str, str]:
    """Map each module directory to the name the Reactor Summary prints for it.

    That is the module ``pom.xml``'s own ``<name>``, else its own ``<artifactId>`` - the direct
    child of ``<project>``, **not** the one under ``<parent>``: ``ts-common/pom.xml`` at the pin
    declares no ``<name>`` and its first ``<artifactId>`` in file order is the parent's
    (``ts-service``) - else the directory name. A missing or unparseable pom maps to the
    directory name; a ``<name>`` carrying an unresolved ``${property}`` is skipped for the
    artifactId, because Maven prints the resolved value and this parser cannot. Namespace-aware:
    the poms declare ``http://maven.apache.org/POM/4.0.0`` as their default namespace.
    """
    # defusedxml, as for the surefire reports: the poms are files on disk.
    import defusedxml.ElementTree as ET
    from defusedxml.common import DefusedXmlException

    names: dict[str, str] = {}
    for module in modules:
        names[module] = module
        pom = worktree / module / "pom.xml"
        try:
            root = ET.parse(pom).getroot()
        except OSError, ET.ParseError, DefusedXmlException:
            continue
        name = _own_child_text(root, "name")
        if name and "${" not in name:
            names[module] = name
            continue
        artifact = _own_child_text(root, "artifactId")
        if artifact:
            names[module] = artifact
    return names


def reactor_modules(pom_text: str) -> tuple[str, ...]:
    """The ``<modules><module>`` entries of a root ``pom.xml``, in file order:
    the project's own list, never a profile's. ``()`` for text that does not parse or lists none."""
    import defusedxml.ElementTree as ET
    from defusedxml.common import DefusedXmlException

    try:
        root = ET.fromstring(pom_text)
    except ET.ParseError, DefusedXmlException, ValueError:
        return ()
    listed: list[str] = []
    for child in root:
        if _local(child.tag) != "modules":
            continue
        for module in child:
            if _local(module.tag) == "module" and module.text and module.text.strip():
                listed.append(module.text.strip().rstrip("/"))
    return tuple(listed)


def reference_reactor_modules(worktree: Path, sha: str) -> tuple[str, ...] | None:
    """``reactor_modules`` of the root ``pom.xml`` at commit ``sha`` of the repository ``worktree`` is
    a checkout of - the reference an arm's tree is compared with. ``None`` when git cannot
    show it (not a checkout, an unknown commit): the caller then names no module as added."""
    try:
        shown = subprocess.run(
            ["git", "-C", str(worktree), "show", f"{sha}:pom.xml"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except OSError, subprocess.SubprocessError:
        return None
    if shown.returncode != 0:
        return None
    return reactor_modules(shown.stdout)


def added_modules(worktree: Path, reference: Collection[str] | None) -> tuple[str, ...]:
    """The modules an arm added: listed in the root ``pom.xml`` of ``worktree``,
    with a ``pom.xml`` of their own on disk, and absent from ``reference`` (the pin's list).

    They join the gate so tests an arm wrote in a new module count and can fail. Only a module
    the reactor lists qualifies - ``-pl`` refuses a directory
    the root pom does not name, and that refusal would fail the whole gate. ``()`` without a
    reference: the gate never guesses a module into its totals.
    """
    if reference is None:
        return ()
    try:
        listed = reactor_modules((worktree / "pom.xml").read_text(encoding="utf-8"))
    except OSError, UnicodeDecodeError:
        return ()
    known = set(reference)
    return tuple(
        module
        for module in listed
        if module not in known and (worktree / module / "pom.xml").is_file()
    )


#: ``diff --git a/<old> b/<new>``: the paths a unified diff names.
_PATCH_PATHS = re.compile(r"^diff --git a/(\S+) b/(\S+)$", re.MULTILINE)


def touched_reference_modules(
    reference: Collection[str] | None, patch_text: str
) -> tuple[str, ...]:
    """The modules of ``reference`` (the pin's reactor list) holding a path the diff
    ``patch_text`` names, in the reference's order. A module an arm created
    is not in the reference - that is ``added_modules``. ``()`` without a reference."""
    if reference is None:
        return ()
    paths = {path for found in _PATCH_PATHS.finditer(patch_text or "") for path in found.groups()}
    return tuple(
        module
        for module in dict.fromkeys(reference)
        if any(path.startswith(module + "/") for path in paths)
    )


def changed_outside_modules(reference: Collection[str] | None, patch_text: str) -> tuple[str, ...]:
    """What the diff ``patch_text`` changes outside every module of ``reference``: the first path
    component of each such path (the file name for a file at the root), sorted, each once. With no
    reference every changed path is outside."""
    modules = tuple(dict.fromkeys(reference or ()))
    paths = {path for found in _PATCH_PATHS.finditer(patch_text or "") for path in found.groups()}
    outside = {
        path.split("/", 1)[0]
        for path in paths
        if not any(path.startswith(module + "/") for module in modules)
    }
    return tuple(sorted(outside))


def _gate_limits() -> list[str]:
    """The gate containers' limits from the environment (`gate_slots.gate_container_limits`);
    `[]` for a value the launch would have refused - a gate never fails on a setting."""
    try:
        return gate_container_limits(os.environ)
    except ValueError:
        return []


def _mvn(
    worktree: Path, modules: tuple[str, ...], m2: Path, timeout_s: int, runtime: str
) -> subprocess.CompletedProcess[str]:
    m2.mkdir(parents=True, exist_ok=True)
    if runtime == LOCAL_RUNTIME:
        # The process user, `MAVEN_OPTS` inherited, the worktree as cwd; the same flags the
        # container gets, plus the repository the container reads through its `/root/.m2` mount.
        cmd = [
            "mvn",
            "-B",
            "-fae",
            f"-Dmaven.repo.local={m2}",
            "-pl",
            ",".join(modules),
            "-am",
            "test",
        ]
        return processes.run(
            cmd, cwd=worktree, capture_output=True, text=True, timeout=timeout_s, check=False
        )
    cmd = [
        runtime,
        "run",
        "--rm",
        # `--cpus` / `--memory` when the operator set `AA_GATE_CPUS` / `AA_GATE_MEMORY`;
        # nothing when unset.
        *_gate_limits(),
        "-v",
        f"{worktree}:/ws",
        "-v",
        f"{m2}:/root/.m2",
        "-w",
        "/ws",
        MAVEN_IMAGE,
        # -fae (fail at end) so one failing module does not mask results in the others.
        "mvn",
        "-B",
        "-fae",
        "-pl",
        ",".join(modules),
        "-am",
        "test",
    ]
    # cmd[0] is what find_container_runtime returned, so it has already executed
    # successfully, from the same literal set.
    return processes.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)


def restore_ownership(
    path: Path,
    runtime: str | None,
    *,
    image: str = MAVEN_IMAGE,
    uid: int | None = None,
    gid: int | None = None,
    timeout_s: int = 600,
) -> str:
    """Hand a tree the containers wrote into back to the host user. **Never raises.**

    `_mvn` runs as the image's user - root - with the trial's worktree bind-mounted at `/ws`, so
    every `target/` it writes is root-owned on the host, and `rmtree` fails on it; arm X's build
    container does the same to the same tree before the gate. A kept worktree has
    to be the operator's to read and delete, so this runs one more throwaway container on the same
    image and `chown`s the tree to the host uid:gid. Not `--user` on the gate itself: Maven as a
    non-root container user needs `/root/.m2` remapped and the existing root-owned cache would
    break it. Returns `restored`, `skipped: no
    runtime`, `skipped: local runner` (`LOCAL_RUNTIME` ran Maven as this process, so nothing
    is root-owned and no process runs) or `failed: <why>` - a verdict the trial records, never an
    exception that loses it.
    """
    if not runtime:
        return "skipped: no runtime"
    if runtime == LOCAL_RUNTIME:
        return "skipped: local runner"
    uid = os.getuid() if uid is None else uid
    gid = os.getgid() if gid is None else gid
    cmd = [runtime, "run", "--rm", "-v", f"{path}:/ws", image, "chown", "-R", f"{uid}:{gid}", "/ws"]
    try:
        proc = processes.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except Exception as exc:  # noqa: BLE001 - see the docstring
        return f"failed: {type(exc).__name__}: {exc}"
    if proc.returncode != 0:
        why = (proc.stderr or "").strip()[-300:] or f"exit {proc.returncode}"
        return f"failed: {why}"
    return "restored"


#: The gate repository's residue: a corpus module someone `mvn install`ed into the shared
#: repository. The gate's
#: `.m2` must hold dependencies only - the gate and Lorekeeper's `ab.py` both mount it, so a stale
#: module there is resolved by every later build in both. A file named `ts-*.jar` anywhere, and the
#: directories `org/services/` and `fdse/microservice/` (the corpus's two group ids) wherever they
#: sit, are residue; `org/springframework/...` and every other dependency are never touched. The arms'
#: read-only snapshot (`aa-arm-cache-baseline/m2`) carries the corpus modules by construction and is
#: not a gate repository - nothing here is ever pointed at it.
RESIDUE_JAR_GLOB = "ts-*.jar"
RESIDUE_DIRS: tuple[str, ...] = ("org/services", "fdse/microservice")


@dataclass(frozen=True)
class SweepReport:
    """What `sweep_m2_residue` did: the paths it removed (absolute, as found) and, per path it could
    not remove, one `<relative path>: <error>` line. A failure is collected, never raised - the sweep
    runs before a baseline whose only alternative is the stale module, so a half-swept repository with
    a warning beats a refused run."""

    removed: list[Path] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


def _is_residue_dir(relative: str) -> bool:
    return any(relative == name or relative.endswith("/" + name) for name in RESIDUE_DIRS)


def find_m2_residue(repository: Path) -> list[Path]:
    """Every residue path under `repository`, sorted: a directory whose relative path ends with one
    of `RESIDUE_DIRS` (as one path - nothing below it is listed, and nothing below it is walked), and
    every other file matching `RESIDUE_JAR_GLOB`. `[]` for an absent repository."""
    if not repository.is_dir():
        return []
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(repository):
        here = Path(dirpath)
        kept: list[str] = []
        for name in sorted(dirnames):
            relative = (here / name).relative_to(repository).as_posix()
            if _is_residue_dir(relative):
                found.append(here / name)
            else:
                kept.append(name)
        dirnames[:] = kept
        found.extend(here / name for name in filenames if fnmatch.fnmatch(name, RESIDUE_JAR_GLOB))
    return sorted(found)


def sweep_m2_residue(repository: Path) -> SweepReport:
    """Remove what `find_m2_residue` finds - directories with `shutil.rmtree`, files with `unlink` -
    and report it. Never raises: a path that cannot be removed is one `failed` line."""
    report = SweepReport()
    for path in find_m2_residue(repository):
        try:
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink()
        except OSError as exc:
            report.failed.append(f"{path.relative_to(repository).as_posix()}: {exc}")
        else:
            report.removed.append(path)
    return report


def baseline_key(sha: str, modules: tuple[str, ...], overlay: BuildOverlay | None = None) -> str:
    """The cache key of one baseline: `sha256("<sha>:<modules>")`, or `sha256("<sha>:<modules>:<overlay id>")`
    with an overlay.

    Pure: computed without a Maven run. The overlay id is *appended* rather
    than folded in unconditionally, so the key without an overlay is the plain formula: a baseline
    cached without an overlay still resolves, and a baseline of the
    untouched Java 8 tree is never diffed against a trial built under the `java21` overlay - the
    overlay moves Lombok, Byte Buddy and jacoco, so the two trees' outcomes are not one population.
    """
    text = f"{sha}:{','.join(sorted(modules))}"
    if overlay is not None:
        text = f"{text}:{overlay.id}"
    return hashlib.sha256(text.encode()).hexdigest()[:16]


#: The version of the baseline's module record.
BASELINE_MODULES_VERSION = 1
#: ``baseline_built`` of a module the baseline's record does not hold: it was not at the baseline.
BASELINE_ABSENT = "absent"


def baseline_modules_path(cache_dir: Path, key: str) -> Path:
    """Where a baseline's module record is kept: ``baseline-<key>.modules``
    beside ``baseline-<key>.json``. A file of its own, and not one more key in the id map: every
    reader of the map - this harness and every image deployed against the same shared
    directory - takes the whole file as ``{id: outcome}`` and counts its values. The name does
    not end in ``.json`` so a ``baseline-*.json``
    listing still names maps only."""
    return cache_dir / f"baseline-{key}.modules"


def module_record(
    by_module: Mapping[str, Mapping[str, str]], built_statuses: Mapping[str, str]
) -> dict[str, Any]:
    """The module record of one baseline build, pure: ``modules`` - for every module
    with a reactor verdict or a report, ``built`` (``success | failure | skipped | unknown``,
    what ``reactor_status`` gives) and ``report`` (whether it left surefire output) - and
    ``tests`` - each id's module, the one whose outcome the flat map keeps (the last in module
    order, as ``parse_surefire`` merges them)."""
    tests: dict[str, str] = {}
    for module in by_module:
        tests.update(dict.fromkeys(by_module[module], module))
    names = sorted({*built_statuses, *by_module})
    return {
        "version": BASELINE_MODULES_VERSION,
        "modules": {
            name: {"built": built_statuses.get(name, BUILT_UNKNOWN), "report": name in by_module}
            for name in names
        },
        "tests": tests,
    }


def baseline_modules(
    cache_dir: Path, sha: str, modules: tuple[str, ...], *, overlay: BuildOverlay | None = None
) -> dict[str, Any] | None:
    """The module record of the baseline ``baseline_outcomes`` caches under the same key, or
    ``None``: a cached baseline without one is **not** recomputed for it (a
    baseline build takes minutes per run) - the gate then places ids by the arm's tree. A record
    that does not parse or is not ``{"modules": {...}, "tests": {...}}`` reads
    as none."""
    path = baseline_modules_path(cache_dir, baseline_key(sha, modules, overlay))
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    if (
        not isinstance(loaded, dict)
        or not isinstance(loaded.get("modules"), dict)
        or not isinstance(loaded.get("tests"), dict)
    ):
        return None
    return loaded


def missing_module_record_line(
    cache_dir: Path, sha: str, modules: tuple[str, ...], *, overlay: BuildOverlay | None = None
) -> str:
    """The launch line for a cached baseline that has no module record:
    ``baseline-<key>.json`` is there and ``baseline-<key>.modules`` is not or does not parse, and
    the baseline is not recomputed for it. The gate then places ids and
    names modules that did not compile by walking the arm's tree. ``""`` when the record is
    there, and when no baseline is
    cached under the key (the one about to be computed writes its record)."""
    key = baseline_key(sha, modules, overlay)
    if not (cache_dir / f"baseline-{key}.json").is_file():
        return ""
    if baseline_modules(cache_dir, sha, modules, overlay=overlay) is not None:
        return ""
    return f"gate baseline: no module record for {key} - the gate falls back to the tree walk"


def baseline_outcomes(
    corpus_root: Path,
    sha: str,
    modules: tuple[str, ...],
    m2: Path,
    cache_dir: Path,
    runtime: str,
    timeout_s: int = DEFAULT_MAVEN_TIMEOUT_S,
    *,
    overlay: BuildOverlay | None = None,
) -> dict[str, str]:
    """Test outcomes for these modules on **untouched** code at the pinned SHA.

    Cached on `(sha, modules, overlay.id)` (`baseline_key`): computing it takes minutes and it only
    changes when the pin, the module set or the build overlay does. Without the cache every trial
    would pay for it twice. `overlay` is applied to the baseline worktree the
    way `make_worktree` applies it to every trial's, so the reference and the trials are built from
    identical trees; the harness passes `JAVA21_OVERLAY`, and `None` gives the key without an overlay.

    A baseline computed here also writes its module record
    (`baseline_modules_path`, read by `baseline_modules`); a map already cached is returned as
    it is - never recomputed for the record.
    """
    from autonomous_agent.harness.corpus import make_worktree, remove_worktree

    key = baseline_key(sha, modules, overlay)
    cache = cache_dir / f"baseline-{key}.json"
    if cache.exists():
        return dict(json.loads(cache.read_text(encoding="utf-8")))

    # Absolute, always: `_mvn` interpolates this into a `-v <path>:/ws` bind mount, and a
    # container runtime given a relative path does not mount the tree at all: the build then
    # fails with `Could not find the selected project in the reactor` and the empty parse
    # would be cached as a valid baseline.
    wt = (cache_dir / f"baseline-wt-{key}").resolve()
    make_worktree(corpus_root, wt, sha, overlay=overlay)
    try:
        proc = _mvn(wt, modules, m2, timeout_s, runtime)
        outcomes = parse_surefire(wt)
        # Which module each id ran in and what the reactor said of each module, read while
        # the tree is still there.
        reports = parse_surefire_by_module(wt)
        record = module_record(reports, _built_statuses(wt, modules, reports, proc.stdout or ""))
    finally:
        remove_worktree(corpus_root, wt)

    # A baseline of zero tests is refused rather than cached. It is not a neutral value: every
    # later gate diffs against it, finds no regressions, and reports clean - so a build that
    # never ran would read exactly like a build that passed, for every trial of every task
    # sharing this module set. `run_gate` already treats an empty *current* parse as a compile
    # failure; this is the same rule applied to the reference side, where it is load-bearing
    # for longer because the result is cached on disk across runs.
    if not outcomes:
        raise BaselineUnusable(
            f"the baseline build for {', '.join(modules) or '(no modules)'} produced no surefire "
            f"reports, so there is nothing to diff against and the gate would report every "
            f"later trial as clean. mvn exited {proc.returncode}. Nothing was cached.\n\n"
            f"{(proc.stdout or '')[-2000:]}"
        )

    cache.parent.mkdir(parents=True, exist_ok=True)
    # The module record first, so a cached map always has its record.
    baseline_modules_path(cache_dir, key).write_text(
        json.dumps(record, indent=2, sort_keys=True), encoding="utf-8"
    )
    cache.write_text(json.dumps(outcomes, indent=2, sort_keys=True), encoding="utf-8")
    return outcomes


def _regressions(current: dict[str, str], baseline: dict[str, str]) -> list[str]:
    """Tests failing now that passed at the baseline - the only thing the gate blames on an arm."""
    return sorted(
        name
        for name, outcome in current.items()
        if outcome == "fail" and baseline.get(name) == "pass"
    )


def _newly_passing(current: dict[str, str], baseline: dict[str, str]) -> list[str]:
    return sorted(
        name
        for name, outcome in current.items()
        if outcome == "pass" and baseline.get(name) == "fail"
    )


def _built_statuses(
    worktree: Path, modules: tuple[str, ...], by_module: Mapping[str, Any], stdout: str
) -> dict[str, str]:
    """``module -> built`` for every declared module and every module with surefire output: the
    Reactor Summary's row through the module's own reactor name, or ``unknown``."""
    summary = parse_reactor_summary(stdout)
    ordered = (*modules, *sorted(m for m in by_module if m not in modules))
    names = module_reactor_names(worktree, ordered)
    return {module: reactor_status(names[module], summary) for module in ordered}


def _by_service(
    modules: tuple[str, ...],
    by_module: Mapping[str, dict[str, str]],
    built_statuses: Mapping[str, str],
    baseline: dict[str, str],
) -> dict[str, dict[str, Any]]:
    """The gate per module: Maven's verdict from the Reactor Summary, the tests from surefire.

    Covers every module in ``modules`` (in that order) and then every other module the gate **built**
    that has surefire output (``-am`` builds upstream modules the task did not name), sorted. ``built``
    is what the summary says or ``unknown``; ``compiled`` is ``success``, or ``failure`` with surefire
    reports present - a FAILURE row *without* reports is a compile failure, one *with* them is
    a module that built and has red tests, which the differential fields then attribute.
    ``by_module`` is the **counted** partition (:func:`partition_by_built`): a module whose
    reports are stale has no row here - it is in ``GateResult.stale_modules`` - while a declared module
    with no reactor row keeps its ``unknown`` row.
    """
    ordered = (*modules, *sorted(m for m in by_module if m not in modules))
    verdict: dict[str, dict[str, Any]] = {}
    for module in ordered:
        built = built_statuses.get(module, BUILT_UNKNOWN)
        tests = by_module.get(module, {})
        verdict[module] = {
            "built": built,
            "compiled": built == BUILT_SUCCESS or (built == BUILT_FAILURE and module in by_module),
            "tests": len(tests),
            "failures": sum(1 for o in tests.values() if o == "fail"),
            "regressions": _regressions(tests, baseline),
            "newly_passing": _newly_passing(tests, baseline),
        }
    return verdict


#: The key marking a ``by_service`` row of a module run without a baseline.
EXTRA_KEY = "extra"


def _extra_rows(
    worktree: Path, modules: tuple[str, ...], m2: Path, timeout_s: int, runtime: str
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """Run the tests of ``modules`` - touched pin modules the gate's test command did not reach -
    in one more Maven invocation and return their ``by_service`` rows, plus
    a finding when that invocation could not finish. **Never raises**: the gate's own verdict is
    made before this runs and must not be lost to it.

    A row is ``{"built", "compiled", "tests", "failures", "regressions": [], "newly_passing": [],
    "extra": true, "failing": [ids], "passing": [ids]}``. No baseline is asked for - one per
    module outside the test command would cost a build per arm - so nothing in it can regress or
    read newly passing; what failed and what passed is listed instead, which is what lets a repair
    declared there be observed (``test_repairs.reconcile``). A module gets a row when the
    invocation's Reactor Summary says it was built or it left surefire output (the reports that
    were in the tree before the gate were moved aside); one it did not reach has none and
    stays ``not_run``.
    """
    try:
        proc = _mvn(worktree, modules, m2, timeout_s, runtime)
    except subprocess.TimeoutExpired:
        return {}, (
            f"extra run of {', '.join(modules)} timed out after {timeout_s}s - "
            f"the modules stay not run"
        )
    except Exception as exc:  # noqa: BLE001 - see the docstring
        return {}, (
            f"extra run of {', '.join(modules)} failed: {type(exc).__name__}: {exc} - "
            f"the modules stay not run"
        )
    reports = parse_surefire_by_module(worktree)
    statuses = _built_statuses(worktree, modules, {}, proc.stdout or "")
    rows: dict[str, dict[str, Any]] = {}
    for module in modules:
        built = statuses.get(module, BUILT_UNKNOWN)
        if module not in reports and built not in (BUILT_SUCCESS, BUILT_FAILURE):
            continue
        tests = reports.get(module, {})
        failing = sorted(name for name, outcome in tests.items() if outcome == "fail")
        rows[module] = {
            "built": built,
            "compiled": built == BUILT_SUCCESS or module in reports,
            "tests": len(tests),
            "failures": len(failing),
            "regressions": [],
            "newly_passing": [],
            EXTRA_KEY: True,
            "failing": failing,
            "passing": sorted(name for name, outcome in tests.items() if outcome == "pass"),
        }
    return rows, None


#: How many ``vanished_not_compiled`` ids the gate names; the count is whole.
VANISHED_IDS_CAP = 20
#: The directories under ``<module>/src/test`` whose files are test classes, by language.
_TEST_SOURCE_SUFFIXES = (".java", ".kt", ".groovy", ".scala")


def not_compiled_modules(by_service: Mapping[str, Mapping[str, Any]]) -> tuple[list[str], int]:
    """``(the gated modules that did not compile and ran no test, how many modules were gated)``
    from a gate's rows alone - pure, so a recorded row can be re-read.

    Gated is every row but an ``extra`` one (run after the verdict, outside it). A module
    did not compile when the reactor says ``failure`` and it left no surefire report - the row's
    ``compiled: false`` with no test (``_by_service``). A ``skipped`` or ``unknown`` row was not
    built at all and is not named: nothing says its code does not compile.
    """
    gated = {name: row for name, row in by_service.items() if not row.get(EXTRA_KEY)}
    named = [
        name
        for name, row in gated.items()
        if row.get("built") == BUILT_FAILURE and not row.get("compiled") and not row.get("tests")
    ]
    return named, len(gated)


def module_test_classes(worktree: Path, module: str) -> set[str]:
    """The fully qualified names of the test classes a module's tree holds: every source file
    under ``<module>/src/test/<language>/``, its path below the language directory with dots."""
    root = worktree / module / "src" / "test"
    names: set[str] = set()
    for path in root.rglob("*") if root.is_dir() else ():
        parts = path.relative_to(root).parts
        if path.suffix in _TEST_SOURCE_SUFFIXES and len(parts) > 1 and path.is_file():
            names.add(".".join((*parts[1:-1], path.stem)))
    return names


def _record_not_compiled(
    g: GateResult,
    worktree: Path,
    current: Mapping[str, str],
    baseline: Mapping[str, str],
    baseline_modules: Mapping[str, Any] | None = None,
) -> bool:
    """Fill ``not_compiled``, ``vanished_not_compiled`` (+ ``_ids``) and, on each such row,
    ``baseline_tests`` and ``vanished_not_compiled``. Returns whether one of those
    modules is the arm's doing by the gate's own evidence: it ran tests at the baseline (an id
    of the baseline belongs to a test class of its tree) or it is a module the arm added.

    A baseline id is placed by its class (``pkg.Class#method``, a nested ``$Inner`` under its
    outer class) in the module whose ``src/test`` holds that class; an id the run did report (the
    same class name in a module that compiled) is not vanished.

    With the baseline's module record (``baseline_modules``) an id is
    placed by the module it ran in at the baseline - no tree walk, so a class the arm moved or
    deleted is attributed and a recorded row can be recounted - and each such row says
    ``baseline_built`` (``success | failure | skipped | unknown``, ``BASELINE_ABSENT`` for a
    module the record does not hold) and ``baseline_report``; ``not_compiled_at_baseline`` counts
    those that did not compile at the baseline either (``failure`` without a report). The
    returned evidence is the same rule. Without the record: the tree walk, and none of the keys.
    """
    g.not_compiled, _ = not_compiled_modules(g.by_service)
    vanished: list[str] = []
    evidence = False
    placed = baseline_modules.get("tests") if baseline_modules is not None else None
    known = baseline_modules.get("modules") if baseline_modules is not None else None
    if isinstance(placed, Mapping) and isinstance(known, Mapping):
        g.not_compiled_at_baseline = 0
    else:
        placed = known = None
    for module in g.not_compiled:
        row = g.by_service[module]
        if placed is not None and known is not None:
            held = [name for name in baseline if name not in current and placed.get(name) == module]
            status = known.get(module)
            status = status if isinstance(status, Mapping) else {}
            row["baseline_built"] = str(status.get("built") or BASELINE_ABSENT)
            row["baseline_report"] = bool(status.get("report"))
            if row["baseline_built"] == BUILT_FAILURE and not row["baseline_report"]:
                g.not_compiled_at_baseline = (g.not_compiled_at_baseline or 0) + 1
        else:
            classes = module_test_classes(worktree, module)
            held = [
                name
                for name in baseline
                if name not in current and name.split("#", 1)[0].split("$", 1)[0] in classes
            ]
        gone = [name for name in held if baseline[name] == "pass"]
        row["baseline_tests"] = len(held)
        row["vanished_not_compiled"] = len(gone)
        vanished.extend(gone)
        evidence = evidence or bool(held) or bool(row.get("added"))
    ordered = sorted(set(vanished))
    g.vanished_not_compiled = len(ordered)
    g.vanished_not_compiled_ids = ordered[:VANISHED_IDS_CAP]
    return evidence


def run_gate(
    worktree: Path,
    modules: tuple[str, ...],
    m2: Path,
    timeout_s: int,
    baseline: dict[str, str],
    runtime: str | None,
    *,
    added: tuple[str, ...] = (),
    touched: tuple[str, ...] = (),
    baseline_modules: Mapping[str, Any] | None = None,
) -> GateResult:
    """Differential `mvn test`: flag only tests that regressed against the baseline.

    ``touched`` are the pin's modules the arm's diff touches
    (``touched_reference_modules``). Those the test command did not reach - no ``by_service`` row
    and no Reactor Summary row - are run in a second invocation once the gate compiled
    (``_extra_rows``): each one that ran is a ``by_service`` row marked ``extra: true``
    with its ``failing`` and ``passing`` ids, no baseline, so no regression and no newly passing
    test, and the summary ends ``; <k> extra``. Those it did not reach either (or all of them when
    the gate did not compile or that invocation could not finish - a finding says so) are recorded
    as ``not_run`` and the summary ends ``; <k> not run``. Neither joins ``-pl``, the totals,
    ``compiled`` or the verdict.

    ``added`` are the modules the arm created (``added_modules``): they join
    the ``-pl`` list after ``modules`` and their ``by_service`` rows carry ``added: true``. Their
    tests and failures count in the totals; the baseline holds none of their ids, so nothing in
    them can regress; the summary ends ``; <k> added``.

    The gated modules that did not compile and ran no test are named
    (``not_compiled``, ``compiled_all``; the summary says ``; <k> of <n> modules did not compile``
    and, when baseline-passing tests of theirs were therefore in no comparison, ``; <v>
    baseline-passing tests not run there`` - ``vanished_not_compiled``, never ``regressions``).
    ``compiled`` is false - the gate does not read clean - when such a module ran tests at the
    baseline or is one the arm added (``_record_not_compiled``); one that left no report at the
    baseline either is named and leaves ``compiled`` as it was.

    ``baseline_modules`` is the baseline's module record
    (``baseline_modules``; ``None`` for a cached baseline without one). With it the vanished ids
    are counted from the baseline's own module map, each not-compiled row says
    ``baseline_built`` / ``baseline_report``, ``not_compiled_at_baseline`` is set and the clause
    reads ``; <k> of <n> modules did not compile (<j> of them at the baseline too)``.
    ``compiled`` follows the same rule.
    """
    g = GateResult(baseline_failures=sum(1 for o in baseline.values() if o == "fail"))
    if not runtime:
        g.summary = "no container runtime - validation gate skipped"
        return g
    if not modules:
        g.summary = "task declares no modules - nothing to build"
        return g

    # Whatever surefire output the tree carries now is not this gate's, so it is moved to
    # `surefire-reports.pre-gate` first and the reader below sees only what Maven writes next.
    g.moved_aside, g.findings = move_reports_aside(worktree)
    declared = modules
    modules = (*modules, *(m for m in added if m not in modules))
    try:
        proc = _mvn(worktree, modules, m2, timeout_s, runtime)
    except subprocess.TimeoutExpired:
        # `ran` is true and `compiled` false, so no_regressions stays false: a timeout
        # is an unknown outcome, not a clean one.
        g.ran = True
        g.summary = f"mvn timed out after {timeout_s}s"
        return g

    g.ran = True
    if "BUILD SUCCESS" not in proc.stdout and out_of_space(proc.stdout):
        # The build ended on a full disk. Whatever reports it left are a
        # fraction of the run, so comparing them would count every missing test as a regression:
        # the gate is not measured - `compiled` false, no regression, and the summary says why.
        g.not_measured = NO_SPACE
        g.summary = (
            "gate not measured for lack of space: the build output names a no-space error "
            "(infrastructure, not the arm's code; 0 regressions counted)"
        )
        return g
    # Only the modules the Reactor Summary says this invocation built are
    # counted; reports an earlier run left in other modules are named as stale and ignored.
    all_reports = parse_surefire_by_module(worktree)
    built_statuses = _built_statuses(worktree, modules, all_reports, proc.stdout)
    current: dict[str, str] = {}
    if parse_reactor_summary(proc.stdout):
        counted, g.stale_modules, g.stale_reports_ignored = partition_by_built(
            all_reports, built_statuses
        )
        for module_outcomes in counted.values():
            current.update(module_outcomes)
    else:
        # No Reactor Summary in the output (Maven prints none for a single-module build): there is
        # no verdict to judge a report against, so every report counts - read through
        # `parse_surefire`, the flat view.
        counted = dict(all_reports)
        current = parse_surefire(worktree)
    g.tests_total = len(current)
    g.current_failures = sum(1 for o in current.values() if o == "fail")

    # No surefire output at all means compilation failed - a hard fail, distinct from
    # "tests ran and some were already red".
    g.compiled = bool(current) or "BUILD SUCCESS" in proc.stdout

    g.regressions = _regressions(current, baseline)
    g.newly_passing = _newly_passing(current, baseline)
    g.by_service = _by_service(modules, counted, built_statuses, baseline)
    for module in modules[len(declared) :]:
        g.by_service[module]["added"] = True
    # The touched pin modules this run did not reach.
    unreached = tuple(m for m in touched if m not in g.by_service)
    if unreached:
        summary = parse_reactor_summary(proc.stdout)
        names = module_reactor_names(worktree, unreached)
        g.not_run = [m for m in unreached if reactor_status(names[m], summary) == BUILT_UNKNOWN]
    built_any = g.compiled
    if g.not_run and built_any:
        # Their tests are run after the gate's own, as rows without a baseline.
        extra_rows, finding = _extra_rows(worktree, tuple(g.not_run), m2, timeout_s, runtime)
        g.by_service.update(extra_rows)
        g.not_run = [m for m in g.not_run if m not in extra_rows]
        if finding:
            g.findings.append(finding)
    extra = sum(1 for row in g.by_service.values() if row.get(EXTRA_KEY))
    # The gated modules that did not compile and ran no test, and what that hid.
    if _record_not_compiled(g, worktree, current, baseline, baseline_modules) and built_any:
        g.compiled = False
    g.compiled_all = built_any and not g.not_compiled

    if not built_any:
        errs = [ln for ln in proc.stdout.splitlines() if "ERROR" in ln and ".java" in ln]
        g.summary = "COMPILE FAILURE\n" + "\n".join(errs[:8])
    else:
        g.summary = (
            f"{g.tests_total} tests; {g.current_failures} failing "
            f"(baseline {g.baseline_failures}); "
            f"{len(g.regressions)} regressions, {len(g.newly_passing)} newly passing"
        )
        if g.not_compiled:
            gated = not_compiled_modules(g.by_service)[1]
            g.summary += f"; {len(g.not_compiled)} of {gated} modules did not compile"
            if g.not_compiled_at_baseline is not None:
                # How many of them did not compile at the baseline either.
                g.summary += f" ({g.not_compiled_at_baseline} of them at the baseline too)"
            if g.vanished_not_compiled:
                g.summary += f"; {g.vanished_not_compiled} baseline-passing tests not run there"
        # The clause prints only when test cases were actually ignored (a stale module with an
        # empty report is recorded in `stale_modules` and says nothing here).
        if g.stale_reports_ignored > 0:
            g.summary += (
                f"; {g.stale_reports_ignored} stale surefire results in "
                f"{len(g.stale_modules)} unbuilt module(s) ignored"
            )
        if len(modules) > len(declared):
            g.summary += f"; {len(modules) - len(declared)} added"
        if extra:
            g.summary += f"; {extra} extra"
        if g.not_run:
            g.summary += f"; {len(g.not_run)} not run"
    return g
