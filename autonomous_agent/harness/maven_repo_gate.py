"""The Maven gate of one repository of a many-repository estate.

A built-in Maven corpus is one reactor, gated as one tree. A registered Maven estate has no such
tree: each changed repository is built and tested on its own - a copy of its pinned clone as the
baseline, a copy of the arm's clone as the change, `mvn test` in each on the gate's runtime and
repository cache, the surefire outcomes compared as the Node gate compares them. The row has the
Node gate's shape, so `node_gate.settle` and `coverage_of` read it.

A repository that cannot be built at the baseline nor after the change (a sibling's unpublished
artifact it cannot resolve) says nothing about the arm: it is `not gated` and `unmeasured`, never a
regression.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autonomous_agent import processes
from autonomous_agent.corpus_registry import parents
from autonomous_agent.harness import build_recipe
from autonomous_agent.harness.maven import (
    BUILT_FAILURE,
    BUILT_SUCCESS,
    LOCAL_RUNTIME,
    MAVEN_IMAGE,
    _gate_limits,
    _newly_passing,
    _regressions,
)
from autonomous_agent.harness.node_gate import (
    BUILT_NO_TESTS,
    BUILT_NOT_GATED,
    BUILT_TIMEOUT,
    HOW_NONE,
    NO_SOURCE,
)

SOURCE_SUREFIRE = "surefire"
TOOLCHAIN_KEY = "toolchain"
TAIL_CHARS = 600

#: `run(tree, m2, timeout_s, runtime) -> (exit code, output tail)`; `-1` for a timeout. Called
#: with a fifth argument, the recorded properties, only when there are any.
MavenRun = Callable[..., tuple[int, str]]


def run_maven(
    tree: Path,
    m2: Path,
    timeout_s: int,
    runtime: str,
    properties: Mapping[str, str] | None = None,
) -> tuple[int, str]:
    """`mvn -B -fae test` in `tree`: in this process on the image's Maven (`LOCAL_RUNTIME`), else in
    the gate's Maven image with the tree and the repository cache mounted. `properties` ride as
    `-D<name>=<value>` before the goals."""
    return _mvn(tree, m2, timeout_s, runtime, ["-fae", "test"], properties)


def run_maven_install(
    tree: Path,
    m2: Path,
    timeout_s: int,
    runtime: str,
    pom_only: bool,
    properties: Mapping[str, str] | None = None,
) -> tuple[int, str]:
    """`mvn -B -DskipTests install` in `tree` into the gate's repository cache; `pom_only` installs
    the POM alone (`-N`), which is all a parent POM is. `properties` ride as `-D<name>=<value>`
    before the goals."""
    goals = [*(["-N"] if pom_only else []), "-DskipTests", "install"]
    return _mvn(tree, m2, timeout_s, runtime, goals, properties)


def _mvn(
    tree: Path,
    m2: Path,
    timeout_s: int,
    runtime: str,
    goals: list[str],
    properties: Mapping[str, str] | None = None,
) -> tuple[int, str]:
    m2.mkdir(parents=True, exist_ok=True)
    goals = [*build_recipe.arguments(properties), *goals]
    if runtime == LOCAL_RUNTIME:
        cmd = ["mvn", "-B", f"-Dmaven.repo.local={m2}", *goals]
        cwd: Path | None = tree
    else:
        cmd = [
            runtime,
            "run",
            "--rm",
            *_gate_limits(),
            "-v",
            f"{tree}:/ws",
            "-v",
            f"{m2}:/root/.m2",
            "-w",
            "/ws",
            MAVEN_IMAGE,
            "mvn",
            "-B",
            *goals,
        ]
        cwd = None
    try:
        # An argument vector, no shell: `mvn` or the container runtime with fixed options, the
        # repository's own path and the configured image.
        proc = processes.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout_s, check=False
        )
    except subprocess.TimeoutExpired:
        return -1, f"no result within {timeout_s} s"
    return proc.returncode, (proc.stdout + proc.stderr)[-TAIL_CHARS:]


def surefire_outcomes(tree: Path) -> dict[str, str]:
    """`{"Class#method": "pass" | "fail"}` over every surefire report of `tree`: the repository's
    own `target/surefire-reports` (a single-module build) and each module's. The reactor gate's
    reader looks one directory down only - a repository is not always a reactor."""
    import defusedxml.ElementTree as ET
    from defusedxml.common import DefusedXmlException

    outcomes: dict[str, str] = {}
    for report in sorted(tree.glob("**/target/surefire-reports/TEST-*.xml")):
        try:
            root = ET.parse(report).getroot()
        except ET.ParseError, DefusedXmlException:
            continue
        for case in root.iter("testcase"):
            bad = any(case.find(tag) is not None for tag in ("failure", "error"))
            outcomes[f"{case.get('classname')}#{case.get('name')}"] = "fail" if bad else "pass"
    return outcomes


def _row(built: str, *, compiled: bool, started: float, **more: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "built": built,
        "compiled": compiled,
        "tests": 0,
        "failures": 0,
        "regressions": [],
        "newly_passing": [],
        "source": NO_SOURCE,
        "elapsed_s": round(time.monotonic() - started, 1),
        "install": HOW_NONE,
        TOOLCHAIN_KEY: "maven",
    }
    row.update(more)
    return row


def no_toolchain_row() -> dict[str, Any]:
    """The row of a changed repository without a toolchain: nothing to run, listed test-less."""
    return {**_row(BUILT_NO_TESTS, compiled=True, started=time.monotonic()), TOOLCHAIN_KEY: "none"}


#: `install(tree, m2, timeout_s, runtime, pom_only) -> (exit code, output tail)`. Called with a
#: sixth argument, the recorded properties, only when there are any.
MavenInstall = Callable[..., tuple[int, str]]
PHASE_BASELINE = "baseline"
PHASE_CHANGED = "changed"
VARIANT_PINNED = "pinned"
VARIANT_CHANGED = "changed"


@dataclass
class Preparation:
    """What a repository needs in the gate's Maven repository before it is built on its own: the
    parent POMs the corpus carries, and the corpus's repositories it depends on.

    One instance serves a whole gate. The parents are installed once. A repository another one
    depends on is installed from a copy of its pinned clone for a baseline build and, when the arm
    changed it, from a copy of the arm's clone for the changed build; what is installed already is
    not installed again."""

    pinned: Path
    members: Sequence[str]
    changed: Mapping[str, Path]
    scratch: Path
    cache: Path
    runtime: str
    timeout_s: int
    install: MavenInstall | None = None
    parents_installed: int | None = None
    _variants: dict[str, str] = field(default_factory=dict)

    def before(
        self, name: str, phase: str, properties: Mapping[str, str] | None = None
    ) -> tuple[list[str], str]:
        """Install what `name` needs for `phase`: `(the repositories it depends on, "")`, or
        `([...], why)` when an install failed. Each install made here carries `properties`, the
        ones `name` itself is built with."""
        install = self.install or run_maven_install
        more = (dict(properties),) if properties else ()
        if self.parents_installed is None:
            index = parents.read_index(self.pinned)
            self.parents_installed = 0
            for coordinates, relative in sorted(index["files"].items()):
                code, tail = install(
                    (self.pinned / relative).parent,
                    self.cache,
                    self.timeout_s,
                    self.runtime,
                    True,
                    *more,
                )
                if code != 0:
                    self.parents_installed = None
                    return [], f"parent POM {coordinates}: {tail}"
                self.parents_installed += 1
        needed = parents.siblings_needed(self.pinned, self.members, name)
        for sibling in needed:
            use_changed = phase == PHASE_CHANGED and sibling in self.changed
            variant = VARIANT_CHANGED if use_changed else VARIANT_PINNED
            if self._variants.get(sibling) == variant:
                continue
            source = self.changed[sibling] if use_changed else self.pinned / sibling
            tree = self.scratch / f"{sibling}-{variant}"
            shutil.rmtree(tree, ignore_errors=True)
            shutil.copytree(source, tree, ignore=shutil.ignore_patterns(".git", "target"))
            code, tail = install(tree, self.cache, self.timeout_s, self.runtime, False, *more)
            if code != 0:
                self._variants.pop(sibling, None)
                return needed, f"{sibling} ({variant}): {tail}"
            self._variants[sibling] = variant
        return needed, ""


def gate_repository(
    name: str,
    baseline_tree: Path,
    changed_tree: Path,
    *,
    runtime: str,
    cache: Path,
    timeout_s: int,
    run: MavenRun | None = None,
    prepare: Preparation | None = None,
    properties: Mapping[str, str] | None = None,
    recipe_source: str = build_recipe.OWN_ENTRY,
) -> dict[str, Any]:
    """The gate row of repository `name`: `baseline_tree` (a copy at the pin) against
    `changed_tree` (a copy of the arm's clone), each built and tested with `run`. With `prepare`,
    what the repository needs from the corpus is installed before each build; an install that
    fails leaves the repository unmeasured, with the reason. `properties` (the run's recorded build
    properties of the repository) ride on every Maven call of both sides, and the row names them
    as `recipe_properties` and where they come from as `recipe_source` (the repository's own
    entry, or the start repository's for a repository the recipe does not name); without any, the
    calls and the row carry nothing of them."""
    started = time.monotonic()
    runner = run or run_maven
    prepared: dict[str, Any] = {}
    used = {n: v for n, v in (properties or {}).items() if build_recipe.well_formed(n, v)}
    more = (used,) if used else ()
    named: dict[str, Any] = (
        {"recipe_properties": sorted(used), "recipe_source": recipe_source} if used else {}
    )

    def ready(phase: str) -> str:
        if prepare is None:
            return ""
        siblings, why = prepare.before(name, phase, used)
        prepared.update(parents=prepare.parents_installed or 0, siblings=siblings)
        return why

    why = ready(PHASE_BASELINE)
    if why:
        return _row(
            BUILT_NOT_GATED,
            compiled=False,
            started=started,
            unmeasured=True,
            build_failed=True,
            failure_tail=f"the gate could not prepare the build - {why}",
            prepared=prepared,
            **named,
        )
    base_code, base_tail = runner(baseline_tree, cache, timeout_s, runtime, *more)
    baseline = surefire_outcomes(baseline_tree)
    why = ready(PHASE_CHANGED)
    if why:
        return _row(
            BUILT_NOT_GATED,
            compiled=False,
            started=started,
            unmeasured=True,
            build_failed=True,
            failure_tail=f"the gate could not prepare the changed build - {why}",
            prepared=prepared,
            baseline_tests=len(baseline),
            baseline_exit_code=base_code,
            **named,
        )
    code, tail = runner(changed_tree, cache, timeout_s, runtime, *more)
    current = surefire_outcomes(changed_tree)
    facts: dict[str, Any] = {
        "baseline_tests": len(baseline),
        "exit_code": code,
        "baseline_exit_code": base_code,
        **named,
    }
    if prepare is not None:
        facts["prepared"] = prepared
    if code == -1:
        return _row(BUILT_TIMEOUT, compiled=False, started=started, failure_tail=tail, **facts)
    if not current and code != 0:
        if not baseline and base_code != 0:
            # Neither side builds: the estate's, not the change's.
            return _row(
                BUILT_NOT_GATED,
                compiled=False,
                started=started,
                unmeasured=True,
                build_failed=True,
                failure_tail=tail,
                baseline_error=base_tail,
                **facts,
            )
        # The baseline ran and the change does not build: every test that passed is lost.
        lost = sorted(f"{name}:{test}" for test, outcome in baseline.items() if outcome == "pass")
        return _row(
            BUILT_FAILURE,
            compiled=False,
            started=started,
            regressions=lost,
            failures=len(lost),
            unreadable=True,
            build_failed=True,
            failure_tail=tail,
            **facts,
        )
    if not current:
        return _row(BUILT_NO_TESTS, compiled=True, started=started, **facts)
    failing = sum(1 for outcome in current.values() if outcome == "fail")
    return _row(
        BUILT_SUCCESS if code == 0 else BUILT_FAILURE,
        compiled=True,
        started=started,
        tests=len(current),
        failures=failing,
        regressions=[f"{name}:{test}" for test in _regressions(current, baseline)],
        newly_passing=[f"{name}:{test}" for test in _newly_passing(current, baseline)],
        source=SOURCE_SUREFIRE,
        **facts,
    )
