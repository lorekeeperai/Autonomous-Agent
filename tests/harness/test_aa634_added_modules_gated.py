"""A module or package an arm adds is gated as an ``added`` row.

Maven: the modules the arm's root ``pom.xml`` lists that the reference's does not join the ``-pl``
list beside the task's declared modules. Node: a package directory with a test script that the pin
does not hold is run after its repository's own ``test`` script. Both report an ``added: true`` row
- its tests and failures count, it has no baseline so nothing in it can regress, and the summary
names ``; <k> added``.

Hermetic: Maven and npm are replaced, git runs on tiny repositories.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import flow_facts, maven, node_gate
from autonomous_agent.harness.corpus import Member
from autonomous_agent.harness.maven import LOCAL_RUNTIME, added_modules, reactor_modules, run_gate
from autonomous_agent.harness.node_gate import RepoRun, RunPlan, added_packages
from tests.harness.gate_rows_support import canned, tap
from tests.harness.test_maven import _POM_WITH_NAME, _write_pom, _write_reports

_GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.invalid",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.invalid",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_CONFIG_SYSTEM": "/dev/null",
    "HOME": "/tmp",
    "PATH": "/usr/local/bin:/usr/bin:/bin",
}


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=_GIT_ENV
    ).stdout.strip()


def _root_pom(*modules: str) -> str:
    listed = "".join(f"<module>{m}</module>" for m in modules)
    return (
        '<?xml version="1.0"?><project xmlns="http://maven.apache.org/POM/4.0.0">'
        f"<artifactId>estate</artifactId><modules>{listed}</modules></project>"
    )


# --- Maven ----------------------------------------------------------------------------------------


def test_reactor_modules_reads_the_root_pom() -> None:
    assert reactor_modules(_root_pom("svc-a", "svc-b")) == ("svc-a", "svc-b")
    assert reactor_modules("not xml") == ()
    assert reactor_modules(_root_pom()) == ()


def test_added_modules_are_listed_on_disk_and_absent_from_the_reference(tmp_path: Path) -> None:
    (tmp_path / "pom.xml").write_text(_root_pom("svc-a", "svc-new", "svc-ghost"), encoding="utf-8")
    for module in ("svc-a", "svc-new", "svc-unlisted"):
        _write_pom(tmp_path, module, _POM_WITH_NAME.format(artifact=module, name=module))
    assert added_modules(tmp_path, ("svc-a",)) == (
        "svc-new",
    ), "svc-ghost has no pom on disk; svc-unlisted is not in the reactor, so -pl could not name it"
    assert added_modules(tmp_path, None) == (), "no reference, no guess"


def test_the_reference_modules_come_from_the_pin(tmp_path: Path) -> None:
    _git("init", "-q", "-b", "main", ".", cwd=tmp_path)
    (tmp_path / "pom.xml").write_text(_root_pom("svc-a"), encoding="utf-8")
    _git("add", "pom.xml", cwd=tmp_path)
    _git("commit", "-q", "-m", "pin", cwd=tmp_path)
    sha = _git("rev-parse", "HEAD", cwd=tmp_path)
    (tmp_path / "pom.xml").write_text(_root_pom("svc-a", "svc-new"), encoding="utf-8")
    assert maven.reference_reactor_modules(tmp_path, sha) == ("svc-a",)
    assert maven.reference_reactor_modules(tmp_path, "0" * 40) is None
    assert maven.reference_reactor_modules(tmp_path / "nowhere", sha) is None


_SUMMARY = (
    "[INFO] Reactor Summary:\n"
    "[INFO] \n"
    "[INFO] svc-a 1.0 ......................................... SUCCESS [  2.000 s]\n"
    "[INFO] svc-new 1.0 ....................................... FAILURE [  1.000 s]\n"
    "[INFO] BUILD FAILURE\n"
)


def test_an_added_module_is_built_and_reported_as_an_added_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for module in ("svc-a", "svc-new"):
        _write_pom(tmp_path, module, _POM_WITH_NAME.format(artifact=module, name=module))
    asked: list[tuple[str, ...]] = []

    class _Proc:
        stdout = _SUMMARY
        returncode = 1

    def _run(worktree: Path, modules: tuple[str, ...], *a: object, **k: object) -> _Proc:
        asked.append(modules)
        _write_reports(worktree, "svc-a", {"kept": "pass"})
        _write_reports(worktree, "svc-new", {"fresh_ok": "pass", "fresh_red": "fail"})
        return _Proc()

    monkeypatch.setattr(maven, "_mvn", _run)
    g = run_gate(
        tmp_path, ("svc-a",), tmp_path / "m2", 60, {"C#kept": "pass"}, "/rt", added=("svc-new",)
    )
    assert asked == [("svc-a", "svc-new")]
    row = g.by_service["svc-new"]
    assert row["added"] is True
    assert (row["tests"], row["failures"]) == (2, 1)
    assert row["regressions"] == [] and row["compiled"] is True
    assert "added" not in g.by_service["svc-a"]
    assert (g.tests_total, g.current_failures, g.regressions) == (3, 1, [])
    assert g.summary.endswith("; 1 added")
    assert g.no_regressions is True


def test_without_an_added_module_the_gate_is_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_pom(tmp_path, "svc-a", _POM_WITH_NAME.format(artifact="svc-a", name="svc-a"))
    asked: list[tuple[str, ...]] = []

    class _Proc:
        stdout = "[INFO] BUILD SUCCESS\n"
        returncode = 0

    def _run(worktree: Path, modules: tuple[str, ...], *a: object, **k: object) -> _Proc:
        asked.append(modules)
        _write_reports(worktree, "svc-a", {"kept": "pass"})
        return _Proc()

    monkeypatch.setattr(maven, "_mvn", _run)
    g = run_gate(tmp_path, ("svc-a",), tmp_path / "m2", 60, {}, "/rt")
    assert asked == [("svc-a",)] and "added" not in g.summary


# --- Node -----------------------------------------------------------------------------------------


def _package(directory: Path, name: str, scripts: dict[str, str] | None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"name": f"@tiny/{name}", "version": "1.0.0"}
    if scripts is not None:
        manifest["scripts"] = scripts
    (directory / "package.json").write_text(json.dumps(manifest), encoding="utf-8")


def _arm_clone(tmp_path: Path) -> tuple[Path, Member]:
    """A clone pinned at one commit (root package + ``packages/old``) in which the arm then added
    ``packages/extra`` (a test script), ``packages/silent`` (none) and a vendored one."""
    clone = tmp_path / "arm" / "svc"
    _package(clone, "svc", {"test": "tape test/*.js"})
    _package(clone / "packages" / "old", "old", {"test": "tape test/*.js"})
    _git("init", "-q", "-b", "main", ".", cwd=clone)
    _git("add", "package.json", "packages/old/package.json", cwd=clone)
    _git("commit", "-q", "-m", "pin", cwd=clone)
    sha = _git("rev-parse", "HEAD", cwd=clone)
    _package(clone / "packages" / "extra", "extra", {"test": "tape test/*.js"})
    _package(clone / "packages" / "silent", "silent", None)
    _package(clone / "node_modules" / "dep", "dep", {"test": "tape"})
    return clone, Member("svc", "https://example.invalid/svc", "main", sha, "code")


def test_added_packages_are_new_directories_with_a_test_script(tmp_path: Path) -> None:
    clone, member = _arm_clone(tmp_path)
    assert added_packages(clone, member.pinned_sha) == ["packages/extra"]
    assert added_packages(clone, "0" * 40) == [], "an unknown pin names nothing as added"
    assert added_packages(tmp_path, member.pinned_sha) == [], "not a repository: no guess"


def _gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runs: dict[str, RepoRun]
) -> maven.GateResult:
    clone, member = _arm_clone(tmp_path)
    gate_dir = tmp_path / "gate"

    def fake_run(
        repo_dir: Path, plan: RunPlan, runtime: str, npm_cache: Path, timeout_s: int = 0
    ) -> RepoRun:
        return runs[repo_dir.relative_to(gate_dir).as_posix()]

    monkeypatch.setattr(node_gate, "run_repo", fake_run)
    return node_gate.run_node_gate(
        {"svc": clone},
        {"svc": member},
        lambda name: {"svc::tap::one": "pass"},
        gate_dir,
        LOCAL_RUNTIME,
        tmp_path / "npm",
    )


def test_an_added_package_with_one_passing_and_one_failing_test_is_an_added_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = _gate(
        tmp_path,
        monkeypatch,
        {
            "svc": canned(tap("ok one")),
            "svc/packages/extra": canned(tap("ok fresh", "not ok red"), exit_code=1),
        },
    )
    assert sorted(g.by_service) == ["svc", "svc/packages/extra"]
    row = g.by_service["svc/packages/extra"]
    assert row["added"] is True
    assert (row["tests"], row["failures"], row["built"]) == (2, 1, "failure")
    assert row["regressions"] == [] and row["newly_passing"] == []
    assert "baseline_error" not in row, "no baseline was asked for"
    assert "added" not in g.by_service["svc"]
    assert (g.tests_total, g.current_failures, g.regressions) == (3, 1, [])
    assert g.summary == "2 repositories; 3 tests; 1 failing; 0 regressions; 1 added"
    assert g.compiled is True and g.no_regressions is True


def test_an_added_package_that_cannot_run_does_not_unjudge_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = _gate(
        tmp_path,
        monkeypatch,
        {
            "svc": canned(tap("ok one")),
            "svc/packages/extra": canned("npm error\n", exit_code=1, installed=False),
        },
    )
    row = g.by_service["svc/packages/extra"]
    assert row["added"] is True and row["compiled"] is False and row["build_failed"] is True
    assert g.compiled is True, "an added row has no baseline to be judged against"


def test_flow_facts_names_the_added_rows() -> None:
    gate = {"ran": True, "by_service": {"svc": {"built": "success"}, "svc/p": {"added": True}}}
    facts = flow_facts._gate_facts(gate)
    assert facts is not None and facts["added"] == ["svc/p"]
