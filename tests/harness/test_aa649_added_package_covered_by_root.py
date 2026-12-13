"""An added package the root test script already runs gets no ``added`` row.

A package an arm adds inside a repository is run as its own ``added`` row. When the repository's
root ``package.json`` declares that directory in ``workspaces`` and its test script runs the
workspaces, the package's tests are already in the repository's row. Such a package is skipped and
named on the repository's row (``added_covered``); a package the root does not run keeps its row.

Hermetic: npm is replaced, git runs on a tiny repository.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import maven, node_gate
from autonomous_agent.harness.corpus import Member
from autonomous_agent.harness.maven import LOCAL_RUNTIME
from autonomous_agent.harness.node_gate import (
    RepoRun,
    RunPlan,
    covered_by_root,
    runs_workspaces,
    workspace_patterns,
)
from tests.harness.gate_rows_support import canned, tap
from tests.harness.test_aa634_added_modules_gated import _git, _package

# --- the workspaces a manifest declares -----------------------------------------------------------


def test_workspaces_are_read_in_both_forms() -> None:
    assert workspace_patterns({"workspaces": ["packages/*", "./tools/one/"]}) == [
        "packages/*",
        "tools/one",
    ]
    assert workspace_patterns({"workspaces": {"packages": ["modules/**"]}}) == ["modules/**"]
    for manifest in ({}, {"workspaces": "packages/*"}, {"workspaces": {"nohoist": ["x"]}}, None):
        assert workspace_patterns(manifest) == []
    assert workspace_patterns({"workspaces": ["packages/*", 3, ""]}) == ["packages/*"]


# --- a test script that runs them -----------------------------------------------------------------


@pytest.mark.parametrize(
    "script",
    [
        "npm run test --workspaces --if-present",
        "npm test -ws",
        "npm run test:unit --workspaces",
        "yarn workspaces foreach -A run test",
        "yarn workspaces foreach --all -pt run test",
        "lerna run test",
        "npx lerna run test --stream",
        "nx run-many --target=test",
        "nx run-many -t test",
        "turbo run test",
        "pnpm -r test",
        "pnpm --recursive run test",
        "npm run lint && npm run test --workspaces",
    ],
)
def test_a_script_that_runs_the_workspaces_is_recognised(script: str) -> None:
    assert runs_workspaces(script) is True


@pytest.mark.parametrize(
    "script",
    [
        "tape test/*.js",
        "jest",
        "npm run test --workspace=packages/one",
        "npm run test -w packages/one",
        "lerna run build",
        "turbo run build",
        "echo workspaces",
        "mocha -r ts-node/register test",
        "",
    ],
)
def test_a_script_that_runs_only_the_root_is_not(script: str) -> None:
    assert runs_workspaces(script) is False


# --- covered or not -------------------------------------------------------------------------------


def _root(tmp_path: Path, manifest: dict[str, Any]) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "package.json").write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path


def test_a_package_is_covered_when_declared_and_run(tmp_path: Path) -> None:
    root = _root(
        tmp_path,
        {
            "workspaces": ["packages/*", "tools/**", "!packages/skipped"],
            "scripts": {"test": "npm run test --workspaces"},
        },
    )
    assert covered_by_root(root, "packages/extra") is True
    assert covered_by_root(root, "tools/a/b") is True
    assert covered_by_root(root, "packages/extra/nested") is False, "`*` is one path segment"
    assert covered_by_root(root, "elsewhere/extra") is False
    assert covered_by_root(root, "packages/skipped") is False, "a negated pattern excludes"


def test_a_package_is_not_covered_without_both_halves(tmp_path: Path) -> None:
    declared_only = _root(
        tmp_path / "a", {"workspaces": ["packages/*"], "scripts": {"test": "tape test/*.js"}}
    )
    assert covered_by_root(declared_only, "packages/extra") is False
    run_only = _root(tmp_path / "b", {"scripts": {"test": "npm run test --workspaces"}})
    assert covered_by_root(run_only, "packages/extra") is False
    no_script = _root(tmp_path / "c", {"workspaces": ["packages/*"]})
    assert covered_by_root(no_script, "packages/extra") is False
    assert covered_by_root(tmp_path / "missing", "packages/extra") is False


def test_the_script_judged_is_the_one_the_gate_runs(tmp_path: Path) -> None:
    # `plan` runs `test:unit` before `test`: what `test` would do is not what ran.
    root = _root(
        tmp_path,
        {
            "workspaces": ["packages/*"],
            "scripts": {"test:unit": "tape test/*.js", "test": "npm run test --workspaces"},
        },
    )
    assert covered_by_root(root, "packages/extra") is False


# --- the gate -------------------------------------------------------------------------------------


def _gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    root_manifest: dict[str, Any],
    runs: dict[str, RepoRun],
) -> maven.GateResult:
    """A clone pinned at its root package, in which the arm then added ``packages/extra`` and
    ``tools/probe`` (both with a test script) and rewrote the root manifest to ``root_manifest``."""
    clone = tmp_path / "arm" / "svc"
    _package(clone, "svc", {"test": "tape test/*.js"})
    _git("init", "-q", "-b", "main", ".", cwd=clone)
    _git("add", "package.json", cwd=clone)
    _git("commit", "-q", "-m", "pin", cwd=clone)
    member = Member(
        "svc", "https://example.invalid/svc", "main", _git("rev-parse", "HEAD", cwd=clone), "code"
    )
    (clone / "package.json").write_text(json.dumps(root_manifest), encoding="utf-8")
    _package(clone / "packages" / "extra", "extra", {"test": "tape test/*.js"})
    _package(clone / "tools" / "probe", "probe", {"test": "tape test/*.js"})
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


def test_a_covered_package_gets_no_added_row_and_is_named_on_its_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = {
        "name": "@tiny/svc",
        "workspaces": ["packages/*"],
        "scripts": {"test": "npm run test --workspaces --if-present"},
    }
    g = _gate(
        tmp_path,
        monkeypatch,
        manifest,
        {
            # The root's run already holds the workspace package's two tests.
            "svc": canned(tap("ok one", "ok fresh", "ok second")),
            "svc/tools/probe": canned(tap("ok probe")),
        },
    )
    assert sorted(g.by_service) == ["svc", "svc/tools/probe"], "packages/extra has no row"
    assert g.by_service["svc"]["added_covered"] == ["packages/extra"]
    assert g.by_service["svc/tools/probe"]["added"] is True
    assert g.tests_total == 4, "3 in the repository's row + 1 in the uncovered package's"
    assert g.summary == "2 repositories; 4 tests; 0 failing; 0 regressions; 1 added"


def test_without_coverage_every_added_package_keeps_its_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = {
        "name": "@tiny/svc",
        "workspaces": ["packages/*"],
        "scripts": {"test": "tape test/*.js"},
    }
    g = _gate(
        tmp_path,
        monkeypatch,
        manifest,
        {
            "svc": canned(tap("ok one")),
            "svc/packages/extra": canned(tap("ok fresh")),
            "svc/tools/probe": canned(tap("ok probe")),
        },
    )
    assert sorted(g.by_service) == ["svc", "svc/packages/extra", "svc/tools/probe"]
    assert "added_covered" not in g.by_service["svc"]
