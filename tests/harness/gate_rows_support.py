"""Shared fixtures of the gate-row tests: a synthetic one-repository gate.

``run_gate_over`` runs ``node_gate.run_node_gate`` over one tiny tree per repository with
``run_repo`` replaced by canned ``RepoRun``s and the baselines given as plain dicts - no git, no
docker, no npm. Not a test module (no ``test_`` prefix), imported by the gate-row test files.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import node_gate
from autonomous_agent.harness.maven import LOCAL_RUNTIME, GateResult
from autonomous_agent.harness.node_gate import RepoRun, RunPlan


def exit_id(repo: str) -> str:
    """The exit-code pseudo-test of ``repo``."""
    return f"{repo}::test::exit"


def tap(*lines: str) -> str:
    """TAP 13 text: each line is ``ok <name>`` or ``not ok <name>``."""
    body = [
        f"{line.rsplit(' ', 1)[0]} {i} - {line.rsplit(' ', 1)[1]}"
        for i, line in enumerate(lines, 1)
    ]
    return "TAP version 13\n" + "\n".join(body) + f"\n1..{len(lines)}\n"


def canned(stdout: str = "", exit_code: int | None = 0, **fields: Any) -> RepoRun:
    return RepoRun(
        exit_code=exit_code,
        stdout=stdout,
        elapsed_s=1.0,
        installed=fields.pop("installed", True),
        timed_out=fields.pop("timed_out", False),
        install_how="ci",
        **fields,
    )


def run_gate_over(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runs: Mapping[str, RepoRun],
    baselines: Mapping[str, Mapping[str, str]],
) -> GateResult:
    """The gate over one synthetic clone per key of ``runs``, each answered by its canned run and
    compared with ``baselines[<repo>]``."""
    repos: dict[str, Path] = {}
    for name in runs:
        clone = tmp_path / "arm" / name
        clone.mkdir(parents=True)
        (clone / "package.json").write_text(
            json.dumps({"name": f"@tiny/{name}", "scripts": {"test": "tape test/*.js"}}),
            encoding="utf-8",
        )
        repos[name] = clone

    def fake_run(
        repo_dir: Path, plan: RunPlan, runtime: str, npm_cache: Path, timeout_s: int = 0
    ) -> RepoRun:
        return runs[repo_dir.name]

    monkeypatch.setattr(node_gate, "run_repo", fake_run)
    pins: dict[str, Any] = {name: object() for name in runs}
    return node_gate.run_node_gate(
        repos,
        pins,
        lambda name: dict(baselines[name]),
        tmp_path / "gate",
        LOCAL_RUNTIME,
        tmp_path / "npm",
    )
