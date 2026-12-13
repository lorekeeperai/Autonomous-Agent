"""Node gate survives EMFILE.

The gate's ``npm ci`` can die with ``EMFILE`` (too
many open files) on a network-mounted npm cache under a session's 1,024 file-descriptor hard limit: npm's
default of 15 parallel sockets, each with its tarball and cache-entry handles open, crosses the limit.
The gate installs with ``--maxsockets=4`` (yarn: ``YARN_NETWORK_CONCURRENCY=4``) and the
``NPM_CI_FALLBACK`` chain retries ``npm ci`` once when its output names ``EMFILE``.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from autonomous_agent import processes
from autonomous_agent.harness import node_gate
from autonomous_agent.harness.maven import LOCAL_RUNTIME
from autonomous_agent.harness.node_gate import plan, run_repo

CI_CALL = "ci --no-audit --no-fund --maxsockets=4"
INSTALL_CALL = "install --no-audit --no-fund --maxsockets=4"


def _stub_npm(directory: Path, script: str) -> dict[str, str]:
    """A fake ``npm`` on a PATH of its own, logging every argv line into ``calls`` beside it."""
    directory.mkdir(parents=True, exist_ok=True)
    npm = directory / "npm"
    npm.write_text('#!/bin/sh\necho "$*" >> "$(dirname "$0")/calls"\n' + script, encoding="utf-8")
    npm.chmod(0o755)
    return {"PATH": f"{directory}:/usr/bin:/bin", "TMPDIR": str(directory)}


def _chain(env: dict[str, str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return processes.run(
        ["sh", "-c", f"{node_gate.NPM_CI_FALLBACK} && echo tested"],
        capture_output=True,
        text=True,
        env=env,
        cwd=cwd,
        check=False,
    )


def _calls(directory: Path) -> list[str]:
    return (directory / "calls").read_text(encoding="utf-8").splitlines()


#: ``npm ci`` that fails with EMFILE on its first call and succeeds on the next (a counter file).
FLAKY_EMFILE = (
    'n="$(dirname "$0")/n"; '
    'case "$1" in ci) if [ -f "$n" ]; then echo fine; exit 0; fi; touch "$n"; '
    'echo "npm error code EMFILE"; echo "npm error syscall open"; '
    'echo "npm error EMFILE: too many open files"; exit 1;; '
    "install) echo NO; exit 0;; esac\n"
)


def test_npm_ci_carries_maxsockets() -> None:
    """Both npm install commands carry ``--maxsockets=4`` (visible in the gate's log), the fallback
    chain runs them, and yarn gets the equivalent ``YARN_NETWORK_CONCURRENCY``."""
    assert node_gate.NPM_MAXSOCKETS == 4
    assert node_gate.NPM_CI == "npm ci --no-audit --no-fund --maxsockets=4"
    assert node_gate.NPM_INSTALL == "npm install --no-audit --no-fund --maxsockets=4"
    assert node_gate.NPM_CI in node_gate.NPM_CI_FALLBACK
    assert node_gate.NPM_INSTALL in node_gate.NPM_CI_FALLBACK
    assert node_gate.YARN_NETWORK_CONCURRENCY == "4"


def test_yarn_network_concurrency_in_both_runners(tmp_path: Path) -> None:
    """The container argv and the in-process environment both name ``YARN_NETWORK_CONCURRENCY``."""
    argv = node_gate._container_argv("/usr/bin/docker", tmp_path, tmp_path / "npm", "true")
    assert "YARN_NETWORK_CONCURRENCY=4" in argv
    assert argv[argv.index("YARN_NETWORK_CONCURRENCY=4") - 1] == "-e"
    assert node_gate._local_env(tmp_path / "npm")["YARN_NETWORK_CONCURRENCY"] == "4"


def test_emfile_retries_once(tmp_path: Path) -> None:
    """A real ``sh`` runs the chain against a stub npm: an ``EMFILE`` ``npm ci`` is retried once and
    the retry's success reaches the test; an ``EMFILE`` that persists stops after the one retry with
    npm's exit code and never runs ``npm install``."""
    flaky = tmp_path / "flaky"
    proc = _chain(_stub_npm(flaky, FLAKY_EMFILE), tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _calls(flaky) == [CI_CALL, CI_CALL]
    assert "EMFILE" in proc.stdout, "the first npm ci's output is echoed back"
    assert node_gate.INSTALL_MARKER_CI_RETRY in proc.stdout
    assert node_gate.INSTALL_MARKER_CI_INSTALL not in proc.stdout
    assert proc.stdout.rstrip().endswith("tested")
    assert not list(flaky.glob("aa-gate-install*")), "the temp file is removed"

    stuck = tmp_path / "stuck"
    proc = _chain(
        _stub_npm(
            stuck,
            'case "$1" in ci) echo "npm error code EMFILE"; exit 3;; install) echo NO; exit 0;; '
            "esac\n",
        ),
        tmp_path,
    )
    assert proc.returncode == 3 and "tested" not in proc.stdout
    assert _calls(stuck) == [CI_CALL, CI_CALL], "exactly one retry, no npm install"


def test_eusage_path_unchanged(tmp_path: Path) -> None:
    """The ``EUSAGE`` branch still falls back to ``npm install`` (with the cap)."""
    eusage = tmp_path / "eusage"
    proc = _chain(
        _stub_npm(
            eusage,
            'case "$1" in ci) echo "npm error code EUSAGE"; exit 1;; '
            "install) echo installed; exit 0;; esac\n",
        ),
        tmp_path,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _calls(eusage) == [CI_CALL, INSTALL_CALL]
    assert node_gate.INSTALL_MARKER_CI_INSTALL in proc.stdout
    assert node_gate.INSTALL_MARKER_CI_RETRY not in proc.stdout


def test_exit_criteria_node_gate_emfile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """End to end in this process: a locked npm repository whose first ``npm ci`` dies with
    ``EMFILE`` is installed by the retry, its test runs, and the run records the ``ci`` path - the
    same path a clean install records, so arm and baseline compare."""
    bin_dir = tmp_path / "bin"
    _stub_npm(
        bin_dir,
        'n="$(dirname "$0")/n"; '
        'case "$1" in ci) if [ -f "$n" ]; then echo fine; exit 0; fi; touch "$n"; '
        'echo "npm error code EMFILE"; exit 1;; '
        "run) echo 'test ran'; exit 0;; *) exit 9;; esac\n",
    )
    monkeypatch.setattr(node_gate, "NODE_BIN", str(bin_dir))
    monkeypatch.setenv("TMPDIR", str(bin_dir))
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "package.json").write_text(
        json.dumps({"name": "repo", "version": "1.0.0", "scripts": {"test": "jest"}}),
        encoding="utf-8",
    )
    (repo / "package-lock.json").write_text("{}", encoding="utf-8")

    the_plan = plan(repo)
    assert the_plan.how == node_gate.HOW_CI
    assert the_plan.install is not None and "--maxsockets=4" in the_plan.install
    result = run_repo(repo, the_plan, LOCAL_RUNTIME, tmp_path / "cache")

    assert result.install_how == node_gate.HOW_CI
    # The fixture's script is a plain `jest`, so the run asks for its JSON result.
    assert _calls(bin_dir) == [CI_CALL, CI_CALL, f"run test -- {node_gate.JEST_JSON_FLAGS}"]
