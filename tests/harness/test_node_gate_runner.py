"""Tests for the runner half of `autonomous_agent/harness/node_gate.py`: `plan`, `run_repo`.

`plan` reads a repository's `package.json` and lockfiles into the install and test commands the
gate will run; `run_repo` runs them as one `sh -c "<install> && <test>"` in `node:24-bookworm`
under a container runtime (a pinned argv, byte for byte) or in this process under
`maven.LOCAL_RUNTIME`. Every test here fakes `subprocess.run` through `node_gate.subprocess` and
reads what was recorded; the one real-container test is marked `integration`, skips without a
runtime or the image, and never pulls anything.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import processes
from autonomous_agent.harness import node_gate
from autonomous_agent.harness.maven import LOCAL_RUNTIME, find_container_runtime
from autonomous_agent.harness.node_gate import (
    DEFAULT_NODE_TIMEOUT_S,
    NODE_IMAGE,
    RepoRun,
    RunPlan,
    plan,
    run_repo,
)

# Both npm commands carry `--maxsockets=4`.
NPM_CI = "npm ci --no-audit --no-fund --maxsockets=4"
NPM_INSTALL = "npm install --no-audit --no-fund --maxsockets=4"
YARN_BERRY_INSTALL = "corepack yarn install --immutable"
YARN_CLASSIC_INSTALL = "corepack yarn install --frozen-lockfile"
#: What `plan` appends to a plain `jest` script - most fixtures here use one.
JEST_JSON_FLAGS = "--json --outputFile=test/results/aa-gate-jest.json"
JEST_JSON = f" -- {JEST_JSON_FLAGS}"


def _repo(
    tmp_path: Path,
    scripts: dict[str, str] | None,
    *,
    name: str = "repo",
    package_manager: str | None = None,
) -> Path:
    """A repository directory holding one `package.json` (`scripts` omitted when ``None``)."""
    repo = tmp_path / name
    repo.mkdir()
    manifest: dict[str, Any] = {"name": name, "version": "1.0.0"}
    if scripts is not None:
        manifest["scripts"] = scripts
    if package_manager is not None:
        manifest["packageManager"] = package_manager
    (repo / "package.json").write_text(json.dumps(manifest), encoding="utf-8")
    return repo


class Recorder:
    """A `subprocess.run` stand-in: records every call, answers a `CompletedProcess`, or raises
    `TimeoutExpired` with partial output; `on_run` lets a test create files mid-run."""

    def __init__(
        self,
        *,
        returncode: int = 0,
        stdout: str = "ok\n",
        timeout_output: str | None = None,
        on_run: Any = None,
    ) -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.timeout_output = timeout_output
        self.on_run = on_run
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append((list(argv), dict(kwargs)))
        if self.on_run is not None:
            self.on_run()
        if self.timeout_output is not None:
            raise processes.timed_out(argv, 5, output=self.timeout_output)
        return processes.completed(argv, self.returncode, stdout=self.stdout, stderr=None)

    @property
    def only(self) -> tuple[list[str], dict[str, Any]]:
        assert len(self.calls) == 1, self.calls
        return self.calls[0]


# --- plan ------------------------------------------------------------------------------------


def test_plan_npm_ci_with_a_lockfile(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"test": "jest"})
    (repo / "package-lock.json").write_text("{}", encoding="utf-8")
    assert plan(repo) == RunPlan(
        install=node_gate.NPM_CI_FALLBACK,
        test=f"npm run test{JEST_JSON}",
        manager="npm",
        how=node_gate.HOW_CI,
    )
    install = plan(repo).install
    assert install is not None
    assert install.startswith('f="${TMPDIR:-/tmp}/aa-gate-install.$$"; ' + NPM_CI)


def test_plan_npm_install_without_a_lockfile(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"test": "jest"})
    assert plan(repo) == RunPlan(
        install=NPM_INSTALL,
        test=f"npm run test{JEST_JSON}",
        manager="npm",
        how=node_gate.HOW_INSTALL,
    )


def test_plan_yarn_berry_and_classic_through_corepack(tmp_path: Path) -> None:
    """Yarn runs through `corepack yarn …`, never `corepack enable` (EACCES on
    /usr/local/bin under `--user`); a yarn.lock-only repository is classic (`--frozen-lockfile`),
    a `packageManager` naming yarn 2+ is Berry (`--immutable`); the test runs through corepack too.
    """
    from_lock = _repo(tmp_path, {"test:unit": "jest", "test": "npm run test:unit"}, name="lock")
    (from_lock / "yarn.lock").write_text("# yarn lockfile v1\n", encoding="utf-8")
    assert plan(from_lock) == RunPlan(
        install=YARN_CLASSIC_INSTALL,
        test=f"corepack yarn run test:unit {JEST_JSON_FLAGS}",
        manager="yarn",
        how=node_gate.HOW_YARN,
    )
    assert YARN_CLASSIC_INSTALL == node_gate.YARN_CLASSIC_INSTALL
    from_field = _repo(
        tmp_path, {"test:unit": "jest", "test": "jest"}, name="field", package_manager="yarn@4.5.0"
    )
    assert plan(from_field) == RunPlan(
        install=YARN_BERRY_INSTALL,
        test=f"corepack yarn run test:unit {JEST_JSON_FLAGS}",
        manager="yarn",
        how=node_gate.HOW_YARN,
    ), "packageManager naming yarn is enough without a yarn.lock"
    assert YARN_BERRY_INSTALL == node_gate.YARN_BERRY_INSTALL
    classic_field = _repo(tmp_path, {"test": "jest"}, name="one", package_manager="yarn@1.22.22")
    assert plan(classic_field).install == YARN_CLASSIC_INSTALL, "yarn@1 is classic"
    assert "corepack enable" not in (plan(from_lock).install or "")


def test_plan_yarn_vendored_release_runs_the_yarn_path(tmp_path: Path) -> None:
    """A `.yarnrc.yml` naming `yarnPath` runs that vendored release with node
    (e.g. `.yarn/releases/yarn-4.18.0.cjs`)."""
    repo = _repo(tmp_path, {"test:unit": "jest"}, package_manager="yarn@4.18.0")
    (repo / "yarn.lock").write_text("", encoding="utf-8")
    (repo / ".yarnrc.yml").write_text(
        "nodeLinker: node-modules\nyarnPath: .yarn/releases/yarn-4.18.0.cjs\n", encoding="utf-8"
    )
    result = plan(repo)
    assert result == RunPlan(
        install="node .yarn/releases/yarn-4.18.0.cjs install --immutable",
        test=f"node .yarn/releases/yarn-4.18.0.cjs run test:unit {JEST_JSON_FLAGS}",
        manager="yarn",
        how=node_gate.HOW_YARN_VENDORED,
    )
    quoted = _repo(tmp_path, {"test": "jest"}, name="quoted")
    (quoted / ".yarnrc.yml").write_text(
        'yarnPath: ".yarn/releases/yarn-3.6.4.cjs"\n', encoding="utf-8"
    )
    assert plan(quoted).install == "node .yarn/releases/yarn-3.6.4.cjs install --immutable"


def test_plan_npm_ci_carries_the_eusage_fallback(tmp_path: Path) -> None:
    """With a package-lock the install is the `NPM_CI_FALLBACK` chain - `npm ci`, and on an
    `EUSAGE` answer (npm 11: a lock missing an optional dependency) `npm install`, both marked; the
    plan's `how` is `ci` (the run refines it to `ci→install`); without a lock plain `npm install`.
    """
    repo = _repo(tmp_path, {"test": "jest"})
    (repo / "package-lock.json").write_text("{}", encoding="utf-8")
    result = plan(repo)
    assert result.install == node_gate.NPM_CI_FALLBACK and result.how == node_gate.HOW_CI
    assert NPM_CI in result.install and NPM_INSTALL in result.install
    assert "EUSAGE" in result.install
    assert node_gate.INSTALL_MARKER_CI in result.install
    assert node_gate.INSTALL_MARKER_CI_INSTALL in result.install
    assert result.test == f"npm run test{JEST_JSON}" and result.manager == "npm"
    bare = _repo(tmp_path, {"test": "jest"}, name="bare")
    assert plan(bare) == RunPlan(
        install=NPM_INSTALL,
        test=f"npm run test{JEST_JSON}",
        manager="npm",
        how=node_gate.HOW_INSTALL,
    )


def _stub_npm(directory: Path, script: str) -> dict[str, str]:
    """A fake `npm` on a PATH of its own, logging every argv line into `calls` beside it."""
    directory.mkdir(parents=True, exist_ok=True)
    npm = directory / "npm"
    npm.write_text('#!/bin/sh\necho "$*" >> "$(dirname "$0")/calls"\n' + script, encoding="utf-8")
    npm.chmod(0o755)
    return {"PATH": f"{directory}:/usr/bin:/bin", "TMPDIR": str(directory)}


def test_npm_ci_fallback_snippet_falls_back_only_on_eusage(tmp_path: Path) -> None:
    """A real `sh` runs the chain against a stub npm: an `EUSAGE` `npm ci` is followed
    by `npm install` and the `ci->install` marker; another failure keeps its exit code and runs
    nothing more; a clean `npm ci` prints the `ci` marker and never calls install."""
    eusage = _stub_npm(
        tmp_path / "eusage",
        'case "$1" in ci) echo "npm error code EUSAGE"; echo "npm error npm ci can only install '
        'packages when your package.json and package-lock.json are in sync"; exit 1;; '
        "install) echo installed; exit 0;; esac\n",
    )
    proc = processes.run(
        ["sh", "-c", f"{node_gate.NPM_CI_FALLBACK} && echo tested"],
        capture_output=True,
        text=True,
        env=eusage,
        cwd=tmp_path,
        check=False,
    )
    calls = (tmp_path / "eusage" / "calls").read_text(encoding="utf-8").splitlines()
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert calls == [
        "ci --no-audit --no-fund --maxsockets=4",
        "install --no-audit --no-fund --maxsockets=4",
    ]
    assert "code EUSAGE" in proc.stdout, "npm ci's own output is echoed back"
    assert node_gate.INSTALL_MARKER_CI_INSTALL in proc.stdout
    assert proc.stdout.rstrip().endswith("tested"), "the chain reached the test"
    assert not list((tmp_path / "eusage").glob("aa-gate-install*")), "the temp file is removed"

    other = _stub_npm(
        tmp_path / "other",
        'case "$1" in ci) echo "npm error code ERESOLVE"; exit 7;; install) echo NO; exit 0;; esac\n',
    )
    proc = processes.run(
        ["sh", "-c", f"{node_gate.NPM_CI_FALLBACK} && echo tested"],
        capture_output=True,
        text=True,
        env=other,
        cwd=tmp_path,
        check=False,
    )
    assert proc.returncode == 7 and "tested" not in proc.stdout
    assert (tmp_path / "other" / "calls").read_text(encoding="utf-8").splitlines() == [
        "ci --no-audit --no-fund --maxsockets=4"
    ]
    assert "ERESOLVE" in proc.stdout and node_gate.INSTALL_MARKER_CI_INSTALL not in proc.stdout

    clean = _stub_npm(tmp_path / "clean", 'case "$1" in ci) echo fine; exit 0;; *) exit 9;; esac\n')
    proc = processes.run(
        ["sh", "-c", f"{node_gate.NPM_CI_FALLBACK} && echo tested"],
        capture_output=True,
        text=True,
        env=clean,
        cwd=tmp_path,
        check=False,
    )
    assert proc.returncode == 0 and node_gate.INSTALL_MARKER_CI in proc.stdout
    assert (tmp_path / "clean" / "calls").read_text(encoding="utf-8").splitlines() == [
        "ci --no-audit --no-fund --maxsockets=4"
    ]


def test_run_repo_records_the_install_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`RepoRun.install_how` is the fallback marker's `ci→install` when the output carries
    it, the plan's `how` otherwise (`ci`, `install`, `yarn`, `none` when nothing was to install)."""
    repo = _repo(tmp_path, {"test": "jest"})
    (repo / "package-lock.json").write_text("{}", encoding="utf-8")
    fell_back = Recorder(
        stdout=f"npm error code EUSAGE\n{node_gate.INSTALL_MARKER_CI_INSTALL}\nok\n"
    )
    monkeypatch.setattr(node_gate, "_execute", fell_back)
    assert (
        run_repo(repo, plan(repo), LOCAL_RUNTIME, tmp_path / "c").install_how
        == node_gate.HOW_CI_INSTALL
    )
    clean = Recorder(stdout=f"{node_gate.INSTALL_MARKER_CI}\nok\n")
    monkeypatch.setattr(node_gate, "_execute", clean)
    assert run_repo(repo, plan(repo), LOCAL_RUNTIME, tmp_path / "c").install_how == node_gate.HOW_CI
    (repo / "node_modules").mkdir()
    monkeypatch.setattr(node_gate, "_execute", Recorder())
    assert (
        run_repo(repo, plan(repo), LOCAL_RUNTIME, tmp_path / "c").install_how == node_gate.HOW_NONE
    )
    yarn = _repo(tmp_path, {"test": "jest"}, name="y", package_manager="yarn@4.0.0")
    monkeypatch.setattr(node_gate, "_execute", Recorder())
    assert (
        run_repo(yarn, plan(yarn), LOCAL_RUNTIME, tmp_path / "c").install_how == node_gate.HOW_YARN
    )


def test_excerpt_keeps_head_and_tail() -> None:
    """A long output keeps its first 40 and last 20 lines around one elision line; a
    short one is returned verbatim (the cause of an install failure is in the head - npm prints its
    usage text after it)."""
    lines = [f"line {i}" for i in range(100)]
    text = "\n".join(lines)
    out = node_gate._excerpt(text)
    kept = out.split("\n")
    assert kept[:40] == lines[:40]
    assert kept[-20:] == lines[-20:]
    assert len(kept) == 61 and "40 lines elided" in kept[40]
    assert node_gate._excerpt("a\nb\n") == "a\nb\n"
    assert node_gate._excerpt("\n".join(lines[:60])) == "\n".join(
        lines[:60]
    ), "60 lines fit exactly"
    assert node_gate._excerpt(text, head=2, tail=1).split("\n") == [
        "line 0",
        "line 1",
        "… 97 lines elided …",
        "line 99",
    ]


def test_plan_skips_the_install_when_node_modules_exists(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"test": "jest"})
    (repo / "package-lock.json").write_text("{}", encoding="utf-8")
    (repo / "node_modules").mkdir()
    assert plan(repo) == RunPlan(install=None, test=f"npm run test{JEST_JSON}", manager="npm")


def test_plan_picks_the_first_present_script_in_order(tmp_path: Path) -> None:
    three = _repo(tmp_path, {"test": "a", "test:unit": "b", "test:xunit": "c"}, name="three")
    assert plan(three).test == "npm run test:xunit"
    junit = _repo(tmp_path, {"test": "a", "test:unit": "b", "test:junit": "d"}, name="junit")
    assert plan(junit).test == "npm run test:junit"
    two = _repo(tmp_path, {"test": "a", "test:unit": "b"}, name="two")
    assert plan(two).test == "npm run test:unit"
    one = _repo(tmp_path, {"test": "a"}, name="one")
    assert plan(one).test == "npm run test"


def test_plan_without_package_json_or_scripts_has_no_test(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    missing.mkdir()
    assert plan(missing) == RunPlan(install=None, test=None, manager="npm")

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "package.json").write_text("{not json", encoding="utf-8")
    (broken / "yarn.lock").write_text("", encoding="utf-8")
    assert plan(broken) == RunPlan(
        install=None, test=None, manager="npm"
    ), "an unparseable manifest decides nothing, not even the manager"

    no_scripts = _repo(tmp_path, None, name="no-scripts")
    assert plan(no_scripts).test is None
    other_scripts = _repo(tmp_path, {"lint": "eslint .", "test:int": "x"}, name="other")
    other = plan(other_scripts)
    assert other.test is None
    assert (
        other.install == NPM_INSTALL and other.manager == "npm"
    ), "the manager and install are still decided; the gate records no-tests before running"


# --- run_repo --------------------------------------------------------------------------------


def test_run_repo_container_argv_is_exact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _repo(tmp_path, {"test": "jest"})
    (repo / "package-lock.json").write_text("{}", encoding="utf-8")
    cache = tmp_path / "cache" / ".npm"
    recorder = Recorder(returncode=3, stdout="PASS a\nFAIL b\n")
    monkeypatch.setattr(node_gate, "_execute", recorder)
    # Every container run is named, so the cap and the linger can stop it.
    monkeypatch.setattr(node_gate, "_container_name", lambda repo_dir: "aa-node-gate-repo-fixed")

    result = run_repo(repo, plan(repo), "/usr/bin/docker", cache, timeout_s=123)

    argv, kwargs = recorder.only
    assert argv == [
        "/usr/bin/docker",
        "run",
        "--rm",
        "--name",
        "aa-node-gate-repo-fixed",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-v",
        f"{repo}:/ws",
        "-w",
        "/ws",
        "-v",
        f"{cache}:/home/node/.npm",
        "-e",
        "HOME=/home/node",
        "-e",
        "CI=true",
        "-e",
        "npm_config_cache=/home/node/.npm",
        "-e",
        "YARN_CACHE_FOLDER=/home/node/.npm/_yarn",
        "-e",
        "COREPACK_HOME=/home/node/.npm/_corepack",
        "-e",
        "COREPACK_DEFAULT_TO_LATEST=0",
        "-e",
        "YARN_NETWORK_CONCURRENCY=4",
        "node:24-bookworm",
        "sh",
        "-c",
        f"{node_gate.NPM_CI_FALLBACK} && npm run test{JEST_JSON}",
    ]
    assert node_gate.COREPACK_HOME_CONTAINER == "/home/node/.npm/_corepack"
    assert NODE_IMAGE == "node:24-bookworm" and argv[-4] == NODE_IMAGE
    # `_execute` merges stderr into stdout itself (jest reports on stderr) and streams it.
    assert kwargs["timeout"] == 123 and callable(kwargs["stop"])
    assert kwargs["start_new_session"] is False
    assert kwargs.get("cwd") is None and kwargs.get("env") is None
    assert cache.is_dir(), "the cache directory is created before the mount names it"
    assert result == RepoRun(
        exit_code=3,
        stdout="PASS a\nFAIL b\n",
        elapsed_s=result.elapsed_s,
        installed=False,
        timed_out=False,
        install_how=node_gate.HOW_CI,
        node_used=24,  # the run records the Node it had (no .nvmrc here: the default)
    )
    assert result.elapsed_s >= 0
    assert node_gate._container_argv("/usr/bin/docker", repo, cache, "x && y") == argv[:-1] + [
        "x && y"
    ]


def test_run_repo_local_runtime_runs_sh_in_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path, {"test:unit": "jest"})
    cache = tmp_path / "npm"
    recorder = Recorder()
    monkeypatch.setattr(node_gate, "_execute", recorder)
    monkeypatch.setenv("PATH", "/usr/local/bin:/usr/bin")
    monkeypatch.setenv("AA_KEEP_ME", "yes")
    # The seeded environment carries no dropped key and names no `INSTALL`.
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.delenv("INSTALL", raising=False)

    result = run_repo(repo, plan(repo), LOCAL_RUNTIME, cache, timeout_s=DEFAULT_NODE_TIMEOUT_S)

    argv, kwargs = recorder.only
    assert argv == ["sh", "-c", f"{NPM_INSTALL} && npm run test:unit{JEST_JSON}"]
    assert kwargs["cwd"] == repo
    env = kwargs["env"]
    assert env["PATH"] == "/opt/node24/bin:/usr/local/bin:/usr/bin"
    assert env["PATH"].startswith("/opt/node24/bin:")
    assert env["npm_config_cache"] == str(cache)
    assert env["CI"] == "true"
    assert env["AA_KEEP_ME"] == "yes", "the process environment is inherited"
    assert env["INSTALL"] == "/usr/bin/install", "AA-428: named when the environment does not"
    assert env["COREPACK_HOME"] == str(
        cache / "_corepack"
    ), "AA-495: corepack writes under the cache"
    assert env["COREPACK_DEFAULT_TO_LATEST"] == "0"
    assert "PYTHONPATH" not in env
    assert callable(kwargs["stop"]) and kwargs["start_new_session"] is True, "a new session to stop"
    assert kwargs["timeout"] == 2400 == DEFAULT_NODE_TIMEOUT_S
    assert cache.is_dir()
    assert result.exit_code == 0 and result.stdout == "ok\n" and not result.timed_out
    assert node_gate._local_env(cache) == env


DROPPED_SEEDS: dict[str, str] = {
    "PYTHONPATH": "/opt/aa",
    "OTEL_PROPAGATORS": "xray,tracecontext",
    "OTEL_PYTHON_DISTRO": "aws_distro",
    "AGENT_OBSERVABILITY_ENABLED": "true",
}


def test_local_env_drops_instrumentation_and_names_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The orchestrator's instrumentation environment stays out of
    npm/node-gyp - `PYTHONPATH`, every `OTEL_*` key and `AGENT_OBSERVABILITY_ENABLED` are dropped,
    exactly them - everything else is kept, and `INSTALL` is named only when the environment does
    not name one (librdkafka's configure asks `which install`, which an image may lack)."""
    for key in list(os.environ):
        if key.startswith("OTEL_"):
            monkeypatch.delenv(key)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.delenv("AGENT_OBSERVABILITY_ENABLED", raising=False)
    monkeypatch.delenv("INSTALL", raising=False)
    monkeypatch.setenv("PATH", "/usr/local/bin:/usr/bin")
    monkeypatch.setenv("AA_KEEP_ME", "yes")
    for key, value in DROPPED_SEEDS.items():
        monkeypatch.setenv(key, value)
    cache = tmp_path / "npm"

    env = node_gate._local_env(cache)

    assert set(os.environ) - set(env) == set(DROPPED_SEEDS), "exactly the four are dropped"
    assert not any(key.startswith("OTEL_") for key in env)
    assert env["AA_KEEP_ME"] == "yes"
    assert env["PATH"] == "/opt/node24/bin:/usr/local/bin:/usr/bin"
    assert env["npm_config_cache"] == str(cache) and env["CI"] == "true"
    assert env["INSTALL"] == "/usr/bin/install" == node_gate.DEFAULT_INSTALL
    assert (
        env["COREPACK_HOME"] == str(cache / "_corepack")
        and env["COREPACK_DEFAULT_TO_LATEST"] == "0"
    )
    set_by_us = {
        "PATH",
        "npm_config_cache",
        "CI",
        "INSTALL",
        "COREPACK_HOME",
        "COREPACK_DEFAULT_TO_LATEST",
        "YARN_NETWORK_CONCURRENCY",
    }
    for key, value in env.items():
        if key not in set_by_us:
            assert os.environ[key] == value, key
    assert node_gate.ENV_DROPPED_PREFIXES == ("OTEL_",)
    assert node_gate.ENV_DROPPED_KEYS == frozenset({"PYTHONPATH", "AGENT_OBSERVABILITY_ENABLED"})

    monkeypatch.setenv("INSTALL", "/x/install")
    assert node_gate._local_env(cache)["INSTALL"] == "/x/install", "a named INSTALL is kept"


def test_run_repo_without_install_runs_the_test_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path, {"test": "jest"})
    (repo / "node_modules").mkdir()
    recorder = Recorder()
    monkeypatch.setattr(node_gate, "_execute", recorder)

    result = run_repo(repo, plan(repo), "/usr/bin/docker", tmp_path / "npm")

    argv, kwargs = recorder.only
    assert argv[-3:] == ["sh", "-c", f"npm run test{JEST_JSON}"], "no leading `&&`"
    assert kwargs["timeout"] == DEFAULT_NODE_TIMEOUT_S, "the default cap"
    assert result.installed is True, "a skipped install still leaves node_modules in place"


def test_run_repo_timeout_keeps_partial_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path, {"test": "jest"})
    recorder = Recorder(timeout_output="partial\n")
    monkeypatch.setattr(node_gate, "_execute", recorder)

    result = run_repo(repo, plan(repo), LOCAL_RUNTIME, tmp_path / "npm", timeout_s=5)

    assert result.timed_out is True
    assert result.exit_code is None
    assert result.stdout == "partial\n"
    assert result.elapsed_s >= 0
    assert result.installed is False


def test_run_repo_timeout_without_output_reads_as_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path, {"test": "jest"})

    def no_output(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise processes.timed_out(argv, 5)

    monkeypatch.setattr(node_gate, "_execute", no_output)
    result = run_repo(repo, plan(repo), LOCAL_RUNTIME, tmp_path / "npm", timeout_s=5)
    assert result.timed_out is True and result.stdout == ""


def test_run_repo_installed_reads_node_modules_after_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path, {"test": "jest"})
    installing = Recorder(on_run=lambda: (repo / "node_modules").mkdir())
    monkeypatch.setattr(node_gate, "_execute", installing)
    assert run_repo(repo, plan(repo), "/usr/bin/docker", tmp_path / "npm").installed is True
    argv, _ = installing.only
    assert "node_modules" not in argv[-1], "the argv carries no sentinel to learn it"

    bare = _repo(tmp_path, {"test": "jest"}, name="bare")
    failing = Recorder(returncode=1, stdout="npm ERR! network\n")
    monkeypatch.setattr(node_gate, "_execute", failing)
    result = run_repo(bare, plan(bare), "/usr/bin/docker", tmp_path / "npm")
    assert result.installed is False and result.exit_code == 1


def test_run_repo_refuses_a_plan_without_a_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path, {"lint": "eslint ."}, name="quoting-service")
    recorder = Recorder()
    monkeypatch.setattr(node_gate, "_execute", recorder)
    with pytest.raises(ValueError, match="quoting-service"):
        run_repo(repo, plan(repo), LOCAL_RUNTIME, tmp_path / "npm")
    assert recorder.calls == [], "nothing runs"


# --- the one real container --------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.skipif(find_container_runtime() is None, reason="no container runtime")
def test_run_repo_in_a_real_container(tmp_path: Path) -> None:
    """A dependency-free repository whose `test` exits 0, in the real image: exit 0, `installed`
    (the `&&` chain reached the test - npm writes no `node_modules/` for an empty manifest),
    and every file the container wrote belongs to this user because
    the container ran as `--user <uid>:<gid>` - nothing to `chown` back (unlike the Maven gate)."""
    runtime = find_container_runtime()
    assert runtime is not None
    probe = processes.run(
        [runtime, "image", "inspect", NODE_IMAGE],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if probe.returncode != 0:
        pytest.skip(f"{NODE_IMAGE} is not pulled on this box (the suite never pulls)")

    repo = _repo(tmp_path, {"test": "node -e 'process.exit(0)'"}, name="tiny")
    cache = tmp_path / "npm-cache"
    result = run_repo(repo, plan(repo), runtime, cache, timeout_s=600)

    assert result.exit_code == 0, result.stdout
    assert result.timed_out is False
    assert result.installed is True
    owners = {path.stat().st_uid for path in repo.rglob("*")}
    owners |= {path.stat().st_uid for path in cache.rglob("*")}
    assert owners == {os.getuid()}, owners


# --- the installed flag of a dependency-free repository ------------------------------------------------


def test_exit_criteria_installed_flag_dependency_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The installed flag of a dependency-free repository."""

    def fake_run(
        exit_code: int | None, *, make_node_modules: bool
    ) -> Callable[..., subprocess.CompletedProcess[str]]:
        def _run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            repo_dir = Path(kwargs.get("cwd") or _repo_dir_of(argv))
            if make_node_modules:
                (repo_dir / "node_modules").mkdir(exist_ok=True)
            if exit_code is None:
                raise processes.timed_out(argv, kwargs.get("timeout", 1), output="partial")
            return processes.completed(argv, exit_code, stdout="ok\n", stderr="")

        return _run

    def _repo_dir_of(argv: list[str]) -> str:
        # the container argv mounts `<repo_dir>:/ws`
        for arg in argv:
            if arg.endswith(":/ws"):
                return arg[: -len(":/ws")]
        raise AssertionError(argv)

    cases = [
        (
            0,
            False,
            True,
            "exit 0 without node_modules: the chain reached the test, the install ran",
        ),
        (
            1,
            False,
            False,
            "exit 1 without node_modules: an install failure or a failing dependency-free repo",
        ),
        (1, True, True, "exit 1 with node_modules: the install succeeded, the tests failed"),
        (None, False, False, "a timeout without node_modules"),
    ]
    for exit_code, make_node_modules, expected, why in cases:
        repo = _repo(tmp_path, {"test": "node -e 0"}, name=f"r{exit_code}-{make_node_modules}")
        monkeypatch.setattr(
            node_gate, "_execute", fake_run(exit_code, make_node_modules=make_node_modules)
        )
        result = run_repo(repo, plan(repo), LOCAL_RUNTIME, tmp_path / "cache", timeout_s=5)
        assert result.installed is expected, why
    # nothing to install: true whatever the exit
    repo = _repo(tmp_path, {"test": "node -e 0"}, name="noinstall")
    (repo / "node_modules").mkdir()
    no_install = plan(repo)
    assert no_install.install is None
    (repo / "node_modules").rmdir()
    monkeypatch.setattr(node_gate, "_execute", fake_run(1, make_node_modules=False))
    assert (
        run_repo(repo, no_install, LOCAL_RUNTIME, tmp_path / "cache", timeout_s=5).installed is True
    )
