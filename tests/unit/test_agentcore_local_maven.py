"""The local Maven
runner and the corpus root.

On AgentCore there is no docker inside a session, so the orchestrator runs the Maven gate itself:
`maven.LOCAL_RUNTIME` is a sentinel beside the container runtime path - `_mvn` runs `mvn` as the
process user with `cwd` the worktree and `-Dmaven.repo.local=<m2>`, `restore_ownership` has nothing
to hand back and says so, and `run_gate`, `GateResult` and every parser are shared (`None`
means skipped). The docker branch builds its `docker run` argv. The corpus root moves with
`AA_CORPUS_CACHE`, read before `LOREKEEPER_CORPUS_DIR` in `corpus.cache_dir`, so `corpus_root`,
`ensure_corpus` and the gate's `.m2` beside it follow.

No Maven and no container is started: `maven.subprocess.run` is monkeypatched where the argv is
pinned, `maven._mvn` where the gate's verdict is.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import processes
from autonomous_agent.harness import corpus, maven
from tests.harness.launch_support import SAMPLE_CORPUS

_REPORT = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="C" tests="{n}">
{cases}
</testsuite>
"""


def _write_reports(worktree: Path, module: str, cases: dict[str, str]) -> None:
    """A surefire report tree shaped the way Maven writes one (the shape test_maven.py uses)."""
    out = worktree / module / "target" / "surefire-reports"
    out.mkdir(parents=True, exist_ok=True)
    body = []
    for name, outcome in cases.items():
        if outcome == "pass":
            body.append(f'  <testcase classname="C" name="{name}"/>')
        else:
            body.append(f'  <testcase classname="C" name="{name}"><failure>x</failure></testcase>')
    (out / "TEST-C.xml").write_text(
        _REPORT.format(n=len(cases), cases="\n".join(body)), encoding="utf-8"
    )


def _record_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[list[str]], list[dict[str, Any]]]:
    """Replace `maven.subprocess.run` with a recorder of argv and keyword arguments."""
    argvs: list[list[str]] = []
    kwargs_seen: list[dict[str, Any]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        argvs.append(list(cmd))
        kwargs_seen.append(dict(kwargs))
        return processes.completed(cmd, 0, stdout="[INFO] BUILD SUCCESS", stderr="")

    monkeypatch.setattr(maven.processes, "run", fake_run)
    return argvs, kwargs_seen


def test_local_runtime_runs_mvn_in_the_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`LOCAL_RUNTIME` runs `mvn` itself: no container, the process user, `cwd` the worktree, the
    repository pointed at `m2` through `-Dmaven.repo.local` (the bind mount's replacement), the same
    `subprocess.run` keywords the docker branch passes, and `m2` created before the call."""
    assert maven.LOCAL_RUNTIME == "local"
    argvs, kwargs_seen = _record_runs(monkeypatch)
    worktree = tmp_path / "wt-x-1"
    worktree.mkdir()
    m2 = tmp_path / ".m2"
    assert not m2.exists()

    proc = maven._mvn(worktree, ("ts-a", "ts-b"), m2, 123, maven.LOCAL_RUNTIME)

    assert proc.returncode == 0
    assert argvs == [
        [
            "mvn",
            "-B",
            "-fae",
            f"-Dmaven.repo.local={m2}",
            "-pl",
            "ts-a,ts-b",
            "-am",
            "test",
        ]
    ]
    assert kwargs_seen == [
        {"cwd": worktree, "capture_output": True, "text": True, "timeout": 123, "check": False}
    ]
    assert maven.MAVEN_IMAGE not in argvs[0], "no image: the gate runs in this process's container"
    assert m2.is_dir(), "the local repository is created before Maven is asked to use it"


def test_docker_argv_is_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Any runtime other than the sentinel builds the `docker run` argv literally, with its
    `subprocess.run` keywords and no `cwd`."""
    argvs, kwargs_seen = _record_runs(monkeypatch)
    worktree = tmp_path / "wt-a-1"
    worktree.mkdir()
    m2 = tmp_path / ".m2"

    maven._mvn(worktree, ("ts-a", "ts-b"), m2, 60, "/usr/bin/docker")

    assert argvs == [
        [
            "/usr/bin/docker",
            "run",
            "--rm",
            "-v",
            f"{worktree}:/ws",
            "-v",
            f"{m2}:/root/.m2",
            "-w",
            "/ws",
            "maven:3.9.9-amazoncorretto-21",
            "mvn",
            "-B",
            "-fae",
            "-pl",
            "ts-a,ts-b",
            "-am",
            "test",
        ]
    ]
    assert kwargs_seen == [{"capture_output": True, "text": True, "timeout": 60, "check": False}]
    assert m2.is_dir()


def test_restore_ownership_skips_locally(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing root-owned was written - `mvn` ran as this process - so there is nothing to hand back:
    the verdict names why and no process runs. `None` keeps its own verdict."""
    argvs, _ = _record_runs(monkeypatch)

    assert maven.restore_ownership(tmp_path, maven.LOCAL_RUNTIME) == "skipped: local runner"
    assert maven.restore_ownership(tmp_path, maven.LOCAL_RUNTIME, uid=0, gid=0) == (
        "skipped: local runner"
    )
    assert argvs == [], "the local verdict runs no process"
    assert maven.restore_ownership(tmp_path, None) == "skipped: no runtime"
    assert argvs == []


def test_run_gate_over_the_local_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`run_gate` passes the sentinel through: it reaches `_mvn` as the runtime and the verdict it reads
    from the surefire tree is the same `GateResult` a container runtime yields - `ran`, `compiled`,
    the differential against the baseline. `None` means skipped."""
    runtimes_seen: list[str] = []

    def fake_mvn(
        worktree: Path, modules: tuple[str, ...], m2: Path, timeout_s: int, runtime: str
    ) -> subprocess.CompletedProcess[str]:
        runtimes_seen.append(runtime)
        _write_reports(worktree, modules[0], {"ok": "pass", "broke": "fail", "fresh": "pass"})
        return subprocess.CompletedProcess(["mvn"], 0, stdout="[INFO] BUILD SUCCESS", stderr="")

    monkeypatch.setattr(maven, "_mvn", fake_mvn)
    baseline = {"C#ok": "pass", "C#broke": "fail", "C#fresh": "fail"}

    wt_local = tmp_path / "wt-local"
    wt_local.mkdir()
    local = maven.run_gate(wt_local, ("ts-a",), tmp_path / ".m2", 60, baseline, maven.LOCAL_RUNTIME)

    assert isinstance(local, maven.GateResult)
    assert local.ran is True
    assert local.compiled is True
    assert local.tests_total == 3
    assert local.current_failures == 1
    assert local.regressions == []
    assert local.newly_passing == ["C#fresh"]
    # No Reactor Summary in a single-module build's output, so `built` is `unknown` - never coerced
    # to success - and the per-module view still carries the module's own test count.
    assert local.by_service["ts-a"]["built"] == maven.BUILT_UNKNOWN
    assert local.by_service["ts-a"]["tests"] == 3
    assert local.by_service["ts-a"]["regressions"] == []

    wt_docker = tmp_path / "wt-docker"
    wt_docker.mkdir()
    contained = maven.run_gate(
        wt_docker, ("ts-a",), tmp_path / ".m2", 60, baseline, "/usr/bin/docker"
    )
    assert contained == local, "the runtime is where Maven runs, not what the gate concludes"
    assert runtimes_seen == [maven.LOCAL_RUNTIME, "/usr/bin/docker"]

    skipped = maven.run_gate(wt_local, ("ts-a",), tmp_path / ".m2", 60, baseline, None)
    assert skipped.ran is False
    assert "skipped" in skipped.summary
    assert runtimes_seen == [maven.LOCAL_RUNTIME, "/usr/bin/docker"], "None never reaches _mvn"


def test_corpus_cache_env_wins() -> None:
    """`AA_CORPUS_CACHE` names the corpus cache on AgentCore (the EFS path every session sees);
    it is read before the sibling harness's `LOREKEEPER_CORPUS_DIR`, which keeps its place, and the
    default keeps its expansion. An empty value is unset, as the existing variable's is. `corpus_root`
    - and through it `ensure_corpus` and the gate's `.m2` beside it - follows the same root."""
    assert corpus.CORPUS_CACHE_ENV == "AA_CORPUS_CACHE"
    assert corpus.CORPUS_DIR_ENV == "LOREKEEPER_CORPUS_DIR"

    both = {"AA_CORPUS_CACHE": "/mnt/aa/corpora", "LOREKEEPER_CORPUS_DIR": "/x"}
    assert corpus.cache_dir(both) == Path("/mnt/aa/corpora")
    assert corpus.cache_dir({"LOREKEEPER_CORPUS_DIR": "/x"}) == Path("/x")
    assert corpus.cache_dir({"AA_CORPUS_CACHE": "", "LOREKEEPER_CORPUS_DIR": "/x"}) == Path("/x")
    assert corpus.cache_dir({}) == Path(corpus.DEFAULT_CORPUS_DIR).expanduser()
    assert corpus.cache_dir({}).is_absolute(), "the default is expanded, not left as ~"
    assert corpus.cache_dir({"AA_CORPUS_CACHE": "~/corpora"}) == Path("~/corpora").expanduser()

    assert corpus.corpus_root(SAMPLE_CORPUS, both) == Path("/mnt/aa/corpora") / SAMPLE_CORPUS.name
