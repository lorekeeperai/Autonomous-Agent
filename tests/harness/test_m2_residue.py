"""The gate repository's residue sweep before every baseline.

The gate's shared Maven repository (`gate.m2 = <corpus>/../.m2`, `/mnt/aa/corpora/.m2` on AgentCore)
must hold dependencies only: a corpus module someone `mvn install`ed there - `ts-*.jar`, `org/services/`,
`fdse/microservice/` - is resolved by every later build in the gate and in Lorekeeper's `ab.py` alike.
A session can run `mvn … install` into the gate repository. These pin the automated rule:
`autonomous_agent.harness.maven.find_m2_residue` / `sweep_m2_residue` remove exactly the three residue shapes and leave a
dependency jar, and `autonomous_agent.harness.arm_run.sweep_gate_residue` - the seam `_run_task` calls right before
`baseline_outcomes` - prints the `gate m2 residue:` line, marks `gate.m2_residue` in the activity log and
returns the `gate_m2_residue` run-meta record. A dry run never sweeps. The seam sweeps
`gate_repository_root(gate)`: `gate.m2` itself under the
orchestrator's `maven.LOCAL_RUNTIME` (the gate passes `-Dmaven.repo.local=<gate.m2>`), `gate.m2/repository`
under a container runtime (the directory is mounted at `/root/.m2`).

Everything runs on a fixture repository under `tmp_path`; nothing here reads `~/.cache/lorekeeper-corpora`.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from autonomous_agent.harness import activity_log
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import Gate
from autonomous_agent.harness.arm_run import (
    RUN_META_NAME,
    _write_run_meta,
    gate_repository_root,
    sweep_gate_residue,
)
from autonomous_agent.harness.maven import (
    LOCAL_RUNTIME,
    RESIDUE_DIRS,
    RESIDUE_JAR_GLOB,
    SweepReport,
    find_m2_residue,
    sweep_m2_residue,
)
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_TASK, register_sample_task
from tests.harness.preflight_fakes import stub_pre_spend_probes

#: The three residue shapes, as relative paths of a fixture repository, and the
#: dependency jar the sweep must leave alone.
_MODULE_JAR = "fdse/microservice/ts-x/1.0/ts-x-1.0.jar"
_COMMON_POM = "org/services/ts-common/0.1.0/ts-common-0.1.0.pom"
_COMMON_JAR = "org/services/ts-common/0.1.0/ts-common-0.1.0.jar"
_STRAY_JAR = "com/example/ts-y.jar"
_DEPENDENCY_JAR = "org/springframework/spring-core/6.1.0/spring-core-6.1.0.jar"
_RESIDUE = ("fdse/microservice", "org/services", _STRAY_JAR)


def _populate(repository: Path) -> Path:
    """Place the three residue shapes and one dependency jar directly under `repository`."""
    for rel in (_MODULE_JAR, _COMMON_POM, _COMMON_JAR, _STRAY_JAR, _DEPENDENCY_JAR):
        path = repository / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"PK\x03\x04 fixture")
    return repository


def _fixture_repository(root: Path) -> Path:
    """A `repository/` holding the three residue shapes and one dependency jar."""
    return _populate(root / "repository")


def _relative(repository: Path, paths: list[Path]) -> list[str]:
    return [path.relative_to(repository).as_posix() for path in paths]


def test_find_and_sweep_remove_exactly_the_residue_shapes(tmp_path: Path) -> None:
    """The two residue directories and the stray jar are found and removed, as three paths (a jar inside
    a residue directory rides the directory); the dependency jar is kept; an absent repository is `[]`
    and sweeps nothing without raising."""
    assert RESIDUE_JAR_GLOB == "ts-*.jar"
    assert RESIDUE_DIRS == ("org/services", "fdse/microservice")
    repository = _fixture_repository(tmp_path)

    found = find_m2_residue(repository)
    assert sorted(_relative(repository, found)) == sorted(_RESIDUE)
    assert all(path.is_absolute() for path in found)

    report = sweep_m2_residue(repository)
    assert isinstance(report, SweepReport)
    assert sorted(_relative(repository, report.removed)) == sorted(_RESIDUE)
    assert report.failed == []
    assert not (repository / "fdse" / "microservice").exists()
    assert not (repository / "org" / "services").exists()
    assert not (repository / _STRAY_JAR).exists()
    assert (repository / _DEPENDENCY_JAR).exists(), "a dependency jar is never residue"
    assert (repository / "org" / "springframework").is_dir()
    # Idempotent: a clean repository has nothing to find.
    assert find_m2_residue(repository) == []
    assert sweep_m2_residue(repository) == SweepReport(removed=[], failed=[])

    absent = tmp_path / "nowhere" / "repository"
    assert find_m2_residue(absent) == []
    assert sweep_m2_residue(absent) == SweepReport(removed=[], failed=[])
    assert not absent.exists(), "the sweep creates nothing"


def test_the_sweep_report_reaches_the_run_meta_and_the_log_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sweep_gate_residue(repository, run_dir)`: the stderr line `gate m2 residue: <n> paths removed`
    followed by the removed paths (at most ten), the `gate.m2_residue` start/end marks in the run's
    activity log with `removed=<n>` on the end, and the record `_write_run_meta` stores under
    `gate_m2_residue` - `{"removed": [...relative paths...], "count": n, "failed": []}`; a meta
    written without one reads `None`."""
    repository = _fixture_repository(tmp_path)
    run_dir = tmp_path / "runs" / "t"
    run_dir.mkdir(parents=True)

    record = sweep_gate_residue(repository, run_dir)
    err = capsys.readouterr().err

    assert record == {"removed": sorted(_RESIDUE), "count": 3, "failed": []}
    lines = err.splitlines()
    assert lines[0] == "gate m2 residue: 3 paths removed"
    assert [line.strip() for line in lines[1:4]] == sorted(_RESIDUE)
    assert (repository / _DEPENDENCY_JAR).exists()

    events = [e for e in activity_log.read_events(run_dir) if e.step == "gate.m2_residue"]
    assert [e.phase for e in events] == ["start", "end"]
    assert all(e.actor == "harness" for e in events)
    assert events[1].data == {"removed": "3"}

    task = SAMPLE_TASK
    corpus = SAMPLE_CORPUS
    for run, residue in ((tmp_path / "with", record), (tmp_path / "without", None)):
        run.mkdir()
        _write_run_meta(
            run,
            started_at=0.0,
            task=task,
            corpus=corpus,
            gate=Gate(enabled=False),
            model=None,
            layout="mono",
            arms=("x",),
            timeouts={},
            deviations=[],
            gate_m2_residue=residue,
        )
        meta = json.loads((run / RUN_META_NAME).read_text(encoding="utf-8"))
        assert meta["gate_m2_residue"] == residue

    # At most ten paths follow the line, however many were removed; the record carries them all.
    crowded = tmp_path / "crowded" / "repository"
    for index in range(12):
        jar = crowded / "com" / f"m{index:02d}" / f"ts-{index:02d}.jar"
        jar.parent.mkdir(parents=True)
        jar.write_bytes(b"PK")
    record = sweep_gate_residue(crowded, run_dir)
    err = capsys.readouterr().err
    assert record["count"] == 12 and len(record["removed"]) == 12
    lines = [line for line in err.splitlines() if line.strip()]
    assert lines[0] == "gate m2 residue: 12 paths removed"
    assert len(lines) == 1 + 10
    assert all(line.strip().endswith(".jar") for line in lines[1:])


def test_the_dry_run_path_never_sweeps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real `_run_task` on `--dry-run` with a gate that is enabled and has a runtime - the one guard
    left is the dry run - reaches its exit 4 without calling the sweep or the baseline, and the run-meta
    it writes carries `gate_m2_residue: null`."""
    from autonomous_agent.harness.abx_harness import LorekeeperHealth

    corpus_dir = tmp_path / "corpus"
    (corpus_dir / ".git").mkdir(parents=True)
    register_sample_task(monkeypatch)
    stub_pre_spend_probes(monkeypatch)
    monkeypatch.setattr(abx_benchmark, "corpus_root", lambda corpus: corpus_dir)
    monkeypatch.setattr(abx_benchmark, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(abx_benchmark, "find_container_runtime", lambda explicit=None: "docker")
    ok = LorekeeperHealth(True, "ok", 10, 47, 0.1)
    monkeypatch.setattr(abx_benchmark, "lorekeeper_health_check", lambda arms, **kw: ok)

    def no_sweep(*args: object, **kwargs: object) -> None:
        pytest.fail("the dry run swept the gate repository")

    def no_baseline(*args: object, **kwargs: object) -> None:
        pytest.fail("the dry run computed a baseline")

    monkeypatch.setattr(abx_benchmark, "sweep_gate_residue", no_sweep)
    monkeypatch.setattr(abx_benchmark, "baseline_outcomes", no_baseline)

    code = abx_benchmark.main(
        [
            "--tasks",
            SAMPLE_TASK.id,
            "--corpus",
            SAMPLE_TASK.corpus,
            "--arm",
            "a",
            "--dry-run",
            "--run-id",
            "t",
            "--report",
            str(tmp_path / "r.md"),
        ]
    )

    assert code == 4
    meta = json.loads((tmp_path / "runs" / "t" / RUN_META_NAME).read_text(encoding="utf-8"))
    assert meta["gate_enabled"] is True and meta["gate_runtime"] == "docker"
    assert meta["gate_m2_residue"] is None


def test_exit_criteria_gate_residue_sweep_root(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`gate_repository_root(gate)`
    is `gate.m2` under `maven.LOCAL_RUNTIME` - the gate's own `-Dmaven.repo.local=<gate.m2>` makes
    that directory the repository root - and `gate.m2 / "repository"` under any container runtime
    (the directory is mounted at `/root/.m2`); residue placed directly under a local-runtime root is
    found and removed by the seam; and `_run_task` hands the seam that root, pinned by AST the way the
    file's other `_run_task` obligations are."""
    m2 = tmp_path / ".m2"
    local = Gate(enabled=True, runtime=LOCAL_RUNTIME, m2=m2)
    assert gate_repository_root(local) == m2
    for runtime in ("docker", "podman"):
        contained = Gate(enabled=True, runtime=runtime, m2=m2)
        assert gate_repository_root(contained) == m2 / "repository"
    assert isinstance(gate_repository_root(local), Path)

    # Residue written where the local-runtime gate resolves it - directly under `gate.m2`. Swept at
    # the container root it is missed (`gate.m2/repository` does not exist there: `0 paths
    # removed`). Swept at the root the predicate names it is removed; the dependency jar
    # stays.
    _populate(m2)
    run_dir = tmp_path / "runs" / "t"
    run_dir.mkdir(parents=True)
    missed = sweep_gate_residue(gate_repository_root(contained), run_dir)
    assert missed == {"removed": [], "count": 0, "failed": []}
    assert capsys.readouterr().err.splitlines()[0] == "gate m2 residue: 0 paths removed"
    assert (m2 / _MODULE_JAR).exists() and (m2 / _STRAY_JAR).exists()
    record = sweep_gate_residue(gate_repository_root(local), run_dir)
    assert record == {"removed": sorted(_RESIDUE), "count": 3, "failed": []}
    assert capsys.readouterr().err.splitlines()[0] == "gate m2 residue: 3 paths removed"
    assert not (m2 / "fdse" / "microservice").exists()
    assert not (m2 / "org" / "services").exists()
    assert not (m2 / _STRAY_JAR).exists()
    assert (m2 / _DEPENDENCY_JAR).exists(), "a dependency jar is never residue"

    # The wiring: `_run_task`'s one call to the seam passes `gate_repository_root(gate)`.
    tree = ast.parse(Path(str(abx_benchmark.__file__)).read_text(encoding="utf-8"))
    run_task = next(
        fn for fn in tree.body if isinstance(fn, ast.FunctionDef) and fn.name == "_run_task"
    )
    sweeps = [
        node
        for node in ast.walk(run_task)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "sweep_gate_residue"
    ]
    assert len(sweeps) == 1, "the sweep runs once per task"
    (sweep,) = sweeps
    root_arg = sweep.args[0]
    assert isinstance(root_arg, ast.Call) and isinstance(root_arg.func, ast.Name)
    assert root_arg.func.id == "gate_repository_root"
    assert [ast.unparse(arg) for arg in root_arg.args] == ["gate"] and not root_arg.keywords
