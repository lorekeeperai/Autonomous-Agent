"""Gate selection in the harness.

`abx_harness.Gate` carries `toolchain` (`maven`, the default, or `node`), `npm` (the shared install
cache `<cache>/.npm`, the Node counterpart of `gate.m2`) and `pins` (`{repo: Member}`), so one object
still describes the whole gate. `_apply_node_gate(trial, repos, task, gate, run_dir, arm, trial_n)`
runs `node_gate.run_node_gate` under `GATE_LOCK` over copies of the arm's clones at
`run_dir/gate-<arm>-<trial>/` (removed afterwards), asks `baseline_outcomes_node` for each
repository's baseline lazily (`runs/_baselines`, `gate.pins[repo]`, `gate.npm`) and records the
verdict exactly as `_apply_gate` does; `run_multirepo_trial` calls it instead of the Maven
reassembly when `gate.toolchain == "node"` - no `mono-<arm>-<trial>` worktree, no `JAVA21_OVERLAY`
- and `_apply_gate` itself is byte-identical (pinned by hash). Both entry points replace the upfront
Maven baseline by one stderr line for a Node corpus, create `<cache>/.npm`, record `corpus` and
`toolchain` in run-meta, add the dated Node deviation, accept `--gate-timeout` as an alias of
`--maven-timeout`, and `--rerender-from` reads a run-meta without `toolchain` as `maven`.

The fixture is three tiny repositories (`alpha`/`beta`/`gamma`, a `package.json` naming
`@mojaloop/<name>`) served over `file://` and materialised by the real `ensure_corpus` into a tmp
`AA_CORPUS_CACHE`, the pattern of `test_multirepo_polyrepo.py`. Nothing here installs or tests any
Node package: `run_node_gate` and `baseline_outcomes_node` are faked at the harness's seams, the
driver of `abx_benchmark.main` calls `stub_pre_spend_probes`, and the Maven baseline and residue
sweep are re-faked to raise wherever a Node corpus must never reach them.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import corpus as corpus_module
from autonomous_agent.harness.abx_harness import (
    GATE_LOCK,
    LOREKEEPER_FIRST_DEVIATION,
    Gate,
    Trial,
    _apply_gate,
    append_journal,
    contained_arms_deviation,
)
from autonomous_agent.harness.arm_run import (
    _deviations_for,
    _rerender,
    _write_run_meta,
    build_parser,
)
from autonomous_agent.harness.corpus import CORPUS_CACHE_ENV
from autonomous_agent.harness.gate_slots import GateSlots
from autonomous_agent.harness.maven import DEFAULT_MAVEN_TIMEOUT_S, GateResult
from autonomous_agent.harness.node_gate import BaselineMemory
from tests.harness import node_gate_polyrepo_support
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_TASK, register_sample_task
from tests.harness.node_gate_polyrepo_support import (
    CORPUS_NAME,
    TASK_ID,
    Polyrepo,
    _task,
)
from tests.harness.preflight_fakes import stub_pre_spend_probes

#: The fixture, collected under this module too.
polyrepo = node_gate_polyrepo_support.polyrepo


#: The stderr line, verbatim, for the runtime the pre-spend stub answers.
NODE_GATE_LINE = (
    "gate: docker node — baselines per touched repository at gate time "
    "(runs/_baselines/node-baseline-*.json)"
)
#: The dated deviation sentence, verbatim.
NODE_DEVIATION = (
    "Node runs (02/11/2026): the gate is the Node differential gate (node_gate.py) over the "
    "repositories the arm touched, baselines per repository at gate time; a new figure generation, "
    "never pooled with Maven rows"
)
#: sha256 of `inspect.getsource(abx_harness._apply_gate)`: the Maven path is pinned byte for byte.
#: `_apply_gate` takes `GATE_LOCK.slot()` and records `wait_s`/`width`; the modules the arm added to
#: the reactor are passed as `added=`; the arm's patch arrives as `diff=` and the pin's modules it
#: touches are passed as `touched=` (named `not_run`, never run); the baseline's module record is
#: passed as `baseline_modules=` (`None` for a baseline cached without one); a task that declares
#: no modules, on a gate that can compute a baseline when asked, goes to `_apply_gate_on_changed`.
APPLY_GATE_SHA256 = "a2acf71d2885963d38ec88c5c04f52f580c5c7834e573554a85df165151c3d77"


class _Stop(Exception):
    """Raised by a re-faked step that must not be reached."""


def _stop(*args: object, **kwargs: object) -> None:
    raise _Stop


def _held_by_another_thread(lock: GateSlots) -> bool:
    """Whether `lock` is held, probed from a thread that is not the caller's."""
    seen: list[bool] = []

    def probe() -> None:
        got = lock.acquire(timeout=0.05)
        seen.append(not got)
        if got:
            lock.release()

    t = threading.Thread(target=probe)
    t.start()
    t.join()
    return seen[0]


# --- Gate ------------------------------------------------------------------------------------------------


def test_gate_defaults_are_the_maven_ones() -> None:
    gate = Gate(enabled=True)
    assert gate.toolchain == "maven"
    assert gate.npm is None
    assert gate.pins == {}
    # And the Maven fields are what they were.
    assert gate.runtime is None and gate.m2 is None
    assert gate.baseline == {} and gate.timeout_s == DEFAULT_MAVEN_TIMEOUT_S


# --- _apply_node_gate ----------------------------------------------------------------------------------


@dataclass
class NodeGateDrive:
    """One `_apply_node_gate` call against faked `run_node_gate`/`baseline_outcomes_node`."""

    trial: Trial
    gate: Gate
    repos: dict[str, Path]
    run_dir: Path
    gate_dir: Path
    #: Every `run_node_gate` call's keyword view, plus `lock_held` as seen from another thread.
    calls: list[dict[str, Any]] = field(default_factory=list)
    #: Every `baseline_outcomes_node` call's positional arguments.
    baselines: list[tuple[Any, ...]] = field(default_factory=list)
    #: ... and its keyword arguments (`memory=gate.baseline_memory`).
    baseline_kwargs: list[dict[str, Any]] = field(default_factory=list)


def _drive_node_gate(
    polyrepo: Polyrepo,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    result: GateResult | None = None,
    raises: Exception | None = None,
    enabled: bool = True,
    arm: str = "b",
    trial_n: int = 1,
    scratch: Path | None = None,
) -> NodeGateDrive:
    monkeypatch.setenv(CORPUS_CACHE_ENV, str(polyrepo.cache))
    monkeypatch.setitem(corpus_module.REGISTRY, CORPUS_NAME, polyrepo.corpus)
    run_dir = tmp_path / "runs" / "t"
    run_dir.mkdir(parents=True)
    gate = Gate(
        enabled=enabled,
        runtime="docker",
        toolchain="node",
        npm=polyrepo.cache / ".npm",
        pins={p.name: p for p in polyrepo.corpus.members},
        timeout_s=123,
        scratch=scratch,
    )
    repos = {"alpha": tmp_path / "wt" / "alpha", "beta": tmp_path / "wt" / "scratch" / "beta"}
    drive = NodeGateDrive(
        trial=Trial(task_id=TASK_ID, arm=arm, trial=trial_n, status="ok", layout="multirepo"),
        gate=gate,
        repos=repos,
        run_dir=run_dir,
        gate_dir=(scratch or run_dir) / f"gate-{arm}-{trial_n}",
    )

    def fake_baseline(*args: Any, **kwargs: Any) -> dict[str, str]:
        drive.baselines.append(args)
        drive.baseline_kwargs.append(kwargs)
        return {"alpha::s::t": "pass"}

    def fake_run_node_gate(
        repos_: Any,
        pins: Any,
        baseline_for: Any,
        gate_dir: Path,
        runtime: Any,
        npm_cache: Any,
        timeout_s: Any,
        progress: Any = None,
        baseline_source_for: Any = None,  # the source each baseline was read from
        baseline_recompute: Any = None,  # asks for a cached baseline again
        baseline_tail_for: Any = None,  # the closing lines each baseline kept
    ) -> GateResult:
        # The real gate copies each repository under `gate_dir/<repo>`; leave the same footprint so
        # the caller's removal is observable.
        (gate_dir / "alpha").mkdir(parents=True)
        (gate_dir / "alpha" / "package.json").write_text("{}", encoding="utf-8")
        # The real gate reports each repository's start and end and each
        # baseline computation through `progress`; replay one repository's four events so the
        # caller's stderr lines are observable.
        if progress is not None:
            progress("alpha", "start", {})
            progress("alpha", "baseline_start", {})
            progress("alpha", "baseline_end", {"tests": 1, "elapsed_s": 3.2})
            progress(
                "alpha",
                "end",
                {"built": "failure", "tests": 3, "elapsed_s": 75.5, "source": "junit"},
            )
        drive.calls.append(
            {
                "repos": repos_,
                "pins": pins,
                "gate_dir": gate_dir,
                "runtime": runtime,
                "npm_cache": npm_cache,
                "timeout_s": timeout_s,
                "lock_held": _held_by_another_thread(GATE_LOCK),
                "progress": progress,
                "baseline_alpha": baseline_for("alpha"),
            }
        )
        if raises is not None:
            raise raises
        assert result is not None
        return result

    monkeypatch.setattr(abx_harness, "baseline_outcomes_node", fake_baseline)
    monkeypatch.setattr(abx_harness, "run_node_gate", fake_run_node_gate)
    abx_harness._apply_node_gate(drive.trial, repos, _task(), gate, run_dir, arm, trial_n)
    return drive


def _result() -> GateResult:
    return GateResult(
        ran=True,
        compiled=True,
        tests_total=3,
        baseline_failures=0,
        current_failures=1,
        regressions=["alpha::s::t2"],
        newly_passing=[],
        summary="1 repositories; 3 tests; 1 failing; 1 regressions",
        by_service={
            "alpha": {
                "built": "failure",
                "compiled": True,
                "tests": 3,
                "failures": 1,
                "regressions": ["alpha::s::t2"],
                "newly_passing": [],
                "source": "junit",
                "elapsed_s": 1.5,
            }
        },
    )


def test_apply_node_gate_records_like_apply_gate(
    polyrepo: Polyrepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _result()
    drive = _drive_node_gate(polyrepo, tmp_path, monkeypatch, result=result)
    score = drive.trial.score

    assert score.gate_ran is True
    assert score.compiled is True
    assert score.regressions == ["alpha::s::t2"]
    assert score.gate_summary == result.summary
    # The slot's `wait_s`/`width` ride beside `GateResult.as_dict()`.
    assert _without_slot(score.detail["gate"]) == result.as_dict()
    assert score.detail["gate"]["width"] == 1 and score.detail["gate"]["wait_s"] >= 0.0
    assert "gate_error" not in score.detail

    # Exactly the record `_apply_gate` writes for the same verdict: the two paths differ in what
    # they run, never in what they journal (the measured `wait_s` aside).
    monkeypatch.setattr(abx_harness, "run_gate", lambda *a, **k: result)
    maven = Trial(task_id=TASK_ID, arm="b", trial=1, status="ok", layout="multirepo")
    _apply_gate(maven, tmp_path / "mono", _task(), Gate(enabled=True, runtime="docker"))
    assert maven.score.detail["gate"]["width"] == 1 and maven.score.detail["gate"]["wait_s"] >= 0.0
    maven.score.detail["gate"]["wait_s"] = score.detail["gate"]["wait_s"]
    # Both rows carry the slot's two moments, each its own.
    for key in ("gate_requested_at", "gate_started_at"):
        assert maven.score.detail["gate"][key] >= score.detail["gate"][key]
        maven.score.detail["gate"][key] = score.detail["gate"][key]
    # The Node row alone names the baselines it asked for, per repository.
    assert set(score.detail["gate"].pop("baselines")) == {"alpha"}
    # ... and the parts whose tests cannot run on the platform - none here.
    assert score.detail["gate"].pop("ungated") == []
    assert maven.score.as_dict() == score.as_dict()

    # The one call: the harness's repositories and pins, the gate copies under the run directory,
    # the gate's runtime, cache and cap.
    assert len(drive.calls) == 1
    call = drive.calls[0]
    assert call["repos"] == drive.repos
    assert call["pins"] == drive.gate.pins
    assert call["gate_dir"] == drive.run_dir / "gate-b-1"
    assert call["runtime"] == "docker"
    assert call["npm_cache"] == drive.gate.npm == polyrepo.cache / ".npm"
    assert call["timeout_s"] == 123
    # `baseline_for(repo)` is `baseline_outcomes_node` over the corpus root, the repository's pin,
    # `runs/_baselines`, the gate's runtime, cache and cap - lazily, per repository.
    assert call["baseline_alpha"] == {"alpha::s::t": "pass"}
    assert drive.baselines == [
        (
            polyrepo.root,
            drive.gate.pins["alpha"],
            drive.run_dir.parent / "_baselines",
            "docker",
            polyrepo.cache / ".npm",
            123,
        )
    ]
    assert not drive.gate_dir.exists(), "the gate copies are removed after the gate"


def test_apply_node_gate_exception_is_recorded_not_raised(
    polyrepo: Polyrepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drive = _drive_node_gate(
        polyrepo, tmp_path, monkeypatch, raises=RuntimeError("npm ci exploded")
    )
    score = drive.trial.score

    assert score.gate_summary == "gate could not run: RuntimeError: npm ci exploded"
    assert score.detail["gate_error"] == "RuntimeError: npm ci exploded"
    assert score.gate_ran is False
    assert score.compiled is None, "nothing judged the copies, so no compile verdict either way"
    assert score.no_regressions is False
    assert "gate" not in score.detail
    assert not drive.gate_dir.exists(), "removed on the failure path too"
    assert not _held_by_another_thread(GATE_LOCK), "released afterwards"


def test_apply_node_gate_skipped_when_disabled(
    polyrepo: Polyrepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(abx_harness, "baseline_outcomes_node", _stop)
    monkeypatch.setattr(abx_harness, "run_node_gate", _stop)
    monkeypatch.setattr(abx_harness, "get_corpus", _stop)
    gate = Gate(enabled=False, toolchain="node", pins={p.name: p for p in polyrepo.corpus.members})
    trial = Trial(task_id=TASK_ID, arm="a", trial=1, status="ok", layout="multirepo")
    run_dir = tmp_path / "runs" / "t"
    run_dir.mkdir(parents=True)

    abx_harness._apply_node_gate(
        trial, {"alpha": tmp_path / "alpha"}, _task(), gate, run_dir, "a", 1
    )

    assert trial.score.gate_summary == "--skip-maven: validation gate not run"
    assert trial.score.gate_ran is False and trial.score.compiled is None
    assert trial.score.no_regressions is False
    assert not (run_dir / "gate-a-1").exists()


def test_apply_node_gate_holds_the_gate_lock(
    polyrepo: Polyrepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drive = _drive_node_gate(polyrepo, tmp_path, monkeypatch, result=_result())
    assert [c["lock_held"] for c in drive.calls] == [True]
    assert not _held_by_another_thread(GATE_LOCK), "released afterwards"


def test_apply_node_gate_hands_the_gates_memory_to_the_baseline(
    polyrepo: Polyrepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The `baseline_for`
    closure passes the run's `Gate.baseline_memory` as the `memory=` keyword, so the second and
    third arms' gates of one run read a repository's unusable verdict instead of installing again;
    every `Gate` owns an empty memory of its own - one per run, never shared between two."""
    drive = _drive_node_gate(polyrepo, tmp_path, monkeypatch, result=_result())

    assert isinstance(drive.gate.baseline_memory, BaselineMemory)
    assert len(drive.baseline_kwargs) == 1
    assert list(drive.baseline_kwargs[0]) == ["memory", "progress", "work_dir"]
    assert (
        drive.baseline_kwargs[0]["work_dir"] is None
    ), "no scratch: the clone goes under _baselines"
    assert drive.baseline_kwargs[0]["memory"] is drive.gate.baseline_memory

    first, second = Gate(enabled=True), Gate(enabled=True)
    assert isinstance(first.baseline_memory, BaselineMemory)
    assert len(first.baseline_memory) == 0 and len(second.baseline_memory) == 0
    assert first.baseline_memory is not second.baseline_memory, "one memory per run, not per class"


# --- run_multirepo_trial dispatch ---------------------------------------------------------------------


def _call_names(nodes: list[ast.stmt]) -> set[str]:
    return {
        n.func.id
        for node in nodes
        for n in ast.walk(node)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }


def _names(nodes: list[ast.stmt]) -> set[str]:
    return {n.id for node in nodes for n in ast.walk(node) if isinstance(n, ast.Name)}


def _is_attr(node: ast.expr, owner: str, attr: str) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == owner
        and node.attr == attr
    )


def _is_node_toolchain_test(test: ast.expr) -> bool:
    return (
        isinstance(test, ast.Compare)
        and _is_attr(test.left, "gate", "toolchain")
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Eq)
        and len(test.comparators) == 1
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value == "node"
    )


def test_multirepo_trial_dispatches_to_the_node_gate_without_reassembly() -> None:
    tree = ast.parse(Path(str(abx_harness.__file__)).read_text(encoding="utf-8"))
    # The multirepo trial body (`run_multirepo_trial` drives it).
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_multirepo_trial_phases"
    )
    branches = [
        n for n in ast.walk(fn) if isinstance(n, ast.If) and _is_node_toolchain_test(n.test)
    ]
    assert len(branches) == 1, "one dispatch on gate.toolchain == 'node'"
    branch = branches[0]

    maven_names = {"make_worktree", "_apply_gate", "remove_worktree"}
    body, orelse = _call_names(branch.body), _call_names(branch.orelse)
    assert "_apply_node_gate" in body
    assert not maven_names & body, "no reassembly on the Node path"
    assert "JAVA21_OVERLAY" not in _names(branch.body), "no Java overlay on the Node path"
    assert maven_names <= orelse, "the Maven reassembly is the else"
    assert "_apply_node_gate" not in orelse
    # The three Maven calls appear in the function only inside that else.
    whole = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in maven_names
    ]
    inside = [
        n
        for stmt in branch.orelse
        for n in ast.walk(stmt)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in maven_names
    ]
    assert len(whole) == len(inside) == 3
    # And the whole dispatch sits under `gate.enabled`, as the reassembly did.
    enabled = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.If) and _is_attr(n.test, "gate", "enabled") and branch in ast.walk(n)
    ]
    assert enabled, "the node dispatch is guarded by gate.enabled"
    # The repositories judged: the touched set plus the start repository.
    source = inspect.getsource(abx_harness._multirepo_trial_phases)
    assert "n in touched or n == task.start_repo" in source

    # `_apply_gate` is the Maven path, byte-identical.
    apply_gate = inspect.getsource(_apply_gate)
    assert (
        hashlib.sha256(apply_gate.encode("utf-8")).hexdigest() == APPLY_GATE_SHA256
    ), "`_apply_gate` changed; every recorded run was gated by the pinned text"
    assert "run_gate(" in apply_gate and "--skip-maven: validation gate not run" in apply_gate


# --- abx_benchmark: the Node corpus run ---------------------------------------------------------------


def _benchmark_argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--corpus",
        CORPUS_NAME,
        "--tasks",
        TASK_ID,
        "--arm",
        "a",
        "--run-id",
        "t",
        "--report",
        str(tmp_path / "r.md"),
        *extra,
    ]


def _prepare_benchmark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, polyrepo: Polyrepo) -> None:
    """The fixture corpus in the registry, its task in `TASKS`, the cache, every pre-spend seam
    faked (the runtime answers `docker`), no other MCP server, `ensure_corpus` a stop (the corpus is
    present), and the two Maven-only steps a stop: a Node corpus never computes a Maven baseline nor
    sweeps a `.m2`."""
    monkeypatch.setenv(CORPUS_CACHE_ENV, str(polyrepo.cache))
    monkeypatch.setitem(corpus_module.REGISTRY, CORPUS_NAME, polyrepo.corpus)
    monkeypatch.setitem(abx_benchmark.TASKS, TASK_ID, _task())
    monkeypatch.setattr(abx_benchmark, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(abx_benchmark, "other_mcp_servers", lambda project=None: {})
    monkeypatch.delenv("AA_ARM_CACHE_BASELINE", raising=False)
    stub_pre_spend_probes(monkeypatch)
    monkeypatch.setattr(abx_benchmark, "ensure_corpus", _stop)
    monkeypatch.setattr(abx_benchmark, "baseline_outcomes", _stop)
    monkeypatch.setattr(abx_benchmark, "sweep_gate_residue", _stop)


def test_abx_benchmark_node_corpus_prints_the_gate_line_and_skips_the_baseline(
    polyrepo: Polyrepo,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare_benchmark(tmp_path, monkeypatch, polyrepo)
    assert not (polyrepo.cache / ".npm").exists()

    code = abx_benchmark.main(_benchmark_argv(tmp_path, "--dry-run"))

    assert code == 4
    err = capsys.readouterr().err
    assert NODE_GATE_LINE in err
    assert "computing the baseline" not in err, "no upfront Maven baseline for a Node corpus"
    assert "layout: 3 services on port" in err
    assert (polyrepo.cache / ".npm").is_dir(), "gate.npm = <cache>/.npm, created"
    meta = json.loads(
        (tmp_path / "runs" / "t" / abx_benchmark.RUN_META_NAME).read_text(encoding="utf-8")
    )
    assert meta["toolchain"] == "node"
    assert meta["corpus"] == CORPUS_NAME
    assert meta["layout"] == "multirepo"
    assert meta["gate_baseline"] == {}, "baselines are per repository, at gate time"
    assert meta["gate_runtime"] == "docker" and meta["gate_enabled"] is True
    assert NODE_DEVIATION in meta["deviations"]
    assert (
        "`--dry-run`: no model was invoked; no figure below reflects real work"
        in meta["deviations"]
    )


def test_maven_run_meta_and_deviations_are_unchanged(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_run_meta(
        run_dir,
        started_at=1.0,
        task=SAMPLE_TASK,
        corpus=SAMPLE_CORPUS,
        gate=Gate(enabled=False),
        model=None,
        layout="mono",
        arms=("a",),
        timeouts={"a": 1},
        deviations=[],
    )
    meta = json.loads((run_dir / abx_benchmark.RUN_META_NAME).read_text(encoding="utf-8"))
    assert meta["toolchain"] == "maven"
    assert meta["corpus"] == SAMPLE_CORPUS.name and meta["layout"] == "mono"

    kwargs: dict[str, Any] = {
        "arms": ["a", "b", "x"],
        "scheduling": "concurrent",
        "layout": "multirepo",
        "no_sandbox": False,
        "skip_maven": False,
        "dry_run": False,
    }
    maven = _deviations_for(**kwargs)
    assert maven == _deviations_for(toolchain="maven", **kwargs), "maven is the default"
    assert not any(d.startswith("Node runs") for d in maven)

    node = _deviations_for(toolchain="node", **kwargs)
    assert NODE_DEVIATION in node
    # The contained-arms sentence is rendered with the toolchain's cache clause
    # - `npm online` for node in place of the Maven clause - so that one sentence is re-rendered here;
    # nothing else differs and nothing moves.
    maven_clause, node_clause = contained_arms_deviation(None), contained_arms_deviation(
        None, toolchain="node"
    )
    assert maven_clause in maven and node_clause in node and maven_clause != node_clause
    re_rendered = [node_clause if d == maven_clause else d for d in maven]
    assert [
        d for d in node if d != NODE_DEVIATION
    ] == re_rendered, "one sentence added, one re-rendered, nothing moved"
    assert node.index(NODE_DEVIATION) < node.index(LOREKEEPER_FIRST_DEVIATION)
    assert node[-1] == maven[-1], "the scheduling sentence stays last"


# --- flags -------------------------------------------------------------------------------------------------


def _option_block(source: str, option: str) -> str:
    """The `ap.add_argument(...)` text declaring `option` in `source`."""
    start = source.index(f'"{option}"')
    return source[start : source.index("ap.add_argument(", start)]


def test_gate_timeout_is_an_alias_of_maven_timeout() -> None:
    parser = build_parser()
    assert parser.parse_args(["--gate-timeout", "4800"]).maven_timeout == 4800
    assert parser.parse_args(["--maven-timeout", "4800"]).maven_timeout == 4800
    assert parser.parse_args([]).maven_timeout == DEFAULT_MAVEN_TIMEOUT_S
    actions = {opt: a for a in parser._actions for opt in a.option_strings}
    assert actions["--gate-timeout"] is actions["--maven-timeout"], "one action, one destination"
    assert actions["--gate-timeout"].dest == "maven_timeout"
    assert "either toolchain" in (actions["--maven-timeout"].help or "")
    assert "Node" in (actions["--skip-maven"].help or ""), "--skip-maven means no gate, either one"

    source = inspect.getsource(abx_harness.main)
    timeout = _option_block(source, "--maven-timeout")
    assert '"--gate-timeout"' in timeout
    assert 'dest="maven_timeout"' in timeout
    assert "either toolchain" in timeout
    assert "Node" in _option_block(source, "--skip-maven")


# --- --rerender-from ------------------------------------------------------------------------------------


def test_rerender_reads_a_run_without_toolchain_as_maven(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    register_sample_task(monkeypatch)
    captured: list[Gate] = []

    def fake_render(**kwargs: Any) -> str:
        captured.append(kwargs["gate"])
        return "# report\n"

    monkeypatch.setattr(abx_benchmark, "render_report", fake_render)
    monkeypatch.setattr(abx_benchmark, "_write_flow_document", lambda run_dir: None)

    def rerender(extra: dict[str, Any]) -> Gate:
        run_dir = tmp_path / f"run-{len(captured)}"
        run_dir.mkdir()
        append_journal(
            run_dir,
            Trial(task_id=SAMPLE_TASK.id, arm="a", trial=1, status="blocked", reason="t"),
        )
        (run_dir / abx_benchmark.RUN_META_NAME).write_text(
            json.dumps(
                {
                    "task": SAMPLE_TASK.id,
                    "corpus": SAMPLE_CORPUS.name,
                    "started_at": 1.0,
                    **extra,
                }
            ),
            encoding="utf-8",
        )
        assert _rerender(run_dir, tmp_path / "r.md") == abx_benchmark.EXIT_RERENDERED
        return captured[-1]

    assert rerender({}).toolchain == "maven", "a run-meta from before the key is a Maven run"
    assert rerender({"toolchain": "node"}).toolchain == "node"
    assert rerender({"toolchain": "maven", "gate_runtime": "docker"}).toolchain == "maven"


# --- abx_harness.main: run-meta and the deviation -----------------------------------------------------


def test_harness_run_meta_carries_corpus_and_toolchain() -> None:
    tree = ast.parse(Path(str(abx_harness.__file__)).read_text(encoding="utf-8"))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    calls = [
        n
        for n in ast.walk(main)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "write_run_meta"
    ]
    assert len(calls) == 1, "one run-meta write per run (AA-B36)"
    keys = {
        key.value
        for arg in calls[0].args
        for node in ast.walk(arg)
        if isinstance(node, ast.Dict)
        for key in node.keys
        if isinstance(key, ast.Constant)
    }
    assert {"corpus", "toolchain", "pinned_sha", "corpus_root", "deviations"} <= keys

    source = inspect.getsource(abx_harness.main)
    start = source.index("write_run_meta(\n")
    block = source[start : source.index("stack = contextlib.ExitStack()", start)]
    assert '"corpus": corpus.name' in block
    assert '"toolchain": corpus.toolchain' in block
    # The dated Node sentence, for a Node corpus, rides the same write.
    assert abx_harness.NODE_GATE_DEVIATION == NODE_DEVIATION
    deviations = source[source.index("recorded_deviations = [") : start]
    assert "NODE_GATE_DEVIATION" in deviations and 'corpus.toolchain == "node"' in deviations


def test_fixture_task_and_corpus_are_hermetic() -> None:
    task = _task()
    assert task.corpus == CORPUS_NAME and task.start_repo == "alpha"
    assert CORPUS_NAME not in corpus_module.REGISTRY
    assert TASK_ID not in abx_benchmark.TASKS


def _without_slot(entry: dict[str, Any]) -> dict[str, Any]:
    """`detail["gate"]` without the two slot keys and the Node gate's per-repository
    baseline record, nor the slot's two moments, nor
    the Node gate's list of parts whose tests cannot run on the platform."""
    slot_keys = ("wait_s", "width", "baselines", "gate_requested_at", "gate_started_at", "ungated")
    return {k: v for k, v in entry.items() if k not in slot_keys}


def test_apply_node_gate_records_wait_and_width_and_prints_progress(
    polyrepo: Polyrepo,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`GATE_LOCK` is a
    `GateSlots` of width 1 whose slot records how long the gate waited; `_apply_node_gate` writes
    `wait_s`/`width` into the row and prints one stderr line per progress event - a repository's
    start and end, a baseline's start and end - through the harness's stderr (the orchestrator's
    CloudWatch log on AgentCore)."""
    assert isinstance(GATE_LOCK, GateSlots) and GATE_LOCK.width == 1
    drive = _drive_node_gate(polyrepo, tmp_path, monkeypatch, result=_result())

    entry = drive.trial.score.detail["gate"]
    assert isinstance(entry["wait_s"], float) and entry["wait_s"] >= 0.0
    assert entry["width"] == 1
    assert callable(drive.calls[0]["progress"]), "run_node_gate received the progress callable"

    err = capsys.readouterr().err.splitlines()
    gate_lines = [line for line in err if line.startswith(f"[{TASK_ID}] gate b:")]
    assert gate_lines == [
        f"[{TASK_ID}] gate b: alpha start",
        f"[{TASK_ID}] gate b: baseline alpha start",
        f"[{TASK_ID}] gate b: baseline alpha end tests=1 elapsed=3 s",
        f"[{TASK_ID}] gate b: alpha end built=failure tests=3 elapsed=01:16",
    ]
    # The baseline closure hands `progress` on too, so a baseline computation reports itself.
    assert drive.baseline_kwargs[0]["progress"] is drive.calls[0]["progress"]


def test_run_meta_records_the_gate_width(tmp_path: Path) -> None:
    """`run-meta.json` carries `gate_width` - the width `GATE_LOCK` was
    resized to pre-spend from `AA_GATE_WIDTH` - and a writer that names none leaves `None`, read
    as one gate at a time."""
    for width, expected in ((2, 2), (None, None)):
        run_dir = tmp_path / f"runs-{width}" / "t"
        run_dir.mkdir(parents=True)
        _write_run_meta(
            run_dir,
            started_at=1.0,
            task=SAMPLE_TASK,
            corpus=SAMPLE_CORPUS,
            gate=Gate(enabled=False),
            model=None,
            layout="mono",
            arms=("a",),
            timeouts={"a": 1},
            deviations=[],
            gate_width=width,
        )
        meta = json.loads((run_dir / abx_benchmark.RUN_META_NAME).read_text(encoding="utf-8"))
        assert meta["gate_width"] == expected


def test_apply_node_gate_works_under_the_scratch_and_removes_it(
    polyrepo: Polyrepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `Gate.scratch` set
    the gate copies are made under `<scratch>/gate-<arm>-<trial>` - not under the run directory on EFS -
    and removed afterwards, and the baseline closure hands `work_dir=gate.scratch` on so the baseline
    clone lands there too while its result file stays under `runs/_baselines`."""
    scratch = tmp_path / "local" / "aa-gate-scratch"
    scratch.mkdir(parents=True)
    drive = _drive_node_gate(polyrepo, tmp_path, monkeypatch, result=_result(), scratch=scratch)

    assert drive.calls[0]["gate_dir"] == scratch / "gate-b-1"
    assert not (drive.run_dir / "gate-b-1").exists(), "nothing of the gate under the run directory"
    assert not drive.gate_dir.exists(), "the scratch copies are removed after the gate"
    assert scratch.is_dir(), "the scratch root itself stays"
    assert drive.baseline_kwargs[0]["work_dir"] == scratch
    assert (
        drive.baselines[0][2] == drive.run_dir.parent / "_baselines"
    ), "results still under _baselines"
