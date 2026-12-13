"""Harness-to-product plumbing for the toolchain:
`arm_x_settings(..., toolchain=)` writes `AA_TOOLCHAIN`, defaults the sandbox
image to the toolchain's gate image (`NODE_IMAGE` for node, `MAVEN_IMAGE` for maven - an operator's
image or container wins untouched), hands a contained node arm X `AA_NPM_CACHE_DIR=<trial cache>/npm`
in place of `AA_MAVEN_CACHE_DIR`; `arm_x_sandbox_image`, `sandbox_default_note`, `cache_baseline_line`
and `contained_arms_deviation` render the toolchain's image and cache words; `run_arm_x` hands the
toolchain to the settings and the run container's `PATH`; both entry points pass `corpus.toolchain`.
Every maven rendering is pinned here as a literal sentence.

Hermetic: the pipeline is `test_abx_harness.py`'s stand-in, every container command goes through an
injected runner, the snapshot is a tmp directory, and the entry points are read by `inspect.getsource`.
"""

from __future__ import annotations

import inspect
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import processes
from autonomous_agent.config import (
    MAVEN_CACHE_DIR_ENV,
    NPM_CACHE_DIR_ENV,
    SANDBOX_CONTAINER_ENV,
    SANDBOX_IMAGE_ENV,
    TOOLCHAIN_ENV,
)
from autonomous_agent.containers import launch_env_of
from autonomous_agent.harness import abx_harness
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import (
    CONTAINED_ARMS_DEVIATION,
    arm_x_sandbox_image,
    arm_x_settings,
    cache_baseline_line,
    contained_arms_deviation,
    default_sandbox_image,
    run_arm_x,
    sandbox_default_note,
)
from autonomous_agent.harness.arm_cache import (
    MAVEN_CLAUSE_TEMPLATE,
    cache_baseline_deviation,
    describe_baseline,
)
from autonomous_agent.harness.arm_container import CONTAINER_PATH, NODE24_BIN, container_path
from autonomous_agent.harness.maven import MAVEN_IMAGE
from autonomous_agent.harness.node_gate import NODE_IMAGE
from autonomous_agent.toolchain import toolchain_for
from tests.harness.arm_x_pipeline_support import _lifecycle, _Recorder, stub_pipeline
from tests.harness.test_abx_harness import _MIN_ENV

RUNS, ART = Path("/tmp/aa-397-runs"), Path("/tmp/aa-397-artifacts")

#: The maven sentences, byte for byte.
MAVEN_NOTE = (
    f"sandbox: neither {SANDBOX_IMAGE_ENV} nor {SANDBOX_CONTAINER_ENV} is set, so arm X's "
    f"Executer builds in {MAVEN_IMAGE} - the Maven gate's own image, the harness default since "
    f"24/09/2026 - with each trial's workspace bind-mounted; set either to change it"
)
MAVEN_UNSET_LINE = "cache baseline: unset - Maven online"


@pytest.fixture
def stubbed_pipeline(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    return stub_pipeline(monkeypatch)


@pytest.fixture
def resolved(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Every `Settings` `run_arm_x` resolved, in order (the shape `test_arm_x_contained.py` uses)."""
    seen: list[Any] = []
    real = abx_harness.arm_x_settings

    def record(*args: Any, **kwargs: Any) -> Any:
        settings = real(*args, **kwargs)
        seen.append(settings)
        return settings

    monkeypatch.setattr(abx_harness, "arm_x_settings", record)
    return seen


class _Runner:
    """Records every container command and answers each as a success."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(argv)
        return processes.completed(argv, 0, "ok\n", "")

    def create(self) -> list[str]:
        return next(c for c in self.calls if c[1] == "run")

    def kinds(self) -> list[str]:
        return [c[1] for c in self.calls]


def _env_of(create: list[str]) -> dict[str, str]:
    return launch_env_of(create)


def _one_arm_x(
    root: Path, rec: _Recorder, runner: _Runner, env: dict[str, str], **kwargs: Any
) -> tuple[Any, ...]:
    from autonomous_agent.harness.task import Task

    worktree = root / "wt-x-1"
    worktree.mkdir(parents=True, exist_ok=True)
    return run_arm_x(
        Task(id="t", title="t", prompt="do the thing", hypothesis="h"),
        "t-x-1",
        root / "aa-runs",
        worktree,
        60,
        artifacts_dir=root / "artifacts",
        sandbox_lifecycle=_lifecycle(rec),
        runtime=kwargs.pop("runtime", "docker"),
        image="aa-arm:test",
        runner=runner,
        env=env,
        **kwargs,
    )


def _snapshot(tmp_path: Path, *, npm_files: int = 1) -> Path:
    """A snapshot in the operator's shape: `m2/repository` with one jar, `npm/` with `npm_files`
    files (0 = the directory exists and is empty), `go/` empty."""
    base = tmp_path / "snapshot"
    (base / "m2" / "repository" / "org" / "x").mkdir(parents=True)
    (base / "m2" / "repository" / "org" / "x" / "x-1.0.jar").write_bytes(b"jar")
    (base / "npm" / "_cacache").mkdir(parents=True)
    for n in range(npm_files):
        (base / "npm" / "_cacache" / f"blob-{n}").write_bytes(b"tarball")
    (base / "go").mkdir()
    return base


# --- arm_x_settings ---------------------------------------------------------------------------------


def test_arm_x_settings_writes_the_toolchain() -> None:
    """`AA_TOOLCHAIN` is the sixth override: `maven` by default - so a caller that names none gets
    maven `Settings` - `node` when the trial's corpus is a Node one; a word neither toolchain owns is
    refused before any `Settings` are built (the word comes from the corpus, never from text)."""
    assert arm_x_settings(RUNS, ART, dict(_MIN_ENV)).toolchain == "maven"
    assert arm_x_settings(RUNS, ART, dict(_MIN_ENV), toolchain="maven").toolchain == "maven"
    assert arm_x_settings(RUNS, ART, dict(_MIN_ENV), toolchain="node").toolchain == "node"
    with pytest.raises(ValueError, match="go"):
        arm_x_settings(RUNS, ART, dict(_MIN_ENV), toolchain="go")
    # The trial's word wins over a stale one in the environment, as the other overrides do.
    stale = {**_MIN_ENV, TOOLCHAIN_ENV: "node"}
    assert arm_x_settings(RUNS, ART, stale).toolchain == "maven"
    assert arm_x_settings(RUNS, ART, stale, toolchain="node").toolchain == "node"


def test_node_defaults_the_sandbox_image_to_node_image_and_the_operator_wins() -> None:
    """With neither sandbox setting present a node trial builds in `NODE_IMAGE` - the Node gate's own
    image, as a maven trial builds in `MAVEN_IMAGE`; an operator's image wins untouched, a
    container gets no image beside it, and the product's own `Toolchain.default_sandbox_image` holds
    the same literals by value (the product never imports the harness)."""
    assert NODE_IMAGE == "node:24-bookworm"
    node = arm_x_settings(RUNS, ART, dict(_MIN_ENV), toolchain="node")
    assert node.sandbox_image == NODE_IMAGE and node.sandbox_container is None
    own = arm_x_settings(RUNS, ART, {**_MIN_ENV, SANDBOX_IMAGE_ENV: "node:22"}, toolchain="node")
    assert own.sandbox_image == "node:22"
    box = arm_x_settings(RUNS, ART, dict(_MIN_ENV), sandbox_container="aa-x", toolchain="node")
    assert box.sandbox_container == "aa-x" and box.sandbox_image is None
    maven = arm_x_settings(RUNS, ART, dict(_MIN_ENV))
    assert maven.sandbox_image == MAVEN_IMAGE == "maven:3.9.9-amazoncorretto-21"
    for word in ("maven", "node"):
        assert default_sandbox_image(word) == toolchain_for(word).default_sandbox_image
    assert default_sandbox_image("maven") == MAVEN_IMAGE
    assert default_sandbox_image("node") == NODE_IMAGE
    with pytest.raises(ValueError, match="go"):
        default_sandbox_image("go")


def test_node_writes_the_npm_cache_and_no_maven_cache(tmp_path: Path) -> None:
    """A contained node arm X is handed `AA_NPM_CACHE_DIR=<trial cache>/npm` in place of
    `AA_MAVEN_CACHE_DIR`; a maven trial is handed `AA_MAVEN_CACHE_DIR` and no npm cache. The
    other toolchain's directory, if a caller names it, is not written: the product mounts the cache its
    toolchain reads, and a Maven repository under node would describe a mount nothing uses."""
    npm, m2 = tmp_path / "npm", tmp_path / "m2"
    node = arm_x_settings(RUNS, ART, dict(_MIN_ENV), toolchain="node", npm_cache_dir=npm)
    assert node.npm_cache_dir == npm and node.maven_cache_dir is None
    maven = arm_x_settings(RUNS, ART, dict(_MIN_ENV), maven_cache_dir=m2)
    assert maven.maven_cache_dir == m2 and maven.npm_cache_dir is None
    crossed = arm_x_settings(
        RUNS, ART, dict(_MIN_ENV), toolchain="node", npm_cache_dir=npm, maven_cache_dir=m2
    )
    assert crossed.npm_cache_dir == npm and crossed.maven_cache_dir is None
    crossed_back = arm_x_settings(RUNS, ART, dict(_MIN_ENV), maven_cache_dir=m2, npm_cache_dir=npm)
    assert crossed_back.maven_cache_dir == m2 and crossed_back.npm_cache_dir is None
    assert MAVEN_CACHE_DIR_ENV and NPM_CACHE_DIR_ENV  # the two variables the override writes
    # Neither is written when none is named, under either toolchain.
    assert arm_x_settings(RUNS, ART, dict(_MIN_ENV), toolchain="node").npm_cache_dir is None
    assert arm_x_settings(RUNS, ART, dict(_MIN_ENV)).maven_cache_dir is None


# --- the pre-spend lines ----------------------------------------------------------------------------


def test_the_sandbox_image_record_and_the_note_name_the_toolchains_image() -> None:
    """`run-meta.json`'s `sandbox_image` and the operator's one pre-spend line name the toolchain's
    gate image: `node:24-bookworm` and the Node gate for a Node corpus, never Maven; the maven texts are
    the pinned literals, byte for byte."""
    assert arm_x_sandbox_image(dict(_MIN_ENV), toolchain="node") == NODE_IMAGE
    assert arm_x_sandbox_image({**_MIN_ENV, SANDBOX_IMAGE_ENV: "img"}, toolchain="node") == "img"
    assert arm_x_sandbox_image({**_MIN_ENV, SANDBOX_CONTAINER_ENV: "box"}, toolchain="node") is None
    assert arm_x_sandbox_image(dict(_MIN_ENV)) == MAVEN_IMAGE
    assert arm_x_sandbox_image(dict(_MIN_ENV), toolchain="maven") == MAVEN_IMAGE

    note = sandbox_default_note(dict(_MIN_ENV), toolchain="node")
    assert NODE_IMAGE in note and "Node gate" in note
    assert SANDBOX_IMAGE_ENV in note and SANDBOX_CONTAINER_ENV in note
    assert "maven" not in note.lower()
    assert sandbox_default_note({**_MIN_ENV, SANDBOX_IMAGE_ENV: "img"}, toolchain="node") == ""
    assert sandbox_default_note({**_MIN_ENV, SANDBOX_CONTAINER_ENV: "box"}, toolchain="node") == ""
    assert sandbox_default_note(dict(_MIN_ENV), no_sandbox=True, toolchain="node") == ""
    assert sandbox_default_note(dict(_MIN_ENV)) == MAVEN_NOTE
    assert sandbox_default_note(dict(_MIN_ENV), toolchain="maven") == MAVEN_NOTE


def test_cache_baseline_line_and_deviation_read_npm_for_node(tmp_path: Path) -> None:
    """For a Node corpus the launch line and the contained-arms clause say what the trial's `npm/` was
    seeded from and that installs stayed online (there is no offline npm snapshot) - a seeded
    cache is `seeded`, never `offline`; the maven renderings are the pinned literals, byte for
    byte."""
    assert cache_baseline_line(None, toolchain="node") == "cache baseline: unset - npm online"
    assert cache_baseline_line(None) == MAVEN_UNSET_LINE
    assert cache_baseline_line(None, toolchain="maven") == MAVEN_UNSET_LINE

    record = describe_baseline(_snapshot(tmp_path))
    assert record is not None
    node_line = cache_baseline_line(record, toolchain="node")
    assert node_line.startswith(f"cache baseline: snapshot {record.short} - ")
    assert "npm cache seeded from the snapshot" in node_line and node_line.endswith("; npm online")
    assert "offline" not in node_line and "maven" not in node_line.lower()
    assert "1 files" in node_line, "the npm kind's own figures, as the Maven line carries m2's"

    node_dev = contained_arms_deviation(record, toolchain="node")
    assert "Maven" not in node_dev and MAVEN_CLAUSE_TEMPLATE not in node_dev
    assert f"npm cache seeded from snapshot {record.short}; npm online" in node_dev
    assert node_dev.startswith("since 25/09/2026 the agent arms run inside a throwaway container")
    unset_dev = contained_arms_deviation(None, toolchain="node")
    assert "npm online: no snapshot was seeded" in unset_dev and "Maven" not in unset_dev
    assert unset_dev == CONTAINED_ARMS_DEVIATION.replace(
        MAVEN_CLAUSE_TEMPLATE, "npm online: no snapshot was seeded"
    )
    # A snapshot without an npm cache seeds nothing and says so, as the Maven clause does for m2/.
    bare = describe_baseline(_snapshot(tmp_path / "bare", npm_files=0))
    assert bare is not None
    assert f"npm online: snapshot {bare.short} holds no npm/" in contained_arms_deviation(
        bare, toolchain="node"
    )
    assert cache_baseline_line(bare, toolchain="node") == (
        f"cache baseline: snapshot {bare.short} - no npm/ in the snapshot; npm online"
    )

    # Maven: the line with m2's figures and `Maven offline`, the clause from arm_cache.
    assert record.newest_mtime is not None
    newest = datetime.fromtimestamp(record.newest_mtime, tz=UTC).strftime("%Y-%m-%d")
    maven_line = (
        f"cache baseline: snapshot {record.short} - m2 1 files, {record.m2_bytes:,} bytes, "
        f"newest {newest}; Maven offline"
    )
    assert cache_baseline_line(record) == maven_line
    assert cache_baseline_line(record, toolchain="maven") == maven_line
    maven_dev = CONTAINED_ARMS_DEVIATION.replace(
        MAVEN_CLAUSE_TEMPLATE, cache_baseline_deviation(record)
    )
    assert contained_arms_deviation(record) == maven_dev
    assert contained_arms_deviation(record, toolchain="maven") == maven_dev
    assert contained_arms_deviation(None) == CONTAINED_ARMS_DEVIATION.replace(
        MAVEN_CLAUSE_TEMPLATE, "Maven ran online: no snapshot was seeded"
    )
    with pytest.raises(ValueError, match="go"):
        cache_baseline_line(record, toolchain="go")
    with pytest.raises(ValueError, match="go"):
        contained_arms_deviation(record, toolchain="go")


# --- run_arm_x --------------------------------------------------------------------------------------


def test_run_arm_x_hands_the_toolchain_to_the_settings_and_the_run_container(
    tmp_path: Path, stubbed_pipeline: _Recorder, resolved: list[Any]
) -> None:
    """`run_arm_x(toolchain="node")`: the trial's `Settings` carry `toolchain == "node"`; the run
    container is created with `/opt/node24/bin` first on its `PATH` (`container_path("node")`); a
    contained node trial is handed `cache-x-1/npm` as `AA_NPM_CACHE_DIR` and no Maven cache, and builds
    in `NODE_IMAGE`; the default call is `test_arm_x_container.py`'s, byte for byte."""
    # Run-container shape: the Executer attaches, so the PATH is the container's.
    runner = _Runner()
    _one_arm_x(tmp_path / "rc", stubbed_pipeline, runner, dict(_MIN_ENV), toolchain="node")
    create = runner.create()
    env = _env_of(create)
    assert env["PATH"].startswith(f"{NODE24_BIN}:") and env["PATH"] == container_path("node")
    settings = stubbed_pipeline.lifecycles[-1][0]
    assert settings.toolchain == "node"
    assert settings.sandbox_container == create[create.index("--name") + 1]
    assert settings.sandbox_image is None, "a container gets no image beside it"
    assert settings.maven_cache_dir is None and settings.npm_cache_dir is None
    assert resolved[-1] is settings

    # Contained shape: no run container; the product mounts the trial's npm cache itself.
    runner = _Runner()
    _one_arm_x(
        tmp_path / "contained",
        stubbed_pipeline,
        runner,
        {**_MIN_ENV, "AA_CONTAINED_ROLES": "true"},
        toolchain="node",
    )
    assert "run" not in runner.kinds()
    contained = resolved[-1]
    assert contained.toolchain == "node" and contained.contained_roles is True
    assert contained.npm_cache_dir == tmp_path / "contained" / "cache-x-1" / "npm"
    assert contained.npm_cache_dir.is_dir(), "seeded (empty: no baseline)"
    assert contained.maven_cache_dir is None
    assert contained.sandbox_image == NODE_IMAGE and contained.sandbox_container is None

    # The default call, byte-identical to test_arm_x_container.py's: maven, the image's own PATH.
    runner = _Runner()
    _one_arm_x(tmp_path / "default", stubbed_pipeline, runner, dict(_MIN_ENV))
    assert _env_of(runner.create())["PATH"] == CONTAINER_PATH
    maven = resolved[-1]
    assert maven.toolchain == "maven" and maven.npm_cache_dir is None
    runner = _Runner()
    _one_arm_x(
        tmp_path / "default-contained",
        stubbed_pipeline,
        runner,
        {**_MIN_ENV, "AA_CONTAINED_ROLES": "true"},
    )
    assert resolved[-1].maven_cache_dir == tmp_path / "default-contained" / "cache-x-1" / "m2"
    assert resolved[-1].npm_cache_dir is None and resolved[-1].sandbox_image == MAVEN_IMAGE

    # The trial loops hand the gate's word to both arms: the two trial bodies (`run_trial` and
    # its twin drive them).
    for loop in (abx_harness._multirepo_trial_phases, abx_harness._mono_trial_phases):
        source = inspect.getsource(loop)
        for callee in ("run_arm_x(", "run_agent_arm("):
            assert "toolchain=gate.toolchain" in _call_text(source, callee), (loop.__name__, callee)


# --- both entry points ------------------------------------------------------------------------------


def _call_text(source: str, callee: str) -> str:
    """The text of the first `callee(...)` call in `source`, up to its matching parenthesis."""
    start = source.index(callee) + len(callee)
    depth, i = 1, start
    while depth:
        depth += {"(": 1, ")": -1}.get(source[i], 0)
        i += 1
    return source[start : i - 1]


def _calls(source: str, callee: str) -> list[str]:
    """Every `callee(...)` call text in `source`."""
    out: list[str] = []
    for match in re.finditer(re.escape(callee), source):
        out.append(_call_text(source[match.start() :], callee))
    return out


def test_both_entry_points_hand_the_corpus_toolchain_on() -> None:
    """`abx_benchmark._run_task` and `abx_harness.main` pass `toolchain=corpus.toolchain` to the note,
    the sandbox-image record and the cache-baseline line, and the deviation builders pass the gate's
    word to `contained_arms_deviation(` - so a Node corpus's pre-spend lines and run-meta name
    `node:24-bookworm` and `npm`, and a Maven corpus's name the Maven image and cache."""
    run_task = inspect.getsource(abx_benchmark._run_task)
    for callee in ("sandbox_default_note(", "arm_x_sandbox_image(", "cache_baseline_line("):
        calls = _calls(run_task, callee)
        assert calls, f"_run_task calls {callee}"
        assert all("toolchain=corpus.toolchain" in c for c in calls), (callee, calls)
    builder = inspect.getsource(abx_benchmark._deviations_for)
    assert "toolchain=toolchain" in _call_text(builder, "contained_arms_deviation(")

    main = inspect.getsource(abx_harness.main)
    for callee in ("sandbox_default_note(", "cache_baseline_line(", "sandbox_image_refusal("):
        calls = _calls(main, callee)
        assert calls, f"main calls {callee}"
        assert all("toolchain=corpus.toolchain" in c for c in calls), (callee, calls)
    assert "toolchain=gate.toolchain" in _call_text(main, "contained_arms_deviation(")
    assert "default_sandbox_image(corpus.toolchain)" in main, "the sandbox-config verdict's image"
    assert "arm_x_sandbox_image(" not in main, "main records no sandbox_image; _run_task does"
