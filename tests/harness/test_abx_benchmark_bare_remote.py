"""The entry point serves a multirepo estate through `multirepo.estate_remote`, and the AgentCore
choice - the file protocol from the bare mirrors, no `git daemon` - carries the dry run to exit 4
with its own layout line and
`run-meta.json` → `estate_transport: file`. Driven on the fixture Node corpus of
`test_exit_criteria_mojaloop_corpus.py`; the AgentCore backend's preflight is not this test's subject,
so the backend's choice is forced through `multirepo.estate_transport`, the one function both the
remote and the run-meta key read."""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import corpus as corpus_module
from autonomous_agent.harness import multirepo
from tests.harness.launch_support import (
    SAMPLE_NODE_CORPUS,
    SAMPLE_NODE_TASK,
    register_sample_node_task,
)
from tests.harness.preflight_fakes import stub_pre_spend_probes
from tests.harness.test_exit_criteria_mojaloop_corpus import (
    CORPUS_CACHE_ENV,
    _argv,
    _fixture_corpus,
    _run_meta,
    _stop,
)

NODE = SAMPLE_NODE_CORPUS.name


def _dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, transport: str | None
) -> tuple[int, Path]:
    fixture = _fixture_corpus(tmp_path)
    runs = tmp_path / "runs"
    with monkeypatch.context() as mp:
        mp.setenv(CORPUS_CACHE_ENV, str(tmp_path / "cache"))
        task = register_sample_node_task(mp)
        mp.setitem(corpus_module.REGISTRY, NODE, fixture)
        mp.setattr(abx_benchmark, "RUNS_DIR", runs)
        mp.setattr(abx_benchmark, "other_mcp_servers", lambda project=None: {})
        mp.delenv("AA_ARM_CACHE_BASELINE", raising=False)
        stub_pre_spend_probes(mp)
        mp.setattr(abx_benchmark, "baseline_outcomes", _stop)
        mp.setattr(abx_benchmark, "sweep_gate_residue", _stop)
        if transport is not None:
            mp.setattr(multirepo, "estate_transport", lambda backend: transport)
            mp.setattr(multirepo.RepoDaemon, "__enter__", _stop)
        code = abx_benchmark.main(_argv(tmp_path, NODE, task.id, "r.md"))
    return code, runs


def test_agentcore_backend_serves_the_estate_without_a_daemon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code, runs = _dry_run(tmp_path / "file", monkeypatch, transport="file")
    assert code == 4
    err = capsys.readouterr().err
    bare = tmp_path / "file" / "cache" / f"{NODE}{multirepo.ESTATE_SUFFIX}" / "bare"
    assert f"layout: 3 services from {bare} (file protocol, no daemon); " in err
    assert f"['{SAMPLE_NODE_TASK.start_repo}'] reachable from the start repo" in err
    assert "on port" not in err
    assert _run_meta(runs)["estate_transport"] == "file"

    code, runs = _dry_run(tmp_path / "daemon", monkeypatch, transport=None)
    assert code == 4
    err = capsys.readouterr().err
    assert "layout: 3 services on port" in err, "the docker backend keeps the daemon"
    assert _run_meta(runs)["estate_transport"] == "daemon"


def test_deviation_names_the_agentcore_transport() -> None:
    """An AgentCore multirepo run's deviation list names the file-protocol transport and
    not the clone tool its arm X does not hold there; on docker only `--no-sandbox` keeps the clone-tool
    sentence.
    """
    clone_tool = (
        "multirepo: arm X's developers hold a `clone_repository` tool the product does not ship"
    )
    common: dict[str, object] = {
        "arms": ["a", "b", "x"],
        "scheduling": "concurrent",
        "layout": "multirepo",
        "no_sandbox": False,
        "skip_maven": False,
        "dry_run": False,
        "toolchain": "node",
    }
    agentcore = abx_benchmark._deviations_for(backend="agentcore", **common)  # type: ignore[arg-type]
    assert abx_benchmark.MULTIREPO_AGENTCORE_DEVIATION in agentcore
    assert clone_tool not in agentcore
    assert abx_benchmark.MULTIREPO_AGENTCORE_DEVIATION.startswith(
        "multirepo on AgentCore (02/11/2026)"
    )
    docker = abx_benchmark._deviations_for(backend=None, **common)  # type: ignore[arg-type]
    # The docker run's arm X holds no clone tool either; only `--no-sandbox` does.
    assert abx_benchmark.MULTIREPO_DOCKER_DEVIATION in docker and clone_tool not in docker
    assert abx_benchmark.MULTIREPO_AGENTCORE_DEVIATION not in docker
    host = abx_benchmark._deviations_for(backend=None, **{**common, "no_sandbox": True})  # type: ignore[arg-type]
    assert clone_tool in host
