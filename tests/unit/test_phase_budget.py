"""`autonomous_agent/budget.py`: the phase-aware execution budget.

The fan-out budget arithmetic, the extension inside the launcher's ceiling, the bound graph's
`execution_timeout` following the extension (Strands reads it between node batches), the `budget/phase`
event, the dispatcher's remaining budget reading the extended limit, and the story note naming the
remaining minutes. No model, no container, no paid run.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent import budget as budget_module
from autonomous_agent.budget import (
    BUDGET,
    PHASE,
    RunBudget,
    budget_for,
    fanout_budget_s,
)
from autonomous_agent.config import Settings
from autonomous_agent.containers import launch_env_of
from autonomous_agent.grounding.research_dispatch import EXECUTION_BUDGET_KEY
from autonomous_agent.ledger import RunLedger, new_run
from autonomous_agent.nodes.dev_pool import DevPool, _story_note
from tests.unit.test_design_gate import design as design_of
from tests.unit.test_design_gate import story as story_of
from tests.unit.test_dev_pool_node import Pool, node_input, note_seen_by, plan_for
from tests.unit.test_dispatcher import FakeRunner, _dispatcher

T0 = 1_790_000_000.0


def _settings(tmp_path: Path, **env: str) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            **env,
        }
    )


def _ledger(tmp_path: Path, run_id: str = "budget-run") -> RunLedger:
    run_dir = tmp_path / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return {"run_id": run_id, "run_dir": str(run_dir), "started_at": T0}


def _trace(ledger: RunLedger) -> list[dict[str, Any]]:
    path = Path(ledger["run_dir"]) / "trace.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@pytest.fixture(autouse=True)
def _registry_restored() -> Any:
    before = dict(budget_module._REGISTRY)
    yield
    budget_module._REGISTRY.clear()
    budget_module._REGISTRY.update(before)


def test_fanout_budget_arithmetic() -> None:
    assert fanout_budget_s(3, 1200, 900) == 3 * 1200 + 900 == 4500
    assert fanout_budget_s(5, 1200, 900) == 6900
    assert fanout_budget_s(0, 1200, 900) == 900
    assert fanout_budget_s(2, 0, 0) == 0
    assert (BUDGET, PHASE) == ("budget", "phase")


def test_extension_bounded_by_the_ceiling(tmp_path: Path) -> None:
    settings = _settings(tmp_path, AA_EXECUTION_TIMEOUT="8700", AA_EXECUTION_CEILING="12600")
    ledger = _ledger(tmp_path)
    clock = {"now": T0 + 5000}
    run = RunBudget(settings, ledger, wall=lambda: clock["now"])
    assert run.limit_s == 8700 and run.ceiling_s == 12600
    assert run.elapsed_s() == pytest.approx(5000) and run.remaining_s() == pytest.approx(3700)
    # Depth 5 after 5,000 s: 5,000 + 6,900 = 11,900, inside the ceiling.
    run.extend_to(run.elapsed_s() + fanout_budget_s(5, 1200, 900), "fanout: depth 5")
    assert run.limit_s == 11900 and ledger[EXECUTION_BUDGET_KEY] == 11900
    # Past the ceiling: clamped; never shrinks.
    run.extend_to(20_000, "more")
    assert run.limit_s == 12600
    run.extend_to(100, "less")
    assert run.limit_s == 12600
    # ensure_remaining: nothing when enough is left, else elapsed + seconds (within the ceiling).
    clock["now"] = T0 + 12_000
    assert run.ensure_remaining(500, "integration floor") is None
    assert run.ensure_remaining(900, "integration floor") is not None
    assert run.limit_s == 12600

    # The default ceiling is the budget: a plain product run is never extended.
    plain = _settings(tmp_path, AA_EXECUTION_TIMEOUT="8700")
    other = _ledger(tmp_path, "plain-run")
    flat = RunBudget(plain, other, wall=lambda: T0 + 5000)
    assert flat.ceiling_s == 8700
    flat.extend_to(11_900, "fanout: depth 5")
    assert flat.limit_s == 8700


def test_bound_graph_timeout_follows_the_extension(tmp_path: Path) -> None:
    settings = _settings(tmp_path, AA_EXECUTION_TIMEOUT="8700", AA_EXECUTION_CEILING="12600")
    ledger = _ledger(tmp_path)
    graph = SimpleNamespace(execution_timeout=None)
    run = budget_for(ledger, settings)
    assert budget_for(ledger, settings) is run, "one budget per run"
    run.bind(graph)
    assert run.graph is graph and graph.execution_timeout == 8700
    run.extend_to(10_000, "fanout: depth 2")
    assert graph.execution_timeout == 10_000
    # A different ledger under the same run id (a resume) gets a fresh, unbound budget.
    assert budget_for(dict(ledger), settings) is not run


def test_build_graph_binds_the_budget_and_passes_settings_to_the_design_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autonomous_agent import graph as graph_module
    from tests.unit.test_agentcore_backend_switch import _roles

    settings = _settings(
        tmp_path,
        AA_IMPLEMENT_CODE="1",
        AA_FAN_OUT_DEVELOPERS="0",
        AA_EXECUTION_TIMEOUT="8700",
        AA_EXECUTION_CEILING="12600",
        AA_SHAPE_MAX_DEPTH="2",
    )
    seen: dict[str, Any] = {}
    real = graph_module.build_design_gate

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(graph_module, "build_design_gate", spy)
    fake = SimpleNamespace(
        role_agent=lambda role: SimpleNamespace(contained=True, role=role),
        build_child=lambda s, **_: None,
        integration_agent=lambda: SimpleNamespace(contained=True, role="developer[integration]"),
    )
    ledger = new_run(settings, "bind-run")
    built = graph_module.build_graph(_roles(fake), ledger, settings)
    assert seen["settings"] is settings
    assert seen["settings"].shape_thresholds.max_depth == 2
    assert built.execution_timeout == 8700
    budget_for(ledger).extend_to(11_000, "fanout: depth 3")
    assert built.execution_timeout == 11_000


def test_budget_phase_event_fields(tmp_path: Path) -> None:
    settings = _settings(tmp_path, AA_EXECUTION_TIMEOUT="8700", AA_EXECUTION_CEILING="12600")
    ledger = _ledger(tmp_path)
    run = RunBudget(settings, ledger, wall=lambda: T0 + 5000)
    event = run.extend_to(11_900, "fanout: depth 5")
    assert event == {
        "node": "budget",
        "phase": "phase",
        "elapsed": 5000,
        "remaining": 3700,
        "extended_to": 11900,
        "ceiling": 12600,
        "reason": "fanout: depth 5",
    }
    assert _trace(ledger) == [event]


def test_dispatcher_remaining_reads_the_extended_budget(tmp_path: Path) -> None:
    settings = _settings(tmp_path, AA_EXECUTION_TIMEOUT="8700", AA_EXECUTION_CEILING="12600")
    runner = FakeRunner()
    started = {"now": 0.0}
    d, ledger = _dispatcher(tmp_path, runner, settings, wall=lambda: started["now"])
    started["now"] = float(ledger["started_at"]) + 5000
    assert d.remaining_budget_s() == 3700
    budget_for(ledger, settings).extend_to(11_900, "fanout: depth 5")
    assert d.remaining_budget_s() == 6900

    import asyncio

    agent = d.role_agent("business")
    asyncio.run(agent.invoke_async("Write the requirements."))
    argv = runner.started[0]
    envs = launch_env_of(argv)
    assert envs["AA_REMAINING_S"] == "6900"


def test_story_note_names_the_remaining_minutes(tmp_path: Path) -> None:
    one = story_of("S1")
    design = design_of(one)
    note = _story_note(one, design, [], remaining_s=1830)
    assert "You have about 30 minutes for this story; land what builds." in note
    assert "land what builds" not in _story_note(one, design, [])


async def test_fan_out_extends_the_budget_and_tells_each_child(tmp_path: Path) -> None:
    settings = _settings(tmp_path, AA_EXECUTION_TIMEOUT="8700", AA_EXECUTION_CEILING="12600")
    settings = dataclasses.replace(settings, story_floor_s=1200, integration_floor_s=900)
    ledger = _ledger(tmp_path, "fanout-run")
    (Path(ledger["run_dir"]) / "workspace").mkdir()
    ledger["workspace"] = str(Path(ledger["run_dir"]) / "workspace")
    artifacts = tmp_path / "artifacts" / "run"
    artifacts.mkdir(parents=True)
    ledger["artifacts_dir"] = str(artifacts)
    ledger["shape"] = {"depth": 2}
    ledger["started_at"] = budget_module.time.time() - 7000
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    node = DevPool(pool, ledger, settings=settings)
    await node.invoke_async(
        node_input(design_of(story_of("S1"), story_of("S2", depends_on=["S1"])))
    )
    events = [e for e in _trace(ledger) if e.get("node") == BUDGET]
    assert len(events) == 1 and events[0]["reason"] == "fanout: depth 2"
    assert 8700 < ledger[EXECUTION_BUDGET_KEY] <= 7000 + 2 * 1200 + 900 + 5
    assert "minutes for this story; land what builds." in note_seen_by(pool, "S1")


def test_orchestrator_clamps_the_ceiling_to_the_session_lifetime(tmp_path: Path) -> None:
    from extensions.agentcore.orchestrator_server import ceiling_within_lifetime

    settings = _settings(tmp_path, AA_EXECUTION_TIMEOUT="8700", AA_EXECUTION_CEILING="40000")
    clamped, sources = ceiling_within_lifetime(settings, {"a": "image"}, 28_200)
    assert clamped.execution_ceiling_seconds == 28_200
    assert sources == {"a": "image", "execution_ceiling_seconds": "orchestrator"}
    inside, untouched = ceiling_within_lifetime(clamped, {}, 28_200)
    assert inside is clamped and untouched == {}
