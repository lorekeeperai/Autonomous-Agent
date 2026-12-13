"""`autonomous_agent/agent_protocol.py`:
the files one launch exchanges with its container round-trip, and the container's settings are the
host's with the paths and switches a container cannot honour rewritten.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from autonomous_agent.agent_protocol import (
    INPUT_DIR,
    KIND_CHILD,
    KIND_RESEARCHER,
    KIND_ROLE,
    LEDGER_FILE,
    LEDGER_STASH_KEYS,
    OUTPUT_FILE,
    RESEARCH_DIR,
    SETTINGS_FILE,
    SPEC_FILE,
    TASK_FILE,
    AgentOutput,
    AgentSpec,
    container_settings,
    ledger_subset,
    read_agent_input,
    read_agent_output,
    settings_from_json,
    settings_to_json,
    write_agent_input,
    write_agent_output,
)
from autonomous_agent.config import Settings
from autonomous_agent.containers import CONTAINER_LOREKEEPER_PYTHON
from autonomous_agent.handoffs import node_input_messages
from autonomous_agent.ledger import new_run


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/tmp/py",
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a-model",
            "AA_IMPLEMENTER_MODEL": "i-model",
            "AA_SANDBOX_IMAGE": "maven:3.9.9-amazoncorretto-21",
        }
    )


def test_agent_input_round_trips_task_settings_ledger_and_spec(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    ledger = new_run(settings, "run-7")
    ledger["requirements"] = [{"id": "R1", "statement": "one"}]
    ledger["design"] = {"stories": []}
    ledger["not_carried"] = {"x": 1}
    spec = AgentSpec(
        kind=KIND_CHILD, role="developer", label="developer[S-3]", story="S-3", attempt=2
    )
    agent_dir = tmp_path / "agents" / "child-S-3-2"
    task = [{"text": "Build S-3."}, {"text": "Read stories/S-3.md."}]
    inp = write_agent_input(agent_dir, spec=spec, task=task, settings=settings, ledger=ledger)
    assert inp == agent_dir / INPUT_DIR
    assert {p.name for p in inp.iterdir()} == {TASK_FILE, SETTINGS_FILE, LEDGER_FILE, SPEC_FILE}
    assert (agent_dir / RESEARCH_DIR).is_dir()
    back = read_agent_input(agent_dir)
    assert back.spec == spec and spec.ident == "S-3"
    assert back.task == node_input_messages(task), "the same envelope the Agent node would build"
    assert back.ledger_stash["requirements"] == [{"id": "R1", "statement": "one"}]
    assert back.ledger_stash["design"] == {"stories": []}
    assert "not_carried" not in back.ledger_stash and "run_dir" not in back.ledger_stash
    assert back.ledger_stash["run_id"] == "run-7"
    assert set(back.ledger_stash) <= set(LEDGER_STASH_KEYS)
    # The container's settings: the host's models and switches, its own paths, no host sandbox.
    inside = back.settings
    assert inside.models == settings.models
    assert inside.lorekeeper_python == Path(CONTAINER_LOREKEEPER_PYTHON)
    assert str(inside.runs_dir).startswith("/agent/") and str(inside.artifacts_dir).startswith(
        "/agent/"
    )
    assert inside.sandbox_image is None and inside.sandbox_container is None
    assert inside.contained_roles is False and inside.fan_out_developers is False
    assert inside.segment_authoring == settings.segment_authoring
    assert inside.distributed_research == settings.distributed_research


def test_settings_round_trip_keeps_models_and_flags(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    data = json.loads(json.dumps(settings_to_json(settings)))
    again = settings_from_json(data)
    assert again == settings
    assert container_settings(settings) == settings_from_json(
        json.loads(json.dumps(settings_to_json(container_settings(settings))))
    )
    with pytest.raises(ValueError, match="unknown keys"):
        settings_from_json({**data, "surprise": 1})


def test_agent_output_round_trips_ok_and_failure(tmp_path: Path) -> None:
    agent_dir = tmp_path / "a"
    agent_dir.mkdir()
    assert read_agent_output(agent_dir) is None, "absent is None, not an error"
    ok = AgentOutput(ok=True, model="TaskPlan", artifact={"tasks": []})
    write_agent_output(agent_dir, ok)
    assert read_agent_output(agent_dir) == ok
    assert not (agent_dir / (OUTPUT_FILE + ".tmp")).exists(), "written beside, then renamed"
    failed = AgentOutput(ok=False, model="Design", failure="the agent returned no Design")
    write_agent_output(agent_dir, failed)
    assert read_agent_output(agent_dir) == failed
    prose = AgentOutput(ok=True, model="RequirementSet", text='{"status": "validated"}')
    write_agent_output(agent_dir, prose)
    assert read_agent_output(agent_dir) == prose
    (agent_dir / OUTPUT_FILE).write_text("not json")
    assert read_agent_output(agent_dir) is None


def test_the_spec_refuses_a_shape_that_cannot_be_launched() -> None:
    with pytest.raises(ValueError, match="kind"):
        AgentSpec(kind="node", role="business", label="business")
    with pytest.raises(ValueError, match="story"):
        AgentSpec(kind=KIND_CHILD, role="developer", label="developer[S-1]")
    with pytest.raises(ValueError, match="job"):
        AgentSpec(kind=KIND_RESEARCHER, role="business", label="business[research-1.1]")
    r = AgentSpec(kind=KIND_RESEARCHER, role="business", label="b", job=2, of=3)
    assert r.ident == "business-2"
    assert AgentSpec.from_json(r.to_json()) == r
    assert dataclasses.replace(r, attempt=2).ident == "business-2"


def test_ledger_subset_drops_what_is_not_json(tmp_path: Path) -> None:
    ledger = new_run(_settings(tmp_path), "run-1")
    ledger["design"] = {"stories": [object()]}
    subset = ledger_subset(ledger)
    assert "design" not in subset and subset["run_id"] == "run-1"


def test_the_preflight_kind_is_launchable_and_named_after_the_developer() -> None:
    """The test preflight is a fourth kind - an
    Executer instance with a narrower task - so its container, directory and label are its own."""
    from autonomous_agent.agent_protocol import KIND_PREFLIGHT, KINDS

    assert KIND_PREFLIGHT == "preflight" and KIND_PREFLIGHT in KINDS
    p = AgentSpec(kind=KIND_PREFLIGHT, role="developer", label="developer[test_preflight]")
    assert p.ident == "developer-preflight"
    assert AgentSpec.from_json(p.to_json()) == p
    # A role kind launched under a labelled slice is named after the slice - the
    # integration pass is `role-integration-<n>`, the whole-run Developer stays `role-developer-<n>`.
    integration = AgentSpec(kind=KIND_ROLE, role="developer", label="developer[integration]")
    assert integration.ident == "integration"
    assert AgentSpec(kind=KIND_ROLE, role="developer", label="developer").ident == "developer"
