"""Children and researchers through the dispatcher: `DevPool` invokes a contained child directly
(the container segments inside), the research tool built with a `broker_dir` asks the host by file
and returns the host's answer verbatim, and every `research` event carries the container it ran
in. No docker anywhere.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.config import Settings
from autonomous_agent.contracts import TaskPlan
from autonomous_agent.grounding.research import RESEARCH_NODE, ResearchDigest
from autonomous_agent.grounding.research_dispatch import (
    BROKER_DIGEST_TEMPLATE,
    BROKER_REQUEST_TEMPLATE,
    broker_request,
    build_dispatch_research,
    container_of,
    dispatch,
)
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.nodes.dev_pool import DevPool
from autonomous_agent.roles.factory import build_roles
from tests.unit.test_task_gate import BLAST_RADIUS, GUIDANCE, task


def _settings(tmp_path: Path, **env: str) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/tmp/py",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            **env,
        }
    )


class ContainedStandIn:
    """`dispatcher.ContainedAgent`'s two attributes and its `last_outcome.name`."""

    contained = True

    def __init__(self, result: Any, name: str = "aa-run-child-S-1-1") -> None:
        self.result = result
        self.calls: list[Any] = []
        self.event_loop_metrics = SimpleNamespace(
            accumulated_usage={"inputTokens": 1, "outputTokens": 1}
        )
        self.last_outcome = SimpleNamespace(name=name)

    async def invoke_async(self, task: Any, invocation_state: dict[str, Any] | None = None) -> Any:
        self.calls.append(task)
        return self.result


def test_a_contained_child_is_invoked_directly_and_its_plan_read_off_the_result(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path, AA_SEGMENT_AUTHORING="1", AA_FAN_OUT_DEVELOPERS="1")
    ledger = new_run(settings, "r")
    plan = TaskPlan(
        markdown="# Tasks",
        tasks=[task("T-1")],
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
        unfinished=[],
        deviations=[],
    )
    child = ContainedStandIn(SimpleNamespace(structured_output=plan, message={}))
    pool = DevPool(lambda story: child, ledger, None, settings)
    authored = asyncio.run(pool._authored(child, "build S-1", {}))
    assert authored is plan
    assert child.calls == ["build S-1"], "one call, no sketch on the host: the container segments"


def test_container_of_reads_the_stand_ins_last_launch_and_is_none_in_process() -> None:
    assert (
        container_of(ContainedStandIn(None, name="aa-x-researcher-business-2-1"))
        == "aa-x-researcher-business-2-1"
    )
    assert container_of(SimpleNamespace(event_loop_metrics=None)) is None
    assert container_of(None) is None


def test_research_events_carry_the_container(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    ledger = new_run(settings, "r")
    digest = ResearchDigest(query="q", notes="n")
    names = iter(["aa-r-researcher-architect_design-1-1", "aa-r-researcher-architect_design-2-1"])

    def build(job: int, attempt: int) -> ContainedStandIn:
        return ContainedStandIn(SimpleNamespace(structured_output=digest), name=next(names))

    record = asyncio.run(
        dispatch(
            ["a?", "b?"],
            build,
            semaphore=asyncio.Semaphore(2),
            retries=0,
            timeout=5,
            ledger=ledger,
            dispatch_number=1,
            cap=2,
            role="architect_design",
        )
    )
    assert [j.container for j in record.jobs] == [
        "aa-r-researcher-architect_design-1-1",
        "aa-r-researcher-architect_design-2-1",
    ]
    events = [
        e
        for e in read_trace(ledger)
        if e.get("node") == RESEARCH_NODE and e.get("phase") in ("attempt", "job")
    ]
    assert events and all(e.get("container", "").startswith("aa-r-researcher-") for e in events)


def test_the_tool_with_a_broker_writes_a_request_and_returns_the_digest_file(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path, AA_RESEARCH_TIMEOUT="1", AA_RESEARCH_RETRIES="0")
    broker_dir = tmp_path / "agent" / "research"
    tool = build_dispatch_research(
        lambda job, attempt: pytest.fail("no researcher starts inside a container"),
        settings,
        None,
        role="architect_design",
        broker_dir=broker_dir,
    )

    async def host_answers() -> None:
        request = broker_dir / BROKER_REQUEST_TEMPLATE.format(n=1)
        for _ in range(500):
            if request.exists():
                break
            await asyncio.sleep(0.005)
        assert json.loads(request.read_text()) == {"queries": ["where is X?"], "dispatch": 1}
        (broker_dir / BROKER_DIGEST_TEMPLATE.format(n=1)).write_text('{"dispatch": 1, "jobs": []}')

    async def go() -> str:
        answered = asyncio.create_task(host_answers())
        text = await tool(queries=["where is X?"])
        await answered
        return str(text)

    assert asyncio.run(go()) == '{"dispatch": 1, "jobs": []}', "the host's answer, verbatim"
    # A malformed request is refused in the same words as in process, without a request file.
    assert str(asyncio.run(tool(queries=[]))).startswith("error:")
    assert not (broker_dir / BROKER_REQUEST_TEMPLATE.format(n=2)).exists()


def test_an_unanswered_request_is_a_tool_error_not_an_exception(tmp_path: Path) -> None:
    directory = tmp_path / "research"
    clock = iter([0.0, 0.0, 10.0])
    text = asyncio.run(
        broker_request(directory, 3, ["q"], timeout_s=5.0, poll_s=0.001, now=lambda: next(clock))
    )
    assert text.startswith("error:") and "request 3" in text
    assert (directory / "request-3.json").exists()


def test_build_roles_threads_the_broker_dir_to_both_dispatching_roles(tmp_path: Path) -> None:
    settings = _settings(tmp_path, AA_CONTAINED_ROLES="0")
    ledger = new_run(settings, "r")
    roles = build_roles(
        settings, lorekeeper_tools=[], ledger=ledger, research_broker_dir=tmp_path / "b"
    )
    for agent in (roles.business, roles.architect_design):
        names = [
            getattr(t, "tool_name", getattr(t, "name", ""))
            for t in agent.tool_registry.registry.values()
        ]
        assert "dispatch_research" in names
