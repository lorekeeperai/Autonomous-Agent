"""A story child builds its own modules only.

The story's `writes_under` is the child's build scope: a `sandbox_shell` command invoking `mvn` without
`-pl`/`--projects`/`-f`, or naming a module outside the scope, is refused softly with the scope in the
message (`guardrails/hooks.maven_scope_violation`); an undeclared scope requires `-pl` and accepts any
module; `build_scope=None` - the integration pass, the whole-run Developer - is unrestricted. The scope
travels from the design's `writes_under` through `DevPool` to `developer_factory(...)(story, writes_under)`
and, for a contained child, through `AgentSpec.scope`.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.agent_main import build_agent
from autonomous_agent.agent_protocol import KIND_CHILD, AgentSpec
from autonomous_agent.guardrails.hooks import Guardrail, GuardrailViolation, maven_scope_violation
from autonomous_agent.nodes.dev_pool import DevPool
from autonomous_agent.roles import factory
from autonomous_agent.roles.factory import build_roles
from tests.unit.test_agent_main import FakeAgent
from tests.unit.test_agent_main import _settings as _agent_settings
from tests.unit.test_dev_pool_node import Pool, design_of, node_input, plan_for, story_of, writes
from tests.unit.test_dispatcher import FakeRunner, _dispatcher
from tests.unit.test_dispatcher import _settings as _dispatcher_settings
from tests.unit.test_roles import _docker_sandbox, _guardrail_of, _refuse_to_build_a_container, _run

SCOPE = ("ts-contacts-service/src/main/java/contacts", "ts-contacts-service/src/test/java/contacts")


def _child(scope: tuple[str, ...] | None, **extra: Any) -> Guardrail:
    return Guardrail(
        role="developer[S-1]",
        allowed_tools={"sandbox_shell", "sandbox_file_editor", "file_editor"},
        workspace=Path("/tmp/ws"),
        container_tools={"sandbox_shell", "sandbox_file_editor"},
        container_root="/workspace",
        build_scope=scope,
        **extra,
    )


def test_mvn_without_pl_is_refused_softly_with_the_scope_in_the_message() -> None:
    guard = _child(SCOPE, soft=True, max_soft_refusals=3)
    why = maven_scope_violation("mvn -o -q test", SCOPE)
    assert why is not None and "-pl" in why and "ts-contacts-service" in why
    assert "integration pass" in why
    with pytest.raises(GuardrailViolation, match=r"role developer\[S-1\].*-pl") as info:
        guard.check_call("sandbox_shell", {"command": "cd /workspace && mvn -o -q test"})
    assert info.value.tool == "sandbox_shell"
    # Soft: cancelled with the message and the count, the role keeps its turn.
    from unittest.mock import MagicMock

    event = MagicMock()
    event.cancel_tool = False
    event.tool_use = {"name": "sandbox_shell", "input": {"command": "mvn test"}}
    guard._before_tool_call(event)
    assert "refusal 1 of 3" in str(event.cancel_tool) and "-pl" in str(event.cancel_tool)
    # The full project test command and the reactor build are the integration pass's.
    for command in ("mvn -B -fae test", "mvn clean install", "./mvnw verify"):
        assert maven_scope_violation(command, SCOPE) is not None, command


def test_a_module_outside_the_scope_is_refused_and_one_inside_is_allowed() -> None:
    guard = _child(SCOPE)
    allowed = {
        "mvn -o -q -pl ts-contacts-service -am test -Dtest=ContactsServiceImplTest",
        "mvn -o -q -pl :ts-contacts-service -am test",
        "mvn -o -q --projects ts-contacts-service test",
        "mvn -o -q -pl=ts-contacts-service test",
        "mvn -o -q -f ts-contacts-service/pom.xml test > /tmp/S-1/test.log 2>&1",
        "mvn -o -q -pl ./ts-contacts-service/ test",
        "mvn -v",
        "mvn --version",
        "mvn -o -q -pl ts-contacts-service,ts-contacts-service test",
    }
    for command in allowed:
        assert maven_scope_violation(command, SCOPE) is None, command
        assert guard.check_call("sandbox_shell", {"command": command}) == {"command": command}
    refused = {
        "mvn -o -q -pl ts-other-service -am test",
        "mvn -o -q -pl ts-contacts-service,ts-other-service test",
        "mvn -o -q -pl :ts-other-service test",
        "mvn -o -q -f ts-other-service/pom.xml test",
    }
    for command in refused:
        why = maven_scope_violation(command, SCOPE)
        assert (
            why is not None and "ts-other-service" in why and "ts-contacts-service" in why
        ), command
        with pytest.raises(GuardrailViolation, match="outside"):
            guard.check_call("sandbox_shell", {"command": command})
    # `-pl .` after a `cd` names the current directory - read as the directory
    # the build runs in, which the scope does not name: refused naming it.
    why = maven_scope_violation("cd ts-other-service && mvn -o -q -pl . test", SCOPE)
    assert why is not None and "`ts-other-service`" in why
    # The same scan on the harness's `bash` key: every command key is covered, as the git guard is.
    assert maven_scope_violation("echo mvn", SCOPE) is None
    assert maven_scope_violation("grep -r mvn .", SCOPE) is None


def test_an_unrestricted_scope_allows_the_whole_tree_and_an_undeclared_one_requires_pl() -> None:
    unrestricted = _child(None)
    for command in ("mvn -B -fae test", "mvn -o -q -pl anything test"):
        assert maven_scope_violation(command, None) is None
        assert unrestricted.check_call("sandbox_shell", {"command": command}) == {
            "command": command
        }
    undeclared = _child(())
    assert maven_scope_violation("mvn test", ()) is not None
    with pytest.raises(GuardrailViolation, match="-pl"):
        undeclared.check_call("sandbox_shell", {"command": "mvn test"})
    assert undeclared.check_call(
        "sandbox_shell", {"command": "mvn -o -q -pl anything -am test"}
    ) == {"command": "mvn -o -q -pl anything -am test"}
    assert unrestricted.build_scope is None and undeclared.build_scope == ()
    assert Guardrail(role="x", allowed_tools=set(), workspace=None).build_scope is None


def test_the_child_receives_its_storys_writes_under_as_its_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through `developer_factory(...)(story, writes_under)` in-process, through `AgentSpec.scope` for a
    contained child (`ContainerDispatcher.build_child(story, writes_under)` writes it, `agent_main`
    reads it), and `None` - unrestricted - for the whole-run Developer and the integration pass."""
    settings, ledger = _run(tmp_path, implement_code=True)
    monkeypatch.setattr(factory, "build_sandbox", _refuse_to_build_a_container)
    roles = build_roles(settings, lorekeeper_tools=[], ledger=ledger, sandbox=_docker_sandbox())
    scoped = roles.developer_factory("S-1", writes_under=list(SCOPE))
    assert _guardrail_of(scoped).build_scope == SCOPE
    assert _guardrail_of(roles.developer_factory("S-2")).build_scope == (), "undeclared"
    assert _guardrail_of(roles.developer).build_scope is None
    assert _guardrail_of(roles.integration).build_scope is None
    with pytest.raises(GuardrailViolation, match="outside"):
        _guardrail_of(scoped).check_call("sandbox_shell", {"command": "mvn -pl ts-other test"})
    # The protocol: `scope` round-trips and a child without one reads `None`.
    spec = AgentSpec(
        kind=KIND_CHILD, role="developer", label="developer[S-1]", story="S-1", scope=SCOPE
    )
    assert AgentSpec.from_json(json.loads(json.dumps(spec.to_json()))) == spec
    assert (
        AgentSpec.from_json(
            {"kind": KIND_CHILD, "role": "developer", "label": "developer[S-1]", "story": "S-1"}
        ).scope
        is None
    )
    # The dispatcher writes the story's scope into the spec it launches.
    runner = FakeRunner()
    dispatcher, _ = _dispatcher(
        tmp_path / "d", runner, _dispatcher_settings(tmp_path / "d", AA_IMPLEMENT_CODE="true")
    )
    contained = dispatcher.build_child("S-1", writes_under=list(SCOPE))
    asyncio.run(contained.invoke_async("plan"))
    assert contained.spec is not None and contained.spec.scope == SCOPE
    assert dispatcher.build_child("S-3").spec is None  # not launched yet; the scope rides on launch
    # agent_main hands the spec's scope to the factory.
    seen: list[tuple[str, Any]] = []

    def roles_builder(s: Any, **kwargs: Any) -> Any:
        def build(story: str, writes_under: Any = None) -> Any:
            seen.append((story, writes_under))
            return FakeAgent(None, tool_names=["sandbox_shell", "sandbox_file_editor"])

        return SimpleNamespace(developer_factory=build)

    agent_settings = _agent_settings(tmp_path / "a", AA_IMPLEMENT_CODE="true")
    build_agent(spec, agent_settings, [], {}, roles_builder=roles_builder)
    assert seen == [("S-1", SCOPE)]


async def test_the_pool_hands_each_child_its_declared_write_set() -> None:
    """`DevPool` builds every child with its story's `writes_under` (`[]` for a story that declared none),
    the same declarations `check_wave_disjoint` reads."""
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    node = DevPool(pool, None)
    design = design_of(writes(story_of("S1"), "svc-a/src"), story_of("S2"))
    await node.invoke_async(node_input(design))
    assert pool.scopes == {"S1": ["svc-a/src"], "S2": []}
