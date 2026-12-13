"""A tool that keeps failing the same way is withdrawn for the run.

A run-wide record counts failed results per tool by a normalised error signature; at the limit
every later call of the tool, by any agent, is answered with one line before the tool runs, and an
agent that starts later reads the withdrawn tools in its first message. Store read tools are never
withdrawn; with the limit 0 no hook is attached.
"""

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from strands import tool as strands_tool
from strands.hooks import AfterToolCallEvent, BeforeInvocationEvent, BeforeToolCallEvent

from autonomous_agent import project_config
from autonomous_agent.config import Settings
from autonomous_agent.guardrails import tool_breaker
from autonomous_agent.guardrails.tool_breaker import (
    RECORD_FILE,
    ToolBreaker,
    ToolBreakerRecord,
    breaker_hooks,
    breaker_tools,
    signature_of,
    withdrawn_sentence,
)
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.nodes.dev_pool import child_first_message
from autonomous_agent.roles.factory import build_roles

TOOL = "blast_radius_of"
ERROR = "AccessDenied: request 4821 of session 9f3c2a1b7d4e was refused"


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            "AA_IMPLEMENT_CODE": "1",
        }
    )
    return dataclasses.replace(settings, **overrides) if overrides else settings


def _tool(name: str) -> Any:
    @strands_tool(name=name, description=f"{name}: what it does")
    def _impl(query: str) -> str:
        return "ok"

    return _impl


def _before(name: str = TOOL) -> Any:
    return SimpleNamespace(
        tool_use={"name": name, "toolUseId": "t1", "input": {}}, cancel_tool=None
    )


def _after(name: str = TOOL, text: str = ERROR, status: str = "error", **extra: Any) -> Any:
    result = {"toolUseId": "t1", "status": status, "content": [{"text": text}]}
    return SimpleNamespace(
        tool_use={"name": name, "toolUseId": "t1", "input": {}},
        result=result,
        cancel_message=extra.get("cancel_message"),
    )


def _breaker(ledger: Any, role: str = "architect_design", limit: int = 2) -> ToolBreaker:
    return ToolBreaker(role, ledger, limit=limit)


def _fail(breaker: ToolBreaker, text: str = ERROR, name: str = TOOL) -> None:
    breaker._after_tool_call(_after(name, text))


def test_the_signature_is_the_first_line_with_digits_and_ids_masked() -> None:
    one = signature_of("AccessDenied: request 4821 of session 9f3c2a1b7d4e was refused\nmore")
    two = signature_of("AccessDenied: request 77 of session 0a1b2c3d4e5f was refused\nother tail")
    assert one == two
    assert "4821" not in one and "9f3c2a1b7d4e" not in one and "more" not in one
    assert one.startswith("AccessDenied: request")
    assert signature_of("timeout") != one
    assert signature_of(None) == "" and signature_of("\n\n") == ""


def test_failures_are_counted_per_tool_and_signature_in_a_file_under_the_run_directory(
    tmp_path: Path,
) -> None:
    ledger = new_run(_settings(tmp_path), "r1")
    breaker = _breaker(ledger, limit=3)
    _fail(breaker)
    _fail(breaker, "timeout after 30 s")
    document = json.loads((Path(ledger["run_dir"]) / RECORD_FILE).read_text(encoding="utf-8"))
    assert document["failures"][TOOL] == {
        signature_of(ERROR): 1,
        signature_of("timeout after 99 s"): 1,
    }
    assert document["withdrawn"] == {}
    # Two failures with different signatures withdraw nothing.
    event = _before()
    breaker._before_tool_call(event)
    assert event.cancel_tool is None


def test_at_the_limit_every_later_call_by_any_agent_is_answered_with_one_line(
    tmp_path: Path,
) -> None:
    ledger = new_run(_settings(tmp_path), "r1")
    first = _breaker(ledger, "architect_design")
    _fail(first)
    event = _before()
    first._before_tool_call(event)
    assert event.cancel_tool is None
    _fail(first, ERROR.replace("4821", "5000"))

    # Another agent of the run, with its own hook and its own record object (another process).
    other = ToolBreaker("developer[S-1]", ledger, limit=2, record=ToolBreakerRecord(ledger))
    for breaker in (first, other):
        event = _before()
        breaker._before_tool_call(event)
        line = event.cancel_tool
        assert isinstance(line, str) and "\n" not in line
        assert f"`{TOOL}` is withdrawn for this run" in line
        assert "AccessDenied" in line and "`trace_dependencies`" in line

    withdrawn = [e for e in read_trace(ledger) if e.get("phase") == "withdrawn"]
    assert len(withdrawn) == 1
    assert withdrawn[0]["node"] == "tool" and withdrawn[0]["tool"] == TOOL
    assert withdrawn[0]["failures"] == 2 and withdrawn[0]["signature"] == signature_of(ERROR)

    # The answer to a withdrawn call is not a further failure.
    other._after_tool_call(_after(cancel_message="withdrawn"))
    assert len([e for e in read_trace(ledger) if e.get("phase") == "withdrawn"]) == 1
    assert ToolBreakerRecord(ledger).withdrawn()[TOOL]["failures"] == 2


def test_a_success_before_the_limit_resets_nothing(tmp_path: Path) -> None:
    ledger = new_run(_settings(tmp_path), "r1")
    breaker = _breaker(ledger)
    _fail(breaker)
    breaker._after_tool_call(_after(text="3 services affected", status="success"))
    _fail(breaker)
    assert TOOL in ToolBreakerRecord(ledger).withdrawn()


def test_store_read_tools_are_never_withdrawn(tmp_path: Path) -> None:
    ledger = new_run(_settings(tmp_path), "r1")
    breaker = ToolBreaker(
        "architect_design", ledger, limit=1, tools=("trace_dependencies", "mcp__store__x", TOOL)
    )
    for name in ("trace_dependencies", "search_code", "mcp__store__x", "sandbox_shell"):
        _fail(breaker, name=name)
        _fail(breaker, name=name)
        event = _before(name)
        breaker._before_tool_call(event)
        assert event.cancel_tool is None, name
    assert ToolBreakerRecord(ledger).withdrawn() == {}


def test_the_tools_under_the_limit_are_the_configured_ones() -> None:
    assert breaker_tools() == ("blast_radius_of",)
    assert project_config.default("guardrails.breaker_tools") == ["blast_radius_of"]
    document = {"guardrails": {"breaker_tools": ["blast_radius_of", "search_code", "probe"]}}
    assert breaker_tools(document) == ("blast_radius_of", "probe")


def test_a_missing_or_corrupt_record_never_raises_and_never_blocks_a_call(tmp_path: Path) -> None:
    ledger = new_run(_settings(tmp_path), "r1")
    path = Path(ledger["run_dir"]) / RECORD_FILE
    breaker = _breaker(ledger)
    event = _before()
    breaker._before_tool_call(event)
    assert event.cancel_tool is None and not path.exists()
    for junk in ("{not json", "[1, 2]", json.dumps({"failures": 3, "withdrawn": "x"})):
        path.write_text(junk, encoding="utf-8")
        event = _before()
        breaker._before_tool_call(event)
        assert event.cancel_tool is None
        assert withdrawn_sentence(ledger) == ""
    _fail(breaker)
    _fail(breaker)
    assert TOOL in ToolBreakerRecord(ledger).withdrawn()
    # No run directory: the record lives on the object, and nothing raises.
    loose = ToolBreaker("business", None, limit=1)
    _fail(loose)
    event = _before()
    loose._before_tool_call(event)
    assert isinstance(event.cancel_tool, str)
    # A result of a shape nobody expects.
    breaker._after_tool_call(SimpleNamespace(tool_use=None, result=object()))
    breaker._before_tool_call(SimpleNamespace(tool_use=None, cancel_tool=None))


def test_a_role_that_starts_later_reads_the_withdrawn_tools_in_its_first_message(
    tmp_path: Path,
) -> None:
    ledger = new_run(_settings(tmp_path), "r1")
    assert withdrawn_sentence(ledger) == ""
    breaker = _breaker(ledger)
    agent = SimpleNamespace(messages=[])
    untouched = [{"role": "user", "content": [{"text": "the task"}]}]
    event = SimpleNamespace(agent=agent, messages=untouched)
    breaker._before_invocation(event)
    assert event.messages is untouched

    _fail(breaker)
    _fail(breaker)
    sentence = withdrawn_sentence(ledger)
    assert f"`{TOOL}`" in sentence and "withdrawn" in sentence and "\n" not in sentence

    later = ToolBreaker("business", ledger, limit=2, record=ToolBreakerRecord(ledger))
    event = SimpleNamespace(agent=agent, messages=untouched)
    later._before_invocation(event)
    texts = [block["text"] for block in event.messages[-1]["content"]]
    assert texts == ["the task", sentence]
    # The caller's message is not edited in place, and the sentence stands once.
    assert untouched[0]["content"] == [{"text": "the task"}]
    later._before_invocation(event)
    assert [block["text"] for block in event.messages[-1]["content"]] == ["the task", sentence]
    # Only a first message: a conversation that has begun gains nothing.
    begun = SimpleNamespace(agent=SimpleNamespace(messages=[{"role": "user"}]), messages=untouched)
    later._before_invocation(begun)
    assert begun.messages is untouched


def test_a_child_first_message_names_the_withdrawn_tools(tmp_path: Path) -> None:
    ledger = new_run(_settings(tmp_path), "r1")
    blocks = [{"text": "the design"}]

    def message() -> list[Any]:
        return child_first_message(
            blocks, None, "story note", story="S-1", baseline=None, writes_under=[], ledger=ledger
        )

    before = message()
    breaker = _breaker(ledger)
    _fail(breaker)
    _fail(breaker)
    after = message()
    assert after[: len(before)] == before
    assert after[len(before) :] == [{"text": withdrawn_sentence(ledger)}]
    events = [e for e in read_trace(ledger) if e.get("phase") == "first_message"]
    assert "tools_withdrawn" not in events[0] and events[1]["tools_withdrawn"] == [TOOL]


def _providers(agent: Any, event: type) -> list[Any]:
    entries = agent.hooks._registered_callbacks.get(event, [])
    return [
        provider
        for entry in entries
        if isinstance(provider := getattr(entry.callback, "__self__", None), ToolBreaker)
    ]


def _roles(settings: Settings, ledger: Any) -> Any:
    return build_roles(
        settings,
        lorekeeper_tools=[_tool("search_code"), _tool("trace_dependencies")],
        ledger=ledger,
        require_sandbox=False,
        lorekeeper_full_scope=True,
        extra_role_tools=[_tool("bash")],
    )


def test_every_role_of_a_run_holds_the_breaker_on_one_record(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    assert settings.tool_failure_limit == 2
    ledger = new_run(settings, "r1")
    roles = _roles(settings, ledger)
    agents = [roles.business, roles.architect_design, roles.developer]
    agents.append(roles.developer_factory("S-1", ["billing-service/src"]))
    records = set()
    for agent in agents:
        for event in (BeforeToolCallEvent, AfterToolCallEvent, BeforeInvocationEvent):
            held = _providers(agent, event)
            assert len(held) == 1, (agent.name, event)
            assert held[0].limit == 2
            records.add(id(held[0].record))
    assert len(records) == 1
    assert tool_breaker.record_for(ledger) is tool_breaker.record_for(ledger)


def test_with_the_limit_zero_no_hook_is_attached(tmp_path: Path) -> None:
    settings = _settings(tmp_path, tool_failure_limit=0)
    ledger = new_run(settings, "r1")
    assert breaker_hooks("business", ledger, settings) == []
    roles = _roles(settings, ledger)
    child = roles.developer_factory("S-1", ["billing-service/src"])
    for agent in (roles.business, roles.architect_design, roles.developer, child):
        for event in (BeforeToolCallEvent, AfterToolCallEvent, BeforeInvocationEvent):
            assert _providers(agent, event) == [], (agent.name, event)
    # The same prompts and tool lists as a run with the limit on.
    on = _roles(_settings(tmp_path), new_run(_settings(tmp_path), "r2"))
    for name in ("business", "architect_design", "developer"):
        off_agent, on_agent = getattr(roles, name), getattr(on, name)
        assert off_agent.system_prompt == on_agent.system_prompt.replace("runs/r2/", "runs/r1/")
        assert list(off_agent.tool_registry.registry) == list(on_agent.tool_registry.registry)


def test_the_preflight_runner_follows_the_build_recipe_setting(tmp_path: Path) -> None:
    off = _settings(tmp_path, build_recipe=False, test_preflight=True)
    roles = _roles(off, new_run(off, "r1"))
    assert roles.test_preflight is not None and roles.test_preflight.build_recipe is False
    on = _settings(tmp_path, build_recipe=True, test_preflight=True)
    assert _roles(on, new_run(on, "r2")).test_preflight.build_recipe is True
