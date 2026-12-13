"""A role holds the tools it uses, and its `role`/`settings` event sizes what it holds.

Another tool server's tools are withheld from every role, and the integration pass is withheld the
store tools it does not use. A tool a role's prompt names, every tool of the shipped scope and
every tool of a role with no entry (the whole-run Developer) stay. The names stay admitted, so a
call to a withheld tool is an unknown tool, not a refusal. The event carries the count, the
definition characters and the names withheld.

The design roles - the Business Agent, its researchers, the Architect and its segment agents -
hold every store tool: any of them may be the one a run needs to find a part of the estate.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from strands import tool as strands_tool

from autonomous_agent.config import INTEGRATION_LABEL, Settings
from autonomous_agent.grounding.lorekeeper import (
    AUTHORITY_TOOLS,
    DEVELOPER_TOOLS,
    IMPLEMENTER_TOOLS,
)
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.role_settings import (
    FALLBACK_FIELDS,
    TOOL_FIELDS,
    RoleSettingsRecorder,
    definition_chars,
)
from autonomous_agent.roles.factory import (
    RESEARCH_FAMILIES,
    ROLE_WITHHELD_PREFIXES,
    ROLE_WITHHELD_TOOLS,
    build_roles,
    research_factory,
    role_tools,
)

_STORE = [
    "list_repositories",
    "search_spaces",
    "get_space_overview",
    "search_code",
    "get_component",
    "get_file_components",
    "trace_dependencies",
    "find_call_chain",
    "space_blast_radius",
    "search_docs",
    "get_document",
]
_OTHER_SERVER = ["mcp__other-server__run_script", "mcp__other-server__read_page"]
_DEAD = {"get_document"}


def _tool(name: str) -> Any:
    @strands_tool(name=name, description=f"{name}: " + "what it does and when to use it. " * 12)
    def _impl(query: str) -> str:
        return "ok"

    if name == "space_blast_radius":
        # What `space_blast_radius.caller_for` reads off the advertised tool: its client.
        _impl.mcp_client = SimpleNamespace(call_tool_sync=lambda *a, **k: {})  # type: ignore[attr-defined]
    return _impl


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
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


def _roles(tmp_path: Path, *, full_scope: bool = True) -> tuple[Any, Any]:
    settings = _settings(tmp_path)
    ledger = new_run(settings, "r1")
    roles = build_roles(
        settings,
        lorekeeper_tools=[_tool(name) for name in _STORE],
        ledger=ledger,
        require_sandbox=False,
        lorekeeper_full_scope=full_scope,
        extra_role_tools=[
            _tool("git_fetch"),
            _tool("bash"),
            *[_tool(n) for n in _OTHER_SERVER],
        ],
        extra_read_only_tools=_OTHER_SERVER,
    )
    return roles, ledger


def _held(agent: Any) -> set[str]:
    return set(agent.tool_registry.registry)


def test_each_role_is_built_without_the_tools_it_never_called(tmp_path: Path) -> None:
    roles, _ = _roles(tmp_path)
    business = _held(roles.business)
    architect = _held(roles.architect_design)
    segment = _held(roles.architect_segment_factory(1))
    integration = _held(roles.integration)
    whole = _held(roles.developer)

    for held in (business, architect, segment, integration):
        assert not held & set(_OTHER_SERVER)
    assert not integration & _DEAD
    # A design role holds every store tool.
    for held in (business, architect, segment):
        assert set(_STORE) <= held

    # A tool a role's prompt names stays.
    for name in (
        "list_repositories",
        "search_spaces",
        "get_space_overview",
        "search_code",
        "get_component",
        "search_docs",
        "dispatch_research",
        "resolve_gap",
        "bash",
        "git_fetch",
        "shared_read",
        "shared_write",
        "shared_list",
        "blast_radius_of",
        "space_blast_radius",
    ):
        assert name in business, name
    for name in (
        "search_code",
        "get_component",
        "get_file_components",
        "trace_dependencies",
        "find_call_chain",
        "list_repositories",
        "search_spaces",
        "get_space_overview",
        "search_docs",
        "dispatch_research",
        "bash",
        "git_fetch",
        "shared_read",
        "blast_radius_of",
    ):
        assert name in architect, name
    # A segment Architect is neither more nor less capable than the role it stands in for (and its
    # request shares the Architect's cached prefix only while the two tool lists are one).
    assert segment == architect
    for name in ("search_code", "get_component", "trace_dependencies", "search_docs", "bash"):
        assert name in integration, name
    assert "file_editor" in integration and "shared_read" in integration
    # The whole-run Developer has no entry: it holds every tool.
    assert {*_STORE, *_OTHER_SERVER, "git_fetch", "bash"} <= whole


def test_researchers_keep_what_researchers_called(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    ledger = new_run(settings, "r1")
    store = [_tool(name) for name in _STORE]
    held: dict[str, set[str]] = {}
    for family in ("business", "architect_design"):
        prompt, _scope = RESEARCH_FAMILIES[family]
        factory = research_factory(
            settings, family=family, prompt=prompt, lorekeeper_tools=store, ledger=ledger
        )
        held[family] = _held(factory(1, 1))
    # The Business researchers hold `get_document` and `find_call_chain`.
    assert set(_STORE) <= held["business"]
    # The Architect's researchers are told the raw blast radius and the call chain: nothing withheld.
    assert set(_STORE) <= held["architect_design"]


def test_the_shipped_scope_is_what_it_was(tmp_path: Path) -> None:
    """Every withheld name lies outside the scoped sets, so a run that did not widen the store's
    scope hands each role every store tool of its scope; only another server's tools go."""
    roles, _ = _roles(tmp_path, full_scope=False)
    assert _held(roles.business) & set(_STORE) == set(IMPLEMENTER_TOOLS)
    assert _held(roles.architect_design) & set(_STORE) == set(AUTHORITY_TOOLS)
    assert _held(roles.integration) & set(_STORE) == set(DEVELOPER_TOOLS)
    assert not ROLE_WITHHELD_TOOLS["business"] & IMPLEMENTER_TOOLS
    assert not ROLE_WITHHELD_TOOLS["business_research"] & IMPLEMENTER_TOOLS
    assert not ROLE_WITHHELD_TOOLS["architect_design"] & AUTHORITY_TOOLS
    assert not ROLE_WITHHELD_TOOLS[INTEGRATION_LABEL] & DEVELOPER_TOOLS
    for agent in (roles.business, roles.architect_design, roles.integration):
        assert not _held(agent) & set(_OTHER_SERVER)
        assert "blast_radius_of" in _held(agent)


def test_role_tools_withholds_by_name_and_prefix_and_keeps_the_rest() -> None:
    tools = [_tool(n) for n in ("search_code", "get_document", _OTHER_SERVER[0], "bash")]
    held, withheld = role_tools(INTEGRATION_LABEL, tools)
    assert [t.tool_name for t in held] == ["search_code", "bash"]
    assert [t.tool_name for t in withheld] == ["get_document", _OTHER_SERVER[0]]
    # A design role is withheld another server's tools by prefix and no store tool by name.
    for role in ("business", "architect_design"):
        held, withheld = role_tools(role, tools)
        assert [t.tool_name for t in held] == ["search_code", "get_document", "bash"], role
        assert [t.tool_name for t in withheld] == [_OTHER_SERVER[0]], role
        assert ROLE_WITHHELD_TOOLS[role] == frozenset()
    assert ROLE_WITHHELD_TOOLS["business_research"] == frozenset()
    # A role with no entry holds everything: the whole-run Developer, a child (its own rule),
    # the Architect's researchers, the test preflight.
    for role in ("developer", "developer[S-1]", "architect_research", "developer[test_preflight]"):
        kept, none = role_tools(role, tools)
        assert kept == tools and none == []
    assert set(ROLE_WITHHELD_PREFIXES) == {"business", "architect_design", INTEGRATION_LABEL}
    assert "business_research" in ROLE_WITHHELD_TOOLS
    # No role's withheld set holds a tool the role is expected to call.
    called = {
        "business": {"list_repositories", "search_docs", "search_spaces", "get_space_overview"},
        "architect_design": {"trace_dependencies", "get_file_components", "get_component"},
        "business_research": {"search_code", "get_component", "get_file_components"},
        INTEGRATION_LABEL: {"search_docs"},
    }
    for role, names in called.items():
        assert not ROLE_WITHHELD_TOOLS[role] & names, role


def test_the_settings_event_carries_the_tool_count_the_sizes_and_the_names_withheld(
    tmp_path: Path,
) -> None:
    roles, ledger = _roles(tmp_path)
    agent = roles.business
    (recorder,) = [
        provider
        for entries in agent.hooks._registered_callbacks.values()
        for entry in entries
        if isinstance(provider := getattr(entry.callback, "__self__", None), RoleSettingsRecorder)
    ]
    recorder._before_model_call(SimpleNamespace(agent=agent))
    recorder._before_model_call(SimpleNamespace(agent=agent))
    (event,) = [e for e in read_trace(ledger) if e.get("phase") == "settings"]
    # An authoring role's event ends with what its fallback left out.
    assert tuple(k for k in event if k not in FALLBACK_FIELDS)[-len(TOOL_FIELDS) :] == TOOL_FIELDS
    specs = agent.tool_registry.get_all_tool_specs()
    assert event["tools_held"] == len(specs)
    assert event["tool_definition_chars"] == sum(len(json.dumps(s)) for s in specs)
    # The Business Agent is withheld no store tool - only the other server's.
    assert event["tools_withheld"] == sorted(_OTHER_SERVER)
    withheld = [_tool(n) for n in event["tools_withheld"]]
    assert event["tools_withheld_chars"] == definition_chars(withheld) > 0

    # A role that withholds nothing says so; an event with no readable agent leaves the sizes unknown.
    settings = _settings(tmp_path / "plain")
    led = new_run(settings, "r2")
    plain = RoleSettingsRecorder("developer", led, settings.built_model("developer"), settings)
    plain._before_model_call(SimpleNamespace())
    (bare,) = [e for e in read_trace(led) if e.get("phase") == "settings"]
    assert bare["tools_withheld"] == [] and bare["tools_withheld_chars"] == 0
    assert bare["tools_held"] is None and bare["tool_definition_chars"] is None
