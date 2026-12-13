"""The design roles hold every knowledge-store tool of their scope; another tool
server's tools stay withheld.

A design role decides which parts of an estate a change reaches: any store tool may be the one a
run needs to find a part of it, and a withheld tool is an unknown tool to the role. So Business,
its researchers and the Architect (and its segment agents) hold every store tool. No role is
handed the tools of another tool server (they carry no knowledge of the estate), the integration
pass - not a design role - is withheld the store tools it does not use, and every
`role`/`settings` event sizes what the role holds and names what was withheld.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from strands import tool as strands_tool

from autonomous_agent.config import INTEGRATION_LABEL, Settings
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.role_settings import TOOL_FIELDS, RoleSettingsRecorder
from autonomous_agent.roles.factory import (
    DESIGN_ROLE_LABELS,
    RESEARCH_FAMILIES,
    ROLE_WITHHELD_PREFIXES,
    ROLE_WITHHELD_TOOLS,
    build_roles,
    research_factory,
    research_role,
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


def _tool(name: str) -> Any:
    @strands_tool(name=name, description=f"{name}: " + "what it does and when to use it. " * 12)
    def _impl(query: str) -> str:
        return "ok"

    if name == "space_blast_radius":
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


def _roles(tmp_path: Path) -> tuple[Any, Any]:
    settings = _settings(tmp_path)
    ledger = new_run(settings, "r1")
    roles = build_roles(
        settings,
        lorekeeper_tools=[_tool(name) for name in _STORE],
        ledger=ledger,
        require_sandbox=False,
        lorekeeper_full_scope=True,
        extra_role_tools=[_tool("bash"), *[_tool(n) for n in _OTHER_SERVER]],
        extra_read_only_tools=_OTHER_SERVER,
    )
    return roles, ledger


def _held(agent: Any) -> set[str]:
    return set(agent.tool_registry.registry)


def test_no_store_tool_is_withheld_from_a_design_role() -> None:
    assert set(DESIGN_ROLE_LABELS) == {
        "business",
        research_role("business"),
        "architect_design",
        research_role("architect_design"),
    }
    for role in DESIGN_ROLE_LABELS:
        assert not ROLE_WITHHELD_TOOLS.get(role), role
        held, withheld = role_tools(role, [_tool(name) for name in _STORE])
        assert [t.tool_name for t in held] == _STORE and withheld == [], role
    # Another tool server's tools are withheld from every role.
    assert set(ROLE_WITHHELD_PREFIXES) == {"business", "architect_design", INTEGRATION_LABEL}
    for role in ROLE_WITHHELD_PREFIXES:
        held, withheld = role_tools(role, [_tool(n) for n in ("search_code", *_OTHER_SERVER)])
        assert [t.tool_name for t in held] == ["search_code"], role
        assert [t.tool_name for t in withheld] == _OTHER_SERVER, role
    # The integration pass is not a design role: its store tools are withheld by name.
    assert ROLE_WITHHELD_TOOLS[INTEGRATION_LABEL] == frozenset({"get_document"})


def test_the_design_roles_are_built_with_every_store_tool(tmp_path: Path) -> None:
    roles, _ = _roles(tmp_path)
    business = _held(roles.business)
    architect = _held(roles.architect_design)
    segment = _held(roles.architect_segment_factory(1))
    for label, held in (("business", business), ("architect", architect), ("segment", segment)):
        assert set(_STORE) <= held, (label, set(_STORE) - held)
        assert not held & set(_OTHER_SERVER), label
        assert "bash" in held and "blast_radius_of" in held, label
    # One tool list for the Architect and its segment agents (their requests share a prefix).
    assert segment == architect
    integration = _held(roles.integration)
    assert "get_document" not in integration and not integration & set(_OTHER_SERVER)
    assert set(_STORE) - {"get_document"} <= integration


def test_the_researchers_of_both_design_roles_hold_every_store_tool(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    ledger = new_run(settings, "r1")
    store = [_tool(name) for name in _STORE]
    for family in ("business", "architect_design"):
        prompt, _scope = RESEARCH_FAMILIES[family]
        factory = research_factory(
            settings, family=family, prompt=prompt, lorekeeper_tools=store, ledger=ledger
        )
        assert set(_STORE) <= _held(factory(1, 1)), family


def test_the_settings_event_keeps_its_tool_fields(tmp_path: Path) -> None:
    roles, ledger = _roles(tmp_path)
    for agent in (roles.business, roles.architect_design):
        (recorder,) = [
            provider
            for entries in agent.hooks._registered_callbacks.values()
            for entry in entries
            if isinstance(
                provider := getattr(entry.callback, "__self__", None), RoleSettingsRecorder
            )
        ]
        recorder._before_model_call(SimpleNamespace(agent=agent))
    events = [e for e in read_trace(ledger) if e.get("phase") == "settings"]
    assert {e["role"] for e in events} == {"business", "architect_design"}
    for event in events:
        for field in TOOL_FIELDS:
            assert field in event, field
        assert event["tools_withheld"] == sorted(_OTHER_SERVER)
        assert event["tools_withheld_chars"] > 0
        assert event["tools_held"] == len(_held(getattr(roles, event["role"])))
