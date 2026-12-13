# tests/unit/test_lorekeeper_grounding.py
from dataclasses import dataclass

import pytest

from autonomous_agent.grounding.lorekeeper import (
    AUTHORITY_TOOLS,
    DEVELOPER_TOOLS,
    IMPLEMENTER_TOOLS,
    LOREKEEPER_READ_TOOLS,
    CorpusNotIngested,
    preflight,
    scope_tools,
)


@dataclass
class FakeTool:
    tool_name: str


@dataclass
class FakeToolWithName:
    name: str


def test_the_eight_lorekeeper_tools_are_named_exactly() -> None:
    assert LOREKEEPER_READ_TOOLS == frozenset(
        {
            "list_repositories",
            "search_spaces",
            "get_space_overview",
            "search_code",
            "get_component",
            "get_file_components",
            "trace_dependencies",
            "find_call_chain",
            "space_blast_radius",  # the whole-repository report
        }
    )


def test_role_scopes_are_subsets_of_the_read_tools() -> None:
    assert AUTHORITY_TOOLS <= LOREKEEPER_READ_TOOLS
    assert DEVELOPER_TOOLS <= LOREKEEPER_READ_TOOLS
    assert IMPLEMENTER_TOOLS <= LOREKEEPER_READ_TOOLS
    assert "trace_dependencies" in AUTHORITY_TOOLS
    assert "trace_dependencies" not in IMPLEMENTER_TOOLS


def test_the_developer_scope_is_the_eight_read_tools_and_the_implementer_scope_is_still_five() -> (
    None
):
    """Three names for two sets, deliberately.

    The Developer is asked to `trace_dependencies` on every component a task touches, so its scope
    is the whole read set - the same one the architect has. `IMPLEMENTER_TOOLS` is the smaller set
    of its two consumers (Business, Executer); the names say who gets what, and the sets may diverge.

    `space_blast_radius` is in every scope — nine read
    tools, six implementer tools. It is a whole-repository *report*, not traversal, so the Business
    Agent and the Executer hold it too; `trace_dependencies` stays out of `IMPLEMENTER_TOOLS`.
    """
    assert DEVELOPER_TOOLS == LOREKEEPER_READ_TOOLS
    assert len(DEVELOPER_TOOLS) == 9
    assert IMPLEMENTER_TOOLS == frozenset(
        {
            "list_repositories",
            "search_spaces",
            "get_space_overview",
            "search_code",
            "get_component",
            "space_blast_radius",
        }
    )
    assert "trace_dependencies" in DEVELOPER_TOOLS
    assert "find_call_chain" in DEVELOPER_TOOLS
    assert "get_file_components" in DEVELOPER_TOOLS
    assert "trace_dependencies" not in IMPLEMENTER_TOOLS


def test_scope_tools_drops_everything_outside_the_allowlist() -> None:
    tools = [
        FakeTool("search_code"),
        FakeToolWithName("jira_create_issue"),
        FakeToolWithName("get_component"),
    ]
    kept = {
        getattr(t, "tool_name", getattr(t, "name", ""))
        for t in scope_tools(tools, IMPLEMENTER_TOOLS)
    }
    assert kept == {"search_code", "get_component"}


def test_preflight_passes_when_the_corpus_has_repositories() -> None:
    all_tools = [FakeTool(name) for name in LOREKEEPER_READ_TOOLS]
    preflight(all_tools, lambda: {"repositories": ["reporting@main"]})


def test_preflight_rejects_an_empty_corpus() -> None:
    all_tools = [FakeTool(name) for name in LOREKEEPER_READ_TOOLS]
    with pytest.raises(CorpusNotIngested, match="no ingested spaces"):
        preflight(all_tools, lambda: {"repositories": []})


def test_preflight_rejects_a_server_missing_the_expected_tools() -> None:
    with pytest.raises(CorpusNotIngested, match="search_code"):
        preflight([FakeTool("list_repositories")], lambda: {"repositories": ["x@main"]})


def test_preflight_rejects_malformed_repository_response() -> None:
    all_tools = [FakeToolWithName(name) for name in LOREKEEPER_READ_TOOLS]
    with pytest.raises(CorpusNotIngested, match="unexpected type NoneType"):
        # returning None is the point of the test, so the type error is expected
        preflight(all_tools, lambda: None)  # type: ignore[arg-type,return-value]


# --- the shapes the real server actually sends -------------------------------
#
# The fakes above encode a shape production
# never sends: a hand-written `{"type": "text"}` block wrapping a `repositories`
# dict. The two tests below use the shapes the server does send.


class FakeMcpClient:
    """Returns content blocks shaped the way the MCP SDK actually shapes them.

    Note what is absent: a `type` key. `get_default_environment`-style blocks carry
    only `text`, so any check keyed on `type` matches nothing.
    """

    def __init__(self, payload: str) -> None:
        self.payload = payload

    def call_tool_sync(self, _name: str, _tool: str, _args: dict) -> dict:
        return {"status": "success", "content": [{"text": self.payload}]}


def test_list_repositories_via_decodes_a_block_with_no_type_key() -> None:
    from autonomous_agent.grounding.lorekeeper import list_repositories_via

    client = FakeMcpClient('[{"space_id": "ts-food-service@master", "component_count": 140}]')
    result = list_repositories_via(client)
    assert isinstance(result, list)
    assert result[0]["space_id"] == "ts-food-service@master"


def test_preflight_accepts_the_bare_list_the_server_returns() -> None:
    all_tools = [FakeTool(name) for name in LOREKEEPER_READ_TOOLS]
    # No exception: a populated corpus arrives as a JSON array, not as a dict.
    preflight(all_tools, lambda: [{"space_id": "ts-food-service@master"}])


def test_preflight_still_rejects_an_empty_list() -> None:
    all_tools = [FakeTool(name) for name in LOREKEEPER_READ_TOOLS]
    with pytest.raises(CorpusNotIngested, match="no ingested spaces"):
        preflight(all_tools, list)
