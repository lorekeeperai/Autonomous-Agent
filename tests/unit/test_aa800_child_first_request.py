"""What a Developer child's first request holds is cut to what a child uses.

The store tools a child does not call - `list_repositories`, `get_space_overview`,
`find_call_chain`, `space_blast_radius`, `get_document` - the fetch tool and every tool of another
server are withheld from a child (and only from a child); the brief carries neither the section
that repeats the preflight rule nor the example of a document a child does not write; the
pre-fetched page list stands once in the first message. Each cut is on the trace.
"""

import json
from pathlib import Path
from typing import Any

from strands import tool as strands_tool

from autonomous_agent.config import Settings
from autonomous_agent.grounding.prefetch import prefetch_lines
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.nodes.dev_pool import child_first_message
from autonomous_agent.roles.factory import (
    CHILD_WITHHELD_TOOLS,
    _authoring_prompt,
    _child_authoring_prompt,
    build_roles,
    child_tools,
)

_USED = ["search_code", "get_component", "get_file_components", "trace_dependencies", "search_docs"]
_OTHER_SERVER = "mcp__other-server__run_script"


def _tool(name: str) -> Any:
    @strands_tool(name=name, description=f"{name}: " + "what it does and when to use it. " * 12)
    def _impl(query: str) -> str:
        return "ok"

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


def _request_chars(agent: Any) -> tuple[int, int]:
    specs = agent.tool_registry.get_all_tool_specs()
    return len(agent.system_prompt or ""), sum(len(json.dumps(spec)) for spec in specs)


def test_a_child_holds_the_tools_children_call_and_not_the_ones_none_called(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    ledger = new_run(settings, "r1")
    advertised = [*_USED, *sorted(CHILD_WITHHELD_TOOLS - {"git_fetch"}), "search_spaces"]
    roles = build_roles(
        settings,
        lorekeeper_tools=[_tool(name) for name in advertised],
        ledger=ledger,
        require_sandbox=False,
        lorekeeper_full_scope=True,
        extra_role_tools=[_tool("git_fetch"), _tool("bash"), _tool(_OTHER_SERVER)],
    )
    whole = roles.developer
    child = roles.developer_factory("S-1", ["svc-a/src"])
    held = set(child.tool_registry.registry)
    everything = set(whole.tool_registry.registry)

    withheld = everything - held
    assert withheld == {*CHILD_WITHHELD_TOOLS, _OTHER_SERVER}
    # A tool a child uses stays: the store's lookups, the editor, the shell the harness grants, the
    # shared workspace.
    for name in (*_USED, "search_spaces", "file_editor", "bash", "shared_read", "shared_write"):
        assert name in held, name
    # The whole-run Developer holds every tool.
    assert {*CHILD_WITHHELD_TOOLS, _OTHER_SERVER} <= everything

    # The brief: it carries no section a child does not use, and it names no tool it does not hold.
    prompt = child.system_prompt or ""
    assert "## Pre-existing failing tests" in (whole.system_prompt or "")
    assert "## Pre-existing failing tests" not in prompt
    assert "## Example `tasks.md`" in (whole.system_prompt or "")
    assert "## Example `tasks.md`" not in prompt and "# Implementation Plan" not in prompt
    assert "## Fallback guidelines" in prompt and "## Blast radius — a mandatory step" in prompt
    assert "# Your slice of this run: story `S-1`" in prompt
    for name in ("get_space_overview", "find_call_chain"):
        assert f"`{name}`" not in prompt, name

    # The first request is smaller by the withheld definitions and the sections.
    whole_prompt, whole_tools = _request_chars(whole)
    child_prompt, child_tool_chars = _request_chars(child)
    specs = {s["name"]: len(json.dumps(s)) for s in whole.tool_registry.get_all_tool_specs()}
    cut = sum(specs[name] for name in withheld)
    # (A child's `shared_read` takes a `part`: its own definition is a little longer.)
    assert cut > 3_000 and cut - 500 <= whole_tools - child_tool_chars <= cut
    # The brief's authoring part, a child's against the whole-run Developer's (the run and slice
    # sections differ between the two agents, so the whole prompts are not compared).
    saved = len(_authoring_prompt("developer")) - len(_child_authoring_prompt())
    assert saved > 5_000
    assert whole_prompt > 0 and child_prompt == len(prompt)

    events = [e for e in read_trace(ledger) if e.get("phase") == "child_start"]
    assert len(events) == 1
    event = events[0]
    assert event["node"] == "developer" and event["role"] == "developer[S-1]"
    assert event["tools_withheld"] == sorted(withheld)
    assert event["tools_held"] == len(held)
    assert event["system_prompt_chars"] == len(prompt)
    assert event["sections_dropped"] == ["## Pre-existing failing tests", "## Example"]


def test_child_tools_keeps_what_it_is_not_told_to_withhold() -> None:
    tools = [_tool("search_code"), _tool("find_call_chain"), _tool(_OTHER_SERVER), _tool("bash")]
    held, withheld = child_tools(tools)
    assert [t.tool_name for t in held] == ["search_code", "bash"]
    assert withheld == ["find_call_chain", _OTHER_SERVER]
    assert child_tools([]) == ([], [])


def test_the_prefetched_page_list_stands_once_in_the_first_message() -> None:
    stash = {
        "pages": [
            {
                "page": f"blast_radius/svc-{n}@main.upstream.md",
                "space_id": f"svc-{n}@main",
                "direction": "upstream",
                "affected_services": [f"svc-{m}@main" for m in range(n)],
                "state": "fetched",
            }
            for n in range(1, 9)
        ],
        "affected": [f"svc-{m}@main" for m in range(8)],
    }
    lines = prefetch_lines(stash)
    assert len(lines) >= 9
    bullets = "\n".join(f"- {line}" for line in lines)
    blocks = [{"text": "Original Task: do it"}, {"text": f"# Hand-off\n\n{bullets}\n\n## Files"}]
    note = f"# Hand-off for story S-1\n\n- Plan only S-1\n{bullets}\n- land what builds"
    task = child_first_message(
        blocks, None, note, story="S-1", baseline=None, writes_under=[], ledger=None, once=lines
    )
    text = "\n".join(block["text"] for block in task)
    for line in lines:
        assert text.count(line) == 1, line
    assert task[1] == blocks[1], "the hand-off note keeps the list"
    assert task[2]["text"] == "# Hand-off for story S-1\n\n- Plan only S-1\n- land what builds"
