"""Facts about the request's tools cache point and the recorded tool-definition sizes, read from the
installed SDK and the product's own construction, so a change to either is seen:

* **a tools cache point before the per-call output tool** - the provider's request model admits
  a cache point at any position of the tools list, and the request sent carries exactly
  one, after the last tool (`docs/gotchas.md`).
* **two agents of one role record different tool-definition sizes** - the recorded size is
  taken at the agent's first call and includes that call's output tool: the difference between
  the design role and one of its detail agents is the difference between their two output
  tools' definitions, and the tools they share are the same definitions.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import botocore
import pytest
from strands.tools.structured_output.structured_output_utils import convert_pydantic_to_tool_spec

from autonomous_agent.nodes.segments import DESIGN_SEGMENTS
from tests.unit.test_roles import Built, _build

#: The difference between the design role's and a detail agent's `tool_definition_chars`.
RECORDED_DIFFERENCE = 77


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Built:
    return _build(tmp_path_factory.mktemp("aa918"), implement_code=True)


def _service_model() -> dict[str, Any]:
    root = Path(botocore.__file__).parent / "data" / "bedrock-runtime"
    path = max(root.glob("*/service-2.json*"))
    opener: Any = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        loaded: dict[str, Any] = json.load(handle)
    return loaded


def test_the_request_model_admits_a_cache_point_anywhere_in_the_tools_list() -> None:
    shapes = _service_model()["shapes"]
    tool = shapes["Tool"]
    assert tool.get("union") is True and "cachePoint" in tool["members"]
    assert tool["members"]["cachePoint"]["shape"] == "CachePointBlock"
    tools = shapes[shapes["ToolConfiguration"]["members"]["tools"]["shape"]]
    assert tools["type"] == "list" and tools["member"] == {"shape": "Tool"}
    assert set(tools) <= {"type", "member", "min", "documentation"}, "no rule about positions"


def test_the_request_sent_today_has_one_tools_cache_point_after_the_last_tool(built: Built) -> None:
    """The request carries exactly one tools cache point, after the last tool."""
    model = built.roles.architect_design.model
    specs = [
        {"name": name, "description": "d", "inputSchema": {"json": {"type": "object"}}}
        for name in ("search_code", "shared_read", "StoryDetails")
    ]
    request = model.format_request([{"role": "user", "content": [{"text": "x"}]}], specs, [])
    tools = request["toolConfig"]["tools"]
    assert [next(iter(entry)) for entry in tools] == ["toolSpec"] * 3 + ["cachePoint"]
    assert tools[-1] == {"cachePoint": {"type": "default"}}


def test_two_agents_of_the_design_role_hold_the_same_tool_definitions(built: Built) -> None:
    role = built.roles.architect_design
    detail = built.roles.architect_segment_factory(1)

    def held(agent: Any) -> dict[str, str]:
        return {
            spec["name"]: json.dumps(spec, sort_keys=True)
            for spec in agent.tool_registry.get_all_tool_specs()
        }

    assert held(role) == held(detail)


def test_the_recorded_difference_is_the_two_output_tools() -> None:
    """The size is recorded at an agent's first call, with that call's output tool in the
    registry: the sketch's for the design role, the details' for a detail agent."""
    sketch = len(json.dumps(convert_pydantic_to_tool_spec(DESIGN_SEGMENTS.sketch_model)))
    details = len(json.dumps(convert_pydantic_to_tool_spec(DESIGN_SEGMENTS.details_model)))
    assert sketch - details == RECORDED_DIFFERENCE


def test_the_decisions_are_written_down() -> None:
    notes = (Path(__file__).resolve().parents[2] / "docs" / "gotchas.md").read_text("utf-8")
    assert "Three cost candidates measured, NOT BUILT" in notes
