"""`blast_radius_of` against a Lorekeeper server whose `space_blast_radius` takes no `format` argument
and answers JSON, and against one that takes `format` and answers markdown.

The call carries `format` only when the advertised schema declares it; a JSON report becomes the markdown
page `prefetch.page_facts` reads; a JSON error or a JSON document of another shape is an error and is
never stored.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.grounding import space_blast_radius as sbr
from autonomous_agent.grounding.prefetch import page_facts

SPACE = "ts-order-service@master"


def _edge(caller: str, seam: str, *, key: str = "caller") -> dict[str, Any]:
    return {
        key: caller,
        "file": "src/main/java/A.java",
        "line": 12,
        "seam": seam,
        "edge": "CALLS_REMOTE/heuristic/1.0",
    }


def _upstream(*, truncated: bool = True, groups: bool = True) -> dict[str, Any]:
    seam = f"{SPACE}::route:GET:/api/v1/orderservice/order/{{orderId}}"
    affected: dict[str, Any] = {}
    if groups:
        affected = {
            "ts-cancel-service@master": {
                "direct": [
                    _edge("ts-cancel-service@master::cancel.CancelServiceImpl.get#2:778b14", seam),
                    _edge("ts-cancel-service@master::cancel.CancelServiceImpl.put#2:c18e87", seam),
                ],
                "files": {
                    "src/main/java/cancel/CancelServiceImpl.java": ["cancel.get", "cancel.put"]
                },
                "entry_routes": [],
                "nodes": 12,
            },
            "ts-seat-service@master": {
                "direct": [
                    _edge("ts-seat-service@master::seat.SeatServiceImpl.distributeSeat", seam)
                ],
                "files": {"src/main/java/seat/SeatServiceImpl.java": ["seat.distributeSeat"]},
                "entry_routes": ["route:POST:/api/v1/seatservice/seats"],
                "nodes": 5,
            },
        }
    return {
        "space_id": SPACE,
        "direction": "upstream",
        "max_depth": 3,
        "seeds": {"count": 28, "routes": 16, "types": 12},
        "affected_spaces": affected,
        "seams_without_callers": {
            "routes": [f"{SPACE}::route:GET:/api/v1/orderservice/welcome"],
            "types": [f"{SPACE}::order.entity.Order", f"{SPACE}::order.OrderApplication"],
        },
        "internal_nodes": 35,
        "node_count": 124,
        "edge_count": 138,
        "truncated": truncated,
        "limits_hit": ["max_depth"] if truncated else [],
        "unresolved_endpoints": [],
        "spaces_read": [SPACE],
        "space_reads": 3 if groups else 1,
        "complete": not truncated,
    }


def _downstream() -> dict[str, Any]:
    return {
        "space_id": SPACE,
        "direction": "downstream",
        "max_depth": 3,
        "seeds": {"count": 75, "routes": 4, "types": 12},
        "dependency_spaces": {
            "ts-common@master": {
                "direct": [
                    {
                        **_edge(
                            "ts-common@master::edu.fudan.common.util.Response",
                            f"{SPACE}::order.service.OrderServiceImpl",
                            key="target",
                        ),
                        "edge": "IMPORTS/ast/1.0",
                    }
                ],
                "files": {"src/main/java/edu/fudan/common/util/Response.java": ["Response"]},
                "entry_routes": [],
                "nodes": 5,
            }
        },
        "components_without_dependencies": {"routes": [f"{SPACE}::route:GET:/welcome"]},
        "truncated": False,
        "limits_hit": [],
        "unresolved_endpoints": [],
        "space_reads": 2,
        "complete": True,
    }


def _raw_tool(
    calls: list[dict[str, Any]],
    *,
    properties: tuple[str, ...],
    answers: dict[str, str] | None = None,
) -> Any:
    """The advertised `space_blast_radius` tool: a schema, and a client that refuses an argument the
    schema does not declare the way the server does."""

    class _Client:
        def call_tool_sync(
            self, tool_use_id: str, name: str, arguments: Any = None, **kw: Any
        ) -> Any:
            sent = dict(arguments or {})
            calls.append(sent)
            unknown = sorted(set(sent) - set(properties))
            if unknown:
                body = {
                    "error": {
                        "code": "internal_error",
                        "message": f"TypeError: got an unexpected keyword argument '{unknown[0]}'",
                    }
                }
                return {"status": "error", "content": [{"text": json.dumps(body)}]}
            if sent.get("format") == "markdown":
                text = f"# Blast radius: {sent['space_id']} (upstream, max_depth 3)\n\n_0 affected service(s)_\n"
            else:
                text = (answers or {}).get(sent["space_id"]) or json.dumps(
                    {**_upstream(), "space_id": sent["space_id"]}
                )
            return {"status": "success", "content": [{"text": text}]}

    spec = {"inputSchema": {"json": {"properties": {name: {} for name in properties}}}}
    return SimpleNamespace(tool_name=sbr.RAW_TOOL, mcp_client=_Client(), tool_spec=spec)


def _pages(root: Path) -> list[str]:
    directory = root / sbr.PAGES_DIR
    return sorted(p.name for p in directory.iterdir()) if directory.is_dir() else []


def test_format_is_sent_only_when_advertised() -> None:
    calls: list[dict[str, Any]] = []
    json_only = sbr.caller_for([_raw_tool(calls, properties=("space_id", "direction"))])
    assert json_only is not None
    json_only(SPACE, "upstream")
    assert calls == [{"space_id": SPACE, "direction": "upstream"}]

    calls.clear()
    older = sbr.caller_for([_raw_tool(calls, properties=("space_id", "direction", "format"))])
    assert older is not None
    older(SPACE, "downstream")
    assert calls == [{"space_id": SPACE, "format": "markdown", "direction": "downstream"}]


def test_a_json_report_becomes_a_page_the_reader_parses() -> None:
    page = sbr.report_from_answer(json.dumps(_upstream()), SPACE, "upstream")
    assert page.startswith(
        f"# Blast radius: {SPACE} (upstream, max_depth 3)\n\n_2 affected service(s)"
    )
    assert "3 direct caller edge(s)" in page
    assert "28 seed(s) (16 routes, 12 types)" in page
    assert "truncated (limits hit: max_depth)" in page
    assert "\n## Affected services\n" in page
    assert "### ts-cancel-service@master" in page
    assert "cancel.CancelServiceImpl.get#2:778b14" in page
    assert "- `src/main/java/seat/SeatServiceImpl.java`: seat.distributeSeat" in page
    assert "route:POST:/api/v1/seatservice/seats" in page
    assert "\n## Seams without callers\n" in page
    assert f"- **types** (2): `{SPACE}::order.entity.Order`" in page
    assert page_facts(page) == {
        "affected_services": ["ts-cancel-service@master", "ts-seat-service@master"],
        "truncated": True,
    }
    complete = sbr.report_from_answer(json.dumps(_upstream(truncated=False)), SPACE, "upstream")
    assert "· complete ·" in complete
    assert page_facts(complete)["truncated"] is False


def test_a_json_report_without_callers_reads_as_no_affected_services() -> None:
    answer = json.dumps(_upstream(truncated=False, groups=False))
    page = sbr.report_from_answer(answer, SPACE, "upstream")
    assert "_0 affected service(s) · 0 direct caller edge(s)" in page
    assert f"No service outside {SPACE} reaches any of its seams." in page
    assert f"`{SPACE}::route:GET:/api/v1/orderservice/welcome`" in page
    assert page_facts(page) == {"affected_services": [], "truncated": False}


def test_a_downstream_json_report_lists_dependencies() -> None:
    page = sbr.report_from_answer(json.dumps(_downstream()), SPACE, "downstream")
    assert page.startswith(
        f"# Blast radius: {SPACE} (downstream, max_depth 3)\n\n_1 dependency service(s)"
    )
    assert "1 direct target edge(s)" in page
    assert "\n## Dependencies\n" in page
    assert "| ts-common@master | 1 |" in page
    assert "ts-common@master::edu.fudan.common.util.Response" in page
    assert "\n## Components without dependencies\n" in page
    assert "## Affected services" not in page


def test_a_json_error_or_unknown_shape_is_an_error_and_is_not_stored(tmp_path: Path) -> None:
    refused = json.dumps({"error": {"code": "unknown_space", "message": "Space not found: nope@x"}})
    assert sbr.report_from_answer(refused, "nope@x", "upstream") == (
        "error: unknown_space: Space not found: nope@x"
    )
    shapeless = sbr.report_from_answer(json.dumps({"space_id": SPACE}), SPACE, "upstream")
    assert shapeless.startswith("error:") and "affected_spaces" in shapeless
    assert sbr.report_from_answer("[1, 2]", SPACE, "upstream").startswith("error:")
    # The wrong direction's report is not this direction's page.
    assert sbr.report_from_answer(json.dumps(_downstream()), SPACE, "upstream").startswith("error:")

    answers = {"nope@x": refused, "odd@x": json.dumps({"space_id": "odd@x"})}
    tool = sbr.build_blast_radius_tool(tmp_path, lambda space, direction: answers[space])
    document = tool(space_ids=["nope@x", "odd@x"])
    assert document.startswith("# Blast radius — 2 spaces: 0 cached, 0 fetched, 2 errors")
    assert "error: unknown_space: Space not found: nope@x" in document
    assert _pages(tmp_path) == []


def test_a_markdown_answer_is_stored_verbatim(tmp_path: Path) -> None:
    markdown = f"# Blast radius: {SPACE} (upstream, max_depth 3)\n\n_0 affected service(s)_\n"
    assert sbr.report_from_answer(markdown, SPACE, "upstream") == markdown
    braces = "{not json} but a report line\n"
    assert sbr.report_from_answer(braces, SPACE, "upstream") == braces
    tool = sbr.build_blast_radius_tool(tmp_path, lambda space, direction: markdown)
    tool(space_ids=[SPACE])
    assert (tmp_path / sbr.PAGES_DIR / sbr.page_name(SPACE, "upstream")).read_text(
        "utf-8"
    ) == markdown


def test_exit_criteria_blast_radius_from_a_json_only_server(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []
    spaces = ["ts-order-service@master", "ts-wait-order-service@master"]
    answers = {
        spaces[1]: json.dumps({**_upstream(truncated=False, groups=False), "space_id": spaces[1]})
    }
    raw = _raw_tool(calls, properties=("space_id", "space_ids", "direction"), answers=answers)
    caller = sbr.caller_for([raw])
    assert caller is not None
    tool = sbr.build_blast_radius_tool(tmp_path, caller)

    document = tool(space_ids=spaces)

    assert document.startswith("# Blast radius — 2 spaces: 0 cached, 2 fetched, 0 errors")
    assert all("format" not in sent for sent in calls) and len(calls) == 2
    assert _pages(tmp_path) == sorted(sbr.page_name(space, "upstream") for space in spaces)
    first = (tmp_path / sbr.PAGES_DIR / sbr.page_name(spaces[0], "upstream")).read_text("utf-8")
    assert page_facts(first) == {
        "affected_services": ["ts-cancel-service@master", "ts-seat-service@master"],
        "truncated": True,
    }
    second = (tmp_path / sbr.PAGES_DIR / sbr.page_name(spaces[1], "upstream")).read_text("utf-8")
    assert page_facts(second) == {"affected_services": [], "truncated": False}
    assert not first.lstrip().startswith("{"), "the page is the report, not the JSON"

    again = tool(space_ids=spaces)
    assert again.startswith("# Blast radius — 2 spaces: 2 cached, 0 fetched, 0 errors")
    assert len(calls) == 2, "a stored page answers the next call"
