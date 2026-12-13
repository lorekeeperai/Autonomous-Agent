"""`context_bounds.py`: the pure bounding functions.

Pure functions, no I/O, no raise. The fixtures are small literals in the shapes the Lorekeeper MCP
server returns (a `trace_dependencies` tree with nested `children`, a
`get_component` record with `callers`/`callees`, `search_code` hits under `results`, a bare list from
`get_file_components`), serialised the way the server serialises them (`json.dumps(..., indent=2)`), so
the size ratios measured here are the ratios a role would see. Every test that compacts asserts the one
property the schemas depend on: every component id of the input is in the output verbatim.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from autonomous_agent.context_bounds import (
    DOCUMENT_MAX_CHARS,
    DOCUMENT_TOOLS,
    LOREKEEPER_COMPACT_TOOLS,
    SHELL_CONTEXT_LINES,
    SHELL_HEAD_LINES,
    SHELL_MAX_CHARS,
    SHELL_MAX_TRACE_FRAMES,
    SHELL_STDERR_MAX_CHARS,
    SHELL_TAIL_LINES,
    SHELL_TOOLS,
    cap_shell_output,
    cap_text,
    compact_lorekeeper_result,
    compact_shell_result,
)

pytestmark = pytest.mark.unit


# --- fixtures: the recorded shapes, as small literals ------------------------------------------


def _node(
    component_id: str,
    file: str,
    line: int,
    depth: int,
    edge: dict[str, Any] | None,
    children: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """One node in the shape `trace_dependencies` returns (every key the server writes)."""
    space_id, _, name = component_id.partition("::")
    return {
        "id": component_id,
        "name": name,
        "type": "class" if "#" not in component_id else "method",
        "file": file,
        "line": line,
        "depth": depth,
        "resolved": True,
        "space_id": space_id,
        "edge": edge,
        "children": children or [],
    }


def _imports(target: str) -> dict[str, Any]:
    return {
        "edge_type": "IMPORTS",
        "source": "ast",
        "confidence": 1.0,
        "evidence": f"import {target} -> ts-common@master",
    }


def _calls(callee: str, source: str = "ast") -> dict[str, Any]:
    return {
        "edge_type": "CALLS" if source == "ast" else "CALLS_REMOTE",
        "source": source,
        "confidence": 1.0 if source == "ast" else 0.8,
        "evidence": (
            f"call {callee}"
            if source == "ast"
            else f'restTemplate.exchange("http://ts-order-service:12031/api/v1/orderservice/{callee}")'
        ),
    }


ORDER = "ts-common@master::edu.fudan.common.entity.Order"
ORDER_FILE = "src/main/java/edu/fudan/common/entity/Order.java"

#: Twelve nodes: the root, three importers, eight of their dependents (the shape of an upstream trace
#: at `max_depth=2` on a `ts-common` entity).
TWELVE_NODE_TREE: dict[str, Any] = {
    "root": ORDER,
    "direction": "upstream",
    "max_depth": 2,
    "node_count": 12,
    "edge_count": 11,
    "truncated": False,
    "limits_hit": [],
    "unresolved_endpoints": [],
    "complete": True,
    "spaces_read": ["ts-common@master", "ts-order-service@master", "ts-cancel-service@master"],
    "space_reads": 3,
    "tree": _node(
        ORDER,
        ORDER_FILE,
        21,
        0,
        None,
        [
            _node(
                "ts-order-service@master::order.service.OrderServiceImpl",
                "src/main/java/order/service/OrderServiceImpl.java",
                41,
                1,
                _imports("edu.fudan.common.entity.Order"),
                [
                    _node(
                        "ts-order-service@master::order.controller.OrderController.createNewOrder#1:a1b2c3",
                        "src/main/java/order/controller/OrderController.java",
                        88,
                        2,
                        _calls("order.service.OrderServiceImpl.create"),
                    ),
                    _node(
                        "ts-order-service@master::order.service.OrderServiceImplTest",
                        "src/test/java/order/service/OrderServiceImplTest.java",
                        30,
                        2,
                        _imports("order.service.OrderServiceImpl"),
                    ),
                    _node(
                        "ts-preserve-service@master::preserve.service.PreserveServiceImpl.createOrder#2:9f8e7d",
                        "src/main/java/preserve/service/PreserveServiceImpl.java",
                        212,
                        2,
                        _calls("order", source="heuristic"),
                    ),
                ],
            ),
            _node(
                "ts-order-service@master::order.controller.OrderController",
                "src/main/java/order/controller/OrderController.java",
                27,
                1,
                _imports("edu.fudan.common.entity.Order"),
                [
                    _node(
                        "ts-preserve-service@master::preserve.service.PreserveServiceImpl",
                        "src/main/java/preserve/service/PreserveServiceImpl.java",
                        35,
                        2,
                        _calls("order/refresh", source="heuristic"),
                    ),
                    _node(
                        "ts-execute-service@master::execute.serivce.ExecuteServiceImpl",
                        "src/main/java/execute/serivce/ExecuteServiceImpl.java",
                        22,
                        2,
                        _calls("order/status", source="heuristic"),
                    ),
                    _node(
                        "ts-admin-order-service@master::adminorder.service.AdminOrderServiceImpl.updateOrder#2:c0ffee",
                        "src/main/java/adminorder/service/AdminOrderServiceImpl.java",
                        140,
                        2,
                        _calls("order/admin", source="heuristic"),
                    ),
                ],
            ),
            _node(
                "ts-cancel-service@master::cancel.service.CancelServiceImpl",
                "src/main/java/cancel/service/CancelServiceImpl.java",
                33,
                1,
                _imports("edu.fudan.common.entity.Order"),
                [
                    _node(
                        "ts-cancel-service@master::cancel.controller.CancelController",
                        "src/main/java/cancel/controller/CancelController.java",
                        19,
                        2,
                        _calls("cancel.service.CancelServiceImpl.cancelOrder"),
                    ),
                    _node(
                        "ts-cancel-service@master::cancel.service.CancelServiceImplTest",
                        "src/test/java/cancel/service/CancelServiceImplTest.java",
                        24,
                        2,
                        _imports("cancel.service.CancelServiceImpl"),
                    ),
                ],
            ),
        ],
    ),
}


def _ids(node: dict[str, Any]) -> list[str]:
    found = [str(node["id"])]
    for child in node.get("children", []):
        found.extend(_ids(child))
    return found


def _server_json(payload: Any) -> str:
    """What the MCP server hands the role: pretty-printed at two spaces."""
    return json.dumps(payload, indent=2)


COMPONENT: dict[str, Any] = {
    "id": "ts-order-service@master::order.service.OrderServiceImpl.create#2:497406",
    "type": "method",
    "name": "create",
    "qualified_name": "order.service.OrderServiceImpl.create",
    "file_path": "src/main/java/order/service/OrderServiceImpl.java",
    "start_line": 96,
    "end_line": 131,
    "signature": "create(Order order, HttpHeaders headers)",
    "framework": None,
    "docstring": None,
    "summary": "Creates an order after checking the account. Also validates the trip id.",
    "summary_source": "model",
    "summary_commit_sha": "497406",
    "space_id": "ts-order-service@master",
    "language": "java",
    "callers": [
        {
            "id": "ts-order-service@master::order.controller.OrderController.createNewOrder#1:a1b2c3",
            "edge_type": "CALLS",
            "source": "ast",
            "confidence": 1.0,
            "evidence": "orderService.create(order, headers)",
            "resolved": True,
        },
        {
            "id": "ts-preserve-service@master::preserve.service.PreserveServiceImpl.createOrder#2:9f8e7d",
            "edge_type": "CALLS_REMOTE",
            "source": "heuristic",
            "confidence": 0.8,
            "evidence": 'restTemplate.exchange("http://ts-order-service:12031/api/v1/orderservice/order")',
            "resolved": True,
        },
    ],
    "callees": [
        {
            "id": "ts-order-service@master::order.repository.OrderRepository.save#1:0a026b",
            "edge_type": "CALLS",
            "source": "ast",
            "confidence": 1.0,
            "evidence": "orderRepository.save(order)",
            "resolved": True,
        }
    ],
    "unresolved_callers": [],
    "unresolved_callees": [],
    "spaces_read": ["ts-order-service@master", "ts-preserve-service@master"],
    "space_reads": 2,
}


def _hit(component_id: str, kind: str, file: str, line: int, summary: str | None) -> dict[str, Any]:
    _, _, name = component_id.partition("::")
    return {
        "id": component_id,
        "type": kind,
        "name": name.rsplit(".", 1)[-1].split("#")[0],
        "qualified_name": name.split("#")[0],
        "file_path": file,
        "start_line": line,
        "signature": f"{name.rsplit('.', 1)[-1].split('#')[0]}()",
        "docstring": None,
        "summary": summary,
        "summary_source": "model" if summary else None,
        "summary_commit_sha": None,
        "space_id": component_id.partition("::")[0],
        "language": "java",
        "match": "semantic",
        "score": 0.41,
    }


SEARCH_HITS: dict[str, Any] = {
    "results": [
        _hit(
            "ts-common@master::edu.fudan.common.security.jwt.JWTUtil",
            "class",
            "src/main/java/edu/fudan/common/security/jwt/JWTUtil.java",
            22,
            "Parses and validates JWT tokens. Used by every service's security filter.",
        ),
        _hit(
            "ts-common@master::edu.fudan.common.security.jwt.JWTUtil.getUserName#1:b2ef23",
            "method",
            "src/main/java/edu/fudan/common/security/jwt/JWTUtil.java",
            80,
            None,
        ),
        _hit(
            "ts-auth-service@master::auth.security.jwt.JWTProvider.createToken#1:77aa00",
            "method",
            "src/main/java/auth/security/jwt/JWTProvider.java",
            41,
            "Creates a signed token.",
        ),
    ],
    "truncated": True,
    "coverage": {"spaces_searched": 2},
}

FILE_COMPONENTS: list[dict[str, Any]] = [
    {
        "id": "ts-contacts-service@master::contacts.service.ContactsServiceImpl",
        "type": "class",
        "name": "ContactsServiceImpl",
        "qualified_name": "contacts.service.ContactsServiceImpl",
        "start_line": 19,
        "end_line": 119,
        "signature": None,
    },
    {
        "id": "ts-contacts-service@master::contacts.service.ContactsServiceImpl.delete#2:778b14",
        "type": "method",
        "name": "delete",
        "qualified_name": "contacts.service.ContactsServiceImpl.delete",
        "start_line": 75,
        "end_line": 86,
        "signature": "delete(String contactsId, HttpHeaders headers)",
    },
]


# --- the constants ------------------------------------------------------------------------------


def test_the_constants_are_the_spec_literals() -> None:
    assert LOREKEEPER_COMPACT_TOOLS == (
        "trace_dependencies",
        "get_component",
        "get_file_components",
        "search_code",
    )
    assert SHELL_TOOLS == ("bash", "sandbox_shell")
    assert DOCUMENT_TOOLS == ("get_document", "search_docs")
    assert (SHELL_HEAD_LINES, SHELL_TAIL_LINES, SHELL_MAX_CHARS) == (40, 40, 6_000)
    assert DOCUMENT_MAX_CHARS == 12_000
    # Level-aware shell compaction.
    assert (SHELL_CONTEXT_LINES, SHELL_MAX_TRACE_FRAMES, SHELL_STDERR_MAX_CHARS) == (3, 20, 4_000)


# --- compact_lorekeeper_result -------------------------------------------------------------------


def test_trace_tree_compacts_to_one_line_per_node_and_keeps_every_id() -> None:
    text = _server_json(TWELVE_NODE_TREE)
    ids = _ids(TWELVE_NODE_TREE["tree"])
    assert len(ids) == 12

    out = compact_lorekeeper_result("trace_dependencies", text)

    # One quarter is the bound the line format holds: `<file>:<line>` is ~40% of every node line,
    # and the path is what `writes_under` and a task's `paths` are copied from.
    assert len(out) <= len(text) / 4, (len(out), len(text))
    for component_id in ids:
        assert component_id in out
    lines = out.splitlines()
    node_lines = [line for line in lines if line[:1].isdigit()]
    assert len(node_lines) == 12
    # The header: the root, the direction and the counts.
    assert lines[0] == f"root: {ORDER}"
    assert "upstream" in lines[1] and "nodes 12" in lines[1] and "edges 11" in lines[1]
    # The root carries no edge; a child carries `<depth>  <id>  <edge_type>/<source>  <file>:<line>`.
    assert node_lines[0] == f"0  {ORDER}  {ORDER_FILE}:21"
    assert (
        "1  ts-order-service@master::order.service.OrderServiceImpl  IMPORTS/ast  "
        "src/main/java/order/service/OrderServiceImpl.java:41"
    ) in node_lines
    assert any(line.startswith("2  ") and "CALLS_REMOTE/heuristic" in line for line in node_lines)
    # Depth-first: a node's children follow it before its next sibling.
    order_impl = next(i for i, line in enumerate(node_lines) if "OrderServiceImpl  IMPORTS" in line)
    assert node_lines[order_impl + 1].startswith("2  ")
    # The scaffolding is gone.
    for dropped in ('"children"', '"resolved"', '"confidence"', '"evidence"', "spaces_read"):
        assert dropped not in out
    # The tool name may arrive prefixed the way an MCP client names it.
    assert compact_lorekeeper_result("mcp__lorekeeper__trace_dependencies", text) == out


def test_truncated_and_unresolved_are_named_when_non_empty() -> None:
    quiet = _server_json(TWELVE_NODE_TREE)
    out_quiet = compact_lorekeeper_result("trace_dependencies", quiet)
    for absent in ("truncated", "limits_hit", "unresolved"):
        assert absent not in out_quiet

    loud = dict(TWELVE_NODE_TREE)
    loud["truncated"] = True
    loud["limits_hit"] = ["max_nodes", "max_depth"]
    loud["unresolved_endpoints"] = [
        {
            "id": "ts-ui-dashboard@master::route:GET /api/v1/orderservice/order/{id}",
            "reason": "no space holds the callee",
        },
        "ts-food-service@master::foodsearch.service.FoodServiceImpl.getAllFood#1:beef00",
    ]
    out = compact_lorekeeper_result("trace_dependencies", _server_json(loud))
    header = out.splitlines()[:5]
    assert "truncated: true" in header
    assert any(
        line.startswith("limits_hit: ") and "max_nodes, max_depth" in line for line in header
    )
    assert "ts-ui-dashboard@master::route:GET /api/v1/orderservice/order/{id}" in out
    assert "ts-food-service@master::foodsearch.service.FoodServiceImpl.getAllFood#1:beef00" in out
    assert any(line.startswith("unresolved_endpoints: ") for line in header)
    # The node lines still follow, one per node.
    assert len([line for line in out.splitlines() if line[:1].isdigit()]) == 12


def test_get_component_and_search_hits_compact_to_one_line_each() -> None:
    component_text = _server_json(COMPONENT)
    out = compact_lorekeeper_result("get_component", component_text)
    lines = out.splitlines()
    assert len(out) < len(component_text) / 3
    # The component line: id, type, file:line, first sentence of the summary - and only the first.
    assert lines[0].startswith(f"{COMPONENT['id']}  method  ")
    assert "src/main/java/order/service/OrderServiceImpl.java:96" in lines[0]
    assert "Creates an order after checking the account." in lines[0]
    assert "Also validates" not in out
    # callers: / callees: then one line each, id verbatim with the edge label.
    callers_at = lines.index(next(line for line in lines if line.startswith("callers")))
    callees_at = lines.index(next(line for line in lines if line.startswith("callees")))
    assert callers_at < callees_at
    assert callees_at - callers_at == 3
    for entry in COMPONENT["callers"] + COMPONENT["callees"]:
        assert any(entry["id"] in line and entry["edge_type"] in line for line in lines)
    assert any("CALLS_REMOTE/heuristic" in line for line in lines[callers_at:callees_at])
    assert "orderRepository.save" not in out and "confidence" not in out

    search_text = _server_json(SEARCH_HITS)
    out = compact_lorekeeper_result("search_code", search_text)
    lines = out.splitlines()
    assert len(out) < len(search_text) / 3
    hit_lines = [line for line in lines if "@master::" in line]
    assert len(hit_lines) == 3
    for hit in SEARCH_HITS["results"]:
        assert hit["id"] in out
    assert (
        "ts-common@master::edu.fudan.common.security.jwt.JWTUtil  class  "
        "src/main/java/edu/fudan/common/security/jwt/JWTUtil.java:22  "
        "Parses and validates JWT tokens."
    ) in hit_lines
    assert "Used by every service" not in out
    assert "truncated: true" in lines
    assert "score" not in out and "semantic" not in out

    files_text = _server_json(FILE_COMPONENTS)
    out = compact_lorekeeper_result("get_file_components", files_text)
    hit_lines = [line for line in out.splitlines() if "@master::" in line]
    assert len(hit_lines) == 2
    for hit in FILE_COMPONENTS:
        assert hit["id"] in out
    assert "truncated" not in out
    assert len(out) < len(files_text) / 2


def test_non_json_and_unknown_shapes_return_unchanged() -> None:
    prose = "Error: component not found: ts-common@master::edu.fudan.common.entity.Nope"
    for tool in LOREKEEPER_COMPACT_TOOLS:
        assert compact_lorekeeper_result(tool, prose) is prose
    # Valid JSON in a shape the tool never returns.
    for tool, text in (
        ("trace_dependencies", '{"root": "x", "nodes": []}'),
        ("trace_dependencies", "[1, 2, 3]"),
        ("get_component", '{"foo": 1}'),
        ("search_code", '{"total": 3}'),
        ("get_file_components", '{"file": "a.java"}'),
        ("search_code", "null"),
        ("get_component", '"a string"'),
    ):
        assert compact_lorekeeper_result(tool, text) is text
    # A tool outside the compacted family is left to itself, JSON or not.
    listing = _server_json({"repositories": [{"space_id": "ts-common@master"}]})
    assert compact_lorekeeper_result("list_repositories", listing) is listing
    assert compact_lorekeeper_result("get_document", listing) is listing
    # A short valid tree stays a tree: the function shapes, it does not refuse small inputs.
    tiny = _server_json(
        {"root": ORDER, "direction": "upstream", "tree": _node(ORDER, ORDER_FILE, 1, 0, None)}
    )
    assert compact_lorekeeper_result("trace_dependencies", tiny).splitlines()[0] == f"root: {ORDER}"


# --- cap_shell_output ----------------------------------------------------------------------------


def test_cap_shell_output_keeps_head_and_tail_with_marker_and_leaves_short_text_alone() -> None:
    short = "\n".join(f"[INFO] line {i}" for i in range(10))
    assert cap_shell_output(short) is short

    lines = [f"[INFO] Building module {i:04d} ... done" for i in range(2_000)]
    long = "\n".join(lines) + "\n"
    out = cap_shell_output(long)
    out_lines = out.splitlines()
    assert out_lines[:40] == lines[:40]
    assert out_lines[-40:] == lines[-40:]
    assert len(out_lines) == 81
    marker = out_lines[40]
    assert marker.startswith("… ") and marker.endswith(" omitted …")
    assert "1920 lines" in marker
    omitted_chars = (
        len(long) - len("\n".join(lines[:40]) + "\n") - len("\n".join(lines[-40:]) + "\n")
    )
    assert f"{omitted_chars} chars" in marker
    assert len(out) < len(long)

    # Few lines but far over the character cap: capped by characters, head and tail kept.
    one_line = "x" * 3_000 + "MIDDLE" * 1_000 + "y" * 3_000
    out = cap_shell_output(one_line)
    assert out.startswith("x" * 100) and out.endswith("y" * 100)
    assert "MIDDLE" not in out or out.count("MIDDLE") < 1_000
    assert len(out) <= SHELL_MAX_CHARS + 60
    assert "chars omitted" in out

    # The caps are parameters; the result is never longer than the input.
    out = cap_shell_output("\n".join(str(i) for i in range(30)), head_lines=5, tail_lines=5)
    assert out.splitlines()[:5] == ["0", "1", "2", "3", "4"]
    assert out.splitlines()[-5:] == ["25", "26", "27", "28", "29"]
    assert "20 lines" in out
    tiny = "a\nb\nc\nd\n"
    assert cap_shell_output(tiny, head_lines=1, tail_lines=1) is tiny  # the marker would not pay


# --- compact_shell_result (level-aware shell compaction) ------------------------------------------


STDERR = "WARNING: An illegal reflective access operation has occurred\n"


def _envelope(stdout: str, stderr: str = STDERR) -> str:
    """What Strands' `@tool` makes of `strands.vended_tools.shell`'s `{"output", "error"}` dict: one
    JSON text block, one physical line.
    """
    return json.dumps({"output": stdout, "error": stderr})


def _maven_log() -> str:
    """A 464-line Maven failure log:
    180 download pairs, one deprecation warning in the middle, 40 green test classes, one failure.
    """
    lines = [
        "[INFO] Scanning for projects...",
        "[INFO] ------------------------------------------------------------------------",
        "[INFO] Building ts-order-service 1.0.0",
        "[INFO] --------------------------------[ jar ]---------------------------------",
    ]
    for i in range(180):
        pom = f"https://repo.maven.apache.org/maven2/org/apache/dep{i}/1.{i}.0/dep{i}-1.{i}.0.pom"
        lines.append(f"[INFO] Downloading from central: {pom}")
        lines.append(
            f"[INFO] Downloaded from central: {pom} ({i * 7 + 3} kB at {i % 9 + 1}.2 MB/s)"
        )
    lines += [
        "[INFO] --- maven-compiler-plugin:3.11.0:compile (default-compile) @ ts-order-service ---",
        "[INFO] Compiling 42 source files with javac [debug release 17] to target/classes",
        (
            "[WARNING] /src/main/java/order/OrderServiceImpl.java:[88,23] [deprecation] getById(Long) in"
            " OrderRepository has been deprecated"
        ),
        "[INFO] --- maven-surefire-plugin:3.1.2:test (default-test) @ ts-order-service ---",
    ]
    for i in range(40):
        lines.append(f"[INFO] Running order.service.OrderServiceTest{i}")
        lines.append(
            f"[INFO] Tests run: 6, Failures: 0, Errors: 0, Skipped: 0, Time elapsed: 0.0{i % 9}1 s"
            f" -- in order.service.OrderServiceTest{i}"
        )
    lines += [
        "[INFO] Running order.service.OrderServiceImplTest",
        (
            "[ERROR] Tests run: 6, Failures: 1, Errors: 0, Skipped: 0, Time elapsed: 0.212 s"
            " <<< FAILURE! -- in order.service.OrderServiceImplTest"
        ),
        (
            "[ERROR] order.service.OrderServiceImplTest.getOrderById_returnsOrder -- Time elapsed: 0.031 s"
            " <<< FAILURE!"
        ),
        "org.opentest4j.AssertionFailedError: expected: <ORDER-123> but was: <null>",
        "\tat org.junit.jupiter.api.AssertionFailureBuilder.build(AssertionFailureBuilder.java:151)",
        "\tat org.junit.jupiter.api.AssertEquals.failNotEqual(AssertEquals.java:197)",
        "\tat order.service.OrderServiceImplTest.getOrderById_returnsOrder(OrderServiceImplTest.java:54)",
        "\tat java.base/java.lang.reflect.Method.invoke(Method.java:568)",
        "[INFO] Results:",
        "[ERROR] Failures:",
        "[ERROR]   OrderServiceImplTest.getOrderById_returnsOrder:54 expected: <ORDER-123> but was: <null>",
        "[INFO] Tests run: 246, Failures: 1, Errors: 0, Skipped: 0",
        "[INFO] ------------------------------------------------------------------------",
        "[INFO] BUILD FAILURE",
        "[INFO] Total time:  41.337 s",
        (
            "[ERROR] Failed to execute goal org.apache.maven.plugins:maven-surefire-plugin:3.1.2:test"
            " (default-test) on project ts-order-service: There are test failures."
        ),
    ]
    return "\n".join(lines)


def _pytest_log(passed: int = 100) -> str:
    """A verbose pytest run: `passed` green lines, one failure in the middle, the FAILURES section."""
    lines = [
        "============================= test session starts ==============================",
        "platform linux -- Python 3.14.7, pytest-9.0.0, pluggy-1.6.0",
        "rootdir: /workspace/ts-order-service",
        "configfile: pyproject.toml",
        f"collected {passed + 1} items",
        "",
    ]
    for i in range(passed + 1):
        pct = f"[{(i + 1) * 100 // (passed + 1):3d}%]"
        if i == passed // 2:
            lines.append(f"tests/unit/test_mod.py::test_case_broken FAILED{' ' * 25}{pct}")
        else:
            lines.append(f"tests/unit/test_mod.py::test_case_{i} PASSED{' ' * 30}{pct}")
    lines += [
        "",
        "=================================== FAILURES ===================================",
        "______________________________ test_case_broken ________________________________",
        "",
        "    def test_case_broken() -> None:",
        "        total = sum(range(4))",
        ">       assert total == 7",
        "E       assert 6 == 7",
        "",
        "tests/unit/test_mod.py:23: AssertionError",
        "=========================== short test summary info ============================",
        "FAILED tests/unit/test_mod.py::test_case_broken - assert 6 == 7",
        f"======================== 1 failed, {passed} passed in 2.31s =========================",
    ]
    return "\n".join(lines)


def test_compact_shell_result_decodes_and_re_encodes_the_envelope() -> None:
    text = _envelope(_maven_log())
    assert len(text) == 53_095, "the investigation's sample, byte for byte"

    out = compact_shell_result(text)

    assert len(out) < len(text)
    data = json.loads(out)
    assert list(data) == ["output", "error"], "the shape the model has read all run"
    output = data["output"]
    # The level lines, wherever Maven printed them: the warning in the middle, the failure near the end.
    assert "[WARNING] /src/main/java/order/OrderServiceImpl.java:[88,23] [deprecation]" in output
    assert "org.opentest4j.AssertionFailedError: expected: <ORDER-123> but was: <null>" in output
    assert "OrderServiceImplTest.getOrderById_returnsOrder(OrderServiceImplTest.java:54)" in output
    assert "[INFO] BUILD FAILURE" in output
    assert "There are test failures." in output
    # The 180 download pairs alternate two templates, so they are one omitted gap, not 360 lines.
    assert output.count("Downloading from central") <= 1
    # A green per-class Surefire line is a summary of nothing: of the 40, only two survive, as context
    # (the third line after the warning, the second before the failing class); the failing class's
    # own `Tests run:` line and the aggregate do.
    assert output.count("Failures: 0, Errors: 0") == 2
    # The 53,095-character envelope compacts to about 4% of its size.
    assert len(out) < 2_600, len(out)
    assert "[INFO] Tests run: 246, Failures: 1, Errors: 0, Skipped: 0" in output
    # No character cut: `cap_shell_output`'s line caps saw lines and were not reached.
    assert "chars omitted" not in output
    # No `… 0 lines / N chars omitted …` marker and no cut JSON string.
    assert "0 lines" not in out
    assert data["error"] == STDERR, "stderr whole"


def test_compact_shell_result_keeps_a_failure_with_its_context() -> None:
    # Five words cycling, and a letter-coded index so every line is unique and no two consecutive
    # templates agree (letters are not `<*>`-ed).
    words = ("alpha", "beta", "gamma", "delta", "epsilon")
    lines = [
        f"[INFO] {words[i % 5]} phase {chr(97 + i // 26)}{chr(97 + i % 26)} of the build"
        for i in range(400)
    ]
    assert len(set(lines)) == 400
    lines[200] = "[ERROR] the build step failed: boom"
    text = "\n".join(lines)

    out = compact_shell_result(text)

    kept = out.split("\n")
    assert "[ERROR] the build step failed: boom" in kept
    for i in list(range(197, 200)) + list(range(201, 204)):
        assert lines[i] in kept, i
    assert lines[196] not in kept and lines[204] not in kept
    # Consecutive templates differ (five words cycling), so each gap is one marker with the real count.
    assert "… 197 lines omitted …" in kept and "… 196 lines omitted …" in kept
    assert len(kept) == 9, kept
    assert len(out) < len(text)


def test_compact_shell_result_collapses_same_template_runs() -> None:
    downloads = [
        f"[INFO] Downloading from central: https://repo.maven.apache.org/maven2/org/apache/dep{i}/1.{i}.0/dep{i}-1.{i}.0.pom"
        for i in range(180)
    ]
    lines = (
        ["[INFO] Scanning for projects...", "[INFO] Building ts-order-service 1.0.0"]
        + downloads
        + [
            "[INFO] --- maven-compiler-plugin:3.11.0:compile (default-compile) @ ts-order-service ---",
            "[INFO] Compiling 42 source files with javac [debug release 17] to target/classes",
            "[INFO] --- maven-surefire-plugin:3.1.2:test (default-test) @ ts-order-service ---",
            "[ERROR] Failed to execute goal on project ts-order-service: There are test failures.",
            "[INFO] BUILD FAILURE",
        ]
    )
    text = "\n".join(lines)

    out = compact_shell_result(text)

    kept = out.split("\n")
    (collapsed,) = [line for line in kept if line.endswith(" [×180]")]
    assert collapsed == downloads[0] + " [×180]", "the first line names the noise"
    assert out.count("Downloading from central") == 1
    assert "… 2 lines omitted …" in kept, "the two head lines before the run"
    assert kept[-5:] == lines[-5:], "the three context lines, the error, the summary"
    assert len(out) < len(text)
    # A run shorter than three is not a run: it is counted into the gap.
    short_run = "\n".join(
        [f"[INFO] filler {w}" for w in ("one", "two", "three")] * 30 + ["[ERROR] boom"]
    )
    out = compact_shell_result(short_run)
    assert "[×" not in out and "… 87 lines omitted …" in out


def test_compact_shell_result_caps_a_stack_trace() -> None:
    frames = [f"\tat org.example.Frame{i}.run(Frame{i}.java:{i + 10})" for i in range(60)]
    lines = (
        [f"[INFO] line {i}" for i in range(100)]
        + ["java.lang.IllegalStateException: boom"]
        + frames
        + [
            "Caused by: java.io.IOException: disk",
            "\tat org.example.Io.read(Io.java:5)",
            "\tat org.example.Io.open(Io.java:9)",
        ]
        + [f"[INFO] after {i}" for i in range(100)]
    )
    text = "\n".join(lines)

    out = compact_shell_result(text)

    kept = out.split("\n")
    assert "java.lang.IllegalStateException: boom" in kept
    for i in range(SHELL_MAX_TRACE_FRAMES):
        assert frames[i] in kept, i
    assert frames[SHELL_MAX_TRACE_FRAMES] not in out and frames[59] not in out
    assert "… 40 frames omitted …" in kept
    assert kept.index("… 40 frames omitted …") == kept.index(frames[19]) + 1
    # `Caused by` opens a run of its own, kept whole.
    assert kept[kept.index("Caused by: java.io.IOException: disk") + 1 :][:2] == lines[-102:-100]
    assert len(out) < len(text)
    # A Python traceback's `File "…"` lines are frames too.
    tb = ["Traceback (most recent call last):"]
    for i in range(30):
        tb += [
            f'  File "/workspace/pkg/mod{i}.py", line {i + 1}, in f{i}',
            f"    return f{i + 1}()",
        ]
    tb += ["ValueError: bad value"]
    text = "\n".join([f"[INFO] line {i}" for i in range(100)] + tb)
    out = compact_shell_result(text)
    assert "Traceback (most recent call last):" in out and "ValueError: bad value" in out
    assert out.count('  File "') == SHELL_MAX_TRACE_FRAMES
    assert "frames omitted" in out


def test_compact_shell_result_keeps_stderr_up_to_the_cap() -> None:
    stdout = _maven_log()
    short = compact_shell_result(_envelope(stdout, "one warning\n"))
    assert json.loads(short)["error"] == "one warning\n"
    long_err = "".join(f"warning {i}: something\n" for i in range(400))
    assert len(long_err) > SHELL_STDERR_MAX_CHARS
    out = compact_shell_result(_envelope(stdout, long_err))
    assert json.loads(out)["error"] == cap_text(long_err, SHELL_STDERR_MAX_CHARS)
    # Stderr alone over its cap, stdout tiny: still re-encoded, still shorter.
    text = _envelope("ok\n", long_err)
    out = compact_shell_result(text)
    assert json.loads(out) == {
        "output": "ok\n",
        "error": cap_text(long_err, SHELL_STDERR_MAX_CHARS),
    }
    assert len(out) < len(text)


def test_compact_shell_result_on_plain_text_and_under_the_caps() -> None:
    # The `bash` tool: plain text. Without a level line it is exactly `cap_shell_output`'s head and tail.
    plain = "\n".join(f"[INFO] compiling module {i}" for i in range(400))
    assert compact_shell_result(plain) == cap_shell_output(plain)
    # With a level line it is filtered - the lines are already lines.
    plain_with_error = plain + "\n[ERROR] compilation failed\n"
    out = compact_shell_result(plain_with_error)
    assert out.endswith("[ERROR] compilation failed\n")
    assert "[INFO] compiling module 0 [×397]" in out, "400 lines less the three of context"
    assert len(out) < len(cap_shell_output(plain_with_error))
    # Under the caps nothing moves: the same object, plain or enveloped.
    short = "\n".join(f"[INFO] line {i}" for i in range(10))
    assert compact_shell_result(short) is short
    short_env = _envelope("[ERROR] one line of stdout\n", "")
    assert compact_shell_result(short_env) is short_env
    # A listing over the caps without a level line keeps head and tail of the *decoded* lines.
    listing = "\n".join(f"src/main/java/pkg/File{i}.java" for i in range(300))
    out = compact_shell_result(_envelope(listing, ""))
    kept = json.loads(out)["output"].split("\n")
    assert kept[:40] == listing.split("\n")[:40]
    assert kept[-40:] == listing.split("\n")[-40:]
    assert "220 lines" in kept[40]
    # Over the line cap, under the character cap, with a level line: filtered all the same.
    hundred = "\n".join([f"[INFO] step {i}" for i in range(100)] + ["[ERROR] step 100 failed"])
    assert len(hundred) < SHELL_MAX_CHARS
    out = compact_shell_result(hundred)
    assert "[ERROR] step 100 failed" in out and "[INFO] step 50" not in out
    # Never longer than the input, on every sample above.
    for text in (plain, plain_with_error, short, short_env, _envelope(listing, ""), hundred):
        assert len(compact_shell_result(text)) <= len(text)


def test_compact_shell_result_pytest_sample_keeps_failed_and_e_lines() -> None:
    text = _pytest_log()
    out = compact_shell_result(text)
    kept = out.split("\n")
    assert any(line.startswith("tests/unit/test_mod.py::test_case_broken FAILED") for line in kept)
    assert ">       assert total == 7" in kept
    assert "E       assert 6 == 7" in kept
    assert "tests/unit/test_mod.py:23: AssertionError" in kept
    assert "FAILED tests/unit/test_mod.py::test_case_broken - assert 6 == 7" in kept
    assert (
        "======================== 1 failed, 100 passed in 2.31s =========================" in kept
    )
    # The PASSED lines: three of context on each side of the failure, two under the FAILURES header
    # (its context), and the two runs between them as one `[×N]` line each.
    passed = [line for line in kept if " PASSED" in line]
    assert len(passed) == 10, passed
    assert [line.rsplit(" ", 1)[1] for line in passed if "[×" in line] == ["[×47]", "[×45]"]
    assert any(line.startswith("tests/unit/test_mod.py::test_case_49 PASSED") for line in passed)
    assert any(line.startswith("tests/unit/test_mod.py::test_case_51 PASSED") for line in passed)
    assert len(out) < len(text)
    # Enveloped (sandbox_shell), the same lines survive and the shape is JSON.
    out = compact_shell_result(_envelope(text, ""))
    data = json.loads(out)
    assert "E       assert 6 == 7" in data["output"] and data["error"] == ""


# --- cap_text ------------------------------------------------------------------------------------


def test_cap_text() -> None:
    short = "A page of Confluence prose.\n" * 10
    assert cap_text(short) is short
    assert len(short) < DOCUMENT_MAX_CHARS

    long = "".join(f"paragraph {i}: " + "words " * 20 + "\n" for i in range(400))
    assert len(long) > DOCUMENT_MAX_CHARS
    out = cap_text(long)
    assert out.startswith(long[:DOCUMENT_MAX_CHARS])
    assert out.splitlines()[-1] == f"… {len(long) - DOCUMENT_MAX_CHARS} chars omitted …"
    assert len(out) < len(long)

    out = cap_text("abcdefghij" * 10, max_chars=25)
    assert out.startswith("abcdefghijabcdefghijabcde")
    assert out.endswith("… 75 chars omitted …")
    assert cap_text("abc", max_chars=3) == "abc"


# --- nothing raises --------------------------------------------------------------------------------


GARBAGE: tuple[Any, ...] = (
    b"\x00\xff\xfe not text",
    "",
    "null",
    "[]",
    "{}",
    "{",
    '{"tree": 5}',
    '{"tree": {"children": "x"}}',
    '{"tree": {"id": null, "children": [{"children": null}, 7, "s", {"id": 3, "edge": 9}]}}',
    '{"tree": {"id": "a"}, "unresolved_endpoints": 12, "limits_hit": {"a": 1}, "node_count": "n"}',
    '{"id": "x", "callers": 5, "callees": [1, "y", null, {"edge_type": null}]}',
    '{"id": null, "callers": [], "summary": 12, "file_path": 3, "start_line": "q"}',
    '{"results": [1, "x", null, {"id": 1, "summary": ["a"]}], "truncated": "yes"}',
    '[{"id": 1}, [], null]',
    None,
    12,
    3.5,
    ["a", "b"],
    {"tree": {}},
    "\ud800 lone surrogate <<EOF\n\ud800\nEOF",
    "cat > f <<'EOF'\n" + "x" * 10 + "\n",  # opened, never closed
    "<<EOF\nEOF",
    "<<\n\n",
)


def test_nothing_raises_on_garbage() -> None:
    for junk in GARBAGE:
        for tool in LOREKEEPER_COMPACT_TOOLS + ("get_document", "", None, 7):
            result = compact_lorekeeper_result(tool, junk)  # type: ignore[arg-type]
            if isinstance(junk, str):
                assert isinstance(result, str)
            else:
                assert result is junk
        for capped in (
            cap_shell_output(junk),  # type: ignore[arg-type]
            cap_shell_output(junk, head_lines=0, tail_lines=0, max_chars=0),  # type: ignore[arg-type]
            cap_shell_output(junk, head_lines=-1, tail_lines=-1, max_chars=-1),  # type: ignore[arg-type]
            cap_text(junk),  # type: ignore[arg-type]
            cap_text(junk, max_chars=0),  # type: ignore[arg-type]
            cap_text(junk, max_chars=None),  # type: ignore[arg-type]
            compact_shell_result(junk),  # type: ignore[arg-type]
        ):
            if isinstance(junk, str):
                assert isinstance(capped, str)
                assert len(capped) <= len(junk)  # the caps never grow their input
            else:
                assert capped is junk
    # JSON that is almost the envelope is stdout, not an envelope - and comes back the same object.
    for almost in (
        '{"output": "x", "error": 5}',
        '{"output": ["x"], "error": ""}',
        '{"output": "x"}',
        '{"output": "x", "error": "", "status": 0}',
        '{"error": "", "output": "x"}',
    ):
        assert compact_shell_result(almost) is almost


def test_exit_criteria_non_imitable_heredoc_marker() -> None:
    """There is no transcript note and no elision of a heredoc body, and the module does not know how
    to write either.
    """
    from pathlib import Path

    from autonomous_agent import context_bounds

    assert not hasattr(context_bounds, "elide_heredocs")
    assert not hasattr(context_bounds, "HEREDOC_NOTE_PREFIX")
    assert not hasattr(context_bounds, "UNKNOWN_TARGET")
    source = Path(context_bounds.__file__).read_text(encoding="utf-8")
    assert "transcript note:" not in source and "body elided" not in source
    # A shell command with a heredoc: the one function that sees shell text leaves it whole.
    body = "\n".join(f"line {i}" for i in range(12))
    command = f"cat > /workspace/.exec-logs/aggregate.py <<'EOF'\n{body}\nEOF\npython3 .exec-logs/aggregate.py"
    assert cap_shell_output(command) is command
    root = Path(__file__).resolve().parents[2]
    gotchas = " ".join((root / "docs/gotchas.md").read_text(encoding="utf-8").split())
    assert "heredoc bodies stay in the history as written" in gotchas
    assert "never rewrite what the model wrote" in gotchas


# --- jest and TAP level lines ----------------------------------------------------------------------


def _jest_log() -> str:
    """A verbose jest run over four files: 880 `✓`/`✕` lines, three `✕` failures each far from any
    other level line, their `●` headers with the assertion block, and the summary."""
    lines = ["> quoting-service@17.0.0 test:unit", "> jest --selectProjects=unit", ""]
    for f in range(4):
        lines.append(f"PASS test/unit/handlers/file{f}.test.js")
        for i in range(220):
            lines.append(f"  ✓ handles case {i} of file {f} ({i % 7 + 1} ms)")
    lines[300] = "  ✕ rejects an empty body (12 ms)"
    lines[500] = "  ✕ rejects a negative amount (9 ms)"
    lines[700] = "  ✕ answers 404 for an unknown quote (7 ms)"
    for title in (
        "rejects an empty body",
        "rejects a negative amount",
        "answers 404 for an unknown quote",
    ):
        lines += [
            "",
            f"  ● routes › POST /quotes › {title}",
            "",
            "    expect(received).toBe(expected) // Object.is equality",
            "",
            "    Expected: 400",
            "    Received: 500",
            "",
        ]
    lines += [
        "Test Suites: 3 failed, 37 passed, 40 total",
        "Tests:       3 failed, 877 passed, 880 total",
        "Snapshots:   0 total",
        "Time:        12.345 s",
        "Ran all test suites.",
    ]
    return "\n".join(lines)


def _tap_log() -> str:
    """tape on stdout: 1,200 assertions, two `not ok` with their YAML diagnostics, the plan and the
    footer comments."""
    lines = ["TAP version 13", "# handlers"]
    for i in range(1, 1201):
        if i in (7, 900):
            lines += [
                f"not ok {i} - rejects an empty body with {i}",
                "  ---",
                "    operator: equal",
                "    expected: 400",
                "    actual:   500",
                "  ...",
            ]
        else:
            lines.append(f"ok {i} - returns {i % 7} for case {i}")
    lines += ["", "1..1200", "# tests 1200", "# pass  1198", "# fail  2"]
    return "\n".join(lines)


def test_compact_shell_result_keeps_jest_and_tap_summaries_and_still_elides_green_surefire_classes() -> (
    None
):
    # jest: the summary block, every `✕` and every `●` line survive; the green `✓` lines are context
    # and run heads only.
    text = _jest_log()
    assert text.count("\n") > 900
    out = compact_shell_result(text)
    kept = out.split("\n")
    assert "Tests:       3 failed, 877 passed, 880 total" in kept
    assert "Test Suites: 3 failed, 37 passed, 40 total" in kept
    for line in text.split("\n"):
        if "✕" in line or "●" in line:
            assert line in kept, line
    assert sum(1 for line in kept if "✓" in line) < 40, kept
    assert len(out) < len(text)
    # TAP: `not ok`, `# tests`, `# pass`, `# fail` survive; the `ok N` lines are context and run heads.
    text = _tap_log()
    out = compact_shell_result(text)
    kept = out.split("\n")
    assert "not ok 7 - rejects an empty body with 7" in kept
    assert "not ok 900 - rejects an empty body with 900" in kept
    assert "# tests 1200" in kept and "# pass  1198" in kept and "# fail  2" in kept
    assert "ok 500 - returns 3 for case 500" not in kept
    assert sum(1 for line in kept if line.startswith("ok ")) <= 12, kept
    assert len(out) < len(text)
    # Maven, byte for byte: the sample of `test_compact_shell_result_keeps_a_failure_with_its_context`
    # ...
    words = ("alpha", "beta", "gamma", "delta", "epsilon")
    lines = [
        f"[INFO] {words[i % 5]} phase {chr(97 + i // 26)}{chr(97 + i % 26)} of the build"
        for i in range(400)
    ]
    lines[200] = "[ERROR] the build step failed: boom"
    maven = compact_shell_result("\n".join(lines)).split("\n")
    assert len(maven) == 9 and "… 197 lines omitted …" in maven and "… 196 lines omitted …" in maven
    # ... and the Maven log's 40 green per-class Surefire lines are elided (two survive as
    # context), while the failing class's line and the aggregate are kept.
    output = json.loads(compact_shell_result(_envelope(_maven_log())))["output"]
    assert output.count("Failures: 0, Errors: 0") == 2
    assert "[INFO] Tests run: 246, Failures: 1, Errors: 0, Skipped: 0" in output
