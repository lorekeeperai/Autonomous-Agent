"""`ContextBounder`: what a tool result and a shell command look like after the hook has run.

The hook sits on `AfterToolCallEvent`, the same place `RoleActivityRecorder` counts, and it edits
one thing in place: the text blocks of the result that is about to be appended to the conversation.
The `toolUse` that just ran is left exactly as the model wrote it - heredoc bodies included.
The edit lands at the tail of the history, so the cached
prompt prefix is untouched. Events are `SimpleNamespace` stand-ins, as in `test_activity.py`:
a real event needs a model to request a tool, and these assertions are about text, not Bedrock.
"""

from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent import context_bounds
from autonomous_agent.context_hook import (
    PHASE_BOUNDED,
    PHASE_FAILED,
    TRACE_NODE,
    ContextBounder,
    bare_tool_name,
)
from autonomous_agent.shared_workspace import SHARED_TOOLS

TREE = {
    "root": "ts-common@master::edu.fudan.common.entity.Order",
    "direction": "upstream",
    "max_depth": 1,
    "node_count": 3,
    "edge_count": 2,
    "truncated": False,
    "limits_hit": [],
    "unresolved_endpoints": [],
    "tree": {
        "id": "ts-common@master::edu.fudan.common.entity.Order",
        "name": "edu.fudan.common.entity.Order",
        "type": "class",
        "file": "src/main/java/edu/fudan/common/entity/Order.java",
        "line": 16,
        "depth": 0,
        "resolved": True,
        "space_id": "ts-common@master",
        "edge": None,
        "children": [
            {
                "id": f"ts-cancel-service@master::cancel.service.{n}",
                "name": f"cancel.service.{n}",
                "type": "class",
                "file": f"src/main/java/cancel/service/{n}.java",
                "line": 29,
                "depth": 1,
                "resolved": True,
                "space_id": "ts-cancel-service@master",
                "edge": {
                    "edge_type": "IMPORTS",
                    "source": "ast",
                    "confidence": 1.0,
                    "evidence": "import edu.fudan.common.entity.Order -> ts-common@master",
                },
                "children": [],
            }
            for n in ("CancelServiceImpl", "CancelServiceImplTest")
        ],
    },
}

HEREDOC = (
    "cd ts-station-service && cat > src/main/java/Station.java <<'EOF'\n"
    + "\n".join(f"line {i} of the file body" for i in range(50))
    + "\nEOF\ngit status --short ."
)


def _ledger(tmp_path: pathlib.Path) -> dict[str, Any]:
    run = tmp_path / "run"
    run.mkdir()
    return {"run_dir": str(run)}


def _trace(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    path = pathlib.Path(ledger["run_dir"]) / "trace.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _result(*texts: str, extra: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    content: list[dict[str, Any]] = [{"text": t} for t in texts]
    content.extend(extra or [])
    return {"toolUseId": "t-1", "status": "success", "content": content}


def _event(
    name: str,
    result: Any,
    command: str | None = None,
    *,
    same_object: bool = True,
    tool_use_id: str = "t-1",
) -> Any:
    tool_use: dict[str, Any] = {"toolUseId": tool_use_id, "name": name, "input": {}}
    if command is not None:
        tool_use["input"]["command"] = command
    in_message = tool_use if same_object else json.loads(json.dumps(tool_use))
    agent = SimpleNamespace(
        messages=[
            {"role": "user", "content": [{"text": "go"}]},
            {"role": "assistant", "content": [{"text": "running"}, {"toolUse": in_message}]},
        ]
    )
    return SimpleNamespace(agent=agent, tool_use=tool_use, result=result, selected_tool=None)


def test_bare_tool_name_accepts_both_naming_conventions() -> None:
    assert bare_tool_name("trace_dependencies") == "trace_dependencies"
    assert bare_tool_name("mcp__lorekeeper__trace_dependencies") == "trace_dependencies"
    assert bare_tool_name("") == ""
    assert bare_tool_name(None) == ""


def test_lorekeeper_result_is_compacted_in_place_and_one_bounded_event_is_written(
    tmp_path: pathlib.Path,
) -> None:
    ledger = _ledger(tmp_path)
    raw = json.dumps(TREE, indent=2)
    event = _event("mcp__lorekeeper__trace_dependencies", _result(raw))
    ContextBounder("architect_design", ledger)._after_tool_call(event)
    text = event.result["content"][0]["text"]
    assert text == context_bounds.compact_lorekeeper_result("trace_dependencies", raw)
    assert len(text) < len(raw)
    for node in ("CancelServiceImpl", "CancelServiceImplTest", "entity.Order"):
        assert node in text
    events = _trace(ledger)
    assert len(events) == 1
    (ev,) = events
    assert ev["node"] == TRACE_NODE and ev["phase"] == PHASE_BOUNDED
    assert ev["role"] == "architect_design" and ev["tool"] == "trace_dependencies"
    assert ev["before_chars"] == len(raw) and ev["after_chars"] == len(text)
    assert ev["before_chars"] > ev["after_chars"]


def test_shell_result_is_capped_and_the_command_is_left_intact(tmp_path: pathlib.Path) -> None:
    ledger = _ledger(tmp_path)
    # Plain text, no level line (the `bash` tool): `compact_shell_result` is the plain head and tail.
    build_log = "\n".join(f"[INFO] compiling module {i}" for i in range(400))
    for same_object in (True, False):
        event = _event("bash", _result(build_log), HEREDOC, same_object=same_object)
        command = event.tool_use["input"]["command"]
        ContextBounder("developer", ledger)._after_tool_call(event)
        capped = event.result["content"][0]["text"]
        assert capped == context_bounds.compact_shell_result(build_log)
        assert capped == context_bounds.cap_shell_output(build_log)
        assert len(capped) < len(build_log)
        # The command the model wrote is the command it keeps reading: the same object, every line.
        assert event.tool_use["input"]["command"] is command and command == HEREDOC
        assert "line 7 of the file body" in command
        assert event.agent.messages[-1]["content"][1]["toolUse"]["input"]["command"] == HEREDOC
    events = _trace(ledger)
    assert len(events) == 2
    for ev in events:
        assert ev["tool"] == "bash"
        assert ev["before_chars"] == len(build_log)
        assert ev["after_chars"] == len(context_bounds.cap_shell_output(build_log))
    # The `sandbox_shell` envelope (level-aware shell compaction): Strands' `@tool` hands
    # the hook `{"output": …, "error": …}` as one JSON line. The block is JSON again afterwards, holds
    # the level lines, and is not the cut string `cap_shell_output` made of it; the command is intact.
    failing_log = build_log + "\n[ERROR] compilation failed: 3 errors\n"
    envelope = json.dumps({"output": failing_log, "error": "warning: deprecated API\n"})
    event = _event("sandbox_shell", _result(envelope), HEREDOC)
    command = event.tool_use["input"]["command"]
    ContextBounder("developer", ledger)._after_tool_call(event)
    bounded = event.result["content"][0]["text"]
    assert bounded == context_bounds.compact_shell_result(envelope)
    assert bounded != context_bounds.cap_shell_output(envelope)
    data = json.loads(bounded)
    assert list(data) == ["output", "error"]
    assert "[ERROR] compilation failed: 3 errors" in data["output"]
    assert "[INFO] compiling module 0 [×397]" in data["output"]
    assert data["error"] == "warning: deprecated API\n"
    assert event.tool_use["input"]["command"] is command and command == HEREDOC
    assert event.agent.messages[-1]["content"][1]["toolUse"]["input"]["command"] == HEREDOC
    (ev,) = _trace(ledger)[2:]
    assert (ev["node"], ev["phase"], ev["tool"]) == (TRACE_NODE, PHASE_BOUNDED, "sandbox_shell")
    assert ev["before_chars"] == len(envelope) and ev["after_chars"] == len(bounded)
    assert ev["before_chars"] > ev["after_chars"]


def test_document_tools_are_capped(tmp_path: pathlib.Path) -> None:
    ledger = _ledger(tmp_path)
    page = "word " * 5_000
    event = _event("get_document", _result(page))
    ContextBounder("business", ledger)._after_tool_call(event)
    text = event.result["content"][0]["text"]
    assert text == context_bounds.cap_text(page)
    assert len(text) <= context_bounds.DOCUMENT_MAX_CHARS + 100
    (ev,) = _trace(ledger)
    assert ev["tool"] == "get_document" and ev["before_chars"] > ev["after_chars"]


def test_a_shared_read_result_is_capped(tmp_path: pathlib.Path) -> None:
    """A `shared_read` over 40,000 characters is capped, marked.

    The bound is on what lands in the context, marker included - so a result one character over the cap
    is cut and marked rather than let through, which is where `cap_shared_read` parts from `cap_text` (a
    document one character over its cap is returned whole, because the marker would make it longer). The
    other two shared tools are not touched: a listing and a write acknowledgement are short by
    construction, so the family is the read tool alone.
    """
    assert context_bounds.SHARED_READ_MAX_CHARS == 40_000
    assert context_bounds.SHARED_READ_TOOLS == (SHARED_TOOLS[0],) == ("shared_read",)
    ledger = _ledger(tmp_path)
    page = "x" * 40_001
    event = _event("shared_read", _result(page))
    ContextBounder("developer[S1]", ledger)._after_tool_call(event)
    text = event.result["content"][0]["text"]
    assert text == context_bounds.cap_shared_read(page)
    assert text != page and "chars omitted" in text
    assert len(text) <= context_bounds.SHARED_READ_MAX_CHARS
    assert text.startswith("x" * 39_000), "the head is kept, the tail is what goes"
    (ev,) = _trace(ledger)
    assert ev["node"] == TRACE_NODE and ev["phase"] == PHASE_BOUNDED
    assert ev["tool"] == "shared_read" and ev["role"] == "developer[S1]"
    assert ev["before_chars"] == 40_001 and ev["after_chars"] == len(text)

    # At the cap: the same object, no event. The two other shared tools pass through untouched.
    exact = "y" * 40_000
    at_cap = _event("shared_read", _result(exact))
    ContextBounder("business", ledger)._after_tool_call(at_cap)
    assert at_cap.result["content"][0]["text"] is exact
    for other in ("shared_write", "shared_list"):
        untouched = _event(other, _result(page))
        ContextBounder("business", ledger)._after_tool_call(untouched)
        assert untouched.result["content"][0]["text"] is page, other
    assert len(_trace(ledger)) == 1


def test_unknown_tools_and_non_text_blocks_are_untouched_and_write_no_event(
    tmp_path: pathlib.Path,
) -> None:
    ledger = _ledger(tmp_path)
    big = "x" * 50_000
    image = {"image": {"format": "png", "source": {"bytes": b"\x00"}}}
    untouched = _event("file_editor", _result(big, extra=[image]))
    ContextBounder("developer", ledger)._after_tool_call(untouched)
    assert untouched.result["content"][0]["text"] == big
    assert untouched.result["content"][1] is image
    # A bounded tool whose only blocks are not text: nothing to do, nothing written.
    json_only = _event("search_code", {"toolUseId": "t-1", "status": "success", "content": [image]})
    ContextBounder("developer", ledger)._after_tool_call(json_only)
    assert json_only.result["content"][0] is image
    # A shell command without a heredoc and a short result: no size change, no event.
    plain = _event("bash", _result("ok"), "ls -la")
    ContextBounder("developer", ledger)._after_tool_call(plain)
    assert plain.tool_use["input"]["command"] == "ls -la"
    assert _trace(ledger) == []


def test_disabled_hook_is_a_no_op(tmp_path: pathlib.Path) -> None:
    ledger = _ledger(tmp_path)
    raw = json.dumps(TREE)
    event = _event("trace_dependencies", _result(raw), HEREDOC)
    ContextBounder("developer", ledger, enabled=False)._after_tool_call(event)
    assert event.result["content"][0]["text"] == raw
    assert event.tool_use["input"]["command"] == HEREDOC
    assert _trace(ledger) == []


def test_a_failing_rewrite_leaves_the_result_and_writes_a_failed_event(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autonomous_agent import context_hook

    def boom(*_: Any, **__: Any) -> str:
        raise RuntimeError("compactor exploded")

    monkeypatch.setattr(context_hook, "compact_lorekeeper_result", boom)
    ledger = _ledger(tmp_path)
    raw = json.dumps(TREE)
    event = _event("trace_dependencies", _result(raw))
    ContextBounder("architect_design", ledger)._after_tool_call(event)  # must not raise
    assert event.result["content"][0]["text"] == raw
    (ev,) = _trace(ledger)
    assert ev["node"] == TRACE_NODE and ev["phase"] == PHASE_FAILED
    assert ev["tool"] == "trace_dependencies"
    assert "RuntimeError" in ev["error"] and "compactor exploded" in ev["error"]


def test_nothing_raises_on_malformed_events(tmp_path: pathlib.Path) -> None:
    ledger = _ledger(tmp_path)
    hook = ContextBounder("developer", ledger)
    hook._after_tool_call(SimpleNamespace())
    hook._after_tool_call(SimpleNamespace(tool_use=None, result=None))
    hook._after_tool_call(SimpleNamespace(tool_use={"name": "bash"}, result="not a dict"))
    hook._after_tool_call(SimpleNamespace(tool_use={"name": "bash", "input": None}, result={}))
    hook._after_tool_call(
        SimpleNamespace(
            tool_use={"name": "bash", "input": {"command": 42}},
            result={"content": [{"text": None}, "junk", 7]},
            agent=None,
        )
    )
    # Malformed events are not rewrites; a `failed` event may be written but never a raise.
    assert all(ev["node"] == TRACE_NODE for ev in _trace(ledger))


def test_ledger_less_hook_still_rewrites() -> None:
    raw = json.dumps(TREE, indent=2)
    event = _event("trace_dependencies", _result(raw), HEREDOC)
    ContextBounder("developer", None)._after_tool_call(event)
    assert len(event.result["content"][0]["text"]) < len(raw)


def test_register_hooks_subscribes_to_after_tool_call_only() -> None:
    registered: list[Any] = []
    registry = SimpleNamespace(
        add_callback=lambda event_type, cb: registered.append((event_type, cb))
    )
    hook = ContextBounder("developer", None)
    hook.register_hooks(registry)  # type: ignore[arg-type]
    from strands.hooks import AfterToolCallEvent

    assert [e for e, _ in registered] == [AfterToolCallEvent]
    assert registered[0][1] == hook._after_tool_call


def test_a_blast_radius_result_is_capped_like_a_shared_read(tmp_path: pathlib.Path) -> None:
    """`blast_radius_of` and the raw `space_blast_radius`
    are capped by `cap_shared_read` - the pages on disk stay whole, the header names them."""
    from autonomous_agent.grounding.space_blast_radius import BLAST_RADIUS_TOOL, RAW_TOOL

    assert context_bounds.BLAST_RADIUS_TOOLS == (BLAST_RADIUS_TOOL, RAW_TOOL)
    ledger = _ledger(tmp_path)
    for name in context_bounds.BLAST_RADIUS_TOOLS:
        report = "z" * 40_001
        event = _event(name, _result(report))
        ContextBounder("business", ledger)._after_tool_call(event)
        text = event.result["content"][0]["text"]
        assert text == context_bounds.cap_shared_read(report)
        assert "chars omitted" in text and len(text) <= context_bounds.SHARED_READ_MAX_CHARS


def test_exit_criteria_heredoc_bodies_kept(tmp_path: pathlib.Path) -> None:
    """The hook leaves a `toolUse` exactly as the model wrote it, heredoc bodies included: a note or
    an elision in a heredoc makes the model end its next turn with `stopReason=content_filtered`.
    """
    ledger = _ledger(tmp_path)
    heredoc = (
        "cd svc && cat > src/main/java/A.java <<'EOF'\n"
        + "\n".join(f"body line {i}" for i in range(30))
        + "\nEOF\ngit status --short"
    )
    long_log = "\n".join(f"[INFO] line {i}" for i in range(2_000))
    capped = context_bounds.cap_shell_output(long_log)
    for same_object in (True, False):
        event = _event("bash", _result(long_log), heredoc, same_object=same_object)
        command = event.tool_use["input"]["command"]
        twin = event.agent.messages[-1]["content"][1]["toolUse"]
        ContextBounder("developer", ledger)._after_tool_call(event)
        assert event.tool_use["input"]["command"] is command and command == heredoc
        assert all(f"body line {i}" in command for i in range(30))
        assert twin["input"]["command"] == heredoc
        assert event.result["content"][0]["text"] == capped and len(capped) < len(long_log)
    events = _trace(ledger)
    assert len(events) == 2
    for ev in events:
        assert (ev["node"], ev["phase"], ev["tool"]) == (TRACE_NODE, PHASE_BOUNDED, "bash")
        assert ev["before_chars"] == len(long_log) and ev["after_chars"] == len(capped)
    assert not hasattr(context_bounds, "elide_heredocs")
    assert not hasattr(context_bounds, "HEREDOC_NOTE_PREFIX")
    package = pathlib.Path(context_bounds.__file__).resolve().parent
    # The run reader counts the retired note in recorded traces; it writes none.
    trace_reader = package / "harness" / "flow_facts.py"
    for source in sorted(package.rglob("*.py")):
        if source == trace_reader:
            continue
        text = source.read_text(encoding="utf-8")
        assert "transcript note:" not in text and "body elided" not in text, source
