"""`context_window.py`: clearing old tool results in place, keeping every id.

Pure function, no I/O, never raises. The fixture is a child's conversation in the shapes Strands
stores in `agent.messages` (a `shared_read`, several `sandbox_shell` with the `{"output", "error"}`
envelope, two `sandbox_file_editor view` of the same path and one of another, a `trace_dependencies`
tree, a `PlanSketch` toolUse/toolResult pair, then two more turns). What the tests pin: old results
become one stub line naming the tool and the chars it replaced; the latest `view` per path, every
Lorekeeper result and the last `keep_turns` turns survive; no `toolUse`, id or status moves, so
`history.find_orphaned_tool_uses` reads the same well-formed history before and after; a second
call clears nothing more; a shape that is not a history yields an empty report and touches nothing.
"""

from __future__ import annotations

import copy
import json
from typing import Any

from autonomous_agent.context_window import (
    CLEARABLE_STUB,
    PROTECTED_TOOLS,
    ClearReport,
    clear_old_tool_results,
)
from autonomous_agent.grounding.lorekeeper import LOREKEEPER_READ_TOOLS
from autonomous_agent.history import find_orphaned_tool_uses

PATH_A = "/workspace/service/src/main/java/com/acme/Contacts.java"
PATH_B = "/workspace/service/pom.xml"


def _turn(tool_use_id: str, name: str, inputs: dict[str, Any], result: str) -> list[dict[str, Any]]:
    """One assistant `toolUse` and the user `toolResult` that answers it, as Strands stores them."""
    return [
        {
            "role": "assistant",
            "content": [
                {"text": f"Calling {name}."},
                {"toolUse": {"toolUseId": tool_use_id, "name": name, "input": inputs}},
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": tool_use_id,
                        "status": "success",
                        "content": [{"text": result}],
                    }
                }
            ],
        },
    ]


def _shell(stdout: str) -> str:
    return json.dumps({"output": stdout, "error": ""})


def _conversation() -> list[dict[str, Any]]:
    """A child's history in recorded shape: 11 assistant turns, the last a plain text answer."""
    trace = json.dumps(
        {"id": "svc:Contacts", "children": [{"id": "svc:ContactRepo", "children": []}]}, indent=2
    )
    messages: list[dict[str, Any]] = [{"role": "user", "content": [{"text": "Implement story 3."}]}]
    messages += _turn("u1", "shared_read", {"page": "design.md"}, "# Design\n" + "d" * 4_000)
    messages += _turn("u2", "sandbox_shell", {"command": "mvn -q test"}, _shell("[INFO] " * 900))
    messages += _turn("u3", "sandbox_shell", {"command": "ls -R"}, _shell("pom.xml\n" * 300))
    messages += _turn(
        "u4", "sandbox_file_editor", {"command": "view", "path": PATH_A}, "class v1 {}"
    )
    messages += _turn(
        "u5", "sandbox_file_editor", {"command": "view", "path": PATH_B}, "<project/>"
    )
    messages += _turn("u6", "trace_dependencies", {"component_id": "svc:Contacts"}, trace)
    messages += _turn(
        "u7", "sandbox_file_editor", {"command": "view", "path": PATH_A}, "class v2 {}"
    )
    messages += _turn("u8", "PlanSketch", {"tasks": ["T1"]}, json.dumps({"ok": True}))
    messages += _turn(
        "u9", "sandbox_shell", {"command": "mvn -q compile"}, _shell("BUILD OK\n" * 50)
    )
    messages += _turn("u10", "sandbox_shell", {"command": "git status"}, _shell("clean\n"))
    messages.append({"role": "assistant", "content": [{"text": "Done."}]})
    return messages


def _results(messages: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """`toolUseId -> toolResult` over the whole history."""
    found: dict[str, dict[str, Any]] = {}
    for message in messages:
        for block in message["content"]:
            if isinstance(block, dict) and isinstance(block.get("toolResult"), dict):
                found[block["toolResult"]["toolUseId"]] = block["toolResult"]
    return found


def _text(result: dict[str, Any]) -> str:
    return "".join(block.get("text", "") for block in result["content"])


def test_old_tool_results_are_replaced_by_a_stub() -> None:
    messages = _conversation()
    before = _results(copy.deepcopy(messages))
    report = clear_old_tool_results(messages, keep_turns=2)

    # The last two assistant turns (`u10` and the text answer) are untouched, as is their user tail.
    after = _results(messages)
    assert _text(after["u10"]) == _text(before["u10"])
    # Old shell, shared-page and superseded file-view text is one stub line each, naming the tool and
    # the chars it replaced, so the model knows what to call again.
    for tool_use_id, tool in (
        ("u1", "shared_read"),
        ("u2", "sandbox_shell"),
        ("u3", "sandbox_shell"),
        ("u4", "sandbox_file_editor"),
        ("u9", "sandbox_shell"),
    ):
        content = after[tool_use_id]["content"]
        assert len(content) == 1 and set(content[0]) == {"text"}, tool_use_id
        chars = len(_text(before[tool_use_id]))
        assert content[0]["text"] == CLEARABLE_STUB.format(tool=tool, chars=chars)
        assert content[0]["text"] == (
            f"[cleared to bound context: {tool} result, {chars} chars"
            " — call the tool again if you need it]"
        )
    assert isinstance(report, ClearReport)
    assert report.results == 5
    assert report.chars_before == sum(len(_text(r)) for r in before.values())
    assert report.chars_after == sum(len(_text(r)) for r in after.values())
    assert report.chars_after < report.chars_before
    assert report.as_dict() == {
        "results": 5,
        "chars_before": report.chars_before,
        "chars_after": report.chars_after,
        "kept_latest_views": 2,
        "kept_protected": 2,
        "reasoning_dropped": 0,  # this fixture holds no reasoning block
    }


def test_the_latest_view_per_path_and_every_lorekeeper_result_survive() -> None:
    messages = _conversation()
    before = _results(copy.deepcopy(messages))
    # `keep_turns=1`: only the final text answer is recent, so every tool result is old.
    report = clear_old_tool_results(messages, keep_turns=1)
    after = _results(messages)

    # The most recent `view` of PATH_A (`u7`) survives; the older one (`u4`) is cleared. PATH_B's only
    # view (`u5`) is its latest and survives.
    assert _text(after["u7"]) == "class v2 {}"
    assert _text(after["u5"]) == "<project/>"
    assert _text(after["u4"]).startswith("[cleared to bound context: sandbox_file_editor result, ")
    # The Lorekeeper tree and the output tool's result are kept verbatim at any age.
    assert after["u6"] == before["u6"]
    assert after["u8"] == before["u8"]
    # `u10` is old at `keep_turns=1`, so it is cleared with the other shell results.
    assert _text(after["u10"]).startswith("[cleared to bound context: sandbox_shell result, ")
    assert report.results == 6
    assert report.kept_latest_views == 2
    assert report.kept_protected == 2

    # The protected set is the Lorekeeper read tools, the two research tools and the output tools.
    assert LOREKEEPER_READ_TOOLS <= PROTECTED_TOOLS
    assert {
        "blast_radius_of",
        "dispatch_research",
        "PlanSketch",
        "TaskDetails",
        "StoryDetails",
        "DesignSketch",
        "TaskPlan",
        "Design",
        "RequirementSet",
        "IntegrationReport",
    } <= PROTECTED_TOOLS
    assert "sandbox_shell" not in PROTECTED_TOOLS and "shared_read" not in PROTECTED_TOOLS

    # The caller's own protected set replaces the default.
    messages = _conversation()
    clear_old_tool_results(messages, keep_turns=1, protected_tools={"sandbox_shell"})
    after = _results(messages)
    assert _text(after["u2"]) == _text(before["u2"])
    assert _text(after["u6"]).startswith("[cleared to bound context: trace_dependencies result, ")


def test_ids_survive_and_the_history_stays_well_formed() -> None:
    messages = _conversation()
    pristine = copy.deepcopy(messages)
    assert find_orphaned_tool_uses(messages) == []

    clear_old_tool_results(messages, keep_turns=2)

    assert find_orphaned_tool_uses(messages) == []
    assert len(messages) == len(pristine)
    for cleared, original in zip(messages, pristine, strict=True):
        assert cleared["role"] == original["role"]
        assert len(cleared["content"]) == len(original["content"])
        for block, source in zip(cleared["content"], original["content"], strict=True):
            assert set(block) == set(source)
            if "toolUse" in block:
                assert block["toolUse"] == source["toolUse"]
            if "text" in block:
                assert block["text"] == source["text"]
            if "toolResult" in block:
                assert block["toolResult"]["toolUseId"] == source["toolResult"]["toolUseId"]
                assert block["toolResult"]["status"] == source["toolResult"]["status"]
    # A result that fails stays a failed result: only its text moves.
    messages = _conversation()
    messages[4]["content"][0]["toolResult"]["status"] = "error"
    clear_old_tool_results(messages, keep_turns=2)
    assert _results(messages)["u2"]["status"] == "error"
    assert _text(_results(messages)["u2"]).startswith("[cleared to bound context: sandbox_shell")


def test_clearing_is_idempotent_and_never_raises() -> None:
    messages = _conversation()
    first = clear_old_tool_results(messages, keep_turns=2)
    snapshot = copy.deepcopy(messages)
    second = clear_old_tool_results(messages, keep_turns=2)
    assert first.results == 5
    assert second.results == 0
    assert second.chars_before == second.chars_after == first.chars_after
    assert messages == snapshot

    empty = ClearReport(0, 0, 0, 0, 0)
    assert clear_old_tool_results(None, keep_turns=2) == empty  # type: ignore[arg-type]
    frozen = tuple(_conversation())
    assert clear_old_tool_results(frozen, keep_turns=2) == empty  # type: ignore[arg-type]
    assert frozen == tuple(_conversation())
    assert clear_old_tool_results("not a history", keep_turns=2) == empty  # type: ignore[arg-type]
    assert clear_old_tool_results([], keep_turns=2) == empty

    # Malformed blocks are skipped, not reported and not raised on; well-formed neighbours are still
    # cleared.
    messages = _conversation()
    messages.insert(1, "not a message")
    messages.insert(2, {"role": "user", "content": "not a list"})
    messages[4]["content"].append(42)
    messages[4]["content"].append({"toolResult": "not a dict"})
    messages[4]["content"].append({"toolResult": {"toolUseId": 7, "content": [{"text": "x"}]}})
    messages[4]["content"].append({"toolResult": {"toolUseId": "orphan", "content": "no list"}})
    report = clear_old_tool_results(messages, keep_turns=2)
    assert report.results == 5
    well_formed = [m for m in messages if isinstance(m, dict) and isinstance(m["content"], list)]
    assert _text(_results(well_formed)["u1"]).startswith(
        "[cleared to bound context: shared_read result, "
    )
    # A result whose `toolUse` is unknown has no tool name to put in a stub: left as it is.
    assert messages[4]["content"][-1]["toolResult"]["content"] == "no list"
    # Fewer assistant turns than `keep_turns`: nothing is old.
    messages = _conversation()
    assert clear_old_tool_results(messages, keep_turns=50) == ClearReport(
        0, first.chars_before, first.chars_before, 0, 0
    )
    assert messages == _conversation()
    # `keep_turns` below 1 is read as 1: the turn the model has not yet answered is never cleared.
    messages = _conversation()
    assert clear_old_tool_results(messages, keep_turns=0).results == 6


# --- the hook: `ContextWindow`, one clearing per threshold crossing --------------------------------


def _after(usage: dict[str, int] | None, accumulated: dict[str, int] | None = None) -> Any:
    """An `AfterModelCallEvent` stand-in in the two shapes the hook reads: the call's own usage on
    `stop_response.message["metadata"]["usage"]` (what `event_loop.py` attaches before the hook fires)
    and the agent's cumulative `event_loop_metrics.accumulated_usage` (what `RoleActivityRecorder`
    reads, one call behind)."""
    from types import SimpleNamespace

    message: dict[str, Any] = {"role": "assistant", "content": [{"text": "ok"}]}
    if usage is not None:
        message["metadata"] = {"usage": usage}
    metrics = SimpleNamespace(accumulated_usage=accumulated) if accumulated is not None else None
    return SimpleNamespace(
        agent=SimpleNamespace(messages=[], event_loop_metrics=metrics),
        stop_response=SimpleNamespace(stop_reason="end_turn", message=message),
    )


def _before(messages: list[Any]) -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(agent=SimpleNamespace(messages=messages))


def _usage(prompt: int) -> dict[str, int]:
    return {
        "inputTokens": prompt // 10,
        "cacheReadInputTokens": prompt - prompt // 10,
        "cacheWriteInputTokens": 0,
        "outputTokens": 7,
        "totalTokens": prompt + 7,
    }


def _cleared_events(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    from autonomous_agent.ledger import read_trace

    return [
        e for e in read_trace(ledger) if e.get("node") == "context" and e.get("phase") == "cleared"
    ]


def _ledger(tmp_path: Any) -> dict[str, Any]:
    from pathlib import Path

    from autonomous_agent.config import Settings
    from autonomous_agent.ledger import new_run

    settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(Path(tmp_path) / "absent.toml"),
            "AA_RUNS_DIR": str(Path(tmp_path) / "runs"),
            "AA_ARTIFACTS_DIR": str(Path(tmp_path) / "artifacts"),
        }
    )
    ledger: dict[str, Any] = new_run(settings, "r-context-window")
    return ledger


def test_the_hook_clears_once_per_threshold_crossing(tmp_path: Any) -> None:
    """Below the threshold nothing; at it one clearing and one event; on the next call nothing more
    (no new crossing); after the size falls below and climbs back, one more clearing.

    The size is the call's own prompt (`activity.context_tokens` of the usage the SDK attaches to the
    assistant message), observed on `AfterModelCallEvent` and acted on at the next
    `BeforeModelCallEvent`, so the model receives the stubbed history.
    """
    from autonomous_agent.context_window import ContextWindow

    ledger = _ledger(tmp_path)
    window = ContextWindow("developer[S1]", ledger, clear_at=100_000, keep_turns=2)
    assert (window.role, window.clear_at, window.keep_turns) == ("developer[S1]", 100_000, 2)
    messages = _conversation()

    # Below: untouched, silent.
    window._after_model_call(_after(_usage(60_000)))
    window._before_model_call(_before(messages))
    assert messages == _conversation()
    assert _cleared_events(ledger) == []

    # At the threshold: one clearing, one event carrying the report and the size that triggered it.
    window._after_model_call(_after(_usage(100_000)))
    window._before_model_call(_before(messages))
    expected = copy.deepcopy(_conversation())
    report = clear_old_tool_results(expected, keep_turns=2)
    assert messages == expected
    (event,) = _cleared_events(ledger)
    assert event == {
        "node": "context",
        "phase": "cleared",
        "role": "developer[S1]",
        "context_tokens": 100_000,
        **report.as_dict(),
    }
    assert event["results"] == 5  # what `keep_turns=2` clears of this fixture, pinned above

    # Still above on the next call: nothing more - a step, not a rolling window.
    window._after_model_call(_after(_usage(120_000)))
    window._before_model_call(_before(messages))
    assert messages == expected
    assert len(_cleared_events(ledger)) == 1

    # The size falls below, then reaches the threshold again: a new crossing, a new clearing of what
    # has become old since (two more turns).
    window._after_model_call(_after(_usage(40_000)))
    window._before_model_call(_before(messages))
    assert len(_cleared_events(ledger)) == 1
    messages += _turn("u11", "sandbox_shell", {"command": "mvn test"}, _shell("[INFO] " * 500))
    messages += _turn("u12", "sandbox_shell", {"command": "ls"}, _shell("a\nb\n"))
    window._after_model_call(_after(_usage(100_001)))
    window._before_model_call(_before(messages))
    events = _cleared_events(ledger)
    assert len(events) == 2
    assert events[1]["context_tokens"] == 100_001
    assert events[1]["results"] == 1  # u10 became old (u9 went in the first pass); u11/u12 are kept
    assert find_orphaned_tool_uses(messages) == []


def test_the_hook_reads_the_cumulative_usage_when_the_call_carries_none(tmp_path: Any) -> None:
    """Without `metadata.usage` on the message, the size is the delta of the agent's cumulative
    `accumulated_usage` against the last observation - `RoleActivityRecorder`'s arithmetic."""
    from autonomous_agent.context_window import ContextWindow

    ledger = _ledger(tmp_path)
    window = ContextWindow("developer[S2]", ledger, clear_at=50_000, keep_turns=1)
    messages = _conversation()
    window._after_model_call(_after(None, _usage(30_000)))  # first call: 30,000
    window._before_model_call(_before(messages))
    assert _cleared_events(ledger) == []
    window._after_model_call(_after(None, _usage(85_000)))  # second call: 55,000
    window._before_model_call(_before(messages))
    (event,) = _cleared_events(ledger)
    assert event["context_tokens"] == 55_000
    assert event["results"] > 0


def test_the_hook_is_off_at_zero_and_never_raises(tmp_path: Any) -> None:
    """`clear_at=0` (the default) never clears whatever the size; a malformed event, a history that is
    not a list, a ledger of `None` and a size with nothing old to clear are all silent."""
    from types import SimpleNamespace

    from autonomous_agent.context_window import ContextWindow

    ledger = _ledger(tmp_path)
    off = ContextWindow("developer[S3]", ledger, clear_at=0, keep_turns=2)
    messages = _conversation()
    off._after_model_call(_after(_usage(1_000_000)))
    off._before_model_call(_before(messages))
    assert messages == _conversation()
    assert _cleared_events(ledger) == []

    on = ContextWindow("developer[S4]", None, clear_at=10, keep_turns=2)
    on._after_model_call(SimpleNamespace())  # no agent, no stop_response
    on._after_model_call(_after({"inputTokens": "many"}))  # unreadable counts
    on._after_model_call(None)
    on._before_model_call(SimpleNamespace())
    on._before_model_call(None)
    on._after_model_call(_after(_usage(20)))
    on._before_model_call(_before("not a history"))  # type: ignore[arg-type]
    on._before_model_call(_before(messages))  # ledger None: cleared, nothing recorded, no raise
    assert messages != _conversation()

    # A crossing with nothing old to clear writes no `cleared` event (an action that did not happen).
    quiet = ContextWindow("developer[S5]", ledger, clear_at=10, keep_turns=50)
    quiet._after_model_call(_after(_usage(20)))
    quiet._before_model_call(_before(_conversation()))
    assert _cleared_events(ledger) == []


def test_a_real_agent_sends_the_stubbed_history_after_the_repair(tmp_path: Any) -> None:
    """Registered after `RoleHistoryRepair`, the hook's clearing reaches the wire: the third request
    the scripted model receives holds the stub where the first tool result was."""
    from strands import Agent
    from strands.hooks import BeforeModelCallEvent
    from strands.tools import tool

    from autonomous_agent.context_window import CLEARABLE_STUB, ContextWindow
    from autonomous_agent.history import RoleHistoryRepair
    from tests.unit.test_history import RecordingModel

    class SizedModel(RecordingModel):
        """`RecordingModel` whose every step may name its own `usage`."""

        async def stream(  # type: ignore[override]
            self,
            messages: Any,
            tool_specs: Any = None,
            system_prompt: str | None = None,
            **kwargs: Any,
        ) -> Any:
            usage = self.script[0].get("usage") if self.script else None
            async for chunk in super().stream(messages, tool_specs, system_prompt, **kwargs):
                if usage is not None and "metadata" in chunk:
                    chunk = {"metadata": {**chunk["metadata"], "usage": usage}}
                yield chunk

    @tool
    def look(query: str) -> str:
        """Return a long page for `query`."""
        return f"page for {query}: " + "x" * 2_000

    def _call(tool_use_id: str, query: str, prompt: int) -> dict[str, Any]:
        use = {"id": tool_use_id, "name": "look", "input": {"query": query}}
        return {"tool_uses": [use], "stop": "tool_use", "usage": _usage(prompt)}

    script = [
        _call("t1", "a", 40),
        _call("t2", "b", 500),
        {"text": "done", "stop": "end_turn", "usage": _usage(600)},
    ]
    model = SizedModel(script)
    ledger = _ledger(tmp_path)
    repair = RoleHistoryRepair("developer[S1]", ledger)
    window = ContextWindow("developer[S1]", ledger, clear_at=100, keep_turns=1)
    agent = Agent(
        name="developer[S1]",
        model=model,
        system_prompt="stand-in",
        tools=[look],
        hooks=[repair, window],
        callback_handler=None,
    )
    entries = agent.hooks._registered_callbacks.get(BeforeModelCallEvent, [])  # type: ignore[attr-defined]
    providers = [getattr(e.callback, "__self__", None) for e in entries]
    assert providers.index(repair) < providers.index(window)

    agent("go")
    assert len(model.calls) == 3
    stub_prefix = CLEARABLE_STUB.split("{", 1)[0]
    third = model.calls[2]["messages"]
    assert _text(_results(third)["t1"]).startswith(stub_prefix)
    assert not _text(_results(third)["t2"]).startswith(stub_prefix)
    assert _text(_results(model.calls[1]["messages"])["t1"]).startswith("page for a")
    (event,) = _cleared_events(ledger)
    assert event["context_tokens"] == 500 and event["results"] == 1
    assert find_orphaned_tool_uses(agent.messages) == []
