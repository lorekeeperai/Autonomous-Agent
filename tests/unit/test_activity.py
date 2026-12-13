"""Arm X's behavioural counters must mean what arm B's mean.

The report cannot put a `0` next to arm B's `37` unless the zero is an observation, so these tests
pin the things that make the numbers comparable: the same in-band error tests arm B applies, denials
derived from attempts rather than assumed absent, and a Lorekeeper call recognised under **both**
naming conventions: a prefix-only test would report a permanent zero that reads as a measurement.
"""

from __future__ import annotations

import asyncio
import pathlib
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.activity import (
    ACTIVITY_KEY,
    CONTEXT_KEY,
    MAX_EVENT_BYTES,
    USAGE_KEY,
    RoleActivityRecorder,
    _is_error_result,
    activity_totals,
    context_by_role,
    context_by_role_family,
    context_tokens,
    has_in_band_error,
    recount_events,
)
from autonomous_agent.config import role_label
from tests.unit.role_factory_source import hook_lists

#: "no argument given", distinct from `None` - which is itself a case under test, since
#: `accumulated_usage` being `None` is one of the SDK shapes the harvest must survive.
_UNSET = object()


def _event(name: str = "", result: Any = None, args: Any = None) -> Any:
    """A stand-in for a Strands hook event, carrying only what the recorder reads.

    Constructed rather than obtained from a real `Agent`: a tool call needs a model to request
    one, and these assertions are about counting, not about Bedrock.

    `args` lands under `tool_use["input"]` because that is where Strands' `ToolUse` TypedDict puts
    a call's arguments, and it is the same key `guardrails/hooks.py` reads and rewrites.
    """
    return SimpleNamespace(
        tool_use={"name": name, "input": args if args is not None else {}}, result=result
    )


def test_a_completed_tool_call_is_counted_for_its_role() -> None:
    ledger: dict[str, Any] = {}
    rec = RoleActivityRecorder("developer", ledger)
    rec._before_tool_call(_event("file_editor"))
    rec._after_tool_call(_event("file_editor"))
    assert ledger[ACTIVITY_KEY]["developer"]["tool_calls"] == 1
    assert ledger[ACTIVITY_KEY]["developer"]["tool_calls_attempted"] == 1
    assert activity_totals(ledger)["denied_tool_calls"] == 0


def test_a_refused_tool_call_shows_up_as_denied() -> None:
    """The Guardrail raises from `BeforeToolCallEvent`, so a refusal never completes.

    That is why denials are `attempted - completed` rather than a counter of their own: there is
    no after-hook to increment. A run where the jail refused every write must not report zero
    tool activity - that is the shape of defect the harness calls "an instrumented arm that looks
    uninstrumented but busy".
    """
    ledger: dict[str, Any] = {}
    rec = RoleActivityRecorder("developer", ledger)
    for _ in range(3):
        rec._before_tool_call(_event("file_editor"))
    rec._after_tool_call(_event("file_editor"))  # only one got through

    totals = activity_totals(ledger)
    assert totals["tool_calls_attempted"] == 3
    assert totals["tool_calls"] == 1
    assert totals["denied_tool_calls"] == 2


def test_mcp_success_and_failure_use_arm_bs_own_two_tests() -> None:
    """`parse_stream` checks `is_error` **and** looks for `"error"` in the payload.

    Both, because "some servers signal an error in-band with is_error unset" - Lorekeeper is one.
    Applying only the flag here would score a failed graph lookup as a success and the two arms'
    `mcp_calls_*` would stop being the same measurement.
    """
    ledger: dict[str, Any] = {}
    rec = RoleActivityRecorder("business", ledger)
    rec._after_tool_call(_event("mcp__lorekeeper__search_code", {"content": '{"results": []}'}))
    rec._after_tool_call(_event("mcp__lorekeeper__get_component", {"status": "error"}))
    rec._after_tool_call(
        _event("mcp__lorekeeper__trace_dependencies", {"content": '{"error": {}}'})
    )

    totals = activity_totals(ledger)
    assert totals["mcp_calls_executed"] == 1
    assert totals["mcp_calls_failed"] == 2, "the in-band error must count as failed"
    assert totals["tool_calls"] == 3


def test_a_raw_lorekeeper_tool_name_counts_as_an_mcp_call() -> None:
    """In-process, Strands' `MCPClient` advertises the server's **raw** names.

    `search_code`, not `mcp__lorekeeper__search_code` - the prefixed form is the Claude Code CLI's
    convention and belongs to arm B. Testing the prefix alone would make arm X's
    `mcp_calls_executed` structurally incapable of leaving zero.
    """
    ledger: dict[str, Any] = {}
    rec = RoleActivityRecorder("business", ledger)
    for name in ("search_code", "get_component", "find_call_chain"):
        rec._before_tool_call(_event(name))
        rec._after_tool_call(_event(name, {"content": '{"results": []}'}))

    totals = activity_totals(ledger)
    assert totals["mcp_calls_executed"] == 3
    assert totals["mcp_calls_failed"] == 0
    assert totals["tool_calls"] == 3


def test_a_raw_lorekeeper_name_uses_the_same_two_error_tests() -> None:
    """`_is_error_result` applies to a raw name exactly as it does to a prefixed one.

    An in-band error on a raw name lands in `mcp_calls_failed` and **not** in
    `mcp_calls_executed`, exactly as for the prefixed form.
    """
    ledger: dict[str, Any] = {}
    rec = RoleActivityRecorder("architect_design", ledger)
    rec._after_tool_call(_event("trace_dependencies", {"content": '{"error": {}}'}))
    rec._after_tool_call(_event("get_file_components", {"status": "error"}))
    rec._after_tool_call(_event("search_spaces", {"is_error": True}))
    rec._after_tool_call(_event("list_repositories", {"content": "[]"}))

    totals = activity_totals(ledger)
    assert totals["mcp_calls_failed"] == 3
    assert totals["mcp_calls_executed"] == 1
    assert totals["tool_calls"] == 4


def test_every_granted_lorekeeper_tool_is_classified_as_mcp() -> None:
    """The classifier is keyed off the same frozenset the run grants tools from.

    `LOREKEEPER_READ_TOOLS` is the superset - `AUTHORITY_TOOLS` and `DEVELOPER_TOOLS` alias it and
    `IMPLEMENTER_TOOLS` is a subset - so a tool the server gains cannot be granted to a role and
    silently uncounted.
    """
    from autonomous_agent.grounding.lorekeeper import (
        AUTHORITY_TOOLS,
        DEVELOPER_TOOLS,
        IMPLEMENTER_TOOLS,
        LOREKEEPER_READ_TOOLS,
    )

    assert AUTHORITY_TOOLS | DEVELOPER_TOOLS | IMPLEMENTER_TOOLS <= LOREKEEPER_READ_TOOLS
    ledger: dict[str, Any] = {}
    rec = RoleActivityRecorder("developer", ledger)
    for name in sorted(LOREKEEPER_READ_TOOLS):
        rec._after_tool_call(_event(name, {"content": "{}"}))
    assert activity_totals(ledger)["mcp_calls_executed"] == len(LOREKEEPER_READ_TOOLS)


def test_the_prefixed_form_still_counts_so_the_two_arms_stay_comparable() -> None:
    """The `mcp__` prefix is recognised as well as the raw name.

    Keeping the `mcp__` prefix is what makes arm B's convention - and any future prefixed tool -
    count under the same counter, so the two arms' `mcp_calls_*` figures are comparable rather than
    merely identically named.
    """
    ledger: dict[str, Any] = {}
    rec = RoleActivityRecorder("business", ledger)
    rec._after_tool_call(_event("mcp__lorekeeper__search_code", {"content": "{}"}))
    rec._after_tool_call(_event("mcp__something__future_tool", {"content": "{}"}))
    assert activity_totals(ledger)["mcp_calls_executed"] == 2


def test_a_non_mcp_tool_is_not_counted_as_an_mcp_call() -> None:
    """The four kinds of tool that must stay out of `mcp_calls_*`.

    `file_editor` is the Developer's write tool; `clone_repository` is injected by the benchmark
    harness under the multirepo layout and is not a product tool at all; `sandbox_shell` /
    `sandbox_file_editor` are auto-registered by the SDK for the Executer; and each authoring role's
    structured-output tool is named after its Pydantic model. All are tool calls and must count as
    such - none of them touches Lorekeeper, so counting one would overstate grounding.
    """
    ledger: dict[str, Any] = {}
    rec = RoleActivityRecorder("developer", ledger)
    not_mcp = (
        "file_editor",
        "clone_repository",
        "sandbox_shell",
        "sandbox_file_editor",
        "RequirementSet",
        "Design",
        "TaskPlan",
    )
    for name in not_mcp:
        rec._before_tool_call(_event(name))
        rec._after_tool_call(_event(name, {"content": "{}"}))
    totals = activity_totals(ledger)
    assert totals["tool_calls"] == len(not_mcp)
    assert totals["tool_calls_attempted"] == len(not_mcp)
    assert totals["mcp_calls_executed"] == 0 and totals["mcp_calls_failed"] == 0


def test_counts_are_kept_per_role_and_summed_across_them() -> None:
    """Per-role, because up to five Developers run concurrently under `asyncio.gather`.

    Instance state would race; a dict keyed by role does not. The per-role split is also the axis
    the benchmark cares about - which role spends the calls.
    """
    ledger: dict[str, Any] = {}
    for role, n in (("developer", 4), ("architect_design", 2), ("business", 1)):
        rec = RoleActivityRecorder(role, ledger)
        for _ in range(n):
            rec._before_tool_call(_event("x"))
            rec._after_tool_call(_event("x"))
    assert set(ledger[ACTIVITY_KEY]) == {"developer", "architect_design", "business"}
    assert ledger[ACTIVITY_KEY]["developer"]["tool_calls"] == 4
    assert activity_totals(ledger)["tool_calls"] == 7


def test_model_calls_stand_in_for_arm_bs_turns_and_are_named_differently() -> None:
    """Named `model_calls` in the ledger, surfaced as `turns`.

    Arm B's `turns` is `num_turns` off the CLI's result event. The in-process analogue is one
    model call per turn, but they are two sides of one loop and could diverge under the bounded
    retry `roles/retry.py` performs - so the ledger keeps the honest name.
    """
    ledger: dict[str, Any] = {}
    rec = RoleActivityRecorder("executer", ledger)
    for _ in range(5):
        rec._after_model_call(SimpleNamespace())
    assert ledger[ACTIVITY_KEY]["executer"]["model_calls"] == 5
    assert activity_totals(ledger)["turns"] == 5


def test_no_callback_raises_and_no_ledger_is_tolerated() -> None:
    """These are observers on the path of a paid model call.

    An exception here would turn an accounting failure into a lost run, which is the trade
    `token_log_line` already documents. A `None` ledger is the dry-run/test path.
    """
    for ledger in (None, {}, {ACTIVITY_KEY: "not a dict"}):
        rec = RoleActivityRecorder("developer", ledger)  # type: ignore[arg-type]
        rec._before_tool_call(_event("x"))
        rec._after_tool_call(_event("mcp__lorekeeper__search_code", {"content": None}))
        rec._after_model_call(SimpleNamespace())
    # A malformed event must not raise either.
    rec = RoleActivityRecorder("developer", {})
    rec._after_tool_call(SimpleNamespace())  # no tool_use, no result
    rec._after_tool_call(SimpleNamespace(tool_use=None, result=object()))


def test_totals_tolerate_a_ledger_that_never_saw_a_recorder() -> None:
    assert activity_totals({}) == {}
    assert activity_totals({ACTIVITY_KEY: {}}) == {
        "tool_calls": 0,
        "tool_calls_attempted": 0,
        "denied_tool_calls": 0,
        "mcp_calls_executed": 0,
        "mcp_calls_failed": 0,
        "turns": 0,
    }


def test_the_recorder_is_registered_before_the_guardrail_on_every_role() -> None:
    """Order is load-bearing, and not obvious from reading either class alone.

    Both observe `BeforeToolCallEvent`; the `Guardrail` refuses by raising. Registered *after* it,
    the recorder would never see a refused attempt, and `denied_tool_calls` would be permanently
    zero - the exact number this instrumentation exists to stop reporting falsely.

    Asserted against the **source** rather than the constructed Agent on purpose. The installed
    Strands exposes no way to read a registered hook provider back (`agent.hooks` yields nothing
    introspectable), so a runtime assertion could only ever `skip` - and a guard that skips is not
    a guard. The order in the `hooks=[...]` literal is what decides the behaviour, so that is what
    this reads.

    The Agents are written unconditionally in the source, which is what this reads.
    """
    # Parsed rather than cut at the first `],`: a list literal inside a hook's constructor would end
    # the cut before the Guardrail. Comments are not in a parsed list, so the explanatory comment
    # above the recorder, which names the Guardrail, cannot be found first.
    blocks = hook_lists()
    # Five `hooks=[` lists: the Developer's (in `build_developer`, shared by the whole-run Developer,
    # every story child and the integration pass), Business, Solutions-Architect, the researcher
    # `research_factory` builds for the Architect's `dispatch_research` tool, and the test preflight.
    # All carry the same recorder-before-guardrail order, so all are checked.
    assert len(blocks) == 5, f"expected 5 Agents with hooks, found {len(blocks)}"
    for code in blocks:
        assert "RoleActivityRecorder" in code, f"a role Agent has no RoleActivityRecorder:\n{code}"
        assert "Guardrail" in code, f"a role Agent has no Guardrail:\n{code}"
        assert code.index("RoleActivityRecorder") < code.index("Guardrail"), (
            "RoleActivityRecorder must be listed before Guardrail, or a refused attempt is "
            f"never counted and denied_tool_calls is always 0:\n{code}"
        )


# --------------------------------------------------------------------------------------------
# The per-call audit log.
#
# The counters are aggregates, so a classifier bug leaves nothing to recount from. The per-call log
# records raw tool names, which lets the counts be re-derived after the fact - the same recourse arm
# B's `stream-json` transcript gives. These tests pin that property.
# --------------------------------------------------------------------------------------------


def _run_ledger(tmp_path: pathlib.Path) -> dict[str, Any]:
    """The minimum a ledger needs for `append_trace`: a `run_dir` that exists.

    Not `new_run`, which also wants a `Settings` and an artifacts root - the audit log's only
    dependency is the trace file.
    """
    (tmp_path / "run").mkdir(exist_ok=True)
    return {"run_dir": str(tmp_path / "run")}


def _trace(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    from autonomous_agent.ledger import read_trace

    return read_trace(ledger)


def test_an_attempt_and_a_result_are_logged_with_a_matching_seq(
    tmp_path: pathlib.Path,
) -> None:
    """Two events per call, joined by `seq`, so a reader can pair them.

    `seq` is the per-role `tool_calls_attempted` counter after the bump: already monotonic per role,
    already in the ledger, so it survives a resume without any new state to restart.
    """
    ledger = _run_ledger(tmp_path)
    rec = RoleActivityRecorder("business", ledger)
    rec._before_tool_call(_event("search_code", args={"query": "auth"}))
    rec._after_tool_call(_event("search_code", {"content": "{}"}))
    rec._before_tool_call(_event("get_component", args={"component_id": "a::b"}))
    rec._after_tool_call(_event("get_component", {"status": "error"}))

    events = _trace(ledger)
    assert [(e["node"], e["phase"], e.get("seq")) for e in events] == [
        ("tool", "attempt", 1),
        ("tool", "result", 1),
        ("tool", "attempt", 2),
        ("tool", "result", 2),
    ]
    assert [e["role"] for e in events] == ["business"] * 4
    assert events[0]["tool"] == "search_code" and events[0]["args"] == {"query": "auth"}
    assert events[1]["ok"] is True
    assert events[3]["ok"] is False, "an error result must be logged as ok: false"
    assert "args" not in events[1], "a result event carries the verdict, not the arguments again"


def test_a_model_call_is_logged_once_per_turn(tmp_path: pathlib.Path) -> None:
    ledger = _run_ledger(tmp_path)
    rec = RoleActivityRecorder("architect_design", ledger)
    for _ in range(3):
        rec._after_model_call(SimpleNamespace())
    assert _trace(ledger) == [{"node": "model", "phase": "call", "role": "architect_design"}] * 3


def test_a_model_call_event_carries_the_stop_reason_when_reported(tmp_path: pathlib.Path) -> None:
    """`AfterModelCallEvent.stop_response.stop_reason` is the SDK's word for how the call ended (for
    example `content_filtered`); it is on the `call` event when it is a string. The exception path (no
    `stop_response`), a stand-in without one and a stop response without a reason write the
    three-field event."""
    ledger = _run_ledger(tmp_path)
    rec = RoleActivityRecorder("executer[test_preflight]", ledger)
    filtered = SimpleNamespace(
        stop_response=SimpleNamespace(
            stop_reason="content_filtered", message={"role": "assistant", "content": []}
        ),
        exception=None,
    )
    rec._after_model_call(filtered)
    rec._after_model_call(SimpleNamespace(stop_response=None, exception=RuntimeError("boom")))
    rec._after_model_call(SimpleNamespace())
    rec._after_model_call(SimpleNamespace(stop_response=SimpleNamespace(stop_reason=None)))
    rec._after_model_call(SimpleNamespace(stop_response=SimpleNamespace(stop_reason="tool_use")))
    role = "executer[test_preflight]"
    assert _trace(ledger) == [
        {"node": "model", "phase": "call", "role": role, "stop_reason": "content_filtered"},
        {"node": "model", "phase": "call", "role": role},
        {"node": "model", "phase": "call", "role": role},
        {"node": "model", "phase": "call", "role": role},
        {"node": "model", "phase": "call", "role": role, "stop_reason": "tool_use"},
    ]


def test_the_log_never_records_whether_a_call_counted_as_mcp(tmp_path: pathlib.Path) -> None:
    """The whole point of the log: a *future* classifier fix must recount an *old* log correctly.

    Baking today's classification into the line would make the log inherit whatever the classifier
    believed on the day it was written. So the raw name is recorded and nothing else.
    """
    ledger = _run_ledger(tmp_path)
    rec = RoleActivityRecorder("business", ledger)
    rec._before_tool_call(_event("search_code"))
    rec._after_tool_call(_event("search_code", {"content": "{}"}))
    # A failure too, so the key set below is checked against the shape that carries `error` rather
    # than only against the one that does not.
    rec._before_tool_call(_event("search_code"))
    rec._after_tool_call(
        _event("search_code", {"status": "error", "content": [{"text": "no such"}]})
    )
    for event in _trace(ledger):
        assert set(event) <= {
            "node",
            "phase",
            "role",
            "seq",
            "tool",
            "args",
            "ok",
            "args_omitted",
            "error",
            # The call's wall clock - a measurement, not a verdict.
            "elapsed_s",
            # The result's size - a measurement, not a verdict.
            "chars",
            "chars_before",
        }
        assert event["tool"] == "search_code", "the raw name, unclassified and unprefixed"
    # `error` carries the tool's **own** message and no verdict about it: not the classification,
    # not "mcp", not a reason code. Same argument as the raw name above - a line that recorded what
    # this build believed would be unsalvageable by the next fix.
    assert _trace(ledger)[3]["error"] == "no such"


def test_a_long_string_argument_is_truncated_with_a_count_of_the_rest(
    tmp_path: pathlib.Path,
) -> None:
    """The load-bearing truncation: `file_editor`'s `file_text` is an entire source file.

    Logged whole, one Developer write would put more bytes in `trace.jsonl` than every other event
    of the run put together, and `read_trace` loads the file in one string.
    """
    ledger = _run_ledger(tmp_path)
    rec = RoleActivityRecorder("developer", ledger)
    rec._before_tool_call(_event("file_editor", args={"file_text": "x" * 5000, "path": "a.py"}))

    args = _trace(ledger)[0]["args"]
    assert args["path"] == "a.py", "a short value is untouched"
    assert args["file_text"].startswith("x" * 512)
    assert args["file_text"].endswith("…(+4488 more chars)")
    assert len(args["file_text"]) < 600


def test_a_credential_shaped_argument_key_is_redacted(tmp_path: pathlib.Path) -> None:
    """Cheap insurance: the benchmark handles a GitHub `authorization_token` nearby."""
    ledger = _run_ledger(tmp_path)
    rec = RoleActivityRecorder("developer", ledger)
    rec._before_tool_call(
        _event(
            "clone_repository",
            args={
                "authorization_token": "ghp_realsecret",
                "API_KEY": "sk-1",
                "Password": "hunter2",
                "credentials": {"secret": "s"},
                "url": "https://example.invalid/x.git",
            },
        )
    )
    args = _trace(ledger)[0]["args"]
    assert args == {
        "authorization_token": "«redacted»",
        "API_KEY": "«redacted»",
        "Password": "«redacted»",
        "credentials": "«redacted»",
        "url": "https://example.invalid/x.git",
    }


def test_a_long_list_is_truncated_and_deep_nesting_is_replaced(tmp_path: pathlib.Path) -> None:
    ledger = _run_ledger(tmp_path)
    rec = RoleActivityRecorder("developer", ledger)
    deep = {"a": {"b": {"c": {"d": {"e": "too far"}}}}}
    rec._before_tool_call(_event("file_editor", args={"items": list(range(50)), "deep": deep}))

    args = _trace(ledger)[0]["args"]
    assert args["items"][:20] == list(range(20))
    assert args["items"][20] == "…(+30 more items)" and len(args["items"]) == 21
    # Four containers are kept - `args` itself, `deep`, `a`, `b` - and the fifth is a placeholder,
    # which is what "recurse to a depth of 4" means here.
    assert isinstance(args["deep"]["a"]["b"], dict)
    assert args["deep"]["a"]["b"]["c"] == "«nested»"


def test_an_oversize_event_drops_its_arguments_and_says_so(tmp_path: pathlib.Path) -> None:
    """Per-value limits bound one value, not the sum: forty capped strings still make 20 KB.

    So the finished line is measured, and an over-budget one keeps its identity - node, phase, role,
    seq, tool - and loses only the payload. The recount reads none of the dropped part.
    """
    ledger = _run_ledger(tmp_path)
    rec = RoleActivityRecorder("developer", ledger)
    rec._before_tool_call(
        _event("file_editor", args={f"k{i}": "y" * 400 for i in range(40)}),
    )
    event = _trace(ledger)[0]
    assert "args" not in event
    assert event["args_omitted"] == "oversize"
    assert (event["node"], event["phase"], event["tool"], event["seq"]) == (
        "tool",
        "attempt",
        "file_editor",
        1,
    )


def test_a_trace_write_that_raises_does_not_propagate(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """`append_trace` opens and writes a file per call, and disks and NFS mounts fail.

    A lost log line must never become a lost run: these callbacks sit on the path of a paid model
    call, which is why `_bump` already swallows. The counters must still bump - the live counters,
    not the log, are what the run reports.
    """
    from autonomous_agent import activity

    def boom(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("[Errno 28] No space left on device")

    monkeypatch.setattr(activity, "append_trace", boom)
    ledger = _run_ledger(tmp_path)
    rec = RoleActivityRecorder("developer", ledger)
    rec._before_tool_call(_event("search_code"))
    rec._after_tool_call(_event("search_code", {"content": "{}"}))
    rec._after_model_call(SimpleNamespace())

    assert activity_totals(ledger) == {
        "tool_calls": 1,
        "tool_calls_attempted": 1,
        "denied_tool_calls": 0,
        "mcp_calls_executed": 1,
        "mcp_calls_failed": 0,
        "turns": 1,
    }
    assert _trace(ledger) == []


def test_the_audit_events_are_invisible_to_the_report_that_shares_the_log(
    tmp_path: pathlib.Path,
) -> None:
    """`phase` is `attempt`/`result`/`call` and never `exit`, and `node` is never `guidance`.

    Verified here rather than asserted in prose: `nodes/terminal.py:137` filters `read_trace` on
    `phase == "exit"` and `:436` on `node == "guidance"` and `phase == "exit"`, so both readers skip
    every event this module writes. The traceability matrix and the guidance table are the two
    things a mis-shaped audit event could corrupt, so both are computed before and after.
    """
    from autonomous_agent.nodes import terminal

    ledger = _run_ledger(tmp_path)
    ledger["requirement_ids"] = []
    before = (terminal._joins(ledger), terminal._guidance_section(ledger))

    rec = RoleActivityRecorder("developer", ledger)
    rec._before_tool_call(_event("file_editor", args={"path": "a.py"}))
    rec._after_tool_call(_event("file_editor", {"content": "{}"}))
    rec._after_model_call(SimpleNamespace())

    assert _trace(ledger), "the events really were written"
    assert not any(e.get("phase") == "exit" for e in _trace(ledger))
    assert not any(e.get("node") == "guidance" for e in _trace(ledger))
    assert (terminal._joins(ledger), terminal._guidance_section(ledger)) == before


def test_the_recount_reproduces_the_live_counters_for_a_whole_run(
    tmp_path: pathlib.Path,
) -> None:
    """The property the log exists for: the audit trail and the counters must agree.

    One synthetic run exercising every shape that matters - raw Lorekeeper names (what the
    in-process `MCPClient` advertises), `mcp__`-prefixed ones (arm B's convention), tools that are
    not MCP at all, an error result, a call the jail refused, and model calls. If these two ever
    disagree on a real run, that is a **finding to report**, not something to reconcile: the counters
    are authoritative for a completed run and the log is how a wrong one is later recovered.
    """
    from autonomous_agent.activity import recount_from_trace

    ledger = _run_ledger(tmp_path)
    business = RoleActivityRecorder("business", ledger)
    developer = RoleActivityRecorder("developer", ledger)

    for name in ("search_code", "get_component", "find_call_chain"):
        business._before_tool_call(_event(name, args={"query": name}))
        business._after_tool_call(_event(name, {"content": '{"results": []}'}))
    business._before_tool_call(_event("mcp__lorekeeper__trace_dependencies"))
    business._after_tool_call(_event("mcp__lorekeeper__trace_dependencies", {"content": "{}"}))
    business._before_tool_call(_event("get_space_overview"))
    business._after_tool_call(_event("get_space_overview", {"status": "error"}))
    business._after_model_call(SimpleNamespace())

    developer._before_tool_call(_event("file_editor", args={"file_text": "x" * 5000}))
    developer._after_tool_call(_event("file_editor", {"content": "{}"}))
    developer._before_tool_call(_event("TaskPlan"))
    developer._after_tool_call(_event("TaskPlan", {"content": "{}"}))
    # Refused by the Guardrail: raises out of the before-hook, so there is no result event and no
    # after-hook. This is the whole basis of `denied_tool_calls`, on both paths.
    developer._before_tool_call(_event("file_editor", args={"path": "/etc/passwd"}))
    for _ in range(2):
        developer._after_model_call(SimpleNamespace())

    live = activity_totals(ledger)
    assert live == {
        "tool_calls": 7,
        "tool_calls_attempted": 8,
        "denied_tool_calls": 1,
        "mcp_calls_executed": 4,
        "mcp_calls_failed": 1,
        "turns": 3,
    }, "the live counters first, so a mismatch below cannot be blamed on the wrong side"
    assert recount_from_trace(ledger) == live


def test_the_recount_returns_exactly_the_live_counter_key_set() -> None:
    """Same keys, so the two are directly comparable without a mapping table.

    A recount that reported a superset would force the harness to project one of them before
    comparing, and a projection is where a counter goes missing quietly.
    """
    from autonomous_agent.activity import recount_events

    assert set(recount_events([])) == set(activity_totals({ACTIVITY_KEY: {}}))


def test_an_old_log_recounts_correctly_under_a_fixed_classifier() -> None:
    """The salvage property, which is the reason this log exists at all.

    Aggregate counters produced by a classifier that cannot recognise a raw Lorekeeper name leave
    nothing to recount. A log of raw names is classifier-agnostic: recounted by whatever
    `_is_lorekeeper_call` is current, the same lines yield the right number. That is why the log
    records the raw `tool` name and never a verdict about it.
    """
    from autonomous_agent.activity import recount_events

    # The recorder's lines carry raw names; only the classifier reading them decides the count.
    events = [
        {"node": "model", "phase": "call", "role": "business"},
        *[
            event
            for name in ("search_code", "get_component", "trace_dependencies")
            for event in (
                {"node": "tool", "phase": "attempt", "role": "business", "seq": 1, "tool": name},
                {
                    "node": "tool",
                    "phase": "result",
                    "role": "business",
                    "seq": 1,
                    "tool": name,
                    "ok": True,
                },
            )
        ],
    ]
    totals = recount_events(events)
    assert (
        totals["mcp_calls_executed"] == 3
    ), "a log written under the broken classifier must recount to a non-zero under the fixed one"
    assert totals["tool_calls"] == 3 and totals["turns"] == 1


def test_the_recount_ignores_every_other_event_in_the_shared_log() -> None:
    """`trace.jsonl` is shared with the gates, the guidance records and the artifact writer.

    The recount must key off `node` **and** `phase` rather than counting lines, or a run's gate exits
    would inflate its tool count - the mirror image of a structural `0`.
    """
    from autonomous_agent.activity import recount_events

    assert recount_events(
        [
            {"node": "req_gate", "phase": "exit", "requirement_ids": ["1", "2"]},
            {"node": "guidance", "phase": "exit", "role": "business", "queries": ["x"]},
            {"node": "artifacts", "phase": "failed", "document": "design.md"},
            {"node": "tool", "phase": "something_new", "role": "business", "tool": "search_code"},
            "not a dict",
            {},
        ]
    ) == {
        "tool_calls": 0,
        "tool_calls_attempted": 0,
        "denied_tool_calls": 0,
        "mcp_calls_executed": 0,
        "mcp_calls_failed": 0,
        "turns": 0,
    }


def test_recount_from_trace_reads_a_run_with_no_log_as_zeros(tmp_path: pathlib.Path) -> None:
    """Zeros, not `{}` - and the difference from `activity_totals` is deliberate.

    `activity_totals` returns `{}` for a ledger that never saw a recorder, because reporting
    `tool_calls: 0` would assert a measurement nobody took. The recount cannot make that distinction
    and must not pretend to: it reports what the log contains, and an empty log contains nothing. A
    `{}` from one beside zeros from the other means "nothing was instrumented", not a disagreement.
    """
    from autonomous_agent.activity import recount_from_trace

    ledger = _run_ledger(tmp_path)
    assert recount_from_trace(ledger)["tool_calls"] == 0
    assert activity_totals(ledger) == {}


# --------------------------------------------------------------------------------------------
# Why a failed call failed, not just that it did.
#
# `"ok": false` alone records that a tool call failed and never why. A structured-output emission
# rejected by Pydantic validation inside the SDK costs a full re-emission of the artifact, and the
# only other copy of the failing field list is a `logger.debug` line in
# `strands/tools/structured_output/structured_output_tool.py`.
# --------------------------------------------------------------------------------------------


def test_a_failed_tool_result_records_the_message_the_tool_produced(
    tmp_path: pathlib.Path,
) -> None:
    """`ok: false` says a call failed; this says why, in the tool's own words.

    Both of `_is_error_result`'s tests are exercised, because the message must be recovered from
    whichever one fired: the SDK's `status: "error"` (the structured-output rejection this exists
    for) and Lorekeeper's in-band error, which arrives with `status` unset.
    """
    ledger = _run_ledger(tmp_path)
    rec = RoleActivityRecorder("architect_design", ledger)
    rec._after_tool_call(
        _event(
            "Design", {"status": "error", "content": [{"text": "Validation failed for Design."}]}
        )
    )
    rec._after_tool_call(_event("get_component", {"content": '{"error": "no such component"}'}))
    rec._after_tool_call(_event("search_code", {"is_error": True, "content": [{"text": "boom"}]}))

    events = _trace(ledger)
    assert [e["ok"] for e in events] == [False, False, False]
    assert events[0]["error"] == "Validation failed for Design."
    assert events[1]["error"] == '{"error": "no such component"}', "the in-band shape too"
    assert events[2]["error"] == "boom"


def test_multiple_content_blocks_are_joined_rather_than_read_off_the_first(
    tmp_path: pathlib.Path,
) -> None:
    """`content[0]` would silently drop the rest, and the rest is where a later field path is.

    The SDK builds one block today, but a `ToolResult`'s `content` is a **list** of blocks by
    contract and a server may split a message across them. A reader who found half a field list and
    no sign that anything was missing would be back where the dropped message left them.
    """
    ledger = _run_ledger(tmp_path)
    RoleActivityRecorder("developer", ledger)._after_tool_call(
        _event(
            "TaskPlan",
            {
                "status": "error",
                "content": [
                    {"text": "- Field 'tasks -> 0 -> id': missing"},
                    {"text": "- and more"},
                ],
            },
        )
    )
    assert _trace(ledger)[0]["error"] == "- Field 'tasks -> 0 -> id': missing\n- and more"


def test_a_successful_tool_result_has_no_error_key_at_all(tmp_path: pathlib.Path) -> None:
    """An absent field and an empty one are different findings, so success omits rather than empties.

    A `"error": ""` on every successful line would also be the larger half of the log by count -
    there are far more successes than failures - for a field that says nothing.
    """
    ledger = _run_ledger(tmp_path)
    rec = RoleActivityRecorder("business", ledger)
    rec._before_tool_call(_event("search_code", args={"query": "auth"}))
    rec._after_tool_call(
        _event("search_code", {"status": "success", "content": [{"text": "hits"}]})
    )

    events = _trace(ledger)
    assert events[1]["ok"] is True
    assert "error" not in events[1], "a successful result explains nothing, because nothing failed"


def test_a_failure_with_no_content_logs_no_error_key(tmp_path: pathlib.Path) -> None:
    """`{"status": "error"}` alone must produce no key rather than `null` or `""`.

    "The tool said nothing" and "the tool said this" are different findings, and a `null` would make
    a reader check whether the extraction broke or the tool was silent.
    """
    ledger = _run_ledger(tmp_path)
    rec = RoleActivityRecorder("business", ledger)
    for result in ({"status": "error"}, {"status": "error", "content": []}, {"is_error": True}):
        rec._after_tool_call(_event("get_component", result))

    events = _trace(ledger)
    assert [e["ok"] for e in events] == [False, False, False], "still recorded as failures"
    assert all("error" not in e for e in events)


def test_an_oversize_failure_message_is_truncated_with_the_shared_marker(
    tmp_path: pathlib.Path,
) -> None:
    """Bounded at construction, with the **same** marker as every other truncated value.

    Required rather than tidy: `_fit_to_budget`'s only remedy is dropping `args`, and a result event
    has none, so an unbounded message would be written whole and merely stamped
    `args_omitted: "oversize"` - a marker naming a field the line never had. And the marker is
    shared because this log is read with `grep`: two spellings of "truncated here" would be two
    things a reader has to know.
    """
    from autonomous_agent.activity import MAX_STRING_CHARS

    long = "Field 'stories -> 0 -> evidence': " + "z" * 1000
    ledger = _run_ledger(tmp_path)
    RoleActivityRecorder("architect_design", ledger)._after_tool_call(
        _event("Design", {"status": "error", "content": [{"text": long}]})
    )

    recorded = _trace(ledger)[0]["error"]
    assert recorded.startswith("Field 'stories -> 0 -> evidence': ")
    assert recorded.endswith(f"…(+{len(long) - MAX_STRING_CHARS} more chars)")
    assert len(recorded) < MAX_STRING_CHARS + 40


def test_an_exotic_tool_result_neither_raises_nor_writes_junk(tmp_path: pathlib.Path) -> None:
    """A tool result is model- or server-supplied, so nothing about its shape may be assumed.

    Every branch of the extraction is driven from the outside here: `content` a bare string, a list
    of things that are not blocks, a block whose `text` is not a string, a block with no `text` at
    all, and a `content` that is neither. None may raise - a lost log line must not become a lost
    run - and none may write `"None"`, which is what a bare `str()` of an absent value would put in
    the field.
    """
    from autonomous_agent.activity import _error_text

    ledger = _run_ledger(tmp_path)
    rec = RoleActivityRecorder("developer", ledger)
    rec._after_tool_call(_event("Design", {"status": "error", "content": "flat string"}))
    rec._after_tool_call(_event("Design", {"status": "error", "content": ["str", 7, None]}))
    rec._after_tool_call(_event("Design", {"status": "error", "content": [{"text": 42}]}))
    rec._after_tool_call(_event("Design", {"status": "error", "content": [{"json": {"a": 1}}]}))
    rec._after_tool_call(_event("Design", {"status": "error", "content": {"text": "in a dict"}}))
    rec._after_tool_call(_event("Design", {"status": "error", "content": [{"text": None}]}))

    errors = [e.get("error") for e in _trace(ledger)]
    assert errors[0] == "flat string"
    assert errors[1] is None, "no block carried text, so there is nothing to record"
    assert errors[2] == "42", "stringified, because a shape error is still worth seeing"
    assert errors[3] is None and errors[5] is None
    assert errors[4] and "in a dict" in errors[4]
    assert not any(e == "None" for e in errors), "an absent value must never render as text"

    # And the helper itself, on the shapes the recorder cannot route to it: a non-dict result is
    # never a failure by `_is_error_result`, so this is the only way to pin its answer.
    for exotic in (None, "a string", 7, object(), [], {"content": None}):
        assert _error_text(exotic) is None


def test_the_failure_message_is_invisible_to_all_three_consumers_of_the_shared_log(
    tmp_path: pathlib.Path,
) -> None:
    """A new **key** on an existing event, deliberately not a new event kind.

    `trace.jsonl` has three consumers that read it by filter, and the standing rule for anything
    added to it is that all three must be unmoved: `nodes/terminal.py` selects `phase == "exit"` for
    the traceability matrix and `node == "guidance"` for the provenance table, and
    `recount_events` counts `node in {"model", "tool"}` off `node`/`phase`/`tool`/`ok`. A key none of
    them reads is invisible to all three by construction - which is the whole argument for a key
    over a fourth event kind, since a kind would have had to be argued against each of them
    separately. Asserted by recounting the same log with the key and with it stripped out.
    """
    from autonomous_agent.activity import recount_events, recount_from_trace
    from autonomous_agent.nodes import terminal

    ledger = _run_ledger(tmp_path)
    ledger["requirement_ids"] = []
    before = (terminal._joins(ledger), terminal._guidance_section(ledger))

    rec = RoleActivityRecorder("architect_design", ledger)
    rec._before_tool_call(_event("search_code", args={"query": "seat"}))
    rec._after_tool_call(_event("search_code", {"content": '{"results": []}'}))
    rec._before_tool_call(_event("get_component", args={"component_id": "a::b"}))
    rec._after_tool_call(
        _event("get_component", {"status": "error", "content": [{"text": "gone"}]})
    )
    rec._before_tool_call(_event("Design"))
    rec._after_tool_call(_event("Design", {"status": "error", "content": [{"text": "Validation"}]}))
    rec._after_model_call(SimpleNamespace())

    events = _trace(ledger)
    assert sum("error" in e for e in events) == 2, "the test would be vacuous without the key"

    live = activity_totals(ledger)
    stripped = [{k: v for k, v in e.items() if k != "error"} for e in events]
    assert recount_from_trace(ledger) == recount_events(stripped) == live
    assert (terminal._joins(ledger), terminal._guidance_section(ledger)) == before


def test_the_designs_rejected_emission_records_the_field_path_that_failed(
    tmp_path: pathlib.Path,
) -> None:
    """A structured-output rejection, in the SDK's exact shape, and the one assertion that matters.

    `structured_output_tool.py` catches Pydantic's `ValidationError`, renders one
    `Field '<path>': <msg>` line per failure and returns them as a `ToolResult` with
    `status: "error"`, which the SDK feeds back so the model can retry. The field path is the whole
    diagnostic value of the line, so it must survive the 512-char cap: it sits at the **front** of
    the message, which is why truncating the tail keeps it.
    """
    path = "stories -> 0 -> integration_points -> 1 -> evidence"
    header = "Validation failed for Design. Please fix the following errors:"
    line = (
        f"- Field '{path}': Value error, evidence must be a Lorekeeper component id "
        "(space@branch::qualified_name), got 'seat.service.SeatServiceImpl.getDirectProportion'"
    )
    message = f"{header}\n{line}"
    ledger = _run_ledger(tmp_path)
    rec = RoleActivityRecorder("architect_design", ledger)
    rec._after_tool_call(
        _event(
            "Design", {"toolUseId": "tooluse_x", "status": "error", "content": [{"text": message}]}
        )
    )
    # Five of them, which is the shape a real rejection takes when a list field fails per element -
    # over 1,000 chars, so the *first* field path is what the cap has to keep.
    many = (
        header + "\n" + "\n".join(line.replace("stories -> 0", f"stories -> {i}") for i in range(5))
    )
    rec._after_tool_call(
        _event("Design", {"toolUseId": "tooluse_y", "status": "error", "content": [{"text": many}]})
    )

    first, truncated = (e["error"] for e in _trace(ledger))
    assert first == message, "short enough to be recorded whole"
    assert path in first
    assert path in truncated, "the failing field path must survive the cap"
    assert truncated.endswith(" more chars)"), "and the tail is what was dropped"


# --------------------------------------------------------------------------------------------
# Token usage, harvested live.
#
# Usage read once, at the end, off the `GraphResult` is lost when a trial raises: there is no
# `GraphResult`, so `billed_tokens` is `0` while the money has been spent. The counters above survive
# a crash because they are written into the ledger as they happen; these tests pin usage onto that
# same path.
# --------------------------------------------------------------------------------------------


def _usage_event(usage: Any, *, agent: Any = _UNSET) -> Any:
    """An `AfterModelCallEvent` stand-in carrying only `agent.event_loop_metrics`.

    That is the whole of what the harvest reads. `AfterModelCallEvent`'s fields are `agent`,
    `invocation_state`, `stop_response`, `exception` and `retry`, and `stop_response` carries only
    `message` and `stop_reason` - **no usage** - so the agent is the only source. Its
    `event_loop_metrics.accumulated_usage` is a `Usage` TypedDict, cumulative across every model
    invocation that agent has made.
    """
    if agent is _UNSET:
        agent = SimpleNamespace(event_loop_metrics=SimpleNamespace(accumulated_usage=usage))
    return SimpleNamespace(agent=agent, exception=None, retry=False)


class _HostileAgent:
    """An `event.agent` that raises on every attribute access.

    `accumulated_usage` is three attribute hops into an SDK object on the path
    of a paid model call, and an SDK shape can move. A property that raises is the
    cheapest faithful stand-in for such a move.
    """

    def __getattr__(self, name: str) -> Any:
        raise RuntimeError(f"the SDK shape moved: {name}")


def test_token_usage_is_harvested_from_the_agent_into_the_ledger() -> None:
    """Usage lands in the ledger while the run is alive.

    Written where the counters are written, so a role that has already paid for a requirements
    document is still accounted for when the next role dies on a `ReadTimeoutError` and there is no
    `GraphResult` to read anything off.
    """
    from autonomous_agent.activity import USAGE_KEY, usage_by_role

    ledger: dict[str, Any] = {}
    rec = RoleActivityRecorder("business", ledger)
    rec._after_model_call(
        _usage_event({"inputTokens": 4200, "outputTokens": 900, "totalTokens": 5100})
    )

    assert ledger[USAGE_KEY]["business"] == {
        "inputTokens": 4200,
        "outputTokens": 900,
        "totalTokens": 5100,
    }
    assert usage_by_role(ledger) == {
        "business": {"inputTokens": 4200, "outputTokens": 900, "totalTokens": 5100}
    }


def test_whatever_keys_the_sdk_reports_are_copied_including_the_cache_pair() -> None:
    """Copied, not enumerated - and the cache pair is the reason it matters.

    `usage_from_graph_result` records that Strands' **graph** accumulates only
    `inputTokens`/`outputTokens`/`totalTokens` (`multiagent/graph.py:1147-1149`), so no cache key
    ever reaches the graph level. An **agent's** `accumulated_usage` is accumulated by
    `telemetry/metrics.py::_accumulate_usage`, which carries `cacheReadInputTokens` and
    `cacheWriteInputTokens` whenever the source usage holds them - and `models/bedrock.py:1367`
    passes the Converse response's `usage` dict through verbatim. Cache reads are most of arm X's
    input tokens, so this is the difference between a cost model and a guess.

    A key the SDK adds later must arrive on its own, which is why nothing here is hard-coded.
    """
    from autonomous_agent.activity import usage_by_role

    ledger: dict[str, Any] = {}
    RoleActivityRecorder("architect_design", ledger)._after_model_call(
        _usage_event(
            {
                "inputTokens": 7400,
                "outputTokens": 3100,
                "totalTokens": 10500,
                "cacheReadInputTokens": 62000,
                "cacheWriteInputTokens": 7400,
                "someFutureTokens": 12,
            }
        )
    )
    assert usage_by_role(ledger)["architect_design"] == {
        "inputTokens": 7400,
        "outputTokens": 3100,
        "totalTokens": 10500,
        "cacheReadInputTokens": 62000,
        "cacheWriteInputTokens": 7400,
        "someFutureTokens": 12,
    }


def test_two_roles_keep_their_usage_separate() -> None:
    from autonomous_agent.activity import usage_by_role

    ledger: dict[str, Any] = {}
    RoleActivityRecorder("business", ledger)._after_model_call(
        _usage_event({"inputTokens": 10, "outputTokens": 1, "totalTokens": 11})
    )
    RoleActivityRecorder("developer", ledger)._after_model_call(
        _usage_event({"inputTokens": 20, "outputTokens": 2, "totalTokens": 22})
    )
    assert usage_by_role(ledger) == {
        "business": {"inputTokens": 10, "outputTokens": 1, "totalTokens": 11},
        "developer": {"inputTokens": 20, "outputTokens": 2, "totalTokens": 22},
    }


def test_a_second_call_replaces_the_running_total_rather_than_adding_to_it() -> None:
    """`accumulated_usage` is already cumulative per agent, so the harvest stores, never sums.

    Summing would double-count every turn but the first - a role with eight turns would report
    something like 36x its input tokens. The alternative, keeping a per-call delta, needs state on
    the recorder instance, which a resume discards and a halt loses; the same reasoning that made
    `seq` read from the ledger.
    """
    from autonomous_agent.activity import usage_by_role, usage_totals

    ledger: dict[str, Any] = {}
    rec = RoleActivityRecorder("developer", ledger)
    rec._after_model_call(
        _usage_event({"inputTokens": 100, "outputTokens": 10, "totalTokens": 110})
    )
    rec._after_model_call(
        _usage_event({"inputTokens": 250, "outputTokens": 30, "totalTokens": 280})
    )

    assert usage_by_role(ledger)["developer"] == {
        "inputTokens": 250,
        "outputTokens": 30,
        "totalTokens": 280,
    }
    assert usage_totals(ledger)["totalTokens"] == 280


def test_usage_totals_sums_across_roles() -> None:
    """Across roles it *does* sum: each role's figure is its own agent's running total.

    One agent per role, one role per node, so there is no double count to make - and the sum is
    what a trial's `billed_tokens` needs.
    """
    from autonomous_agent.activity import usage_totals

    ledger: dict[str, Any] = {}
    for role, tokens in (("business", 100), ("architect_design", 700), ("developer", 400)):
        RoleActivityRecorder(role, ledger)._after_model_call(
            _usage_event(
                {
                    "inputTokens": tokens,
                    "outputTokens": tokens // 10,
                    "totalTokens": tokens + tokens // 10,
                    "cacheReadInputTokens": tokens * 8,
                }
            )
        )
    assert usage_totals(ledger) == {
        "inputTokens": 1200,
        "outputTokens": 120,
        "totalTokens": 1320,
        "cacheReadInputTokens": 9600,
    }


def test_both_usage_readers_report_nothing_measured_as_empty() -> None:
    """`{}` must stay distinguishable from "all zero", exactly as `activity_totals` does it.

    A zero that cannot be told from "not measured" is a floor the instrument could not have exceeded,
    published as an observation. A ledger with the key present and zeros in it is a real measurement
    of a role that spent nothing, and reads as one.
    """
    from autonomous_agent.activity import USAGE_KEY, usage_by_role, usage_totals

    assert usage_by_role({}) == {}
    assert usage_totals({}) == {}
    assert usage_by_role({USAGE_KEY: "not a dict"}) == {}  # type: ignore[arg-type]
    assert usage_totals({USAGE_KEY: "not a dict"}) == {}  # type: ignore[arg-type]
    assert usage_totals({USAGE_KEY: {"business": {"inputTokens": 0, "totalTokens": 0}}}) == {
        "inputTokens": 0,
        "totalTokens": 0,
    }


def test_a_hostile_agent_does_not_propagate_and_the_counters_still_bump() -> None:
    """Accounting must not cost observation.

    The harvest is a callback on the path of a paid model call, so a missing attribute, a changed
    Strands shape or a `None` where a dict was expected all degrade to harvesting nothing - and
    `model_calls` must be untouched by a failure of the harvest beside it.
    """
    from autonomous_agent.activity import USAGE_KEY, usage_by_role, usage_totals

    for event in (
        SimpleNamespace(),  # no `agent` at all
        _usage_event(None, agent=_HostileAgent()),
        _usage_event(None, agent=SimpleNamespace()),  # no `event_loop_metrics`
        _usage_event(None),  # `accumulated_usage` is None
        _usage_event("not a mapping"),
        _usage_event({}),  # present but empty: nothing to harvest, and no key invented
    ):
        ledger: dict[str, Any] = {}
        RoleActivityRecorder("developer", ledger)._after_model_call(event)
        assert ledger[ACTIVITY_KEY]["developer"]["model_calls"] == 1
        assert usage_by_role(ledger) == {}, f"{event} must harvest nothing, not a zero"
        assert usage_totals(ledger) == {}
        assert USAGE_KEY not in ledger or ledger[USAGE_KEY] == {}

    # A ledger that cannot be written to must not raise either, nor lose the tool counters.
    for broken in (None, {USAGE_KEY: "not a dict"}):
        rec = RoleActivityRecorder("business", broken)  # type: ignore[arg-type]
        rec._after_model_call(_usage_event({"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}))


def test_a_non_int_usage_value_degrades_and_the_rest_survives() -> None:
    """Coerced to `int`, defensively, per key.

    The ledger is handed to Strands as `invocation_state` and is JSON-serialized across a
    checkpoint, so a value that is not a number cannot be allowed in. One bad key must cost only
    that key: dropping the whole harvest would turn a cosmetic SDK change into lost accounting.
    """
    from autonomous_agent.activity import usage_by_role

    ledger: dict[str, Any] = {}
    RoleActivityRecorder("business", ledger)._after_model_call(
        _usage_event(
            {
                "inputTokens": 4200,
                "outputTokens": "lots",
                "totalTokens": None,
                "cacheReadInputTokens": 61000.7,
                "cacheWriteInputTokens": {"nested": 1},
                7: 3,
            }
        )
    )
    assert usage_by_role(ledger)["business"] == {"inputTokens": 4200, "cacheReadInputTokens": 61000}


def test_the_harvest_is_registered_on_the_end_of_the_invocation_as_well() -> None:
    """Because `AfterModelCallEvent` fires *before* the usage of that call is accumulated.

    Read, not assumed: `event_loop/event_loop.py` invokes the after-model callbacks at line 599 and
    calls `event_loop_metrics.update_usage(usage)` at line 652, so a harvest taken in that hook is
    the running total **through the previous call**. `AfterInvocationEvent` is invoked from a
    `finally` in `agent/agent.py:1425`, so it fires even when the invocation is unwinding on the
    exception that ends the run - which closes the one-call lag on the trials that end in one.

    Safe to harvest twice precisely because the stored value is a running total that is *replaced*:
    two harvests of the same agent cannot double-count.
    """
    from strands.hooks import AfterInvocationEvent, AfterModelCallEvent

    registered: list[Any] = []
    RoleActivityRecorder("business", {}).register_hooks(
        SimpleNamespace(add_callback=lambda event_type, _cb: registered.append(event_type))  # type: ignore[arg-type]
    )
    assert AfterModelCallEvent in registered
    assert AfterInvocationEvent in registered


def test_the_end_of_invocation_harvest_catches_the_last_calls_tokens() -> None:
    """The lag above, closed: the hook that fires after `update_usage` sees the final total.

    A crash during the architect's only model call is the case in point - the role dies with
    `accumulated_usage` still holding what the SDK had accumulated before the failure, and the
    `finally` is what gets it into the ledger.
    """
    from autonomous_agent.activity import usage_by_role

    ledger: dict[str, Any] = {}
    rec = RoleActivityRecorder("architect_design", ledger)
    rec._after_model_call(_usage_event({"inputTokens": 0, "outputTokens": 0, "totalTokens": 0}))
    rec._after_invocation(
        _usage_event({"inputTokens": 7400, "outputTokens": 3100, "totalTokens": 10500})
    )
    assert usage_by_role(ledger)["architect_design"]["totalTokens"] == 10500
    # And the invocation hook must be as tolerant as the model one.
    rec._after_invocation(SimpleNamespace())
    rec._after_invocation(_usage_event(None, agent=_HostileAgent()))
    assert usage_by_role(ledger)["architect_design"]["totalTokens"] == 10500


def test_harvesting_usage_does_not_disturb_the_existing_counters_or_the_log(
    tmp_path: pathlib.Path,
) -> None:
    """`model_calls` and the `model`/`call` audit line are unchanged by the harvest beside them.

    The counters and the audit log are what the benchmark reads; usage rides the same path and must
    not alter it. A **sibling** event, `model`/`context`, one per call, carries that call's prompt
    size, so the list comprehension filters `phase == "call"`: it asserts the audit line is
    undisturbed, not that nothing is logged beside it. That the sibling moves no counter and is
    invisible to all three consumers of the log is asserted separately, by
    `test_a_context_observation_is_invisible_to_every_consumer_of_the_shared_log`.
    """
    from autonomous_agent.activity import recount_from_trace, usage_totals

    ledger = _run_ledger(tmp_path)
    rec = RoleActivityRecorder("business", ledger)
    for turn in range(3):
        rec._after_model_call(
            _usage_event(
                {"inputTokens": 100 * (turn + 1), "outputTokens": turn, "totalTokens": 1 + turn}
            )
        )
    assert activity_totals(ledger)["turns"] == 3
    assert recount_from_trace(ledger)["turns"] == 3
    assert [e for e in _trace(ledger) if e.get("phase") == "call"] == [
        {"node": "model", "phase": "call", "role": "business"} for _ in range(3)
    ], "the audit line itself is byte-identical to what it was before the harvest gained a sibling"
    assert usage_totals(ledger)["inputTokens"] == 300


def _settings() -> Any:
    from autonomous_agent.config import Settings

    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/tmp/py",
            "ANTHROPIC_DEFAULT_OPUS_MODEL": "us.anthropic.claude-opus-5",
        }
    )


# --- Per-call context size. ---
#
# The Developer's conversation grows monotonically and nothing evicts from it - every `file_editor`
# write carries the whole file text as an argument, so the code it produces accumulates in its own
# prompt. These tests pin the per-call reading of the prompt size and its peak.


def _growing_context_event(context: int, output: int = 0) -> SimpleNamespace:
    """An `AfterModelCallEvent`-shaped stand-in carrying a **cumulative** usage total.

    Cumulative because `EventLoopMetrics.accumulated_usage` is, and the whole difficulty this feature
    handles is that the SDK updates it *after* the after-model hook runs - so the value a hook sees is
    the total through the *previous* call.
    """
    return SimpleNamespace(
        agent=SimpleNamespace(
            event_loop_metrics=SimpleNamespace(
                accumulated_usage={
                    "inputTokens": 0,
                    "cacheReadInputTokens": context,
                    "cacheWriteInputTokens": 0,
                    "outputTokens": output,
                }
            )
        )
    )


def test_the_context_size_of_each_model_call_is_recorded_against_the_right_call(
    tmp_path: pathlib.Path,
) -> None:
    """The lag is resolved in the data, not left for a reader to know about.

    `event_loop.py` runs the after-model callbacks before `update_usage`, so the total read during call
    N is the total through call N-1. A `context_tokens` field on the `model`/`call` event would have
    carried the previous call's size under this call's heading, silently and forever. So each
    observation carries `call`, the ordinal it belongs to, and `_after_invocation`'s final harvest is
    what supplies the last one.
    """
    ledger = _run_ledger(tmp_path)
    rec = RoleActivityRecorder("developer", ledger)

    cumulative = [0, 10_000, 35_000, 83_000]  # the total *through the previous* call, four calls
    for turn, total in enumerate(cumulative):
        rec._after_model_call(_growing_context_event(total, output=turn * 1_000))
    rec._after_invocation(_growing_context_event(cumulative[-1] + 90_000, output=4_000))

    curve = [(e["call"], e["context_tokens"]) for e in _trace(ledger) if e["phase"] == "context"]
    assert curve == [(1, 10_000), (2, 25_000), (3, 48_000), (4, 90_000)], (
        "four calls, four prompt sizes, each against its own ordinal - and the fourth only exists "
        "because the final harvest closed the lag"
    )


def test_the_first_call_records_no_context_because_nothing_has_accumulated_yet(
    tmp_path: pathlib.Path,
) -> None:
    """A zero must stay distinguishable from "not measured", which is this module's standing rule.

    At the first after-model hook the SDK has billed nothing, so the delta is zero. Writing it would
    claim a prompt of no tokens.
    """
    ledger = _run_ledger(tmp_path)
    RoleActivityRecorder("developer", ledger)._after_model_call(_growing_context_event(0))

    assert [e for e in _trace(ledger) if e["phase"] == "context"] == []
    assert CONTEXT_KEY not in ledger


def test_the_peak_is_the_largest_prompt_and_not_the_last_one(tmp_path: pathlib.Path) -> None:
    """The peak is the figure that answers "how close to the window did this get", so a role whose
    last call is small must not report a small peak. The Developer's context grows
    monotonically, but a role that trims or a resume that restarts one would not."""
    ledger = _run_ledger(tmp_path)
    rec = RoleActivityRecorder("architect_design", ledger)

    for total in (0, 50_000, 190_000, 191_000):
        rec._after_model_call(_growing_context_event(total))

    seen = ledger[CONTEXT_KEY]["architect_design"]
    assert seen["peak_tokens"] == 140_000, "the largest single prompt, which was call 2"
    assert seen["last_tokens"] == 1_000, "and the most recent one, which was much smaller"
    assert seen["calls"] == 3


def test_a_context_observation_is_invisible_to_every_consumer_of_the_shared_log(
    tmp_path: pathlib.Path,
) -> None:
    """The standing rule for anything added to `trace.jsonl`, applied to `model`/`context`.

    This event has `node == "model"`, so `recount_events` reaches it - and must count nothing, because
    it counts `model` events only at `phase == "call"`. A context observation is not a turn: inventing
    one for a measurement would be the instrument defect this rule exists to prevent. Same reasoning
    and same shape as `model`/`retry`.
    """
    from autonomous_agent.nodes import terminal

    ledger = _run_ledger(tmp_path)
    ledger["requirement_ids"] = []
    before = (terminal._joins(ledger), terminal._guidance_section(ledger))

    rec = RoleActivityRecorder("developer", ledger)
    for total in (0, 20_000, 60_000):
        rec._after_model_call(_growing_context_event(total))

    events = _trace(ledger)
    assert sum(e["phase"] == "context" for e in events) == 2, "vacuous without the events"
    assert recount_events(events)["turns"] == 3, "three calls, and the observations add none"
    assert recount_events(events) == recount_events(
        [e for e in events if e.get("phase") != "context"]
    )
    assert (terminal._joins(ledger), terminal._guidance_section(ledger)) == before


def test_the_prompt_size_sums_the_cache_keys_rather_than_reading_input_tokens_alone() -> None:
    """85-90% of a role's input on this pipeline is cache reads, so `inputTokens` alone would report a
    170,000-token prompt as a few dozen tokens. `totalTokens` is excluded because it includes output.
    """
    assert context_tokens({"inputTokens": 20, "cacheReadInputTokens": 100_000}) == 100_020
    assert context_tokens({"inputTokens": 5, "cacheWriteInputTokens": 7}) == 12
    assert context_tokens({"totalTokens": 999_999}) == 0, "output must not inflate a prompt size"
    assert context_tokens({}) == 0


def test_a_harvest_that_saw_no_new_billing_records_nothing(tmp_path: pathlib.Path) -> None:
    """`_after_invocation` harvests a second time on purpose. When the first harvest already had
    everything, the delta is zero and there is nothing to say - two reads of one cumulative counter
    must not produce two observations of one call."""
    ledger = _run_ledger(tmp_path)
    rec = RoleActivityRecorder("developer", ledger)
    rec._after_model_call(_growing_context_event(0))
    rec._after_model_call(_growing_context_event(40_000))
    before = len([e for e in _trace(ledger) if e["phase"] == "context"])

    rec._after_invocation(_growing_context_event(40_000))

    assert len([e for e in _trace(ledger) if e["phase"] == "context"]) == before


def test_an_unreadable_usage_total_costs_the_observation_and_never_the_harvest(
    tmp_path: pathlib.Path,
) -> None:
    """Ordering, asserted rather than assumed: the tokens must survive, the peak is a nicety beside
    them. So a defect in the observation must not cost the stored usage."""
    ledger = _run_ledger(tmp_path)
    rec = RoleActivityRecorder("developer", ledger)
    rec._after_model_call(_growing_context_event(0))

    for exotic in ({"cacheReadInputTokens": "lots"}, {"cacheReadInputTokens": None}, {}):
        event = SimpleNamespace(
            agent=SimpleNamespace(event_loop_metrics=SimpleNamespace(accumulated_usage=exotic))
        )
        rec._after_model_call(event)  # must not raise

    rec._after_model_call(_growing_context_event(70_000))
    assert ledger[USAGE_KEY]["developer"]["cacheReadInputTokens"] == 70_000
    assert ledger[CONTEXT_KEY]["developer"]["peak_tokens"] == 70_000


# --- The in-band error test: the value, not the key. ---
#
# A test on the *key* (`'"error"' in payload`) counts a `sandbox_shell` result shaped
# `{"output": "created\n", "error": ""}` - exit 0, empty error - as failed, and everything the count
# reaches is inflated with it: `ok` on every tool result, and `mcp_calls_failed`.

#: Six payload shapes that carry an `error` key and no error; none is a failure.
MEASURED_FALSE_POSITIVES = [
    '{"output": "--- LOG ---\\n16b776e Import ts-travel-service at 313886e9\\n", "error": ""}',
    '{"output": "=== org/services ===\\n=== repo size ===\\n0\\t/root/.m2/repository\\n", "error": ""}',
    '{"output": "created\\n", "error": ""}',
    '{"output": "EXIT=0\\n_remote.repositories\\nts-service-0.1.0.pom\\n", "error": ""}',
    '{"output": "=== travel-service refs to left ticket / seat ===\\n", "error": ""}',
    '{"output": "central:200\\n---\\n", "error": ""}',
]


@pytest.mark.parametrize("payload", MEASURED_FALSE_POSITIVES)
def test_a_shell_result_with_an_empty_error_field_is_not_a_failure(payload: str) -> None:
    """An `error` key with an empty value is not a failure; a substring test on the key fails all six."""
    assert has_in_band_error(payload) is False
    assert _is_error_result({"status": "success", "content": [{"text": payload}]}) is False


def test_an_error_value_that_says_something_is_still_a_failure() -> None:
    """An in-band error that sets no flag still counts.

    Arm B's `parse_stream` checks the payload as well as the flag because "some servers signal an error
    in-band with `is_error` unset", Lorekeeper being one. A failed graph lookup that sets no flag must
    still count, or the two arms stop measuring the same thing.
    """
    assert has_in_band_error('{"error": "no component found for that id"}') is True
    assert has_in_band_error('{"error":"boom"}') is True, "no space after the colon"
    assert has_in_band_error('{"result": null, "error": {"code": 42}}') is True
    assert _is_error_result({"content": [{"text": '{"error": "gone"}'}]}) is True


def test_an_absent_error_value_is_not_a_failure_and_an_empty_container_still_is() -> None:
    """Where there is evidence this errs towards success; where there is none, towards failure.

    `""` is "no error", and whitespace collapses to it. `null` is unambiguously "absent". **`[]` and `{}`
    count as failures**: `test_mcp_success_and_failure_use_arm_bs_own_two_tests` uses `{"error": {}}`
    as its example of an in-band error no flag announced. An empty container is a plausible "an error,
    details omitted"; an empty string is not. Guarding against over-counting must not become silent
    under-counting.
    """
    for absent in ('{"error": ""}', '{"error": "   "}', "{\"error\": ''}", '{"error": null}'):
        assert has_in_band_error(absent) is False, absent
    for container in ('{"error": {}}', '{"error": []}'):
        assert has_in_band_error(container) is True, container


def test_the_structured_tests_are_untouched_and_still_win() -> None:
    """`status == "error"` and `is_error` are the reliable half of the test.

    This is what keeps a genuine `file_editor` failure counted: its payload is plain prose
    (`Error: File already exists at: …`) with no JSON `error` key at all, so the in-band test never
    sees it - it is caught by the flag.
    """
    assert _is_error_result(
        {"status": "error", "content": [{"text": "Error: File already exists"}]}
    )
    assert _is_error_result(
        {"is_error": True, "content": [{"text": "Error: Invalid `view_range`"}]}
    )
    assert _is_error_result({"status": "error"}), "no content at all is still a failure"
    assert _is_error_result({"status": "success", "content": [{"text": "ok"}]}) is False
    assert _is_error_result("not a dict") is False


def test_the_in_band_test_never_raises_on_anything() -> None:
    """A verdict is not worth a run: this runs on the path of every paid tool call."""
    for hostile in (
        "",
        "{",
        '{"error"',
        '{"error":',
        "\x00\xff",
        "x" * 5000,
        '{"error": "' + "y" * 900,
    ):
        assert isinstance(has_in_band_error(hostile), bool)


def test_a_real_error_past_the_old_two_hundred_character_window_is_caught() -> None:
    """An `error` key far into the payload is still found.

    With a 200-character window, a shell result with 400 characters of output before its `error` field
    would read as a **success** — a silent under-count.

    **The blind spot is unmeasurable by construction**, which is why this is a test rather than a
    measurement: the `error` field in `trace.jsonl` exists only on results the predicate already called
    failures, so a payload whose key sat beyond the window is recorded as a success and leaves no trace.
    A false negative cannot appear in a sample selected by the predicate that produced it.
    """
    payload = '{"output": "' + "x" * 400 + '", "error": "sh: 4: Syntax error"}'
    assert payload.index('"error"') > 200, "the premise: the key is past the old window"
    assert has_in_band_error(payload) is True
    assert _is_error_result({"status": "success", "content": [{"text": payload}]}) is True


def test_widening_the_window_did_not_reintroduce_the_over_count() -> None:
    """The two failure modes are opposite, and the cure for one must not cause the other."""
    long_empty = '{"output": "' + "x" * 400 + '", "error": ""}'
    assert has_in_band_error(long_empty) is False


def test_the_scan_window_is_the_event_cap_so_neither_can_drift() -> None:
    """Tied to `MAX_EVENT_BYTES` rather than set to a second literal.

    Past that cap there is nothing recorded to have read — the event is already truncated — so the window
    can no longer be the thing that decides an answer. Two independent numbers here would be two things
    to keep in agreement.
    """
    from autonomous_agent.activity import _IN_BAND_SCAN_CHARS

    assert _IN_BAND_SCAN_CHARS == MAX_EVENT_BYTES == 8192


# --- Per-instance role labels. ---
#
# Every per-role record here is keyed on the role *string*, which is exact while there is one Agent per
# role and collapses the moment two share a name. With five peers under `developer`:
#
#     usage_by_role.inputTokens            15,000 spent, 5,000 recorded  (a store, not a sum)
#     usage_by_role.cacheReadInputTokens  150,000 spent, 50,000 recorded
#     context_by_role.peak_tokens          55,000 true peak, 11,000 recorded
#
# and reversing the order records 1,000 and 55,000 respectively - so the figure is **arbitrary**, not
# merely low, on the only money figure that survives a crash.
#
# A naming convention (`config.role_label`) plus the readers that fold it back keep the peers apart.
# These tests are the label's half of it; the reporting half is in `tests/unit/test_terminal_nodes.py`.


#: Five peers whose distinct totals make an overwrite unmistakable.
_PEERS = [
    {"inputTokens": 1000 * n, "outputTokens": 100 * n, "cacheReadInputTokens": 10000 * n}
    for n in range(1, 6)
]


def _record_peer(ledger: dict[str, Any], role: str, usage: dict[str, int]) -> None:
    """One instance's whole recorded life: a turn, the harvest, and the end-of-invocation harvest."""
    rec = RoleActivityRecorder(role, ledger)
    event = _usage_event(dict(usage))
    rec._after_model_call(event)
    rec._after_invocation(event)


def test_five_peers_sharing_a_role_name_still_lose_four_fifths_of_the_spend() -> None:
    """Peers that share a name overwrite each other's figures - a **characterisation** test.

    A shared name is not safe: the store in `_store_usage` is correct for one agent's cumulative
    counter and wrong for two agents', and the remedy is that peers do not share a name. Asserting
    the loss here shows that the labels are not optional.
    """
    from autonomous_agent.activity import usage_by_role_family, usage_totals

    ledger: dict[str, Any] = {}
    for usage in _PEERS:
        _record_peer(ledger, "developer", usage)

    assert usage_totals(ledger)["inputTokens"] == 5000, "15,000 was spent"
    assert usage_totals(ledger)["cacheReadInputTokens"] == 50000, "150,000 was spent"
    assert usage_by_role_family(ledger) == {
        "developer": {**_PEERS[-1]}
    }, "folding cannot recover what a shared name never recorded"


def test_five_labelled_peers_sum_to_what_was_actually_spent() -> None:
    """On the same five events with distinct labels, every figure is the true one.

    Both readers are asserted because they answer different questions and a caller has to pick: the
    flat total is what a trial's `billed_tokens` needs, and the folded per-role view is what prices a
    mixed-tier config.
    """
    from autonomous_agent.activity import usage_by_role, usage_by_role_family, usage_totals

    ledger: dict[str, Any] = {}
    for n, usage in enumerate(_PEERS, 1):
        _record_peer(ledger, role_label("developer", f"S{n}"), usage)

    assert usage_totals(ledger) == {
        "inputTokens": 15000,
        "outputTokens": 1500,
        "cacheReadInputTokens": 150000,
    }
    assert usage_by_role_family(ledger) == {
        "developer": {
            "inputTokens": 15000,
            "outputTokens": 1500,
            "cacheReadInputTokens": 150000,
        }
    }
    assert sorted(usage_by_role(ledger)) == [
        f"developer[S{n}]" for n in range(1, 6)
    ], "and the raw reader keeps the per-story split, which is the point of labelling at all"


def test_the_order_the_peers_finish_in_changes_nothing() -> None:
    """Under a shared name, reversing the order records 1,000 instead of 5,000 —
    an arbitrary figure rather than a low one. Under labels the sum is order-independent, which is the
    property that makes it a measurement."""
    from autonomous_agent.activity import usage_by_role_family, usage_totals

    forwards: dict[str, Any] = {}
    backwards: dict[str, Any] = {}
    for n, usage in enumerate(_PEERS, 1):
        _record_peer(forwards, role_label("developer", f"S{n}"), usage)
    for n, usage in reversed(list(enumerate(_PEERS, 1))):
        _record_peer(backwards, role_label("developer", f"S{n}"), usage)

    assert usage_totals(forwards) == usage_totals(backwards)
    assert usage_by_role_family(forwards) == usage_by_role_family(backwards)


def test_the_family_view_leaves_every_other_role_alone() -> None:
    """The fold merges one role's instances and leaves the other roles apart."""
    from autonomous_agent.activity import usage_by_role_family

    ledger: dict[str, Any] = {}
    _record_peer(ledger, "business", {"inputTokens": 7})
    _record_peer(ledger, "architect_design", {"inputTokens": 11})
    _record_peer(ledger, role_label("developer", "S1"), {"inputTokens": 100})
    _record_peer(ledger, role_label("developer", "S2"), {"inputTokens": 200})

    assert usage_by_role_family(ledger) == {
        "business": {"inputTokens": 7},
        "architect_design": {"inputTokens": 11},
        "developer": {"inputTokens": 300},
    }


def test_the_folded_readers_report_nothing_measured_as_empty_too() -> None:
    """`{}` must stay distinguishable from "all zero" through the fold as well, or the fold reports a
    structural zero as a measurement."""
    from autonomous_agent.activity import (
        context_by_role,
        context_by_role_family,
        usage_by_role_family,
    )

    assert usage_by_role_family({}) == {}
    assert context_by_role({}) == {}
    assert context_by_role_family({}) == {}
    assert usage_by_role_family({USAGE_KEY: "not a dict"}) == {}  # type: ignore[arg-type]
    assert context_by_role_family({CONTEXT_KEY: "not a dict"}) == {}  # type: ignore[arg-type]
    assert usage_by_role_family({USAGE_KEY: {"developer[S1]": {"inputTokens": 0}}}) == {
        "developer": {"inputTokens": 0}
    }, "a measured zero survives the fold as a measurement"


def test_labelled_peers_each_measure_their_own_context_and_the_peak_is_the_largest() -> None:
    """The `context_by_role` hazard, and it is the one `max()` could not save.

    `_record_context` derives a call's prompt size by differencing the running total it *stored* — so
    with peers sharing a key it subtracts one peer's cumulative counter from another's and maxes the
    unrelated deltas. The result: a peak of 11,000 against a true 55,000, and reversed, four negative
    deltas dropped and `calls` reading 1 of 5. Labels fix it structurally rather than arithmetically:
    each instance differences against its own baseline.

    The family peak is a `max` and `calls` a sum, because the question is how close a role came to
    filling its window and adding five peaks together would report a prompt that was never sent.
    """
    from autonomous_agent.activity import context_by_role, context_by_role_family

    ledger: dict[str, Any] = {}
    for n, usage in enumerate(_PEERS, 1):
        _record_peer(ledger, role_label("developer", f"S{n}"), usage)

    per_instance = context_by_role(ledger)
    assert [per_instance[f"developer[S{n}]"]["peak_tokens"] for n in range(1, 6)] == [
        11000,
        22000,
        33000,
        44000,
        55000,
    ], "each instance's own prompt size, differenced against its own baseline"
    assert context_by_role_family(ledger) == {"developer": {"peak_tokens": 55000, "calls": 5}}


def test_the_folded_context_view_states_no_last_call_because_a_family_has_none() -> None:
    """Absent rather than merged. Nothing in the ledger records which instance finished last, so a
    value under that name would be an ordering claim nothing here can support — the same reason
    `_record_context` writes no zero for a harvest that saw no new billing."""
    from autonomous_agent.activity import context_by_role, context_by_role_family

    ledger: dict[str, Any] = {}
    for n, usage in enumerate(_PEERS[:2], 1):
        _record_peer(ledger, role_label("developer", f"S{n}"), usage)

    assert "last_tokens" in context_by_role(ledger)["developer[S1]"], "per instance it is a fact"
    assert "last_tokens" not in context_by_role_family(ledger)["developer"]


def test_the_context_merge_rules_are_stated_as_data_so_a_new_key_cannot_arrive_silently() -> None:
    """A key added to `_record_context` and to neither tuple is **summed**, which is right for a count
    and wrong for anything measured against a ceiling. Deriving the check from the recorder's own
    output is what makes that a decision somebody has to take rather than a default they inherit."""
    from autonomous_agent.activity import (
        _CONTEXT_PEAK_KEYS,
        _CONTEXT_UNMERGEABLE_KEYS,
        context_by_role,
    )

    ledger: dict[str, Any] = {}
    _record_peer(ledger, "developer", _PEERS[0])
    written = set(context_by_role(ledger)["developer"])

    assert written == {"peak_tokens", "last_tokens", "calls"}
    assert written - set(_CONTEXT_PEAK_KEYS) - set(_CONTEXT_UNMERGEABLE_KEYS) == {
        "calls"
    }, "the only key this module has decided to sum"


def test_the_recount_is_indifferent_to_a_labelled_role() -> None:
    """The third consumer of `trace.jsonl`, and it needs no fold: it never reads `role`.

    These are flat totals derived with a `+`, so five instances contribute to the same five counters
    exactly as one role would. That is the difference between this function and `usage_by_role`, which
    keys on the role and therefore *did* collide — asserted rather than assumed, because "it happens
    not to read that field" is precisely the kind of property a later edit breaks.
    """
    labelled = [
        {"node": "tool", "phase": "attempt", "role": role_label("developer", "S1"), "tool": "x"},
        {
            "node": "tool",
            "phase": "result",
            "role": role_label("developer", "S1"),
            "tool": "x",
            "ok": True,
        },
        {"node": "tool", "phase": "attempt", "role": role_label("developer", "S2"), "tool": "y"},
        {
            "node": "tool",
            "phase": "result",
            "role": role_label("developer", "S2"),
            "tool": "y",
            "ok": True,
        },
        {"node": "model", "phase": "call", "role": role_label("developer", "S1")},
        {"node": "model", "phase": "call", "role": role_label("developer", "S2")},
    ]
    unlabelled = [{**event, "role": "developer"} for event in labelled]

    assert recount_events(labelled) == recount_events(unlabelled)
    assert recount_events(labelled)["tool_calls"] == 2
    assert recount_events(labelled)["turns"] == 2


def test_a_labelled_instance_gets_its_own_sequence_numbers() -> None:
    """`seq` is read back out of the role-keyed attempt counter, so peers sharing a name would share a
    sequence and a reader could not pair an attempt with its result. Under labels each instance counts
    from one, which is what makes the pairing meaningful."""
    ledger: dict[str, Any] = {}
    for role in (role_label("developer", "S1"), role_label("developer", "S2")):
        RoleActivityRecorder(role, ledger)._before_tool_call(_event("file_editor"))

    assert ledger[ACTIVITY_KEY][role_label("developer", "S1")]["tool_calls_attempted"] == 1
    assert ledger[ACTIVITY_KEY][role_label("developer", "S2")]["tool_calls_attempted"] == 1


def test_the_flat_activity_counters_need_no_fold_either() -> None:
    """`activity_totals` sums across every key it finds, and `_bump` is a real `+`, so peers under
    labels add up without a fold: that is why no `activity_by_role_family` exists."""
    ledger: dict[str, Any] = {}
    for n in range(1, 6):
        rec = RoleActivityRecorder(role_label("developer", f"S{n}"), ledger)
        rec._before_tool_call(_event("file_editor"))
        rec._after_tool_call(_event("file_editor", result={"status": "success"}))

    assert activity_totals(ledger)["tool_calls"] == 5
    assert activity_totals(ledger)["tool_calls_attempted"] == 5
    assert activity_totals(ledger)["denied_tool_calls"] == 0


# --- `context_by_role` under peers, and the order they run in. ---
#
# This key answers "how close did this role come to filling its window", and it is the one surface
# `max()` looks like it should protect and does not. `_record_context` derives a call's prompt
# size by **differencing the running total it stored**, so peers sharing a key subtract one peer's
# cumulative counter from another's and max the unrelated remainders.
#
# Labels prevent that *structurally* rather than arithmetically, which needs asserting from the
# outside: these tests drive `asyncio.gather`, where serial and concurrent runs disagree on `calls`
# (5 against 9) under a shared name.


async def _peer_async(ledger: dict[str, Any], role: str, usage: dict[str, int]) -> None:
    """One instance's recorded life with real await points, so the peers genuinely interleave.

    `asyncio.sleep(0)` between the steps rather than around them: a real `Agent` suspends inside its own
    event loop between a model call and the end of its invocation, and it is that window the ledger's
    shared keys are exposed in.
    """
    rec = RoleActivityRecorder(role, ledger)
    await asyncio.sleep(0)
    rec._after_model_call(_usage_event(dict(usage)))
    await asyncio.sleep(0)
    rec._after_invocation(_usage_event(dict(usage)))


async def _gathered(roles: list[str], order: list[dict[str, int]]) -> dict[str, Any]:
    ledger: dict[str, Any] = {}
    await asyncio.gather(*(_peer_async(ledger, r, u) for r, u in zip(roles, order, strict=True)))
    return ledger


def _labels() -> list[str]:
    return [role_label("developer", f"S{n}") for n in range(1, 6)]


#: The five peers' true prompt sizes, in the order `_PEERS` lists them: `inputTokens` plus
#: `cacheReadInputTokens`, which is what `context_tokens` sums and why 85-90% cache reads cannot be
#: dropped from it. The peak is the largest, 55,000.
_TRUE_SIZES = [11_000, 22_000, 33_000, 44_000, 55_000]


def test_peers_sharing_a_name_max_deltas_between_unrelated_counters() -> None:
    """The hazard itself, and `max()` is what makes it look safe.

    Serially, peer *n* stores its cumulative total and peer *n+1* differences against it, so every delta
    is 11,000 - the *gap between two peers*, not either one's prompt. Five gaps of 11,000 max to 11,000
    against a true peak of **55,000**, a 5x understatement, and `max()` cannot rescue a set of numbers
    none of which is a prompt size.
    """
    ledger: dict[str, Any] = {}
    for usage in _PEERS:
        _record_peer(ledger, "developer", usage)

    assert ledger[CONTEXT_KEY]["developer"]["peak_tokens"] == 11_000
    assert max(_TRUE_SIZES) == 55_000, "the premise: one of them really did send 55,000"


def test_reversing_the_peers_gives_the_right_peak_for_the_wrong_reason() -> None:
    """The reading that would have been believed, and it is the more dangerous shape of the two.

    Largest peer first, and its delta is measured against an empty baseline - so `peak_tokens` reads
    **55,000**, which is correct. Every peer after it differences *down* from a larger counter, so four
    negative deltas are dropped and `calls` reads **1 of 5**. A right answer arrived at by an instrument
    that recorded four fifths of nothing, which is why `calls` is the field that gives it away.
    """
    ledger: dict[str, Any] = {}
    for usage in reversed(_PEERS):
        _record_peer(ledger, "developer", usage)

    seen = ledger[CONTEXT_KEY]["developer"]
    assert seen["peak_tokens"] == 55_000, "right"
    assert (
        seen["calls"] == 1
    ), "and for the wrong reason - four observations were dropped as negative"


async def test_interleaving_the_peers_invents_calls_that_never_happened() -> None:
    """**The ordering under `asyncio.gather`.**

    Concurrently the interleaving splits each peer's two harvests apart, so the final harvest of peer
    *n* differences against peer *n-1*'s counter instead of its own and yields a spurious positive.
    `calls` reads **9** where five calls happened.

    Nine is the reading worth pinning rather than the peak, because **9 > 5**: an over-count cannot be
    excused as a floor the way an under-count can, so this is the one shape of the defect that could not
    have been written up as conservative.
    """
    ledger = await _gathered(["developer"] * 5, _PEERS)

    seen = ledger[CONTEXT_KEY]["developer"]
    assert seen["calls"] == 9, "five peers, nine recorded observations"
    assert seen["peak_tokens"] == 11_000, "and the peak is still 5x low"


async def test_labelled_peers_report_the_true_peak_under_asyncio_gather() -> None:
    """Labels under the gathered ordering. Each instance differences against its own
    baseline, so no interleaving can put one peer's counter under another's heading."""
    ledger = await _gathered(_labels(), _PEERS)

    assert context_by_role_family(ledger) == {"developer": {"peak_tokens": 55_000, "calls": 5}}


async def test_each_labelled_instance_records_exactly_one_call_however_it_interleaves() -> None:
    """The property underneath the family figure: five instances, five observations, one each, each of
    them that instance's own prompt size. The spurious sixth-to-ninth cannot be constructed."""
    ledger = await _gathered(_labels(), _PEERS)

    per_instance = context_by_role(ledger)
    assert [per_instance[label]["calls"] for label in _labels()] == [1, 1, 1, 1, 1]
    assert [per_instance[label]["peak_tokens"] for label in _labels()] == _TRUE_SIZES


async def test_the_labelled_reading_is_identical_serial_gathered_and_reversed() -> None:
    """The strongest form available: three orderings, one answer.

    Under a shared name these three disagree three ways — 11,000/5 serial, 11,000/9 gathered,
    55,000/1 reversed — so agreement across them is exactly what distinguishes a measurement from an
    artefact of the order the peers happened to finish in.
    """
    serial: dict[str, Any] = {}
    for label, usage in zip(_labels(), _PEERS, strict=True):
        _record_peer(serial, label, usage)
    gathered = await _gathered(_labels(), _PEERS)
    reversed_ledger = await _gathered(_labels()[::-1], _PEERS[::-1])

    expected = {"developer": {"peak_tokens": 55_000, "calls": 5}}
    assert context_by_role_family(serial) == expected
    assert context_by_role_family(gathered) == expected
    assert context_by_role_family(reversed_ledger) == expected


async def test_the_trace_is_a_second_witness_and_carries_no_negative_or_spurious_size(
    tmp_path: pathlib.Path,
) -> None:
    """Read from `trace.jsonl` rather than the ledger, because the ledger is a reduction of it.

    Both records come off the same `_record_context` call, so agreement is not independence — what this
    adds is that the *individual observations* are the five true sizes rather than five numbers that
    happen to reduce correctly. Under a shared name the same log carries nine events whose sizes are all
    11,000, and no reduction of that could recover a 55,000.
    """
    ledger = _run_ledger(tmp_path)
    await asyncio.gather(
        *(_peer_async(ledger, label, usage) for label, usage in zip(_labels(), _PEERS, strict=True))
    )

    sizes = sorted(e["context_tokens"] for e in _trace(ledger) if e["phase"] == "context")
    assert sizes == _TRUE_SIZES
    assert all(size > 0 for size in sizes), "a non-positive delta is never recorded at all"


async def test_the_usage_loss_under_a_shared_name_is_not_a_race_and_neither_is_the_fix() -> None:
    """The usage figure under concurrency.

    The shared name records **5,000** of 15,000 whether interleaved or not, and the labels record
    15,000 whether interleaved or not: order-independent, not a race.
    """
    from autonomous_agent.activity import usage_by_role_family, usage_totals

    shared = await _gathered(["developer"] * 5, _PEERS)
    labelled = await _gathered(_labels(), _PEERS)

    assert usage_totals(shared)["inputTokens"] == 5_000, "still lossy, and not because of timing"
    assert usage_by_role_family(labelled) == {
        "developer": {"inputTokens": 15_000, "outputTokens": 1_500, "cacheReadInputTokens": 150_000}
    }


async def test_two_labelled_instances_keep_their_own_call_ordinals(
    tmp_path: pathlib.Path,
) -> None:
    """The lag-resolving `call` ordinal is per instance, on the **SDK-faithful** growth shape.

    One harvest carrying a non-zero cumulative total is impossible for a real first call and makes the
    ordinal meaningless. Here each instance's `accumulated_usage` grows from zero exactly as
    `EventLoopMetrics` does, so the ordinals are the real thing — and two concurrent instances must each
    count from their own first call rather than sharing a counter.
    """
    ledger = _run_ledger(tmp_path)

    async def instance(label: str, curve: list[int], last: int) -> None:
        rec = RoleActivityRecorder(label, ledger)
        for total in curve:
            rec._after_model_call(_growing_context_event(total))
            await asyncio.sleep(0)
        rec._after_invocation(_growing_context_event(last))

    await asyncio.gather(
        instance(role_label("developer", "S1"), [0, 10_000, 35_000], 83_000),
        instance(role_label("developer", "S2"), [0, 4_000], 9_000),
    )

    def curve_of(label: str) -> list[tuple[int, int]]:
        return [
            (e["call"], e["context_tokens"])
            for e in _trace(ledger)
            if e["phase"] == "context" and e["role"] == label
        ]

    assert curve_of(role_label("developer", "S1")) == [(1, 10_000), (2, 25_000), (3, 48_000)]
    assert curve_of(role_label("developer", "S2")) == [(1, 4_000), (2, 5_000)]


async def test_the_peak_of_a_role_whose_instances_all_shrink_is_still_the_largest_of_them(
    tmp_path: pathlib.Path,
) -> None:
    """The family `max` asserted where a sum would be plausible and wrong.

    Five instances of 11,000 each spend 55,000 between them and the largest prompt any of them sent is
    11,000 — so a family figure of 55,000 here would be a prompt that was never sent, on the one number
    whose entire purpose is comparison against a fixed window. `calls` sums; the peak does not.
    """
    ledger: dict[str, Any] = {}
    for n in range(1, 6):
        _record_peer(
            ledger,
            role_label("developer", f"S{n}"),
            {"inputTokens": 1_000, "cacheReadInputTokens": 10_000},
        )

    assert context_by_role_family(ledger) == {"developer": {"peak_tokens": 11_000, "calls": 5}}


def test_recorder_writes_elapsed_s_on_tool_result_and_model_call(tmp_path: pathlib.Path) -> None:
    """`tool/result` and `model/call` carry `elapsed_s` from an injectable clock;
    the counters and `recount_events` are unaffected."""
    import json

    from autonomous_agent.activity import recount_events

    ticks = iter([10.0, 10.5, 20.0, 21.25, 30.0, 33.0])
    ledger: dict[str, Any] = {"run_dir": str(tmp_path)}
    rec = RoleActivityRecorder("developer", ledger, clock=lambda: next(ticks))
    rec._before_tool_call(_event("file_editor"))
    rec._after_tool_call(_event("file_editor"))
    rec._before_tool_call(_event("sandbox_shell"))
    rec._after_tool_call(
        _event("sandbox_shell", {"status": "error", "content": [{"text": "boom"}]})
    )
    rec._before_model_call(SimpleNamespace())
    rec._after_model_call(SimpleNamespace(stop_response=None, agent=None))
    events = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()]
    results = [e for e in events if e["node"] == "tool" and e["phase"] == "result"]
    assert [e["elapsed_s"] for e in results] == [0.5, 1.25]
    attempts = [e for e in events if e["node"] == "tool" and e["phase"] == "attempt"]
    assert all("elapsed_s" not in e for e in attempts)
    (model,) = [e for e in events if e["node"] == "model"]
    assert model["elapsed_s"] == 3.0
    assert ledger[ACTIVITY_KEY]["developer"]["tool_calls"] == 2
    assert ledger[ACTIVITY_KEY]["developer"]["model_calls"] == 1
    recount = recount_events(events)
    assert recount["turns"] == 1 and recount["tool_calls"] == 2
    # A model call with no stamped start carries no `elapsed_s` rather than a guess.
    rec2 = RoleActivityRecorder("business", {"run_dir": str(tmp_path / "b")})
    (tmp_path / "b").mkdir()
    rec2._after_model_call(SimpleNamespace(stop_response=None, agent=None))
    model2 = json.loads((tmp_path / "b" / "trace.jsonl").read_text().splitlines()[0])
    assert "elapsed_s" not in model2
