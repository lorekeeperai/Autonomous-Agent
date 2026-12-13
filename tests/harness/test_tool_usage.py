"""Tools and MCP servers used, per arm and trial.

`autonomous_agent/harness/tool_usage.py` derives `ToolUsage` from an agent arm's `stream-json` transcript and
arm X's `trace.jsonl` attempt records, and
`run_trial` writes it beside the transcript, journals it and prints one line. An observation,
never a score.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.grounding.lorekeeper import LOREKEEPER_READ_TOOLS
from autonomous_agent.harness import abx_harness
from autonomous_agent.harness.tool_usage import (
    BUILTIN,
    EXPIRED_CREDENTIALS_MARKS,
    LOREKEEPER,
    PIPELINE,
    TOOLS_RECORD,
    ToolUsage,
    expired_credential_errors,
    hook_injections,
    hooks_cell,
    mcp_server_statuses,
    server_cells,
    server_of,
    tool_log_line,
    usage_from_stream,
    usage_from_trace,
)
from tests.harness.recorded_runs import pinned_run


def _assistant(*names: str) -> str:
    blocks = [
        {"type": "tool_use", "id": f"id-{i}-{n}", "name": n, "input": {}}
        for i, n in enumerate(names)
    ]
    return json.dumps({"type": "assistant", "message": {"content": blocks, "usage": {}}})


def _init(servers: dict[str, str]) -> str:
    """The transcript's `system`/`init` event as the CLI writes it: `mcp_servers` is a list of
    `{name, status}` (`test_accounting.py` carries the same shape)."""
    return json.dumps(
        {
            "type": "system",
            "subtype": "init",
            "tools": ["Bash"],
            "mcp_servers": [{"name": n, "status": s} for n, s in servers.items()],
        }
    )


def _text() -> str:
    return json.dumps(
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "hi"}]}}
    )


def test_server_of_attributes_every_naming_convention() -> None:
    assert server_of("mcp__lorekeeper__search_code") == LOREKEEPER
    assert server_of("search_code") == LOREKEEPER, "arm X's raw Lorekeeper names"
    assert server_of("search_docs") == LOREKEEPER, "the two doc tools outside the read set"
    assert server_of("mcp__demo__search") == "demo"
    assert server_of("mcp__aws-mcp__read_documentation") == "aws-mcp"
    assert server_of("Bash") == BUILTIN and server_of("Edit") == BUILTIN
    for name in ("bash", "file_editor", "git_fetch", "sandbox_shell", "TaskPlan", "resolve_gap"):
        assert server_of(name) == PIPELINE, name


def test_a_stream_is_counted_per_tool_and_per_server() -> None:
    lines = [
        json.dumps(
            {"type": "system", "subtype": "init", "tools": ["Bash", "mcp__lorekeeper__search_code"]}
        ),
        _assistant("mcp__lorekeeper__search_code", "Bash"),
        _text(),
        _assistant("Edit", "mcp__demo__search", "Bash"),
        json.dumps({"type": "result", "num_turns": 3}),
    ]
    usage = usage_from_stream(lines, other_servers=("demo",))
    assert usage.by_tool == {
        "mcp__lorekeeper__search_code": 1,
        "Bash": 2,
        "Edit": 1,
        "mcp__demo__search": 1,
    }
    assert usage.by_server == {
        LOREKEEPER: {"mcp__lorekeeper__search_code": 1},
        BUILTIN: {"Bash": 2, "Edit": 1},
        "demo": {"mcp__demo__search": 1},
    }
    assert usage.first_calls == [
        "mcp__lorekeeper__search_code",
        "Bash",
        "Edit",
        "mcp__demo__search",
        "Bash",
    ]
    assert usage.total() == 5
    assert usage.server_totals() == {LOREKEEPER: 1, BUILTIN: 3, "demo": 1}
    assert usage.lorekeeper_first is True
    assert usage.by_role is None


def test_lorekeeper_first_is_true_false_or_unobservable() -> None:
    assert (
        usage_from_stream(
            [_assistant("mcp__lorekeeper__list_repositories", "Bash")]
        ).lorekeeper_first
        is True
    )
    assert (
        usage_from_stream([_assistant("Bash", "mcp__lorekeeper__search_code")]).lorekeeper_first
        is False
    )
    assert usage_from_stream([_text()]).lorekeeper_first is None, "no tool call at all"
    denied = usage_from_stream([_assistant("Bash", "Edit")], lorekeeper_denied=True)
    assert denied.lorekeeper_first is None, "arm A cannot be first or last: it has no Lorekeeper"
    assert denied.lorekeeper_denied is True
    # A granted server that was never called still appears, at zero, so the table can say so.
    granted = usage_from_stream([_assistant("Bash")], other_servers=("demo",))
    assert granted.by_server["demo"] == {} and granted.server_totals()["demo"] == 0


def _attempt(role: str, seq: int, tool: str) -> dict[str, Any]:
    return {"node": "tool", "phase": "attempt", "role": role, "seq": seq, "tool": tool, "args": {}}


def _result(role: str, seq: int, tool: str) -> dict[str, Any]:
    return {"node": "tool", "phase": "result", "role": role, "seq": seq, "tool": tool, "ok": True}


def test_a_trace_is_counted_per_tool_per_server_and_per_role() -> None:
    events = [
        _attempt("business", 1, "list_repositories"),
        _result("business", 1, "list_repositories"),
        _attempt("business", 2, "search_docs"),
        {"node": "model", "phase": "call", "role": "business"},
        _attempt("developer", 1, "bash"),
        _attempt("developer", 2, "search_code"),
        _attempt("developer", 3, "mcp__demo__search"),
        _attempt("developer", 4, "TaskPlan"),
        _result("developer", 4, "TaskPlan"),
    ]
    usage = usage_from_trace(
        events, lorekeeper_tools=LOREKEEPER_READ_TOOLS, other_servers=("demo",)
    )
    assert usage.total() == 6, "one per attempt record; results and model calls are not calls"
    assert usage.by_tool == {
        "list_repositories": 1,
        "search_docs": 1,
        "bash": 1,
        "search_code": 1,
        "mcp__demo__search": 1,
        "TaskPlan": 1,
    }
    assert usage.server_totals() == {LOREKEEPER: 3, "demo": 1, PIPELINE: 2}
    assert usage.by_role is not None and set(usage.by_role) == {"business", "developer"}
    assert usage.by_role["business"].lorekeeper_first is True
    assert usage.by_role["developer"].lorekeeper_first is False, "its first call was bash"
    assert usage.lorekeeper_first is False, "every role's first call must be Lorekeeper's"
    only_first = usage_from_trace(events[:4], lorekeeper_tools=LOREKEEPER_READ_TOOLS)
    assert only_first.lorekeeper_first is True
    assert usage_from_trace([], lorekeeper_tools=LOREKEEPER_READ_TOOLS).lorekeeper_first is None


def test_the_record_round_trips_and_old_rows_have_none() -> None:
    usage = usage_from_trace(
        [_attempt("business", 1, "search_code"), _attempt("developer", 1, "bash")],
        lorekeeper_tools=LOREKEEPER_READ_TOOLS,
    )
    payload = usage.as_dict()
    assert json.loads(json.dumps(payload)) == payload, "JSON-clean"
    back = ToolUsage.from_dict(payload)
    assert back == usage
    assert back.by_role is not None and back.by_role["developer"].by_tool == {"bash": 1}
    row = abx_harness.Trial(task_id="t", arm="b", trial=1, status="ok")
    assert row.tool_usage == {}
    assert "tool_usage" in row.as_dict()
    old = {k: v for k, v in row.as_dict().items() if k != "tool_usage"}
    assert abx_harness.Trial.from_dict(old).tool_usage == {}, "a row from before the field"


def test_the_log_line_never_raises() -> None:
    usage = usage_from_stream([_assistant("Bash", "Bash", "mcp__lorekeeper__search_code")])
    line = tool_log_line("t", "b", 1, usage)
    assert line.startswith("[t] arm b trial 1: tools Bash×2, mcp__lorekeeper__search_code×1")
    assert "servers" in line and "lorekeeper×1" in line and "builtin×2" in line
    assert line.endswith("lorekeeper-first: no")
    denied = usage_from_stream([_assistant("Bash")], lorekeeper_denied=True)
    assert tool_log_line("t", "a", 1, denied).endswith("lorekeeper-first: n/a (not granted)")
    assert "lorekeeper: not granted" in tool_log_line("t", "a", 1, denied)
    broken = tool_log_line("t", "b", 1, object())  # type: ignore[arg-type]
    assert broken.startswith("[t] arm b trial 1: tool usage unavailable")


def test_run_trial_writes_the_record_and_prints_the_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from autonomous_agent.harness.accounting import Metrics
    from autonomous_agent.harness.task import Task
    from tests.harness.launch_support import SAMPLE_CORPUS

    monkeypatch.setattr(
        abx_harness, "other_mcp_servers", lambda project=None: {"demo": {"command": "x"}}
    )
    monkeypatch.setattr(abx_harness, "write_other_mcp_config", lambda path, project=None: path)
    monkeypatch.setattr(abx_harness, "write_mcp_config", lambda path: path)

    def fake_agent(
        task: Any,
        worktree: Path,
        stream: Path,
        mcp_config: Any,
        model: Any,
        timeout: Any,
        **kw: Any,
    ) -> Any:
        stream.write_text(
            "\n".join(
                [
                    _init({"lorekeeper": "connected", "demo": "connected"}),
                    _assistant("Bash", "mcp__lorekeeper__search_code"),
                    _assistant("Edit"),
                ]
            ),
            encoding="utf-8",
        )
        return Metrics(tool_calls=3), "ok", ""

    monkeypatch.setattr(abx_harness, "run_agent_arm", fake_agent)
    # The mono dispatcher clones (`make_clone`/`remove_clone`).
    monkeypatch.setattr(
        abx_harness,
        "make_clone",
        lambda root, dest, sha, overlay=None: dest.mkdir(parents=True) or dest,
    )
    monkeypatch.setattr(abx_harness, "remove_clone", lambda dest: None)
    monkeypatch.setattr(abx_harness, "capture_diff", lambda *a, **k: "")
    monkeypatch.setattr(abx_harness, "touched_services", lambda *a, **k: [])
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    task = Task(id="t", title="t", prompt="p", hypothesis="h")
    trial = abx_harness.run_trial(
        task,
        "b",
        1,
        run_dir,
        SAMPLE_CORPUS,
        tmp_path / "corpus",
        abx_harness.Gate(enabled=False),
        None,
        1,
        artifacts_dir=tmp_path / "art",
    )
    record = run_dir / TOOLS_RECORD.format(arm="b", trial=1)
    assert record.exists() and trial.artifacts["tools"] == record.name
    payload = json.loads(record.read_text(encoding="utf-8"))
    assert payload == trial.tool_usage
    assert payload["by_tool"] == {"Bash": 1, "mcp__lorekeeper__search_code": 1, "Edit": 1}
    assert payload["lorekeeper_first"] is False
    # The record carries what the CLI reported of every server.
    assert payload["server_status"] == {"lorekeeper": "connected", "demo": "connected"}
    err = capsys.readouterr().err
    assert "[t] arm b trial 1: mcp servers granted: lorekeeper, demo; not granted: none" in err
    assert "[t] arm b trial 1: tools Bash×1" in err and "lorekeeper-first: no" in err


def test_the_recorded_run_reconciles_with_its_journal() -> None:
    """A pinned read: a recorded smoke test's arm-X trace totals exactly the journal's
    `tool_calls`, so the per-name count is the same measurement the audit already recounts."""
    run = pinned_run("smoketest-rewards-programme-v1-17092026T1611")
    trace = run.artifact("aa-runs/rewards-programme-v1-x-1/trace.jsonl")
    events = [json.loads(ln) for ln in trace.read_text(encoding="utf-8").splitlines() if ln.strip()]
    usage = usage_from_trace(events, lorekeeper_tools=LOREKEEPER_READ_TOOLS)
    rows = [
        json.loads(ln)
        for ln in run.artifact("trials.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    x = next(r for r in rows if r["arm"] == "x")
    assert usage.total() == x["metrics"]["tool_calls"] == 263
    assert usage.server_totals()[LOREKEEPER] == 50 and usage.by_tool["bash"] == 156
    assert usage.lorekeeper_first is not None


def test_a_not_granted_server_is_reported_as_not_granted_never_denied() -> None:
    """An arm that is not *given* Lorekeeper never calls it - nothing is
    refused, so the line must not say *denied* beside a zero. That word is reserved for a call the
    CLI refused (`Metrics.denied_tool_calls`): a `Write` permission refusal is not a Lorekeeper
    attempt."""
    usage = usage_from_stream(
        [_assistant("Bash", "Edit")], other_servers=("demo",), lorekeeper_denied=True
    )
    line = tool_log_line("t", "a", 1, usage)
    assert "lorekeeper: not granted" in line
    assert line.endswith("lorekeeper-first: n/a (not granted)")
    assert "demo×0" in line, "a granted-and-unused server keeps its zero"
    assert "denied" not in line
    # An attempted Lorekeeper call under the deny rule *is* a refusal, and is named as one.
    attempted = usage_from_stream(
        [_assistant("mcp__lorekeeper__search_code", "Bash")], lorekeeper_denied=True
    )
    assert "lorekeeper×1 (refused: not granted)" in tool_log_line("t", "a", 1, attempted)


def test_the_granted_line_says_not_granted() -> None:
    a = abx_harness.granted_line("t", "a", 1, ["aws-mcp"])
    assert a.endswith("mcp servers granted: aws-mcp; not granted: lorekeeper")
    assert "denied" not in a
    b = abx_harness.granted_line("t", "b", 1, ["aws-mcp"])
    assert b.endswith("mcp servers granted: lorekeeper, aws-mcp; not granted: none")


def _hook(name: str = "SessionStart:startup") -> str:
    """A `hook_response` event as the CLI writes it."""
    return json.dumps(
        {
            "type": "system",
            "subtype": "hook_response",
            "hook_name": name,
            "hook_event": name.split(":")[0],
            "output": "=== REMEMBER === History in .remember/: now.md (buffer) ...",
        }
    )


def test_hook_injections_counts_only_hook_response_events() -> None:
    """The count is of the operator's hooks speaking into the arm's context - `hook_response`
    events - and nothing else that shares the `system` type (`permission_denied` is a refusal, not
    an injection). Blank and non-JSON lines are skipped as everywhere in this module."""
    lines = [
        _hook(),
        _hook("UserPromptSubmit"),
        json.dumps({"type": "system", "subtype": "permission_denied", "tool_name": "Write"}),
        _assistant("Bash"),
        "",
        "not json",
    ]
    assert hook_injections(lines) == 2
    assert hook_injections([]) == 0


def test_usage_carries_hook_injections_and_the_line_says_so() -> None:
    usage = usage_from_stream([_hook(), _hook(), _assistant("Bash")])
    assert usage.hook_injections == 2
    line = tool_log_line("t", "b", 1, usage)
    assert "; hooks: 2 injected; lorekeeper-first:" in line
    clean = usage_from_stream([_assistant("Bash")])
    assert clean.hook_injections == 0
    assert "; hooks: none; lorekeeper-first:" in tool_log_line("t", "b", 1, clean)
    assert ToolUsage.from_dict(usage.as_dict()).hook_injections == 2
    legacy = {k: v for k, v in usage.as_dict().items() if k != "hook_injections"}
    before = ToolUsage.from_dict(legacy)
    assert before.hook_injections is None, "a record from before the field claims nothing"
    assert hooks_cell(before) == "not recorded", "the 18092026T1201 arms *were* injected"
    # Arm X runs in-process: no CLI, no hook, a structural zero rather than an unknown.
    assert usage_from_trace([], lorekeeper_tools=frozenset()).hook_injections == 0


# --- the init event's server statuses, recorded and shown, never a verdict here ---------------------


def test_server_statuses_are_read_from_the_init_event_and_round_trip() -> None:
    """`mcp_server_statuses` reads the transcript's `system`/`init` event (`name` -> `status`);
    `usage_from_stream` records it as `server_status` and the record round-trips it. A stream with no
    init event measures `{}` - *no server reported* - while a record without the field reads `None`
    and claims nothing, as does arm X's trace-derived record (no transcript to read)."""
    lines = [
        _init({"lorekeeper": "failed", "aws-mcp": "connected"}),
        _assistant("Bash"),
        json.dumps({"type": "result", "num_turns": 1}),
    ]
    assert mcp_server_statuses(lines) == {"lorekeeper": "failed", "aws-mcp": "connected"}
    assert mcp_server_statuses([_assistant("Bash")]) == {}
    assert mcp_server_statuses([]) == {}
    assert mcp_server_statuses(["not json", "", _hook()]) == {}, "only the init event counts"
    # A later init (a resumed session) updates an earlier one.
    twice = [_init({"lorekeeper": "pending"}), _init({"lorekeeper": "connected"})]
    assert mcp_server_statuses(twice) == {"lorekeeper": "connected"}

    usage = usage_from_stream(lines)
    assert usage.server_status == {"lorekeeper": "failed", "aws-mcp": "connected"}
    assert usage.by_tool == {"Bash": 1}, "the init event is not a tool call"
    assert usage_from_stream([_assistant("Bash")]).server_status == {}, "measured: none reported"
    payload = usage.as_dict()
    assert payload["server_status"] == {"lorekeeper": "failed", "aws-mcp": "connected"}
    assert json.loads(json.dumps(payload)) == payload, "JSON-clean"
    assert ToolUsage.from_dict(payload) == usage
    assert ToolUsage.from_dict(payload).server_status == usage.server_status
    legacy = {k: v for k, v in payload.items() if k != "server_status"}
    assert ToolUsage.from_dict(legacy).server_status is None, "a record from before the field"
    assert ToolUsage.from_dict({**payload, "server_status": None}).server_status is None
    assert usage_from_trace([], lorekeeper_tools=frozenset()).server_status is None, "arm X"
    assert ToolUsage().server_status is None


def test_server_cells_name_a_server_that_did_not_connect() -> None:
    """`lorekeeper×0 (failed)` - the status beside the count whenever it is present and not
    `connected`; a connected server and a record without the field print the plain cell; the arm that
    holds no Lorekeeper keeps its *not granted* wording. `tool_log_line` carries the same cells."""
    failed = usage_from_stream(
        [
            _init({"lorekeeper": "failed", "demo": "connected"}),
            _assistant("Bash", "mcp__demo__search"),
        ],
        other_servers=("demo",),
    )
    assert server_cells(failed) == ["lorekeeper×0 (failed)", "demo×1", "builtin×1"]
    line = tool_log_line("t", "b", 1, failed)
    assert "servers lorekeeper×0 (failed), demo×1, builtin×1;" in line
    connected = usage_from_stream(
        [_init({"lorekeeper": "connected"}), _assistant("mcp__lorekeeper__search_code")]
    )
    assert server_cells(connected) == ["lorekeeper×1"]
    pending = usage_from_stream([_init({"lorekeeper": "pending"}), _assistant("Bash")])
    assert server_cells(pending) == ["lorekeeper×0 (pending)", "builtin×1"]
    # A record without the field: the plain cell, no claimed status.
    old = ToolUsage.from_dict({k: v for k, v in failed.as_dict().items() if k != "server_status"})
    assert server_cells(old) == ["lorekeeper×0", "demo×1", "builtin×1"]
    # Arm A: Lorekeeper is not granted, so it has no status; another server's status still shows.
    arm_a = usage_from_stream(
        [_init({"aws-mcp": "failed"}), _assistant("Bash")],
        other_servers=("aws-mcp",),
        lorekeeper_denied=True,
    )
    assert server_cells(arm_a) == ["aws-mcp×0 (failed)", "builtin×1", "lorekeeper: not granted"]
    assert "denied" not in tool_log_line("t", "a", 1, arm_a)


# --- the CLI's own expired-token events, counted; the model's words never --------------------------

#: The two shapes an arm writes when its frozen session
#: expires: the CLI's synthetic assistant event per refused Bedrock call, and the final
#: `result` it exits on (`is_error: true`).
EXPIRED_403 = "The security token included in the request is expired"
EXPIRED_RESULT_TEXT = (
    "AWS authentication failed · refresh your AWS credentials (SSO sign-in, access keys, API key "
    "or proxy token) and retry"
)


def _synthetic(text: str = f"API Error: 403 {EXPIRED_403}") -> str:
    """The CLI speaking as an assistant: `message.model` is `<synthetic>`, not a model id."""
    return json.dumps(
        {
            "type": "assistant",
            "message": {
                "model": "<synthetic>",
                "role": "assistant",
                "content": [{"type": "text", "text": text}],
            },
        }
    )


def _prose(text: str) -> str:
    """The model's own text, under its model id."""
    return json.dumps(
        {
            "type": "assistant",
            "message": {
                "model": "us.anthropic.claude-fable-5-1",
                "role": "assistant",
                "content": [{"type": "text", "text": text}],
            },
        }
    )


def _final(text: str, *, is_error: bool) -> str:
    return json.dumps(
        {
            "type": "result",
            "subtype": "success",
            "is_error": is_error,
            "result": text,
            "num_turns": 303,
            "total_cost_usd": 17.97,
            "duration_ms": 2011782,
        }
    )


def _tool_result(text: str) -> str:
    return json.dumps(
        {
            "type": "user",
            "message": {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "id-0-Bash", "content": text}],
            },
        }
    )


def test_expired_credential_errors_count_the_clis_own_events_only() -> None:
    """`expired_credential_errors` counts the CLI's own events - a synthetic assistant carrying
    the 403 mark, a `result` with `is_error` true whose text carries a mark - and nothing the model
    or a tool said: the two shapes read 2; the model quoting the phrase in prose reads 0, so does
    a `tool_result` quoting it (a `curl` against Bedrock, say), so does an `is_error` result that
    carries no mark, and so does a result carrying the mark without `is_error`."""
    assert EXPIRED_CREDENTIALS_MARKS == (
        "security token included in the request is expired",
        "AWS authentication failed",
    )
    t2041 = [
        _init({"lorekeeper": "connected"}),
        _assistant("Bash"),
        _synthetic(),
        _final(EXPIRED_RESULT_TEXT, is_error=True),
    ]
    assert expired_credential_errors(t2041) == 2
    assert (
        expired_credential_errors(
            [_synthetic()] * 10 + [_final(EXPIRED_RESULT_TEXT, is_error=True)]
        )
        == 11
    ), "arm B's ten retries over ~2.5 minutes, then the exit: every one is the CLI's"

    assert expired_credential_errors([_prose(f"Bedrock said: 403 {EXPIRED_403}. Retrying.")]) == 0
    assert expired_credential_errors([_prose(EXPIRED_RESULT_TEXT)]) == 0
    assert expired_credential_errors([_tool_result(f"<html>403 {EXPIRED_403}</html>")]) == 0
    assert expired_credential_errors([_tool_result(EXPIRED_RESULT_TEXT)]) == 0
    assert expired_credential_errors([_final("Reached max turns (303)", is_error=True)]) == 0
    assert expired_credential_errors([_final(EXPIRED_RESULT_TEXT, is_error=False)]) == 0
    assert expired_credential_errors([_synthetic("Reached max turns (303)")]) == 0
    assert expired_credential_errors([_synthetic(EXPIRED_RESULT_TEXT)]) == 1, "the CLI's, marked"
    assert expired_credential_errors([]) == 0
    assert expired_credential_errors(["not json", "", _hook(), _text()]) == 0
    # Reading is not judging: the count enters no `ToolUsage` field and no score.
    assert "expired" not in usage_from_stream(t2041).as_dict()
