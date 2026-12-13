"""Three record facts.

(a) A hard guard's refusal - a role container's or a hosted session's - leaves a
    `guardrail`/`refused` event.
(b) The refusal of a file-editor view of a file under a temporary directory, and of a clone into
    a temporary directory, names what works.
(c) The store server's connection-pool warning is the store's: its S3 pool holds 10 connections
    and each tool runs on its own thread. The server's stderr passes through a filter that prints
    the first and counts the rest into one summary line, which the dump reads.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel

from autonomous_agent import processes
from autonomous_agent.config import Settings
from autonomous_agent.grounding import lorekeeper, server_stderr
from autonomous_agent.guardrails.hooks import Guardrail, GuardrailViolation, clone_violation
from autonomous_agent.harness import flow_facts
from autonomous_agent.ledger import new_run, read_trace
from tests.unit.test_roles import Built, _build, _guardrail_of


class Answer(BaseModel):
    text: str = ""


class Other(BaseModel):
    text: str = ""


def _ledger(tmp_path: Path) -> Any:
    return new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path / "runs")}), "r1"
    )


def _event(tool: str, arguments: dict[str, Any]) -> MagicMock:
    event = MagicMock()
    event.tool_use = {"name": tool, "input": arguments}
    event.cancel_tool = None
    return event


def _refused(ledger: Any) -> list[dict[str, Any]]:
    return [
        e for e in read_trace(ledger) if e.get("node") == "guardrail" and e["phase"] == "refused"
    ]


# -- (a) a hard refusal leaves an event --------------------------------------------------------------


def test_a_hard_refused_output_tool_leaves_a_refusal_event(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    guard = Guardrail(
        role="architect",
        allowed_tools={"file_editor"},
        workspace=tmp_path,
        output_model=Answer,
        ledger=ledger,
    )

    with pytest.raises(GuardrailViolation):
        guard._before_tool_call(_event("Other", {"text": "x"}))

    (event,) = _refused(ledger)
    assert event["tool"] == "Other"
    assert event["hard"] is True
    assert event["cause"] == "GuardrailViolation"
    assert (event["count"], event["of"]) == (1, None)


def test_a_hard_path_refusal_leaves_one_too_and_a_permitted_call_none(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    guard = Guardrail(
        role="architect", allowed_tools={"file_editor"}, workspace=tmp_path, ledger=ledger
    )
    guard._before_tool_call(_event("file_editor", {"command": "view", "path": "a.txt"}))
    assert _refused(ledger) == []
    with pytest.raises(GuardrailViolation):
        guard._before_tool_call(_event("file_editor", {"command": "view", "path": "/etc/hosts"}))
    (event,) = _refused(ledger)
    assert (event["tool"], event["path"], event["hard"]) == ("file_editor", "/etc/hosts", True)


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Built:
    return _build(tmp_path_factory.mktemp("aa899"), implement_code=True)


def test_the_real_design_roles_guard_writes_the_event(built: Built) -> None:
    """Through the real role construction: the design role's own guard, made hard as a role
    container's is, refuses a tool it does not hold and the run's trace says so."""
    guard = _guardrail_of(built.roles.architect_design)
    before = len(_refused(built.ledger))
    soft, guard.soft = guard.soft, False
    try:
        with pytest.raises(GuardrailViolation):
            guard._before_tool_call(_event("NoSuchAnswer", {"text": "x"}))
    finally:
        guard.soft = soft
    events = _refused(built.ledger)
    assert len(events) == before + 1
    assert (events[-1]["tool"], events[-1]["hard"]) == ("NoSuchAnswer", True)


# -- (b) the answers name what works ---------------------------------------------------------------


def _soft(tmp_path: Path, tools: set[str]) -> Guardrail:
    return Guardrail(role="architect", allowed_tools=tools, workspace=tmp_path, soft=True)


def test_a_temporary_file_refused_to_the_editor_names_the_shell(tmp_path: Path) -> None:
    guard = _soft(tmp_path, {"file_editor", "bash"})
    event = _event("file_editor", {"command": "view", "path": "/tmp/o1.txt"})

    guard._before_tool_call(event)

    answer = event.cancel_tool
    assert answer.startswith(f"path '/tmp/o1.txt' resolves outside the run workspace {tmp_path}")
    assert "`bash`" in answer and "`cat /tmp/o1.txt`" in answer
    assert "under the workspace" in answer


def test_without_a_shell_the_answer_names_the_workspace_only(tmp_path: Path) -> None:
    guard = _soft(tmp_path, {"file_editor"})
    event = _event("file_editor", {"command": "create", "path": "/var/tmp/x.md", "file_text": ""})
    guard._before_tool_call(event)
    assert "under the workspace" in event.cancel_tool
    assert "cat " not in event.cancel_tool


def test_any_other_outside_path_keeps_its_words(tmp_path: Path) -> None:
    guard = _soft(tmp_path, {"file_editor", "bash"})
    event = _event("file_editor", {"command": "view", "path": "/etc/hosts"})
    guard._before_tool_call(event)
    assert event.cancel_tool == (f"path '/etc/hosts' resolves outside the run workspace {tmp_path}")


def test_a_clone_into_a_temporary_directory_is_told_where_the_repository_is() -> None:
    why = clone_violation(
        "git clone -q /srv/estate/part-a.git /tmp/S-1/part-a",
        estate_source="/srv/estate",
        cwd="/workspace",
    )
    assert why is not None
    assert "`git clone /srv/estate/part-a.git scratch/part-a`" in why
    assert "when `scratch/part-a` exists it is that repository: read it there" in why
    # Another wrong destination keeps the plain message.
    other = clone_violation(
        "git clone /srv/estate/part-a.git part-a", estate_source="/srv/estate", cwd="/workspace"
    )
    assert other is not None and "read it there" not in other


# -- (c) the store server's repeated warning ---------------------------------------------------------

POOL_LINE = (
    "WARNING urllib3.connectionpool: Connection pool is full, discarding connection: "
    "store.example. Connection pool size: 10\n"
)


def test_the_first_warning_is_printed_and_the_rest_are_counted() -> None:
    out = io.StringIO()
    counter = server_stderr.RepeatCounter(out)
    counter.feed("INFO store: loaded\n")
    for _ in range(5):
        counter.feed(POOL_LINE)
    counter.feed("WARNING store: something else\n")
    counter.close()

    lines = out.getvalue().splitlines()
    assert lines[:3] == ["INFO store: loaded", POOL_LINE.strip(), "WARNING store: something else"]
    assert lines[3] == server_stderr.summary_line(5)
    assert sum(server_stderr.REPEATED_TEXT in line for line in lines) == 1


def test_no_summary_without_a_repeat() -> None:
    out = io.StringIO()
    counter = server_stderr.RepeatCounter(out)
    counter.feed(POOL_LINE)
    counter.feed("INFO x\n")
    counter.close()
    assert out.getvalue() == POOL_LINE + "INFO x\n"


def test_a_real_process_writes_through_the_filter() -> None:
    """A subprocess's stderr through the pipe the client hands the store server."""
    out = io.StringIO()
    script = (
        "import sys\n"
        "for i in range(40):\n"
        f"    sys.stderr.write({POOL_LINE!r})\n"
        "sys.stderr.write('INFO done\\n')\n"
    )
    with server_stderr.filtered_stderr(out) as errlog:
        processes.run([sys.executable, "-c", script], stderr=errlog, check=True)
    lines = out.getvalue().splitlines()
    assert lines == [POOL_LINE.strip(), "INFO done", server_stderr.summary_line(40)]


def test_the_store_client_spawns_its_server_behind_the_filter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, Any] = {}

    @contextlib.asynccontextmanager
    async def fake_stdio_client(params: Any, errlog: Any = sys.stderr) -> Any:
        seen["errlog"] = errlog
        script = f"import sys\nfor i in range(3):\n    sys.stderr.write({POOL_LINE!r})\n"
        processes.run([sys.executable, "-c", script], stderr=errlog, check=True)
        yield ("read", "write")

    monkeypatch.setattr(lorekeeper, "stdio_client", fake_stdio_client)
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x"})

    async def use() -> Any:
        async with lorekeeper.server_transport(settings) as streams:
            return streams

    assert asyncio.run(use()) == ("read", "write")
    assert seen["errlog"] is not sys.stderr
    err = capsys.readouterr().err
    assert err.count(server_stderr.REPEATED_TEXT) == 1
    assert server_stderr.summary_line(3) in err


def test_the_dump_counts_the_summary(tmp_path: Path) -> None:
    """`run.harness_log.connection_pool_full` is the warnings, printed or counted."""
    (tmp_path / flow_facts.HARNESS_LOG).write_text(
        POOL_LINE
        + server_stderr.summary_line(142)
        + "\n"
        + POOL_LINE
        + "INFO between\n"
        + server_stderr.summary_line(18)
        + "\n"
        + POOL_LINE,
        encoding="utf-8",
    )
    counts = flow_facts.harness_log_counts(tmp_path)
    assert counts["connection_pool_full"] == 142 + 18 + 1
    assert flow_facts.POOL_SUMMARY_TEXT == server_stderr.SUMMARY_TEXT
