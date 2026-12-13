"""One withdrawn-tool record per run.

Every session of a run has its own run directory and reaches one shared directory. The record of
tool failures is a page in that shared directory: read before a listed tool's call, updated after
its failure, merged so that a count never goes down and a withdrawal is never lost. A session that
cannot reach the shared directory keeps a record of its own and says so once.
"""

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.config import Settings
from autonomous_agent.guardrails import tool_breaker
from autonomous_agent.guardrails.tool_breaker import (
    PHASE_UNSHARED,
    RECORD_FILE,
    ToolBreaker,
    ToolBreakerRecord,
    signature_of,
    withdrawn_sentence,
    withdrawn_tools,
)
from autonomous_agent.ledger import new_run, read_trace

TOOL = "blast_radius_of"
ERROR = "AccessDenied: request 4821 of session 9f3c2a1b7d4e was refused"
SIGNATURE = signature_of(ERROR)


def _session(tmp_path: Path, name: str, shared: Path | None, **extra: Any) -> dict[str, Any]:
    """A session's ledger: a run directory of its own and the shared root it was given."""
    run_dir = tmp_path / "agents" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    ledger: dict[str, Any] = {"run_id": "r1", "run_dir": str(run_dir), **extra}
    if shared is not None:
        ledger["shared"] = str(shared)
    return ledger


def _shared(tmp_path: Path) -> Path:
    root = tmp_path / "shared"
    root.mkdir()
    return root


def _before(name: str = TOOL) -> Any:
    return SimpleNamespace(
        tool_use={"name": name, "toolUseId": "t1", "input": {}}, cancel_tool=None
    )


def _after(text: str = ERROR, name: str = TOOL) -> Any:
    return SimpleNamespace(
        tool_use={"name": name, "toolUseId": "t1", "input": {}},
        result={"toolUseId": "t1", "status": "error", "content": [{"text": text}]},
        cancel_message=None,
    )


def _breaker(ledger: Any, role: str, limit: int = 2) -> ToolBreaker:
    return ToolBreaker(role, ledger, limit=limit, record=ToolBreakerRecord(ledger))


def _refused(breaker: ToolBreaker) -> Any:
    event = _before()
    breaker._before_tool_call(event)
    return event.cancel_tool


def _events(ledger: Any, phase: str) -> list[dict[str, Any]]:
    return [event for event in read_trace(ledger) if event.get("phase") == phase]


def _page(root: Path) -> dict[str, Any]:
    return json.loads((root / RECORD_FILE).read_text(encoding="utf-8"))


def test_the_record_is_one_page_in_the_shared_directory(tmp_path: Path) -> None:
    root = _shared(tmp_path)
    one = _session(tmp_path, "role-architect-1", root)
    _breaker(one, "architect_design", limit=3)._after_tool_call(_after())
    assert _page(root) == {"failures": {TOOL: {SIGNATURE: 1}}, "withdrawn": {}}
    # The only file a model's listing of the shared directory gains is the page.
    listed = [
        path.name
        for path in root.rglob("*")
        if not (path.name.startswith(".") and path.name.endswith(".tmp"))
    ]
    assert listed == [RECORD_FILE]


def test_two_sessions_with_different_run_directories_see_each_others_failures(
    tmp_path: Path,
) -> None:
    root = _shared(tmp_path)
    one = _session(tmp_path, "role-architect-1", root)
    two = _session(tmp_path, "child-S-1-1", root)
    first = _breaker(one, "architect_design")
    second = _breaker(two, "developer[S-1]")

    first._after_tool_call(_after())
    assert _refused(first) is None and _refused(second) is None
    # The second failure of the run happens in the other session and withdraws the tool.
    second._after_tool_call(_after(ERROR.replace("4821", "77")))

    for breaker in (first, second):
        line = _refused(breaker)
        assert isinstance(line, str) and f"`{TOOL}` is withdrawn for this run" in line
    assert _page(root)["failures"][TOOL] == {SIGNATURE: 2}
    assert _page(root)["withdrawn"][TOOL]["failures"] == 2
    # One withdrawal event in the run, written by the session whose failure reached the limit.
    assert _events(one, "withdrawn") == []
    assert [event["role"] for event in _events(two, "withdrawn")] == ["developer[S-1]"]
    assert _events(one, PHASE_UNSHARED) == [] and _events(two, PHASE_UNSHARED) == []


def test_a_session_that_starts_later_reads_the_withdrawal(tmp_path: Path) -> None:
    root = _shared(tmp_path)
    one = _session(tmp_path, "role-architect-1", root)
    breaker = _breaker(one, "architect_design")
    breaker._after_tool_call(_after())
    breaker._after_tool_call(_after())

    later = _session(tmp_path, "child-S-2-1", root)
    assert withdrawn_tools(later) == [TOOL]
    assert f"`{TOOL}`" in withdrawn_sentence(later)
    assert isinstance(_refused(_breaker(later, "developer[S-2]")), str)
    # A failure of a withdrawn tool in any session is not counted again.
    _breaker(later, "developer[S-2]")._after_tool_call(_after())
    assert _page(root)["failures"][TOOL] == {SIGNATURE: 2}
    assert _events(later, "withdrawn") == []


def test_a_missing_shared_root_degrades_to_the_local_record_with_one_event(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "nowhere" / "shared"
    ledger = _session(tmp_path, "child-S-1-1", missing)
    breaker = _breaker(ledger, "developer[S-1]")
    assert _refused(breaker) is None
    breaker._after_tool_call(_after())
    breaker._after_tool_call(_after())
    assert isinstance(_refused(breaker), str)

    assert not missing.exists()
    local = json.loads((Path(ledger["run_dir"]) / RECORD_FILE).read_text(encoding="utf-8"))
    assert local["withdrawn"][TOOL]["failures"] == 2
    events = _events(ledger, PHASE_UNSHARED)
    assert len(events) == 1
    assert events[0]["node"] == "tool" and events[0]["role"] == "developer[S-1]"
    assert str(missing) in events[0]["why"]


def test_an_unreadable_shared_root_degrades_to_the_local_record_with_one_event(
    tmp_path: Path,
) -> None:
    # The shared root is a file, and the page of another root is a directory.
    not_a_directory = tmp_path / "shared-file"
    not_a_directory.write_text("x", encoding="utf-8")
    blocked = tmp_path / "shared-blocked"
    (blocked / RECORD_FILE).mkdir(parents=True)
    for name, root in (("child-S-1-1", not_a_directory), ("child-S-2-1", blocked)):
        ledger = _session(tmp_path, name, root)
        breaker = _breaker(ledger, "developer")
        assert _refused(breaker) is None
        breaker._after_tool_call(_after())
        breaker._after_tool_call(_after())
        assert isinstance(_refused(breaker), str), name
        assert TOOL in ToolBreakerRecord(ledger).withdrawn()
        events = _events(ledger, PHASE_UNSHARED)
        assert len(events) == 1 and events[0]["why"], name


def test_a_session_without_the_shared_mount_says_so_once(tmp_path: Path) -> None:
    private = tmp_path / "agents" / "researcher-1" / "shared"
    private.mkdir(parents=True)
    scoped = _session(tmp_path, "researcher-1", private, shared_scope="private")
    unnamed = _session(tmp_path, "researcher-2", None)
    for ledger in (scoped, unnamed):
        breaker = _breaker(ledger, "researcher")
        for _ in range(3):
            assert _refused(breaker) is None
        breaker._after_tool_call(_after())
        breaker._after_tool_call(_after())
        assert isinstance(_refused(breaker), str)
        assert len(_events(ledger, PHASE_UNSHARED)) == 1
    # A private directory is not the run's: nothing is written there.
    assert not (private / RECORD_FILE).exists()
    # No ledger: no run to report to, and nothing raises.
    loose = ToolBreaker("business", None, limit=1)
    loose._after_tool_call(_after())
    assert isinstance(_refused(loose), str)


def test_counts_merge_monotonically_and_a_withdrawal_is_never_lost(tmp_path: Path) -> None:
    root = _shared(tmp_path)
    one = _session(tmp_path, "role-architect-1", root)
    two = _session(tmp_path, "child-S-1-1", root)
    first = _breaker(one, "architect_design", limit=5)
    for _ in range(3):
        first._after_tool_call(_after())
    assert _page(root)["failures"][TOOL] == {SIGNATURE: 3}

    # A page published late with an older, lower count does not lower the session's count.
    (root / RECORD_FILE).write_text(
        json.dumps({"failures": {TOOL: {SIGNATURE: 1, "timeout": 2}}, "withdrawn": {}}),
        encoding="utf-8",
    )
    first._after_tool_call(_after())
    assert _page(root)["failures"][TOOL] == {SIGNATURE: 4, "timeout": 2}

    # A page with a higher count than the session's own raises the session's count.
    second = _breaker(two, "developer[S-1]", limit=5)
    second._after_tool_call(_after())
    assert _page(root)["failures"][TOOL][SIGNATURE] == 5
    assert _page(root)["withdrawn"][TOOL]["failures"] == 5
    assert len(_events(two, "withdrawn")) == 1
    assert isinstance(_refused(first), str)

    # A stale page that lost the withdrawal: the sessions that saw it still honour it, and the
    # next write of any of them puts it back.
    (root / RECORD_FILE).write_text(
        json.dumps({"failures": {TOOL: {SIGNATURE: 2}}, "withdrawn": {}}), encoding="utf-8"
    )
    assert isinstance(_refused(first), str) and isinstance(_refused(second), str)
    first._after_tool_call(_after("timeout", name=TOOL))
    assert _page(root)["withdrawn"][TOOL]["failures"] == 5
    assert _page(root)["failures"][TOOL][SIGNATURE] == 5

    # A shared root that goes away later leaves the session its merged record, and one event.
    (root / RECORD_FILE).unlink()
    for path in list(root.iterdir()):
        path.unlink()
    root.rmdir()
    assert isinstance(_refused(second), str)
    second._after_tool_call(_after("another error", name=TOOL))
    assert len(_events(two, PHASE_UNSHARED)) == 1


def test_merge_keeps_the_higher_count_and_every_withdrawal() -> None:
    entry = {"signature": "s", "failures": 2, "error": "e"}
    merged = tool_breaker.merge(
        {"failures": {"a": {"s": 2, "t": 1}}, "withdrawn": {"a": entry}},
        {"failures": {"a": {"s": 1, "u": 4}, "b": {"s": 1}}, "withdrawn": {}},
    )
    assert merged == {
        "failures": {"a": {"s": 2, "t": 1, "u": 4}, "b": {"s": 1}},
        "withdrawn": {"a": entry},
    }
    assert tool_breaker.merge("junk", None) == {"failures": {}, "withdrawn": {}}


def test_a_single_in_process_run_is_unchanged(tmp_path: Path) -> None:
    settings = dataclasses.replace(
        Settings.from_env(
            {
                "LOREKEEPER_PYTHON": "/x",
                "AA_CONFIG": str(tmp_path / "absent.toml"),
                "AA_RUNS_DIR": str(tmp_path / "runs"),
                "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
                "AA_AUTHORITY_MODEL": "a",
                "AA_IMPLEMENTER_MODEL": "i",
            }
        ),
        tool_failure_limit=2,
    )
    ledger = new_run(settings, "r1")
    hooks = tool_breaker.breaker_hooks("architect_design", ledger, settings)
    assert len(hooks) == 1
    breaker = hooks[0]
    assert isinstance(breaker, ToolBreaker)
    breaker._after_tool_call(_after())
    breaker._after_tool_call(_after())
    assert isinstance(_refused(breaker), str)
    in_run_dir = json.loads((Path(ledger["run_dir"]) / RECORD_FILE).read_text(encoding="utf-8"))
    assert in_run_dir == _page(Path(ledger["shared"]))
    assert in_run_dir["withdrawn"][TOOL]["failures"] == 2
    assert len(_events(ledger, "withdrawn")) == 1
    assert _events(ledger, PHASE_UNSHARED) == []
    assert tool_breaker.record_for(ledger) is tool_breaker.record_for(ledger)
