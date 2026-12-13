"""Two soft Guardrail rules.

* `threads` - the integration pass (`developer[integration]`) may not run the whole tree with Maven's
  `-T`/`--threads` (2 vCPU, 1,024 open files). A scoped run (`-pl … -amd`) and every other role are
  not this rule's.
* `find` - no role may root a `find` at `/` or at the storage mount (or a directory above it):
  walking the network mount outlasts the shell's 120 s timeout. The hint names the workspace;
  `find .` and `find <workspace> …` pass.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.build_commands import maven_threads
from autonomous_agent.config import INTEGRATION_LABEL
from autonomous_agent.guardrails import hooks
from autonomous_agent.guardrails.hooks import (
    RULE_FIND,
    RULE_THREADS,
    Guardrail,
    GuardrailViolation,
    find_violation,
    threads_violation,
)
from autonomous_agent.ledger import read_trace

ROOT = "/workspace"
MOUNT = "/mnt/store"


def _guard(role: str, ledger: dict[str, Any] | None = None, **kw: Any) -> Guardrail:
    return Guardrail(
        role=role,
        allowed_tools={"sandbox_shell"},
        workspace=Path("/tmp/ws"),
        container_tools={"sandbox_shell"},
        container_root=ROOT,
        soft=True,
        max_soft_refusals=3,
        ledger=ledger,
        efs_root=MOUNT,
        **kw,
    )


def _ledger(tmp_path: Path) -> dict[str, Any]:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    return {"run_dir": str(run)}


def _event(command: str) -> SimpleNamespace:
    return SimpleNamespace(
        tool_use={"name": "sandbox_shell", "input": {"command": command}}, cancel_tool=None
    )


# -- threads ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("command", "value"),
    [
        ("mvn -o -fae -T 1C test", "1C"),
        ("mvn -T1C -o test", "1C"),
        ("cd /workspace && timeout 3000 mvn -o -fae test --threads 2 > /tmp/log 2>&1", "2"),
        ("mvn --threads=4 test", "4"),
        ("mvn -o -fae test", None),
        ("tar -T list.txt -cf x.tar; mvn -o test", None),
        ("echo mvn -T 2 test", None),
        ("npm run test:unit", None),
    ],
)
def test_maven_threads_reads_mavens_own_option(command: str, value: str | None) -> None:
    assert maven_threads(command) == value


@pytest.mark.parametrize(
    "command",
    [
        "mvn -o -fae -T 1C test",
        "cd /workspace && mvn -o -fae test -T 2",
        "mvn -o -fae --threads=2 test > /tmp/whole.log 2>&1",
    ],
)
def test_a_parallel_whole_tree_build_is_refused(command: str) -> None:
    why = threads_violation(command)
    assert why is not None, command
    assert "rule `threads`" in why and "-pl" in why and "without `-T`" in why


@pytest.mark.parametrize(
    "command",
    [
        "mvn -o -fae test",
        "mvn -o -fae -T 2 -pl alpha-service,beta-service -amd test",
        "mvn -v",
        "ls -T",
    ],
)
def test_a_serial_or_scoped_build_is_allowed(command: str) -> None:
    assert threads_violation(command) is None, command


def test_the_integration_pass_is_refused_softly_and_recorded(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    guard = _guard(INTEGRATION_LABEL, ledger)
    command = "cd /workspace && mvn -o -fae -T 1C test"
    with pytest.raises(GuardrailViolation, match="rule `threads`") as raised:
        guard.check_call("sandbox_shell", {"command": command})
    assert raised.value.rule == RULE_THREADS == "threads"
    event = _event(command)
    guard._before_tool_call(event)
    assert isinstance(event.cancel_tool, str) and "refusal 1 of 3" in event.cancel_tool
    (record,) = read_trace(ledger)
    assert record["phase"] == hooks.PHASE_REFUSED and record["rule"] == "threads"
    assert record["command"] == command and record["hard"] is False
    assert guard.check_call("sandbox_shell", {"command": "mvn -o -fae test"})


def test_other_roles_are_not_the_threads_rules() -> None:
    command = "mvn -o -q -T 2 -pl alpha-service -am test"
    _guard("developer[S-1]", build_scope=("alpha-service/src/",)).check_call(
        "sandbox_shell", {"command": command}
    )
    _guard("developer").check_call("sandbox_shell", {"command": "mvn -o -fae -T 1C test"})


# -- find ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        "find / -name '*.jar'",
        "find / -name x 2>/dev/null | head -5",
        "cd /workspace && find -L / -type f -name app.jar",
        "timeout 100 find // -name x",
        f"find {MOUNT} -name x",
        f"find {MOUNT}/ -name x",
        "find /mnt -name x",
        "find . / -name x",
        "ls; find /",
    ],
)
def test_a_find_rooted_at_the_filesystem_or_the_mount_is_refused(command: str) -> None:
    why = find_violation(command, storage_root=MOUNT, workspace=ROOT)
    assert why is not None, command
    assert "rule `find`" in why
    assert f"`find {ROOT} …`" in why


@pytest.mark.parametrize(
    "command",
    [
        "find . -name x",
        "find /workspace -name x",
        "find -name x",
        "find /tmp /workspace/alpha -name '*.xml'",
        f"find {MOUNT}/runs/r1 -name x",
        "find / -maxdepth 1 -name x",
        "grep -r find /",
        "echo find / -name x",
        "ls /",
        "",
    ],
)
def test_a_bounded_find_is_allowed(command: str) -> None:
    assert find_violation(command, storage_root=MOUNT, workspace=ROOT) is None, command


@pytest.mark.parametrize("role", ["developer[S-1]", INTEGRATION_LABEL, "developer[test_preflight]"])
def test_every_role_is_refused_softly_with_the_hint(tmp_path: Path, role: str) -> None:
    ledger = _ledger(tmp_path)
    guard = _guard(role, ledger)
    event = _event("find / -name app.jar")
    guard._before_tool_call(event)
    assert isinstance(event.cancel_tool, str)
    assert "may not search the whole filesystem" in event.cancel_tool
    assert f"`find {ROOT} …`" in event.cancel_tool and "refusal 1 of 3" in event.cancel_tool
    (record,) = read_trace(ledger)
    assert record["rule"] == RULE_FIND == "find" and record["command"] == "find / -name app.jar"
    for allowed in ("find . -name x", "find /workspace -name x"):
        assert guard.check_call("sandbox_shell", {"command": allowed}) == {"command": allowed}
