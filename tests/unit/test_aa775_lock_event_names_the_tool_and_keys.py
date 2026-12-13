"""A lock event names the build tool and the keys it held even when the command opens with a long
here-document.

The build lock's events keep the first `LOCKED_COMMAND_CHARS` characters of the command, which a
long here-document can fill without showing a build tool. The events carry `tool` - the build
word, or the indirection that hides it - and `keys`, the list behind `key`.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from autonomous_agent.build_commands import lock_reason
from autonomous_agent.config import BUILD_LOCK_FILE
from autonomous_agent.harness import flow_facts
from autonomous_agent.maven_reactor import WHOLE_TREE
from autonomous_agent.roles.sandbox import (
    LOCKED_COMMAND_CHARS,
    PHASE_RELEASED,
    BuildLockedSandbox,
)
from tests.unit.test_build_lock import _events, _Inner, _ledger

ROLE = "developer[S-1]"
NOTES = "cat > notes.txt <<'EOF'\n" + "a line of plain text for the notes file\n" * 12 + "EOF\n"


def test_the_tool_behind_a_lock_is_named() -> None:
    assert lock_reason("mvn -o -q test") == "mvn"
    assert lock_reason("cd repo-one && ./mvnw -o -q -pl svc-alpha test") == "mvnw"
    assert lock_reason(NOTES + "npm test") == "npm"
    assert lock_reason("bash -c 'mvn -o -q test'") == "mvn"
    # A build no reader can follow is named by what hides it.
    hidden = lock_reason("MVN=mvn; $MVN -o -q test")
    assert hidden is not None and "variable" in hidden
    # No build: nothing to name. A tool's name inside a file's text is not one.
    assert lock_reason("ls -la src") is None
    assert lock_reason("cat > notes.txt <<'EOF'\nmvn test\nEOF") is None


def _noted_command() -> str:
    return NOTES + "mvn -o -q -pl x,y test"


def test_a_command_opening_with_a_long_here_document_still_shows_tool_and_keys(
    tmp_path: Path,
) -> None:
    lock = tmp_path / "ws" / BUILD_LOCK_FILE
    lock.parent.mkdir()
    ledger = _ledger(tmp_path, ROLE)
    wrapper = BuildLockedSandbox(_Inner(), lock_path=lock, ledger=ledger, role=ROLE)
    command = _noted_command()
    assert len(NOTES) > LOCKED_COMMAND_CHARS
    asyncio.run(wrapper.execute(command))
    asyncio.run(wrapper.execute("mvn -o -q test"))
    first, second = _events(ledger, PHASE_RELEASED)
    # The head of the command is `LOCKED_COMMAND_CHARS` long and holds no build tool ...
    assert len(first["command"]) == LOCKED_COMMAND_CHARS and "mvn" not in first["command"]
    # ... the event names it, and the keys it held as a list beside the joined `key`.
    assert first["tool"] == "mvn"
    assert first["keys"] == ["x", "y"] and first["key"] == "x,y"
    assert second["tool"] == "mvn" and second["keys"] == [WHOLE_TREE]


def test_the_dump_carries_the_tool_and_the_key_of_a_wait() -> None:
    events = [
        {
            "node": "build_lock",
            "phase": "waited",
            "role": ROLE,
            "waited_s": 2.5,
            "command": "cat > notes.txt <<'EOF'",
            "tool": "mvn",
            "key": "x,y",
        },
        {"node": "build_lock", "phase": "waited", "role": ROLE, "waited_s": 1.0, "command": "mvn"},
    ]
    block = flow_facts._build_lock(events)
    assert block["waits"] == 2 and block["waited_s"] == 3.5
    assert block["events"][0]["tool"] == "mvn" and block["events"][0]["key"] == "x,y"
    # An event without recorded keys reads None, as its other missing fields do.
    assert block["events"][1]["tool"] is None and block["events"][1]["key"] is None
