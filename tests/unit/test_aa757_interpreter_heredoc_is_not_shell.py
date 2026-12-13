"""A here-document fed to an interpreter is not shell commands to the scope and install rules.

The build lock, the background rule and the guard's install, scope and parallel-build rules read
no body but a script's: a line of an interpreter's source that starts with a build tool's name is
not refused. The same line typed is refused.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.guardrails.hooks import (
    RULE_GIT,
    RULE_INSTALL,
    RULE_SCOPE,
    Guardrail,
    GuardrailViolation,
)

SCOPE = ("lib-alpha",)
SOURCE = [
    "python3 - <<'EOF'\nmvn install\nEOF",
    "python3 - <<'EOF'\nmvn = 'mvn'\nmvn -o -q test\nEOF",
    "node <<EOF\nnpm publish\nmvn -o -q deploy\nEOF",
    "sed 's/a/b/' <<EOF > notes.txt\nmvn -o -q -pl lib-beta install\nEOF",
    'while read line; do echo "$line"; done <<EOF\nmvn -o -q test\nEOF',
]


def _guard() -> Guardrail:
    return Guardrail(
        role="developer",
        allowed_tools={"sandbox_shell"},
        workspace=Path("/nonexistent/ws"),
        container_tools={"sandbox_shell"},
        container_root="/workspace",
        soft=True,
        max_soft_refusals=3,
        build_scope=SCOPE,
    )


@pytest.mark.parametrize("line", SOURCE)
def test_a_build_tool_s_name_in_an_interpreter_s_here_document_is_refused_by_no_rule(
    line: str,
) -> None:
    _guard().check_call("sandbox_shell", {"command": line})


@pytest.mark.parametrize(
    ("line", "rule"),
    [
        ("mvn install", RULE_INSTALL),
        ("mvn -o -q test", RULE_SCOPE),
        ("python3 - <<'EOF'\nprint(1)\nEOF\nmvn install", RULE_INSTALL),
        ("python3 - <<'EOF'\nprint(1)\nEOF\nmvn -o -q test", RULE_SCOPE),
        ("bash <<'EOF'\nmvn install\nEOF", RULE_INSTALL),
        ("bash -e <<'EOF'\nmvn -o -q test\nEOF", RULE_SCOPE),
        ("python3 - <<'EOF' | bash\nmvn install\nEOF", RULE_INSTALL),
    ],
)
def test_the_same_line_outside_it_is_still_refused(line: str, rule: str) -> None:
    with pytest.raises(GuardrailViolation) as refused:
        _guard().check_call("sandbox_shell", {"command": line})
    assert refused.value.rule == rule


def test_the_rewind_rule_still_reads_an_interpreter_s_source() -> None:
    line = "python3 - <<'EOF'\nimport os\nos.system('git reset --hard')\nEOF"
    with pytest.raises(GuardrailViolation) as refused:
        _guard().check_call("sandbox_shell", {"command": line})
    assert refused.value.rule == RULE_GIT
