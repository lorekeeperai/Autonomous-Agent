"""A here-document piped into a shell is that shell's script.

`cat <<EOF | bash` hands the body to a shell: the rules judge the piped script and it takes a
build lock. A body written to a file, or piped into a command that runs nothing, is text.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.build_commands import (
    HEREDOC_DATA_COMMANDS,
    elide_heredocs,
    maven_threads,
    needs_build_lock,
    without_data_heredocs,
)
from autonomous_agent.guardrails.hooks import RULE_INSTALL, Guardrail, GuardrailViolation

PIPED = [
    "cat <<EOF | bash\nmvn -o -q -T 4 install\nEOF",
    "cat <<'EOF' | sh -e\ncd lib-alpha\nmvn -o -q -T 4 install\nEOF",
    "cat <<-EOF | sudo bash -s\n\tmvn -o -q -T 4 install\n\tEOF",
    "cat <<EOF | tee script.log | bash\nmvn -o -q -T 4 install\nEOF",
    "cat <<EOF |& /bin/bash -x\nmvn -o -q -T 4 install\nEOF",
]
TEXT = [
    "cat > notes.txt <<EOF\nmvn -o -q -T 4 install\nEOF",
    "cat <<EOF > notes.txt\nmvn -o -q -T 4 install\nEOF",
    "cat <<EOF | grep -c alpha\nmvn -o -q -T 4 install\nEOF",
    "cat <<EOF | bash -c 'wc -l'\nmvn -o -q -T 4 install\nEOF",
    "cat <<EOF | bash count.sh\nmvn -o -q -T 4 install\nEOF",
    "cat <<EOF ; bash\nmvn -o -q -T 4 install\nEOF",
    "tee notes.txt <<EOF\nmvn -o -q -T 4 install\nEOF",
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
    )


@pytest.mark.parametrize("line", PIPED)
def test_a_build_in_a_here_document_piped_into_a_shell_is_judged_and_locked(line: str) -> None:
    assert needs_build_lock(line)
    assert "install" in elide_heredocs(line, only_for=HEREDOC_DATA_COMMANDS)
    assert maven_threads(without_data_heredocs(line)) == "4"
    with pytest.raises(GuardrailViolation) as refused:
        _guard().check_call("sandbox_shell", {"command": line})
    assert refused.value.rule == RULE_INSTALL


@pytest.mark.parametrize("line", TEXT)
def test_a_here_document_that_reaches_no_shell_is_still_text(line: str) -> None:
    assert not needs_build_lock(line)
    assert "install" not in elide_heredocs(line, only_for=HEREDOC_DATA_COMMANDS)
    assert "install" not in without_data_heredocs(line)
    _guard().check_call("sandbox_shell", {"command": line})


def test_the_refusal_record_still_elides_every_body() -> None:
    assert "install" not in elide_heredocs(PIPED[0])
