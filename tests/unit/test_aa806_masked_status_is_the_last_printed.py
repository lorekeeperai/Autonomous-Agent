"""A line that prints two statuses carries the last one it prints.

`<lint>; echo "lint exit $?"; <tests>; echo "exit $?"` prints `lint exit 2` and `exit 0`, both
found by the one label. As the shell's own status is its last command's, the masked status is the
last status echo's on the line; a loop's rounds are read as the last one that is not zero.
"""

from __future__ import annotations

import pytest

from autonomous_agent.build_commands import masked_exit


@pytest.mark.parametrize(
    ("command", "stdout", "status"),
    [
        # One label, two echoes: the last printed.
        ('run-lint; echo "lint exit $?"; run-tests; echo "exit $?"', "lint exit 2\nexit 0\n", 0),
        ("run-lint; echo exit $?; run-tests; echo exit $?", "exit 0\nexit 1\n", 1),
        # Two labels: the last echo on the line.
        ("run-lint; echo lint=$?; run-tests; echo rc=$?", "lint=1\nrc=0\n", 0),
        ("run-lint; echo lint=$?; run-tests; echo rc=$?", "lint=0\nrc=137\n", 137),
        ("run-lint; echo lint=$?; run-tests; echo $?", "lint=1\n0\n", 0),
        # The last echo printed nothing the line shows: the one before it is the last printed.
        ("run-lint; echo lint=$?; run-tests; echo rc=$? > /tmp/rc", "lint=3\n", 3),
        # A loop's rounds, then a single echo: the single echo's.
        (
            'for f in a b; do run-test $f; echo "$f rc=$?"; done; run-all; echo all=$?',
            "a rc=1\nb rc=0\nall=0\n",
            0,
        ),
        # A single echo, then a loop's rounds: the last round that is not zero.
        (
            'run-all; echo all=$?; for f in a b c; do run-test $f; echo "$f rc=$?"; done',
            "all=0\na rc=0\nb rc=4\nc rc=0\n",
            4,
        ),
    ],
)
def test_the_last_status_the_line_prints_is_read(command: str, stdout: str, status: int) -> None:
    assert masked_exit(command, stdout) == status
