"""The scanned test files hold no string literal assigned to, or compared with, a name
that reads like a credential."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCANNED = (
    "tests/harness/test_arm_mcp_hosted.py",
    "tests/harness/test_declared_other_servers.py",
)

_WORD = r"(pas+wo?r?d|pass(phrase)?|pwd|token|secrete?)"
#: A name one of whose underscore-separated parts is a password-like word.
CREDENTIAL_NAME = re.compile(rf"(^{_WORD}$|_{_WORD}_|^{_WORD}_|_{_WORD}$)", re.IGNORECASE)


def _name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _is_text(node: ast.expr | None) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _credential(node: ast.expr) -> bool:
    name = _name(node)
    return name is not None and CREDENTIAL_NAME.search(name) is not None


def credential_literals(source: str) -> list[int]:
    """Line numbers where a string literal is assigned to, or compared with, a
    credential-like name."""
    lines: set[int] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign) and _is_text(node.value):
            if any(_credential(target) for target in node.targets):
                lines.add(node.lineno)
        elif isinstance(node, ast.AnnAssign) and _is_text(node.value):
            if _credential(node.target):
                lines.add(node.lineno)
        elif isinstance(node, ast.Compare):
            sides = [node.left, *node.comparators]
            if any(_is_text(side) for side in sides) and any(_credential(side) for side in sides):
                lines.add(node.lineno)
    return sorted(lines)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('token = "abc"\n', [1]),
        ('self.api_token = "abc"\n', [1]),
        ('PASSWORD: str = "abc"\n', [1]),
        ('found = [w for w in words if token == "-v"]\n', [1]),
        ('ok = usage.token_source != "x"\n', [1]),
        ('word = "abc"\nfound = [w for w in words if w == "-v"]\n', []),
        ('note = max_tokens_note == ""\n', []),
        ("token = other\n", []),
    ],
)
def test_the_reader_reports_the_rule_shapes(source: str, expected: list[int]) -> None:
    assert credential_literals(source) == expected


def test_exit_criteria_scan_findings_on_a_password_like_name() -> None:
    found = {
        name: lines
        for name in SCANNED
        if (lines := credential_literals((ROOT / name).read_text(encoding="utf-8")))
    }
    assert found == {}
