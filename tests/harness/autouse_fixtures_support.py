"""Reads the autouse fixtures a conftest defines, from its source."""

from __future__ import annotations

import ast


def _autouse_fixtures(source: str) -> dict[str, str]:
    """`{function name: its source}` for every function decorated `pytest.fixture(autouse=True)`."""
    tree = ast.parse(source)
    found: dict[str, str] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        for decorator in node.decorator_list:
            if not isinstance(decorator, ast.Call):
                continue
            if not any(
                isinstance(kw.value, ast.Constant)
                and kw.value.value is True
                and kw.arg == "autouse"
                for kw in decorator.keywords
            ):
                continue
            found[node.name] = ast.get_source_segment(source, node) or ""
    return found
