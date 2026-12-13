"""Read the `hooks=[...]` lists out of the role factory's source.

Strands exposes no way to read a registered hook provider back, so tests read the order and the
presence of the hooks off the source. `hook_lists` parses the source, so the list is the list the
parser sees, whatever its elements hold (a hook constructor may hold a list literal of its own, as
in `Guardrail(tools=[a, b], ...)`).
"""

from __future__ import annotations

import ast
from pathlib import Path

FACTORY = Path(__file__).resolve().parents[2] / "autonomous_agent" / "roles" / "factory.py"


def hook_lists(source: str | None = None) -> list[list[str]]:
    """For each `hooks=[...]` keyword argument, in source order, the names its elements construct.

    An element `Name(...)` or `module.Name(...)` reads `Name`; a starred element reads `*` and its
    expression; anything else reads as its source text. Comments never appear: the parser drops them.
    """
    tree = ast.parse(FACTORY.read_text(encoding="utf-8") if source is None else source)
    found: list[tuple[int, int, list[str]]] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.keyword) and node.arg == "hooks"):
            continue
        if not isinstance(node.value, ast.List):
            continue
        found.append(
            (node.value.lineno, node.value.col_offset, [_name(item) for item in node.value.elts])
        )
    return [names for _, _, names in sorted(found)]


def _name(item: ast.expr) -> str:
    if isinstance(item, ast.Starred):
        return "*" + ast.unparse(item.value)
    if isinstance(item, ast.Call):
        callee = item.func
        if isinstance(callee, ast.Attribute):
            return callee.attr
        if isinstance(callee, ast.Name):
            return callee.id
    return ast.unparse(item)
