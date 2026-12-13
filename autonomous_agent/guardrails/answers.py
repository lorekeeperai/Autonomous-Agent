"""What a refusal's answer adds so the role's next call succeeds.

A role that writes a file under a temporary directory with its shell (`… > /tmp/o1.txt`) and asks
the file editor to view it is refused ("resolves outside the run workspace"); so is a child that
clones a repository into a temporary directory to read it.
The refusal stands in both cases; the answer names what works. Pure text, no I/O.
"""

from __future__ import annotations

import posixpath
from collections.abc import Iterable, Mapping
from typing import Any

from autonomous_agent.build_commands import effective_document


def _configured(key: str, document: Mapping[str, Any] | None = None) -> tuple[str, ...]:
    """The `[guardrails]` list at `key` of the effective configuration."""
    return tuple(effective_document(document)["guardrails"][key])


#: The directories a shell's scratch files land in, as the role names them.
TEMPORARY_ROOTS: tuple[str, ...] = _configured("temporary_roots")
#: The shell tools a role may hold, in the order one is named.
SHELL_TOOLS: tuple[str, ...] = _configured("shell_tools")


def is_temporary(path: str) -> bool:
    """True for a path at or under a temporary directory, as written (never resolved)."""
    if not isinstance(path, str) or not path.startswith("/"):
        return False
    normal = posixpath.normpath(path)
    return any(normal == root or normal.startswith(root + "/") for root in TEMPORARY_ROOTS)


def temporary_path_hint(raw: str, tools: Iterable[str]) -> str:
    """The sentence a refused file-editor path under a temporary directory gains, or `""`: the
    shell reads such a file when the role holds one, and the editor opens files under the
    workspace."""
    if not is_temporary(raw):
        return ""
    held = set(tools)
    shell = next((name for name in SHELL_TOOLS if name in held), None)
    editor = "the file editor opens files under the workspace only"
    if shell is None:
        return f" - {editor}: write the file under the workspace to open it"
    return (
        f" - {editor}; a file a shell command wrote under a temporary directory is read with "
        f"`{shell}` (`cat {raw}`), or written under the workspace to open it here"
    )


def temporary_clone_hint(path: str, name: str, scratch: str) -> str:
    """The sentence a refused clone into a temporary directory gains, or `""`."""
    if not is_temporary(path):
        return ""
    return (
        f"; when `{scratch}/{name}` exists it is that repository: read it there, no second copy "
        "is needed"
    )


def configure(document: Mapping[str, Any] | None = None) -> None:
    """Re-read the two tables from `document`, or from the project file and the operator's overlay."""
    global TEMPORARY_ROOTS, SHELL_TOOLS
    TEMPORARY_ROOTS = _configured("temporary_roots", document)
    SHELL_TOOLS = _configured("shell_tools", document)
