"""A package file's scripts, read from where a session's working directory is readable.

`build_commands.build_selection` reads a shell line alone, so it cannot tell whether `yarn <word>`
names a script of the package, nor whether a script is a test run. The package file
settles both: `scripts_reader` gives the reader the selection functions take (`scripts=`), from
the directory this process sees the workspace under - the host's workspace beside the build
lock, the mount inside a container. A file that cannot be read is `None`, and every caller then
reads the line alone.
"""

from __future__ import annotations

import json
import os
import posixpath
from collections.abc import Callable, Mapping
from pathlib import Path

#: The package file of a directory.
PACKAGE_FILE = "package.json"
#: A larger file is not read: a package file is a few kilobytes.
MAX_PACKAGE_BYTES = 1_000_000

ScriptsOf = Callable[[str], Mapping[str, str] | None]


def scripts_reader(root: Path | str | None, working_dir: str) -> ScriptsOf | None:
    """The reader of the package scripts of a directory a selection names, or `None` without a
    `root`: `root` is where this process sees the directory the commands call `working_dir`. The
    reader takes a directory as a selection writes it - relative to `working_dir`, or absolute -
    and returns the `scripts` map of its package file, `None` when the directory is outside the
    workspace or holds no readable package file. Read at each call (a session may edit the
    file). Never raises."""
    if root is None:
        return None
    base = Path(root)
    anchor = posixpath.normpath(working_dir)

    def read(directory: str) -> Mapping[str, str] | None:
        try:
            relative = posixpath.normpath(directory)
            if posixpath.isabs(relative):
                if relative != anchor and not relative.startswith(anchor.rstrip("/") + "/"):
                    return None
                relative = posixpath.relpath(relative, anchor)
            if relative == ".." or relative.startswith("../"):
                return None
            path = base / relative / PACKAGE_FILE
            if not path.is_file() or os.path.getsize(path) > MAX_PACKAGE_BYTES:
                return None
            scripts = json.loads(path.read_text(encoding="utf-8", errors="replace")).get("scripts")
            if not isinstance(scripts, Mapping):
                return {}
            return {str(k): v for k, v in scripts.items() if isinstance(v, str)}
        except Exception:  # noqa: BLE001 - an unreadable file leaves the line's own reading
            return None

    return read
