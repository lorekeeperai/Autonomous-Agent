"""The harness's reading of the project file.

Two readings, both under the `[harness]` table of `autonomous_agent/defaults.toml`:

* `default(path, backend)` - the packaged file alone. What the module-level `DEFAULT_*` aliases of
  the harness read, so a literal is written once and a test that pins the alias pins the file.
* `value(path, backend, env)` - the packaged file under the operator's overlay
  (`autonomous_agent.toml`, or `AA_CONFIG`). What a parser default and a backend-dependent choice
  read, so an operator's `[harness]` key moves the default and a flag still wins.

`backend` is the harness's `--backend` word (`docker` | `agentcore`); `None` reads the global value,
without either scope table. A leaf: it imports the loader only.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from autonomous_agent import project_config

#: The table every harness key sits under.
TABLE = "harness"
#: This package's directory, which `[harness]` file names are relative to.
HARNESS_DIR = Path(__file__).resolve().parent


def _environment(backend: str | None) -> str | None:
    return project_config.environment_for(backend) if backend else None


def default(path: str, backend: str | None = None) -> Any:
    """`[harness] <path>` of the packaged project file for `backend`'s scope."""
    return project_config.default(f"{TABLE}.{path}", _environment(backend))


def value(path: str, backend: str | None = None, env: Mapping[str, str] | None = None) -> Any:
    """`[harness] <path>` with the operator's overlay applied, for `backend`'s scope."""
    document = project_config.resolve(project_config.merged(env), _environment(backend))
    return project_config.lookup(document, f"{TABLE}.{path}")


def prompt_text(name: str) -> str:
    """The text of a harness prompt file (`prompts/<rule>.md`, relative to this package; an absolute
    path is read as given), without the file's final newline."""
    path = Path(name)
    text = (path if path.is_absolute() else HARNESS_DIR / path).read_text(encoding="utf-8")
    return text.removesuffix("\n")
