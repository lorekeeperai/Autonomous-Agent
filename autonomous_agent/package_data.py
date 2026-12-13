"""The package's runtime data files, and the self-check the image build runs.

Three loaders read files relative to `__file__`: `roles.factory.load_prompt` reads a role's prompt from
`grounding/prompts/<name>.md`, `grounding.guidance.read_repo_file` reads the steering guidelines and
the specification examples under `guidance/` through `REPO_ROOT / "autonomous_agent/guidance/…"`, and
`harness.harness_config.prompt_text` reads an arm's rule from `harness/prompts/<rule>.md`. An
editable install - the operator's `.venv` - always has them, because `__file__` is the checkout. A
wheel has them only when `pyproject.toml` declares them as package data, and the role images install
this package as a wheel (`base.Dockerfile`).

This module is the one list of those files, derived from the loaders' own constants, and a check with
no model, no credentials and no network: `python -m autonomous_agent.package_data` exits 0 when every
file is present and 1 naming each missing path. `base.Dockerfile` runs it as uid 1000 right after the
install and `build.sh smoke()` runs it on every image, so an image without its data fails to build.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from autonomous_agent import project_config
from autonomous_agent.grounding.guidance import ROLE_GUIDANCE
from autonomous_agent.roles.factory import BUSINESS_RESEARCH_PROMPT, RESEARCH_PROMPT

#: The installed package directory: the checkout's `autonomous_agent/` under an editable install,
#: `site-packages/autonomous_agent/` under a wheel.
PACKAGE_DIR = Path(__file__).resolve().parent


def agent_prompt_files() -> tuple[str, ...]:
    """The package-relative prompt files the shipped `[agents.<name>]` tables name: every value of
    a key that ends in `_file` or holds `_file_` (a toolchain's variant). Ordered, no duplicates."""
    named: list[str] = []
    for table in project_config.default("agents").values():
        for key, value in table.items():
            if key.endswith("_file") or "_file_" in key:
                named.append(str(value))
    return tuple(dict.fromkeys(named))


def harness_prompt_files() -> tuple[str, ...]:
    """The prompt files the shipped `[harness]` table names, relative to `harness/`: every value of
    a key that ends in `_file` or `_files`, at any depth. Ordered, no duplicates."""
    named: list[str] = []

    def walk(table: Mapping[str, Any]) -> None:
        for key, value in table.items():
            if isinstance(value, Mapping):
                walk(value)
            elif key.endswith("_file") and value:
                named.append(str(value))
            elif key.endswith("_files"):
                named.extend(str(item) for item in value)

    walk(project_config.default("harness"))
    return tuple(dict.fromkeys(named))


#: Every prompt file an `[agents.<name>]` table of the project file names - the
#: roles' own, and the templates of the integration pass, the test preflight (one per toolchain)
#: and the two research sections.
AGENT_PROMPT_FILES: tuple[str, ...] = agent_prompt_files()
#: Every rule file a `[harness]` key of the project file names, relative to `harness/`.
HARNESS_PROMPT_FILES: tuple[str, ...] = harness_prompt_files()
#: Every prompt file `roles.factory.load_prompt` reads: one per authoring role that composes its
#: system prompt from a file (the roles of `ROLE_GUIDANCE`), plus the two researcher prompts, plus
#: the stems of `AGENT_PROMPT_FILES`.
PROMPT_NAMES: tuple[str, ...] = tuple(
    dict.fromkeys(
        [
            *ROLE_GUIDANCE,
            RESEARCH_PROMPT,
            BUSINESS_RESEARCH_PROMPT,
            *(Path(relative).stem for relative in AGENT_PROMPT_FILES),
        ]
    )
)


def runtime_data_files(package_dir: Path = PACKAGE_DIR) -> tuple[Path, ...]:
    """Every file the package resolves relative to `__file__`, rooted at `package_dir`.

    Mirrors the loaders exactly: `load_prompt` reads `<package>/grounding/prompts/<name>.md`;
    `read_repo_file` reads `<package>.parent / <repo-relative path>` (the paths in `ROLE_GUIDANCE` are
    spelled `autonomous_agent/guidance/…`, so `<package>.parent` is the checkout in a source tree and
    `site-packages/` under a wheel); `harness_config.prompt_text` reads `<package>/harness/<file>`;
    `project_config` reads `<package>/defaults.toml`. Ordered, no duplicates.
    """
    prompts = [package_dir / "grounding" / "prompts" / f"{name}.md" for name in PROMPT_NAMES]
    prompts += [package_dir / relative for relative in AGENT_PROMPT_FILES]
    repo_root = package_dir.parent
    guidance: list[Path] = []
    for entry in ROLE_GUIDANCE.values():
        guidance.append(repo_root / entry.steering_file)
        guidance.append(repo_root / entry.example_file)
    rules = [package_dir / "harness" / relative for relative in HARNESS_PROMPT_FILES]
    # The project configuration file: every default the code reads.
    return tuple(dict.fromkeys([*prompts, *guidance, *rules, package_dir / "defaults.toml"]))


def missing_data_files(package_dir: Path = PACKAGE_DIR) -> list[Path]:
    """The runtime data files that are not regular files under `package_dir`, in list order."""
    return [path for path in runtime_data_files(package_dir) if not path.is_file()]


def main(argv: Sequence[str] | None = None) -> int:
    """`python -m autonomous_agent.package_data [--package-dir DIR]`: 0 when every file is present,
    else 1 with one `missing: <path>` line per absent file on stderr."""
    parser = argparse.ArgumentParser(
        prog="python -m autonomous_agent.package_data",
        description=(
            "Check that every data file the package reads relative to __file__ - the role prompts, "
            "the guidance files and the harness rules - is present in the installed package (AA-257)."
        ),
    )
    parser.add_argument(
        "--package-dir",
        type=Path,
        default=PACKAGE_DIR,
        help="the installed package directory to check (default: this module's own)",
    )
    args = parser.parse_args(argv)
    package_dir = Path(args.package_dir).resolve()
    missing = missing_data_files(package_dir)
    if missing:
        for path in missing:
            print(f"missing: {path}", file=sys.stderr)
        print(
            f"package data: {len(missing)} of {len(runtime_data_files(package_dir))} files missing "
            f"under {package_dir} - declare them in pyproject.toml [tool.setuptools.package-data] "
            "and rebuild",
            file=sys.stderr,
        )
        return 1
    print(f"package data: {len(runtime_data_files(package_dir))} files present under {package_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
