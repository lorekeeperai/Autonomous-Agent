"""The build recipe a run published, as the gate reads it.

`build_recipe.json` in a run directory records, per repository, the command a session built it
with and the properties that command carried. The gate takes the properties only: each a
`<name>=<value>` pair of a fixed character set, passed to Maven as `-D<name>=<value>`. The
command, its goals, its files and every other argument stay in the file.

Reading never raises: a missing, unreadable or malformed file is an empty recipe.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path

RECIPE_FILE = "build_recipe.json"
START_KEY = "."
SCRATCH_PREFIX = "scratch/"

NAME = re.compile(r"[A-Za-z0-9_.:-]+")
VALUE = re.compile(r"[A-Za-z0-9_.:/+=,-]*")

#: Properties the gate decides itself: where its repository cache is, and that the tests run.
RESERVED = frozenset({"maven.repo.local", "skipTests", "maven.test.skip"})

Recipe = dict[str, dict[str, str]]

#: Where a repository's properties come from, as the gate row records it.
OWN_ENTRY = "own entry"
START_REPOSITORY = "start repository"


def well_formed(name: object, value: object) -> bool:
    """Whether `name` and `value` make a property the gate may pass to a build."""
    return (
        isinstance(name, str)
        and isinstance(value, str)
        and NAME.fullmatch(name) is not None
        and VALUE.fullmatch(value) is not None
        and name not in RESERVED
    )


def read(run_dir: Path | None) -> Recipe:
    """`{<repository key>: {<name>: <value>}}` from `run_dir`'s recipe file: the well-formed
    properties of each repository that has any; `{}` without a readable file."""
    if run_dir is None:
        return {}
    try:
        data = json.loads((Path(run_dir) / RECIPE_FILE).read_text(encoding="utf-8"))
    except OSError, ValueError:
        return {}
    repositories = data.get("repositories") if isinstance(data, dict) else None
    if not isinstance(repositories, dict):
        return {}
    recipe: Recipe = {}
    for key, entry in repositories.items():
        properties = entry.get("properties") if isinstance(entry, dict) else None
        if not isinstance(key, str) or not isinstance(properties, dict):
            continue
        kept = {n: v for n, v in properties.items() if well_formed(n, v)}
        if kept:
            recipe[key] = kept
    return recipe


def _own_keys(name: str, start_repo: str | None) -> list[str]:
    """The keys a recipe records repository `name` under, the later winning."""
    keys = [name, f"{SCRATCH_PREFIX}{name}"]
    if start_repo and name == start_repo:
        keys.append(START_KEY)
    return keys


def source_of(
    recipe: Mapping[str, Mapping[str, str]], name: str, start_repo: str | None
) -> str | None:
    """Where the properties of repository `name` come from: `OWN_ENTRY` when the recipe records
    it under one of its own keys, `START_REPOSITORY` when it does not and the run's start
    repository has an entry, `None` when there are none."""
    if any(recipe.get(key) for key in _own_keys(name, start_repo)):
        return OWN_ENTRY
    if start_repo and recipe.get(START_KEY):
        return START_REPOSITORY
    return None


def properties_of(
    recipe: Mapping[str, Mapping[str, str]], name: str, start_repo: str | None
) -> dict[str, str]:
    """The properties recorded for repository `name`: under its own name, under its scratch path
    and, when it is the repository the run started in, under `.`; the later wins. A repository
    the recipe records under none of them takes the start repository's."""
    if source_of(recipe, name, start_repo) == START_REPOSITORY:
        return dict(recipe.get(START_KEY) or {})
    merged: dict[str, str] = {}
    for key in _own_keys(name, start_repo):
        merged.update(recipe.get(key) or {})
    return merged


def arguments(properties: Mapping[str, str] | None) -> list[str]:
    """`-D<name>=<value>` for each well-formed property, by name."""
    return [
        f"-D{name}={value}"
        for name, value in sorted((properties or {}).items())
        if well_formed(name, value)
    ]
