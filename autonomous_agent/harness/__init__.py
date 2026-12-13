"""The arm harness: runs arm A, B or X on a prompt against a corpus, gates, measures and records it.

Importing the package loads its plugins first - the entry points of group `PLUGIN_GROUP` in the
installed distributions - because a plugin may register defaults that the harness modules read
when they are imported, as well as tasks, scorers and corpora.
"""

from __future__ import annotations

from importlib import metadata

#: The entry-point group of a harness plugin. Each entry point names a module (or an object in
#: one); loading it is the registration.
PLUGIN_GROUP = "autonomous_agent.plugins"


def load_plugins() -> tuple[str, ...]:
    """Load every plugin once, in name order, and return the names of those loaded.

    A plugin whose own package is not importable any more - its entry point outlived its
    directory - is left out: the harness runs without it. Any other failure raises: a
    half-registered harness is refused rather than run."""
    names = []
    for entry in sorted(metadata.entry_points(group=PLUGIN_GROUP), key=lambda e: e.name):
        package = str(entry.value).partition(":")[0].partition(".")[0]
        try:
            entry.load()
        except ModuleNotFoundError as error:
            if (error.name or "").partition(".")[0] != package:
                raise
            continue
        names.append(entry.name)
    return tuple(names)


#: The plugins loaded when the package was imported.
PLUGINS: tuple[str, ...] = load_plugins()
