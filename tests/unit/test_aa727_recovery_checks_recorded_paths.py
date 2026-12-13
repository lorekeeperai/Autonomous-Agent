"""Recovery of a story that landed in part checks only its recorded unlanded paths.

A partial story is recovered when its whole `story.patch` reverse-applies on the tree. A story
that landed in part has paths in the tree that a later story may edit; from then on the whole patch
never reverse-applies. When the landing entry records `paths`, the check reads only the sections
of the patch for those paths; an entry without `paths` keeps the whole-patch check.

Real `git` on repositories under `tmp_path`; no AWS call. Synthetic names only.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from autonomous_agent.nodes.dev_pool import partial_landing_paths
from extensions.agentcore import local_tree
from extensions.agentcore.dispatcher import LEDGER_ORIGIN_KEY, AgentCoreDispatcher
from tests.unit.test_agentcore_dispatcher import _dispatcher
from tests.unit.test_dispatcher_origin import (
    PatchClient,
    PatchSession,
    _estate,
    _git,
    _members_json,
    _with_origin,
)

#: S-1: one section lands (alpha), the other changes a file its repository does not hold yet.
PART_LANDS = (
    "diff --git a/alpha/src/a.py b/alpha/src/a.py\n"
    "--- a/alpha/src/a.py\n"
    "+++ b/alpha/src/a.py\n"
    "@@ -1 +1 @@\n"
    "-print('alpha')\n"
    "+print('alpha2')\n"
    "\n"
    "diff --git a/beta/lib.txt b/beta/lib.txt\n"
    "--- a/beta/lib.txt\n"
    "+++ b/beta/lib.txt\n"
    "@@ -1 +1 @@\n"
    "-base\n"
    "+extended\n"
)
#: A later story edits the path of S-1 that did land.
EDITS_LANDED = (
    "diff --git a/alpha/src/a.py b/alpha/src/a.py\n"
    "--- a/alpha/src/a.py\n"
    "+++ b/alpha/src/a.py\n"
    "@@ -1 +1 @@\n"
    "-print('alpha2')\n"
    "+print('alpha3')\n"
)


def _delivers(body: str) -> str:
    """A later story's section creating the file S-1's failed section expected to change."""
    return (
        "diff --git a/beta/lib.txt b/beta/lib.txt\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/beta/lib.txt\n"
        "@@ -0,0 +1,1 @@\n"
        f"+{body}\n"
    )


def _members_run(
    tmp_path: Path, patches: dict[str, str]
) -> tuple[AgentCoreDispatcher, dict[str, Any], Path]:
    bare, pins = _estate(tmp_path / "estate")
    client = PatchClient(lambda sid, payload: PatchSession(patches.get(payload["label"])))
    d, ledger = _dispatcher(tmp_path, client)
    ledger[LEDGER_ORIGIN_KEY] = {
        "source": str(bare / "alpha.git"),
        "pin": pins["alpha"],
        "patches": [],
        "members": _members_json(bare, pins),
    }
    root = Path(ledger["workspace"])
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "clone", "-q", str(bare / "alpha.git"), "alpha")
    (root / "scratch").mkdir()
    return d, ledger, root


def _build(d: AgentCoreDispatcher, *stories: str) -> None:
    for story in stories:
        asyncio.run(d.build_child(story).invoke_async(f"build {story}"))


def test_a_partial_story_is_recovered_when_its_missing_path_arrives(tmp_path: Path) -> None:
    """S-1 lands in part; S-2 edits the path that landed; S-3 delivers the missing one."""
    d, ledger, root = _members_run(
        tmp_path,
        {
            "developer[S-1]": PART_LANDS,
            "developer[S-2]": EDITS_LANDED,
            "developer[S-3]": _delivers("extended"),
        },
    )
    _build(d, "S-1")
    assert partial_landing_paths(ledger) == {"S-1": ["scratch/beta/lib.txt"]}
    _build(d, "S-2")
    assert (root / "alpha" / "src" / "a.py").read_text(encoding="utf-8") == "print('alpha3')\n"
    assert [e["story"] for e in ledger["partial"]["landing"]] == ["S-1"], "nothing arrived yet"
    _build(d, "S-3")
    assert ledger["partial"]["landing"] == []
    assert ledger["partial"]["recovered"] == [{"story": "S-1", "by": "developer[S-3]"}]
    assert ledger["complete"] is True


def test_a_partial_story_stays_partial_while_its_recorded_path_is_not_as_it_wrote_it(
    tmp_path: Path,
) -> None:
    """The recorded path arrives with other content: the path check is still a check."""
    d, ledger, _ = _members_run(
        tmp_path,
        {
            "developer[S-1]": PART_LANDS,
            "developer[S-2]": EDITS_LANDED,
            "developer[S-3]": _delivers("something else"),
        },
    )
    _build(d, "S-1", "S-2", "S-3")
    assert [e["story"] for e in ledger["partial"]["landing"]] == ["S-1"]
    assert "recovered" not in ledger["partial"]
    assert ledger["complete"] is False


def test_an_entry_without_paths_keeps_the_whole_patch_check(tmp_path: Path) -> None:
    """Nothing of S-1 landed, so its entry names no paths: every change of it must be present."""
    two_changes = (
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1 +1 @@\n"
        "-hello\n"
        "+hello again\n"
        "diff --git a/lib.txt b/lib.txt\n"
        "--- a/lib.txt\n"
        "+++ b/lib.txt\n"
        "@@ -1 +1 @@\n"
        "-base\n"
        "+extended\n"
    )
    d, ledger, _ = _with_origin(
        tmp_path,
        {
            "developer[S-1]": two_changes,
            "developer[S-2]": local_tree.new_file_section("lib.txt", "extended\n"),
        },
    )
    _build(d, "S-1")
    assert partial_landing_paths(ledger) == {"S-1": None}
    _build(d, "S-2")
    # `lib.txt` is as S-1 wrote it, `README.md` is not: the whole patch is the check.
    assert [e["story"] for e in ledger["partial"]["landing"]] == ["S-1"]
    assert ledger["complete"] is False


def test_a_kept_file_of_a_single_tree_is_checked_alone(tmp_path: Path) -> None:
    """Without members: S-1 adds a file the tree holds with other content (kept) and changes
    another; a later story edits the changed one and rewrites the kept one as S-1 wrote it."""
    first = local_tree.new_file_section("lib.txt", "base\n")
    s1 = (
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1 +1 @@\n"
        "-hello\n"
        "+hello again\n" + local_tree.new_file_section("lib.txt", "extended\n")
    )
    s2 = (
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1 +1 @@\n"
        "-hello again\n"
        "+hello once more\n"
        "diff --git a/lib.txt b/lib.txt\n"
        "--- a/lib.txt\n"
        "+++ b/lib.txt\n"
        "@@ -1 +1 @@\n"
        "-base\n"
        "+extended\n"
    )
    d, ledger, _ = _with_origin(
        tmp_path, {"developer[S-0]": first, "developer[S-1]": s1, "developer[S-2]": s2}
    )
    _build(d, "S-0", "S-1")
    assert partial_landing_paths(ledger) == {"S-1": ["lib.txt"]}
    _build(d, "S-2")
    assert ledger["partial"]["landing"] == []
    assert ledger["partial"]["recovered"] == [{"story": "S-1", "by": "developer[S-2]"}]
    assert ledger["complete"] is True
