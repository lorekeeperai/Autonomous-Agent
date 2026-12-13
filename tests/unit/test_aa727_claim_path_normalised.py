"""A claim's path and a landing path are normalised against the workspace before matching.

A claim's path is free text from the child. Both paths are placed in the workspace first - `./`
stripped, an absolute path under the workspace or the container anchor made relative, `..`
collapsed, a link resolved when the workspace is on disk - and compared exactly, so a claim spelled
through a link meets its landing path and a root file is not another repository's file of the same
trailing name. The trailing-component match is used only for a path that cannot be placed, and the
claim's entry says which was used (`path_match`).

Directories under `tmp_path`; nothing is run. Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.nodes.dev_pool import (
    CLAIMED_TWICE_MARK,
    ORDERED_BY_FANOUT,
    PATH_MATCH_EXACT,
    PATH_MATCH_TRAILING,
    UNORDERED_NOT_LANDED,
    claim_reading,
    claimed_files,
    path_match,
    placed_path,
)

LANDED = "scratch/beta/src/b.py"
UNLANDED = {"S-1": [LANDED]}


def _claim(path: str, *stories: str) -> str:
    return (
        f"{path!r}{CLAIMED_TWICE_MARK}{len(stories)} stories ({', '.join(stories)}); the merged "
        "implementation lists it once, and nothing downstream reports a doubly-claimed path"
    )


def _workspace(tmp_path: Path) -> Path:
    """`<root>/scratch/beta/src`, `<root>/alpha/src`, and `<root>/link` -> `scratch/beta`."""
    root = tmp_path / "trial"
    (root / "scratch" / "beta" / "src").mkdir(parents=True)
    (root / "alpha" / "src").mkdir(parents=True)
    (root / "link").symlink_to(root / "scratch" / "beta", target_is_directory=True)
    return root


def test_a_path_is_placed_in_the_workspace(tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    for spelled in (
        LANDED,
        f"./{LANDED}",
        f" {LANDED} ",
        f"{root}/{LANDED}",
        f"/workspace/{LANDED}",
        "alpha/../scratch/beta/src/b.py",
        "scratch/beta/./src/b.py",
        "link/src/b.py",
        f"{root}/link/src/b.py",
        "/workspace/link/src/b.py",
    ):
        assert placed_path(spelled, root) == LANDED, spelled
    # Not placed: outside the workspace, leaving it, a first component the workspace does not hold.
    for spelled in ("/elsewhere/src/b.py", "../other/src/b.py", "beta/src/b.py", "src/b.py", ""):
        assert placed_path(spelled, root) is None, spelled
    # Without a workspace on disk only the spelling is read: the anchor and `..`, no link.
    assert placed_path(f"/workspace/./{LANDED}", None) == LANDED
    assert placed_path("link/src/b.py", None) is None
    assert placed_path(LANDED, tmp_path / "absent") is None


def test_a_placed_path_matches_exactly_and_an_unplaced_one_by_trailing_components(
    tmp_path: Path,
) -> None:
    root = _workspace(tmp_path)
    for spelled in (f"./{LANDED}", f"{root}/{LANDED}", "link/src/b.py", f"/workspace/{LANDED}"):
        assert path_match(spelled, LANDED, root) == PATH_MATCH_EXACT, spelled
    # A claim spelled from its repository cannot be placed: the fallback.
    assert path_match("beta/src/b.py", LANDED, root) == PATH_MATCH_TRAILING
    assert path_match("/elsewhere/scratch/beta/src/b.py", LANDED, root) == PATH_MATCH_TRAILING
    # A placed path that is another file is another file, whatever its trailing components.
    (root / "src").mkdir()
    assert path_match("src/b.py", LANDED, root) is None
    assert path_match("alpha/src/b.py", LANDED, root) is None
    # The landing path is placed too: a landing recorded through the link names the same file.
    assert path_match(LANDED, "link/src/b.py", root) == PATH_MATCH_EXACT
    # No workspace on disk: a relative path cannot be placed, so every match is by trailing components.
    assert path_match(LANDED, LANDED) == PATH_MATCH_TRAILING
    assert path_match(f"./{LANDED}", LANDED) == PATH_MATCH_TRAILING
    assert path_match("beta/src/b.py", LANDED) == PATH_MATCH_TRAILING
    assert path_match("alpha/src/b.py", LANDED) is None


def test_a_claim_through_a_link_reads_the_landing_of_the_file_it_names(tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    started = ["S-1", "S-2"]
    # Unplaced, `link/src/b.py` shares no trailing run with the landing path and reads as landed.
    assert claim_reading(
        ["S-1", "S-2"], {}, set(), unlanded=UNLANDED, started=started, path="link/src/b.py"
    ) == (True, ORDERED_BY_FANOUT, None, [])
    assert claim_reading(
        ["S-1", "S-2"],
        {},
        set(),
        unlanded=UNLANDED,
        started=started,
        path="link/src/b.py",
        workspace=root,
    ) == (False, None, UNORDERED_NOT_LANDED, ["S-1"])
    # A root file of the same trailing name is not the unlanded one.
    (root / "src").mkdir()
    assert claim_reading(
        ["S-1", "S-2"],
        {},
        set(),
        unlanded=UNLANDED,
        started=started,
        path="src/b.py",
        workspace=root,
    ) == (True, ORDERED_BY_FANOUT, None, [])


def test_the_claims_entry_says_which_match_was_used(tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    entries, kept = claimed_files(
        [
            _claim(f"{root}/{LANDED}", "S-1", "S-2"),
            _claim("beta/src/b.py", "S-1", "S-2"),
            _claim("alpha/src/a.py", "S-1", "S-2"),
        ],
        {},
        set(),
        unlanded=UNLANDED,
        started=["S-1", "S-2"],
        workspace=root,
    )
    assert [e["ordered"] for e in entries] == [False, False, True]
    assert [e.get("path_match") for e in entries] == [PATH_MATCH_EXACT, PATH_MATCH_TRAILING, None]
    assert "path_match" not in entries[2], "no landing path was matched: nothing to say"
    assert entries[0]["path"] == f"{root}/{LANDED}", "the claim's own spelling is kept"
    assert len(kept) == 2
    assert (PATH_MATCH_EXACT, PATH_MATCH_TRAILING) == ("exact", "trailing")
