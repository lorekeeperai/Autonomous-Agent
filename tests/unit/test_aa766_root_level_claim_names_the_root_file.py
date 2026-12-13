"""A claim of a root-level file names the root file.

A claim is placed through its story's repository when its spelling is not the landing's path.
With the workspace on disk a claim whose spelling is a file of the workspace root is that file: it
matches the root path and not the repository's, even when the same relative path exists inside
the story's repository; a claim spelled from inside the repository - nothing at the root under
that spelling - matches the repository.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.nodes.dev_pool import (
    CLAIMED_TWICE_MARK,
    PATH_MATCH_EXACT,
    PATH_MATCH_REPOSITORY,
    claimed_files,
    path_match,
)


def _workspace(tmp_path: Path) -> Path:
    """`notes.md` and `conf/app.cfg` at the root and inside `alpha`; `src/x.py` in `alpha` only."""
    root = tmp_path / "trial"
    for base in (root, root / "alpha"):
        (base / "conf").mkdir(parents=True)
        (base / "notes.md").write_text("n\n", encoding="utf-8")
        (base / "conf" / "app.cfg").write_text("c\n", encoding="utf-8")
    (root / "alpha" / "src").mkdir()
    (root / "alpha" / "src" / "x.py").write_text("x\n", encoding="utf-8")
    (root / "src").mkdir()  # the directory exists at the root, the file does not
    return root


def test_a_root_level_claim_beside_a_same_named_repository_file_matches_the_root_file(
    tmp_path: Path,
) -> None:
    root = _workspace(tmp_path)
    for claim in ("notes.md", "./notes.md", "conf/app.cfg"):
        assert path_match(claim, claim, root, "alpha") == PATH_MATCH_EXACT
        assert path_match(claim, f"alpha/{claim}", root, "alpha") is None, claim


def test_a_claim_spelled_from_inside_the_repository_still_matches_the_repository(
    tmp_path: Path,
) -> None:
    root = _workspace(tmp_path)
    assert path_match("src/x.py", "alpha/src/x.py", root, "alpha") == PATH_MATCH_REPOSITORY
    # A file the root does not hold and the repository's landing left out: still the repository's.
    assert path_match("src/new.py", "alpha/src/new.py", root, "alpha") == PATH_MATCH_REPOSITORY


def test_a_root_level_claim_is_not_read_as_the_repositorys_unlanded_file(tmp_path: Path) -> None:
    """S-1 (write set in `alpha`) left `alpha/notes.md` out of the tree; S-2 depends on it and both
    claim the root's `notes.md`, which landed: the claim is ordered, not `not landed`."""
    root = _workspace(tmp_path)
    text = (
        f"{'notes.md'!r}{CLAIMED_TWICE_MARK}2 stories (S-1, S-2); the merged implementation "
        "lists it once, and nothing downstream reports a doubly-claimed path"
    )
    claim = [text]
    entries, kept = claimed_files(
        claim,
        {"S-2": ["S-1"]},
        set(),
        unlanded={"S-1": ["alpha/notes.md"]},
        started=["S-1", "S-2"],
        workspace=root,
        repositories={"S-1": "alpha", "S-2": "alpha"},
    )
    assert entries[0]["ordered"] is True and "path_match" not in entries[0] and kept == []
