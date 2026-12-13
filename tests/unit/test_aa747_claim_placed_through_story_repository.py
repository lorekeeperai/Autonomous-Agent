"""A claim spelled from inside its repository is placed through the story's own repository.

Such a claim names nothing at the workspace root, and two repositories may hold the same relative
path. A story whose write set lies in one repository has that repository (`story_repositories`);
its claim is placed there before matching (`path_match` -> `repository`), and a path of another
repository is no match. A story spanning repositories is matched by trailing components. The match
used is on the claim's entry and counted in the fan-out record's `finding_counts.path_match`.

Synthetic workspaces under `tmp_path`; synthetic names only.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.harness.flow_facts import _standing_findings
from autonomous_agent.nodes.dev_pool import (
    CLAIMED_TWICE_MARK,
    PATH_MATCH_EXACT,
    PATH_MATCH_REPOSITORY,
    PATH_MATCH_TRAILING,
    UNORDERED_NOT_LANDED,
    claimed_files,
    finding_counts,
    path_match,
    story_repositories,
)

IN_ALPHA = "alpha/src/x.py"
IN_BETA = "scratch/beta/src/x.py"


def _claim(path: str, *stories: str) -> str:
    return (
        f"{path!r}{CLAIMED_TWICE_MARK}{len(stories)} stories ({', '.join(stories)}); the merged "
        "implementation lists it once, and nothing downstream reports a doubly-claimed path"
    )


def _workspace(tmp_path: Path) -> Path:
    """Two repositories holding the same relative path: `alpha/src/x.py`, `scratch/beta/src/x.py`."""
    root = tmp_path / "trial"
    for repo in ("alpha", "scratch/beta"):
        (root / repo / "src").mkdir(parents=True)
        (root / repo / "src" / "x.py").write_text("x\n", encoding="utf-8")
    return root


def test_a_story_whose_write_set_lies_in_one_repository_has_that_repository() -> None:
    assert story_repositories(
        {
            "S-1": ["alpha/src/", "./alpha/tests/"],
            "S-2": ["scratch/beta/src/x.py"],
            "S-3": ["alpha/src/", "scratch/beta/src/"],  # spans two
            "S-4": [],  # declares none
        }
    ) == {"S-1": "alpha", "S-2": "scratch/beta"}
    assert story_repositories({}) == {}


def test_a_claim_spelled_from_inside_its_repository_matches_that_repository(
    tmp_path: Path,
) -> None:
    root = _workspace(tmp_path)
    # Without the story's repository the spelling is matched by trailing components - to both.
    assert path_match("src/x.py", IN_ALPHA, root) == PATH_MATCH_TRAILING
    assert path_match("src/x.py", IN_BETA, root) == PATH_MATCH_TRAILING
    # Placed through the story's own repository it is that repository's file and no other's.
    assert path_match("src/x.py", IN_ALPHA, root, "alpha") == PATH_MATCH_REPOSITORY
    assert path_match("src/x.py", IN_BETA, root, "alpha") is None
    assert path_match("./src/x.py", IN_BETA, root, "scratch/beta") == PATH_MATCH_REPOSITORY
    # A spelling from the root stays an exact match, whatever the story's repository.
    assert path_match(IN_BETA, IN_BETA, root, "alpha") == PATH_MATCH_EXACT
    assert path_match(IN_ALPHA, IN_ALPHA, root, "alpha") == PATH_MATCH_EXACT
    assert path_match(IN_ALPHA, IN_BETA, root, "alpha") is None


def test_without_the_workspace_on_disk_the_repository_placement_is_lexical() -> None:
    assert path_match("src/x.py", IN_ALPHA, None, "alpha") == PATH_MATCH_REPOSITORY
    # Nothing says where another spelling starts: the trailing components decide.
    assert path_match("src/x.py", IN_BETA, None, "alpha") == PATH_MATCH_TRAILING
    assert path_match(IN_BETA, IN_BETA, None, "alpha") == PATH_MATCH_TRAILING


def test_the_claim_of_a_one_repository_story_reads_its_own_repositorys_landing(
    tmp_path: Path,
) -> None:
    """S-1 (write set in `alpha`) left `scratch/beta/src/x.py` out of the tree - another
    repository's file of the same relative path as its claim `src/x.py`, which did land."""
    root = _workspace(tmp_path)
    scopes = {"S-1": ["alpha/src/"], "S-2": ["alpha/src/"]}
    claim = [_claim("src/x.py", "S-1", "S-2")]
    common = {"started": ["S-1", "S-2"], "workspace": root}
    before, _ = claimed_files(claim, {}, set(), unlanded={"S-1": [IN_BETA]}, **common)  # type: ignore[arg-type]
    assert before[0]["ordered"] is False and before[0]["path_match"] == PATH_MATCH_TRAILING
    repositories = story_repositories(scopes)
    entries, kept = claimed_files(
        claim, {}, set(), unlanded={"S-1": [IN_BETA]}, repositories=repositories, **common  # type: ignore[arg-type]
    )
    assert entries[0]["ordered"] is True and "path_match" not in entries[0] and kept == []
    # Its own repository's path missing: the claim is unordered, matched through the repository.
    entries, kept = claimed_files(
        claim, {}, set(), unlanded={"S-1": [IN_ALPHA]}, repositories=repositories, **common  # type: ignore[arg-type]
    )
    assert entries[0]["reason"] == UNORDERED_NOT_LANDED and entries[0]["not_landed"] == ["S-1"]
    assert entries[0]["path_match"] == PATH_MATCH_REPOSITORY and len(kept) == 1


def test_a_story_spanning_repositories_keeps_the_trailing_fallback(tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    scopes = {"S-1": ["alpha/src/", "scratch/beta/src/"], "S-2": ["alpha/src/"]}
    entries, _ = claimed_files(
        [_claim("src/x.py", "S-1", "S-2")],
        {},
        set(),
        unlanded={"S-1": [IN_BETA]},
        started=["S-1", "S-2"],
        workspace=root,
        repositories=story_repositories(scopes),
    )
    assert entries[0]["ordered"] is False and entries[0]["path_match"] == PATH_MATCH_TRAILING


def test_the_matches_are_counted_in_the_fan_out_record_and_the_dump() -> None:
    files = [
        {"path": "a", "stories": ["S-1", "S-2"], "ordered": False, "path_match": "exact"},
        {"path": "b", "stories": ["S-1", "S-2"], "ordered": False, "path_match": "repository"},
        {"path": "c", "stories": ["S-1", "S-2"], "ordered": False, "path_match": "trailing"},
        {"path": "d", "stories": ["S-1", "S-2"], "ordered": False, "path_match": "trailing"},
        {"path": "e", "stories": ["S-1", "S-2"], "ordered": True, "by": "fanout"},
    ]
    counts = finding_counts({"findings": [], "claimed_files": files, "claimed_paths": []})
    assert counts["path_match"] == {"exact": 1, "repository": 1, "trailing": 2}
    # No claim met a landing path: no key - the trace line carries the counts and has a budget.
    assert "path_match" not in finding_counts({})
    assert "path_match" not in finding_counts({"claimed_files": files[4:]})
    event = {
        "node": "developer",
        "phase": "fanout",
        "findings": [],
        "claimed_files": files[:1],
        "finding_counts": counts,
    }
    assert _standing_findings([event])["path_match"] == counts["path_match"]
    # A record without the count: the dump recounts the list, every match named.
    del event["finding_counts"]
    event["claimed_files"] = files
    assert _standing_findings([event])["path_match"] == {"exact": 1, "repository": 1, "trailing": 2}
