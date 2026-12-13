"""`extensions/agentcore/local_tree.py` - the members origin and the repository-prefixed patch
primitives.

The fixture estate is two bare repositories (`alpha`, `beta`) built with `git` under `tmp_path`; the
byte-equality pins import `autonomous_agent.harness.multirepo` (the test may, the module may not).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from autonomous_agent.harness import multirepo
from extensions.agentcore import local_tree


def _git(*args: str, cwd: Path) -> str:
    proc = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"git {' '.join(args)}: {proc.stderr}"
    return proc.stdout


def _estate(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Two bare mirrors under `<tmp>/bare` (`alpha.git`, `beta.git`), each with one commit;
    returns `(bare, {repo: HEAD})`."""
    bare = tmp_path / "bare"
    bare.mkdir()
    pins: dict[str, str] = {}
    for repo in ("alpha", "beta"):
        work = tmp_path / "origin" / repo
        work.mkdir(parents=True)
        _git("init", "-q", "-b", "main", cwd=work)
        (work / "README.md").write_text(f"# {repo}\n", encoding="utf-8")
        (work / "src").mkdir()
        (work / "src" / "a.py").write_text(f"print('{repo}')\n", encoding="utf-8")
        _git("add", "-A", cwd=work)
        _git("commit", "-q", "-m", "first", cwd=work)
        pins[repo] = _git("rev-parse", "HEAD", cwd=work).strip()
        _git("clone", "-q", "--bare", str(work), str(bare / f"{repo}.git"), cwd=tmp_path)
    return bare, pins


def _members(bare: Path, pins: dict[str, str]) -> tuple[local_tree.Member, ...]:
    return (
        local_tree.Member("alpha", "alpha", str(bare / "alpha.git"), pins["alpha"], True),
        local_tree.Member("beta", "scratch/beta", str(bare / "beta.git"), pins["beta"], False),
    )


def _two_repo_patch(extra: str = "") -> str:
    """`multirepo.collect`'s shape: one section per repository, paths prefixed `<repo>/`."""
    return (
        "diff --git a/alpha/src/a.py b/alpha/src/a.py\n"
        "--- a/alpha/src/a.py\n"
        "+++ b/alpha/src/a.py\n"
        "@@ -1 +1 @@\n"
        "-print('alpha')\n"
        "+print('alpha2')\n"
        "\n"
        "diff --git a/beta/new.txt b/beta/new.txt\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/beta/new.txt\n"
        "@@ -0,0 +1,1 @@\n"
        "+hello\n" + extra
    )


_GAMMA_SECTION = (
    "diff --git a/gamma/x.txt b/gamma/x.txt\n"
    "new file mode 100644\n"
    "--- /dev/null\n"
    "+++ b/gamma/x.txt\n"
    "@@ -0,0 +1,1 @@\n"
    "+x\n"
)


# --- Member / TreeOrigin.members ------------------------------------------------------------


def test_member_origin_round_trips_and_single_tree_json_is_unchanged() -> None:
    members = (
        local_tree.Member("alpha", "alpha", "/bare/alpha.git", "a" * 40, True),
        local_tree.Member("beta", "scratch/beta", "/bare/beta.git", "b" * 40, False),
    )
    origin = local_tree.TreeOrigin("/bare/alpha.git", "a" * 40, ("p1",), members)
    document = origin.to_json()
    assert document == {
        "source": "/bare/alpha.git",
        "pin": "a" * 40,
        "patches": ["p1"],
        "members": [
            {
                "repo": "alpha",
                "dest": "alpha",
                "source": "/bare/alpha.git",
                "pin": "a" * 40,
                "eager": True,
            },
            {
                "repo": "beta",
                "dest": "scratch/beta",
                "source": "/bare/beta.git",
                "pin": "b" * 40,
                "eager": False,
            },
        ],
    }
    assert local_tree.TreeOrigin.from_json(document) == origin
    assert local_tree.Member.from_json(document["members"][1]) == members[1]
    assert members[0].to_json() == document["members"][0]

    # The single-tree form carries no `members` key at all.
    single = local_tree.TreeOrigin("s", "p", ("p1",))
    assert single.members == ()
    assert single.to_json() == {"source": "s", "pin": "p", "patches": ["p1"]}
    assert local_tree.TreeOrigin.from_json({"source": "s", "pin": "p"}).members == ()
    assert local_tree.TreeOrigin.from_json(
        {"source": "s", "pin": "p", "members": []}
    ) == local_tree.TreeOrigin("s", "p")

    # Every member is validated.
    good = {"repo": "r", "dest": "r", "source": "/s", "pin": "", "eager": False}
    for bad in (
        "not a list",
        [1],
        [{**good, "repo": ""}],
        [{**good, "dest": 3}],
        [{**good, "source": None}],
        [{**good, "pin": 5}],
        [{**good, "eager": "yes"}],
        [{k: v for k, v in good.items() if k != "dest"}],
    ):
        with pytest.raises(ValueError):
            local_tree.TreeOrigin.from_json({"source": "s", "pin": "p", "members": bad})
    # An empty pin is allowed (a repository with no pin is cloned at its HEAD).
    origin = local_tree.TreeOrigin.from_json({"source": "s", "pin": "p", "members": [good]})
    assert origin.members == (local_tree.Member("r", "r", "/s", "", False),)


# --- materialise with members ---------------------------------------------------------------


def test_materialise_members_clones_start_and_touched_peers_and_records_bases(
    tmp_path: Path,
) -> None:
    bare, pins = _estate(tmp_path)
    # A later commit on alpha's mirror: the clone must land on the pin.
    later = tmp_path / "later"
    _git("clone", "-q", str(bare / "alpha.git"), str(later), cwd=tmp_path)
    (later / "later.txt").write_text("later\n", encoding="utf-8")
    _git("add", "-A", cwd=later)
    _git("commit", "-q", "-m", "later", cwd=later)
    _git("push", "-q", "origin", "main", cwd=later)

    members = _members(bare, pins) + (
        local_tree.Member("gamma", "scratch/gamma", str(bare / "gamma.git"), "", False),
    )
    patch = tmp_path / "story.patch"
    patch.write_text(_two_repo_patch(_GAMMA_SECTION.replace("gamma", "delta")), encoding="utf-8")
    root = tmp_path / "work" / "tree"
    origin = local_tree.TreeOrigin(str(bare / "alpha.git"), pins["alpha"], (str(patch),), members)
    report = local_tree.materialise(origin, root)

    assert report.path == root
    assert (root / "alpha" / "src" / "a.py").read_text(encoding="utf-8") == "print('alpha2')\n"
    assert not (root / "alpha" / "later.txt").exists()
    assert (root / "scratch" / "beta" / "new.txt").read_text(encoding="utf-8") == "hello\n"
    assert (root / "scratch").is_dir()
    # gamma: a member nothing touched, not eager → not cloned (no mirror exists either).
    assert not (root / "scratch" / "gamma").exists()
    assert not (root / "scratch" / "delta").exists()
    assert report.members == [
        {"repo": "alpha", "dest": "alpha", "cloned": True},
        {"repo": "beta", "dest": "scratch/beta", "cloned": True},
        {"repo": "gamma", "dest": "scratch/gamma", "cloned": False},
    ]
    assert sorted(report.bases) == ["alpha", "beta"]
    for repo, dest in (("alpha", "alpha"), ("beta", "scratch/beta")):
        head = _git("rev-parse", "HEAD", cwd=root / dest).strip()
        assert report.bases[repo] == head and head != pins[repo]
        assert _git("status", "--porcelain", "-uall", cwd=root / dest) == ""
    assert report.base == report.bases["alpha"]
    # README, src/a.py in each clone, plus beta/new.txt.
    assert report.files == 5
    record = report.patches[0]
    assert record["path"] == str(patch)
    assert record["applied"] is False
    assert record["repos"] == {"alpha": True, "beta": True, "delta": False}
    assert "no member delta" in record["error"]
    document = report.as_dict()
    assert document["bases"] == report.bases and document["members"] == report.members

    # No patch: eager members only, bases are the pins, `base` the start's.
    plain = tmp_path / "plain"
    bare_report = local_tree.materialise(
        local_tree.TreeOrigin(str(bare / "alpha.git"), pins["alpha"], (), members), plain
    )
    assert bare_report.bases == {"alpha": pins["alpha"]}
    assert bare_report.base == pins["alpha"]
    assert bare_report.files == 2
    assert not (plain / "scratch" / "beta").exists() and (plain / "scratch").is_dir()
    assert local_tree.multi_patch(plain, members, bare_report.bases) == ""

    # A single-tree report carries the empty members shape.
    single = local_tree.materialise(
        local_tree.TreeOrigin(str(bare / "alpha.git"), pins["alpha"]), plain
    )
    assert single.bases == {} and single.members == []


# --- split_patch / repos_of -----------------------------------------------------------------


def test_split_patch_and_repos_of() -> None:
    text = _two_repo_patch(_GAMMA_SECTION)
    sections = local_tree.split_patch(text)
    assert list(sections) == ["alpha", "beta", "gamma"]
    assert sections["alpha"] == (
        "diff --git a/alpha/src/a.py b/alpha/src/a.py\n"
        "--- a/alpha/src/a.py\n"
        "+++ b/alpha/src/a.py\n"
        "@@ -1 +1 @@\n"
        "-print('alpha')\n"
        "+print('alpha2')\n"
    )
    assert sections["gamma"] == _GAMMA_SECTION
    # Two sections of one repository are kept together, in order; a header without a repository
    # prefix goes under the empty key.
    two = (
        _GAMMA_SECTION + "diff --git a/root.txt b/root.txt\n" + _GAMMA_SECTION.replace("x.txt", "y")
    )
    split = local_tree.split_patch(two)
    assert list(split) == ["gamma", ""]
    assert split["gamma"].count("diff --git") == 2 and "y" in split["gamma"]
    assert split[""] == "diff --git a/root.txt b/root.txt\n"
    assert local_tree.repos_of(text) == ["alpha", "beta", "gamma"]
    assert local_tree.repos_of("") == [] and local_tree.split_patch("") == {}
    assert local_tree.repos_of("+++ b/not/a/header\n") == []


# --- multi_patch ------------------------------------------------------------------------------


def test_multi_patch_equals_multirepo_collect_byte_for_byte(tmp_path: Path) -> None:
    bare, pins = _estate(tmp_path)
    services = ["alpha", "beta"]
    members = _members(bare, pins)
    root = tmp_path / "root"
    report = local_tree.materialise(
        local_tree.TreeOrigin(str(bare / "alpha.git"), pins["alpha"], (), members), root
    )
    # The session clones a peer itself, as a child would, then edits across the estate.
    _git("clone", "-q", str(bare / "beta.git"), str(root / "scratch" / "beta"), cwd=tmp_path)
    alpha, beta = root / "alpha", root / "scratch" / "beta"
    (alpha / "src" / "a.py").write_text("print('changed')\n", encoding="utf-8")  # modified
    (alpha / "src" / "added.py").write_text("added\n", encoding="utf-8")  # added, staged
    _git("add", "src/added.py", cwd=alpha)
    (beta / "notes.txt").write_text("no newline", encoding="utf-8")  # untracked
    (alpha / local_tree.BUILD_LOCK_FILE).write_text("lock\n", encoding="utf-8")

    ours = local_tree.multi_patch(root, members, report.bases)
    theirs = multirepo.collect(alpha, root / "scratch", services)[0]
    assert ours == theirs
    assert "a/alpha/src/a.py" in ours and "b/alpha/src/added.py" in ours
    assert "b/beta/notes.txt" in ours
    assert ".aa-build.lock" not in ours
    assert local_tree.repos_of(ours) == ["alpha", "beta"]
    assert local_tree.split_patch(ours)["beta"].startswith("diff --git a/beta/notes.txt")
    # The session's `maven.config` is excluded here; `collect` has no such rule, so the
    # byte-equality is pinned on a tree without it (above) and the exclusion on its own.
    (beta / ".mvn").mkdir()
    (beta / local_tree.MAVEN_CONFIG_FILE).write_text(
        "-Dmaven.compiler.fork=true\n", encoding="utf-8"
    )
    assert local_tree.multi_patch(root, members, report.bases) == ours
    (beta / local_tree.MAVEN_CONFIG_FILE).unlink()
    (beta / ".mvn").rmdir()

    # A committed change is in the patch too, and a bases override wins over the clone-at commit.
    _git("add", "-A", cwd=alpha)
    _git("commit", "-q", "-m", "session commit", cwd=alpha)
    assert (
        local_tree.multi_patch(root, members, report.bases)
        == multirepo.collect(alpha, root / "scratch", services)[0]
    )
    moved = _git("rev-parse", "HEAD", cwd=alpha).strip()
    assert "alpha" not in local_tree.repos_of(
        local_tree.multi_patch(root, members, {**report.bases, "alpha": moved})
    )
    # A repository under scratch that is no member counts too (`cloned_repos`: any clone).
    _git(
        "clone",
        "-q",
        str(bare / "beta.git"),
        str(root / "scratch" / "deeper" / "other"),
        cwd=tmp_path,
    )
    (root / "scratch" / "deeper" / "other" / "o.txt").write_text("o\n", encoding="utf-8")
    assert "other" in local_tree.repos_of(local_tree.multi_patch(root, members, report.bases))
    # The constants the exclusions share.
    assert local_tree.SESSION_FILES == (".aa-build.lock", ".mvn/maven.config")
    assert local_tree.MAVEN_CONFIG_FILE == ".mvn/maven.config"
    assert local_tree.BUILD_LOCK_FILE == multirepo.BUILD_LOCK_FILE

    # `tree_bytes`: every file under a path, `.git` skipped.
    small = tmp_path / "small"
    (small / ".git" / "objects").mkdir(parents=True)
    (small / ".git" / "objects" / "o").write_bytes(b"x" * 100)
    (small / "a.txt").write_bytes(b"x" * 10)
    (small / "d").mkdir()
    (small / "d" / "b.txt").write_bytes(b"x" * 5)
    assert local_tree.tree_bytes(small) == 15
    assert local_tree.tree_bytes(tmp_path / "absent") == 0

    # `members_of`: one member per service, the start eager at its own name, peers under scratch.
    listed = multirepo.members_of(bare, services, "alpha")
    assert listed == [
        {
            "repo": "alpha",
            "dest": "alpha",
            "source": str(bare / "alpha.git"),
            "pin": pins["alpha"],
            "eager": True,
        },
        {
            "repo": "beta",
            "dest": "scratch/beta",
            "source": str(bare / "beta.git"),
            "pin": pins["beta"],
            "eager": False,
        },
    ]
    assert tuple(local_tree.Member.from_json(m) for m in listed) == members


# --- land_multi -------------------------------------------------------------------------------


def test_land_multi_clones_a_missing_member_then_applies(tmp_path: Path) -> None:
    bare, pins = _estate(tmp_path)
    members = _members(bare, pins)
    root = tmp_path / "root"
    local_tree.materialise(
        local_tree.TreeOrigin(str(bare / "alpha.git"), pins["alpha"], (), members), root
    )
    assert not (root / "scratch" / "beta").exists()
    results = local_tree.land_multi(root, members, _two_repo_patch())
    assert results == [
        {"repo": "alpha", "applied": True, "files": 1, "error": "", "cloned": False},
        {"repo": "beta", "applied": True, "files": 1, "error": "", "cloned": True},
    ]
    assert (root / "alpha" / "src" / "a.py").read_text(encoding="utf-8") == "print('alpha2')\n"
    assert (root / "scratch" / "beta" / "new.txt").read_text(encoding="utf-8") == "hello\n"
    assert _git("rev-parse", "HEAD", cwd=root / "scratch" / "beta").strip() == pins["beta"]
    # Landing the same patch again: alpha no longer applies, beta exists so nothing is cloned.
    again = local_tree.land_multi(root, members, _two_repo_patch())
    assert again[0]["applied"] is False and again[0]["cloned"] is False and again[0]["error"]
    assert again[1]["cloned"] is False
    assert local_tree.land_multi(root, members, "") == []


def test_unknown_repo_section_is_recorded_failed(tmp_path: Path) -> None:
    bare, pins = _estate(tmp_path)
    members = _members(bare, pins)
    root = tmp_path / "root"
    local_tree.materialise(
        local_tree.TreeOrigin(str(bare / "alpha.git"), pins["alpha"], (), members), root
    )
    results = local_tree.land_multi(root, members, _GAMMA_SECTION)
    assert results == [
        {"repo": "gamma", "applied": False, "files": 0, "error": "no member gamma", "cloned": False}
    ]
    assert not (root / "scratch" / "gamma").exists()
    # A clone a child made itself under scratch is landed into without a member.
    _git("clone", "-q", str(bare / "beta.git"), str(root / "scratch" / "gamma"), cwd=tmp_path)
    landed = local_tree.land_multi(root, members, _GAMMA_SECTION)
    assert landed == [{"repo": "gamma", "applied": True, "files": 1, "error": "", "cloned": False}]
    assert (root / "scratch" / "gamma" / "x.txt").read_text(encoding="utf-8") == "x\n"
