"""`extensions/agentcore/local_tree.py` - the tree primitives of the local-first sessions.

Fixture repositories are built with `git` under `tmp_path`; the byte-equality pin imports
`autonomous_agent.harness.corpus` (the test may, the module may not).
"""

from __future__ import annotations

import ast
import subprocess
import sys
from collections import namedtuple
from pathlib import Path

import pytest

from autonomous_agent.harness import corpus
from extensions.agentcore import constants, local_tree

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / "extensions" / "agentcore" / "local_tree.py"

Usage = namedtuple("Usage", "total used free")
GIB = 1024**3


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


def _repo(root: Path) -> tuple[Path, str]:
    """A repository with two commits; returns `(path, pin)` where the pin is the second commit."""
    root.mkdir(parents=True)
    _git("init", "-q", cwd=root)
    (root / "README.md").write_text("# fixture\n", encoding="utf-8")
    (root / "src").mkdir()
    (root / "src" / "a.py").write_text("print('a')\n", encoding="utf-8")
    _git("add", "-A", cwd=root)
    _git("commit", "-q", "-m", "first", cwd=root)
    (root / "src" / "b.py").write_text("print('b')\n", encoding="utf-8")
    _git("add", "-A", cwd=root)
    _git("commit", "-q", "-m", "second", cwd=root)
    return root, _git("rev-parse", "HEAD", cwd=root).strip()


# --- TreeOrigin -----------------------------------------------------------------------------


def test_tree_origin_round_trips_and_refuses_a_bad_shape() -> None:
    origin = local_tree.TreeOrigin(source="/mnt/aa/corpora/x", pin="abc123", patches=("p1", "p2"))
    document = origin.to_json()
    assert document == {"source": "/mnt/aa/corpora/x", "pin": "abc123", "patches": ["p1", "p2"]}
    assert local_tree.TreeOrigin.from_json(document) == origin
    # Patches default to the empty tuple and a missing key reads as none.
    assert local_tree.TreeOrigin.from_json({"source": "s", "pin": "p"}) == local_tree.TreeOrigin(
        "s", "p"
    )
    assert local_tree.TreeOrigin("s", "p").patches == ()
    assert local_tree.TreeOrigin("s", "p").to_json()["patches"] == []
    for bad in (
        {"pin": "p"},
        {"source": "s"},
        {"source": 1, "pin": "p"},
        {"source": "s", "pin": None},
        {"source": "s", "pin": "p", "patches": "p1"},
        {"source": "s", "pin": "p", "patches": [1]},
    ):
        with pytest.raises(ValueError):
            local_tree.TreeOrigin.from_json(bad)


# --- choose_work_root ------------------------------------------------------------------------


def test_choose_work_root_takes_the_env_root_then_the_defaults_with_room(tmp_path: Path) -> None:
    mounts = "overlay / overlay rw 0 0\n"
    roomy = Usage(total=20 * GIB, used=5 * GIB, free=15 * GIB)
    tight = Usage(total=20 * GIB, used=19 * GIB, free=1 * GIB)

    # The env root alone, when set: it is created and measured.
    named = tmp_path / "named"
    chosen = local_tree.choose_work_root(
        {local_tree.WORK_ROOT_ENV: str(named)}, disk_usage=lambda p: roomy, mounts_text=mounts
    )
    assert chosen is not None
    assert chosen.path == named and named.is_dir()
    assert chosen.fstype == "overlay"
    assert chosen.free_bytes == 15 * GIB and chosen.total_bytes == 20 * GIB
    assert chosen.reason == ""
    assert chosen.as_dict() == {
        "path": str(named),
        "fstype": "overlay",
        "free_bytes": 15 * GIB,
        "total_bytes": 20 * GIB,
        "reason": "",
    }
    # The env root alone even when it has no room: the defaults are not consulted.
    assert (
        local_tree.choose_work_root(
            {local_tree.WORK_ROOT_ENV: str(named)}, disk_usage=lambda p: tight, mounts_text=mounts
        )
        is None
    )

    # Without the env: the first candidate with room wins, the skipped one is in `reason`.
    first, second = tmp_path / "first", tmp_path / "second"
    by_path = {str(first): tight, str(second): roomy}
    chosen = local_tree.choose_work_root(
        {},
        candidates=[first, second],
        disk_usage=lambda p: by_path[str(p)],
        mounts_text=mounts,
    )
    assert chosen is not None
    assert chosen.path == second
    assert str(first) in chosen.reason and "1.0 GiB free" in chosen.reason

    # A candidate that cannot be created is skipped with its error.
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    chosen = local_tree.choose_work_root(
        {},
        candidates=[blocker / "under", second],
        disk_usage=lambda p: roomy,
        mounts_text=mounts,
    )
    assert chosen is not None and chosen.path == second
    assert "not writable" in chosen.reason

    # Nothing fits: None.
    assert (
        local_tree.choose_work_root(
            {}, candidates=[first, second], disk_usage=lambda p: tight, mounts_text=mounts
        )
        is None
    )

    # The default candidates: the user's cache then /tmp.
    defaults = local_tree.default_candidates({})
    assert defaults == [Path.home() / ".cache" / "aa-work", Path("/tmp/aa-work")]
    assert local_tree.default_candidates({local_tree.WORK_ROOT_ENV: " /x/y "}) == [Path("/x/y")]
    assert local_tree.DEFAULT_WORK_ROOTS == ("~/.cache/aa-work", "/tmp/aa-work")
    assert local_tree.WORK_MIN_FREE_BYTES == 2 * GIB

    # `local_disk` reports the four figures of a path.
    disk = local_tree.local_disk(tmp_path, disk_usage=lambda p: roomy, mounts_text=mounts)
    assert disk == {
        "path": str(tmp_path),
        "fstype": "overlay",
        "free_bytes": 15 * GIB,
        "total_bytes": 20 * GIB,
    }
    real = local_tree.local_disk(tmp_path)
    assert real["path"] == str(tmp_path) and real["total_bytes"] > 0


# --- materialise ----------------------------------------------------------------------------


def test_materialise_clones_the_pin_applies_patches_in_order_and_records_a_failure(
    tmp_path: Path,
) -> None:
    source, pin = _repo(tmp_path / "source")
    # A third commit after the pin: materialise must land on the pin, not on HEAD.
    (source / "later.txt").write_text("later\n", encoding="utf-8")
    _git("add", "-A", cwd=source)
    _git("commit", "-q", "-m", "third", cwd=source)

    # Patch one: made with `tree_patch` from a modified copy of the pin.
    copy = tmp_path / "copy"
    local_tree.materialise(local_tree.TreeOrigin(str(source), pin), copy)
    (copy / "src" / "a.py").write_text("print('a2')\n", encoding="utf-8")
    (copy / "src" / "new.py").write_text("print('new')\n", encoding="utf-8")
    good = tmp_path / "good.patch"
    good.write_text(local_tree.tree_patch(copy, pin), encoding="utf-8")
    # Patch two: hand-written against a file that does not exist.
    bad = tmp_path / "bad.patch"
    bad.write_text(
        "diff --git a/missing.txt b/missing.txt\n"
        "--- a/missing.txt\n"
        "+++ b/missing.txt\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n",
        encoding="utf-8",
    )

    dest = tmp_path / "work" / "tree"
    origin = local_tree.TreeOrigin(str(source), pin, (str(good), str(bad)))
    report = local_tree.materialise(origin, dest)

    assert report.path == dest
    assert (dest / "src" / "a.py").read_text(encoding="utf-8") == "print('a2')\n"
    assert (dest / "src" / "new.py").read_text(encoding="utf-8") == "print('new')\n"
    assert not (dest / "later.txt").exists()
    assert not (dest / "missing.txt").exists()
    assert [p["path"] for p in report.patches] == [str(good), str(bad)]
    assert report.patches[0] == {"path": str(good), "applied": True, "error": ""}
    assert report.patches[1]["applied"] is False
    assert "missing.txt" in report.patches[1]["error"]
    # The base is a commit whose tree equals the materialised files: nothing is pending.
    assert len(report.base) == 40 and report.base != pin
    assert _git("rev-parse", "HEAD", cwd=dest).strip() == report.base
    assert _git("status", "--porcelain", "-uall", cwd=dest) == ""
    assert local_tree.tree_patch(dest, report.base) == ""
    # README, src/a.py, src/b.py, src/new.py.
    assert report.files == 4
    assert report.seconds >= 0
    document = report.as_dict()
    assert document["path"] == str(dest) and document["base"] == report.base
    assert document["files"] == 4 and document["patches"] == report.patches
    # Independent of the source: the clone has a `.git` of its own, no worktree entry.
    assert (dest / ".git").is_dir()
    assert "worktrees" not in {p.name for p in (source / ".git").iterdir()}

    # No patch: the base is the pin itself (nothing to commit).
    plain = tmp_path / "plain"
    bare = local_tree.materialise(local_tree.TreeOrigin(str(source), pin), plain)
    assert bare.base == pin and bare.patches == [] and bare.files == 3

    # A tree already at `dest` is replaced.
    (plain / "stale.txt").write_text("stale\n", encoding="utf-8")
    local_tree.materialise(local_tree.TreeOrigin(str(source), pin), plain)
    assert not (plain / "stale.txt").exists()

    # `remove_tree`: gone afterwards, True; a path already gone is True as well.
    assert local_tree.remove_tree(plain) is True
    assert not plain.exists()
    assert local_tree.remove_tree(plain) is True


# --- tree_patch / touched_paths -------------------------------------------------------------


def test_tree_patch_equals_capture_diff_byte_for_byte(tmp_path: Path) -> None:
    source, pin = _repo(tmp_path / "source")
    tree = tmp_path / "tree"
    report = local_tree.materialise(local_tree.TreeOrigin(str(source), pin), tree)
    base = report.base
    (tree / "src" / "a.py").write_text("print('changed')\n", encoding="utf-8")  # modified tracked
    (tree / "src" / "staged.py").write_text("staged\n", encoding="utf-8")  # added and staged
    _git("add", "src/staged.py", cwd=tree)
    (tree / "notes.txt").write_text("no newline at end", encoding="utf-8")  # untracked
    (tree / "deep").mkdir()
    (tree / "deep" / "x.txt").write_text("line1\nline2\n", encoding="utf-8")  # untracked, nested
    (tree / "big.bin").write_bytes(b"x" * (local_tree.MAX_NEW_FILE_BYTES + 1))  # over 512 KiB
    (tree / "empty.txt").write_text("", encoding="utf-8")  # empty untracked
    (tree / local_tree.BUILD_LOCK_FILE).write_text("lock\n", encoding="utf-8")  # root lock
    (tree / "deep" / local_tree.BUILD_LOCK_FILE).write_text("mine\n", encoding="utf-8")

    ours = local_tree.tree_patch(tree, base)
    theirs = corpus.capture_diff(tree, base)
    assert ours == theirs
    assert ours != ""
    assert "src/a.py" in ours and "src/staged.py" in ours and "notes.txt" in ours
    assert "\\ No newline at end of file\n" in ours
    assert "big.bin" not in ours
    assert (
        "diff --git a/empty.txt b/empty.txt\nnew file mode 100644\n--- /dev/null\n+++ b/empty.txt\n"
        in ours
    )
    assert f"a/{local_tree.BUILD_LOCK_FILE} " not in ours
    assert f"deep/{local_tree.BUILD_LOCK_FILE}" in ours
    assert local_tree.MAX_NEW_FILE_BYTES == 512 * 1024
    assert local_tree.BUILD_LOCK_FILE == corpus.BUILD_LOCK_FILE
    assert local_tree.new_file_section("f.txt", "a\nb") == corpus.new_file_section("f.txt", "a\nb")

    # The patch applies onto a fresh materialisation of the base and reproduces the tree.
    again = tmp_path / "again"
    patch = tmp_path / "ours.patch"
    patch.write_text(ours, encoding="utf-8")
    replay = local_tree.materialise(local_tree.TreeOrigin(str(source), pin, (str(patch),)), again)
    assert replay.patches[0]["applied"] is True
    assert (again / "notes.txt").read_text(encoding="utf-8") == "no newline at end"
    assert (again / "empty.txt").exists() and (again / "empty.txt").stat().st_size == 0
    assert (again / "src" / "a.py").read_text(encoding="utf-8") == "print('changed')\n"

    # A committed change is in the patch too: the baseline is the commit, not HEAD. The root lock is
    # dropped first: tracked, `tree_patch` excludes it (`SESSION_FILES`) where
    # `capture_diff` does not, so the equality is pinned on a tree without it.
    (tree / local_tree.BUILD_LOCK_FILE).unlink()
    _git("add", "-A", cwd=tree)
    _git("commit", "-q", "-m", "arm commit", cwd=tree)
    committed = local_tree.tree_patch(tree, base)
    assert committed == corpus.capture_diff(tree, base)
    assert "src/a.py" in committed


def test_tree_patch_skips_session_files_tracked_and_untracked(tmp_path: Path) -> None:
    """`.aa-build.lock` and `.mvn/maven.config` are session environment, never a
    change - skipped as untracked files and excluded from the tracked diff; a `maven.config` the
    repository itself tracks deeper in the tree is somebody's file and stays."""
    source, pin = _repo(tmp_path / "source")
    # The source tracks a root `.mvn/maven.config` and a module's own: the root one must not
    # appear even when the session edits it, the module's must.
    (source / ".mvn").mkdir()
    (source / local_tree.MAVEN_CONFIG_FILE).write_text("-T1\n", encoding="utf-8")
    (source / "mod" / ".mvn").mkdir(parents=True)
    (source / "mod" / local_tree.MAVEN_CONFIG_FILE).write_text("-T1\n", encoding="utf-8")
    _git("add", "-A", cwd=source)
    _git("commit", "-q", "-m", "mvn config", cwd=source)
    pin = _git("rev-parse", "HEAD", cwd=source).strip()

    tree = tmp_path / "tree"
    base = local_tree.materialise(local_tree.TreeOrigin(str(source), pin), tree).base
    (tree / local_tree.MAVEN_CONFIG_FILE).write_text("-Dmaven.compiler.fork=true\n")  # tracked
    (tree / "mod" / local_tree.MAVEN_CONFIG_FILE).write_text("-T2\n", encoding="utf-8")
    (tree / local_tree.BUILD_LOCK_FILE).write_text("lock\n", encoding="utf-8")  # untracked
    (tree / "src" / "a.py").write_text("print('changed')\n", encoding="utf-8")
    tracked = local_tree.tree_patch(tree, base)
    assert "src/a.py" in tracked and f"b/mod/{local_tree.MAVEN_CONFIG_FILE}" in tracked
    assert f"a/{local_tree.MAVEN_CONFIG_FILE} " not in tracked
    assert f"a/{local_tree.BUILD_LOCK_FILE} " not in tracked
    _git("add", "-A", cwd=tree)
    _git("commit", "-q", "-m", "session", cwd=tree)
    assert local_tree.tree_patch(tree, base) == tracked

    # Untracked: a tree whose source has no `.mvn` gets one written by the session.
    plain_source, plain_pin = _repo(tmp_path / "plain-source")
    plain = tmp_path / "plain"
    plain_base = local_tree.materialise(
        local_tree.TreeOrigin(str(plain_source), plain_pin), plain
    ).base
    (plain / ".mvn").mkdir()
    (plain / local_tree.MAVEN_CONFIG_FILE).write_text("-Dmaven.compiler.fork=true\n")
    (plain / local_tree.BUILD_LOCK_FILE).write_text("lock\n", encoding="utf-8")
    assert local_tree.tree_patch(plain, plain_base) == ""
    (plain / "deep").mkdir()
    (plain / "deep" / ".mvn").mkdir()
    (plain / "deep" / local_tree.MAVEN_CONFIG_FILE).write_text("mine\n", encoding="utf-8")
    assert f"b/deep/{local_tree.MAVEN_CONFIG_FILE}" in local_tree.tree_patch(plain, plain_base)
    assert local_tree.SESSION_FILES == (local_tree.BUILD_LOCK_FILE, local_tree.MAVEN_CONFIG_FILE)


def test_touched_paths_reads_the_headers() -> None:
    patch = (
        "diff --git a/z/last.py b/z/last.py\n--- a/z/last.py\n+++ b/z/last.py\n@@ -1 +1 @@\n-a\n+b\n"
        "diff --git a/src/a.py b/src/a.py\nnew file mode 100644\n--- /dev/null\n+++ b/src/a.py\n"
        "@@ -0,0 +1,1 @@\n+x\n"
        "diff --git a/src/a.py b/src/a.py\n--- a/src/a.py\n+++ b/src/a.py\n@@ -1 +1 @@\n-x\n+y\n"
        "diff --git a/dir with space/f.txt b/dir with space/f.txt\n"
    )
    assert local_tree.touched_paths(patch) == ["dir with space/f.txt", "src/a.py", "z/last.py"]
    assert local_tree.touched_paths("") == []
    # A `+++ b/` line is not a header.
    assert local_tree.touched_paths("+++ b/not/a/header.py\n") == []


# --- publish ---------------------------------------------------------------------------------


def test_publish_patch_writes_the_patch_and_reports_it_and_discarded_reports_nothing(
    tmp_path: Path,
) -> None:
    source, pin = _repo(tmp_path / "source")
    tree = tmp_path / "tree"
    base = local_tree.materialise(local_tree.TreeOrigin(str(source), pin), tree).base
    (tree / "src" / "a.py").write_text("print('published')\n", encoding="utf-8")

    destination = tmp_path / "efs" / "agents" / "developer-1" / constants.STORY_PATCH
    report = local_tree.publish_patch(tree, base, destination)
    expected = local_tree.tree_patch(tree, base)
    assert destination.read_text(encoding="utf-8") == expected
    assert report.how == constants.PUBLISH_PATCH == "patch"
    assert report.destination == str(destination)
    assert report.files == 1
    assert report.bytes == len(expected.encode("utf-8")) > 0
    assert report.seconds >= 0
    assert report.as_dict() == {
        "how": "patch",
        "destination": str(destination),
        "files": 1,
        "bytes": report.bytes,
        "seconds": report.seconds,
    }

    # An empty patch is written too (the reader finds a file, not an absence).
    _git("checkout", "-q", "--", "src/a.py", cwd=tree)
    empty_dest = tmp_path / "efs" / "agents" / "developer-2" / constants.STORY_PATCH
    empty = local_tree.publish_patch(tree, base, empty_dest)
    assert empty_dest.read_text(encoding="utf-8") == ""
    assert empty.bytes == 0 and empty.files == 1 and empty.how == "patch"

    # Discarded: nothing written, the reason in `destination`, zeros.
    gone = local_tree.discarded("test preflight publishes nothing")
    assert gone.how == constants.PUBLISH_DISCARDED == "discarded"
    assert gone.destination == "test preflight publishes nothing"
    assert (gone.files, gone.bytes, gone.seconds) == (0, 0, 0.0)
    assert gone.as_dict()["how"] == "discarded"

    # The constants the callers share.
    assert constants.EFS_NODE == "efs"
    assert constants.PHASE_MATERIALISED == "materialised"
    assert constants.PHASE_PUBLISHED == "published"
    assert constants.PHASE_LANDED == "landed"
    assert constants.STORY_PATCH == "story.patch"
    assert constants.REASON_DISK == "disk"


# --- the arm-image constraint ----------------------------------------------------------------


def test_local_tree_is_standard_library_only() -> None:
    """The arm image runs `/usr/bin/python3.12` and holds `extensions/` only (the `efs.py`
    constraint): Python 3.12 syntax, standard-library imports plus `extensions.agentcore.constants`.
    """
    source = MODULE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(MODULE), feature_version=(3, 12))
    assert "from __future__ import annotations" in source
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module is not None, "no relative imports"
            if node.module in {"extensions", "extensions.agentcore"}:
                imported.update(f"{node.module}.{alias.name}" for alias in node.names)
            else:
                imported.add(node.module)
    for module in sorted(imported):
        root = module.split(".")[0]
        assert (
            root in sys.stdlib_module_names or module == "extensions.agentcore.constants"
        ), f"local_tree imports {module}"
    assert not any(isinstance(node, ast.TypeAlias) for node in ast.walk(tree))
