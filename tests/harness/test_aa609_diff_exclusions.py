"""One diff exclusion list for every diff writer, and the build overlay out of every arm's diff.

The build overlay: the corpus build overlay (the root pom edited for the gate's JDK) is applied to
a docker arm's tree and never committed, while an AgentCore agent arm's session commits it before
the arm starts. `capture_diff(..., overlay=)` measures against the pin *with the overlay applied*,
so neither arm's `diff-*.patch` carries it.

The exclusion list: the run's furniture - the build lock, the pipeline's `.aa/`, a child's
`.parity-scratch/` copy, the test reports - is one list (`DIFF_EXCLUSIONS`), spelled in `multirepo`
and re-spelled in `local_tree` (which imports nothing from the harness), pinned equal here and
honoured by every writer: `corpus.capture_diff`, `multirepo.repo_diff`, `local_tree.tree_patch` /
`multi_patch`, and the product's `nodes.diff` estate inventory for the directories.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from autonomous_agent import config, toolchain
from autonomous_agent.harness import corpus, multirepo
from autonomous_agent.harness.corpus import capture_diff, make_clone
from autonomous_agent.harness.corpus_overlay import JAVA21_OVERLAY
from autonomous_agent.harness.multirepo import repo_diff
from autonomous_agent.nodes import diff as product_diff
from extensions.agentcore import local_tree
from extensions.agentcore.local_tree import Member, TreeOrigin, materialise, multi_patch, tree_patch

_GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@localhost",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@localhost",
    "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
    "HOME": "/tmp",
}

#: The run's furniture: none of it may reach a diff.
_FURNITURE = (
    ".aa-build.lock",
    ".aa/notes.md",
    ".parity-scratch/src/Copy.java",
    "module-a/.parity-scratch/pom.xml",
    "module-a/.aa/handoff.md",
    "test/results/junit.xml",
)
#: Near misses: all are changes.
_KEPT = ("src/New.java", "module-a/.aa-build.lock", "docs/parity-scratch.md", "aa/readme.md")

_POM = """<project>
    <parent>
        <artifactId>parent</artifactId>
    </parent>
    <artifactId>root</artifactId>
    <build>
        <plugins>
            <plugin>
                <artifactId>jacoco-maven-plugin</artifactId>
                <version>0.8.2</version>
            </plugin>
        </plugins>
    </build>
</project>
"""


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=_GIT_ENV
    ).stdout


def _repo(path: Path, files: dict[str, str] | None = None) -> str:
    """A repository with one commit, returning the pin."""
    path.mkdir(parents=True, exist_ok=True)
    for rel, text in (files or {"src/Main.java": "class Main {}\n"}).items():
        (path / rel).parent.mkdir(parents=True, exist_ok=True)
        (path / rel).write_text(text, encoding="utf-8")
    _git("init", "-q", "-b", "master", ".", cwd=path)
    _git("add", "-A", cwd=path)
    _git("commit", "-q", "-m", "pin", cwd=path)
    return _git("rev-parse", "HEAD", cwd=path).strip()


def _write(root: Path, rels: tuple[str, ...]) -> None:
    for rel in rels:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(f"{rel}\n", encoding="utf-8")


def _assert_only_changes(patch: str, prefix: str = "") -> None:
    for rel in _FURNITURE:
        assert f"b/{prefix}{rel}" not in patch, f"{rel} is the run's furniture, not a change"
    for rel in _KEPT:
        assert f"b/{prefix}{rel}" in patch, f"{rel} is a change"


# --- one list, every writer ---------------------------------------------------------------------------


def test_the_exclusion_list_is_one_list_across_the_writers() -> None:
    assert multirepo.DIFF_EXCLUSIONS == local_tree.DIFF_EXCLUSIONS
    assert corpus.is_run_furniture is multirepo.is_run_furniture, "capture_diff reads multirepo's"
    shared = multirepo.DIFF_EXCLUSIONS
    assert shared["root_files"] == (config.BUILD_LOCK_FILE,)
    assert shared["directories"] == (".aa", ".parity-scratch")
    assert shared["globs"] == toolchain.NODE.report_globs
    # The clone-level ignore rules and the product's estate inventory carry the directories too.
    for directory in shared["directories"]:
        assert f"{directory}/" in multirepo.BUILD_OUTPUT_IGNORES
        assert directory in product_diff._ESTATE_IGNORED_SEGMENTS
    assert local_tree.BUILD_OUTPUT_IGNORES == multirepo.BUILD_OUTPUT_IGNORES


def test_capture_diff_keeps_the_furniture_out(tmp_path: Path) -> None:
    repo = tmp_path / "wt"
    pin = _repo(repo)
    _write(repo, _FURNITURE)
    assert capture_diff(repo, pin) == "", "furniture alone is no change"
    _write(repo, _KEPT)
    _assert_only_changes(capture_diff(repo, pin))


def test_repo_diff_keeps_the_furniture_out(tmp_path: Path) -> None:
    repo = tmp_path / "svc"
    _repo(repo)
    _write(repo, _FURNITURE)
    assert repo_diff(repo) == "", "furniture alone is no change"
    _write(repo, _KEPT)
    _assert_only_changes(repo_diff(repo), "svc/")


def test_the_local_first_patches_keep_the_furniture_out(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    base = _repo(tree)
    _write(tree, _FURNITURE)
    assert tree_patch(tree, base) == ""
    _write(tree, _KEPT)
    _assert_only_changes(tree_patch(tree, base))

    root = tmp_path / "root"
    pin = _repo(root / "start")
    _write(root / "start", _FURNITURE)
    members = [Member(repo="start", dest="start", source="", pin=pin, eager=True)]
    assert multi_patch(root, members, {"start": pin}) == ""
    _write(root / "start", _KEPT)
    _assert_only_changes(multi_patch(root, members, {"start": pin}), "start/")


def test_the_product_estate_inventory_skips_the_scratch_copy(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    _repo(workspace / "start")
    _repo(workspace / "scratch" / "peer")
    _write(workspace / "start", (".parity-scratch/src/Copy.java", ".aa/notes.md", "src/New.java"))
    assert product_diff.changed_paths(workspace) == ["start/src/New.java"]


# --- the build overlay --------------------------------------------------------------------------------


def _corpus(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "corpus"
    pin = _repo(root, {"pom.xml": _POM, "svc-a/src/Main.java": "class Main {}\n"})
    return root, pin


def test_the_overlay_is_out_of_a_docker_arms_diff(tmp_path: Path) -> None:
    root, pin = _corpus(tmp_path)
    tree = make_clone(root, tmp_path / "wt", pin, overlay=JAVA21_OVERLAY)
    # The overlay alone: the origin patch still carries it, the arm's diff does not.
    assert "lombok.version" in capture_diff(tree, pin)
    assert capture_diff(tree, pin, overlay=JAVA21_OVERLAY) == ""

    (tree / "svc-a" / "src" / "Main.java").write_text("class Main { int x; }\n", encoding="utf-8")
    patch = capture_diff(tree, pin, overlay=JAVA21_OVERLAY)
    assert "+class Main { int x; }" in patch
    assert "pom.xml" not in patch and "lombok.version" not in patch

    # An arm's own edit of the root pom is a change - shown against the overlaid pom.
    pom = tree / "pom.xml"
    pom.write_text(
        pom.read_text(encoding="utf-8").replace(
            "<artifactId>root</artifactId>", "<artifactId>mine</artifactId>"
        ),
        encoding="utf-8",
    )
    patch = capture_diff(tree, pin, overlay=JAVA21_OVERLAY)
    assert "+    <artifactId>mine</artifactId>" in patch
    added = [line for line in patch.splitlines() if line.startswith("+")]
    assert not any(
        "lombok.version" in line for line in added
    ), "the overlay is context, not a change"
    # The patch applies onto the pin plus the overlay - what every rebuild starts from.
    rebuilt = make_clone(root, tmp_path / "rebuilt", pin, overlay=JAVA21_OVERLAY)
    subprocess.run(["git", "apply", "-"], input=patch, cwd=rebuilt, check=True, text=True)
    assert (rebuilt / "pom.xml").read_text(encoding="utf-8") == pom.read_text(encoding="utf-8")


def test_a_tree_without_a_root_pom_or_already_overlaid_is_measured_as_before(
    tmp_path: Path,
) -> None:
    plain = tmp_path / "plain"
    pin = _repo(plain)
    (plain / "src" / "Main.java").write_text("class Main { int y; }\n", encoding="utf-8")
    assert capture_diff(plain, pin, overlay=JAVA21_OVERLAY) == capture_diff(plain, pin)


def test_the_overlay_is_out_of_a_session_published_diff(tmp_path: Path) -> None:
    """The AgentCore side, characterised: the session commits the origin patch (the overlay), and its
    patch is cut against that commit - the same content as the docker arm's."""
    root, pin = _corpus(tmp_path)
    cut_from = make_clone(root, tmp_path / "cut", pin, overlay=JAVA21_OVERLAY)
    origin_patch = tmp_path / "origin-a-1.patch"
    origin_patch.write_text(capture_diff(cut_from, pin), encoding="utf-8")

    report = materialise(
        TreeOrigin(source=str(root), pin=pin, patches=(str(origin_patch),)), tmp_path / "session"
    )
    session = Path(report.path)
    assert "lombok.version" in (session / "pom.xml").read_text(encoding="utf-8")
    (session / "svc-a" / "src" / "Main.java").write_text(
        "class Main { int x; }\n", encoding="utf-8"
    )
    published = tree_patch(session, report.base)

    docker = make_clone(root, tmp_path / "docker", pin, overlay=JAVA21_OVERLAY)
    (docker / "svc-a" / "src" / "Main.java").write_text("class Main { int x; }\n", encoding="utf-8")
    assert published == capture_diff(docker, pin, overlay=JAVA21_OVERLAY)
    assert "pom.xml" not in published
